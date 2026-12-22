//! Google AI Studio's generateContent wire, also used by streamGenerateContent,
//! and the same wire on a platform's own Gemini routes (Gemini on Vertex AI).
//! <https://ai.google.dev/api/generate-content>

use std::{borrow::Cow, collections::HashMap, time::Instant};

use aisix_core::{ApiSurface, ProviderKey};
use aisix_gateway::{
    chat::{gemini_header_service_tier, ChatChoice},
    gemini::{
        chat as gemini_chat, finish_with_tool_calls, map_gemini_finish_reason, GeminiUsageMetadata,
    },
    headroom::{self, Wire},
    media_fetch::{fetch_media_urls, user_and_tool_turns, Encoding},
    tool_calls::{legacy_functions_as_tools, LegacyFunctionCalling},
    url_cache::EndpointUrl,
    Bridge, BridgeCapability, BridgeContext, BridgeError, ChatChunk, ChatChunkStream, ChatDelta,
    ChatFormat, ChatMessage, ChatResponse, FinishReason, ServiceTier, SseDecoder, SseEvent,
    UpstreamErrorView, UpstreamHeaderContext, UpstreamWire, UsageStats,
};
use aisix_provider_openai::overrides::{
    apply_default_body_fields, apply_drop_params, apply_param_renames, apply_temperature_constraint,
};
use async_trait::async_trait;
use axum::http::{header, HeaderMap, HeaderValue};
use futures::StreamExt;
use serde_json::{json, Value};
use url::Url;

const FRAME: &str = "_aisix_gemini_frame";
const CANDIDATE: &str = "_aisix_gemini_candidate";
const WIRE_PROTOCOL: &str = "gemini";

fn base_url(pk: &ProviderKey) -> Result<Url, BridgeError> {
    let base = crate::dispatch::resolve_base_url_for(pk, ApiSurface::Gemini)
        .map_err(|e| BridgeError::InvalidUpstreamConfig(e.to_string()))?;
    Url::parse(&base)
        .map_err(|e| BridgeError::InvalidUpstreamConfig(format!("invalid Gemini base URL: {e}")))
}

fn endpoint(pk: &ProviderKey, model: &str, streaming: bool) -> Result<Url, BridgeError> {
    let mut url = base_url(pk)?;
    let method = if streaming {
        "streamGenerateContent"
    } else {
        "generateContent"
    };
    url.path_segments_mut()
        .map_err(|_| BridgeError::InvalidUpstreamConfig("invalid Gemini base URL".into()))?
        .pop_if_empty()
        .push("models")
        .push(&format!("{model}:{method}"));
    if streaming {
        url.query_pairs_mut().append_pair("alt", "sse");
    }
    Ok(url)
}

fn upstream_model(ctx: &BridgeContext) -> Result<&str, BridgeError> {
    ctx.model.upstream_model().ok_or_else(|| {
        BridgeError::InvalidUpstreamConfig("Gemini requires an upstream model name".into())
    })
}

/// <https://aistudio.google.com/docs/decisions-api#request>
pub(crate) fn decisions_endpoint(pk: &ProviderKey) -> Result<Url, BridgeError> {
    let mut url = base_url(pk)?;
    let path = url.path().trim_end_matches('/');
    let root = ["/v1beta/decisions", "/v1beta/openai", "/v1beta", "/v1"]
        .into_iter()
        .find_map(|suffix| path.strip_suffix(suffix))
        .unwrap_or(path);
    let path = format!("{root}/v1beta/decisions");
    url.set_path(&path);
    Ok(url)
}

fn error_view(body: &[u8]) -> Option<UpstreamErrorView> {
    let raw: Value = serde_json::from_slice(body).ok()?;
    let e = raw.get("error")?.as_object()?;
    Some(UpstreamErrorView {
        kind: e.get("status").and_then(Value::as_str).map(str::to_owned),
        message: e.get("message").and_then(Value::as_str).map(str::to_owned),
        native_body: Some(raw),
        ..Default::default()
    })
}

pub(crate) fn request_headers(
    api_key: &str,
    request_id: &str,
    ctx: &UpstreamHeaderContext<'_>,
) -> Result<HeaderMap, BridgeError> {
    let mut headers = HeaderMap::new();
    let mut key = HeaderValue::from_str(api_key)
        .map_err(|_| BridgeError::InvalidUpstreamConfig("invalid Gemini API key header".into()))?;
    key.set_sensitive(true);
    headers.insert("x-goog-api-key", key);
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(
        "x-aisix-request-id",
        HeaderValue::from_str(request_id)
            .map_err(|e| BridgeError::Config(format!("invalid request id: {e}")))?,
    );
    aisix_gateway::apply_request_headers(&mut headers, ctx).note_auth_source("x-goog-api-key");
    forward_client_headers(&mut headers, ctx);
    Ok(headers)
}

fn forward_client_headers(headers: &mut HeaderMap, ctx: &UpstreamHeaderContext<'_>) {
    if let Some(inbound) = ctx.client_headers {
        for name in ["user-agent", "x-goog-api-client"] {
            if let Some(value) = inbound.get(name) {
                headers.entry(name).or_insert_with(|| value.clone());
            }
        }
    }
}

/// `platform` is the bridge that serves the model on its own Gemini routes
/// (Gemini on Vertex AI); `None` sends to the provider key's Gemini API base.
async fn send(
    ctx: &BridgeContext,
    mut body: Cow<'_, Value>,
    streaming: bool,
    platform: Option<&dyn Bridge>,
) -> Result<reqwest::Response, BridgeError> {
    let pk = &ctx.provider_key;
    let model = upstream_model(ctx)?;
    let (url, mut headers) = match platform {
        Some(platform) => {
            let (url, mut headers) = platform
                .gemini_generate_content_route(ctx, streaming)
                .await?;
            forward_client_headers(&mut headers, &ctx.header_ctx());
            (url, headers)
        }
        None => {
            let key = crate::dispatch::require_api_key(pk, &ctx.model)
                .map_err(|e| BridgeError::InvalidUpstreamConfig(e.to_string()))?;
            (
                EndpointUrl::Parsed(endpoint(pk, model, streaming)?),
                request_headers(key, &ctx.request_id, &ctx.header_ctx())?,
            )
        }
    };
    if let Some(overrides) = pk.request.as_ref().filter(|r| r.rewrites_body()) {
        let body = body.to_mut();
        apply_param_renames(body, &overrides.param_renames);
        if let Some(constraints) = &overrides.param_constraints {
            for name in ["generationConfig", "generation_config"] {
                if let Some(temp) = body
                    .get_mut(name)
                    .and_then(|cfg| cfg.get_mut("temperature"))
                {
                    if let Some(current) = super::request::number(temp) {
                        apply_temperature_constraint(temp, current, constraints);
                    }
                }
            }
        }
        apply_default_body_fields(body, &overrides.default_body_fields);
        apply_drop_params(body, &overrides.drop_params);
    }
    let conn = pk.upstream_connection();
    // Provider Key overrides have run. Headroom only changes transcript slots.
    let framing = if streaming {
        gemini_chat::preserve_stream_framing(&url, &mut headers, body.as_ref(), conn.as_ref())
    } else {
        None
    };
    let bytes =
        aisix_gateway::json_body(body.as_ref()).map_err(|e| BridgeError::Config(e.to_string()))?;
    drop(body);
    let (client, framing) = match framing {
        Some((client, framing)) => (client, Some(framing)),
        None => (crate::http_client::client_for(conn.as_ref()), None),
    };
    let mut request = url.post_on(&client).headers(headers).body(bytes);
    if !streaming {
        if let Some(deadline) = ctx.deadline {
            request = request.timeout(deadline);
        }
    }
    let prepared = headroom::prepare(request, Wire::Gemini, model).await?;
    let connect = if streaming { ctx.deadline } else { None };
    let mut resp = crate::stream_timeout::send_prepared(prepared, connect, Instant::now()).await?;
    if resp.status().is_success() {
        if let Some(framing) = framing {
            resp.extensions_mut().insert(framing);
        }
        return Ok(resp);
    }
    Err(aisix_gateway::upstream_error_within(connect, resp, |resp| {
        aisix_gateway::upstream_status_parsed_from_response(resp, UpstreamWire::Vertex, error_view)
    })
    .await)
}

pub(crate) struct ChatBridge;

#[async_trait]
impl Bridge for ChatBridge {
    fn name(&self) -> &'static str {
        WIRE_PROTOCOL
    }

    fn wire_protocol(&self) -> &'static str {
        WIRE_PROTOCOL
    }

    async fn chat(
        &self,
        req: &ChatFormat,
        ctx: &BridgeContext,
    ) -> Result<ChatResponse, BridgeError> {
        self.chat_cow(Cow::Borrowed(req), ctx).await
    }

    async fn chat_stream(
        &self,
        req: &ChatFormat,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        self.chat_stream_cow(Cow::Borrowed(req), ctx).await
    }

    async fn chat_cow(
        &self,
        req: Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<ChatResponse, BridgeError> {
        let model = upstream_model(ctx)?;
        let (response, legacy) = send_chat(req, ctx, false).await?;
        let response = gemini_chat::read_response(
            response,
            model,
            gemini_chat::ResponseSource::GeminiApi,
            &ctx.provider_key_id,
        )
        .await?;
        Ok(legacy.reply(response))
    }

    async fn chat_stream_cow(
        &self,
        req: Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        let model = upstream_model(ctx)?;
        let (response, legacy) = send_chat(req, ctx, true).await?;
        let stream = gemini_chat::stream_response(
            response,
            model,
            gemini_chat::ResponseSource::GeminiApi,
            &ctx.provider_key_id,
        );
        Ok(legacy.reply_stream(stream))
    }
}

async fn send_chat(
    req: Cow<'_, ChatFormat>,
    ctx: &BridgeContext,
    streaming: bool,
) -> Result<(reqwest::Response, LegacyFunctionCalling), BridgeError> {
    if req
        .extra
        .get("modalities")
        .and_then(Value::as_array)
        .is_some_and(|modalities| {
            modalities.iter().any(|value| {
                value
                    .as_str()
                    .is_some_and(|name| name.eq_ignore_ascii_case("audio"))
            })
        })
    {
        return Err(BridgeError::UnsupportedCapability(
            BridgeCapability::ChatAudioOutput,
        ));
    }
    let (req, legacy) = legacy_functions_as_tools(req)?;
    let fetched = fetch_media_urls(
        &req,
        ctx,
        Encoding::Base64,
        user_and_tool_turns,
        gemini_chat::needs_media_fetch,
    )
    .await?;
    let charged = fetched.charge(ctx);
    let body = gemini_chat::build_request(&req, &fetched, &ctx.provider_key_id)?;
    drop(fetched);
    drop(req);
    crate::attribution::note_egress_protocol(&ctx.model_id, &ctx.provider_key_id, WIRE_PROTOCOL);
    let response = send(&charged, Cow::Owned(body), streaming, None).await?;
    Ok((response, legacy))
}

fn in_band_error(raw: &mut Value) -> Option<BridgeError> {
    let mut err = aisix_gateway::capture_in_band_error_value(raw, UpstreamWire::Vertex)?;
    if let BridgeError::UpstreamInBand {
        parsed: Some(view), ..
    } = &mut err
    {
        view.native_body = Some(raw.take());
    }
    Some(err)
}

fn usage(raw: &Value) -> Result<(Option<UsageStats>, Option<ServiceTier>), BridgeError> {
    let Some(meta) = raw.get("usageMetadata").filter(|v| !v.is_null()) else {
        return Ok((None, None));
    };
    let meta: GeminiUsageMetadata = serde::Deserialize::deserialize(meta)
        .map_err(|e| BridgeError::upstream_json_decode("Gemini usageMetadata", &e))?;
    let tier = meta.service_tier();
    Ok((meta.reports_counts().then(|| meta.into_usage_stats()), tier))
}

// The policy code owns the text and tool arguments from here on. Keep the
// rest of each part, including its signature, and only the original text
// lengths so rendering can restore its boundaries after a policy rewrite.
fn project(candidate: &mut Value) -> ChatMessage {
    let mut message = ChatMessage::assistant("");
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    if let Some(parts) = candidate
        .pointer_mut("/content/parts")
        .and_then(Value::as_array_mut)
    {
        for part in parts {
            let thought = part["thought"] == true;
            if let Some(slot) = part.get_mut("text").filter(|v| v.is_string()) {
                let Value::String(s) = slot.take() else {
                    unreachable!()
                };
                if thought {
                    reasoning.push_str(&s);
                } else {
                    text.push_str(&s);
                }
                *slot = Value::from(s.len());
            }
            // Native code execution is a server tool. Each source/result string
            // needs its own rewritable argument slot, separate from prose.
            if let Some((key, child)) = super::request::execution_slot(part) {
                let payload = part[key][child].take();
                calls.push(json!({"type":"function","function":{"arguments":payload.to_string()}}));
            }
            if let Some(call) = part.get_mut("functionCall") {
                let args = call.get_mut("args").map(Value::take);
                calls.push(json!({"type":"function", "function":{
                    "name":call.get("name"), "arguments":args.as_ref().map(Value::to_string)
                }}));
            }
        }
    }
    message.content = (!text.is_empty()).then_some(text);
    if !reasoning.is_empty() {
        message
            .extra
            .insert("reasoning_content".into(), reasoning.into());
    }
    if !calls.is_empty() {
        message.extra.insert("tool_calls".into(), calls.into());
    }
    message
}

fn restore<'a>(candidate: &mut Value, mut text: &'a str, mut reasoning: &'a str, calls: &[Value]) {
    let Some(parts) = candidate
        .pointer_mut("/content/parts")
        .and_then(Value::as_array_mut)
    else {
        return;
    };
    let mut calls = calls.iter();
    for part in parts {
        let remaining = if part["thought"] == true {
            &mut reasoning
        } else {
            &mut text
        };
        if let Some(slot) = part.get_mut("text") {
            if let Some(len) = slot.as_u64() {
                let (head, tail) = remaining
                    .split_at_checked(len as usize)
                    .unwrap_or((remaining, ""));
                *slot = Value::from(head);
                *remaining = tail;
            }
        }
        if let Some((key, child)) = super::request::execution_slot(part) {
            if let Some(encoded) = calls
                .next()
                .and_then(|call| call.pointer("/function/arguments"))
                .and_then(Value::as_str)
            {
                part[key][child] =
                    serde_json::from_str(encoded).unwrap_or_else(|_| Value::from(encoded));
            }
        }
        if let Some(call) = part.get_mut("functionCall") {
            let projected = calls.next();
            if let Some(args) = call.get_mut("args") {
                if let Some(s) = projected
                    .and_then(|v| v.pointer("/function/arguments"))
                    .and_then(Value::as_str)
                {
                    *args = serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.to_owned()));
                }
            }
        }
    }
    // A masking policy can lengthen the text. It still belongs in the
    // last text part of its channel, including when a frame has tools too.
    for (thought, suffix) in [(false, text), (true, reasoning)] {
        if suffix.is_empty() {
            continue;
        }
        if let Some(part) = candidate["content"]["parts"].as_array_mut().and_then(|p| {
            p.iter_mut()
                .rev()
                .find(|p| (p["thought"] == true) == thought && p["text"].is_string())
        }) {
            if let Value::String(text) = &mut part["text"] {
                text.push_str(suffix);
            }
        }
    }
}

fn has_client_calls(candidate: &Value) -> bool {
    candidate
        .pointer("/content/parts")
        .and_then(Value::as_array)
        .is_some_and(|parts| parts.iter().any(|p| p.get("functionCall").is_some()))
}

fn finish(candidate: &Value, has_calls: bool) -> FinishReason {
    let reason = candidate["finishReason"].as_str();
    if has_calls {
        finish_with_tool_calls(reason)
    } else {
        map_gemini_finish_reason(reason)
    }
}

const SIGNATURE_KEYS: [&str; 2] = ["thoughtSignature", "thought_signature"];
/// A call's arguments and a tool's result: the caller's data, never read
/// for signatures whatever keys they hold.
const PAYLOAD_KEYS: [&str; 3] = ["args", "response", "arguments"];

/// The thought signatures a client hands back, resolved for
/// `provider_key`, the key an attempt dispatches to: a value this ingress
/// tagged ([`tag_signatures`]) goes back as the original signature to the
/// key that issued it. Another key refuses that signature, so there the
/// first `functionCall` part of a turn gets Google's placeholder and every
/// other part loses it. An untagged signature goes as it is.
pub(crate) fn with_signatures_for<'a>(body: &'a Value, provider_key: &str) -> Cow<'a, Value> {
    if !has_tagged_signature(body) {
        return Cow::Borrowed(body);
    }
    let mut body = body.clone();
    resolve_tagged_signatures(&mut body, provider_key);
    Cow::Owned(body)
}

/// A request body a configured passthrough route relays, with the tagged
/// thought signatures in it resolved for the route's provider key (`""`
/// when the caller's own credential stands in for it) as
/// [`with_signatures_for`] does: in every list of Gemini `parts`, and in
/// every list of Chat Completions `tool_calls`. `None` when it carries
/// none, so the body keeps its bytes.
pub(crate) fn passthrough_body(body: &[u8], provider_key: &str) -> Option<Vec<u8>> {
    let marker = aisix_gateway::tool_calls::TAGGED_THOUGHT_SIGNATURE_PREFIX.as_bytes();
    if !body.windows(marker.len()).any(|w| w == marker) {
        return None;
    }
    let mut value: Value = serde_json::from_slice(body).ok()?;
    resolve_tagged_signatures(&mut value, provider_key)
        .then(|| serde_json::to_vec(&value).ok())
        .flatten()
}

fn has_tagged_signature(value: &Value) -> bool {
    match value {
        Value::Object(obj) => obj.iter().any(|(key, v)| {
            if SIGNATURE_KEYS.contains(&key.as_str()) {
                v.as_str().is_some_and(|s| {
                    aisix_gateway::tool_calls::untag_thought_signature(s).is_some()
                })
            } else {
                !PAYLOAD_KEYS.contains(&key.as_str()) && has_tagged_signature(v)
            }
        }),
        Value::Array(items) => items.iter().any(has_tagged_signature),
        _ => false,
    }
}

/// Resolve every tagged signature under `value`; whether anything changed.
fn resolve_tagged_signatures(value: &mut Value, provider_key: &str) -> bool {
    let mut changed = false;
    match value {
        Value::Object(obj) => {
            if let Some(Value::Array(parts)) = obj.get_mut("parts") {
                changed |= resolve_parts(parts, provider_key);
            }
            if let Some(Value::Array(calls)) = obj.get_mut("tool_calls") {
                changed |= aisix_gateway::tool_calls::resolve_tagged_thought_signatures_in_calls(
                    calls,
                    provider_key,
                );
            }
            for (key, child) in obj.iter_mut() {
                if !PAYLOAD_KEYS.contains(&key.as_str()) {
                    changed |= resolve_tagged_signatures(child, provider_key);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                changed |= resolve_tagged_signatures(item, provider_key);
            }
        }
        _ => {}
    }
    changed
}

/// One turn's parts.
fn resolve_parts(parts: &mut [Value], provider_key: &str) -> bool {
    use aisix_gateway::tool_calls::{replayed_tagged_signature, ReplayedSignature};
    let mut changed = false;
    let mut calls = 0;
    for part in parts {
        let first_call = if part
            .get("functionCall")
            .or(part.get("function_call"))
            .is_some()
        {
            calls += 1;
            calls == 1
        } else {
            false
        };
        let Some(part) = part.as_object_mut() else {
            continue;
        };
        for key in SIGNATURE_KEYS {
            let Some(value) = part.get(key).and_then(Value::as_str) else {
                continue;
            };
            match replayed_tagged_signature(value, provider_key) {
                ReplayedSignature::Untagged => continue,
                ReplayedSignature::Restored(signature) => {
                    part.insert(key.into(), signature.into());
                }
                ReplayedSignature::Foreign if first_call => {
                    part.insert(
                        key.into(),
                        aisix_gateway::tool_calls::PLACEHOLDER_THOUGHT_SIGNATURE.into(),
                    );
                }
                ReplayedSignature::Foreign => {
                    part.remove(key);
                }
            }
            changed = true;
        }
    }
    changed
}

/// Every `thoughtSignature` in a candidate, tagged with the provider key
/// that issued it, so a replay can tell which key's upstream will accept
/// it ([`with_signatures_for`]).
fn tag_signatures(candidate: &mut Value, provider_key: &str) {
    let Some(origin) = aisix_gateway::tool_calls::thought_signature_origin(provider_key) else {
        return;
    };
    let parts = candidate
        .pointer_mut("/content/parts")
        .and_then(Value::as_array_mut);
    for part in parts.into_iter().flatten() {
        if let Some(Value::String(signature)) = part.get_mut("thoughtSignature") {
            if let Some(tagged) =
                aisix_gateway::tool_calls::tag_thought_signature_with_origin(signature, &origin)
            {
                *signature = tagged;
            }
        }
    }
}

pub(crate) async fn chat(
    ctx: &BridgeContext,
    body: &Value,
    platform: Option<&dyn Bridge>,
) -> Result<ChatResponse, BridgeError> {
    let resp = send(
        ctx,
        with_signatures_for(body, &ctx.provider_key_id),
        false,
        platform,
    )
    .await?;
    let header_tier = gemini_header_service_tier(resp.headers());
    let raw: Value = aisix_gateway::upstream_json(resp).await?;
    response(raw, &ctx.provider_key_id).map(|r| r.with_fallback_service_tier(header_tier))
}

fn response(mut raw: Value, provider_key: &str) -> Result<ChatResponse, BridgeError> {
    if let Some(e) = in_band_error(&mut raw) {
        return Err(e);
    }
    if let Some(candidates) = raw.get_mut("candidates").and_then(Value::as_array_mut) {
        for candidate in candidates {
            tag_signatures(candidate, provider_key);
        }
    }
    let (usage, service_tier) = usage(&raw)?;
    let mut choices = raw
        .get_mut("candidates")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(position, candidate)| {
            let message = project(candidate);
            ChatChoice {
                index: candidate["index"].as_u64().unwrap_or(position as u64) as u32,
                finish_reason: finish(candidate, has_client_calls(candidate)),
                message,
                logprobs: None,
            }
        });
    let first = choices.next();
    let more_choices = choices.collect();
    let (mut message, finish_reason) =
        first
            .map(|c| (c.message, c.finish_reason))
            .unwrap_or_else(|| {
                (
                    ChatMessage::assistant(""),
                    if raw.pointer("/promptFeedback/blockReason").is_some() {
                        FinishReason::ContentFilter
                    } else {
                        FinishReason::Stop
                    },
                )
            });
    let id = raw["responseId"].as_str().unwrap_or_default().to_owned();
    let model = raw["modelVersion"].as_str().unwrap_or_default().to_owned();
    message.extra.insert(FRAME.into(), raw);
    Ok(ChatResponse {
        id,
        model,
        message,
        more_choices,
        finish_reason,
        logprobs: None,
        usage: usage.unwrap_or_default(),
        service_tier,
    })
}

/// Drop the token log probabilities a native candidate carries once an
/// output rewrite changed its text: on a streamed chunk's candidate, or on
/// candidate `position` of a response's frame. A no-op elsewhere.
pub(crate) fn drop_native_logprobs(extra: &mut serde_json::Map<String, Value>, position: usize) {
    if let Some(candidate) = extra.get_mut(CANDIDATE) {
        if let Some(c) = candidate.as_object_mut() {
            c.remove("logprobsResult");
        }
    } else if let Some(c) = extra
        .get_mut(FRAME)
        .and_then(|f| f.get_mut("candidates"))
        .and_then(|c| c.get_mut(position))
        .and_then(Value::as_object_mut)
    {
        c.remove("logprobsResult");
    }
}

pub(crate) fn render_response(resp: &ChatResponse) -> Value {
    let mut frame = resp.message.extra[FRAME].clone();
    if let Some(candidates) = frame.get_mut("candidates").and_then(Value::as_array_mut) {
        for (candidate, msg) in candidates.iter_mut().zip(resp.messages()) {
            restore(
                candidate,
                msg.content.as_deref().unwrap_or_default(),
                msg.extra
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                msg.extra
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or_default(),
            );
        }
    }
    frame
}

pub(crate) async fn chat_stream(
    ctx: &BridgeContext,
    body: &Value,
    platform: Option<&dyn Bridge>,
) -> Result<ChatChunkStream, BridgeError> {
    let resp = send(
        ctx,
        with_signatures_for(body, &ctx.provider_key_id),
        true,
        platform,
    )
    .await?;
    let provider_key = ctx.provider_key_id.clone();
    let tier = gemini_header_service_tier(resp.headers());
    let mut end = gemini_chat::StreamEnd::for_response(&resp);
    let mut bytes = aisix_gateway::upstream_sse_stream(resp);
    let stream = async_stream::try_stream! {
        let mut decoder = SseDecoder::new();
        let mut next_tool = HashMap::new();
        loop {
            let item = bytes.next().await;
            let eof = item.is_none();
            let events = match item {
                Some(Ok(chunk)) => decoder.feed(chunk.as_ref()),
                Some(Err(err)) if end.tolerates(&err, &decoder) => break,
                Some(Err(err)) => Err(BridgeError::http_transport(&err))?,
                None => decoder.finish().map(|e| e.into_iter().collect()),
            }.map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?;
            for event in events {
                let SseEvent::Data(data) = event else {continue};
                let raw: Value = serde_json::from_str(&data)
                    .map_err(|e| BridgeError::UpstreamDecode(format!("Gemini SSE data: {e}")))?;
                end.observe(&data);
                for chunk in chunks(raw, &mut next_tool, &provider_key)? {
                    yield chunk.with_fallback_service_tier(&tier);
                }
            }
            if eof {break;}
        }
    };
    Ok(Box::pin(stream))
}

fn chunks(
    mut frame: Value,
    next_tool: &mut HashMap<u32, (u64, bool)>,
    provider_key: &str,
) -> Result<Vec<ChatChunk>, BridgeError> {
    if let Some(err) = in_band_error(&mut frame) {
        return Err(err);
    }
    let (usage, tier) = usage(&frame)?;
    let base = ChatChunk {
        id: frame["responseId"].as_str().unwrap_or_default().to_owned(),
        model: frame["modelVersion"]
            .as_str()
            .unwrap_or_default()
            .to_owned(),
        choice_index: 0,
        delta: ChatDelta::default(),
        finish_reason: None,
        logprobs: None,
        usage: None,
        accounting_usage: None,
        service_tier: tier.clone(),
    };
    let mut out = Vec::new();
    if let Some(candidates) = frame.get_mut("candidates").and_then(Value::as_array_mut) {
        for (position, mut candidate) in std::mem::take(candidates).into_iter().enumerate() {
            tag_signatures(&mut candidate, provider_key);
            let mut chunk = base.clone();
            chunk.choice_index = candidate["index"].as_u64().unwrap_or(position as u64) as u32;
            let mut msg = project(&mut candidate);
            let calls = msg.extra.remove("tool_calls").and_then(|v| match v {
                Value::Array(calls) => Some(calls),
                _ => None,
            });
            let saw_call = has_client_calls(&candidate);
            if saw_call {
                next_tool.entry(chunk.choice_index).or_default().1 = true;
            }
            chunk.finish_reason = candidate["finishReason"].as_str().map(|_| {
                finish(
                    &candidate,
                    next_tool
                        .get(&chunk.choice_index)
                        .is_some_and(|(_, saw)| *saw),
                )
            });
            chunk.delta.content = msg.content;
            chunk.delta.reasoning_content =
                msg.extra.remove("reasoning_content").and_then(|v| match v {
                    Value::String(s) => Some(s),
                    _ => None,
                });
            chunk.delta.tool_calls = calls.map(|mut calls| {
                let (index, _) = next_tool.entry(chunk.choice_index).or_default();
                for call in &mut calls {
                    call["index"] = (*index).into();
                    *index += 1;
                }
                calls
            });
            chunk.delta.extra.insert(CANDIDATE.into(), candidate);
            out.push(chunk);
        }
    }
    if out.is_empty() {
        out.push(base);
    }
    let last = out.last_mut().expect("at least one chunk per Gemini frame");
    last.usage = usage;
    last.delta.extra.insert(FRAME.into(), frame);
    Ok(out)
}

/// Make `front`, the first part of `rest`'s text split off for an earlier
/// release, render as a frame of its own: a candidate with `rest`'s index,
/// role and answer-text parts only, in a frame naming the response. `rest`
/// keeps everything else — finish reason, thoughts, tool calls, metadata.
pub(crate) fn split_front(front: &mut ChatChunk, rest: &ChatChunk) {
    let Some(candidate) = rest.delta.extra.get(CANDIDATE) else {
        return;
    };
    let parts: Vec<Value> = candidate
        .pointer("/content/parts")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|p| p["thought"] != true && p.get("text").is_some_and(Value::is_u64))
        .map(|p| json!({"text": p["text"]}))
        .collect();
    let mut content = json!({"parts": parts});
    if let Some(role) = candidate.pointer("/content/role") {
        content["role"] = role.clone();
    }
    let mut front_candidate = json!({"content": content});
    if let Some(index) = candidate.get("index") {
        front_candidate["index"] = index.clone();
    }
    let frame = rest.delta.extra.get(FRAME);
    let mut front_frame = json!({});
    for key in ["responseId", "modelVersion"] {
        if let Some(v) = frame.and_then(|f| f.get(key)) {
            front_frame[key] = v.clone();
        }
    }
    front.delta.extra.insert(CANDIDATE.into(), front_candidate);
    front.delta.extra.insert(FRAME.into(), front_frame);
}

#[derive(Default)]
pub(crate) struct ChunkRenderer {
    candidates: Vec<Value>,
}

impl ChunkRenderer {
    pub(crate) fn render(&mut self, chunk: &ChatChunk) -> Option<Value> {
        let delta = &chunk.delta;
        if let Some(mut candidate) = delta.extra.get(CANDIDATE).cloned() {
            restore(
                &mut candidate,
                delta.content.as_deref().unwrap_or_default(),
                delta.reasoning_content.as_deref().unwrap_or_default(),
                delta.tool_calls.as_deref().unwrap_or_default(),
            );
            self.candidates.push(candidate);
        }
        let mut frame = delta.extra.get(FRAME)?.clone();
        if !self.candidates.is_empty() {
            frame["candidates"] = std::mem::take(&mut self.candidates).into();
        }
        Some(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tool_result_payload_keeps_a_signature_like_field() {
        let tagged = aisix_gateway::tool_calls::tag_thought_signature("c2ln", "pk").unwrap();
        let body = json!({"contents": [{"role": "user", "parts": [{"functionResponse": {
            "name": "f",
            "response": {"parts": [{"text": "x", "thoughtSignature": tagged}]}
        }}]}]});
        assert!(matches!(
            with_signatures_for(&body, "other"),
            Cow::Borrowed(_)
        ));
        assert_eq!(passthrough_body(body.to_string().as_bytes(), "other"), None);
    }

    #[test]
    fn invalid_native_usage_metadata_retains_only_the_parse_reason() {
        let frame = serde_json::json!({"usageMetadata": {"promptTokenCount": "diagnostic marker"}});
        let Err(err) = usage(&frame) else {
            panic!("expected an upstream decode failure");
        };
        let diagnostic = err.to_string();
        assert_eq!(err.error_type(), "upstream_decode_error");
        assert!(diagnostic
            .contains("Gemini usageMetadata: JSON data does not match the expected shape"));
        assert!(!diagnostic.contains("diagnostic marker"));
    }
}
