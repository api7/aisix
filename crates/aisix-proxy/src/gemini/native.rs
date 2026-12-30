//! Google AI Studio's generateContent wire, also used by streamGenerateContent,
//! and the same wire on a platform's own Gemini routes (Gemini on Vertex AI).
//! <https://ai.google.dev/api/generate-content>

use std::{borrow::Cow, collections::HashMap, time::Instant};

use aisix_core::{ApiSurface, ProviderKey};
use aisix_gateway::sse::SseFrameSplitter;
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
    ChatFormat, ChatMessage, ChatResponse, FinishReason, GeminiAction, ServiceTier, SseEvent,
    UpstreamErrorView, UpstreamHeaderContext, UpstreamWire, UsageStats,
};
use aisix_provider_openai::overrides::{
    apply_default_body_fields, apply_drop_params, apply_gemini_param_constraints,
    apply_param_renames,
};
use async_trait::async_trait;
use axum::http::{header, HeaderMap, HeaderValue};
use futures::StreamExt;
use serde_json::{json, Value};
use url::Url;

use crate::json_splice::PathSeg;

const WIRE_PROTOCOL: &str = "gemini";

fn base_url(pk: &ProviderKey) -> Result<Url, BridgeError> {
    let base = crate::dispatch::resolve_base_url_for(pk, ApiSurface::Gemini)
        .map_err(|e| BridgeError::InvalidUpstreamConfig(e.to_string()))?;
    Url::parse(&base)
        .map_err(|e| BridgeError::InvalidUpstreamConfig(format!("invalid Gemini base URL: {e}")))
}

fn endpoint(pk: &ProviderKey, model: &str, action: GeminiAction) -> Result<Url, BridgeError> {
    let mut url = base_url(pk)?;
    let method = action.method();
    url.path_segments_mut()
        .map_err(|_| BridgeError::InvalidUpstreamConfig("invalid Gemini base URL".into()))?
        .pop_if_empty()
        .push("models")
        .push(&format!("{}:{method}", model_id(model)));
    if action == GeminiAction::Stream {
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
    let path = format!("{}/v1beta/decisions", host_root(url.path()));
    url.set_path(&path);
    Ok(url)
}

/// The path in front of the API version in a Google AI base URL.
fn host_root(path: &str) -> &str {
    let path = path.trim_end_matches('/');
    [
        "/v1beta/decisions",
        "/v1beta/openai",
        "/v1beta",
        "/v1alpha",
        "/v1",
    ]
    .into_iter()
    .find_map(|suffix| path.strip_suffix(suffix))
    .unwrap_or(path)
}

/// Google AI Studio's API host.
pub(crate) const AI_STUDIO_HOST: &str = "generativelanguage.googleapis.com";

/// Set `pk`'s Gemini API base to the native root of `base`, a Google AI
/// Studio URL naming the OpenAI-compatible path.
pub(crate) fn address_ai_studio(pk: &mut ProviderKey, base: &Url) {
    let mut root = base.clone();
    let path = crate::dispatch::gemini_api_root(base.path());
    if path.ends_with("/v1alpha") {
        root.set_path(path);
    } else {
        root.set_path(&format!("{}/v1beta", host_root(path)));
    }
    pk.apis.get_or_insert_default().gemini = Some(aisix_core::ApiEndpoint {
        base: Some(root.into()),
    });
}

/// The bare id of an upstream model name, which Google's OpenAI-compatible
/// API also takes as the resource name `models/<id>`.
fn model_id(name: &str) -> &str {
    name.strip_prefix("models/").unwrap_or(name)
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

/// Every spelling `body` writes the field at the dot-separated `path` in,
/// whichever of its camelCase and snake_case names `path` uses.
fn written_paths(body: &Value, path: &str) -> Vec<String> {
    fn camel(name: &str) -> String {
        let mut words = name.split('_');
        let mut out = words.next().unwrap_or_default().to_owned();
        for word in words {
            let mut chars = word.chars();
            out.extend(chars.next().map(|c| c.to_ascii_uppercase()));
            out.push_str(chars.as_str());
        }
        out
    }
    let mut found = vec![(body, String::new())];
    for segment in path.split('.').map(camel) {
        let mut next = Vec::new();
        for (node, prefix) in found {
            for (key, value) in node.as_object().into_iter().flatten() {
                if camel(key) == segment {
                    let dot = if prefix.is_empty() { "" } else { "." };
                    next.push((value, format!("{prefix}{dot}{key}")));
                }
            }
        }
        found = next;
    }
    found.into_iter().map(|(_, path)| path).collect()
}

/// `platform` is the bridge that serves the model on its own Gemini routes
/// (Gemini on Vertex AI); `None` sends to the provider key's Gemini API base.
async fn send(
    ctx: &BridgeContext,
    mut body: Cow<'_, Value>,
    action: GeminiAction,
    platform: Option<&dyn Bridge>,
) -> Result<reqwest::Response, BridgeError> {
    let streaming = action == GeminiAction::Stream;
    let pk = &ctx.provider_key;
    let model = upstream_model(ctx)?;
    let token_started = Instant::now();
    let (url, mut headers) = match platform {
        Some(platform) => {
            let (url, mut headers) = platform.gemini_generate_content_route(ctx, action).await?;
            forward_client_headers(&mut headers, &ctx.header_ctx());
            (url, headers)
        }
        None => {
            crate::attribution::note_egress_protocol(
                &ctx.model_id,
                &ctx.provider_key_id,
                WIRE_PROTOCOL,
            );
            let key = crate::dispatch::require_api_key(pk, &ctx.model)
                .map_err(|e| BridgeError::InvalidUpstreamConfig(e.to_string()))?;
            (
                EndpointUrl::Parsed(endpoint(pk, model, action)?),
                request_headers(key, &ctx.request_id, &ctx.header_ctx())?,
            )
        }
    };
    // A platform's route includes its access token.
    let deadline = ctx
        .deadline
        .map(|d| d.saturating_sub(token_started.elapsed()));
    if let Some(overrides) = pk.request.as_ref().filter(|r| r.rewrites_body()) {
        let body = body.to_mut();
        // Google takes a field under its camelCase and its snake_case name,
        // so an override names both.
        let renames = overrides
            .param_renames
            .iter()
            .flat_map(|(from, to)| {
                written_paths(body, from)
                    .into_iter()
                    .map(move |from| (from, to.clone()))
            })
            .collect();
        apply_param_renames(body, &renames);
        if let Some(constraints) = &overrides.param_constraints {
            apply_gemini_param_constraints(body, constraints);
        }
        let mut defaults = overrides.default_body_fields.clone();
        defaults.retain(|name, _| written_paths(body, name).is_empty());
        apply_default_body_fields(body, &defaults);
        let drops: Vec<String> = overrides
            .drop_params
            .iter()
            .flat_map(|path| written_paths(body, path))
            .collect();
        apply_drop_params(body, &drops);
    }
    // After the overrides, which name generateContent's own fields.
    if action == GeminiAction::CountTokens {
        body = Cow::Owned(count_body(body.into_owned(), model, platform.is_some()));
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
        if let Some(deadline) = deadline {
            request = request.timeout(deadline);
        }
    }
    let prepared = headroom::prepare(request, Wire::Gemini, model).await?;
    let connect = if streaming { ctx.deadline } else { None };
    let mut resp =
        crate::stream_timeout::send_prepared(prepared, connect.and(deadline), Instant::now())
            .await?;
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
        let (response, legacy) = send_chat(req, ctx, GeminiAction::Generate, None).await?;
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
        let (response, legacy) = send_chat(req, ctx, GeminiAction::Stream, None).await?;
        let stream = gemini_chat::stream_response(
            response,
            model,
            gemini_chat::ResponseSource::GeminiApi,
            &ctx.provider_key_id,
        );
        Ok(legacy.reply_stream(stream))
    }
}

/// OpenAI's `service_tier` as the Gemini API's `serviceTier`, which has no
/// value for `auto` and `scale`.
/// <https://ai.google.dev/gemini-api/docs/flex-inference>
fn service_tier(req: &ChatFormat) -> Result<Option<&'static str>, BridgeError> {
    match req.extra.get("service_tier") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(tier)) => Ok(match tier.as_str() {
            "flex" => Some("flex"),
            "priority" => Some("priority"),
            "default" | "standard" => Some("standard"),
            _ => None,
        }),
        Some(_) => Err(BridgeError::InvalidRequest(
            "service_tier must be a string".into(),
        )),
    }
}

async fn send_chat(
    req: Cow<'_, ChatFormat>,
    ctx: &BridgeContext,
    action: GeminiAction,
    platform: Option<&dyn Bridge>,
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
    let mut body = gemini_chat::build_request(&req, &fetched, &ctx.provider_key_id)?;
    // The Gemini API's own field; a platform names the tier elsewhere.
    if platform.is_none() && action != GeminiAction::CountTokens {
        if let Some(tier) = service_tier(&req)? {
            body["serviceTier"] = tier.into();
        }
    }
    drop(fetched);
    drop(req);
    let response = send(&charged, Cow::Owned(body), action, platform)
        .await
        .map_err(without_native_body)?;
    Ok((response, legacy))
}

/// `err` for a caller of another API: Google's own error body is relayed to
/// a Gemini caller only, and with it an upstream `5xx` as sent.
fn without_native_body(mut err: BridgeError) -> BridgeError {
    if let BridgeError::UpstreamStatus {
        parsed: Some(view), ..
    }
    | BridgeError::UpstreamInBand {
        parsed: Some(view), ..
    } = &mut err
    {
        view.native_body = None;
    }
    err
}

/// The countTokens body asking about the generateContent request `request`.
/// The Gemini API takes anything beyond `contents` only inside
/// `generateContentRequest`, which names its model; Vertex AI takes the
/// counted fields at the top level and refuses every other one.
/// <https://ai.google.dev/api/tokens#method:-models.counttokens>
/// <https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/count-tokens>
fn count_body(mut request: Value, model: &str, vertex: bool) -> Value {
    let Some(fields) = request.as_object_mut() else {
        return request;
    };
    if vertex {
        fields.retain(|name, _| {
            matches!(
                name.as_str(),
                "contents"
                    | "systemInstruction"
                    | "system_instruction"
                    | "tools"
                    | "generationConfig"
                    | "generation_config"
            )
        });
        return request;
    }
    fields.insert("model".into(), format!("models/{}", model_id(model)).into());
    json!({"generateContentRequest": request})
}

/// Count `request`, a generateContent body, on the upstream's own
/// `:countTokens`, and return the upstream's answer. See
/// [`send`] for `platform`.
pub(crate) async fn count(
    ctx: &BridgeContext,
    request: &Value,
    platform: Option<&dyn Bridge>,
) -> Result<Value, BridgeError> {
    let request = with_signatures_for(request, &ctx.provider_key_id);
    counted(send(ctx, request, GeminiAction::CountTokens, platform).await?)
        .await
        .map(|(_, answer)| answer)
}

/// [`count`] for a chat request, through the conversion [`send_chat`] takes.
pub(crate) async fn count_chat(
    req: Cow<'_, ChatFormat>,
    ctx: &BridgeContext,
    platform: Option<&dyn Bridge>,
) -> Result<u64, BridgeError> {
    let (response, _) = send_chat(req, ctx, GeminiAction::CountTokens, platform).await?;
    counted(response)
        .await
        .map(|(tokens, _)| tokens)
        .map_err(without_native_body)
}

async fn counted(response: reqwest::Response) -> Result<(u64, Value), BridgeError> {
    let response = aisix_gateway::tap_upstream_response(response);
    let mut answer: Value = aisix_gateway::upstream_json(response).await?;
    if let Some(err) = in_band_error(&mut answer) {
        return Err(err);
    }
    let tokens = answer
        .get("totalTokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            BridgeError::UpstreamDecode("countTokens answer carries no totalTokens".into())
        })?;
    Ok((tokens, answer))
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

// What a candidate says, for the output policy, usage estimates and
// telemetry: its text, its reasoning and its tool calls. The client gets the
// upstream's own bytes; a policy rewrite is spliced into them.
fn project(candidate: &Value) -> ChatMessage {
    let mut message = ChatMessage::assistant("");
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    for part in parts(candidate) {
        if let Some(s) = part.get("text").and_then(Value::as_str) {
            if part["thought"] == true {
                reasoning.push_str(s);
            } else {
                text.push_str(s);
            }
        }
        // Native code execution is a server tool. Each source/result string
        // needs its own rewritable argument slot, separate from prose.
        if let Some((key, child)) = super::request::execution_slot(part) {
            calls.push(
                json!({"type":"function","function":{"arguments":part[key][child].to_string()}}),
            );
        }
        if let Some(call) = part.get("functionCall") {
            calls.push(json!({"type":"function", "function":{
                "name":call.get("name"), "arguments":call.get("args").map(Value::to_string)
            }}));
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

fn parts(candidate: &Value) -> &[Value] {
    candidate
        .pointer("/content/parts")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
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
                    part.shift_remove(key);
                }
            }
            changed = true;
        }
    }
    changed
}

/// `"thoughtSignature"`, as it appears in a payload that carries one.
const SIGNATURE_KEY: &[u8] = b"\"thoughtSignature\"";

/// Whether `path` is a `thoughtSignature` of a candidate's part.
fn is_part_signature(path: &[PathSeg]) -> bool {
    matches!(path, [c, PathSeg::Index(_), content, parts, PathSeg::Index(_), sig]
        if c.is_key("candidates") && content.is_key("content") && parts.is_key("parts")
            && sig.is_key("thoughtSignature"))
}

/// A response payload with every part's `thoughtSignature` tagged with the
/// provider key that issued it, so a replay can tell which key's upstream
/// will accept it ([`with_signatures_for`]). `None` when nothing changed.
fn tag_signatures(payload: &[u8], origin: Option<&str>) -> Option<Vec<u8>> {
    let origin = origin?;
    if !payload
        .windows(SIGNATURE_KEY.len())
        .any(|w| w == SIGNATURE_KEY)
    {
        return None;
    }
    crate::json_splice::rewrite_string_values(payload, is_part_signature, |signature| {
        aisix_gateway::tool_calls::tag_thought_signature_with_origin(signature, origin)
    })
    .ok()
    .flatten()
}

/// A non-streamed response: the body as the client receives it (the
/// upstream's bytes with their signatures tagged), and what it says.
pub(crate) async fn chat(
    ctx: &BridgeContext,
    body: &Value,
    platform: Option<&dyn Bridge>,
) -> Result<(ChatResponse, Vec<u8>), BridgeError> {
    let resp = send(
        ctx,
        with_signatures_for(body, &ctx.provider_key_id),
        GeminiAction::Generate,
        platform,
    )
    .await?;
    let header_tier = gemini_header_service_tier(resp.headers());
    let raw = aisix_gateway::upstream_body(resp)
        .await
        .map_err(|e| aisix_gateway::upstream_body_read_error(&e))?;
    let value: Value = serde_json::from_slice(&raw)
        .map_err(|_| BridgeError::UpstreamDecode("error decoding response body".to_string()))?;
    let response = response(value)?.with_fallback_service_tier(header_tier);
    let origin = aisix_gateway::tool_calls::thought_signature_origin(&ctx.provider_key_id);
    let raw = tag_signatures(&raw, origin.as_deref()).unwrap_or_else(|| raw.to_vec());
    Ok((response, raw))
}

fn response(mut raw: Value) -> Result<ChatResponse, BridgeError> {
    if let Some(e) = in_band_error(&mut raw) {
        return Err(e);
    }
    let (usage, service_tier) = usage(&raw)?;
    let mut choices = raw
        .get("candidates")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(position, candidate)| ChatChoice {
            provider_fields: Default::default(),
            index: candidate["index"].as_u64().unwrap_or(position as u64) as u32,
            finish_reason: finish(candidate, has_client_calls(candidate)),
            message: project(candidate),
            logprobs: None,
        });
    let first = choices.next();
    let more_choices = choices.collect();
    let (message, finish_reason) =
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
    Ok(ChatResponse {
        provider_fields: Default::default(),
        id: raw["responseId"].as_str().unwrap_or_default().to_owned(),
        model: raw["modelVersion"].as_str().unwrap_or_default().to_owned(),
        message,
        more_choices,
        finish_reason,
        logprobs: None,
        usage: usage.unwrap_or_default(),
        service_tier,
    })
}

/// What describes a candidate's tokens, gone once a mask rewrote its text.
pub(crate) const LOGPROBS_KEYS: &[&str] = &["logprobsResult", "avgLogprobs"];

/// Whether `path` is the text a candidate's search grounding quotes from its
/// answer. A candidate a mask rewrote loses it: it repeats the answer as it
/// was. Its offsets and sources stay.
fn is_grounding_text(path: &[PathSeg]) -> Option<usize> {
    match path {
        [c, PathSeg::Index(i), meta, supports, PathSeg::Index(_), segment, text]
            if c.is_key("candidates")
                && meta.is_key("groundingMetadata")
                && supports.is_key("groundingSupports")
                && segment.is_key("segment")
                && text.is_key("text") =>
        {
            Some(*i)
        }
        _ => None,
    }
}

/// The frames of `raw` without the grounding text ([`is_grounding_text`]) of
/// each candidate `rewritten` names by its index.
pub(crate) fn drop_grounding_text(raw: Vec<u8>, rewritten: impl Fn(&str) -> bool) -> Vec<u8> {
    let mentions = b"\"groundingSupports\"";
    if !raw.windows(mentions.len()).any(|w| w == mentions) {
        return raw;
    }
    crate::model_echo::splice_sse_buffer(&raw, |payload| {
        let frame: Value = serde_json::from_slice(payload).ok()?;
        crate::json_splice::remove_members(payload, |p| {
            is_grounding_text(p).is_some_and(|c| rewritten(&candidate_key(&frame, c)))
        })
        .ok()
        .flatten()
    })
}

/// The text channel of the candidate at position `c` of a frame.
fn candidate_key(frame: &Value, c: usize) -> String {
    frame["candidates"][c]["index"]
        .as_u64()
        .unwrap_or(c as u64)
        .to_string()
}

fn part_path(candidate: usize, part: usize, rest: &[&str]) -> Vec<PathSeg> {
    let mut path = vec![
        PathSeg::Key("candidates".into()),
        PathSeg::Index(candidate),
        PathSeg::Key("content".into()),
        PathSeg::Key("parts".into()),
        PathSeg::Index(part),
    ];
    path.extend(rest.iter().map(|k| PathSeg::Key((*k).to_owned())));
    path
}

/// The replacements that turn a tool argument `was`, at `path`, into `now`:
/// each masked value alone, or the whole argument when a key repeats in the
/// document (`repeats`), which the masking read one value of.
fn argument_edits(
    path: Vec<PathSeg>,
    was: &Value,
    now: &Value,
    repeats: bool,
) -> Vec<(Vec<PathSeg>, String)> {
    if repeats {
        vec![(path, now.to_string())]
    } else {
        crate::json_splice::edits(path, was, now)
    }
}

/// A rewritten tool argument: the masked document, or the masked text as a
/// string when it no longer parses.
fn argument_value(encoded: &str) -> Value {
    serde_json::from_str(encoded).unwrap_or_else(|_| Value::from(encoded))
}

/// The body a client receives for a non-streamed response: `raw` as
/// [`chat`] returned it, with what the output policy rewrote in `resp`
/// spliced into it. A candidate's answer text is spread back over the
/// parts that carried it, and that candidate loses its log probabilities and
/// the answer text its grounding quotes;
/// a rewritten tool argument replaces the value it came from. Every other
/// byte is the upstream's.
pub(crate) fn render_body(raw: Vec<u8>, resp: &ChatResponse) -> Vec<u8> {
    let Ok(frame) = serde_json::from_slice::<Value>(&raw) else {
        return raw;
    };
    let candidates = frame
        .get("candidates")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let mut texts: Vec<(Vec<PathSeg>, String)> = Vec::new();
    let mut values: Vec<(Vec<PathSeg>, String)> = Vec::new();
    let repeats = std::cell::OnceCell::new();
    let mut masked_arg = |path, was: &Value, now: &str| {
        let repeats = *repeats.get_or_init(|| crate::json_splice::repeats_a_key(&raw, &frame));
        values.extend(argument_edits(path, was, &argument_value(now), repeats));
    };
    let mut rewritten: Vec<usize> = Vec::new();
    for ((c, candidate), msg) in candidates.iter().enumerate().zip(resp.messages()) {
        let parts = parts(candidate);
        let sites: Vec<(usize, &str)> = parts
            .iter()
            .enumerate()
            .filter(|(_, p)| p["thought"] != true)
            .filter_map(|(j, p)| Some((j, p.get("text")?.as_str()?)))
            .collect();
        let was: Vec<&str> = sites.iter().map(|(_, t)| *t).collect();
        let now = msg.content.as_deref().unwrap_or_default();
        if was.concat() != now {
            rewritten.push(c);
            let pieces = crate::sse_window::distribute(&was, now);
            for ((j, old), new) in sites.iter().zip(pieces) {
                if *old != new {
                    texts.push((part_path(c, *j, &["text"]), new));
                }
            }
        }
        let mut calls = msg
            .extra
            .get("tool_calls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|call| call.pointer("/function/arguments").and_then(Value::as_str));
        for (j, part) in parts.iter().enumerate() {
            if let Some((key, child)) = super::request::execution_slot(part) {
                if let Some(Some(now)) = calls.next() {
                    let was = &part[key][child];
                    // As JSON text: a `str` compares equal to no object.
                    let sent = was.to_string();
                    if now != sent {
                        masked_arg(part_path(c, j, &[key, child]), was, now);
                    }
                }
            }
            if let Some(call) = part.get("functionCall") {
                if let (Some(args), Some(Some(now))) = (call.get("args"), calls.next()) {
                    let sent = args.to_string();
                    if now != sent {
                        masked_arg(part_path(c, j, &["functionCall", "args"]), args, now);
                    }
                }
            }
        }
    }
    if texts.is_empty() && values.is_empty() {
        return raw;
    }
    match splice_body(&raw, &texts, &values, &rewritten) {
        Ok(body) => body,
        // Never the unmasked bytes: the rewrite, in a document of our own.
        Err(_) => {
            let mut frame = frame;
            for (path, new) in texts {
                if let Some(slot) = value_at(&mut frame, &path) {
                    *slot = Value::from(new);
                }
            }
            for (path, new) in values {
                if let Some(slot) = value_at(&mut frame, &path) {
                    *slot = serde_json::from_str(&new).unwrap_or(Value::from(new));
                }
            }
            for c in rewritten {
                if let Some(candidate) = frame["candidates"][c].as_object_mut() {
                    for key in LOGPROBS_KEYS {
                        candidate.shift_remove(*key);
                    }
                    let supports = candidate
                        .get_mut("groundingMetadata")
                        .and_then(|m| m.get_mut("groundingSupports"))
                        .and_then(Value::as_array_mut);
                    for segment in supports
                        .into_iter()
                        .flatten()
                        .filter_map(|s| s.get_mut("segment")?.as_object_mut())
                    {
                        segment.shift_remove("text");
                    }
                }
            }
            frame.to_string().into_bytes()
        }
    }
}

fn value_at<'a>(value: &'a mut Value, path: &[PathSeg]) -> Option<&'a mut Value> {
    path.iter().try_fold(value, |v, seg| match seg {
        PathSeg::Key(k) => v.get_mut(k.as_str()),
        PathSeg::Index(i) => v.get_mut(*i),
    })
}

fn splice_body(
    raw: &[u8],
    texts: &[(Vec<PathSeg>, String)],
    values: &[(Vec<PathSeg>, String)],
    rewritten: &[usize],
) -> Result<Vec<u8>, crate::json_splice::SpliceError> {
    let mut out = raw.to_vec();
    if !texts.is_empty() {
        let at = std::cell::Cell::new(None);
        if let Some(b) = crate::json_splice::rewrite_string_values(
            &out,
            |p| {
                at.set(texts.iter().position(|(q, _)| q == p));
                at.get().is_some()
            },
            |_| at.get().map(|i| texts[i].1.clone()),
        )? {
            out = b;
        }
    }
    if !values.is_empty() {
        if let Some(b) = crate::json_splice::replace_values(&out, |p| {
            values.iter().find(|(q, _)| q == p).map(|(_, v)| v.clone())
        })? {
            out = b;
        }
    }
    if !rewritten.is_empty() {
        if let Some(b) = crate::json_splice::remove_members(&out, |p| {
            matches!(p, [c, PathSeg::Index(i), key]
                if c.is_key("candidates") && rewritten.contains(i)
                    && LOGPROBS_KEYS.iter().any(|k| key.is_key(k)))
                || is_grounding_text(p).is_some_and(|c| rewritten.contains(&c))
        })? {
            out = b;
        }
    }
    Ok(out)
}

/// One SSE frame of a native stream.
pub(crate) struct Frame {
    /// The frame as the client receives it: the upstream's bytes, with
    /// each thought signature tagged for the key that issued it.
    pub(crate) raw: Vec<u8>,
    /// What the frame reports, read as the chat relay reads a stream's
    /// chunks; none for a frame without data.
    pub(crate) chunks: Vec<ChatChunk>,
    /// Google's error, which the frame carries in place of a response.
    pub(crate) error: Option<BridgeError>,
}

pub(crate) type FrameStream =
    std::pin::Pin<Box<dyn futures::Stream<Item = Result<Frame, BridgeError>> + Send>>;

/// Stream a native response frame by frame, each as the upstream sent it.
pub(crate) async fn frames(
    ctx: &BridgeContext,
    body: &Value,
    platform: Option<&dyn Bridge>,
) -> Result<FrameStream, BridgeError> {
    let resp = send(
        ctx,
        with_signatures_for(body, &ctx.provider_key_id),
        GeminiAction::Stream,
        platform,
    )
    .await?;
    let origin = aisix_gateway::tool_calls::thought_signature_origin(&ctx.provider_key_id);
    let tier = gemini_header_service_tier(resp.headers());
    let mut end = gemini_chat::StreamEnd::for_response(&resp);
    let mut bytes = aisix_gateway::upstream_sse_stream(resp);
    let stream = async_stream::try_stream! {
        let mut splitter = SseFrameSplitter::new(aisix_gateway::sse::MAX_SSE_FRAME_BYTES);
        let mut next_tool = HashMap::new();
        loop {
            let item = bytes.next().await;
            let eof = item.is_none();
            let mut raws = Vec::new();
            let mut overflow = None;
            match item {
                Some(Ok(chunk)) => {
                    splitter.push(&chunk);
                    loop {
                        match splitter.next_frame() {
                            Ok(Some(frame)) => raws.push(frame),
                            Ok(None) => break,
                            Err(e) => {
                                overflow = Some(e);
                                break;
                            }
                        }
                    }
                }
                Some(Err(err)) if end.tolerates_at(&err, splitter.at_frame_boundary()) => break,
                Some(Err(err)) => Err(BridgeError::http_transport(&err))?,
                None => {
                    // A last frame the upstream never terminated goes out
                    // terminated, or a client would drop it.
                    let mut rest = splitter.take_rest();
                    if !rest.is_empty() {
                        if !rest.ends_with(b"\n") {
                            rest.push(b'\n');
                        }
                        rest.push(b'\n');
                        raws.push(rest);
                    }
                }
            }
            for raw in raws {
                let frame = read_frame(raw, &mut end, &mut next_tool, origin.as_deref(), &tier)?;
                let failed = frame.error.is_some();
                yield frame;
                if failed {
                    return;
                }
            }
            if let Some(e) = overflow {
                Err(BridgeError::UpstreamDecode(e.to_string()))?;
            }
            if eof {
                break;
            }
        }
    };
    Ok(Box::pin(stream))
}

fn read_frame(
    raw: Vec<u8>,
    end: &mut gemini_chat::StreamEnd,
    next_tool: &mut HashMap<u32, (u64, bool)>,
    origin: Option<&str>,
    tier: &Option<ServiceTier>,
) -> Result<Frame, BridgeError> {
    let Some(SseEvent::Data(data)) = aisix_gateway::sse::decode_event(&raw) else {
        // Google reports a failure inside a stream it already answered 200
        // as a plain JSON body, without `data:`.
        let error = aisix_gateway::bridge::in_band_error_body(&raw)
            .and_then(|mut body| in_band_error(&mut body));
        return Ok(Frame {
            raw,
            chunks: Vec::new(),
            error,
        });
    };
    let mut value: Value = serde_json::from_str(&data)
        .map_err(|e| BridgeError::UpstreamDecode(format!("Gemini SSE data: {e}")))?;
    end.observe(&data);
    if let Some(error) = in_band_error(&mut value) {
        return Ok(Frame {
            raw,
            chunks: Vec::new(),
            error: Some(error),
        });
    }
    let chunks = chunks(&value, next_tool)?
        .into_iter()
        .map(|c| c.with_fallback_service_tier(tier))
        .collect();
    let raw = crate::model_echo::splice_sse_frame(&raw, |payload| tag_signatures(payload, origin))
        .unwrap_or(raw);
    Ok(Frame {
        raw,
        chunks,
        error: None,
    })
}

fn chunks(
    frame: &Value,
    next_tool: &mut HashMap<u32, (u64, bool)>,
) -> Result<Vec<ChatChunk>, BridgeError> {
    let (usage, tier) = usage(frame)?;
    let base = ChatChunk {
        provider_fields: Default::default(),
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
    let candidates = frame.get("candidates").and_then(Value::as_array);
    for (position, candidate) in candidates.into_iter().flatten().enumerate() {
        let mut chunk = base.clone();
        chunk.choice_index = candidate["index"].as_u64().unwrap_or(position as u64) as u32;
        let mut msg = project(candidate);
        let calls = msg.extra.shift_remove("tool_calls").and_then(|v| match v {
            Value::Array(calls) => Some(calls),
            _ => None,
        });
        if has_client_calls(candidate) {
            next_tool.entry(chunk.choice_index).or_default().1 = true;
        }
        // As in the converted stream, these two mean the candidate goes on.
        let ended = candidate["finishReason"]
            .as_str()
            .is_some_and(|reason| !reason.is_empty() && reason != "FINISH_REASON_UNSPECIFIED");
        chunk.finish_reason = ended.then(|| {
            finish(
                candidate,
                next_tool
                    .get(&chunk.choice_index)
                    .is_some_and(|(_, saw)| *saw),
            )
        });
        chunk.delta.content = msg.content;
        chunk.delta.reasoning_content =
            msg.extra
                .shift_remove("reasoning_content")
                .and_then(|v| match v {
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
        out.push(chunk);
    }
    if out.is_empty() {
        // A blocked prompt is answered with no candidate at all.
        let mut chunk = base;
        if frame
            .pointer("/promptFeedback/blockReason")
            .is_some_and(|reason| !reason.is_null())
        {
            chunk.finish_reason = Some(FinishReason::ContentFilter);
        }
        out.push(chunk);
    }
    out.last_mut()
        .expect("at least one chunk per Gemini frame")
        .usage = usage;
    Ok(out)
}

/// What a native frame carries for an output guardrail window: each
/// candidate's answer text on a channel of its own (thoughts are never
/// read), and the text of any tool call it makes. Parts are not
/// re-split: a frame with answer text goes out whole, thoughts included.
pub(crate) fn frame_class(v: &Value) -> crate::sse_window::FrameClass {
    use crate::sse_window::{FrameClass, Logprobs, TextSlot, ToolPiece};
    let mut slots = Vec::new();
    // Every part arrives whole, so each name, argument object and code
    // execution text is one distinct text; only a `partialArgs` string
    // continues across frames.
    let mut tool = Vec::new();
    let mut thought = false;
    let mut reasoning = 0;
    let candidates = v.get("candidates").and_then(Value::as_array);
    for (c, candidate) in candidates.into_iter().flatten().enumerate() {
        let key = candidate_key(v, c);
        for (j, part) in parts(candidate).iter().enumerate() {
            if part["thought"] == true {
                thought = true;
                reasoning += part.get("text").and_then(Value::as_str).map_or(0, str::len);
                continue;
            }
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                slots.push(TextSlot {
                    key: key.clone(),
                    text: text.to_owned(),
                    path: part_path(c, j, &["text"]),
                    logprobs: Logprobs::Members {
                        at: vec![PathSeg::Key("candidates".into()), PathSeg::Index(c)],
                        keys: LOGPROBS_KEYS,
                    },
                    part: None,
                });
            }
            if let Some((key, child)) = super::request::execution_slot(part) {
                tool.push(match &part[key][child] {
                    Value::String(text) => ToolPiece::of(None, text.clone()),
                    other => ToolPiece::arguments(None, other.to_string()),
                });
            }
            if let Some(call) = part.get("functionCall") {
                tool.push(ToolPiece::name(
                    None,
                    call["name"].as_str().unwrap_or_default().to_owned(),
                ));
                if let Some(args) = call.get("args") {
                    tool.push(ToolPiece::arguments(None, args.to_string()));
                }
                partial_args_pieces(&key, call, &mut tool);
            }
        }
    }
    tool.retain(|t| !t.text.is_empty());
    match (slots.is_empty(), tool.is_empty()) {
        (true, false) if reasoning == 0 => FrameClass::Tool(tool),
        // A tool call beside thoughts keeps their bytes for the cap.
        (false, _) | (true, false) => FrameClass::Text {
            slots,
            tool,
            reasoning,
            echo: false,
        },
        (true, true) if thought => FrameClass::Reasoning(reasoning),
        _ => FrameClass::Other,
    }
}

/// The tool-call text a function call's `partialArgs` carry: its
/// arguments streamed value by value (Vertex AI's
/// `functionCallingConfig.streamFunctionCallArguments`). A `stringValue`
/// streamed in pieces (`willContinue: true`, ended by an empty piece
/// without it) joins across frames on its candidate and `jsonPath`. Once a
/// value is complete, the parameter names its `jsonPath` selects and a
/// `numberValue` are read on lines of their own, as a whole call's `args`
/// are read; an entry closing an object or array (`$.a{}`, `$.a[]`) adds
/// only its names.
/// <https://cloud.google.com/vertex-ai/generative-ai/docs/multimodal/function-calling#streaming-function-call-arguments>
fn partial_args_pieces(candidate: &str, call: &Value, out: &mut Vec<crate::sse_window::ToolPiece>) {
    use crate::sse_window::ToolPiece;
    for arg in partial_args(call) {
        let path = arg.get("jsonPath").and_then(Value::as_str).unwrap_or("");
        if let Some(text) = arg.get("stringValue").and_then(Value::as_str) {
            out.push(ToolPiece::of(
                format!("{candidate}/partialArgs/{path}"),
                text.to_owned(),
            ));
        }
        if arg.get("willContinue").and_then(Value::as_bool) == Some(true) {
            continue;
        }
        for label in partial_arg_labels(arg) {
            out.push(ToolPiece::label(label));
        }
    }
}

fn partial_args(call: &Value) -> impl Iterator<Item = &Value> {
    call.get("partialArgs")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

/// What a complete `partialArgs` entry carries that is judged but never
/// rewritten: the parameter names of its `jsonPath`, and its number or
/// boolean value.
fn partial_arg_labels(arg: &Value) -> Vec<String> {
    let mut labels = json_path_names(arg.get("jsonPath").and_then(Value::as_str).unwrap_or(""));
    if let Some(n) = arg.get("numberValue").filter(|n| n.is_number()) {
        labels.push(n.to_string());
    }
    labels
}

/// The member names a JSONPath (`$.a.b[0]['c']`) selects, in order; array
/// indices are not names. A trailing `{}` or `[]` marks the entry that
/// closes that object or array, and is not part of a name.
fn json_path_names(path: &str) -> Vec<String> {
    let mut names = Vec::new();
    let path = path
        .strip_suffix("{}")
        .or_else(|| path.strip_suffix("[]"))
        .unwrap_or(path);
    let mut rest = path.strip_prefix('$').unwrap_or(path);
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix('.') {
            let end = r.find(['.', '[']).unwrap_or(r.len());
            if end > 0 {
                names.push(r[..end].to_owned());
            }
            rest = &r[end..];
        } else if let Some(r) = rest.strip_prefix('[') {
            let quoted = r
                .chars()
                .next()
                .filter(|q| *q == '\'' || *q == '"')
                .and_then(|q| {
                    let inner = &r[1..];
                    let close = inner.find(q)?;
                    Some((&inner[..close], &inner[close + 1..]))
                });
            match quoted {
                Some((name, after)) => {
                    names.push(name.to_owned());
                    rest = after.strip_prefix(']').unwrap_or(after);
                }
                None => {
                    rest = r.find(']').map_or("", |end| &r[end + 1..]);
                }
            }
        } else {
            let end = rest.find(['.', '[']).unwrap_or(rest.len());
            names.push(rest[..end].to_owned());
            rest = &rest[end..];
        }
    }
    names
}

/// The `partialArgs` tool-call text of a response a relay reads whole by its
/// chat chunks, which carry none of it: each `stringValue` joined across the
/// frames that streamed it (keyed), and each name or number on its own (no
/// key).
#[derive(Default)]
pub(crate) struct PartialArgsText(Vec<(Option<String>, String)>);

impl PartialArgsText {
    /// The text to scan, one value per line.
    pub(crate) fn text(&self) -> String {
        let lines: Vec<&str> = self.0.iter().map(|(_, text)| text.as_str()).collect();
        lines.join("\n")
    }

    /// Offer each value as [`redact_frames`] does.
    pub(crate) fn offer(&self, chain: &dyn aisix_guardrails::Guardrail) {
        for (key, text) in &self.0 {
            if key.is_some() {
                let _ = chain.redact_output_text(text);
            } else {
                crate::redact::offer_label(chain, crate::redact::Direction::Output, text);
            }
        }
    }

    fn push(&mut self, piece: crate::sse_window::ToolPiece) {
        if piece.text.is_empty() {
            return;
        }
        match self.0.last_mut() {
            Some((key, text)) if key.is_some() && *key == piece.call => text.push_str(&piece.text),
            _ => self.0.push((piece.call, piece.text)),
        }
    }
}

/// Add the `partialArgs` of the native frames in `raw` to `text`.
pub(crate) fn push_partial_args_text(raw: &[u8], text: &mut PartialArgsText) {
    if !raw
        .windows(b"partialArgs".len())
        .any(|w| w == b"partialArgs")
    {
        return;
    }
    for payload in crate::redact::sse_frame_payloads(raw) {
        let Ok(v) = serde_json::from_str::<Value>(payload.trim()) else {
            continue;
        };
        let candidates = v.get("candidates").and_then(Value::as_array);
        for (c, candidate) in candidates.into_iter().flatten().enumerate() {
            let key = candidate["index"].as_u64().unwrap_or(c as u64).to_string();
            let mut pieces = Vec::new();
            for call in parts(candidate)
                .iter()
                .filter_map(|p| p.get("functionCall"))
            {
                partial_args_pieces(&key, call, &mut pieces);
            }
            for piece in pieces {
                text.push(piece);
            }
        }
    }
}

/// What a scan of the whole response reads of the native frames in `raw`: the
/// answer text, the tool calls, and the arguments streamed as `partialArgs`.
pub(crate) fn held_texts(
    raw: &[u8],
) -> (
    crate::chunk_window::ChoiceTexts,
    crate::chunk_window::ChoiceTexts,
    PartialArgsText,
) {
    let mut next_tool = HashMap::new();
    let mut held = Vec::new();
    for payload in crate::redact::sse_frame_payloads(raw) {
        if let Ok(v) = serde_json::from_str::<Value>(payload.trim()) {
            held.extend(chunks(&v, &mut next_tool).unwrap_or_default());
        }
    }
    let (content, calls) = crate::chunk_window::held_texts(&held);
    let mut partial = PartialArgsText::default();
    push_partial_args_text(raw, &mut partial);
    (content, calls, partial)
}

/// The answer text the frames of `raw` carry, in order.
pub(crate) fn frames_text(raw: &[u8]) -> String {
    crate::sse_window::split_frames(raw)
        .iter()
        .filter_map(|f| {
            let payload = crate::redact::frame_payload(f)?;
            serde_json::from_str::<Value>(payload.trim()).ok()
        })
        .flat_map(|v| match frame_class(&v) {
            crate::sse_window::FrameClass::Text { slots, .. } => {
                slots.into_iter().map(|s| s.text).collect()
            }
            _ => Vec::new(),
        })
        .collect()
}

/// Each candidate's answer text over the frames of `raw`, by its index.
fn candidate_texts(raw: &[u8]) -> HashMap<String, String> {
    let mut texts: HashMap<String, String> = HashMap::new();
    for frame in crate::redact::sse_frame_payloads(raw) {
        let Ok(v) = serde_json::from_str::<Value>(frame.trim()) else {
            continue;
        };
        if let crate::sse_window::FrameClass::Text { slots, .. } = frame_class(&v) {
            for slot in slots {
                texts.entry(slot.key).or_default().push_str(&slot.text);
            }
        }
    }
    texts
}

/// Mask the held frames of a native stream whole with `chain`'s output
/// rules: each candidate's answer text across the frames that carried it,
/// and each tool call's arguments or code as the chat relay masks them.
/// Thoughts are never read. `None` when nothing was masked.
pub(crate) fn redact_frames(
    chain: &dyn aisix_guardrails::Guardrail,
    raw: &[u8],
) -> Option<(Vec<u8>, crate::redact::RedactionCounts)> {
    if !chain.redacts_output() {
        return None;
    }
    let (out, mut counts) = match crate::sse_window::redact_frames(raw, frame_class, chain) {
        Some((out, counts)) => {
            let (was, now) = (candidate_texts(raw), candidate_texts(&out));
            let out = drop_grounding_text(out, |key| was.get(key) != now.get(key));
            (out, counts)
        }
        None => (raw.to_vec(), crate::redact::RedactionCounts::new()),
    };
    let mut partial = redact_partial_args(chain, &out, &mut counts).into_iter();
    let out = crate::model_echo::splice_sse_buffer(&out, |payload| {
        let frame: Value = serde_json::from_slice(payload).ok()?;
        let mut masked: Vec<(Vec<PathSeg>, String)> = Vec::new();
        let candidates = frame.get("candidates").and_then(Value::as_array);
        for (c, candidate) in candidates.into_iter().flatten().enumerate() {
            for (j, part) in parts(candidate).iter().enumerate() {
                if let Some(call) = part.get("functionCall") {
                    for (k, arg) in partial_args(call).enumerate() {
                        if arg.get("stringValue").and_then(Value::as_str).is_none() {
                            continue;
                        }
                        if let Some(Some(text)) = partial.next() {
                            let mut path = part_path(c, j, &["functionCall", "partialArgs"]);
                            path.push(PathSeg::Index(k));
                            path.push(PathSeg::Key("stringValue".into()));
                            masked.push((path, Value::from(text).to_string()));
                        }
                    }
                }
                let mut sites: Vec<(Vec<PathSeg>, &Value)> = Vec::new();
                if let Some((key, child)) = super::request::execution_slot(part) {
                    sites.push((part_path(c, j, &[key, child]), &part[key][child]));
                }
                if let Some(call) = part.get("functionCall") {
                    crate::redact::offer_tool_name(
                        chain,
                        crate::redact::Direction::Output,
                        call.get("name"),
                    );
                    if let Some(args) = call.get("args") {
                        sites.push((part_path(c, j, &["functionCall", "args"]), args));
                    }
                }
                for (path, was) in sites {
                    let mut value = was.clone();
                    let mut local = crate::redact::RedactionCounts::new();
                    crate::redact::redact_value_strings(
                        chain,
                        crate::redact::Direction::Output,
                        &mut value,
                        &mut local,
                    );
                    if !local.is_empty() {
                        crate::redact::merge_counts(&mut counts, local);
                        let repeats = crate::json_splice::repeats_a_key(payload, &frame);
                        masked.extend(argument_edits(path, was, &value, repeats));
                    }
                }
            }
        }
        if masked.is_empty() {
            return None;
        }
        crate::json_splice::replace_values(payload, |p| {
            masked.iter().find(|(q, _)| q == p).map(|(_, v)| v.clone())
        })
        .ok()
        .flatten()
    });
    (!counts.is_empty()).then_some((out, counts))
}

/// Mask the `partialArgs` string values of the native frames in `raw`: each
/// value whole across the frames that streamed it, a masked value written
/// whole into its first piece and every later piece emptied, as a chat
/// stream's masked arguments are placed. Every complete entry's labels
/// ([`partial_arg_labels`]) are judged, never rewritten. Returns, for each
/// `stringValue` piece in order, its rewrite (`None` when unchanged).
fn redact_partial_args(
    chain: &dyn aisix_guardrails::Guardrail,
    raw: &[u8],
    counts: &mut crate::redact::RedactionCounts,
) -> Vec<Option<String>> {
    if !raw
        .windows(b"partialArgs".len())
        .any(|w| w == b"partialArgs")
    {
        return Vec::new();
    }
    // Each piece's value, keyed by candidate, call and `jsonPath`; a call
    // starts at a `functionCall` naming its function.
    let mut pieces: Vec<((u64, usize, String), String)> = Vec::new();
    let mut calls: HashMap<u64, usize> = HashMap::new();
    let _ = crate::model_echo::splice_sse_buffer(raw, |payload| {
        let frame: Value = serde_json::from_slice(payload).ok()?;
        let candidates = frame.get("candidates").and_then(Value::as_array);
        for (c, candidate) in candidates.into_iter().flatten().enumerate() {
            let index = candidate["index"].as_u64().unwrap_or(c as u64);
            for call in parts(candidate)
                .iter()
                .filter_map(|p| p.get("functionCall"))
            {
                if call.get("name").is_some() {
                    *calls.entry(index).or_default() += 1;
                }
                let call_no = calls.get(&index).copied().unwrap_or(0);
                for arg in partial_args(call) {
                    let path = arg.get("jsonPath").and_then(Value::as_str).unwrap_or("");
                    if let Some(text) = arg.get("stringValue").and_then(Value::as_str) {
                        pieces.push(((index, call_no, path.to_owned()), text.to_owned()));
                    }
                    if arg.get("willContinue").and_then(Value::as_bool) != Some(true) {
                        for label in partial_arg_labels(arg) {
                            crate::redact::offer_label(
                                chain,
                                crate::redact::Direction::Output,
                                &label,
                            );
                        }
                    }
                }
            }
        }
        None
    });
    let mut out: Vec<Option<String>> = vec![None; pieces.len()];
    // The pieces of each value, values in the order they started.
    let mut values: Vec<Vec<usize>> = Vec::new();
    let mut started: HashMap<&(u64, usize, String), usize> = HashMap::new();
    for (i, (key, _)) in pieces.iter().enumerate() {
        let value = *started.entry(key).or_insert_with(|| {
            values.push(Vec::new());
            values.len() - 1
        });
        values[value].push(i);
    }
    for sites in values {
        let whole: String = sites.iter().map(|&i| pieces[i].1.as_str()).collect();
        if whole.is_empty() {
            continue;
        }
        let Some(r) = chain.redact_output_text(&whole) else {
            continue;
        };
        for (n, &i) in sites.iter().enumerate() {
            out[i] = Some(if n == 0 {
                r.text.clone()
            } else {
                String::new()
            });
        }
        crate::redact::merge_counts(counts, r.counts);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_without_a_gemini_base_is_addressed_from_its_api_base() {
        for (api_base, root, decisions) in [
            ("/v1beta/openai/chat/completions", "/v1beta", "/v1beta"),
            ("/v1beta/openai/", "/v1beta", "/v1beta"),
            ("/v1alpha/openai/embeddings", "/v1alpha", "/v1beta"),
            ("/shim/v1beta", "/shim/v1beta", "/shim/v1beta"),
            // No API version in front: a path of the operator's own.
            ("/shim/openai", "/shim/openai", "/shim/openai/v1beta"),
        ] {
            let pk: ProviderKey = serde_json::from_value(json!({
                "display_name": "google", "api_key": "k", "provider": "google",
                "api_base": format!("https://up.example{api_base}"), "apis": {"gemini": {}},
            }))
            .unwrap();
            assert_eq!(
                endpoint(&pk, "gemini-x", GeminiAction::Generate)
                    .unwrap()
                    .path(),
                format!("{root}/models/gemini-x:generateContent"),
                "{api_base}"
            );
            assert_eq!(
                decisions_endpoint(&pk).unwrap().path(),
                format!("{decisions}/decisions"),
                "{api_base}"
            );
        }
    }

    #[test]
    fn a_refused_prompt_ends_the_chat_stream_as_filtered() {
        let frame = json!({
            "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
            "usageMetadata": {"promptTokenCount": 7, "totalTokenCount": 7},
        });
        let chunks = chunks(&frame, &mut HashMap::new()).unwrap();
        assert_eq!(
            chunks.last().unwrap().finish_reason,
            Some(aisix_gateway::FinishReason::ContentFilter)
        );
    }

    #[test]
    fn a_json_path_names_its_members() {
        assert_eq!(
            json_path_names("$.a.b[0]['c d'][\"e\"].f"),
            ["a", "b", "c d", "e", "f"]
        );
        assert_eq!(
            json_path_names("$.customer.address{}"),
            ["customer", "address"]
        );
        assert_eq!(json_path_names("$.items[0]{}"), ["items"]);
        assert_eq!(json_path_names("$.tags[]"), ["tags"]);
        assert_eq!(json_path_names("$"), Vec::<String>::new());
    }

    /// `partialArgs` string pieces join per `jsonPath`; once complete, the
    /// path's names and a number are read on lines of their own.
    #[test]
    fn partial_args_are_read_by_value() {
        // As Vertex AI streams them: the name alone first, a string split
        // anywhere and ended by an empty piece, numbers and booleans whole,
        // a container's closing entry, and a last frame without
        // `willContinue`.
        let frames = [
            json!({"candidates":[{"content":{"parts":[{"functionCall":{"name":"f","id":"x","willContinue":true}}]}}]}),
            json!({"candidates":[{"content":{"parts":[{"functionCall":{
                "partialArgs":[{"jsonPath":"$.o.s","stringValue":"ab","willContinue":true}],"willContinue":true}}]}}]}),
            json!({"candidates":[{"content":{"parts":[{"functionCall":{
                "partialArgs":[{"jsonPath":"$.o.s","stringValue":"cd","willContinue":true}],"willContinue":true}}]}}]}),
            json!({"candidates":[{"content":{"parts":[{"functionCall":{
                "partialArgs":[{"jsonPath":"$.o.s","stringValue":""}],"willContinue":true}}]}}]}),
            json!({"candidates":[{"content":{"parts":[{"functionCall":{
                "partialArgs":[{"jsonPath":"$.o{}"},{"jsonPath":"$.n[0]","numberValue":5},
                    {"jsonPath":"$.b","boolValue":true},{"jsonPath":"$.z","nullValue":null}]}}]}}]}),
        ];
        let mut text = crate::sse_window::ScanText::default();
        for frame in &frames {
            if let crate::sse_window::FrameClass::Tool(pieces) = frame_class(frame) {
                pieces.iter().for_each(|p| p.push_to(&mut text));
            }
        }
        // A boolean or null is not read; its name is.
        assert_eq!(text.text(), "f\nabcd\no\ns\no\nn\n5\nb\nz");
    }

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

    fn email_chain() -> std::sync::Arc<dyn aisix_guardrails::Guardrail> {
        use aisix_core::models::GuardrailHookPoint;
        use aisix_guardrails::{builtin_rule, PiiAction, PiiGuardrail};
        std::sync::Arc::new(
            PiiGuardrail::new(
                vec![builtin_rule("email", PiiAction::Mask).unwrap()],
                GuardrailHookPoint::Output,
                4096,
                false,
            )
            .with_stream_window(16, 4),
        )
    }

    const BODY: &str = r#"{ "candidates": [{"content": {"parts": [{"text": "a", "thought": true}, {"text": "Mail jane@"}, {"text": "example.com now"}, {"functionCall": {"name": "notify", "args": {"to": "x@y.io", "n": 1.50}}}]}, "index": 0, "avgLogprobs": -0.1, "logprobsResult": {"chosenCandidates": []}}, {"content": {"parts": [{"text": "keep"}]}, "index": 1, "avgLogprobs": -0.2}], "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 2, "totalTokenCount": 3} }"#;

    #[test]
    fn an_unchanged_response_body_is_the_upstreams() {
        let resp = response(serde_json::from_str(BODY).unwrap()).unwrap();
        assert_eq!(
            render_body(BODY.as_bytes().to_vec(), &resp),
            BODY.as_bytes()
        );
    }

    #[test]
    fn a_rewritten_response_body_splices_text_arguments_and_drops_logprobs() {
        let mut resp = response(serde_json::from_str(BODY).unwrap()).unwrap();
        assert_eq!(
            resp.message.content.as_deref(),
            Some("Mail jane@example.com now")
        );
        resp.message.content = Some("Mail [EMAIL] now".into());
        resp.message.extra["tool_calls"][0]["function"]["arguments"] =
            r#"{"to":"[EMAIL]","n":1.5}"#.into();
        let out = String::from_utf8(render_body(BODY.as_bytes().to_vec(), &resp)).unwrap();
        assert_eq!(
            out,
            BODY.replace(r#""Mail jane@""#, r#""Mail [EMAIL]""#)
                .replace(r#""example.com now""#, r#"" now""#)
                .replace(
                    r#"{"to": "x@y.io", "n": 1.50}"#,
                    r#"{"to": "[EMAIL]", "n": 1.50}"#
                )
                .replace(
                    r#", "avgLogprobs": -0.1, "logprobsResult": {"chosenCandidates": []}"#,
                    ""
                )
        );
    }

    #[test]
    fn only_a_candidate_parts_signature_is_tagged() {
        let body = r#"{"candidates":[{"content":{"parts":[{"text":"t","thoughtSignature":"c2ln"},{"functionResponse":{"response":{"thoughtSignature":"c2ln"}}}]}}]}"#;
        let origin = aisix_gateway::tool_calls::thought_signature_origin("pk").unwrap();
        let out =
            String::from_utf8(tag_signatures(body.as_bytes(), Some(&origin)).unwrap()).unwrap();
        let tagged =
            aisix_gateway::tool_calls::tag_thought_signature_with_origin("c2ln", &origin).unwrap();
        assert_eq!(out, body.replacen(r#""c2ln""#, &format!("{tagged:?}"), 1));
        assert_eq!(tag_signatures(br#"{"candidates":[]}"#, Some(&origin)), None);
        assert_eq!(tag_signatures(body.as_bytes(), None), None);
    }

    #[test]
    fn a_frame_is_read_for_accounting_and_relayed_as_sent() {
        let mut end = gemini_chat::StreamEnd::default();
        let mut next = HashMap::new();
        let comment = read_frame(b": ping\n\n".to_vec(), &mut end, &mut next, None, &None).unwrap();
        assert!(comment.chunks.is_empty() && comment.error.is_none());
        assert_eq!(comment.raw, b": ping\n\n");

        let error =
            br#"data: {"error":{"code":503,"status":"UNAVAILABLE","message":"x"}}"#.to_vec();
        let frame = read_frame(error.clone(), &mut end, &mut next, None, &None).unwrap();
        assert!(frame.error.is_some());
        assert_eq!(frame.raw, error);

        let data = br#"data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"f","args":{}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":1,"totalTokenCount":3}}"#;
        let frame = read_frame(data.to_vec(), &mut end, &mut next, None, &None).unwrap();
        assert_eq!(frame.raw, data);
        let chunk = &frame.chunks[0];
        assert_eq!(chunk.finish_reason, Some(FinishReason::ToolCalls));
        assert_eq!(chunk.usage.as_ref().map(|u| u.prompt_tokens), Some(2));
        assert!(read_frame(b"data: {".to_vec(), &mut end, &mut next, None, &None).is_err());
    }

    #[test]
    fn a_frame_is_classed_by_what_its_candidates_say() {
        use crate::sse_window::FrameClass;
        let class = |v: Value| frame_class(&v);
        assert_eq!(
            class(json!({"candidates":[{"content":{"parts":[{"text":"t","thought":true}]}}]})),
            FrameClass::Reasoning(1)
        );
        assert_eq!(class(json!({"usageMetadata":{}})), FrameClass::Other);
        assert_eq!(
            class(json!({"candidates":[{"content":{"parts":[
                {"text":"think","thought":true},
                {"functionCall":{"name":"f","args":{}}}
            ]}}]})),
            FrameClass::Text {
                slots: Vec::new(),
                tool: vec![
                    crate::sse_window::ToolPiece::name(None, "f".to_owned()),
                    crate::sse_window::ToolPiece::arguments(None, "{}".to_owned()),
                ],
                reasoning: 5,
                echo: false,
            }
        );
        assert!(matches!(
            class(json!({"candidates":[{"content":{"parts":[{"executableCode":{"code":"1"}}]}}]})),
            FrameClass::Tool(_)
        ));
        let FrameClass::Text { slots, tool, .. } = class(json!({"candidates":[
            {"content":{"parts":[{"text":"a"}]}},
            {"index":3,"content":{"parts":[{"text":"b"},{"functionCall":{"name":"f","args":{"k":1}}}]}}
        ]})) else {
            panic!("text");
        };
        assert_eq!(
            slots
                .iter()
                .map(|s| (s.key.as_str(), s.text.as_str()))
                .collect::<Vec<_>>(),
            [("0", "a"), ("3", "b")]
        );
        let mut text = crate::sse_window::ScanText::default();
        tool.iter().for_each(|t| t.push_to(&mut text));
        assert_eq!(text.text(), "f\nk\n1");
    }

    #[test]
    fn held_frames_are_masked_whole_and_lose_the_rewritten_candidates_logprobs() {
        let frame = |v: Value| format!("data: {v}\n\n");
        let raw = [
            frame(json!({"candidates":[{"content":{"parts":[{"text":"Mail jane@"}]},"avgLogprobs":-1}]})),
            frame(json!({"candidates":[{"content":{"parts":[{"text":"example.com now"},{"functionCall":{"name":"f","args":{"to":"bob@example.com"}}}]}}]})),
            frame(json!({"candidates":[{"content":{"parts":[{"text":"x","thought":true}]}}]})),
        ]
        .concat();
        let (out, counts) = redact_frames(email_chain().as_ref(), raw.as_bytes()).unwrap();
        assert!(!counts.is_empty());
        let out = String::from_utf8(out).unwrap();
        assert!(!out.contains("jane") && !out.contains("bob@"), "{out}");
        assert!(!out.contains("avgLogprobs"), "{out}");
        assert!(out.ends_with(&frame(
            json!({"candidates":[{"content":{"parts":[{"text":"x","thought":true}]}}]})
        )));
        assert_eq!(
            redact_frames(email_chain().as_ref(), b"data: {\"candidates\":[]}\n\n"),
            None
        );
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
