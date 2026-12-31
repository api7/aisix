//! A chat upstream on the OpenAI Responses API, for a provider key that
//! serves `/responses` and not Chat Completions
//! ([`crate::dispatch::ChatUpstream::Responses`]). Every path that resolves
//! a chat upstream reaches it: `/v1/chat/completions`, `/v1/messages`
//! through its chat translation, the Gemini ingress, and the gateway's own
//! chat calls.
//!
//! The request is translated field by field into the Responses wire
//! (<https://platform.openai.com/docs/api-reference/responses/create>), the
//! answer and its event stream
//! (<https://platform.openai.com/docs/api-reference/responses-streaming>)
//! back into the chat form. A field the Responses API has no place for is
//! dropped.
//!
//! Reasoning continues across turns the way the upstream stores it: each
//! `reasoning` output item is kept as the turn's reasoning state
//! ([`RawWire::Responses`], see [`replayable`]) and goes back by its id,
//! ahead of the turn's function calls, only to the provider key that
//! returned it. `store` and `include` are sent only as the caller set them. On `/v1/chat/completions` the state travels sealed in
//! `thinking_blocks` ([`seal_message`], [`open_replayed`]).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock};
use std::time::Instant;

use aisix_core::ApiSurface;
use aisix_gateway::conversation_fields::{is_conversation_field, Wire};
use aisix_gateway::json_keep::{self, Keep};
use aisix_gateway::reasoning_envelope::{holds_nothing, is_envelope, EnvelopeKey, TurnState};
use aisix_gateway::reasoning_state::{
    Publisher, RawWire, ReasoningBlock, ReasoningDelta, ReasoningItem, ReasoningOrigin,
};
use aisix_gateway::tool_calls::{legacy_functions_as_tools, LegacyFunctionCalling};
use aisix_gateway::url_cache::EndpointUrl;
use aisix_gateway::{
    Bridge, BridgeContext, BridgeError, ChatChunk, ChatChunkStream, ChatDelta, ChatFormat,
    ChatMessage, ChatResponse, FinishReason, Logprobs, Role, ServiceTier, SseDecoder, SseEvent,
    UpstreamWire, UsageStats,
};
use async_trait::async_trait;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue};
use futures::StreamExt;
use serde_json::{json, Map, Value};
use sha2::Digest as _;

pub(crate) fn bridge(azure: bool) -> Arc<dyn Bridge> {
    static OPENAI: LazyLock<Arc<dyn Bridge>> =
        LazyLock::new(|| Arc::new(ResponsesChatBridge { azure: false }));
    static AZURE: LazyLock<Arc<dyn Bridge>> =
        LazyLock::new(|| Arc::new(ResponsesChatBridge { azure: true }));
    Arc::clone(if azure { &AZURE } else { &OPENAI })
}

struct ResponsesChatBridge {
    azure: bool,
}

impl ResponsesChatBridge {
    fn wire(&self) -> UpstreamWire {
        if self.azure {
            UpstreamWire::AzureOpenAI
        } else {
            UpstreamWire::OpenAI
        }
    }
}

#[async_trait]
impl Bridge for ResponsesChatBridge {
    fn name(&self) -> &'static str {
        self.wire_protocol()
    }

    /// The key's adapter, as the native `/v1/responses` passthrough labels
    /// the same upstream.
    fn wire_protocol(&self) -> &'static str {
        if self.azure {
            aisix_core::Adapter::AzureOpenai.wire_protocol()
        } else {
            aisix_core::Adapter::Openai.wire_protocol()
        }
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
        let started = Instant::now();
        let (resp, legacy, image_tool) = self.send(req, ctx, false).await?;
        let resp = aisix_gateway::tap_upstream_response(resp);
        let body: ResponseBody =
            aisix_gateway::decode_success_body(resp, self.wire(), started).await?;
        image_tool.record(&body.0);
        let response = response_into_chat(body, &ctx.provider_key_id, self.wire())?;
        Ok(legacy.reply(response))
    }

    async fn chat_stream_cow(
        &self,
        req: Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        let (resp, legacy, image_tool) = self.send(req, ctx, true).await?;
        let resp = aisix_gateway::tap_upstream_response(resp);
        let stream = event_stream(
            aisix_gateway::upstream_sse_stream(resp),
            image_tool,
            self.wire(),
        );
        Ok(legacy.reply_stream(Box::pin(stream)))
    }
}

impl ResponsesChatBridge {
    async fn send(
        &self,
        req: Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
        streaming: bool,
    ) -> Result<(reqwest::Response, LegacyFunctionCalling, ImageToolCall), BridgeError> {
        let pk = &ctx.provider_key;
        let model = upstream_model(ctx)?;
        if let Some(choice) = req.extra.get("tool_choice") {
            aisix_gateway::tool_calls::check_allowed_tools(choice)?;
        }
        let (req, legacy) = legacy_functions_as_tools(req)?;
        let req = aisix_gateway::tool_calls::chat_without_thought_signatures(req);
        check_request(&req)?;
        let mut body = build_request(&req, model, &ctx.provider_key_id, streaming);
        drop(req);
        if let Some(r) = pk.request.as_ref() {
            aisix_provider_openai::overrides::apply_request_body_overrides(&mut body, r);
        }
        let mut image_tool = ImageToolCall {
            model: crate::hosted_tools::image_tool_model(&body).map(str::to_owned),
            caller_credential: false,
            provider_key_id: ctx.provider_key_id.clone(),
            provider_key_tags: pk.tags.clone(),
        };
        let bytes =
            aisix_gateway::json_body(&body).map_err(|e| BridgeError::Config(e.to_string()))?;
        drop(body);

        let token_started = Instant::now();
        let (url, auth) = if self.azure {
            let url = aisix_provider_azure_openai::endpoint_url(
                &ctx.provider_key_id,
                pk,
                model,
                aisix_provider_azure_openai::AzureOperation::Responses,
            )?;
            let credential =
                aisix_provider_azure_openai::resolve_credential(&pk.api_key, ctx.deadline).await?;
            (url, aisix_provider_azure_openai::auth_header(&credential)?)
        } else {
            openai_route(ctx, "proxy/responses", "/responses")?
        };
        let deadline = ctx
            .deadline
            .map(|d| d.saturating_sub(token_started.elapsed()));
        let headers = request_headers(ctx, auth, streaming)?;
        image_tool.caller_credential =
            aisix_gateway::response_tap::upstream_used_caller_credential();

        let client = crate::http_client::client_for(pk.upstream_connection().as_ref());
        let mut request = url.post_on(&client).headers(headers).body(bytes);
        if !streaming {
            if let Some(deadline) = deadline {
                request = request.timeout(deadline);
            }
        }
        let prepared = aisix_gateway::headroom::prepare(
            request,
            aisix_gateway::headroom::Wire::Responses,
            model,
        )
        .await?;
        let connect = if streaming { ctx.deadline } else { None };
        let resp =
            crate::stream_timeout::send_prepared(prepared, connect.and(deadline), Instant::now())
                .await?;
        if resp.status().is_success() {
            return Ok((resp, legacy, image_tool));
        }
        let azure = self.azure;
        Err(aisix_gateway::upstream_error_within(connect, resp, |resp| {
            crate::dispatch::held_route_http_error(azure, resp)
        })
        .await)
    }
}

/// The upstream call an answer's image tool usage is recorded for.
#[derive(Default)]
struct ImageToolCall {
    /// The image model the request named.
    model: Option<String>,
    provider_key_id: String,
    /// The call went out on the caller's own credential.
    caller_credential: bool,
    provider_key_tags: aisix_core::Tags,
}

impl ImageToolCall {
    fn record(&self, answer: &Value) {
        crate::attribution::record_call_image_tool_usage(
            answer,
            self.model.as_deref(),
            &self.provider_key_id,
            self.caller_credential,
            &self.provider_key_tags,
        );
    }
}

/// `path` on the key's OpenAI Responses base, and its bearer credential.
fn openai_route(
    ctx: &BridgeContext,
    cache_row: &'static str,
    path: &str,
) -> Result<(EndpointUrl, (HeaderName, HeaderValue)), BridgeError> {
    let pk = &ctx.provider_key;
    let url = aisix_gateway::url_cache::cached_endpoint_url(
        &ctx.provider_key_id,
        cache_row,
        &crate::dispatch::pk_surface_url_fingerprint(pk, ApiSurface::Responses),
        || {
            let base = crate::dispatch::resolve_base_url_for(pk, ApiSurface::Responses)
                .map_err(|e| BridgeError::InvalidUpstreamConfig(e.to_string()))?;
            Ok::<_, BridgeError>(crate::dispatch::build_openai_url(&base, path))
        },
    )?;
    let key = crate::dispatch::require_api_key(pk, &ctx.model)
        .map_err(|e| BridgeError::InvalidUpstreamCredentials(e.to_string()))?;
    let mut auth = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|_| {
        BridgeError::InvalidUpstreamCredentials(
            "provider_key.api_key contains invalid header characters".into(),
        )
    })?;
    auth.set_sensitive(true);
    Ok((url, (header::AUTHORIZATION, auth)))
}

fn request_headers(
    ctx: &BridgeContext,
    (auth_name, auth_value): (HeaderName, HeaderValue),
    streaming: bool,
) -> Result<HeaderMap, BridgeError> {
    let mut headers = HeaderMap::new();
    headers.insert(auth_name.clone(), auth_value);
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(
        HeaderName::from_static("x-aisix-request-id"),
        HeaderValue::from_str(&ctx.request_id)
            .map_err(|e| BridgeError::Config(format!("invalid request id: {e}")))?,
    );
    if streaming {
        headers.insert(
            header::ACCEPT,
            HeaderValue::from_static("text/event-stream"),
        );
    }
    aisix_gateway::apply_request_headers(&mut headers, &ctx.header_ctx(), auth_name.as_str());
    Ok(headers)
}

// ─── Token counting ─────────────────────────────────────────────────────────

/// Whether `host` is OpenAI's own API, a regional endpoint included.
pub(crate) fn is_openai_host(host: &str) -> bool {
    host == "api.openai.com" || host.ends_with(".api.openai.com")
}

/// A vendor whose API counts a Responses request at
/// `/responses/input_tokens`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CountApi {
    OpenAi,
    Mistral,
}

impl CountApi {
    /// The vendor whose own API host `host` is.
    pub(crate) fn of_host(host: &str) -> Option<Self> {
        match host {
            "api.mistral.ai" => Some(Self::Mistral),
            _ if is_openai_host(host) => Some(Self::OpenAi),
            _ => None,
        }
    }

    /// Whether the count takes the Responses field `name`: the ones that
    /// make up the prompt. OpenAI refuses a request carrying any other.
    /// <https://platform.openai.com/docs/api-reference/responses/input-tokens>
    fn takes(self, name: &str) -> bool {
        matches!(
            name,
            "model" | "input" | "instructions" | "tools" | "tool_choice" | "text"
        ) || self == Self::OpenAi
            && matches!(
                name,
                "conversation"
                    | "previous_response_id"
                    | "parallel_tool_calls"
                    | "reasoning"
                    | "truncation"
            )
    }

    /// Count a chat request, as the Responses request it converts to.
    pub(crate) async fn count_chat(
        self,
        req: Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<u64, BridgeError> {
        let model = upstream_model(ctx)?;
        let (req, _) = legacy_functions_as_tools(req)?;
        let req = aisix_gateway::tool_calls::chat_without_thought_signatures(req);
        check_request(&req)?;
        let mut body = build_request(&req, model, &ctx.provider_key_id, false);
        drop(req);
        // A summary is output, and asking for one is refused on accounts
        // that may still count.
        if let Some(reasoning) = body.get_mut("reasoning").and_then(Value::as_object_mut) {
            reasoning.shift_remove("summary");
            if reasoning.is_empty() {
                body.as_object_mut()
                    .and_then(|b| b.shift_remove("reasoning"));
            }
        }
        Self::apply_overrides(&mut body, ctx);
        if let Some(fields) = body.as_object_mut() {
            fields.retain(|name, _| self.takes(name));
        }
        self.send(body, ctx).await
    }

    /// Count a Responses request as its caller sent it, `model` aside: a
    /// field OpenAI does not take is OpenAI's to refuse. Fields the key's
    /// overrides add for generation are not sent, and neither is one
    /// Mistral has no place for.
    pub(crate) async fn count_native(
        self,
        body: &Value,
        ctx: &BridgeContext,
    ) -> Result<u64, BridgeError> {
        let mut outbound = body.clone();
        if let Some(fields) = outbound.as_object_mut() {
            fields.insert("model".into(), upstream_model(ctx)?.into());
        }
        // A Gemini thought signature riding in a call id is for Gemini only.
        if let Some(input) = outbound.get_mut("input") {
            aisix_gateway::tool_calls::strip_thought_signatures_in_body(input);
        }
        Self::apply_overrides(&mut outbound, ctx);
        if let Some(fields) = outbound.as_object_mut() {
            fields.retain(|name, _| {
                self.takes(name) || (self == Self::OpenAi && body.get(name).is_some())
            });
        }
        self.send(outbound, ctx).await
    }

    fn apply_overrides(body: &mut Value, ctx: &BridgeContext) {
        if let Some(r) = ctx.provider_key.request.as_ref() {
            aisix_provider_openai::overrides::apply_request_body_overrides(body, r);
        }
    }

    async fn send(self, body: Value, ctx: &BridgeContext) -> Result<u64, BridgeError> {
        let bytes =
            aisix_gateway::json_body(&body).map_err(|e| BridgeError::Config(e.to_string()))?;
        drop(body);
        let (url, auth) = openai_route(
            ctx,
            "proxy/responses/input_tokens",
            "/responses/input_tokens",
        )?;
        let headers = request_headers(ctx, auth, false)?;
        let client =
            crate::http_client::client_for(ctx.provider_key.upstream_connection().as_ref());
        let mut request = url.post_on(&client).headers(headers).body(bytes);
        if let Some(deadline) = ctx.deadline {
            request = request.timeout(deadline);
        }
        let started = Instant::now();
        let resp = request
            .send()
            .await
            .map_err(|e| crate::dispatch::reqwest_error_to_bridge(&e, started))?;
        let resp = aisix_gateway::tap_upstream_response(resp);
        if !resp.status().is_success() {
            return Err(crate::dispatch::held_route_http_error(false, resp).await);
        }
        let answer: Value =
            aisix_gateway::decode_success_body(resp, UpstreamWire::OpenAI, started).await?;
        answer
            .get("input_tokens")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                BridgeError::UpstreamDecode("token count answer carries no input_tokens".into())
            })
    }
}

fn upstream_model(ctx: &BridgeContext) -> Result<&str, BridgeError> {
    ctx.model
        .upstream_model()
        .ok_or_else(|| BridgeError::InvalidUpstreamConfig("model.model_name missing".into()))
}

// ─── Request ────────────────────────────────────────────────────────────────

/// The smallest `max_output_tokens` the Responses API takes.
const MIN_OUTPUT_TOKENS: u64 = 16;

/// The longest `call_id` the Responses API takes.
const MAX_CALL_ID_CHARS: usize = 64;

/// Chat request fields the Responses API has no place for.
const DROPPED_FIELDS: &[&str] = &[
    "n",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "logit_bias",
    "modalities",
    "audio",
    "prediction",
    "stream_options",
    "functions",
    "function_call",
];

/// Chat request fields written into a Responses field of another name or
/// shape by [`build_request`].
const MAPPED_FIELDS: &[&str] = &[
    "max_completion_tokens",
    "reasoning_effort",
    "response_format",
    "verbosity",
    "tools",
    "tool_choice",
    "web_search_options",
    "logprobs",
    "top_logprobs",
    "include",
    "reasoning",
    "text",
];

/// Refuse what [`build_request`] would leave out of the body: `tools` and
/// `response_format` of the wrong shape, which the upstream then never gets
/// to refuse.
fn check_request(req: &ChatFormat) -> Result<(), BridgeError> {
    aisix_gateway::structured_output::response_format(req)?;
    let tools = match req.extra.get("tools") {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::Array(tools)) => tools,
        Some(_) => return Err(BridgeError::InvalidRequest("tools must be an array".into())),
    };
    for (i, tool) in tools.iter().enumerate() {
        let invalid = |what: &str| BridgeError::InvalidRequest(format!("tools[{i}]{what}"));
        if !tool.is_object() {
            return Err(invalid(" must be an object"));
        }
        let Some(kind @ ("function" | "custom")) = tool.get("type").and_then(Value::as_str) else {
            continue;
        };
        let definition = tool
            .get(kind)
            .and_then(Value::as_object)
            .ok_or_else(|| invalid(&format!(".{kind} is required")))?;
        if !definition.get("name").is_some_and(Value::is_string) {
            return Err(invalid(&format!(".{kind}.name is required")));
        }
        if definition
            .get("parameters")
            .is_some_and(|p| !p.is_null() && !p.is_object())
        {
            return Err(invalid(&format!(".{kind}.parameters must be an object")));
        }
    }
    Ok(())
}

/// The Responses request body for `req`, sent to `model` through the key
/// `provider_key`.
fn build_request(req: &ChatFormat, model: &str, provider_key: &str, streaming: bool) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), model.into());
    body.insert(
        "input".into(),
        input_items(&req.messages, provider_key).into(),
    );
    if streaming {
        body.insert("stream".into(), true.into());
    }
    let extra = &req.extra;
    // A cap set to `null` is no cap.
    let cap = extra
        .get("max_completion_tokens")
        .filter(|v| !v.is_null())
        .cloned()
        .or_else(|| req.max_tokens.map(Value::from));
    if let Some(cap) = cap {
        // The Responses API refuses a cap below 16, which the other two
        // protocols take (Claude Code probes a model with 1).
        let cap = match cap.as_u64() {
            Some(1..MIN_OUTPUT_TOKENS) => MIN_OUTPUT_TOKENS.into(),
            _ => cap,
        };
        body.insert("max_output_tokens".into(), cap);
    }
    if let Some(t) = req.temperature {
        body.insert("temperature".into(), t.into());
    }
    if let Some(p) = req.top_p {
        body.insert("top_p".into(), p.into());
    }

    let mut tools: Vec<Value> = extra
        .get("tools")
        .and_then(Value::as_array)
        .map(|tools| tools.iter().map(tool).collect())
        .unwrap_or_default();
    if let Some(options) = extra.get("web_search_options").filter(|v| !v.is_null()) {
        let mut web_search = json!({"type": "web_search"});
        if let (Some(target), Some(options)) = (web_search.as_object_mut(), options.as_object()) {
            target.extend(options.iter().map(|(k, v)| (k.clone(), v.clone())));
            // Chat nests an approximate location one level deeper.
            if let Some(location) = target
                .get_mut("user_location")
                .and_then(Value::as_object_mut)
            {
                if let Some(Value::Object(approximate)) = location.shift_remove("approximate") {
                    location.extend(approximate);
                }
            }
        }
        tools.push(web_search);
    }
    if !tools.is_empty() {
        body.insert("tools".into(), tools.into());
    }
    if let Some(choice) = extra.get("tool_choice").filter(|v| !v.is_null()) {
        body.insert("tool_choice".into(), tool_choice(choice));
    }

    let mut reasoning = extra
        .get("reasoning")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if let Some(effort) = extra.get("reasoning_effort").filter(|v| !v.is_null()) {
        reasoning.insert("effort".into(), effort.clone());
    }
    if let Some(summary) = &req.responses_reasoning_summary {
        reasoning
            .entry("summary")
            .or_insert_with(|| summary.clone());
    }
    // The Responses API returns reasoning text only when a summary is asked
    // for, so a caller that asked to see its reasoning gets one.
    let asked = req.thoughts_requested
        || aisix_gateway::chat::effort_asks_for_thoughts(
            extra.get("reasoning").and_then(|r| r.get("effort")),
        );
    if asked
        && !reasoning.contains_key("summary")
        && reasoning.get("effort").and_then(Value::as_str) != Some("none")
    {
        reasoning.insert("summary".into(), "auto".into());
    }
    if !reasoning.is_empty() {
        body.insert("reasoning".into(), reasoning.into());
    }

    let mut text = extra
        .get("text")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if let Some(format) = extra
        .get("response_format")
        .and_then(|f| text_format(f, req.gateway_strict_schema))
    {
        text.insert("format".into(), format);
    }
    if let Some(verbosity) = extra.get("verbosity").filter(|v| !v.is_null()) {
        text.insert("verbosity".into(), verbosity.clone());
    }
    if !text.is_empty() {
        body.insert("text".into(), text.into());
    }

    let mut include: Vec<Value> = extra
        .get("include")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if extra.get("logprobs") == Some(&Value::Bool(true)) {
        include.push("message.output_text.logprobs".into());
    }
    if let Some(top) = extra.get("top_logprobs").filter(|v| !v.is_null()) {
        body.insert("top_logprobs".into(), top.clone());
    }
    let mut seen = HashSet::with_capacity(include.len());
    include.retain(|v| seen.insert(v.clone()));
    if !include.is_empty() {
        body.insert("include".into(), include.into());
    }

    for (key, value) in extra {
        if !DROPPED_FIELDS.contains(&key.as_str())
            && !MAPPED_FIELDS.contains(&key.as_str())
            && !is_conversation_field(Wire::Responses, key)
            && !body.contains_key(key)
        {
            body.insert(key.clone(), value.clone());
        }
    }
    if let Some(store) = req.responses_store {
        body.entry("store").or_insert(store.into());
    }
    // The Responses API refuses a `user` over 64 characters; Chat
    // Completions and Anthropic's `metadata.user_id` take longer ones.
    if let Some(Value::String(user)) = body.get_mut("user") {
        if let Some((cut, _)) = user.char_indices().nth(64) {
            user.truncate(cut);
        }
    }
    Value::Object(body)
}

/// The conversation as Responses input items. An assistant turn becomes
/// the reasoning items it carries from `provider_key`'s upstream, its text
/// as an assistant message, then its tool calls.
fn input_items(messages: &[ChatMessage], provider_key: &str) -> Vec<Value> {
    let custom_calls: HashSet<&str> = messages
        .iter()
        .filter(|m| m.role == Role::Assistant)
        .filter_map(|m| m.extra.get("tool_calls").and_then(Value::as_array))
        .flatten()
        .filter(|c| c.get("type").and_then(Value::as_str) == Some("custom"))
        .filter_map(|c| c.get("id").and_then(Value::as_str))
        .collect();
    let mut items = Vec::new();
    for m in messages {
        match m.role {
            Role::Assistant => {
                let (phases, reasoning): (Vec<_>, Vec<_>) =
                    restored_state(m, provider_key).partition(|item| item["type"] == "message");
                items.extend(reasoning);
                if let Some(text) = m.text() {
                    items.extend(phased_messages(&text, &phases));
                }
                if let Some(refusal) = refusal(m) {
                    items.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "refusal", "refusal": refusal}],
                    }));
                }
                for call in m
                    .extra
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    items.push(function_call_item(call));
                }
            }
            Role::Tool | Role::Function => {
                let call_id = m.tool_call_id.clone().unwrap_or_default();
                let output = match &m.content_blocks {
                    Some(parts) if m.content.is_none() => Value::Array(
                        parts
                            .iter()
                            .filter_map(|p| content_part(p, Role::User))
                            .collect(),
                    ),
                    _ => m.content_str().into_owned().into(),
                };
                let kind = if custom_calls.contains(call_id.as_str()) {
                    "custom_tool_call_output"
                } else {
                    "function_call_output"
                };
                items.push(
                    json!({"type": kind, "call_id": self::call_id(&call_id), "output": output}),
                );
            }
            role => {
                let role = match role {
                    Role::System => "system",
                    Role::Developer => "developer",
                    _ => "user",
                };
                let content = match &m.content_blocks {
                    Some(parts) if m.content.is_none() => Value::Array(
                        parts
                            .iter()
                            .filter_map(|p| content_part(p, m.role))
                            .collect(),
                    ),
                    _ => m.content_str().into_owned().into(),
                };
                items.push(json!({"type": "message", "role": role, "content": content}));
            }
        }
    }
    items
}

/// What an assistant turn refused with: its `refusal` field, else its
/// `refusal` content parts.
fn refusal(m: &ChatMessage) -> Option<String> {
    let field = m.extra.get("refusal").and_then(Value::as_str);
    let text = match field.filter(|r| !r.is_empty()) {
        Some(refusal) => refusal.to_owned(),
        None => m
            .content_blocks
            .iter()
            .flatten()
            .filter(|p| p.get("type").and_then(Value::as_str) == Some("refusal"))
            .filter_map(|p| p.get("refusal").and_then(Value::as_str))
            .collect(),
    };
    (!text.is_empty()).then_some(text)
}

/// `id` as a `call_id`: one longer than the API takes, from an upstream that
/// writes the function's name into it, becomes a digest of itself, so a call
/// and its result still match.
fn call_id(id: &str) -> Cow<'_, str> {
    use sha2::Digest as _;
    if id.chars().nth(MAX_CALL_ID_CHARS).is_none() {
        return Cow::Borrowed(id);
    }
    Cow::Owned(hex::encode(sha2::Sha256::digest(id.as_bytes())))
}

/// The `reasoning` items `provider_key`'s upstream returned on this turn, and
/// the [`message_phase`] carried beside them.
fn restored_state<'a>(
    m: &'a ChatMessage,
    provider_key: &'a str,
) -> impl Iterator<Item = Value> + 'a {
    m.reasoning_blocks
        .iter()
        .filter_map(move |item| match &item.block {
            ReasoningBlock::Raw {
                wire: RawWire::Responses,
                block,
            } if !provider_key.is_empty()
                && item.origin.provider_key.as_deref() == Some(provider_key) =>
            {
                Some(block.clone())
            }
            _ => None,
        })
}

fn function_call_item(call: &Value) -> Value {
    let id = match call.get("id") {
        Some(Value::String(id)) => call_id(id).into(),
        id => id.cloned().unwrap_or_default(),
    };
    if call.get("type").and_then(Value::as_str) == Some("custom") {
        let custom = call.get("custom");
        return json!({
            "type": "custom_tool_call",
            "call_id": id,
            "name": custom.and_then(|c| c.get("name")).cloned().unwrap_or_default(),
            "input": custom.and_then(|c| c.get("input")).cloned().unwrap_or_default(),
        });
    }
    let function = call.get("function");
    json!({
        "type": "function_call",
        "call_id": id,
        "name": function.and_then(|f| f.get("name")).cloned().unwrap_or_default(),
        "arguments": function.and_then(|f| f.get("arguments")).cloned().unwrap_or_default(),
    })
}

/// One chat content part as a Responses input content part. A reasoning
/// part has no input slot (the turn's reasoning state travels as reasoning
/// items); a part this translation does not know is sent as it is.
fn content_part(part: &Value, role: Role) -> Option<Value> {
    let mut out = translated_part(part, role)?;
    if let Some(breakpoint) = part.get("prompt_cache_breakpoint") {
        out["prompt_cache_breakpoint"] = breakpoint.clone();
    }
    Some(out)
}

fn translated_part(part: &Value, role: Role) -> Option<Value> {
    match part.get("type").and_then(Value::as_str).unwrap_or_default() {
        "text" => Some(json!({
            "type": "input_text",
            "text": part.get("text").cloned().unwrap_or_default(),
        })),
        "image_url" => {
            let (url, detail) = match part.get("image_url") {
                Some(Value::String(url)) => (Some(Value::from(url.as_str())), None),
                Some(obj) => (obj.get("url").cloned(), obj.get("detail").cloned()),
                None => (None, None),
            };
            let mut image = json!({"type": "input_image", "image_url": url.unwrap_or_default()});
            if let Some(detail) = detail.filter(|d| !d.is_null()) {
                image["detail"] = detail;
            }
            Some(image)
        }
        // Responses reads inline audio as a `data:` URL.
        "input_audio" => {
            let audio = part.get("input_audio");
            let field = |key| audio.and_then(|a| a.get(key)).and_then(Value::as_str);
            let media = match field("format").unwrap_or("wav") {
                "mp3" => "mpeg",
                format => format,
            };
            Some(json!({
                "type": "input_audio",
                "audio_url": format!("data:audio/{media};base64,{}", field("data").unwrap_or_default()),
            }))
        }
        "file" => {
            let mut file = json!({"type": "input_file"});
            let source = part.get("file").and_then(Value::as_object);
            for (key, value) in source.into_iter().flatten() {
                match key.as_str() {
                    // A translated document names its URL here.
                    "file_id" if value.as_str().is_some_and(|id| id.contains("://")) => {
                        file["file_url"] = value.clone();
                    }
                    "file_id" | "file_data" | "filename" => file[key] = value.clone(),
                    _ => {}
                }
            }
            Some(file)
        }
        _ if aisix_gateway::chat::is_reasoning_part(part) => None,
        _ if role == Role::Assistant => None,
        _ => Some(part.clone()),
    }
}

fn tool(t: &Value) -> Value {
    match t.get("type").and_then(Value::as_str) {
        Some("function") => {
            let Some(function) = t.get("function").and_then(Value::as_object) else {
                return t.clone();
            };
            let mut out = Map::from_iter([("type".into(), "function".into())]);
            for key in ["name", "description", "parameters"] {
                if let Some(v) = function.get(key) {
                    out.insert(key.into(), v.clone());
                }
            }
            // Responses treats a function without `strict` as strict and
            // rewrites its schema; Chat Completions does not.
            let strict = function.get("strict").filter(|v| !v.is_null());
            out.insert("strict".into(), strict.cloned().unwrap_or(false.into()));
            Value::Object(out)
        }
        Some("custom") => {
            let Some(custom) = t.get("custom").and_then(Value::as_object) else {
                return t.clone();
            };
            let mut out = Map::from_iter([("type".into(), "custom".into())]);
            for key in ["name", "description"] {
                if let Some(v) = custom.get(key) {
                    out.insert(key.into(), v.clone());
                }
            }
            if let Some(format) = custom.get("format") {
                // Chat nests a grammar's definition one level deeper.
                let flat = match format.get("grammar").and_then(Value::as_object) {
                    Some(grammar)
                        if format.get("type").and_then(Value::as_str) == Some("grammar") =>
                    {
                        let mut flat = grammar.clone();
                        flat.insert("type".into(), "grammar".into());
                        Value::Object(flat)
                    }
                    _ => format.clone(),
                };
                out.insert("format".into(), flat);
            }
            Value::Object(out)
        }
        _ => t.clone(),
    }
}

/// Chat names the chosen tool under `function` / `custom`; Responses names
/// it at the top level.
fn tool_choice(choice: &Value) -> Value {
    let named = |kind: &str, entry: &Value| {
        entry
            .get(kind)
            .and_then(|e| e.get("name"))
            .cloned()
            .map(|name| json!({"type": kind, "name": name}))
    };
    match choice.get("type").and_then(Value::as_str) {
        Some(kind @ ("function" | "custom")) => {
            named(kind, choice).unwrap_or_else(|| choice.clone())
        }
        Some("allowed_tools") => {
            let allowed = &choice["allowed_tools"];
            let tools: Vec<Value> = allowed
                .get("tools")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(|t| match t.get("type").and_then(Value::as_str) {
                    Some(kind @ ("function" | "custom")) => {
                        named(kind, t).unwrap_or_else(|| t.clone())
                    }
                    _ => t.clone(),
                })
                .collect();
            json!({
                "type": "allowed_tools",
                "mode": allowed["mode"],
                "tools": tools,
            })
        }
        _ => choice.clone(),
    }
}

/// `response_format` as `text.format`: a JSON schema's members move up one
/// level. `None` for a value that is not an object.
fn text_format(format: &Value, gateway_strict_schema: bool) -> Option<Value> {
    let format = format.as_object()?;
    if format.get("type").and_then(Value::as_str) != Some("json_schema") {
        return Some(Value::Object(format.clone()));
    }
    let mut out = format
        .get("json_schema")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    out.insert("type".into(), "json_schema".into());
    if gateway_strict_schema && out.get("strict").and_then(Value::as_bool) == Some(true) {
        if let Some(schema) = out.get_mut("schema") {
            aisix_gateway::structured_output::close_object_schemas(schema);
        }
    }
    Some(Value::Object(out))
}

// ─── Response ───────────────────────────────────────────────────────────────

/// The input item a returned `reasoning` item goes back as on a later turn:
/// its id, which the upstream resolves, its summary, and its
/// `encrypted_content` and raw reasoning text (`content`) when the upstream
/// returned them. An item with neither an id nor encrypted content is not
/// replayed.
fn replayable(item: &Value) -> Option<Value> {
    let encrypted = item
        .get("encrypted_content")
        .filter(|v| v.as_str().is_some_and(|s| !s.is_empty()));
    let id = item.get("id");
    if id.is_none() && encrypted.is_none() {
        return None;
    }
    let mut out = Map::from_iter([("type".into(), "reasoning".into())]);
    if let Some(id) = id {
        out.insert("id".into(), id.clone());
    }
    out.insert(
        "summary".into(),
        item.get("summary").cloned().unwrap_or_else(|| json!([])),
    );
    if let Some(encrypted) = encrypted {
        out.insert("encrypted_content".into(), encrypted.clone());
    }
    if let Some(content) = item.get("content").filter(|c| !holds_nothing(c)) {
        out.insert("content".into(), content.clone());
    }
    Some(Value::Object(out))
}

/// The `phase` (`commentary`, `final_answer`) of an output `message` item, to
/// be carried beside the turn's reasoning state: the API asks for it back on
/// the replayed message, and no other protocol has a place for it. A turn's
/// messages become one text, in which this one follows `before`.
fn message_phase(item: &Value, before: &TextSoFar, provider_key: &str) -> Option<ReasoningItem> {
    let phase = item.get("phase").and_then(Value::as_str)?;
    (item.get("type").and_then(Value::as_str) == Some("message")).then(|| {
        ReasoningItem::raw(
            origin(provider_key),
            RawWire::Responses,
            json!({"type": "message", "phase": phase, "start": before.len, "before": before.digest()}),
        )
    })
}

/// The answer text ahead of a message: its length and digest, by which the
/// replayed text is known to still divide there.
#[derive(Default)]
struct TextSoFar {
    len: usize,
    hash: sha2::Sha256,
}

impl TextSoFar {
    fn push(&mut self, text: &str) {
        self.len += text.len();
        self.hash.update(text);
    }

    fn digest(&self) -> String {
        hex::encode(self.hash.clone().finalize())
    }
}

/// An assistant turn's text as the messages it was made of, each with the
/// phase [`message_phase`] carried for it. A text that was rewritten since (by
/// a guardrail or the client) is one message, with the last phase.
fn phased_messages(text: &str, phases: &[Value]) -> Vec<Value> {
    let message = |part: &str, phase: Option<&Value>| {
        let mut item = json!({"type": "message", "role": "assistant", "content": part});
        if let Some(carried) = phase {
            item["phase"] = carried["phase"].clone();
        }
        item
    };
    let mut before = TextSoFar::default();
    let mut messages = Vec::new();
    let mut current = None;
    for phase in phases {
        let start = phase["start"].as_u64().unwrap_or_default() as usize;
        let part = text.get(before.len..start);
        before.push(part.unwrap_or_default());
        if part.is_none() || phase["before"] != before.digest() {
            messages.clear();
            messages.extend((!text.is_empty()).then(|| message(text, phases.last())));
            return messages;
        }
        messages.extend(
            part.filter(|part| !part.is_empty())
                .map(|part| message(part, current)),
        );
        current = Some(phase);
    }
    let rest = &text[before.len..];
    messages.extend((!rest.is_empty()).then(|| message(rest, current)));
    messages
}

fn origin(provider_key: &str) -> ReasoningOrigin {
    ReasoningOrigin::new(Publisher::Other, provider_key)
}

/// The readable text of a `reasoning` item: its summary, else its raw
/// reasoning text.
fn reasoning_item_text(item: &Value) -> String {
    let texts = |key: &str| -> Vec<&str> {
        item.get(key)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .filter(|t| !t.is_empty())
            .collect()
    };
    let summary = texts("summary");
    if summary.is_empty() {
        texts("content").join(REASONING_SEPARATOR)
    } else {
        summary.join(REASONING_SEPARATOR)
    }
}

const REASONING_SEPARATOR: &str = "\n\n";

/// A part or a delta event with its `logprobs` left as text, for
/// [`token_logprobs`].
const TEXT_PART: Keep = Keep::Except(&[("logprobs", Keep::Text)]);

/// A Responses answer, read whole but for its [`TEXT_PART`]s.
struct ResponseBody(Value);

impl<'de> serde::Deserialize<'de> for ResponseBody {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        const ITEM: Keep = Keep::Except(&[("content", Keep::Each(&TEXT_PART))]);
        const BODY: Keep = Keep::Except(&[("output", Keep::Each(&ITEM))]);
        serde::de::DeserializeSeed::deserialize(BODY, d).map(Self)
    }
}

/// The token log probabilities on an `output_text` part or delta event,
/// which share the Chat Completions entry shape (`token`, `logprob`,
/// `bytes`, `top_logprobs`): the entries' JSON text, without the array's
/// brackets.
fn token_logprobs(part: &Value) -> Option<&str> {
    let entries = part.get("logprobs")?.as_str()?;
    let entries = entries.strip_prefix('[')?.strip_suffix(']')?.trim();
    (!entries.is_empty()).then_some(entries)
}

/// A choice's `logprobs` in the Chat Completions shape; `None` when the
/// upstream returned none.
fn chat_logprobs(entries: &str) -> Option<Logprobs> {
    if entries.is_empty() {
        return None;
    }
    serde_json::from_str(&format!(r#"{{"content":[{entries}],"refusal":null}}"#)).ok()
}

/// A Responses `url_citation` annotation in the Chat Completions shape.
/// Responses counts its positions from the start of the text part, which is
/// `offset` characters into the message Chat Completions counts from.
fn chat_annotation(annotation: &Value, offset: u64) -> Option<Value> {
    if annotation.get("type").and_then(Value::as_str) != Some("url_citation") {
        return None;
    }
    let mut citation = annotation.as_object()?.clone();
    citation.shift_remove("type");
    for position in ["start_index", "end_index"] {
        if let Some(at) = citation.get(position).and_then(Value::as_u64) {
            citation.insert(position.into(), (at + offset).into());
        }
    }
    Some(json!({"type": "url_citation", "url_citation": citation}))
}

/// An `image_generation_call` item's image as an element of the message's
/// `images`, the shape a Gemini upstream's images are returned in.
fn chat_image(item: &Value, index: usize) -> Option<Value> {
    let data = item.get("result")?.as_str().filter(|d| !d.is_empty())?;
    let format = item.get("output_format").and_then(Value::as_str);
    let url = format!("data:image/{};base64,{data}", format.unwrap_or("png"));
    Some(json!({
        "type": "image_url",
        "image_url": {"url": url, "detail": "auto"},
        "index": index,
    }))
}

fn chat_tool_call(item: &Value) -> Option<Value> {
    match item.get("type").and_then(Value::as_str)? {
        "function_call" => Some(json!({
            "id": item.get("call_id").cloned().unwrap_or_default(),
            "type": "function",
            "function": {
                "name": item.get("name").cloned().unwrap_or_default(),
                "arguments": item.get("arguments").cloned().unwrap_or("".into()),
            },
        })),
        "custom_tool_call" => Some(json!({
            "id": item.get("call_id").cloned().unwrap_or_default(),
            "type": "custom",
            "custom": {
                "name": item.get("name").cloned().unwrap_or_default(),
                "input": item.get("input").cloned().unwrap_or("".into()),
            },
        })),
        _ => None,
    }
}

/// `status` + `incomplete_details.reason` as a chat finish reason.
fn finish_reason(response: &Value, called_tools: bool) -> FinishReason {
    match response.get("status").and_then(Value::as_str) {
        Some("incomplete") => match response
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str)
        {
            Some("content_filter") => FinishReason::ContentFilter,
            _ => FinishReason::Length,
        },
        _ if called_tools => FinishReason::ToolCalls,
        _ => FinishReason::Stop,
    }
}

/// The Responses usage object in the gateway's accounting: input and
/// output map to prompt and completion, their details to the same
/// OpenAI-shape subsets.
fn usage(raw: &Value) -> Result<Option<UsageStats>, BridgeError> {
    let Some(u) = raw.get("usage").filter(|u| u.is_object()) else {
        return Ok(None);
    };
    let field = |key: &str| u.get(key).cloned().unwrap_or(Value::Null);
    let chat_shape = json!({
        "prompt_tokens": field("input_tokens"),
        "completion_tokens": field("output_tokens"),
        "total_tokens": u.get("total_tokens").filter(|v| v.is_u64()).cloned().unwrap_or(0.into()),
        "prompt_tokens_details": field("input_tokens_details"),
        "completion_tokens_details": field("output_tokens_details"),
    });
    let usage: aisix_provider_openai::wire::OpenAiUsage = serde_json::from_value(chat_shape)
        .map_err(|e| BridgeError::upstream_json_decode("Responses usage", &e))?;
    Ok(Some(aisix_provider_openai::wire::into_usage(usage)))
}

fn service_tier(response: &Value) -> Option<ServiceTier> {
    ServiceTier::openai(
        response
            .get("service_tier")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
    )
}

/// The error a `failed` response, or an `error` stream event, reports.
fn reported_error(error: Option<&Value>, wire: UpstreamWire) -> BridgeError {
    let error = error
        .cloned()
        .unwrap_or_else(|| json!({"message": "response failed"}));
    aisix_gateway::capture_in_band_error_value(&json!({"error": error}), wire).unwrap_or_else(
        || BridgeError::UpstreamInBand {
            status: None,
            message: "the upstream reported the response failed".into(),
            parsed: None,
            wire,
        },
    )
}

fn response_into_chat(
    ResponseBody(raw): ResponseBody,
    provider_key: &str,
    wire: UpstreamWire,
) -> Result<ChatResponse, BridgeError> {
    match raw.get("status").and_then(Value::as_str) {
        Some("failed") => return Err(reported_error(raw.get("error"), wire)),
        // A background run answers before it has any output. Refused as
        // the caller's request, so no retry or failover starts another run.
        Some(status @ ("queued" | "in_progress")) => {
            return Err(BridgeError::InvalidRequest(format!(
                "the upstream started a background run (status `{status}`); \
                 a chat request cannot wait for it, so do not send `background`"
            )));
        }
        _ => {}
    }
    let mut text = String::new();
    let mut logprobs = String::new();
    let mut refusal = String::new();
    let mut annotations = Vec::new();
    let mut reasoning = Vec::new();
    let mut calls = Vec::new();
    let mut items = Vec::new();
    let mut images = Vec::new();
    let mut phases = Vec::new();
    let mut so_far = TextSoFar::default();
    for item in raw
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        match item.get("type").and_then(Value::as_str) {
            Some("message") => {
                phases.extend(message_phase(item, &so_far, provider_key));
                for part in item
                    .get("content")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    match part.get("type").and_then(Value::as_str) {
                        Some("output_text") => {
                            let offset = text.chars().count() as u64;
                            let part_text =
                                part.get("text").and_then(Value::as_str).unwrap_or_default();
                            text.push_str(part_text);
                            so_far.push(part_text);
                            if let Some(entries) = token_logprobs(part) {
                                if !logprobs.is_empty() {
                                    logprobs.push(',');
                                }
                                logprobs.push_str(entries);
                            }
                            annotations.extend(
                                part.get("annotations")
                                    .and_then(Value::as_array)
                                    .into_iter()
                                    .flatten()
                                    .filter_map(|a| chat_annotation(a, offset)),
                            );
                        }
                        Some("refusal") => refusal.push_str(
                            part.get("refusal")
                                .and_then(Value::as_str)
                                .unwrap_or_default(),
                        ),
                        _ => {}
                    }
                }
            }
            Some("reasoning") => {
                let t = reasoning_item_text(item);
                if !t.is_empty() {
                    reasoning.push(t);
                }
                items.extend(replayable(item).map(|item| {
                    ReasoningItem::raw(origin(provider_key), RawWire::Responses, item)
                }));
            }
            Some("image_generation_call") => images.extend(chat_image(item, images.len())),
            _ => calls.extend(chat_tool_call(item)),
        }
    }
    let mut message = ChatMessage::assistant("");
    message.content = (!text.is_empty() || calls.is_empty()).then_some(text);
    if !reasoning.is_empty() {
        message.extra.insert(
            "reasoning_content".into(),
            reasoning.join(REASONING_SEPARATOR).into(),
        );
    }
    if !refusal.is_empty() {
        message.extra.insert("refusal".into(), refusal.into());
    }
    if !annotations.is_empty() {
        message
            .extra
            .insert("annotations".into(), annotations.into());
    }
    if !images.is_empty() {
        message.extra.insert("images".into(), images.into());
    }
    let finish_reason = finish_reason(&raw, !calls.is_empty());
    if !calls.is_empty() {
        message.extra.insert("tool_calls".into(), calls.into());
    }
    if !items.is_empty() {
        items.extend(phases);
    }
    message.reasoning_blocks = items;
    let usage = usage(&raw)?.unwrap_or_default();
    Ok(ChatResponse {
        provider_fields: Default::default(),
        id: raw
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        model: raw
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        message,
        finish_reason,
        logprobs: chat_logprobs(&logprobs),
        more_choices: Vec::new(),
        usage,
        service_tier: service_tier(&raw),
    })
}

// ─── Stream ─────────────────────────────────────────────────────────────────

#[derive(Default)]
struct StreamState {
    id: String,
    model: String,
    service_tier: Option<ServiceTier>,
    image_tool: ImageToolCall,
    /// Output item id → (tool call index, whether arguments streamed).
    calls: Vec<(String, u32, bool)>,
    reasoning_items: u32,
    /// The latest reasoning item, until the next output item tells whether a
    /// message's `phase` goes with it.
    held_reasoning: Option<ReasoningItem>,
    reasoning_streamed: bool,
    pending_separator: bool,
    /// Characters of answer text streamed so far.
    text_chars: u64,
    text_so_far: TextSoFar,
    /// The phase of a message that began after the reasoning state was sent,
    /// until its text arrives.
    pending_phase: Option<ReasoningItem>,
    /// Where each text part, by its item and part index, starts in the
    /// message.
    part_starts: HashMap<(u64, u64), u64>,
    images: usize,
    /// A terminal `response.completed` / `response.incomplete` arrived.
    finished: bool,
}

impl StreamState {
    fn chunk(&self, delta: ChatDelta) -> ChatChunk {
        ChatChunk {
            provider_fields: Default::default(),
            id: self.id.clone(),
            model: self.model.clone(),
            choice_index: 0,
            delta,
            finish_reason: None,
            logprobs: None,
            usage: None,
            service_tier: self.service_tier.clone(),
            accounting_usage: None,
        }
    }

    fn phase_of(&self, item: &Value) -> Option<ReasoningItem> {
        message_phase(item, &self.text_so_far, &self.image_tool.provider_key_id)
    }

    fn state_chunk(&mut self, items: impl IntoIterator<Item = ReasoningItem>) -> ChatChunk {
        let mut reasoning_blocks = Vec::new();
        for item in items {
            let index = self.reasoning_items;
            self.reasoning_items += 1;
            reasoning_blocks.push(ReasoningDelta { index, item });
        }
        self.chunk(ChatDelta {
            reasoning_blocks,
            ..Default::default()
        })
    }

    fn call(&self, item_id: &str) -> Option<&(String, u32, bool)> {
        self.calls.iter().find(|(id, ..)| id == item_id)
    }

    fn tool_call_chunk(&self, call: Value) -> ChatChunk {
        self.chunk(ChatDelta {
            tool_calls: Some(vec![call]),
            ..Default::default()
        })
    }

    fn reasoning_chunk(&mut self, text: &str) -> Option<ChatChunk> {
        if text.is_empty() {
            return None;
        }
        let mut out = String::new();
        if std::mem::take(&mut self.pending_separator) && self.reasoning_streamed {
            out.push_str(REASONING_SEPARATOR);
        }
        out.push_str(text);
        self.reasoning_streamed = true;
        Some(self.chunk(ChatDelta {
            reasoning_content: Some(out),
            ..Default::default()
        }))
    }

    /// The chunks one stream event becomes.
    fn on_event(
        &mut self,
        event: &Value,
        wire: UpstreamWire,
    ) -> Result<Vec<ChatChunk>, BridgeError> {
        let str_of = |key: &str| event.get(key).and_then(Value::as_str).unwrap_or_default();
        let mut out = Vec::new();
        let kind = str_of("type");
        if kind.starts_with("response.") {
            if let Some(reasoning) = self.held_reasoning.take() {
                let item = event.get("item").unwrap_or(&Value::Null);
                let phase = self.phase_of(item);
                out.push(self.state_chunk(std::iter::once(reasoning).chain(phase)));
            } else if kind == "response.output_item.added" && self.reasoning_items > 0 {
                self.pending_phase = self.phase_of(event.get("item").unwrap_or(&Value::Null));
            }
        }
        match kind {
            "response.created" => {
                let response = event.get("response").unwrap_or(&Value::Null);
                self.id = response
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .into();
                self.model = response
                    .get("model")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .into();
                out.push(self.chunk(ChatDelta {
                    role: Some(Role::Assistant),
                    ..Default::default()
                }));
            }
            "response.output_item.added" => {
                let item = event.get("item").unwrap_or(&Value::Null);
                if let Some(mut call) = chat_tool_call(item) {
                    let index = self.calls.len() as u32;
                    self.calls.push((
                        item.get("id")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .into(),
                        index,
                        false,
                    ));
                    call["index"] = index.into();
                    // Arguments follow as deltas.
                    for slot in ["/function/arguments", "/custom/input"] {
                        if let Some(v) = call.pointer_mut(slot) {
                            *v = "".into();
                        }
                    }
                    out.push(self.tool_call_chunk(call));
                }
            }
            kind @ ("response.function_call_arguments.delta"
            | "response.custom_tool_call_input.delta") => {
                let delta = str_of("delta");
                if let Some(entry) = self
                    .calls
                    .iter_mut()
                    .find(|(id, ..)| id == str_of("item_id"))
                {
                    entry.2 |= !delta.is_empty();
                    let index = entry.1;
                    let call = if kind == "response.function_call_arguments.delta" {
                        json!({"index": index, "function": {"arguments": delta}})
                    } else {
                        json!({"index": index, "custom": {"input": delta}})
                    };
                    out.push(self.tool_call_chunk(call));
                }
            }
            "response.output_item.done" => {
                let item = event.get("item").unwrap_or(&Value::Null);
                match item.get("type").and_then(Value::as_str) {
                    Some("reasoning") => {
                        self.held_reasoning = replayable(item).map(|item| {
                            ReasoningItem::raw(
                                origin(&self.image_tool.provider_key_id),
                                RawWire::Responses,
                                item,
                            )
                        });
                    }
                    Some("image_generation_call") => {
                        if let Some(image) = chat_image(item, self.images) {
                            self.images += 1;
                            out.push(self.chunk(ChatDelta {
                                extra: Map::from_iter([("images".into(), json!([image]))]),
                                ..Default::default()
                            }));
                        }
                    }
                    Some("function_call" | "custom_tool_call") => {
                        let id = item.get("id").and_then(Value::as_str).unwrap_or_default();
                        match self.call(id) {
                            // Arguments that never streamed arrive whole here.
                            Some((_, index, false)) => {
                                let index = *index;
                                if let Some(mut call) = chat_tool_call(item) {
                                    call["index"] = index.into();
                                    if let Some(c) = call.as_object_mut() {
                                        c.shift_remove("id");
                                        c.shift_remove("type");
                                    }
                                    for slot in ["/function/name", "/custom/name"] {
                                        if let Some(name) = call.pointer_mut(slot) {
                                            *name = Value::Null;
                                        }
                                    }
                                    strip_nulls(&mut call);
                                    out.push(self.tool_call_chunk(call));
                                }
                            }
                            Some(_) => {}
                            None => {
                                if let Some(mut call) = chat_tool_call(item) {
                                    let index = self.calls.len() as u32;
                                    self.calls.push((id.into(), index, true));
                                    call["index"] = index.into();
                                    out.push(self.tool_call_chunk(call));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            "response.reasoning_summary_part.added" => self.pending_separator = true,
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                out.extend(self.reasoning_chunk(str_of("delta")));
            }
            "response.output_text.delta" => {
                let delta = str_of("delta");
                self.part_starts
                    .entry(part_key(event))
                    .or_insert(self.text_chars);
                self.text_chars += delta.chars().count() as u64;
                self.text_so_far.push(delta);
                if !delta.is_empty() {
                    let phase = self.pending_phase.take();
                    out.extend(phase.map(|phase| self.state_chunk([phase])));
                }
                let logprobs = token_logprobs(event).and_then(chat_logprobs);
                if !delta.is_empty() || logprobs.is_some() {
                    let mut chunk = self.chunk(ChatDelta {
                        content: (!delta.is_empty()).then(|| delta.into()),
                        ..Default::default()
                    });
                    chunk.logprobs = logprobs;
                    out.push(chunk);
                }
            }
            "response.refusal.delta" => {
                let delta = str_of("delta");
                if !delta.is_empty() {
                    out.push(self.chunk(ChatDelta {
                        extra: Map::from_iter([("refusal".into(), delta.into())]),
                        ..Default::default()
                    }));
                }
            }
            "response.output_text.annotation.added" => {
                let offset = self.part_starts.get(&part_key(event)).copied();
                let offset = offset.unwrap_or(self.text_chars);
                if let Some(annotation) = event
                    .get("annotation")
                    .and_then(|a| chat_annotation(a, offset))
                {
                    out.push(self.chunk(ChatDelta {
                        extra: Map::from_iter([("annotations".into(), json!([annotation]))]),
                        ..Default::default()
                    }));
                }
            }
            "response.completed" | "response.incomplete" => {
                let response = event.get("response").unwrap_or(&Value::Null);
                // Only here: `response.created` may name the requested tier.
                self.service_tier = service_tier(response);
                self.finished = true;
                self.image_tool.record(response);
                let mut last = self.chunk(ChatDelta::default());
                last.finish_reason = Some(finish_reason(response, !self.calls.is_empty()));
                last.usage = usage(response)?;
                out.push(last);
            }
            "response.failed" => {
                return Err(reported_error(
                    event.pointer("/response/error").filter(|e| !e.is_null()),
                    wire,
                ));
            }
            "error" => {
                // OpenAI documents the fields on the event itself, and sends
                // them, as Azure does, under `error`.
                if let Some(error) = event.get("error").filter(|e| !holds_nothing(e)) {
                    return Err(reported_error(Some(error), wire));
                }
                let mut error = event.clone();
                if let Some(e) = error.as_object_mut() {
                    e.shift_remove("type");
                    e.shift_remove("sequence_number");
                }
                return Err(reported_error(Some(&error), wire));
            }
            _ => {}
        }
        Ok(out)
    }
}

/// The text part a stream event belongs to.
fn part_key(event: &Value) -> (u64, u64) {
    let index = |key| event.get(key).and_then(Value::as_u64).unwrap_or(0);
    (index("output_index"), index("content_index"))
}

fn strip_nulls(value: &mut Value) {
    if let Value::Object(map) = value {
        map.retain(|_, v| !v.is_null());
        map.values_mut().for_each(strip_nulls);
    }
}

/// The largest stream event read. The events that end a response repeat all
/// of it, `logprobs` included, which a long answer takes past
/// [`aisix_gateway::sse::MAX_SSE_FRAME_BYTES`].
const MAX_EVENT_BYTES: usize = 128 * 1024 * 1024;

/// An event past this size is looked at before it is read, for whether it
/// only repeats text that already streamed.
const LARGE_EVENT_BYTES: usize = 16 * 1024;

/// A stream event as [`StreamState::on_event`] reads it: whole, less what a
/// large one repeats of the answer.
fn read_event(payload: &str) -> Result<Value, BridgeError> {
    const KIND: Keep = Keep::Only(&[
        ("type", Keep::All),
        ("item", Keep::Only(&[("type", Keep::All)])),
    ]);
    // What `crate::hosted_tools` reads.
    const TOOL: Keep = Keep::Only(&[("type", Keep::All), ("model", Keep::All)]);
    const CALL: Keep = Keep::Only(&[("svg_usage", Keep::All)]);
    const TERMINAL: Keep = Keep::Only(&[
        ("type", Keep::All),
        (
            "response",
            Keep::Only(&[
                ("status", Keep::All),
                ("incomplete_details", Keep::All),
                ("usage", Keep::All),
                ("service_tier", Keep::All),
                ("tools", Keep::Each(&TOOL)),
                ("tool_usage", Keep::All),
                ("output", Keep::Each(&CALL)),
            ]),
        ),
    ]);
    let read = |keep| {
        json_keep::parse(payload, keep)
            .map_err(|e| BridgeError::upstream_json_decode("Responses stream event", &e))
    };
    if payload.len() <= LARGE_EVENT_BYTES {
        return read(TEXT_PART);
    }
    let kind = read(KIND)?;
    let named = |v: Option<&Value>| v.and_then(Value::as_str).map(str::to_owned);
    match named(kind.get("type")).as_deref() {
        Some("response.output_text.done" | "response.content_part.done") => Ok(kind),
        Some("response.output_item.done")
            if named(kind.pointer("/item/type")).as_deref() == Some("message") =>
        {
            Ok(kind)
        }
        Some("response.completed" | "response.incomplete") => read(TERMINAL),
        _ => read(TEXT_PART),
    }
}

fn event_stream<S>(
    byte_stream: S,
    image_tool: ImageToolCall,
    wire: UpstreamWire,
) -> impl futures::Stream<Item = Result<ChatChunk, BridgeError>> + Send
where
    S: futures::Stream<Item = reqwest::Result<bytes::Bytes>> + Send + 'static,
{
    async_stream::try_stream! {
        let mut state = StreamState { image_tool, ..Default::default() };
        let mut decoder = SseDecoder::with_max_frame_bytes(MAX_EVENT_BYTES);
        let mut stream = Box::pin(byte_stream);
        'outer: while let Some(next) = stream.next().await {
            let bytes = next.map_err(|e| BridgeError::http_transport(&e))?;
            let events = decoder
                .feed(bytes.as_ref())
                .map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?;
            for event in events {
                if let SseEvent::Data(payload) = event {
                    for chunk in state.on_event(&read_event(&payload)?, wire)? {
                        yield chunk;
                    }
                    // The terminal event ends the response; the upstream
                    // may leave the connection open.
                    if state.finished {
                        break 'outer;
                    }
                }
            }
        }
        if !state.finished {
            if let Some(SseEvent::Data(payload)) = decoder
                .finish()
                .map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?
            {
                for chunk in state.on_event(&read_event(&payload)?, wire)? {
                    yield chunk;
                }
            }
        }
        if !state.finished {
            Err(BridgeError::StreamAborted)?;
        }
    }
}

// ─── The /v1/chat/completions carrier ───────────────────────────────────────

fn is_responses_item(item: &ReasoningItem) -> bool {
    matches!(
        item.block,
        ReasoningBlock::Raw {
            wire: RawWire::Responses,
            ..
        }
    )
}

/// The `thinking_blocks` element carrying `envelope`: a `thinking` block
/// holding the readable reasoning, or a `redacted_thinking` block when
/// there is none — the block shapes `/v1/messages` carries an envelope in.
fn carrier_block(envelope: String, reasoning: Option<&str>) -> Value {
    match reasoning.filter(|t| !t.is_empty()) {
        Some(text) => json!({"type": "thinking", "thinking": text, "signature": envelope}),
        None => json!({"type": "redacted_thinking", "data": envelope}),
    }
}

fn seal(items: Vec<ReasoningItem>, key: &EnvelopeKey) -> Option<String> {
    TurnState {
        items,
        fields: None,
    }
    .seal(key)
}

/// Move a `/v1/chat/completions` answer's Responses reasoning state into
/// one sealed `thinking_blocks` element for the caller to hand back. The
/// state is dropped without a key to seal it with.
pub(crate) fn seal_message(message: &mut ChatMessage, key: Option<&EnvelopeKey>) {
    if !message.reasoning_blocks.iter().any(is_responses_item) {
        return;
    }
    let (items, rest) = std::mem::take(&mut message.reasoning_blocks)
        .into_iter()
        .partition(is_responses_item);
    message.reasoning_blocks = rest;
    if let Some(envelope) = key.and_then(|key| seal(items, key)) {
        let block = carrier_block(envelope, message.reasoning_text().as_deref());
        message
            .extra
            .insert("thinking_blocks".into(), json!([block]));
    }
}

/// [`seal_message`] for a response stream: each reasoning item, as it
/// completes, becomes a `delta.thinking_blocks` element carrying its
/// envelope, with the item's readable reasoning streamed so far.
pub(crate) fn seal_stream(
    stream: aisix_gateway::bridge::ChatEventStream,
    key: Option<EnvelopeKey>,
) -> aisix_gateway::bridge::ChatEventStream {
    let mut reasoning = String::new();
    let mut sealed: u32 = 0;
    Box::pin(stream.map(move |chunk| {
        let mut event = chunk?;
        let aisix_gateway::bridge::ChatEvent::Chunk(chunk) = &mut event else {
            return Ok(event);
        };
        if let Some(text) = &chunk.delta.reasoning_content {
            reasoning.push_str(text);
        }
        if !chunk
            .delta
            .reasoning_blocks
            .iter()
            .any(|d| is_responses_item(&d.item))
        {
            return Ok(event);
        }
        let (items, rest): (Vec<ReasoningDelta>, _) =
            std::mem::take(&mut chunk.delta.reasoning_blocks)
                .into_iter()
                .partition(|d| is_responses_item(&d.item));
        chunk.delta.reasoning_blocks = rest;
        let Some(key) = &key else {
            return Ok(event);
        };
        if let Some(envelope) = seal(items.into_iter().map(|d| d.item).collect(), key) {
            let mut block = carrier_block(envelope, Some(&std::mem::take(&mut reasoning)));
            block["index"] = sealed.into();
            sealed += 1;
            chunk
                .delta
                .extra
                .insert("thinking_blocks".into(), json!([block]));
        }
        Ok(event)
    }))
}

/// Open the envelopes a `/v1/chat/completions` caller hands back in an
/// assistant turn's `thinking_blocks`. Each comes off the Claude state it
/// was parsed as — an envelope is never a signature a Claude target
/// reads — and the Responses reasoning items it holds take its place,
/// each recording the provider key whose upstream returned it, which is
/// the only target [`build_request`] sends one to. An envelope that does
/// not open carries nothing.
pub(crate) fn open_replayed(req: &mut ChatFormat, key: Option<&EnvelopeKey>) {
    let carries_envelope = |item: &ReasoningItem| match &item.block {
        ReasoningBlock::Thinking {
            signature: Some(s), ..
        } => is_envelope(s),
        ReasoningBlock::Redacted { data } => is_envelope(data),
        _ => false,
    };
    for m in &mut req.messages {
        if m.role != Role::Assistant || !m.reasoning_blocks.iter().any(carries_envelope) {
            continue;
        }
        let blocks = std::mem::take(&mut m.reasoning_blocks);
        for item in blocks {
            if !carries_envelope(&item) {
                m.reasoning_blocks.push(item);
                continue;
            }
            let envelope = match &item.block {
                ReasoningBlock::Thinking {
                    signature: Some(s), ..
                } => s,
                ReasoningBlock::Redacted { data } => data,
                _ => continue,
            };
            if let Some(state) = key.and_then(|key| TurnState::open(envelope, key)) {
                m.reasoning_blocks
                    .extend(state.items.into_iter().filter(is_responses_item));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image_tool(provider_key_id: &str) -> ImageToolCall {
        ImageToolCall {
            provider_key_id: provider_key_id.to_owned(),
            ..Default::default()
        }
    }

    /// An answer as it is read off the wire.
    fn answer(body: Value) -> ResponseBody {
        serde_json::from_str(&body.to_string()).unwrap()
    }

    fn chat(body: Value) -> ChatFormat {
        serde_json::from_value(body).unwrap()
    }

    /// A client may merge two turns into one message, whose phases then name
    /// positions in each turn's own text.
    #[test]
    fn phases_of_merged_turns_never_repeat_text() {
        let mut before = TextSoFar::default();
        let mut phases = Vec::new();
        for text in ["", "Looking."] {
            before.push(text);
            phases.push(
                json!({"phase": "commentary", "start": before.len, "before": before.digest()}),
            );
        }
        phases.push(json!({"phase": "final_answer", "start": 0, "before": phases[0]["before"]}));
        assert_eq!(
            phased_messages("Looking.Found.Done.", &phases),
            [
                json!({"type": "message", "role": "assistant", "content": "Looking.Found.Done.", "phase": "final_answer"})
            ]
        );
    }

    /// The events that end a response repeat its text and `logprobs`. However
    /// large they are, the answer that already streamed ends normally.
    #[tokio::test]
    async fn closing_events_past_the_usual_frame_size_end_the_answer_normally() {
        let entry =
            json!({"token": "hi", "logprob": -0.5, "bytes": [104, 105], "top_logprobs": []});
        let entries = vec![json!({"token": "hi".repeat(50_000), "logprob": -0.5}); 200];
        let part = json!({"type": "output_text", "text": "hi", "logprobs": entries});
        let item = json!({"type": "message", "id": "m", "content": [part]});
        let events = [
            json!({"type": "response.created", "response": {"id": "r", "model": "x"}}),
            json!({"type": "response.output_text.delta", "delta": "hi", "logprobs": [entry]}),
            json!({"type": "response.output_text.done", "text": "hi", "logprobs": entries}),
            json!({"type": "response.content_part.done", "part": part}),
            json!({"type": "response.output_item.done", "item": item}),
            json!({"type": "response.completed", "response": {
                "status": "completed", "service_tier": "flex", "output": [item],
                "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4}}}),
        ]
        .map(|e| format!("data: {e}\n\n"));
        let largest = events.iter().map(String::len).max().unwrap();
        assert!(largest > aisix_gateway::sse::MAX_SSE_FRAME_BYTES);
        let wire = bytes::Bytes::from(events.concat());
        let reads = (0..wire.len())
            .step_by(64 * 1024)
            .map(move |at| Ok(wire.slice(at..wire.len().min(at + 64 * 1024))));
        let chunks: Vec<ChatChunk> = event_stream(
            futures::stream::iter(reads),
            image_tool("pk"),
            UpstreamWire::OpenAI,
        )
        .map(|c| c.unwrap())
        .collect()
        .await;
        let [_, text, last] = chunks.as_slice() else {
            panic!("{} chunks", chunks.len());
        };
        assert_eq!(text.delta.content.as_deref(), Some("hi"));
        assert_eq!(
            serde_json::to_value(&text.logprobs).unwrap(),
            json!({"content": [entry], "refusal": null})
        );
        assert_eq!(last.finish_reason, Some(FinishReason::Stop));
        assert_eq!(last.usage.as_ref().unwrap().prompt_tokens, 3);
        assert!(last.service_tier.is_some());
    }

    /// A consumer that finishes its response at the end of the stream must
    /// not wait for an upstream that leaves the connection open.
    #[tokio::test]
    async fn the_stream_ends_at_the_terminal_event_on_an_open_connection() {
        let events = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",",
            "\"usage\":{\"input_tokens\":3,\"output_tokens\":1,\"total_tokens\":4}}}\n\n",
            "data: [DO",
        );
        let upstream = futures::stream::iter([Ok(bytes::Bytes::from(events))])
            .chain(futures::stream::pending());
        let chunks = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            event_stream(upstream, image_tool("pk"), UpstreamWire::OpenAI).collect::<Vec<_>>(),
        )
        .await
        .expect("the stream did not end at response.completed");
        let last = chunks.last().unwrap().as_ref().unwrap();
        assert!(last.finish_reason.is_some() && last.usage.is_some());
    }

    #[test]
    fn a_chat_request_maps_onto_the_responses_fields() {
        let req = chat(json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "developer", "content": "dev"},
                {"role": "user", "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "https://x/y.png", "detail": "low"}},
                    {"type": "file", "file": {"file_data": "data:application/pdf;base64,AA==", "filename": "a.pdf"}},
                ]},
                {"role": "assistant", "content": "calling", "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "42"},
            ],
            "max_tokens": 10,
            "max_completion_tokens": 20,
            "temperature": 0.5,
            "top_p": 0.9,
            "reasoning_effort": "low",
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}, "strict": true}},
            "tools": [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}],
            "tool_choice": {"type": "function", "function": {"name": "f"}},
            "parallel_tool_calls": false,
            "user": "u",
            "metadata": {"k": "v"},
            "stop": ["x"], "n": 2, "logprobs": true, "presence_penalty": 1, "frequency_penalty": 1, "seed": 7,
            "stream_options": {"include_usage": true},
        }));
        let body = build_request(&req, "gpt-x", "pk", true);
        assert_eq!(
            body,
            json!({
                "model": "gpt-x",
                "stream": true,
                "input": [
                    {"type": "message", "role": "system", "content": "be brief"},
                    {"type": "message", "role": "developer", "content": "dev"},
                    {"type": "message", "role": "user", "content": [
                        {"type": "input_text", "text": "look"},
                        {"type": "input_image", "image_url": "https://x/y.png", "detail": "low"},
                        {"type": "input_file", "file_data": "data:application/pdf;base64,AA==", "filename": "a.pdf"},
                    ]},
                    {"type": "message", "role": "assistant", "content": "calling"},
                    {"type": "function_call", "call_id": "call_1", "name": "f", "arguments": "{\"a\":1}"},
                    {"type": "function_call_output", "call_id": "call_1", "output": "42"},
                ],
                "max_output_tokens": 20,
                "temperature": 0.5,
                "top_p": 0.9,
                "reasoning": {"effort": "low"},
                "text": {"format": {"type": "json_schema", "name": "s", "schema": {"type": "object"}, "strict": true}},
                "tools": [{"type": "function", "name": "f", "description": "d", "parameters": {"type": "object"}, "strict": false}],
                "tool_choice": {"type": "function", "name": "f"},
                "parallel_tool_calls": false,
                "user": "u",
                "metadata": {"k": "v"},
                "include": ["message.output_text.logprobs"],
            })
        );
    }

    #[test]
    fn a_store_set_on_the_responses_ingress_goes_back_up() {
        let mut req = chat(json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}));
        req.responses_store = Some(false);
        assert_eq!(
            build_request(&req, "gpt-x", "pk", false)["store"],
            json!(false)
        );
        assert!(serde_json::to_value(&req).unwrap().get("store").is_none());
    }

    #[test]
    fn a_caller_asking_for_reasoning_gets_a_summary() {
        let summary = |extra: Value, asked: bool| {
            let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let mut req = chat(body);
            req.thoughts_requested = asked;
            build_request(&req, "gpt-x", "pk", false)["reasoning"].clone()
        };
        assert_eq!(
            summary(json!({"reasoning_effort": "high"}), true),
            json!({"effort": "high", "summary": "auto"})
        );
        assert_eq!(
            summary(json!({"reasoning": {"effort": "low"}}), false),
            json!({"effort": "low", "summary": "auto"})
        );
        assert_eq!(
            summary(
                json!({"reasoning": {"effort": "low", "summary": "concise"}}),
                true
            ),
            json!({"effort": "low", "summary": "concise"})
        );
        // An effort an operator mapping wrote, not the caller.
        assert_eq!(
            summary(json!({"reasoning_effort": "high"}), false),
            json!({"effort": "high"})
        );
        assert_eq!(
            summary(json!({"reasoning_effort": "none"}), true),
            json!({"effort": "none"})
        );
        assert_eq!(summary(json!({}), false), Value::Null);

        let mut req = chat(
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "high"}),
        );
        req.thoughts_requested = true;
        req.responses_reasoning_summary = Some(json!("detailed"));
        assert_eq!(
            build_request(&req, "gpt-x", "pk", false)["reasoning"],
            json!({"effort": "high", "summary": "detailed"})
        );
    }

    #[test]
    fn store_and_include_go_only_as_the_caller_set_them() {
        let plain = chat(json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}));
        let body = build_request(&plain, "gpt-x", "pk", false);
        assert!(body.get("store").is_none() && body.get("include").is_none());
        let req = chat(json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}], "logprobs": true,
            "store": false, "include": ["reasoning.encrypted_content", "message.output_text.logprobs"],
        }));
        let body = build_request(&req, "gpt-x", "pk", false);
        assert_eq!(body["store"], json!(false));
        assert_eq!(
            body["include"],
            json!([
                "reasoning.encrypted_content",
                "message.output_text.logprobs"
            ])
        );
    }

    #[test]
    fn include_keeps_the_first_of_each_entry_in_the_callers_order() {
        let req = chat(json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}], "logprobs": true,
            "include": ["b", {"k": [1]}, "a", "b", 1, {"k": [1]}, 1.0, null, null],
        }));
        assert_eq!(
            build_request(&req, "gpt-x", "pk", false)["include"],
            json!(["b", {"k": [1]}, "a", 1, 1.0, null, "message.output_text.logprobs"])
        );
    }

    #[test]
    fn a_tool_result_takes_the_kind_of_the_call_it_answers() {
        let req = chat(json!({"model": "m", "messages": [
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "custom", "custom": {"name": "run", "input": "x"}},
                {"id": "f1", "type": "function", "function": {"name": "look", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "f1", "content": "1"},
            {"role": "tool", "tool_call_id": "c1", "content": "2"},
            {"role": "tool", "tool_call_id": "none", "content": "3"},
        ]}));
        let body = build_request(&req, "gpt-x", "pk", false);
        let kinds: Vec<_> = body["input"].as_array().unwrap()[2..]
            .iter()
            .map(|i| (i["type"].as_str().unwrap(), i["call_id"].as_str().unwrap()))
            .collect();
        assert_eq!(
            kinds,
            [
                ("function_call_output", "f1"),
                ("custom_tool_call_output", "c1"),
                ("function_call_output", "none"),
            ]
        );
    }

    #[test]
    fn a_reasoning_item_goes_back_by_id_with_what_it_carries() {
        let item = json!({"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "t"}],
            "status": "completed"});
        assert_eq!(
            replayable(&item),
            Some(
                json!({"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "t"}]})
            )
        );
        let encrypted =
            json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"});
        assert_eq!(replayable(&encrypted), Some(encrypted.clone()));
        assert_eq!(
            replayable(&json!({"type": "reasoning", "summary": []})),
            None
        );
    }

    #[test]
    fn reasoning_goes_back_only_to_its_own_key_ahead_of_the_calls() {
        let mut req = chat(json!({"model": "m", "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c", "content": "r"},
        ]}));
        let item =
            json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"});
        req.messages[1].reasoning_blocks = vec![ReasoningItem::raw(
            origin("pk-a"),
            RawWire::Responses,
            item.clone(),
        )];
        let same = build_request(&req, "g", "pk-a", false);
        assert_eq!(
            same["input"][1],
            json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"})
        );
        assert_eq!(same["input"][2]["type"], json!("function_call"));
        let other = build_request(&req, "g", "pk-b", false);
        assert_eq!(other["input"][1]["type"], json!("function_call"));
    }

    #[test]
    fn a_response_maps_onto_a_chat_answer() {
        let raw = json!({
            "id": "resp_1", "model": "gpt-x", "status": "completed",
            "output": [
                {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "think"}], "encrypted_content": "enc"},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi", "annotations": []}]},
                {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "f", "arguments": "{}"},
            ],
            "usage": {"input_tokens": 10, "input_tokens_details": {"cached_tokens": 4},
                      "output_tokens": 7, "output_tokens_details": {"reasoning_tokens": 3}, "total_tokens": 17},
        });
        let resp = response_into_chat(answer(raw), "pk", UpstreamWire::OpenAI).unwrap();
        assert_eq!(resp.message.content.as_deref(), Some("hi"));
        assert_eq!(resp.message.extra["reasoning_content"], json!("think"));
        assert_eq!(
            resp.message.extra["tool_calls"],
            json!([{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}])
        );
        assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
        assert_eq!(resp.message.reasoning_blocks.len(), 1);
        assert_eq!(resp.usage.prompt_tokens, 10);
        assert_eq!(resp.usage.cached_prompt_tokens, 4);
        assert_eq!(resp.usage.completion_tokens, 7);
        assert_eq!(resp.usage.reasoning_tokens, 3);
        assert_eq!(resp.usage.upstream_total_tokens, 17);
    }

    #[test]
    fn a_chat_location_moves_up_into_the_web_search_tool() {
        let req = chat(
            json!({"model": "m", "messages": [{"role": "user", "content": "q"}],
            "web_search_options": {"search_context_size": "low",
                "user_location": {"type": "approximate", "approximate": {"country": "US", "city": "Austin"}}}}),
        );
        assert_eq!(
            build_request(&req, "g", "pk", false)["tools"],
            json!([{"type": "web_search", "search_context_size": "low",
                "user_location": {"type": "approximate", "country": "US", "city": "Austin"}}])
        );
    }

    #[test]
    fn inline_audio_goes_up_as_a_data_url() {
        let req = chat(
            json!({"model": "m", "messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": "AAA=", "format": "mp3"}}]}]}),
        );
        assert_eq!(
            build_request(&req, "g", "pk", false)["input"][0]["content"],
            json!([{"type": "input_audio", "audio_url": "data:audio/mpeg;base64,AAA="}])
        );
    }

    #[test]
    fn a_background_run_is_not_an_answer() {
        let raw = json!({"status": "queued", "output": []});
        assert!(matches!(
            response_into_chat(answer(raw), "pk", UpstreamWire::OpenAI),
            Err(BridgeError::InvalidRequest(_))
        ));
    }

    #[test]
    fn output_text_logprobs_come_back_on_the_choice() {
        let entry =
            json!({"token": "hi", "logprob": -0.5, "bytes": [104, 105], "top_logprobs": []});
        let raw = json!({"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": "hi", "annotations": [], "logprobs": [entry]},
            {"type": "output_text", "text": "hi", "annotations": [], "logprobs": [entry]}]}]});
        let resp = response_into_chat(answer(raw), "pk", UpstreamWire::OpenAI).unwrap();
        assert_eq!(
            serde_json::to_value(&resp.logprobs).unwrap(),
            json!({"content": [entry, entry], "refusal": null})
        );
        let plain = json!({"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": "hi", "annotations": [], "logprobs": []}]}]});
        assert_eq!(
            response_into_chat(answer(plain), "pk", UpstreamWire::OpenAI)
                .unwrap()
                .logprobs
                .map(|l| l.as_str().to_owned()),
            None
        );
    }

    /// The item a later turn hands back must keep what the upstream needs:
    /// one that stores nothing returns the reasoning text itself.
    #[test]
    fn a_reasoning_item_keeps_the_text_an_upstream_wrote_into_it() {
        let content = json!([{"type": "reasoning_text", "text": "because"}]);
        let item = json!({"type": "reasoning", "id": "rs_1", "summary": [], "content": content});
        assert_eq!(replayable(&item), Some(item));
        let empty = json!({"type": "reasoning", "id": "rs_1", "summary": [], "content": []});
        assert_eq!(replayable(&empty).unwrap().get("content"), None);
    }

    fn stream_chunks(
        events: Vec<Value>,
        wire: UpstreamWire,
    ) -> Vec<Result<ChatChunk, BridgeError>> {
        let wire_bytes: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
        let reads = futures::stream::iter([Ok(bytes::Bytes::from(wire_bytes))]);
        futures::executor::block_on(event_stream(reads, image_tool("pk"), wire).collect())
    }

    /// `response.created` may name the requested tier, so a stream that
    /// never ended names none.
    #[test]
    fn only_the_terminal_event_names_the_service_tier() {
        let created = json!({"type": "response.created",
            "response": {"id": "r", "model": "m", "service_tier": "priority"}});
        let delta = json!({"type": "response.output_text.delta", "delta": "hi"});
        let done = json!({"type": "response.completed",
            "response": {"status": "completed", "service_tier": "default"}});
        let cut = stream_chunks(vec![created.clone(), delta.clone()], UpstreamWire::OpenAI);
        assert!(matches!(cut.last(), Some(Err(BridgeError::StreamAborted))));
        assert!(cut.iter().flatten().all(|c| c.service_tier.is_none()));
        let whole = stream_chunks(vec![created, delta, done], UpstreamWire::OpenAI);
        let last = whole.last().unwrap().as_ref().unwrap();
        assert_eq!(
            last.service_tier,
            ServiceTier::openai(Some("default".into()))
        );
    }

    #[test]
    fn an_incomplete_response_finishes_on_length() {
        let raw = json!({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []});
        let resp = response_into_chat(answer(raw), "pk", UpstreamWire::OpenAI).unwrap();
        assert_eq!(resp.finish_reason, FinishReason::Length);
    }

    #[test]
    fn a_sealed_turn_opens_back_to_its_items() {
        let key = EnvelopeKey::derive(b"secret");
        let item = ReasoningItem::raw(
            origin("pk"),
            RawWire::Responses,
            json!({"type": "reasoning"}),
        );
        let mut answer = ChatMessage::assistant("a");
        answer
            .extra
            .insert("reasoning_content".into(), "why".into());
        answer.reasoning_blocks = vec![item.clone()];
        seal_message(&mut answer, Some(&key));
        assert!(answer.reasoning_blocks.is_empty());
        let block = answer.extra["thinking_blocks"][0].clone();
        assert_eq!(block["type"], json!("thinking"));
        assert_eq!(block["thinking"], json!("why"));

        let mut req = chat(json!({"model": "m", "messages": [
            {"role": "assistant", "content": "a", "thinking_blocks": [block]}]}));
        // Parsed as Claude state until opened.
        assert!(req.messages[0].reasoning_blocks[0].claude_block().is_some());
        open_replayed(&mut req, Some(&key));
        assert_eq!(req.messages[0].reasoning_blocks, vec![item]);

        let mut foreign = req.clone();
        foreign.messages[0].reasoning_blocks =
            aisix_gateway::reasoning_state::from_thinking_blocks(&json!([
                answer.extra["thinking_blocks"][0]
            ]));
        open_replayed(&mut foreign, Some(&EnvelopeKey::derive(b"other")));
        assert!(foreign.messages[0].reasoning_blocks.is_empty());
    }
}
