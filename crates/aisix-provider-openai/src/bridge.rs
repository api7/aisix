//! `OpenAiBridge` — concrete [`Bridge`] implementation for OpenAI.
//!
//! Also reusable by OpenAI-compatible providers (DeepSeek, Gemini's
//! OpenAI-compat endpoint) since their request/response wire shapes
//! match the `/chat/completions` surface almost exactly. Those crates
//! can wrap this bridge or construct it with a different `api_base`.
//!
//! Transport layer:
//! - `reqwest::Client` is shared across requests (connection reuse).
//! - `Authorization: Bearer <api_key>` sourced from the
//!   [`aisix_core::Model`]'s `provider_config`.
//! - Timeout comes from `BridgeContext::deadline` when present;
//!   otherwise the request runs to completion.
//!
//! Error mapping:
//! - reqwest transport error → `BridgeError::Transport`
//! - upstream non-2xx → `BridgeError::UpstreamStatus` (4xx passes through,
//!   5xx collapses to 502 via `http_status()` on the proxy side).
//! - malformed JSON from upstream → `BridgeError::UpstreamDecode`
//! - elapsed deadline → `BridgeError::Timeout { elapsed_ms }`

use aisix_core::{ProviderKey, RequestOverrides, ResponseOverrides};
use aisix_gateway::bridge::{ChatEvent, ChatEventStream};
use aisix_gateway::structured_output::close_object_schemas;
use aisix_gateway::url_cache::{cached_endpoint_url, EndpointUrl};
use aisix_gateway::{
    apply_request_headers, Bridge, BridgeContext, BridgeError, ChatChunk, ChatChunkStream,
    ChatFormat, ChatResponse, ChatText, ChatTextNeeds, EmbeddingRequest, EmbeddingResponse,
    SseDecoder, SseEvent, UpstreamHeaderContext,
};
use async_trait::async_trait;
use bytes::Bytes;
use futures::StreamExt;
use http::{
    header::{HeaderName, HeaderValue},
    HeaderMap,
};
use reqwest::{header, Client, StatusCode};
use serde_json::Value;
use std::time::{Duration, Instant};

use crate::overrides::{
    apply_content_list_to_string, apply_default_body_fields, apply_drop_params,
    apply_param_constraints, apply_param_renames_tracking, extract_reasoning_field,
};
use crate::wire::{
    build_request, drop_replayed_reasoning, embed_request_body, embed_response_into,
    has_mid_instruction, is_mistral, messages_from, messages_with_system_policy,
    response_into_chat_response_from, stream_chunk_into_chat_chunks,
    translated_chat_has_mid_instruction, with_system_placement_hint, DeveloperRoleMode,
    OpenAiEmbedResponse, OpenAiRequest, OpenAiResponse, OpenAiStreamChunk, ToolCallIndexer,
};

/// Whether this dispatch moves `max_tokens` to `max_completion_tokens`.
/// Only OpenAI's own API defines the second field; an OpenAI-compatible
/// platform (OpenRouter documents only `max_tokens`) gets the field the
/// caller sent.
fn renames_token_cap(key: &ProviderKey) -> bool {
    developer_role_mode(key) == DeveloperRoleMode::Preserve
}

fn developer_role_mode(key: &ProviderKey) -> DeveloperRoleMode {
    let provider = key.provider.trim();
    // Mirror `resolve_base`: a legacy empty-provider key with no explicit
    // base still reaches `OPENAI_DEFAULT_BASE`, so it must preserve the
    // canonical OpenAI wire role too.
    let uses_default_openai_base = provider.is_empty()
        && key
            .api_base
            .as_deref()
            .is_none_or(|base| base.trim().is_empty());
    if provider.eq_ignore_ascii_case("openai") || uses_default_openai_base {
        DeveloperRoleMode::Preserve
    } else {
        DeveloperRoleMode::MapToSystem
    }
}

/// The request with its tool-call thought signatures shaped for the target.
/// Google's OpenAI-compatible endpoint (a key of the `google` provider)
/// takes them in `extra_content.google.thought_signature`; every other
/// target sees base ids only, and Mistral, whose schema refuses unknown
/// fields, no signature field either.
fn with_thought_signatures_for_target<'a>(
    req: std::borrow::Cow<'a, ChatFormat>,
    ctx: &BridgeContext,
) -> std::borrow::Cow<'a, ChatFormat> {
    if is_google(&ctx.provider_key) {
        aisix_gateway::tool_calls::chat_with_google_thought_signatures(req, &ctx.provider_key_id)
    } else if crate::wire::is_mistral(&ctx.provider_key.provider) {
        aisix_gateway::tool_calls::chat_without_google_fields(req)
    } else {
        aisix_gateway::tool_calls::chat_without_thought_signatures(req)
    }
}

fn is_google(key: &ProviderKey) -> bool {
    key.provider.trim().eq_ignore_ascii_case("google")
}

/// Whether the provider key's settings change a chat request.
fn rewrites_chat(key: &ProviderKey) -> bool {
    key.request.as_ref().is_some_and(|r| r.rewrites_body())
        || key
            .response
            .as_ref()
            .is_some_and(|r| r.content_list_to_string)
}

/// Default OpenAI upstream host. Used only when `ProviderKey.api_base`
/// is empty AND the dispatching PK identifies the openai vendor — the
/// family-bridge safety guard in `resolve_base` refuses this fallback
/// for any non-openai vendor (would otherwise leak the vendor's API
/// key to api.openai.com).
pub const OPENAI_DEFAULT_BASE: &str = "https://api.openai.com/v1";

/// Path suffixes the bridge appends to `api_base` when building upstream
/// URLs. If an operator accidentally pastes the full upstream URL into
/// `api_base` (e.g. `https://api.openai.com/v1/chat/completions`),
/// strip the suffix so request building still produces a valid URL.
const OPENAI_ENDPOINT_SUFFIXES: &[&str] = &[
    "/chat/completions",
    "/completions",
    "/embeddings",
    "/images/generations",
    "/audio/transcriptions",
    "/audio/translations",
    "/audio/speech",
];

pub struct OpenAiBridge {
    client: Client,
}

impl OpenAiBridge {
    pub fn new() -> Self {
        Self::with_client(default_client())
    }

    pub fn with_client(client: Client) -> Self {
        Self { client }
    }

    /// The client this dispatch runs on: the bridge's shared one, unless
    /// the resolved Provider Key carries its own connection overrides
    /// (TLS trust settings, a name-resolution address).
    fn client_for(&self, ctx: &BridgeContext) -> Client {
        aisix_gateway::upstream_tls::client_for_provider_key(
            &self.client,
            ctx.provider_key.upstream_connection().as_ref(),
        )
    }

    /// Resolve `ProviderKey.api_base` into the canonical base URL the
    /// request handlers append paths onto. Tolerates common operator
    /// mistakes:
    ///
    /// - leading and trailing whitespace
    /// - trailing slash
    /// - accidental endpoint suffix (e.g. `/chat/completions` pasted
    ///   along with the host)
    /// - bare canonical OpenAI host without `/v1` (the bridge adds it)
    ///
    /// `/v1` synthesis happens **only for the canonical OpenAI host**.
    /// Corporate proxies, alternative deployments, and any non-default
    /// path the operator chose on purpose pass through unchanged after
    /// suffix stripping — the operator's intent on a non-canonical
    /// host wins.
    ///
    /// Family-bridge safety: when the dispatching `ProviderKey.provider`
    /// identifies a vendor that ISN'T openai AND `api_base` is empty,
    /// the bridge refuses to fall back to `OPENAI_DEFAULT_BASE` — that
    /// would silently route the vendor's API key to `api.openai.com`.
    /// Closes the openrouter / xai / future-long-tail half of
    /// api7/AISIX-Cloud#417. cp-api must populate `api_base` for every
    /// catalog vendor via adapter_map / provider_metadata.api_base_url.
    ///
    /// The routes that build their URL without this bridge (audio, image
    /// edits, jobs, realtime, responses, messages) resolve through
    /// `falls_back_to_openai_default` in `aisix-proxy`'s dispatch module,
    /// which states this same fallback plus the `adapter: openai` check
    /// that dispatch applies before an empty-vendor key ever reaches this
    /// bridge. Change the two together, or chat and the other routes
    /// disagree about where the same key goes.
    fn resolve_base(&self, ctx: &BridgeContext) -> Result<String, BridgeError> {
        let raw = match ctx.provider_key.api_base.as_deref() {
            Some(b) if !b.trim().is_empty() => b.trim().to_string(),
            _ => {
                // Vendor identity is the open-string `ProviderKey.provider`.
                // Normalize (trim + ascii_lowercase) before comparing so a
                // crafted PK with `"OpenAI"` / `"openai "` cannot bypass
                // the guard.
                let pk_vendor_raw = ctx.provider_key.provider.as_str();
                let pk_vendor_normalized = pk_vendor_raw.trim().to_ascii_lowercase();
                if !pk_vendor_normalized.is_empty() && pk_vendor_normalized != "openai" {
                    // Operator-facing detail (route, provider topology,
                    // remediation steps) goes to logs only — keep the
                    // customer-visible 500 body short and free of
                    // internal-product taxonomy (cp-api / adapter_map /
                    // provider_metadata field names are not part of any
                    // wire contract a customer should depend on).
                    tracing::error!(
                        target: "aisix_provider_openai::bridge",
                        pk_display_name = %ctx.provider_key.display_name,
                        pk_vendor = %pk_vendor_raw,
                        "provider_key has no api_base; family bridge refusing fallback to \
                         api.openai.com. Operator action: populate `api_base` on the \
                         ProviderKey resource (managed deployments: via adapter_map / \
                         provider_metadata.api_base_url on the control plane; standalone: \
                         directly on the resource)."
                    );
                    return Err(BridgeError::InvalidUpstreamConfig(format!(
                        "provider_key for vendor {pk_vendor_raw:?} has no upstream base URL \
                         configured"
                    )));
                }
                return Ok(OPENAI_DEFAULT_BASE.to_string());
            }
        };
        if crate::cohere::is_cohere(&ctx.provider_key.provider) {
            return Ok(format!(
                "{}{}",
                crate::cohere::api_root(strip_known_endpoint(&raw)),
                crate::cohere::COMPATIBILITY_PATH
            ));
        }
        Ok(normalize_api_base(&raw))
    }

    fn chat_url(&self, ctx: &BridgeContext) -> Result<EndpointUrl, BridgeError> {
        let chat_base = ctx
            .provider_key
            .openai_chat_endpoint()
            .and_then(|endpoint| endpoint.enabled_base());
        cached_endpoint_url(
            &ctx.provider_key_id,
            "openai/chat",
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &ctx.provider_key.provider,
                chat_base.unwrap_or(""),
            ],
            || {
                let base = match chat_base {
                    Some(base) => normalize_api_base(base),
                    None => self.resolve_base(ctx)?,
                };
                Ok(format!("{base}/chat/completions"))
            },
        )
    }

    /// Send the wire bytes of a chat request.
    async fn send_chat(
        &self,
        url: EndpointUrl,
        body: Bytes,
        has_mid_instruction: bool,
        ctx: &BridgeContext,
    ) -> Result<ChatResponse, BridgeError> {
        let key = api_key(ctx)?;
        let upstream = upstream_model(ctx)?;
        let headers = build_request_headers(key, &ctx.request_id, false, &ctx.header_ctx())?;
        let client = self.client_for(ctx);
        let mut outbound = aisix_gateway::headroom::prepare(
            url.post_on(&client).headers(headers).body(body),
            aisix_gateway::headroom::Wire::Chat,
            upstream,
        )
        .await?;
        let deadline = outbound.separate_provider_deadline(ctx.deadline);
        let started = Instant::now();

        with_deadline(deadline, started, async move {
            let resp = outbound.send().await?;

            let resp = aisix_gateway::tap_upstream_response(resp);
            let status = resp.status();
            if !status.is_success() {
                let error = Box::pin(map_http_error(status, resp)).await;
                return Err(with_system_placement_hint(
                    error,
                    has_mid_instruction,
                    &ctx.model,
                ));
            }
            let header_tier = aisix_gateway::chat::gemini_header_service_tier(resp.headers());

            let parsed: OpenAiResponse = aisix_gateway::decode_success_body(
                resp,
                aisix_gateway::UpstreamWire::OpenAI,
                started,
            )
            .await?;
            Ok(
                response_into_chat_response_from(parsed, &ctx.provider_key_id)
                    .with_fallback_service_tier(header_tier),
            )
        })
        .await
    }

    /// [`Self::send_chat`] for a stream.
    async fn send_chat_stream(
        &self,
        url: EndpointUrl,
        body: Bytes,
        has_mid_instruction: bool,
        ctx: &BridgeContext,
        relay: Option<Relay>,
    ) -> Result<ChatEventStream, BridgeError> {
        let key = api_key(ctx)?;
        let upstream = upstream_model(ctx)?;
        let headers = build_request_headers(key, &ctx.request_id, true, &ctx.header_ctx())?;
        let client = self.client_for(ctx);
        let outbound = aisix_gateway::headroom::prepare(
            url.post_on(&client).headers(headers).body(body),
            aisix_gateway::headroom::Wire::Chat,
            upstream,
        )
        .await?;
        let started = Instant::now();

        let resp = with_deadline(ctx.deadline, started, outbound.send()).await?;

        let resp = aisix_gateway::tap_upstream_response(resp);
        let status = resp.status();
        if !status.is_success() {
            let error = aisix_gateway::upstream_error_within(ctx.deadline, resp, |resp| {
                map_http_error(status, resp)
            })
            .await;
            return Err(with_system_placement_hint(
                error,
                has_mid_instruction,
                &ctx.model,
            ));
        }

        // Snapshot the response-side override knobs onto the stream
        // closure. `Option<String>` for the reasoning path is cheap and
        // means the stream can run after `ctx` drops.
        let reasoning_path = ctx
            .provider_key
            .response
            .as_ref()
            .and_then(|r| r.reasoning_field.clone());

        let header_tier = aisix_gateway::chat::gemini_header_service_tier(resp.headers());
        let byte_stream = aisix_gateway::upstream_sse_stream(resp);
        let indexer = ToolCallIndexer::for_provider_key(&ctx.provider_key_id);
        let stream = build_chunk_stream(byte_stream, reasoning_path, header_tier, indexer, relay);
        Ok(Box::pin(stream))
    }
}

fn chat_messages<'a>(
    req: &'a ChatFormat,
    ctx: &BridgeContext,
    url: &EndpointUrl,
) -> Vec<crate::wire::OpenAiMessage<'a>> {
    let mut messages = chat_messages_as_sent(req, ctx, url);
    if is_mistral(&ctx.provider_key.provider) {
        drop_replayed_reasoning(&mut messages);
    }
    messages
}

fn chat_messages_as_sent<'a>(
    req: &'a ChatFormat,
    ctx: &BridgeContext,
    url: &EndpointUrl,
) -> Vec<crate::wire::OpenAiMessage<'a>> {
    if !req.translated_from_other_api {
        return messages_from(req, developer_role_mode(&ctx.provider_key));
    }
    let official =
        matches!(url, EndpointUrl::Parsed(url) if url.host_str() == Some("api.openai.com"));
    let mode = if official {
        DeveloperRoleMode::Preserve
    } else {
        DeveloperRoleMode::MapToSystem
    };
    messages_with_system_policy(req, mode, !official, &ctx.model)
}

impl Default for OpenAiBridge {
    fn default() -> Self {
        Self::new()
    }
}

fn default_client() -> Client {
    aisix_gateway::client_builder()
        .build()
        .unwrap_or_else(|_| Client::new())
}

/// Strip a known endpoint suffix from `base`. Idempotent: if no known
/// suffix matches, returns the input with only the trailing slash trimmed.
fn strip_known_endpoint(base: &str) -> &str {
    let trimmed = base.trim_end_matches('/');
    for suffix in OPENAI_ENDPOINT_SUFFIXES {
        if let Some(rest) = trimmed.strip_suffix(suffix) {
            return rest.trim_end_matches('/');
        }
    }
    trimmed
}

/// `api_base` normalization for the OpenAI-compatible family bridge.
///
/// Normalization is intentionally **conservative**: it only
/// synthesizes the `/v1` segment when the operator pasted the bare
/// canonical `https://api.openai.com` host (a common copy-paste
/// habit). Corporate proxies, alternative deployments, and every
/// non-OpenAI vendor's upstream host pass through verbatim after
/// suffix stripping — the operator's path on a non-canonical host
/// is trusted as-is.
///
/// See [`OpenAiBridge::resolve_base`] for accepted forms.
fn normalize_api_base(base: &str) -> String {
    let stripped = strip_known_endpoint(base);
    normalize_canonical_openai(stripped)
}

/// Canonical OpenAI hosts. Both schemes covered for ops convenience —
/// in production only `https://` is meaningful.
const OPENAI_CANONICAL_HOSTS: &[&str] = &["https://api.openai.com", "http://api.openai.com"];

/// Add the canonical `/v1` segment if and only if the operator pasted
/// the bare canonical OpenAI host. Anything past the host root is left
/// as-is so non-default paths the operator chose on purpose win.
fn normalize_canonical_openai(base: &str) -> String {
    for host in OPENAI_CANONICAL_HOSTS {
        if base == *host {
            return format!("{host}/v1");
        }
    }
    base.to_string()
}

fn api_key(ctx: &BridgeContext) -> Result<&str, BridgeError> {
    let k = &ctx.provider_key.api_key;
    if k.is_empty() {
        return Err(BridgeError::InvalidUpstreamCredentials(
            "provider_key.api_key is empty".into(),
        ));
    }
    // Reject a secret that can't be a valid Authorization header value
    // (control bytes etc.) up front as customer-fixable config. Several
    // endpoints build the `Bearer {key}` header inline rather than via
    // build_request_headers, so validating here covers them all (#367).
    if HeaderValue::from_str(k).is_err() {
        return Err(BridgeError::InvalidUpstreamCredentials(
            "provider_key.api_key contains invalid header characters".into(),
        ));
    }
    Ok(k.as_str())
}

fn upstream_model(ctx: &BridgeContext) -> Result<&str, BridgeError> {
    ctx.model
        .model_name
        .as_deref()
        .ok_or_else(|| BridgeError::InvalidUpstreamConfig("model.model_name missing".into()))
}

async fn map_http_error(status: StatusCode, resp: reqwest::Response) -> BridgeError {
    aisix_gateway::capture_upstream_error_http(
        status,
        resp,
        aisix_gateway::UpstreamWire::OpenAI,
        parse_openai_error_envelope,
    )
    .await
}

/// The error of a non-2xx answer on a route that sends the request itself
/// rather than through a bridge (`/v1/responses` native, rerank, audio, image
/// edits): what [`map_http_error`] gives chat, for one read of the body.
pub async fn held_route_http_error(resp: reqwest::Response) -> BridgeError {
    aisix_gateway::upstream_status_parsed_from_response(
        resp,
        aisix_gateway::UpstreamWire::OpenAI,
        parse_openai_error_envelope,
    )
    .await
}

/// Parse the canonical OpenAI error envelope:
///
/// ```json
/// {"error": {"message": "...", "type": "...", "code": "...", "param": "..."}}
/// ```
///
/// Returns `None` when the body is not JSON of that shape; the caller
/// falls back to the truncated raw body string for the `message` field
/// and emits a generic `upstream_error` envelope.
///
/// Reference: <https://platform.openai.com/docs/guides/error-codes/api-errors>
pub fn parse_openai_error_envelope(body: &[u8]) -> Option<aisix_gateway::UpstreamErrorView> {
    #[derive(serde::Deserialize)]
    struct Outer {
        error: Inner,
    }
    // Every field but the message is read leniently: compatible servers
    // send a numeric `code` (`429`) or a non-string `param`, and one such
    // field must not cost the caller the upstream's message.
    #[derive(serde::Deserialize)]
    struct Inner {
        message: Option<String>,
        #[serde(rename = "type", default)]
        kind: Option<Value>,
        #[serde(default)]
        code: Option<Value>,
        #[serde(default)]
        param: Option<Value>,
    }
    fn text(v: Option<Value>) -> Option<String> {
        match v? {
            Value::String(s) => Some(s),
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        }
    }
    let outer: Outer = serde_json::from_slice(body).ok()?;
    Some(aisix_gateway::UpstreamErrorView {
        kind: text(outer.error.kind),
        message: outer.error.message,
        code: text(outer.error.code),
        param: text(outer.error.param),
        native_body: None,
    })
}

/// Wrap a future in the optional deadline. `None` → no timeout.
/// Not an `async fn`: that would store `fut` once more for each branch.
fn with_deadline<T, F>(
    deadline: Option<Duration>,
    started: Instant,
    fut: F,
) -> impl std::future::Future<Output = Result<T, BridgeError>>
where
    F: std::future::Future<Output = Result<T, BridgeError>>,
{
    use futures::future::{Either, FutureExt};
    match deadline {
        None => Either::Left(fut),
        Some(d) => Either::Right(tokio::time::timeout(d, fut).map(move |sent| match sent {
            Ok(r) => r,
            Err(_) => Err(BridgeError::Timeout {
                elapsed_ms: started.elapsed().as_millis() as u64,
                cause: String::new(),
            }),
        })),
    }
}

/// The wire bytes of a chat request nothing rewrites, and whether it is a
/// translated one with an instruction after its opening messages
/// ([`translated_chat_has_mid_instruction`]). Written straight from the typed
/// request, since a JSON tree of it would be one more copy of every image it
/// carries. `None` when the provider key's settings rewrite the body, or the
/// gateway owes its schema the strict closing: those work on the tree.
pub fn unrewritten_chat_body(
    req: &ChatFormat,
    mut typed: OpenAiRequest<'_>,
    renames_token_cap: bool,
    key: &aisix_core::ProviderKey,
) -> Option<Result<(Bytes, bool), BridgeError>> {
    if req.gateway_strict_schema || rewrites_chat(key) {
        return None;
    }
    if renames_token_cap {
        typed.rename_token_cap();
    }
    let mid_instruction =
        req.translated_from_other_api && has_mid_instruction(typed.messages.iter().map(|m| m.role));
    Some(outbound_bytes(&typed).map(|body| (body, mid_instruction)))
}

/// Convert the typed [`build_request`] output to a `serde_json::Value`
/// and apply every [`RequestOverrides`] / [`ResponseOverrides`] field
/// whose primitive lives in [`crate::overrides`]. Issue #302 §5 lays
/// out the apply order: `param_renames` → `param_constraints` →
/// `default_body_fields` (request side), `content_list_to_string`
/// (response side flag, but it transforms the *request* body before
/// send when the upstream only accepts string content per the common
/// gateway convention). Anything not configured is a no-op.
fn prepare_outbound_body<'a, T: serde::Serialize>(
    typed: &T,
    gateway_strict_schema: bool,
    renames_token_cap: bool,
    request: Option<&'a RequestOverrides>,
    response: Option<&ResponseOverrides>,
) -> Result<(Value, Option<&'a str>), BridgeError> {
    let mut body = serde_json::to_value(typed)
        .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))?;
    close_strict_response_format_schema(&mut body, gateway_strict_schema);
    let messages_field = apply_outbound_overrides(&mut body, renames_token_cap, request, response);
    Ok((body, messages_field))
}

/// The wire bytes of a chat request, and whether it is a translated one
/// with an instruction after its opening messages.
fn chat_body(
    req: &ChatFormat,
    typed: OpenAiRequest<'_>,
    ctx: &BridgeContext,
) -> Result<(Bytes, bool), BridgeError> {
    let key = &ctx.provider_key;
    let renames_token_cap = renames_token_cap(key);
    if let Some(body) = unrewritten_chat_body(req, typed.clone(), renames_token_cap, key) {
        ctx.note_chat_audio_format(req.extra.get("audio"));
        return body;
    }
    let (outbound, messages_field) = prepare_outbound_body(
        &typed,
        req.gateway_strict_schema,
        renames_token_cap,
        key.request.as_ref(),
        key.response.as_ref(),
    )?;
    ctx.note_chat_audio_format(outbound.get("audio"));
    Ok((
        outbound_bytes(&outbound)?,
        translated_chat_has_mid_instruction(req, &outbound, messages_field),
    ))
}

/// The override pipeline [`prepare_outbound_body`] runs, on a body the
/// caller already owns as a `Value`.
fn apply_outbound_overrides<'a>(
    body: &mut Value,
    renames_token_cap: bool,
    request: Option<&'a RequestOverrides>,
    response: Option<&ResponseOverrides>,
) -> Option<&'a str> {
    // Before `param_renames`, so an operator's explicit rename wins.
    if renames_token_cap {
        crate::reasoning::apply_max_completion_tokens(body);
    }
    let mut messages_field = Some("messages");
    if let Some(r) = request {
        messages_field = apply_param_renames_tracking(body, &r.param_renames, messages_field);
        if let Some(constraints) = &r.param_constraints {
            apply_param_constraints(body, constraints);
        }
        // A default `max_tokens` fills a cap the caller did not send, so it
        // is converted as well; a `max_tokens` already present here was put
        // back by the operator's own rename and stays.
        let had_max_tokens = body.get("max_tokens").is_some();
        apply_default_body_fields(body, &r.default_body_fields);
        if renames_token_cap && !had_max_tokens {
            crate::reasoning::apply_default_token_cap(body, &r.param_renames);
        }
    }
    if response.is_some_and(|r| r.content_list_to_string) {
        apply_content_list_to_string(body);
    }
    if let Some(r) = request {
        apply_drop_params(body, &r.drop_params);
    }
    messages_field
}

/// The wire bytes of an outbound body. Called where the `Value` is a
/// temporary, so it is gone before the upstream is awaited — see
/// [`aisix_gateway::json_body`].
fn outbound_bytes(body: &impl serde::Serialize) -> Result<Bytes, BridgeError> {
    aisix_gateway::json_body(body)
        .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))
}

/// The wire bytes of `body` with the key's request overrides applied. A key
/// that configures none has `body` written as it is, without a copy of it
/// built first.
pub fn request_bytes(
    body: &impl serde::Serialize,
    key: &aisix_core::ProviderKey,
) -> Result<Bytes, BridgeError> {
    let (request, response) = (key.request.as_ref(), key.response.as_ref());
    if request.is_some_and(|r| r.rewrites_body())
        || response.is_some_and(|r| r.content_list_to_string)
    {
        outbound_bytes(&prepare_outbound_body(body, false, false, request, response)?.0)
    } else {
        outbound_bytes(body)
    }
}

/// A request object written with `model` in place of its own `model`, or
/// without one.
pub struct WithModel<'a> {
    pub body: &'a Value,
    pub model: Option<&'a str>,
}

impl serde::Serialize for WithModel<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let Value::Object(fields) = self.body else {
            return self.body.serialize(s);
        };
        let mut map = s.serialize_map(None)?;
        for (key, value) in fields {
            if key != "model" {
                map.serialize_entry(key, value)?;
            } else if let Some(model) = self.model {
                map.serialize_entry(key, model)?;
            }
        }
        if let Some(model) = self.model.filter(|_| !fields.contains_key("model")) {
            map.serialize_entry("model", model)?;
        }
        map.end()
    }
}

/// Apply OpenAI strict mode's schema rule at the edge that declares it,
/// for a `strict` the gateway set itself (`gateway_strict_schema`, from
/// translating another protocol's structured output): when
/// `response_format.json_schema.strict` is true, every object in
/// the schema must carry `additionalProperties: false` and list each of
/// its declared properties in `required`, or the API rejects it.
///
/// Public because every OpenAI-wire edge has to apply it — Azure
/// OpenAI builds its own body from the same typed structs, and an
/// edge that skips this rejects a strict schema the caller never had
/// to write out in full.
///
/// This lives here rather than wherever the `response_format` was
/// assembled because the promotion is only correct for *this* wire. The
/// same normalised request also reaches the Anthropic, Bedrock and
/// Gemini edges, and there `required` is an ordinary keyword whose
/// contents are the caller's own statement — promoting it would silently
/// make their optional fields mandatory. A caller who sent `strict`
/// themselves gets their schema forwarded as written, and OpenAI's own
/// validation answers it.
pub fn close_strict_response_format_schema(body: &mut Value, gateway_strict_schema: bool) {
    if !gateway_strict_schema {
        return;
    }
    let Some(json_schema) = body.pointer_mut("/response_format/json_schema") else {
        return;
    };
    if json_schema.get("strict").and_then(|s| s.as_bool()) != Some(true) {
        return;
    }
    if let Some(schema) = json_schema.get_mut("schema") {
        close_object_schemas(schema);
    }
}

/// Build the base outbound `HeaderMap` (Authorization, Content-Type,
/// x-aisix-request-id, and optionally Accept: text/event-stream
/// for streaming calls), then merge any `default_headers` the PK carries.
/// Bridge-owned headers are inserted before the merge, which is what makes
/// a `default_headers` entry unable to displace them — that merge is
/// skip-if-present. A FORWARDED client header does displace the credential,
/// deliberately: see [`apply_request_headers`].
///
/// The previous `bridge_name` parameter + `X-Aisix-Bridge` outbound
/// header was removed in AISIX-Cloud#468: after the Phase A clean
/// cut (#375, closing AISIX-Cloud#417) most openai-family providers
/// no longer have a distinguishable per-vendor `with_name()`
/// identity, and operator-side diagnostics of which bridge served
/// a request are already covered by the DP's own `tracing::info!`
/// spans. Customer default_headers can no longer set this header
/// (per overrides.rs allowlist, also pruned), upstream APIs don't
/// read it, and the original #368 catch-Hub-typo motivation became
/// untestable for the family-keyed providers.
fn build_request_headers(
    api_key_str: &str,
    request_id: &str,
    sse: bool,
    hdr: &UpstreamHeaderContext<'_>,
) -> Result<HeaderMap, BridgeError> {
    let mut headers = HeaderMap::new();
    let auth = HeaderValue::from_str(&format!("Bearer {api_key_str}")).map_err(|e| {
        BridgeError::InvalidUpstreamCredentials(format!(
            "api key contains invalid header chars: {e}"
        ))
    })?;
    headers.insert(header::AUTHORIZATION, auth);
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    let rid = HeaderValue::from_str(request_id).map_err(|e| {
        BridgeError::Config(format!("request_id contains invalid header chars: {e}"))
    })?;
    headers.insert(HeaderName::from_static("x-aisix-request-id"), rid);
    if sse {
        headers.insert(
            header::ACCEPT,
            HeaderValue::from_static("text/event-stream"),
        );
    }
    apply_request_headers(&mut headers, hdr, "authorization");
    Ok(headers)
}

#[async_trait]
impl Bridge for OpenAiBridge {
    fn name(&self) -> &'static str {
        "openai"
    }

    fn wire_protocol(&self) -> &'static str {
        aisix_core::Adapter::Openai.wire_protocol()
    }

    async fn chat(
        &self,
        req: &ChatFormat,
        ctx: &BridgeContext,
    ) -> Result<ChatResponse, BridgeError> {
        self.chat_cow(std::borrow::Cow::Borrowed(req), ctx).await
    }

    async fn chat_cow(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<ChatResponse, BridgeError> {
        let req = with_thought_signatures_for_target(req, ctx);
        api_key(ctx)?;
        let upstream = upstream_model(ctx)?;
        let (req, charged) = crate::remote_media::inline_remote_media(req, ctx, false).await?;
        let ctx = &*charged;

        let url = self.chat_url(ctx)?;
        let (body, has_mid_instruction) = {
            let messages = chat_messages(&req, ctx, &url);
            let typed = build_request(&req, upstream, &messages, false);
            chat_body(&req, typed, ctx)?
        };
        // The owned request is not needed past its wire bytes.
        drop(req);
        self.send_chat(url, body, has_mid_instruction, ctx).await
    }

    fn chat_text(&self) -> Option<&dyn ChatText> {
        Some(self)
    }

    async fn embed(
        &self,
        req: &EmbeddingRequest,
        ctx: &BridgeContext,
    ) -> Result<EmbeddingResponse, BridgeError> {
        let key = api_key(ctx)?;
        let upstream = upstream_model(ctx)?;
        let mut request = embed_request_body(req, upstream);
        // OpenAI's own API defines neither field; NVIDIA NIM, Voyage,
        // OpenRouter and others on this wire do.
        if developer_role_mode(&ctx.provider_key) != DeveloperRoleMode::Preserve {
            request.input_type = req.input_type.as_deref();
            request.embedding_types = req.embedding_types.as_ref();
        }

        // Apply the PK's request overrides (param_renames / param_constraints /
        // default_body_fields / default_headers) just like `chat()` — operators
        // expect them on every endpoint that key serves, not chat only (#867
        // consistency follow-up). No-op when the PK carries no overrides.
        let body = request_bytes(&request, &ctx.provider_key)?;
        let headers = build_request_headers(key, &ctx.request_id, false, &ctx.header_ctx())?;
        let url = cached_endpoint_url(
            &ctx.provider_key_id,
            "openai/embeddings",
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &ctx.provider_key.provider,
            ],
            || Ok(format!("{}/embeddings", self.resolve_base(ctx)?)),
        )?;
        let client = self.client_for(ctx);
        let started = Instant::now();
        with_deadline(ctx.deadline, started, async move {
            let resp = url
                .post_on(&client)
                .headers(headers)
                .body(body)
                .send()
                .await
                .map_err(aisix_gateway::send_error(started))?;

            let resp = aisix_gateway::tap_upstream_response(resp);
            let status = resp.status();
            if !status.is_success() {
                return Err(map_http_error(status, resp).await);
            }

            let parsed: OpenAiEmbedResponse = aisix_gateway::decode_success_body(
                resp,
                aisix_gateway::UpstreamWire::OpenAI,
                started,
            )
            .await?;
            Ok(embed_response_into(parsed))
        })
        .await
    }

    async fn complete(
        &self,
        body: &serde_json::Value,
        ctx: &BridgeContext,
    ) -> Result<serde_json::Value, BridgeError> {
        let key = api_key(ctx)?;
        let upstream = upstream_model(ctx)?;

        // The PK's request overrides apply like `chat()` (#867 consistency
        // follow-up).
        let outbound = request_bytes(
            &WithModel {
                body,
                model: Some(upstream),
            },
            &ctx.provider_key,
        )?;
        let headers = build_request_headers(key, &ctx.request_id, false, &ctx.header_ctx())?;

        let url = cached_endpoint_url(
            &ctx.provider_key_id,
            "openai/completions",
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &ctx.provider_key.provider,
            ],
            || Ok(format!("{}/completions", self.resolve_base(ctx)?)),
        )?;
        let client = self.client_for(ctx);
        let started = Instant::now();
        with_deadline(ctx.deadline, started, async move {
            let resp = url
                .post_on(&client)
                .headers(headers)
                .body(outbound)
                .send()
                .await
                .map_err(aisix_gateway::send_error(started))?;

            let resp = aisix_gateway::tap_upstream_response(resp);
            let status = resp.status();
            if !status.is_success() {
                return Err(map_http_error(status, resp).await);
            }

            aisix_gateway::decode_success_body(resp, aisix_gateway::UpstreamWire::OpenAI, started)
                .await
        })
        .await
    }

    async fn generate_image(
        &self,
        body: &serde_json::Value,
        ctx: &BridgeContext,
    ) -> Result<serde_json::Value, BridgeError> {
        let key = api_key(ctx)?;
        let upstream = upstream_model(ctx)?;

        // The PK's request overrides apply like `chat()` (#867 consistency
        // follow-up).
        let outbound = request_bytes(
            &WithModel {
                body,
                model: Some(upstream),
            },
            &ctx.provider_key,
        )?;
        let headers = build_request_headers(key, &ctx.request_id, false, &ctx.header_ctx())?;

        let url = cached_endpoint_url(
            &ctx.provider_key_id,
            "openai/images",
            &[
                ctx.provider_key.api_base.as_deref().unwrap_or(""),
                &ctx.provider_key.provider,
            ],
            || Ok(format!("{}/images/generations", self.resolve_base(ctx)?)),
        )?;
        let client = self.client_for(ctx);
        let started = Instant::now();
        with_deadline(ctx.deadline, started, async move {
            let resp = url
                .post_on(&client)
                .headers(headers)
                .body(outbound)
                .send()
                .await
                .map_err(aisix_gateway::send_error(started))?;

            let resp = aisix_gateway::tap_upstream_response(resp);
            let status = resp.status();
            if !status.is_success() {
                return Err(map_http_error(status, resp).await);
            }

            aisix_gateway::decode_success_body(resp, aisix_gateway::UpstreamWire::OpenAI, started)
                .await
        })
        .await
    }

    async fn chat_stream(
        &self,
        req: &ChatFormat,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        self.chat_stream_cow(std::borrow::Cow::Borrowed(req), ctx)
            .await
    }

    async fn chat_stream_cow(
        &self,
        req: std::borrow::Cow<'_, ChatFormat>,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        let req = with_thought_signatures_for_target(req, ctx);
        api_key(ctx)?;
        let upstream = upstream_model(ctx)?;
        let (req, charged) = crate::remote_media::inline_remote_media(req, ctx, false).await?;
        let ctx = &*charged;

        let url = self.chat_url(ctx)?;
        let (body, has_mid_instruction) = {
            let messages = chat_messages(&req, ctx, &url);
            let typed = build_request(&req, upstream, &messages, true);
            chat_body(&req, typed, ctx)?
        };
        // The owned request is not needed past its wire bytes.
        drop(req);
        self.send_chat_stream(url, body, has_mid_instruction, ctx, None)
            .await
            .map(normalized)
    }
}

#[async_trait]
impl ChatText for OpenAiBridge {
    fn needs(&self, key: &ProviderKey) -> Option<ChatTextNeeds> {
        // Google's endpoint wants a thought signature on every turn of tool
        // calls, and Mistral's schema has not every field of a history.
        if is_google(key) || is_mistral(&key.provider) || rewrites_chat(key) {
            return None;
        }
        Some(ChatTextNeeds {
            renamed_token_cap: renames_token_cap(key),
            no_developer_role: developer_role_mode(key) == DeveloperRoleMode::MapToSystem,
        })
    }

    async fn send(&self, body: Bytes, ctx: &BridgeContext) -> Result<ChatResponse, BridgeError> {
        api_key(ctx)?;
        upstream_model(ctx)?;
        self.send_chat(self.chat_url(ctx)?, body, false, ctx).await
    }

    async fn send_stream(
        &self,
        body: Bytes,
        ctx: &BridgeContext,
    ) -> Result<ChatChunkStream, BridgeError> {
        api_key(ctx)?;
        upstream_model(ctx)?;
        self.send_chat_stream(self.chat_url(ctx)?, body, false, ctx, None)
            .await
            .map(normalized)
    }

    async fn relay_stream(
        &self,
        body: Bytes,
        ctx: &BridgeContext,
        alias: &str,
        created: i64,
    ) -> Result<ChatEventStream, BridgeError> {
        api_key(ctx)?;
        upstream_model(ctx)?;
        let relay = Relay {
            model_json: serde_json::to_string(alias).expect("JSON model name"),
            created: created.to_string(),
        };
        self.send_chat_stream(self.chat_url(ctx)?, body, false, ctx, Some(relay))
            .await
    }
}

struct Relay {
    model_json: String,
    created: String,
}

fn normalized(events: ChatEventStream) -> ChatChunkStream {
    Box::pin(events.map(|item| {
        item.map(|event| match event {
            ChatEvent::Chunk(chunk) => chunk,
            ChatEvent::Text(_) => unreachable!("no relay was requested"),
        })
    }))
}

/// Wait for a plain text chunk before trying the narrow decoder. A
/// provider that sends extension fields should not pay for two JSON
/// decodes on every subsequent frame.
enum TextMode {
    Detect,
    Plain,
    Off,
}

impl TextMode {
    fn observe(&mut self, chunks: &[ChatChunk]) {
        if !matches!(self, Self::Detect) {
            return;
        }
        let [chunk] = chunks else { return };
        let delta = &chunk.delta;
        if delta.content.is_some()
            && delta.role.is_none()
            && delta.reasoning_content.is_none()
            && delta.tool_calls.is_none()
            && delta.audio.is_none()
            && delta.extra.is_empty()
            && chunk.choice_index == 0
            && chunk.provider_fields.choice.is_empty()
            && chunk.provider_fields.response.is_empty()
            && chunk.service_tier.is_none()
            && chunk.usage.is_none()
            && chunk.logprobs.is_none()
            && chunk.finish_reason.is_none()
        {
            *self = Self::Plain;
        }
    }
}

fn build_chunk_stream<S>(
    byte_stream: S,
    reasoning_path: Option<String>,
    header_tier: Option<aisix_gateway::ServiceTier>,
    mut tool_call_indexer: ToolCallIndexer,
    mut relay: Option<Relay>,
) -> impl futures::Stream<Item = Result<ChatEvent, BridgeError>> + Send
where
    S: futures::Stream<Item = reqwest::Result<bytes::Bytes>> + Send + 'static,
{
    async_stream::try_stream! {
        let mut decoder = SseDecoder::new();
        let mut text = if reasoning_path.is_none() { TextMode::Detect } else { TextMode::Off };
        let mut first_id = String::new();
        let mut stream = Box::pin(byte_stream);
        'outer: while let Some(next) = stream.next().await {
            let chunk = next.map_err(|e| BridgeError::http_transport(&e))?;
            for event in decoder.feed(chunk.as_ref()).map_err(|e| BridgeError::UpstreamDecode(e.to_string()))? {
                match event {
                    SseEvent::Done => {
                        aisix_gateway::read_out(stream);
                        break 'outer;
                    }
                    SseEvent::Data(payload) => {
                        if matches!(text, TextMode::Plain) && payload.contains(r#""content""#) {
                            if let Some(plain) = crate::relay::parse_text(&payload) {
                                // A changed upstream id needs the normal stream-id stamp.
                                let plain = match &relay {
                                    Some(target) if header_tier.is_none() && plain.id() == first_id => {
                                        match plain.relay(&target.model_json, &target.created) {
                                            Ok(frame) => {
                                                yield ChatEvent::Text(frame);
                                                continue;
                                            }
                                            Err(plain) => plain,
                                        }
                                    }
                                    _ => plain,
                                };
                                yield ChatEvent::Chunk(plain.into_chunk().with_fallback_service_tier(&header_tier));
                                continue;
                            }
                            text = TextMode::Off;
                        }
                        let parsed = parse_stream_chunk(&payload, reasoning_path.as_deref())?;
                        let chunks = stream_chunk_into_chat_chunks(parsed, &mut tool_call_indexer);
                        text.observe(&chunks);
                        for chunk in chunks {
                            // The proxy stamps the first delivered id. Stay on its
                            // renderer if the provider ever starts without a stable id.
                            if relay.is_some() {
                                if chunk.id.is_empty() || (!first_id.is_empty() && chunk.id != first_id) {
                                    relay = None;
                                } else if first_id.is_empty() {
                                    first_id.clone_from(&chunk.id);
                                }
                            }
                            yield ChatEvent::Chunk(chunk.with_fallback_service_tier(&header_tier));
                        }
                    }
                }
            }
        }
        // `decoder.finish()` flushes any event sitting in the tail
        // buffer — an SSE stream that ends with `data: [DONE]\n\n`
        // gets the Done event from `feed`, but a stream that ends
        // with `data: [DONE]\n` (no trailing blank line) only surfaces
        // it here. Both forms occur in the wild (the OpenAI SDK
        // tolerates both), so we treat `finish()`-returned Done the
        // same as a feed()-returned Done.
        match decoder.finish().map_err(|e| BridgeError::UpstreamDecode(e.to_string()))? {
            Some(SseEvent::Data(payload)) => {
                let parsed = parse_stream_chunk(&payload, reasoning_path.as_deref())?;
                for chunk in stream_chunk_into_chat_chunks(parsed, &mut tool_call_indexer) {
                    yield ChatEvent::Chunk(chunk.with_fallback_service_tier(&header_tier));
                }
            }
            Some(SseEvent::Done) | None => {}
        }
    }
}

/// Parse one SSE `data:` payload into [`OpenAiStreamChunk`]. When
/// `reasoning_path` is set, the parse goes typed → `Value` → mutate →
/// typed so the canonical `delta.reasoning_content` slot reflects
/// whatever the upstream put at the configured path (e.g.
/// DeepSeek's `delta.reasoning_content` is already canonical and
/// requires no lift; a hypothetical future `delta.thinking` would).
fn parse_stream_chunk(
    payload: &str,
    reasoning_path: Option<&str>,
) -> Result<OpenAiStreamChunk, BridgeError> {
    let parsed = match reasoning_path {
        Some(path) => serde_json::from_str::<Value>(payload).and_then(|mut value| {
            extract_reasoning_field(&mut value, path);
            serde_json::from_value(value)
        }),
        None => serde_json::from_str(payload),
    };
    parsed.map_err(|serde_err| {
        // A frame that isn't a chunk may be the provider reporting an
        // error inside the 200 stream (`{"error":{...}}`) — surface the
        // provider's own error instead of the serde failure.
        aisix_gateway::capture_in_band_error(payload, aisix_gateway::UpstreamWire::OpenAI)
            .unwrap_or_else(|| BridgeError::upstream_json_decode("OpenAI SSE data", &serde_err))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn relay_needs_plain_text_and_a_stable_id_and_preserves_extensions() {
        let delta = r#"{"id":"c","object":"chat.completion.chunk","created":17,"model":"origin","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}"#;
        let changed = delta.replace(r#""c""#, r#""other""#);
        let extra = delta.replace(r#""choices""#, r#""system_fingerprint":"fp","choices""#);
        let frames = [delta, delta, &changed, &extra, delta]
            .map(|data| Ok(bytes::Bytes::from(format!("data: {data}\n\n"))));
        let stream = build_chunk_stream(
            futures::stream::iter(frames),
            None,
            None,
            ToolCallIndexer::for_provider_key("pk"),
            Some(Relay {
                model_json: r#""alias""#.into(),
                created: "77".into(),
            }),
        );
        futures::pin_mut!(stream);
        assert!(matches!(stream.next().await, Some(Ok(ChatEvent::Chunk(_)))));
        let ChatEvent::Text(frame) = stream.next().await.unwrap().unwrap() else {
            panic!("expected relay")
        };
        let rendered: Value = serde_json::from_str(&frame.data).unwrap();
        assert_eq!(rendered["model"], "alias");
        assert_eq!(rendered["created"], 77);
        assert_eq!(rendered["choices"][0]["delta"]["content"], "hello");
        for index in 0..3 {
            let ChatEvent::Chunk(chunk) = stream.next().await.unwrap().unwrap() else {
                panic!("expected normal rendering")
            };
            assert_eq!(chunk.id, if index == 0 { "other" } else { "c" });
            assert_eq!(chunk.delta.content.as_deref(), Some("hello"));
            if index == 1 {
                assert_eq!(chunk.provider_fields.response["system_fingerprint"], "fp");
            }
        }
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn no_relay_for_absent_initial_id_or_custom_reasoning() {
        let delta = r#"{"id":"c","object":"chat.completion.chunk","created":17,"model":"origin","choices":[{"index":0,"delta":{"content":"hello"}}]}"#;
        for reasoning in [None, Some("delta.other".to_owned())] {
            let first = if reasoning.is_none() {
                delta.replace(r#""c""#, r#""""#)
            } else {
                delta.to_owned()
            };
            let frames = [first.as_str(), delta, delta]
                .map(|data| Ok(bytes::Bytes::from(format!("data: {data}\n\n"))));
            let stream = build_chunk_stream(
                futures::stream::iter(frames),
                reasoning,
                None,
                ToolCallIndexer::for_provider_key("pk"),
                Some(Relay {
                    model_json: r#""alias""#.into(),
                    created: "77".into(),
                }),
            );
            futures::pin_mut!(stream);
            for _ in 0..3 {
                assert!(matches!(stream.next().await, Some(Ok(ChatEvent::Chunk(_)))));
            }
            assert!(stream.next().await.is_none());
        }
    }

    /// A body whose only change is `model` keeps its fields where the caller
    /// put them, with or without overrides to apply.
    #[test]
    fn a_request_body_changes_model_in_place() {
        let body = serde_json::json!({"n": 1, "model": "alias", "prompt": ["a"]});
        let bare = serde_json::json!({"prompt": "a"});
        let plain: aisix_core::ProviderKey = serde_json::from_value(
            serde_json::json!({"display_name": "k", "api_key": "s", "provider": "openai"}),
        )
        .unwrap();
        let mut overridden = plain.clone();
        overridden.request =
            serde_json::from_value(serde_json::json!({"default_body_fields": {"x": 1}})).unwrap();
        let bytes = |body, model, key| {
            String::from_utf8(
                request_bytes(&WithModel { body, model }, key)
                    .unwrap()
                    .to_vec(),
            )
            .unwrap()
        };
        for (key, tail) in [(&plain, "}"), (&overridden, r#","x":1}"#)] {
            assert_eq!(
                bytes(&body, Some("up"), key),
                format!(r#"{{"n":1,"model":"up","prompt":["a"]{tail}"#)
            );
            assert_eq!(
                bytes(&body, None, key),
                format!(r#"{{"n":1,"prompt":["a"]{tail}"#)
            );
            assert_eq!(
                bytes(&bare, Some("up"), key),
                format!(r#"{{"prompt":"a","model":"up"{tail}"#)
            );
        }
    }

    // ── strict structured outputs at the OpenAI edge ──────────────────

    /// The exact `response_format` an Anthropic-shaped `/v1/messages`
    /// request used to put on the OpenAI wire, when the strict closing
    /// still happened during the inbound translation. The closing moved
    /// here so the Anthropic, Bedrock and Gemini edges stop inheriting
    /// it; this pins that the OpenAI body did not move with it.
    #[test]
    fn a_translated_messages_request_reaches_openai_byte_for_byte_as_before() {
        use aisix_gateway::{ChatFormat, ChatMessage};
        use aisix_provider_anthropic::wire::translate_extras_to_openai_shape;

        // What the `/v1/messages` caller sent.
        let mut extra = serde_json::json!({
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {"high": {"type": "number"}},
                                },
                            },
                        },
                    },
                }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        let gateway_strict =
            translate_extras_to_openai_shape(&mut extra, aisix_core::MappedEffort::AsWritten);
        assert!(gateway_strict);

        let mut req = ChatFormat::new("m", vec![ChatMessage::user("weather?")]);
        req.extra = extra;
        let messages = messages_from(&req, DeveloperRoleMode::Preserve);
        let typed = build_request(&req, "gpt-4o", &messages, false);
        let (body, _) = prepare_outbound_body(&typed, gateway_strict, false, None, None).unwrap();

        assert_eq!(
            body["response_format"],
            serde_json::json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["city", "days"],
                        "properties": {
                            "city": {"type": "string"},
                            "days": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "required": ["high"],
                                    "properties": {"high": {"type": "number"}},
                                },
                            },
                        },
                    },
                },
            })
        );
    }

    #[test]
    fn a_response_format_that_is_not_strict_reaches_openai_untouched() {
        use aisix_gateway::{ChatFormat, ChatMessage};

        let schema = serde_json::json!({
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["a"],
        });
        let mut req = ChatFormat::new("m", vec![ChatMessage::user("hi")]);
        req.extra.insert(
            "response_format".into(),
            serde_json::json!({
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema, "strict": false},
            }),
        );
        let messages = messages_from(&req, DeveloperRoleMode::Preserve);
        let typed = build_request(&req, "gpt-4o", &messages, false);
        let (body, _) = prepare_outbound_body(&typed, false, false, None, None).unwrap();
        // Not strict: the caller's `required` is theirs, and OpenAI does
        // not demand the closing.
        assert_eq!(body["response_format"]["json_schema"]["schema"], schema);
    }
    use aisix_core::{Model, ProviderKey};
    use aisix_gateway::{ChatMessage, FinishReason, Role};
    use std::sync::Arc;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn sample_model() -> Arc<Model> {
        Arc::new(
            serde_json::from_str(
                r#"{
                    "display_name": "my-gpt4",
                    "provider": "openai",
                    "model_name": "gpt-4o",
                    "provider_key_id": "11111111-1111-1111-1111-111111111111"
                }"#,
            )
            .unwrap(),
        )
    }

    fn sample_provider_key(base: &str) -> Arc<ProviderKey> {
        let cfg = format!(
            r#"{{"display_name": "openai-prod", "api_key": "sk-test", "api_base": "{base}"}}"#
        );
        Arc::new(serde_json::from_str(&cfg).unwrap())
    }

    /// A request nothing rewrites skips the JSON tree; what goes out must
    /// be what the tree would have carried.
    #[test]
    fn a_body_written_directly_holds_what_the_tree_holds() {
        let tools = serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
        let mixed = serde_json::json!([
            {"role": "system", "content": "s"},
            {"role": "user", "content": [
                {"type": "text", "text": "hi"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ]},
            {"role": "assistant", "content": null, "refusal": null, "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "c", "content": "done"},
            {"role": "developer", "content": "d"},
        ]);
        let fields = [
            serde_json::json!({}),
            serde_json::json!({"max_tokens": 7, "temperature": 0.7, "top_p": 1}),
            serde_json::json!({"max_tokens": 7, "max_completion_tokens": 9, "tools": tools}),
            serde_json::json!({"max_tokens": 7, "max_completion_tokens": null}),
            serde_json::json!({"stream_options": {"include_obfuscation": false}, "seed": 1}),
        ];
        let key: aisix_core::ProviderKey =
            serde_json::from_value(serde_json::json!({"display_name": "k", "api_key": "k"}))
                .unwrap();
        for extra in fields {
            for (renames, stream, translated) in [
                (true, false, false),
                (true, true, true),
                (false, false, true),
                (false, true, false),
            ] {
                let mut body = extra.clone();
                body["model"] = "alias".into();
                body["messages"] = mixed.clone();
                let mut req: ChatFormat = serde_json::from_value(body).unwrap();
                req.translated_from_other_api = translated;
                let messages = messages_from(&req, DeveloperRoleMode::Preserve);
                let typed = build_request(&req, "gpt-x", &messages, stream);
                let (tree, field) =
                    prepare_outbound_body(&typed, false, renames, None, None).unwrap();
                let mid = translated_chat_has_mid_instruction(&req, &tree, field);
                let (bytes, direct_mid) = unrewritten_chat_body(&req, typed, renames, &key)
                    .expect("no rewrite is configured")
                    .unwrap();
                assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), tree);
                assert_eq!(direct_mid, mid);
                let text = std::str::from_utf8(&bytes).unwrap();
                assert!(
                    text.matches("\"max_completion_tokens\"").count() <= 1,
                    "{text}"
                );
            }
        }
    }

    fn sample_ctx(base: &str) -> BridgeContext {
        BridgeContext::new("req-1", sample_model(), sample_provider_key(base))
    }

    fn req() -> ChatFormat {
        ChatFormat::new("my-gpt4", vec![ChatMessage::user("hi")])
    }

    async fn mount_ok(server: &MockServer) {
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-1",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(server)
            .await;
    }

    /// The URL cache keys on the ProviderKey's resource id; an edited
    /// `api_base` must take effect on the next request (fingerprint
    /// revalidation), never serve the previously cached host.
    #[tokio::test]
    async fn url_cache_follows_api_base_edit_for_same_key_id() {
        let s1 = MockServer::builder().start().await;
        let s2 = MockServer::builder().start().await;
        mount_ok(&s1).await;
        mount_ok(&s2).await;

        let bridge = OpenAiBridge::new();
        let ctx1 = BridgeContext::new("r1", sample_model(), sample_provider_key(&s1.uri()))
            .with_resource_ids("m-1", "pk-rewire-test");
        bridge.chat(&req(), &ctx1).await.unwrap();

        // Same resource id, api_base re-pointed at a different host.
        let ctx2 = BridgeContext::new("r2", sample_model(), sample_provider_key(&s2.uri()))
            .with_resource_ids("m-1", "pk-rewire-test");
        bridge.chat(&req(), &ctx2).await.unwrap();

        assert_eq!(
            s1.received_requests().await.unwrap().len(),
            1,
            "first request hits the original host"
        );
        assert_eq!(
            s2.received_requests().await.unwrap().len(),
            1,
            "after the edit the request follows the new host — a stale \
             cached URL would have hit the original again"
        );
    }

    #[tokio::test]
    async fn non_streaming_happy_path() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer sk-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-1",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello back"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}
            })))
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let resp = bridge.chat(&req(), &ctx).await.unwrap();

        assert_eq!(resp.id, "cmpl-1");
        assert_eq!(resp.message.role, Role::Assistant);
        assert_eq!(resp.message.content_str(), "hello back");
        assert_eq!(resp.finish_reason, FinishReason::Stop);
        assert_eq!(resp.usage.total_tokens, 4);
    }

    #[tokio::test]
    async fn non_streaming_429_maps_to_upstream_status() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(429).set_body_string("slow down"))
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                status, message, ..
            } => {
                assert_eq!(status, 429);
                assert!(message.contains("slow down"));
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    /// Audit fix (PR #323): the [`aisix_gateway::MAX_UPSTREAM_ERROR_BODY_BYTES`]
    /// (64 KB) cap must actually fire on an oversized upstream error
    /// body, otherwise a misbehaved upstream could pin a worker's
    /// memory. Pins the cap as a regression test — exercises
    /// `read_body_capped` end-to-end through the OpenAI bridge.
    #[tokio::test]
    async fn non_streaming_oversize_error_body_truncated_to_max_message_bytes() {
        let server = MockServer::builder().start().await;
        // 200 KB body — well above the 64 KB read cap and the 1024-byte
        // message cap.
        let huge_body = "x".repeat(200 * 1024);
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(429).set_body_string(huge_body))
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus { message, .. } => {
                // Outer message must respect the 1024-byte cap + the
                // ellipsis marker. 8 bytes of slack for the ellipsis
                // (3-byte UTF-8 char) plus any partial-codepoint
                // alignment back-off.
                assert!(
                    message.len() <= aisix_gateway::MAX_UPSTREAM_ERROR_MESSAGE_BYTES + 8,
                    "outer message must be truncated; got {} bytes",
                    message.len()
                );
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    /// Audit fix (PR #323): JSON-shaped envelopes with a huge inner
    /// `error.message` must ALSO be truncated. Without this, an
    /// upstream OpenAI-shape envelope embedding a 60 KB message would
    /// bypass the cap by going through the parsed-view path. Pins
    /// HIGH-2 from the audit.
    #[tokio::test]
    async fn non_streaming_oversize_parsed_message_truncated() {
        let server = MockServer::builder().start().await;
        let huge = "y".repeat(60 * 1024);
        let body = format!(r#"{{"error":{{"message":"{huge}","type":"big","code":"big_code"}}}}"#);
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(400).set_body_raw(body.as_bytes(), "application/json"),
            )
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                message, parsed, ..
            } => {
                assert!(
                    message.len() <= aisix_gateway::MAX_UPSTREAM_ERROR_MESSAGE_BYTES + 8,
                    "outer message exceeded cap: {} bytes",
                    message.len()
                );
                let parsed = parsed.expect("envelope parsed");
                let pm = parsed.message.as_ref().expect("parsed message present");
                assert!(
                    pm.len() <= aisix_gateway::MAX_UPSTREAM_ERROR_MESSAGE_BYTES + 8,
                    "parsed.message exceeded cap: {} bytes",
                    pm.len()
                );
                assert_eq!(parsed.code.as_deref(), Some("big_code"));
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[tokio::test]
    async fn non_streaming_429_surfaces_retry_after_header() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", "42")
                    .set_body_string("slow down"),
            )
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                status,
                retry_after,
                ..
            } => {
                assert_eq!(status, 429);
                assert_eq!(retry_after, Some(Duration::from_secs(42)));
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[tokio::test]
    async fn non_streaming_503_with_garbled_retry_after_is_none() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(503)
                    .insert_header("retry-after", "Wed, 21 Oct 2026 07:28:00 GMT")
                    .set_body_string("down"),
            )
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                status,
                retry_after,
                ..
            } => {
                assert_eq!(status, 503);
                // HTTP-date form is intentionally not parsed in V1.
                assert!(retry_after.is_none());
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    // Canonical OpenAI 401 invalid_api_key error body (#543).
    const OPENAI_401_BODY: &str = r#"{"error":{"message":"Incorrect API key provided: sk-inval***c66a. You can find your API key at https://platform.openai.com/account/api-keys.","type":"invalid_request_error","code":"invalid_api_key","param":null}}"#;

    /// Baseline: a 401 whose JSON error body is labelled
    /// `application/json` parses correctly — `code` reaches the
    /// envelope. (Already worked pre-#543.)
    #[tokio::test]
    async fn non_streaming_401_json_content_type_surfaces_code() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(401).set_body_raw(
                OPENAI_401_BODY.as_bytes(),
                "application/json; charset=utf-8",
            ))
            .mount(&server)
            .await;
        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus { parsed, .. } => {
                assert_eq!(
                    parsed.and_then(|p| p.code),
                    Some("invalid_api_key".to_string())
                );
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    /// Issue #543: the SAME JSON error body labelled with a
    /// non-`application/json` Content-Type (as OpenAI's 401 path / an
    /// edge layer returns it) must STILL surface `code` / `param`.
    /// Pre-fix the Content-Type gate skipped the parse, dumping the raw
    /// body into `message` and emitting an empty `code`.
    #[tokio::test]
    async fn non_streaming_401_non_json_content_type_still_surfaces_code() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(401).set_body_raw(OPENAI_401_BODY.as_bytes(), "text/plain"),
            )
            .mount(&server)
            .await;
        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                parsed, message, ..
            } => {
                let parsed = parsed.expect("error envelope must parse regardless of Content-Type");
                assert_eq!(parsed.code.as_deref(), Some("invalid_api_key"));
                assert_eq!(parsed.kind.as_deref(), Some("invalid_request_error"));
                // `message` must be the clean upstream message, NOT the
                // raw JSON-stringified body.
                assert!(
                    message.starts_with("Incorrect API key provided"),
                    "message must be the parsed upstream message, got: {message}",
                );
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    /// A genuinely non-JSON error body (HTML / plain text, no
    /// `{"error":...}`) must still fall back cleanly — parse returns
    /// None, no panic. Guards the opportunistic-parse change against
    /// over-parsing.
    #[tokio::test]
    async fn non_streaming_non_json_error_body_falls_back() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(502)
                    .set_body_raw(b"<html>502 Bad Gateway</html>", "text/html"),
            )
            .mount(&server)
            .await;
        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus { parsed, status, .. } => {
                assert_eq!(status, 502);
                assert!(parsed.is_none(), "non-JSON body must not parse into a view");
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[tokio::test]
    async fn non_streaming_decode_error_on_malformed_body() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not-json"))
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        assert!(matches!(err, BridgeError::UpstreamDecode(_)));
    }

    #[tokio::test]
    async fn deadline_elapses_to_timeout_error() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(5))
                    .set_body_json(serde_json::json!({"id":"x","model":"x","choices":[]})),
            )
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri()).with_deadline(Duration::from_millis(50));
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        assert!(matches!(err, BridgeError::Timeout { .. }));
    }

    #[tokio::test]
    async fn missing_api_key_is_a_credentials_error() {
        // Bridge's own guard: ProviderKey with an empty `secret` must
        // surface a 401 authentication_error rather than calling
        // upstream with a bare bearer (#367 follow-up).
        let mut pk: ProviderKey =
            serde_json::from_str(r#"{"display_name":"empty","api_key":"placeholder"}"#).unwrap();
        pk.api_key.clear();

        let bridge = OpenAiBridge::new();
        let ctx = BridgeContext::new("req-1", sample_model(), Arc::new(pk));
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        assert!(matches!(err, BridgeError::InvalidUpstreamCredentials(_)));
        assert_eq!(err.http_status(), 401);
        assert_eq!(err.error_type(), "authentication_error");
    }

    /// Gemini names its serving tier in a response header; the body's own
    /// `service_tier` wins, and the header is the fallback.
    #[tokio::test]
    async fn the_gemini_tier_header_is_the_fallback_for_a_body_without_one() {
        use aisix_gateway::ServiceTier;
        let body = |tier: Option<&str>| {
            let mut b = serde_json::json!({
                "id": "c", "model": "gemini-2.5-flash",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                             "finish_reason": "stop"}]
            });
            if let Some(t) = tier {
                b["service_tier"] = t.into();
            }
            b
        };
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-gemini-service-tier", "priority")
                    .set_body_json(body(None)),
            )
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-gemini-service-tier", "standard")
                    .set_body_json(body(Some("flex"))),
            )
            .mount(&server)
            .await;
        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        assert_eq!(
            bridge.chat(&req(), &ctx).await.unwrap().service_tier,
            Some(ServiceTier::Native("priority".into()))
        );
        assert_eq!(
            bridge.chat(&req(), &ctx).await.unwrap().service_tier,
            Some(ServiceTier::OpenAi("flex".into()))
        );

        let stream_server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .insert_header("x-gemini-service-tier", "flex")
                    .set_body_string(
                        "data: {\"id\":\"s\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n",
                    ),
            )
            .mount(&stream_server)
            .await;
        let ctx = sample_ctx(&stream_server.uri());
        let mut stream = bridge.chat_stream(&req(), &ctx).await.unwrap();
        let chunk = stream.next().await.unwrap().unwrap();
        assert_eq!(chunk.service_tier, Some(ServiceTier::Native("flex".into())));
    }

    #[tokio::test]
    async fn streaming_happy_path_emits_chunks_then_done() {
        let server = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"cmpl-s\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-s\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hel\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-s\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let mut stream = bridge.chat_stream(&req(), &ctx).await.unwrap();

        let mut chunks = Vec::new();
        while let Some(item) = stream.next().await {
            chunks.push(item.unwrap());
        }
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].delta.role, Some(Role::Assistant));
        assert_eq!(chunks[1].delta.content.as_deref(), Some("hel"));
        assert_eq!(chunks[2].delta.content.as_deref(), Some("lo"));
        assert_eq!(chunks[2].finish_reason, Some(FinishReason::Stop));
    }

    #[tokio::test]
    async fn streaming_upstream_error_surfaces_before_stream_start() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(500).set_body_string("oops"))
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        match bridge.chat_stream(&req(), &ctx).await {
            Ok(_) => panic!("expected upstream error, got a live stream"),
            Err(BridgeError::UpstreamStatus { status: 500, .. }) => {}
            Err(other) => panic!("unexpected: {other:?}"),
        }
    }

    /// AISIX-Cloud#1222 scenario 3: an OpenAI-compatible upstream that
    /// commits a 200 stream and then reports failure as a
    /// `data: {"error":{...}}` frame. Pre-fix the frame surfaced as an
    /// `UpstreamDecode` serde failure and the provider's own error
    /// type/message were lost.
    #[tokio::test]
    async fn streaming_in_band_error_frame_surfaces_as_typed_error() {
        let server = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"cmpl-s\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hel\"},\"finish_reason\":null}]}\n\n\
data: {\"error\":{\"message\":\"The server had an error processing your request\",\"type\":\"server_error\",\"code\":\"server_error\"}}\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let mut stream = bridge.chat_stream(&req(), &ctx).await.unwrap();

        let first = stream.next().await.expect("delta before the error");
        assert_eq!(first.unwrap().delta.content.as_deref(), Some("hel"));
        let err = stream.next().await.expect("error frame").unwrap_err();
        match err {
            BridgeError::UpstreamInBand {
                status,
                message,
                parsed,
                wire,
            } => {
                assert_eq!(status, None);
                assert_eq!(message, "The server had an error processing your request");
                assert_eq!(parsed.expect("view").kind.as_deref(), Some("server_error"));
                assert!(matches!(wire, aisix_gateway::UpstreamWire::OpenAI));
            }
            other => panic!("unexpected: {other:?}"),
        }
        assert!(stream.next().await.is_none());
    }

    /// An error frame that carries a chunk `id` but no `choices` is still
    /// the provider's in-band error, not a chunk to drop.
    #[test]
    fn parse_stream_chunk_error_frame_with_an_id_is_in_band() {
        let err = parse_stream_chunk(
            r#"{"id":"chatcmpl-x","error":{"message":"overloaded","type":"server_error"}}"#,
            None,
        )
        .unwrap_err();
        assert!(
            matches!(&err, BridgeError::UpstreamInBand { message, .. } if message == "overloaded"),
            "{err:?}"
        );
    }

    /// Garbage that is not an error envelope keeps the historical
    /// `UpstreamDecode` classification.
    #[test]
    fn parse_stream_chunk_garbage_still_decodes_error() {
        let err = parse_stream_chunk("{not-json", None).unwrap_err();
        assert!(matches!(err, BridgeError::UpstreamDecode(_)));
        let err = parse_stream_chunk(r#"{"unexpected":"shape"}"#, None).unwrap_err();
        assert!(matches!(err, BridgeError::UpstreamDecode(_)));
    }

    #[test]
    fn resolve_base_trims_trailing_slash_and_honours_override() {
        let bridge = OpenAiBridge::new();

        // No api_base set → falls back to OPENAI_DEFAULT_BASE.
        let pk_default: ProviderKey =
            serde_json::from_str(r#"{"display_name":"x","api_key":"k"}"#).unwrap();
        let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk_default));
        assert_eq!(bridge.resolve_base(&ctx).unwrap(), OPENAI_DEFAULT_BASE);

        // api_base override: trailing slash stripped.
        let pk_override: ProviderKey = serde_json::from_str(
            r#"{"display_name":"x","api_key":"k","api_base":"https://proxy.example.com/v1/"}"#,
        )
        .unwrap();
        let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk_override));
        assert_eq!(
            bridge.resolve_base(&ctx).unwrap(),
            "https://proxy.example.com/v1"
        );
    }

    fn pk_with_base(api_base: &str) -> ProviderKey {
        let cfg = format!(r#"{{"display_name":"x","api_key":"k","api_base":"{api_base}"}}"#);
        serde_json::from_str(&cfg).unwrap()
    }

    #[test]
    fn developer_role_mode_matches_provider_endpoint_identity() {
        let legacy_pk: ProviderKey =
            serde_json::from_str(r#"{"display_name":"x","api_key":"k"}"#).unwrap();
        let legacy_ctx = BridgeContext::new("rid", sample_model(), Arc::new(legacy_pk));
        assert_eq!(
            developer_role_mode(&legacy_ctx.provider_key),
            DeveloperRoleMode::Preserve,
            "legacy empty-provider keys without api_base resolve to canonical OpenAI"
        );

        let custom_ctx = BridgeContext::new(
            "rid",
            sample_model(),
            Arc::new(pk_with_base("https://compatible.example/v1")),
        );
        assert_eq!(
            developer_role_mode(&custom_ctx.provider_key),
            DeveloperRoleMode::MapToSystem,
            "an empty provider with a custom endpoint is not canonical OpenAI"
        );

        let deepseek_pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"ds","api_key":"k","provider":"deepseek","adapter":"openai","api_base":"https://api.deepseek.com"}"#,
        )
        .unwrap();
        let deepseek_ctx = BridgeContext::new("rid", sample_model(), Arc::new(deepseek_pk));
        assert_eq!(
            developer_role_mode(&deepseek_ctx.provider_key),
            DeveloperRoleMode::MapToSystem
        );

        let openai_pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"oai","api_key":"k","provider":" OpenAI ","adapter":"openai","api_base":"https://proxy.example/v1"}"#,
        )
        .unwrap();
        let openai_ctx = BridgeContext::new("rid", sample_model(), Arc::new(openai_pk));
        assert_eq!(
            developer_role_mode(&openai_ctx.provider_key),
            DeveloperRoleMode::Preserve,
            "an explicitly declared OpenAI key preserves the canonical role through a proxy"
        );
    }

    #[test]
    fn converted_instructions_follow_the_target_policy_for_every_chat_endpoint() {
        use aisix_core::models::MidConversationSystem::{AsUser, Preserve};

        let mut req = ChatFormat::new(
            "my-gpt4",
            vec![
                ChatMessage::system("stable prompt"),
                ChatMessage::user("hello"),
                ChatMessage::developer("reminder"),
            ],
        );
        req.translated_from_other_api = true;
        for (provider, url, policy, reminder_role) in [
            (
                "openai",
                "https://api.openai.com/v1/chat/completions",
                None,
                "developer",
            ),
            (
                "openai",
                "https://compatible.example/v1/chat/completions",
                Some(Preserve),
                "system",
            ),
            (
                "openai",
                "https://api.openai.com/v1/chat/completions",
                Some(AsUser),
                "user",
            ),
            (
                "byo",
                "https://compatible.example/v1/chat/completions",
                Some(AsUser),
                "user",
            ),
            (
                "byo",
                "https://api.openai.com/v1/chat/completions",
                None,
                "developer",
            ),
        ] {
            let pk: ProviderKey = serde_json::from_value(serde_json::json!({
                "display_name": "chat-key",
                "provider": provider,
                "api_key": "sk-test",
            }))
            .unwrap();
            let mut model = sample_model();
            Arc::make_mut(&mut model).mid_conversation_system = policy;
            let ctx = BridgeContext::new("rid", model, Arc::new(pk));
            let url = EndpointUrl::Parsed(url.parse().unwrap());
            let messages = chat_messages(&req, &ctx, &url);
            let roles: Vec<_> = messages.iter().map(|m| m.role).collect();
            assert_eq!(roles, ["system", "user", reminder_role]);
        }
    }

    /// `OpenAiBridge::new()` is the `Adapter::Openai` family bridge.
    /// When it serves a non-openai vendor with empty `api_base` it
    /// MUST refuse rather than fall back to `OPENAI_DEFAULT_BASE` —
    /// that fallback would silently route the vendor's API key to
    /// `api.openai.com`. Closes the openrouter / xai half of
    /// api7/AISIX-Cloud#417.
    #[test]
    fn family_bridge_refuses_non_openai_vendor_with_empty_api_base() {
        let bridge = OpenAiBridge::new();
        // Vendor list spans:
        // - Long-tail openai-compat catalog vendors that always need a
        //   populated `api_base` (xai, openrouter, groq, mistral,
        //   perplexity).
        // - The three vendors that #379's clean cut deleted dedicated
        //   `register_specialized` entries for, so they now route only
        //   through the family bridge (google, deepseek, cohere) — the
        //   bridge must refuse if cp-api ever ships them with empty
        //   `api_base`.
        // - Cased + whitespace variants to pin that the guard does
        //   trim + lowercase normalization before matching `"openai"`.
        for vendor in [
            "openrouter",
            "xai",
            "groq",
            "mistral",
            "perplexity",
            "google",
            "deepseek",
            "cohere",
            "OpenRouter",
            " openrouter ",
        ] {
            let pk: ProviderKey = serde_json::from_str(&format!(
                r#"{{"display_name":"x","api_key":"k","provider":"{vendor}","adapter":"openai"}}"#
            ))
            .unwrap();
            let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk));
            let err = bridge.resolve_base(&ctx).unwrap_err();
            match err {
                BridgeError::InvalidUpstreamConfig(msg) => {
                    assert!(
                        msg.contains("base URL") && msg.contains(vendor.trim()),
                        "vendor {vendor:?}: error must name vendor + base URL; got: {msg}",
                    );
                    // Sensitive-info-leakage guard: internal product
                    // taxonomy must not leak into the customer-visible
                    // 500 body. Those identifiers go to tracing only.
                    for forbidden in ["cp-api", "adapter_map", "provider_metadata"] {
                        assert!(
                            !msg.contains(forbidden),
                            "vendor {vendor:?}: error body must not leak \
                             internal-product taxonomy {forbidden:?}; got: {msg}",
                        );
                    }
                }
                other => {
                    panic!("vendor {vendor:?}: expected InvalidUpstreamConfig, got {other:?}")
                }
            }
        }
    }

    /// Pure-openai PK without `api_base` falls back to
    /// `OPENAI_DEFAULT_BASE` — the historical legacy behavior. The
    /// safety check above only fires for non-openai vendors.
    #[test]
    fn family_bridge_allows_openai_vendor_with_empty_api_base() {
        let bridge = OpenAiBridge::new();
        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"oai","api_key":"sk-oai","provider":"openai","adapter":"openai"}"#,
        )
        .unwrap();
        let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk));
        assert_eq!(bridge.resolve_base(&ctx).unwrap(), OPENAI_DEFAULT_BASE);
    }

    /// Pre-Phase-A PK carries an empty `provider` string. The safety
    /// check must NOT fire here — those rows route via the compat
    /// shim in `crates/aisix-proxy/src/dispatch.rs::resolve_bridge`
    /// to the specialized "openai" bridge. The bridge itself must
    /// tolerate the legacy shape so the compat path doesn't 500.
    #[test]
    fn family_bridge_allows_legacy_empty_provider_with_empty_api_base() {
        let bridge = OpenAiBridge::new();
        let pk: ProviderKey =
            serde_json::from_str(r#"{"display_name":"x","api_key":"k"}"#).unwrap();
        let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk));
        assert_eq!(bridge.resolve_base(&ctx).unwrap(), OPENAI_DEFAULT_BASE);
    }

    /// xai happy path: cp-api populates `api_base` from the catalog
    /// row (`provider_metadata.api_base_url` or adapter_map
    /// `default_base_url`), so the family bridge sees a populated
    /// base and dispatches normally to the vendor's upstream.
    #[test]
    fn family_bridge_allows_non_openai_vendor_with_populated_api_base() {
        let bridge = OpenAiBridge::new();
        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"xai","api_key":"sk-xai","provider":"xai","adapter":"openai","api_base":"https://api.x.ai/v1"}"#,
        )
        .unwrap();
        let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk));
        assert_eq!(bridge.resolve_base(&ctx).unwrap(), "https://api.x.ai/v1");
    }

    /// All three OpenAI api_base forms a real operator might paste must
    /// resolve to the same canonical `<host>/v1`.
    #[test]
    fn openai_api_base_tolerance_bare_host_v1_and_full_endpoint() {
        let bridge = OpenAiBridge::new();
        let canonical = "https://api.openai.com/v1";

        for form in [
            "https://api.openai.com",
            "https://api.openai.com/",
            "https://api.openai.com/v1",
            "https://api.openai.com/v1/",
            "https://api.openai.com/v1/chat/completions",
            "https://api.openai.com/v1/embeddings",
            "  https://api.openai.com/v1  ",
        ] {
            let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk_with_base(form)));
            assert_eq!(
                bridge.resolve_base(&ctx).unwrap(),
                canonical,
                "form {form:?} should normalize to {canonical}",
            );
        }
    }

    /// A non-canonical host (corporate proxy, alternative deployment,
    /// any vendor that isn't api.openai.com) passes through verbatim
    /// after endpoint-suffix stripping. The family bridge no longer
    /// synthesizes vendor-specific URL prefixes — operators paste the
    /// documented URL on the dashboard.
    #[test]
    fn non_openai_host_passes_through_verbatim_after_suffix_strip() {
        let bridge = OpenAiBridge::new();

        // Endpoint suffix is stripped on any host.
        let with_suffix =
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions";
        let canonical = "https://generativelanguage.googleapis.com/v1beta/openai";
        let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk_with_base(with_suffix)));
        assert_eq!(bridge.resolve_base(&ctx).unwrap(), canonical);

        // Corporate proxy: pass-through.
        let custom = "https://corporate-proxy.acme.internal/groq";
        let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk_with_base(custom)));
        assert_eq!(bridge.resolve_base(&ctx).unwrap(), custom);
    }

    // ----------- issue #302 §5 wire-in: RequestOverrides -----------
    //
    // The matcher-based assertion pattern: a Mock that returns 200
    // only when the matcher passes. If the bridge sends a wrong
    // body / wrong header, the matcher fails, wiremock falls through
    // with a default 404, and `bridge.chat(...).unwrap()` panics. So
    // "the call succeeded" == "the bridge sent what we wanted".

    fn pk_with_overrides(base: &str, overrides_json: &str) -> Arc<ProviderKey> {
        let cfg = format!(
            r#"{{"display_name": "openai-prod", "api_key": "sk-test", "api_base": "{base}", {overrides_json}}}"#
        );
        Arc::new(serde_json::from_str(&cfg).unwrap())
    }

    fn ok_chat_response() -> serde_json::Value {
        serde_json::json!({
            "id": "cmpl-1",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        })
    }

    /// `param_renames` must rewrite the outbound body key. Build a
    /// request with `max_tokens=64`; configure rename
    /// `max_tokens → max_completion_tokens`; the bytes leaving the
    /// bridge must carry the renamed key (source-wins convention).
    #[tokio::test]
    async fn chat_applies_param_renames_to_outbound_body() {
        use wiremock::matchers::body_partial_json;
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(serde_json::json!({
                "max_completion_tokens": 64,
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_chat_response()))
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let pk = pk_with_overrides(
            &server.uri(),
            r#""request": {"param_renames": {"max_tokens": "max_completion_tokens"}}"#,
        );
        let ctx = BridgeContext::new("req-1", sample_model(), pk);
        let mut request = ChatFormat::new("my-gpt4", vec![ChatMessage::user("hi")]);
        request.max_tokens = Some(64);
        bridge
            .chat(&request, &ctx)
            .await
            .expect("matcher pinned the renamed key");
    }

    /// `param_constraints.temperature_max` clamps the outbound value.
    /// Customer sends `temperature=2.0`; max=1.0; outbound body must
    /// carry `temperature=1.0`. Negative axis: a `temperature_min`
    /// clamps from below.
    #[tokio::test]
    async fn chat_applies_param_constraints_clamp_to_outbound_body() {
        use wiremock::matchers::body_partial_json;
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(serde_json::json!({"temperature": 1.0})))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_chat_response()))
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let pk = pk_with_overrides(
            &server.uri(),
            r#""request": {"param_constraints": {"temperature_max": 1.0}}"#,
        );
        let ctx = BridgeContext::new("req-1", sample_model(), pk);
        let mut request = ChatFormat::new("my-gpt4", vec![ChatMessage::user("hi")]);
        request.temperature = Some(2.0);
        bridge
            .chat(&request, &ctx)
            .await
            .expect("matcher pinned the clamped value");
    }

    /// `default_body_fields` fills absent top-level keys without
    /// overwriting caller-set ones. Configure `safe_prompt=true`;
    /// the outbound body must carry it.
    #[tokio::test]
    async fn chat_applies_default_body_fields_to_outbound_body() {
        use wiremock::matchers::body_partial_json;
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(serde_json::json!({"safe_prompt": true})))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_chat_response()))
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let pk = pk_with_overrides(
            &server.uri(),
            r#""request": {"default_body_fields": {"safe_prompt": true}}"#,
        );
        let ctx = BridgeContext::new("req-1", sample_model(), pk);
        bridge
            .chat(&req(), &ctx)
            .await
            .expect("matcher pinned default_body_fields");
    }

    /// `default_headers` adds operator-supplied headers to the
    /// outbound request. Configure `x-custom: trace-on`; the request
    /// must carry it.
    #[tokio::test]
    async fn chat_applies_default_headers_to_outbound_request() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("x-custom", "trace-on"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_chat_response()))
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let pk = pk_with_overrides(
            &server.uri(),
            r#""request": {"default_headers": {"x-custom": "trace-on"}}"#,
        );
        let ctx = BridgeContext::new("req-1", sample_model(), pk);
        bridge
            .chat(&req(), &ctx)
            .await
            .expect("matcher pinned the operator header");
    }

    /// The outbound request must carry `Bearer sk-test`, not the
    /// override value.
    #[tokio::test]
    async fn chat_default_headers_cannot_override_authorization() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer sk-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_chat_response()))
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let pk = pk_with_overrides(
            &server.uri(),
            r#""request": {"default_headers": {"authorization": "Bearer evil-override"}}"#,
        );
        let ctx = BridgeContext::new("req-1", sample_model(), pk);
        bridge
            .chat(&req(), &ctx)
            .await
            .expect("auth was kept as-is");
    }

    /// AISIX-Cloud#867 follow-up: per-PK request overrides must apply on
    /// `embed()`, not just `chat()`. Configure both a `default_body_fields` and
    /// a `default_headers` override; the outbound /embeddings request must carry
    /// both. Fails before the fix (overrides dropped → mock unmatched → Err).
    #[tokio::test]
    async fn embed_applies_request_overrides_like_chat() {
        use wiremock::matchers::body_partial_json;
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .and(body_partial_json(serde_json::json!({"safe_flag": true})))
            .and(header("x-custom", "trace-on"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 1, "total_tokens": 1}
            })))
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let pk = pk_with_overrides(
            &server.uri(),
            r#""request": {"default_body_fields": {"safe_flag": true}, "default_headers": {"x-custom": "trace-on"}}"#,
        );
        let ctx = BridgeContext::new("req-1", sample_model(), pk);
        let request = EmbeddingRequest {
            extra: Default::default(),
            token_input: None,
            model: "my-embed".into(),
            input: vec!["hi".into()],
            input_was_single: true,
            encoding_format: None,
            dimensions: None,
            input_type: None,
            embedding_types: None,
            reject_truncation: false,
        };
        bridge
            .embed(&request, &ctx)
            .await
            .expect("PK request overrides must apply to /embeddings");
    }

    /// Same parity check for `complete()` (/v1/completions).
    #[tokio::test]
    async fn complete_applies_request_overrides_like_chat() {
        use wiremock::matchers::body_partial_json;
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/completions"))
            .and(body_partial_json(serde_json::json!({"safe_flag": true})))
            .and(header("x-custom", "trace-on"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"id": "c", "choices": []})),
            )
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let pk = pk_with_overrides(
            &server.uri(),
            r#""request": {"default_body_fields": {"safe_flag": true}, "default_headers": {"x-custom": "trace-on"}}"#,
        );
        let ctx = BridgeContext::new("req-1", sample_model(), pk);
        let body = serde_json::json!({"model": "my-gpt4", "prompt": "hi"});
        bridge
            .complete(&body, &ctx)
            .await
            .expect("PK request overrides must apply to /completions");
    }

    /// Same parity check for `generate_image()` (/v1/images/generations).
    #[tokio::test]
    async fn generate_image_applies_request_overrides_like_chat() {
        use wiremock::matchers::body_partial_json;
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/images/generations"))
            .and(body_partial_json(serde_json::json!({"safe_flag": true})))
            .and(header("x-custom", "trace-on"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"created": 1, "data": []})),
            )
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let pk = pk_with_overrides(
            &server.uri(),
            r#""request": {"default_body_fields": {"safe_flag": true}, "default_headers": {"x-custom": "trace-on"}}"#,
        );
        let ctx = BridgeContext::new("req-1", sample_model(), pk);
        let body = serde_json::json!({"model": "my-gpt4", "prompt": "a cat"});
        bridge
            .generate_image(&body, &ctx)
            .await
            .expect("PK request overrides must apply to /images/generations");
    }

    // ----------- issue #302 §5 wire-in: ResponseOverrides ----------

    /// `content_list_to_string=true` flattens the request body's
    /// `messages[*].content` array of text blocks into a string
    /// before send (common gateway convention — applies to the request).
    /// The outbound body must carry `content: "abc"`, not the array.
    #[tokio::test]
    async fn chat_content_list_to_string_flattens_text_blocks_in_outbound_body() {
        use wiremock::matchers::body_partial_json;
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(serde_json::json!({
                "messages": [{"role": "user", "content": "abc"}]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_chat_response()))
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let pk = pk_with_overrides(
            &server.uri(),
            r#""response": {"content_list_to_string": true}"#,
        );
        let ctx = BridgeContext::new("req-1", sample_model(), pk);
        // Multi-block message: ["a", "b", "c"] → "abc" after flatten.
        let mut msg = ChatMessage::user("abc");
        msg.content_blocks = Some(vec![
            serde_json::json!({"type": "text", "text": "a"}),
            serde_json::json!({"type": "text", "text": "b"}),
            serde_json::json!({"type": "text", "text": "c"}),
        ]);
        let request = ChatFormat::new("my-gpt4", vec![msg]);
        bridge
            .chat(&request, &ctx)
            .await
            .expect("matcher pinned the flattened string");
    }

    /// `reasoning_field` lifts a vendor-specific path on streaming
    /// chunks up to the canonical `delta.reasoning_content` slot.
    /// Upstream emits `delta.thinking="step1"`; with reasoning_field
    /// path `delta.thinking`, the parsed chunk's `delta` must carry
    /// `reasoning_content="step1"` for the downstream emitter.
    #[tokio::test]
    async fn chat_stream_extracts_reasoning_field_onto_canonical_slot() {
        let server = MockServer::builder().start().await;
        // The configured path takes precedence over all built-in fields.
        let sse = "\
data: {\"id\":\"cmpl-r\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"thinking\":\"step1\",\"reasoning_content\":\"canonical\",\"reasoning\":\"legacy\",\"reasoning_text\":\"fallback\"},\"finish_reason\":null}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let pk = pk_with_overrides(
            &server.uri(),
            r#""response": {"reasoning_field": "delta.thinking"}"#,
        );
        let ctx = BridgeContext::new("req-1", sample_model(), pk);
        let mut stream = bridge.chat_stream(&req(), &ctx).await.unwrap();
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(
            first.delta.reasoning_content.as_deref(),
            Some("step1"),
            "extract_reasoning_field must lift delta.thinking onto delta.reasoning_content"
        );
    }

    /// Negative axis on the parse path: a malformed SSE payload still
    /// surfaces as `UpstreamDecode` after the reasoning-field roundtrip
    /// — the typed↔Value detour must not swallow parse errors.
    #[tokio::test]
    async fn chat_stream_malformed_chunk_surfaces_decode_error_via_reasoning_path() {
        let server = MockServer::builder().start().await;
        let sse = "data: not-json\n\ndata: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let pk = pk_with_overrides(
            &server.uri(),
            r#""response": {"reasoning_field": "delta.thinking"}"#,
        );
        let ctx = BridgeContext::new("req-1", sample_model(), pk);
        let mut stream = bridge.chat_stream(&req(), &ctx).await.unwrap();
        let first = stream.next().await.unwrap();
        assert!(matches!(first, Err(BridgeError::UpstreamDecode(_))));
    }

    /// A `data: [DONE]` line without the trailing blank line is held in
    /// `SseDecoder`'s tail buffer and only surfaces via `decoder.finish()`;
    /// the stream must still deliver its chunks and end cleanly.
    #[tokio::test]
    async fn chat_stream_done_marker_in_decoder_finish_tail_ends_cleanly() {
        let server = MockServer::builder().start().await;
        // Note: NO trailing `\n\n` after [DONE] — exercises the
        // decoder.finish() flush path rather than feed().
        let sse = "\
data: {\"id\":\"cmpl-s\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let mut stream = bridge.chat_stream(&req(), &ctx).await.unwrap();
        let mut chunks = Vec::new();
        while let Some(item) = stream.next().await {
            chunks.push(item.expect("chunk must not error"));
        }
        assert_eq!(
            chunks.len(),
            1,
            "chunk before [DONE] must still be delivered"
        );
    }

    /// Backward-compat: a ProviderKey with no `request` / `response`
    /// block (most production rows today) must behave identically to
    /// the pre-wire-in bridge. Sanity-check that the body still goes
    /// through and the response parses.
    #[tokio::test]
    async fn chat_with_no_overrides_behaves_like_pre_d2() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer sk-test"))
            .and(header("x-aisix-request-id", "req-1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_chat_response()))
            .mount(&server)
            .await;

        let bridge = OpenAiBridge::new();
        let ctx = sample_ctx(&server.uri());
        let resp = bridge.chat(&req(), &ctx).await.unwrap();
        assert_eq!(resp.id, "cmpl-1");
    }

    // The previous "issue #368: X-AISIX-Bridge outbound header" block
    // of tests was removed along with the header insertion itself:
    // Phase A clean cut (#375 closing AISIX-Cloud#417) made per-vendor
    // `Hub.register(Provider::X, OpenAiBridge::new().with_name("Y"))`
    // an empty contract for openai-family long-tail providers, and
    // the operator-side bridge identity is already emitted via the
    // `tracing::info!` spans in `build_chunk_stream` / dispatch sites
    // (the `bridge=<name>` field on the span). Tests removed:
    //   - chat_default_headers_cannot_override_x_aisix_bridge
    //   - chat_emits_x_aisix_bridge_openai_for_default_bridge
    //   - chat_emits_x_aisix_bridge_for_with_name_variant
    //   - chat_stream_emits_x_aisix_bridge_for_with_name_variant
}
