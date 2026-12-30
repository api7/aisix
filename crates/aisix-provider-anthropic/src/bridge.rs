//! `AnthropicBridge` — concrete [`Bridge`] for the Claude Messages API.
//!
//! Mirrors `OpenAiBridge`'s transport shape but differs in three important
//! places:
//!
//! - **Auth header**: `x-api-key: <key>` + `anthropic-version` (Bearer not
//!   accepted).
//! - **Endpoint**: `POST {base}/v1/messages`. We append `/v1/messages`
//!   ourselves because the Model's `api_base` is the host, not the
//!   messages endpoint.
//! - **Stream model**: event-typed SSE where only a couple of variants
//!   yield user-visible chunks. We drive that via `StreamState`.
//!
//! Error mapping is identical to OpenAi — the `BridgeError` contract from
//! PR #6 applies verbatim.

use aisix_gateway::url_cache::{cached_endpoint_url, EndpointUrl};
use aisix_gateway::{
    Bridge, BridgeContext, BridgeError, ChatChunk, ChatChunkStream, ChatFormat, ChatResponse,
    SseDecoder, SseEvent,
};
use async_trait::async_trait;
use futures::StreamExt;
use reqwest::{header, Client, StatusCode};
use std::time::{Duration, Instant};

use aisix_gateway::media_fetch::{fetch_media_urls, user_and_tool_turns, Encoding};

use crate::platform;
use crate::wire::{
    anthropic_needs_fetch, apply_auto_prompt_caching, build_request, has_positional_system,
    response_into_chat_response_from, split_system_with, AnthropicResponse, AnthropicStreamEvent,
    MediaUrls, StreamState,
};
use aisix_gateway::instructions::with_system_placement_hint;
use aisix_gateway::reasoning_state::{Publisher, ReasoningOrigin};

/// Matches the API header that Anthropic bakes backwards-compat into.
/// Pinned here rather than config-driven so each bridge version ships
/// a known compatible version string; bumping it is a code change.
pub const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Fallback host used when the Model doesn't set `api_base` and the
/// Provider enum's default is missing. Real operators set `api_base`
/// on the Model to point at the Anthropic-owned endpoint they use.
pub const ANTHROPIC_DEFAULT_BASE: &str = "https://api.anthropic.com";

pub struct AnthropicBridge {
    client: Client,
    api_version: &'static str,
}

impl AnthropicBridge {
    pub fn new() -> Self {
        Self::with_client(default_client())
    }

    pub fn with_client(client: Client) -> Self {
        Self {
            client,
            api_version: ANTHROPIC_VERSION,
        }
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

    pub fn with_api_version(mut self, v: &'static str) -> Self {
        self.api_version = v;
        self
    }
}

impl Default for AnthropicBridge {
    fn default() -> Self {
        Self::new()
    }
}

fn default_client() -> Client {
    aisix_gateway::client_builder()
        .build()
        .unwrap_or_else(|_| Client::new())
}

/// Path suffixes the Anthropic bridge appends. If an operator
/// accidentally pastes a fuller form into `api_base`, strip the suffix
/// so request building still produces the right URL.
const ANTHROPIC_ENDPOINT_SUFFIXES: &[&str] = &["/v1/messages", "/v1"];

/// Tolerate the common variations of `api_base` an operator might
/// paste for the Anthropic upstream. Accepted forms:
///
/// - `https://api.anthropic.com` (canonical)
/// - `https://api.anthropic.com/` (trailing slash)
/// - `https://api.anthropic.com/v1` (extra `/v1` segment — common copy-paste
///   habit from OpenAI conventions)
/// - `https://api.anthropic.com/v1/messages` (full upstream URL pasted)
///
/// All collapse to the canonical bare host. The bridge then appends
/// `/v1/messages` at request time.
fn normalize_api_base(base: &str) -> String {
    let trimmed = base.trim_end_matches('/');
    for suffix in ANTHROPIC_ENDPOINT_SUFFIXES {
        if let Some(rest) = trimmed.strip_suffix(suffix) {
            return rest.trim_end_matches('/').to_string();
        }
    }
    trimmed.to_string()
}

/// The `apis.messages` base this key declares, or `""`. Feeds the URL
/// cache fingerprint so editing the entry rebuilds the cached URL, the
/// same way editing `api_base` does.
fn declared_messages_base(ctx: &BridgeContext) -> &str {
    ctx.provider_key
        .apis
        .as_ref()
        .and_then(|apis| apis.messages.as_ref())
        .and_then(|entry| entry.base.as_deref())
        .unwrap_or("")
}

/// The Anthropic Messages body a chat request becomes for a token count: the
/// conversion the chat call to the same upstream takes. `platform` names a
/// platform serving Claude (as in [`MediaUrls::Refused`]); `None` is an
/// Anthropic-wire upstream. Also returns `ctx` with the time the media
/// downloads took charged to its deadline.
///
/// The caller applies the provider key's body overrides, then
/// [`retain_counted_fields`].
pub async fn count_tokens_body<'c>(
    req: std::borrow::Cow<'_, ChatFormat>,
    ctx: &'c BridgeContext,
    platform: Option<&'static str>,
) -> Result<(serde_json::Value, std::borrow::Cow<'c, BridgeContext>), BridgeError> {
    let req = aisix_gateway::tool_calls::chat_without_thought_signatures(req);
    let (req, _) = aisix_gateway::tool_calls::legacy_functions_as_tools(req)?;
    let upstream = upstream_model(ctx)?;
    let (urls, reads_claude_state, mid_system) = match platform {
        Some(name) => (
            MediaUrls::Refused(name),
            true,
            crate::wire::keeps_mid_system(&ctx.model),
        ),
        None => {
            let url = messages_url(ctx)?;
            let anthropic = is_anthropic_api(&url);
            (
                // Anthropic's count refuses the URL sources its Messages API
                // reads.
                // <https://platform.claude.com/docs/en/build-with-claude/token-counting>
                if anthropic {
                    MediaUrls::Refused("Anthropic token counting")
                } else {
                    MediaUrls::Accepted
                },
                anthropic,
                keeps_mid_system(&url, &ctx.model),
            )
        }
    };
    let fetched = fetch_media_urls(&req, ctx, Encoding::Base64, user_and_tool_turns, |m| {
        anthropic_needs_fetch(m, urls)
    })
    .await?;
    let (system, messages) =
        split_system_with(&req, reads_claude_state, mid_system, urls, &fetched)
            .map_err(|e| BridgeError::InvalidRequest(e.to_string()))?;
    let body = build_request(&req, upstream, system, messages, false)?;
    let body = serde_json::to_value(&body)
        .map_err(|e| BridgeError::Config(format!("serialize Anthropic request body: {e}")))?;
    Ok((body, fetched.charge(ctx)))
}

/// Drop the fields of a Messages body that only shape generation, which
/// token counting refuses.
pub fn retain_counted_fields(body: &mut serde_json::Value) {
    if let Some(fields) = body.as_object_mut() {
        fields.retain(|name, _| COUNTED_FIELDS.contains(&name.as_str()));
    }
}

/// The request fields Anthropic's token counting takes.
/// <https://platform.claude.com/docs/en/api/messages-count-tokens>
const COUNTED_FIELDS: &[&str] = &[
    "model",
    "messages",
    "system",
    "tools",
    "tool_choice",
    "thinking",
    "output_config",
    "mcp_servers",
    "context_management",
];

/// The verbatim `/v1/messages` and `count_tokens` passthrough builds its
/// URL without this bridge, through `resolve_base_url_for` in
/// `aisix-proxy`'s dispatch module; its `falls_back_to_anthropic_default`
/// states this same fallback plus the `adapter: anthropic` check dispatch
/// applies before an empty-vendor key reaches this bridge. Change the two
/// together, or the translated and the verbatim path send one key to two
/// different hosts.
fn resolve_base(ctx: &BridgeContext) -> Result<String, BridgeError> {
    // A Provider Key that declares `apis.messages` names where the
    // Anthropic wire lives on this upstream, which is where this bridge
    // dispatches — so the declaration has to reach here too, or the
    // `/v1/messages` passthrough and the translated path would send the
    // same upstream route to two different hosts.
    if let Some(base) = ctx
        .provider_key
        .apis
        .as_ref()
        .and_then(|apis| apis.messages.as_ref())
        .and_then(|entry| entry.base.as_deref())
        .map(str::trim)
        .filter(|base| !base.is_empty())
    {
        return Ok(normalize_api_base(base));
    }
    match ctx.provider_key.api_base.as_deref() {
        Some(b) if !b.trim().is_empty() => Ok(normalize_api_base(b.trim())),
        _ => {
            // Family-bridge safety: when `AnthropicBridge` is the
            // family registration (registered via
            // `register_family(Adapter::Anthropic, ...)`) AND the
            // dispatching `ProviderKey.provider` identifies a vendor
            // that ISN'T anthropic, refuse to fall back to
            // `ANTHROPIC_DEFAULT_BASE` — that would silently route the
            // vendor's API key to `api.anthropic.com`. Mirrors the
            // OpenAI-family guard in
            // `crates/aisix-provider-openai/src/bridge.rs::resolve_base`.
            //
            // Pre-Phase-A rows (empty `ProviderKey.provider`) fall
            // through to the historical default-base path unchanged.
            let pk_vendor_raw = ctx.provider_key.provider.as_str();
            let pk_vendor_normalized = pk_vendor_raw.trim().to_ascii_lowercase();
            if !pk_vendor_normalized.is_empty() && pk_vendor_normalized != "anthropic" {
                // Operator-facing detail (route, provider topology,
                // remediation steps) goes to logs only — keep the
                // customer-visible 500 body short and free of
                // internal-product taxonomy (cp-api / adapter_map /
                // provider_metadata field names are not part of any
                // wire contract a customer should depend on).
                tracing::error!(
                    target: "aisix_provider_anthropic::bridge",
                    pk_display_name = %ctx.provider_key.display_name,
                    pk_vendor = %pk_vendor_raw,
                    "provider_key has no api_base; family bridge refusing fallback to \
                     api.anthropic.com. Operator action: populate `api_base` on the \
                     ProviderKey resource (managed deployments: via adapter_map / \
                     provider_metadata.api_base_url on the control plane; standalone: \
                     directly on the resource)."
                );
                return Err(BridgeError::InvalidUpstreamConfig(format!(
                    "provider_key for vendor {pk_vendor_raw:?} has no upstream base URL \
                     configured"
                )));
            }
            Ok(ANTHROPIC_DEFAULT_BASE.to_string())
        }
    }
}

fn messages_url(ctx: &BridgeContext) -> Result<EndpointUrl, BridgeError> {
    cached_endpoint_url(
        &ctx.provider_key_id,
        "anthropic/messages",
        &[
            declared_messages_base(ctx),
            ctx.provider_key.api_base.as_deref().unwrap_or(""),
            &ctx.provider_key.provider,
        ],
        || Ok(format!("{}/v1/messages", resolve_base(ctx)?)),
    )
}

/// Whether the endpoint is Anthropic's own Messages API.
fn is_anthropic_api(url: &EndpointUrl) -> bool {
    matches!(url, EndpointUrl::Parsed(url)
        if url.scheme() == "https"
            && url.host_str() == Some("api.anthropic.com")
            && url.port().is_none()
            && url.path() == "/v1/messages")
}

/// Anthropic's own Messages API takes mid-conversation `system` turns; a
/// compatible endpoint elsewhere gets them as annotated user turns.
fn keeps_mid_system(url: &EndpointUrl, model: &aisix_core::Model) -> bool {
    is_anthropic_api(url) && crate::wire::keeps_mid_system(model)
}

/// Who the reasoning state this endpoint returns comes from: Claude only
/// on Anthropic's own API, never a compatible endpoint elsewhere.
fn reasoning_origin(url: &EndpointUrl, ctx: &BridgeContext) -> ReasoningOrigin {
    let publisher = if is_anthropic_api(url) {
        Publisher::Claude
    } else {
        Publisher::Other
    };
    ReasoningOrigin::new(publisher, &ctx.provider_key_id)
}

fn api_key(ctx: &BridgeContext) -> Result<&str, BridgeError> {
    let k = &ctx.provider_key.api_key;
    if k.is_empty() {
        return Err(BridgeError::InvalidUpstreamCredentials(
            "provider_key.api_key is empty".into(),
        ));
    }
    // Reject a secret that can't be a valid `x-api-key` header value
    // (control bytes etc.) up front as customer-fixable config, mirroring
    // the openai / azure bridges — otherwise reqwest's `.header()` fails
    // later with an opaque builder error (#367).
    if header::HeaderValue::from_str(k).is_err() {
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

/// A non-2xx answer from an Anthropic-wire endpoint as a [`BridgeError`]
/// carrying the upstream's own `error.type` and `error.message`, never the
/// raw body as the message. Shared with the proxy's `/v1/messages` and
/// `count_tokens` passthroughs.
pub async fn map_http_error(status: StatusCode, resp: reqwest::Response) -> BridgeError {
    aisix_gateway::capture_upstream_error_http(
        status,
        resp,
        aisix_gateway::UpstreamWire::Anthropic,
        parse_anthropic_error_envelope,
    )
    .await
}

/// Parse the Anthropic error envelope:
///
/// ```json
/// {"type": "error", "error": {"type": "...", "message": "..."}}
/// ```
///
/// Anthropic does not carry `code` or `param` fields — those stay
/// `None`. The translation table at render time derives an OpenAI
/// `code` from `kind` when crossing wire formats.
///
/// Reference: <https://docs.anthropic.com/en/api/errors>
fn parse_anthropic_error_envelope(body: &[u8]) -> Option<aisix_gateway::UpstreamErrorView> {
    #[derive(serde::Deserialize)]
    struct Outer {
        error: Inner,
    }
    #[derive(serde::Deserialize)]
    struct Inner {
        #[serde(rename = "type")]
        kind: Option<String>,
        message: Option<String>,
    }
    let outer: Outer = serde_json::from_slice(body).ok()?;
    Some(aisix_gateway::UpstreamErrorView {
        kind: outer.error.kind,
        message: outer.error.message,
        code: None,
        param: None,
        native_body: None,
    })
}

async fn with_deadline<T, F>(
    deadline: Option<Duration>,
    started: Instant,
    fut: F,
) -> Result<T, BridgeError>
where
    F: std::future::Future<Output = Result<T, BridgeError>>,
{
    match deadline {
        None => fut.await,
        Some(d) => match tokio::time::timeout(d, fut).await {
            Ok(r) => r,
            Err(_) => Err(BridgeError::Timeout {
                elapsed_ms: started.elapsed().as_millis() as u64,
                cause: String::new(),
            }),
        },
    }
}

/// Build this bridge's outbound `HeaderMap`.
///
/// Bridge-owned headers go in FIRST, then the ProviderKey's
/// `request.default_headers` / `request.forward_client_headers` through the
/// shared pipeline: a static operator header cannot displace them, and a
/// forwarded client header displaces only the credential slot it was
/// explicitly pointed at. Building a map rather than chaining
/// `RequestBuilder::header` — which APPENDS — is what keeps a slot both
/// sides name single-valued on the wire.
fn build_request_headers(
    api_key_str: &str,
    api_version: &'static str,
    request_id: &str,
    sse: bool,
    hdr: &aisix_gateway::UpstreamHeaderContext<'_>,
) -> Result<reqwest::header::HeaderMap, BridgeError> {
    use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

    let mut headers = HeaderMap::new();
    // Not sent beside a credential of the caller's own that the operator
    // forwards.
    if !aisix_gateway::ForwardedClientHeaders::resolve(hdr).brings_credential() {
        let key = HeaderValue::from_str(api_key_str).map_err(|e| {
            BridgeError::InvalidUpstreamCredentials(format!(
                "api key contains invalid header chars: {e}"
            ))
        })?;
        headers.insert(HeaderName::from_static("x-api-key"), key);
    }
    headers.insert(
        HeaderName::from_static("anthropic-version"),
        HeaderValue::from_static(api_version),
    );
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
    aisix_gateway::apply_request_headers(&mut headers, hdr, "x-api-key");
    Ok(headers)
}

/// The wire bytes of a translated request, built where the translation is
/// a temporary so it is gone before the upstream is awaited — see
/// [`aisix_gateway::json_body`].
fn outbound_bytes<T: serde::Serialize>(body: &T) -> Result<bytes::Bytes, BridgeError> {
    aisix_gateway::json_body(body)
        .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))
}

/// [`outbound_bytes`] with the Provider Key's `request.*` body overrides
/// applied, and the beta they need the header to name. A key that rewrites
/// nothing keeps the typed serialization.
fn outbound_bytes_with_overrides(
    request: &crate::wire::AnthropicRequest<'_>,
    ctx: &BridgeContext,
) -> Result<(bytes::Bytes, Option<&'static str>), BridgeError> {
    let Some(overrides) = ctx
        .provider_key
        .request
        .as_ref()
        .filter(|r| r.rewrites_body())
    else {
        let beta = platform::thinking_binding_beta(&request.extra);
        return Ok((outbound_bytes(request)?, beta));
    };
    let mut body = serde_json::to_value(request)
        .map_err(|e| BridgeError::Config(format!("serialize request body: {e}")))?;
    if let Some(obj) = body.as_object_mut() {
        if request.yields_max_tokens_to(overrides) {
            obj.shift_remove("max_tokens");
        }
    }
    aisix_gateway::body_overrides::apply_request_body_overrides(&mut body, overrides);
    let beta = body.as_object().and_then(platform::thinking_binding_beta);
    Ok((outbound_bytes(&body)?, beta))
}

#[async_trait]
impl Bridge for AnthropicBridge {
    fn name(&self) -> &'static str {
        "anthropic"
    }

    fn wire_protocol(&self) -> &'static str {
        aisix_core::Adapter::Anthropic.wire_protocol()
    }

    fn reads_cache_markers(&self, _ctx: &BridgeContext) -> bool {
        true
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
        let req = aisix_gateway::tool_calls::chat_without_thought_signatures(req);
        let (req, legacy) = aisix_gateway::tool_calls::legacy_functions_as_tools(req)?;
        let key = api_key(ctx)?;
        let upstream = upstream_model(ctx)?;

        let url = messages_url(ctx)?;
        let origin = reasoning_origin(&url, ctx);
        let fetched = fetch_media_urls(&req, ctx, Encoding::Base64, user_and_tool_turns, |m| {
            anthropic_needs_fetch(m, MediaUrls::Accepted)
        })
        .await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        let ((body, beta), positional_system) = {
            let (system, messages) = split_system_with(
                &req,
                is_anthropic_api(&url),
                keeps_mid_system(&url, &ctx.model),
                MediaUrls::Accepted,
                &fetched,
            )
            .map_err(|e| BridgeError::InvalidRequest(e.to_string()))?;
            let positional_system = has_positional_system(&messages);
            let mut body = build_request(&req, upstream, system, messages, false)?;
            apply_auto_prompt_caching(&mut body, &ctx.model);
            (
                outbound_bytes_with_overrides(&body, ctx)?,
                positional_system,
            )
        };
        // The owned request is not needed past its wire bytes.
        drop(req);
        let client = self.client_for(ctx);
        let api_version = self.api_version;
        let request_id = ctx.request_id.clone();
        let mut headers =
            build_request_headers(key, api_version, &request_id, false, &ctx.header_ctx())?;
        if let Some(beta) = beta {
            platform::add_header_beta(&mut headers, beta);
        }
        let mut outbound = aisix_gateway::headroom::prepare(
            url.post_on(&client).headers(headers).body(body),
            aisix_gateway::headroom::Wire::Messages,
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
                return Err(with_system_placement_hint(
                    map_http_error(status, resp).await,
                    positional_system,
                    &ctx.model,
                ));
            }

            let parsed: AnthropicResponse = crate::wire::decode_success_body(resp, started).await?;
            Ok(legacy.reply(response_into_chat_response_from(parsed, &origin)))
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
        let req = aisix_gateway::tool_calls::chat_without_thought_signatures(req);
        let (req, legacy) = aisix_gateway::tool_calls::legacy_functions_as_tools(req)?;
        let key = api_key(ctx)?;
        let upstream = upstream_model(ctx)?;

        let url = messages_url(ctx)?;
        let origin = reasoning_origin(&url, ctx);
        let fetched = fetch_media_urls(&req, ctx, Encoding::Base64, user_and_tool_turns, |m| {
            anthropic_needs_fetch(m, MediaUrls::Accepted)
        })
        .await?;
        let charged = fetched.charge(ctx);
        let ctx = &*charged;
        let ((body, beta), positional_system) = {
            let (system, messages) = split_system_with(
                &req,
                is_anthropic_api(&url),
                keeps_mid_system(&url, &ctx.model),
                MediaUrls::Accepted,
                &fetched,
            )
            .map_err(|e| BridgeError::InvalidRequest(e.to_string()))?;
            let positional_system = has_positional_system(&messages);
            let mut body = build_request(&req, upstream, system, messages, true)?;
            apply_auto_prompt_caching(&mut body, &ctx.model);
            (
                outbound_bytes_with_overrides(&body, ctx)?,
                positional_system,
            )
        };
        // The owned request is not needed past its wire bytes.
        drop(req);
        let client = self.client_for(ctx);
        let api_version = self.api_version;
        let request_id = ctx.request_id.clone();
        let mut headers =
            build_request_headers(key, api_version, &request_id, true, &ctx.header_ctx())?;
        if let Some(beta) = beta {
            platform::add_header_beta(&mut headers, beta);
        }
        let outbound = aisix_gateway::headroom::prepare(
            url.post_on(&client).headers(headers).body(body),
            aisix_gateway::headroom::Wire::Messages,
            upstream,
        )
        .await?;
        let started = Instant::now();

        let resp =
            with_deadline(ctx.deadline, started, async move { outbound.send().await }).await?;

        let resp = aisix_gateway::tap_upstream_response(resp);
        let status = resp.status();
        if !status.is_success() {
            return Err(with_system_placement_hint(
                aisix_gateway::upstream_error_within(ctx.deadline, resp, |resp| {
                    map_http_error(status, resp)
                })
                .await,
                positional_system,
                &ctx.model,
            ));
        }

        let byte_stream = aisix_gateway::upstream_sse_stream(resp);
        let stream = build_chunk_stream(byte_stream, origin);
        Ok(legacy.reply_stream(Box::pin(stream)))
    }
}

fn build_chunk_stream<S>(
    byte_stream: S,
    origin: ReasoningOrigin,
) -> impl futures::Stream<Item = Result<ChatChunk, BridgeError>> + Send
where
    S: futures::Stream<Item = reqwest::Result<bytes::Bytes>> + Send + 'static,
{
    async_stream::try_stream! {
        let mut decoder = SseDecoder::new();
        let mut stream = Box::pin(byte_stream);
        let mut state = StreamState::from_origin(origin);

        loop {
            // At EOF, `finish` flushes a last frame the upstream never
            // terminated, and reports a frame that outgrew the bound after
            // the last events were returned.
            let (events, eof) = match stream.next().await {
                Some(next) => {
                    let chunk = next.map_err(|e| BridgeError::http_transport(&e))?;
                    (decoder.feed(chunk.as_ref()).map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?, false)
                }
                None => (
                    decoder.finish().map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?.into_iter().collect(),
                    true,
                ),
            };
            for event in events {
                let SseEvent::Data(payload) = event else { continue };
                let parsed: AnthropicStreamEvent = serde_json::from_str(&payload)
                    .map_err(|e| BridgeError::upstream_json_decode("Anthropic SSE data", &e))?;
                if let AnthropicStreamEvent::Error { error } = &parsed {
                    Err(crate::wire::stream_error_into_bridge_error(error))?;
                }
                if let Some(c) = state.next_chunk(&parsed) {
                    yield c;
                }
                if StreamState::is_terminal(&parsed) {
                    aisix_gateway::read_out(stream);
                    return;
                }
            }
            if eof {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn a_count_has_an_image_url_downloaded_only_for_anthropics_own_api() {
        let model: aisix_core::Model = serde_json::from_value(serde_json::json!({
            "display_name": "m", "provider": "anthropic", "model_name": "claude",
            "provider_key_id": "11111111-1111-1111-1111-111111111111",
        }))
        .unwrap();
        let model = std::sync::Arc::new(model);
        let chat: ChatFormat = serde_json::from_value(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://127.0.0.1:1/a.png"}},
            ]}],
        }))
        .unwrap();
        for (base, downloaded) in [
            ("https://api.anthropic.com", true),
            ("https://claude.example", false),
        ] {
            let key: aisix_core::ProviderKey = serde_json::from_value(serde_json::json!({
                "display_name": "k", "provider": "anthropic", "adapter": "anthropic",
                "api_key": "k", "api_base": base,
            }))
            .unwrap();
            let ctx = BridgeContext::new("r", model.clone(), std::sync::Arc::new(key));
            let body = count_tokens_body(std::borrow::Cow::Borrowed(&chat), &ctx, None).await;
            match body {
                // The address is one the gateway does not download from.
                Err(e) => {
                    assert!(downloaded, "{base}: {e}");
                    assert!(e.to_string().contains("does not download"), "{e}");
                }
                Ok((body, _)) => {
                    assert!(!downloaded, "{base}");
                    assert_eq!(body["messages"][0]["content"][0]["source"]["type"], "url");
                }
            }
        }
    }

    use super::*;
    use aisix_core::{Model, ProviderKey};
    use aisix_gateway::{ChatMessage, FinishReason, Role};
    use std::sync::Arc;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    async fn collect_stream(chunks: Vec<Vec<u8>>) -> Vec<Result<ChatChunk, BridgeError>> {
        let bytes = futures::stream::iter(
            chunks
                .into_iter()
                .map(|c| Ok::<_, reqwest::Error>(bytes::Bytes::from(c))),
        );
        build_chunk_stream(bytes, ReasoningOrigin::new(Publisher::Claude, "pk"))
            .collect()
            .await
    }

    fn sse(event: &str, data: serde_json::Value) -> String {
        format!("event: {event}\ndata: {data}\n\n")
    }

    /// A last chunk that completes a frame and then outgrows the frame bound
    /// fails the stream once the body ends, rather than ending it cleanly on
    /// truncated output.
    #[tokio::test]
    async fn stream_fails_when_the_last_chunk_ends_in_an_oversized_frame() {
        let mut last = sse(
            "content_block_delta",
            serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}),
        )
        .into_bytes();
        last.extend(b"data: ");
        last.extend(std::iter::repeat_n(
            b'x',
            aisix_gateway::sse::MAX_SSE_FRAME_BYTES,
        ));
        let items = collect_stream(vec![last]).await;
        assert!(
            matches!(items.last(), Some(Err(BridgeError::UpstreamDecode(_)))),
            "{:?}",
            items.iter().map(|i| i.is_ok()).collect::<Vec<_>>()
        );
    }

    /// A last frame the upstream never terminated is still read.
    #[tokio::test]
    async fn stream_reads_an_unterminated_last_frame() {
        let mut body = sse(
            "content_block_delta",
            serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}),
        );
        body.push_str(&format!(
            "event: message_delta\ndata: {}",
            serde_json::json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}})
        ));
        let items = collect_stream(vec![body.into_bytes()]).await;
        let chunks: Vec<ChatChunk> = items.into_iter().map(Result::unwrap).collect();
        assert_eq!(
            chunks.last().and_then(|c| c.finish_reason.clone()),
            Some(FinishReason::Stop)
        );
    }

    fn sample_model() -> Arc<Model> {
        Arc::new(
            serde_json::from_str(
                r#"{
                    "display_name": "my-claude",
                    "provider": "anthropic",
                    "model_name": "claude-sonnet-4-5",
                    "provider_key_id": "11111111-1111-1111-1111-111111111111"
                }"#,
            )
            .unwrap(),
        )
    }

    fn sample_provider_key(base: &str) -> Arc<ProviderKey> {
        let cfg = format!(
            r#"{{"display_name":"anthropic-prod","api_key":"sk-ant-test","api_base":"{base}"}}"#
        );
        Arc::new(serde_json::from_str(&cfg).unwrap())
    }

    fn sample_ctx(base: &str) -> BridgeContext {
        BridgeContext::new("req-1", sample_model(), sample_provider_key(base))
    }

    /// A ctx whose Model has `auto_prompt_caching` set to the given JSON
    /// (e.g. `{"enabled":true,"ttl":"1h"}` or `{"enabled":false}`).
    fn caching_ctx(base: &str, apc: serde_json::Value) -> BridgeContext {
        let model: Model = serde_json::from_value(serde_json::json!({
            "display_name": "my-claude",
            "provider": "anthropic",
            "model_name": "claude-sonnet-4-5",
            "provider_key_id": "11111111-1111-1111-1111-111111111111",
            "auto_prompt_caching": apc,
        }))
        .unwrap();
        BridgeContext::new("req-1", Arc::new(model), sample_provider_key(base))
    }

    /// Capture the single body the bridge POSTed to the mock upstream.
    async fn captured_body(server: &MockServer) -> serde_json::Value {
        let reqs = server.received_requests().await.unwrap();
        assert_eq!(reqs.len(), 1, "expected exactly one upstream request");
        serde_json::from_slice(&reqs[0].body).unwrap()
    }

    /// Mount a minimal non-streaming 200 so `chat` completes.
    async fn mount_ok_nonstream(server: &MockServer) {
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_x", "type": "message", "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .mount(server)
            .await;
    }

    #[tokio::test]
    async fn non_streaming_injects_breakpoints_when_enabled() {
        let server = MockServer::builder().start().await;
        mount_ok_nonstream(&server).await;
        let ctx = caching_ctx(
            &server.uri(),
            serde_json::json!({"enabled": true, "ttl": "1h"}),
        );
        // req() is system("you are helpful") + user("hi") — no markers.
        AnthropicBridge::new().chat(&req(), &ctx).await.unwrap();

        let body = captured_body(&server).await;
        assert_eq!(
            body["system"],
            serde_json::json!([
                {"type": "text", "text": "you are helpful",
                 "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            ])
        );
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(
            msgs.last().unwrap()["content"]
                .as_array()
                .unwrap()
                .last()
                .unwrap()["cache_control"],
            serde_json::json!({"type": "ephemeral", "ttl": "1h"})
        );
    }

    #[tokio::test]
    async fn non_streaming_does_not_inject_when_disabled() {
        // Field present but enabled:false must inject nothing — distinct
        // from the field-absent case sample_ctx covers.
        let server = MockServer::builder().start().await;
        mount_ok_nonstream(&server).await;
        let ctx = caching_ctx(&server.uri(), serde_json::json!({"enabled": false}));
        AnthropicBridge::new().chat(&req(), &ctx).await.unwrap();

        let body = captured_body(&server).await;
        // Plain-string system, no markers anywhere.
        assert_eq!(body["system"], serde_json::json!("you are helpful"));
        assert!(body["messages"][0]["content"][0]
            .get("cache_control")
            .is_none());
    }

    #[tokio::test]
    async fn streaming_injects_breakpoints_when_enabled() {
        // The streaming path must inject identically to the
        // non-streaming path (handler-families lockstep). Capture the
        // outbound body, not just the streamed chunks.
        let server = MockServer::builder().start().await;
        let sse = "\
event: message_start\n\
data: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"model\":\"claude-sonnet-4-5\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":1}}}\n\n\
event: message_stop\n\
data: {\"type\":\"message_stop\"}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;
        let ctx = caching_ctx(
            &server.uri(),
            serde_json::json!({"enabled": true, "ttl": "1h"}),
        );
        let mut stream = AnthropicBridge::new()
            .chat_stream(&req(), &ctx)
            .await
            .unwrap();
        while stream.next().await.is_some() {}

        let body = captured_body(&server).await;
        assert_eq!(
            body["system"][0]["cache_control"],
            serde_json::json!({"type": "ephemeral", "ttl": "1h"})
        );
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(
            msgs.last().unwrap()["content"]
                .as_array()
                .unwrap()
                .last()
                .unwrap()["cache_control"],
            serde_json::json!({"type": "ephemeral", "ttl": "1h"})
        );
    }

    fn req() -> ChatFormat {
        ChatFormat::new(
            "my-claude",
            vec![
                ChatMessage::system("you are helpful"),
                ChatMessage::user("hi"),
            ],
        )
    }

    #[tokio::test]
    async fn non_streaming_happy_path() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "sk-ant-test"))
            .and(header("anthropic-version", "2023-06-01"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_01",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "hello back"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 2, "output_tokens": 3}
            })))
            .mount(&server)
            .await;

        let bridge = AnthropicBridge::new();
        let ctx = sample_ctx(&server.uri());
        let resp = bridge.chat(&req(), &ctx).await.unwrap();

        assert_eq!(resp.id, "msg_01");
        assert_eq!(resp.message.role, Role::Assistant);
        assert_eq!(resp.message.content_str(), "hello back");
        assert_eq!(resp.finish_reason, FinishReason::Stop);
        assert_eq!(resp.usage.prompt_tokens, 2);
        assert_eq!(resp.usage.completion_tokens, 3);
        assert_eq!(resp.usage.total_tokens, 5);
    }

    #[tokio::test]
    async fn non_streaming_400_bad_request_surfaces_message() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_raw(
                r#"{"error":{"type":"invalid_request","message":"bad"}}"#.as_bytes(),
                "application/json",
            ))
            .mount(&server)
            .await;

        let bridge = AnthropicBridge::new();
        let ctx = sample_ctx(&server.uri());
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                status,
                message,
                parsed,
                ..
            } => {
                assert_eq!(status, 400);
                // After #322: bridge parses Anthropic envelope into a
                // structured view; `message` is now the upstream's
                // `error.message`, not the raw JSON body.
                assert_eq!(message, "bad");
                let parsed = parsed.expect("envelope parsed");
                assert_eq!(parsed.kind.as_deref(), Some("invalid_request"));
                assert_eq!(parsed.message.as_deref(), Some("bad"));
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    /// Issue #543 (audit MEDIUM): the shared `capture_upstream_error_http`
    /// no longer gates parsing on Content-Type, so the Anthropic bridge
    /// must ALSO surface the parsed envelope when the upstream labels a
    /// JSON error body with a non-`application/json` Content-Type. Guards
    /// the shared-fn change on the Anthropic side.
    #[tokio::test]
    async fn non_streaming_400_non_json_content_type_still_surfaces_message() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_raw(
                r#"{"error":{"type":"invalid_request","message":"bad"}}"#.as_bytes(),
                "text/plain",
            ))
            .mount(&server)
            .await;

        let bridge = AnthropicBridge::new();
        let ctx = sample_ctx(&server.uri());
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        match err {
            BridgeError::UpstreamStatus {
                status,
                message,
                parsed,
                ..
            } => {
                assert_eq!(status, 400);
                assert_eq!(message, "bad");
                let parsed = parsed.expect("envelope must parse regardless of Content-Type");
                assert_eq!(parsed.kind.as_deref(), Some("invalid_request"));
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[tokio::test]
    async fn non_streaming_decode_error_on_malformed_body() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not-json"))
            .mount(&server)
            .await;

        let bridge = AnthropicBridge::new();
        let ctx = sample_ctx(&server.uri());
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        assert!(matches!(err, BridgeError::UpstreamDecode(_)));
    }

    #[tokio::test]
    async fn deadline_elapses_to_timeout_error() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(5))
                    .set_body_json(serde_json::json!({
                        "id": "x",
                        "type": "message",
                        "role": "assistant",
                        "model": "x",
                        "content": []
                    })),
            )
            .mount(&server)
            .await;

        let bridge = AnthropicBridge::new();
        let ctx = sample_ctx(&server.uri()).with_deadline(Duration::from_millis(50));
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        assert!(matches!(err, BridgeError::Timeout { .. }));
    }

    #[tokio::test]
    async fn missing_api_key_is_a_credentials_error() {
        let mut pk: ProviderKey =
            serde_json::from_str(r#"{"display_name":"empty","api_key":"placeholder"}"#).unwrap();
        pk.api_key.clear();

        let bridge = AnthropicBridge::new();
        let ctx = BridgeContext::new("req-1", sample_model(), Arc::new(pk));
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        assert!(matches!(err, BridgeError::InvalidUpstreamCredentials(_)));
        assert_eq!(err.http_status(), 401);
        assert_eq!(err.error_type(), "authentication_error");
    }

    #[tokio::test]
    async fn secret_with_control_chars_is_credentials_error() {
        // A non-empty secret that can't be an x-api-key header value
        // (control bytes) is a customer-fixable credential problem —
        // a 401 authentication_error, not a 500 (#367 follow-up).
        let pk: ProviderKey =
            serde_json::from_str(r#"{"display_name":"bad","api_key":"sk-live\n-injected"}"#)
                .unwrap();
        let bridge = AnthropicBridge::new();
        let ctx = BridgeContext::new("req-1", sample_model(), Arc::new(pk));
        let err = bridge.chat(&req(), &ctx).await.unwrap_err();
        match &err {
            BridgeError::InvalidUpstreamCredentials(msg) => {
                assert!(msg.contains("invalid header characters"), "got {msg}");
            }
            other => panic!("expected InvalidUpstreamCredentials, got {other:?}"),
        }
        assert_eq!(err.http_status(), 401);
    }

    #[tokio::test]
    async fn tool_role_without_tool_call_id_is_rejected_as_a_request_error() {
        // Tool role IS supported (translates to Anthropic
        // `{role:"user", content:[{type:"tool_result", ...}]}`)
        // when paired with a tool_call_id. Without one, there's no
        // way to pair the result with its originating tool_use, so
        // the request is refused.
        let server = MockServer::builder().start().await;
        let bridge = AnthropicBridge::new();
        let ctx = sample_ctx(&server.uri());
        let req = ChatFormat::new(
            "my-claude",
            vec![ChatMessage {
                reasoning_blocks: Vec::new(),
                role: Role::Tool,
                content: Some("tool output".into()),
                content_blocks: None,
                name: None,
                tool_call_id: None,
                extra: serde_json::Map::new(),
            }],
        );
        let err = bridge.chat(&req, &ctx).await.unwrap_err();
        assert!(matches!(err, BridgeError::InvalidRequest(_)));
    }

    #[tokio::test]
    async fn streaming_happy_path_emits_text_deltas_then_finish() {
        let server = MockServer::builder().start().await;
        let sse = "\
event: message_start\n\
data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stream\",\"model\":\"claude-sonnet-4-5\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":1}}}\n\n\
event: content_block_start\n\
data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
event: content_block_delta\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hel\"}}\n\n\
event: content_block_delta\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}\n\n\
event: content_block_stop\n\
data: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\n\
data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n\
event: message_stop\n\
data: {\"type\":\"message_stop\"}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let bridge = AnthropicBridge::new();
        let ctx = sample_ctx(&server.uri());
        let mut stream = bridge.chat_stream(&req(), &ctx).await.unwrap();

        let mut chunks = Vec::new();
        while let Some(item) = stream.next().await {
            chunks.push(item.unwrap());
        }
        // Expect: two text deltas, then one message_delta finish chunk.
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].id, "msg_stream");
        assert_eq!(chunks[0].delta.content.as_deref(), Some("hel"));
        assert_eq!(chunks[1].delta.content.as_deref(), Some("lo"));
        assert_eq!(chunks[2].finish_reason, Some(FinishReason::Stop));
        assert_eq!(chunks[2].usage.as_ref().unwrap().completion_tokens, 5);
    }

    /// AISIX-Cloud#952: some relay backends omit usage from
    /// `message_start` and report input/cache counts only on the
    /// terminal `message_delta`. The bridge must harvest them there
    /// (pre-fix the final usage carried prompt_tokens=0).
    #[tokio::test]
    async fn streaming_harvests_input_tokens_from_message_delta() {
        let server = MockServer::builder().start().await;
        let sse = "\
event: message_start\n\
data: {\"type\":\"message_start\",\"message\":{\"id\":\"gen_952\",\"model\":\"claude-sonnet-4-5\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"stop_reason\":null}}\n\n\
event: content_block_delta\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n\
event: message_delta\n\
data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":37,\"cache_creation_input_tokens\":4,\"cache_read_input_tokens\":9,\"output_tokens\":5}}\n\n\
event: message_stop\n\
data: {\"type\":\"message_stop\"}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let bridge = AnthropicBridge::new();
        let ctx = sample_ctx(&server.uri());
        let mut stream = bridge.chat_stream(&req(), &ctx).await.unwrap();

        let mut chunks = Vec::new();
        while let Some(item) = stream.next().await {
            chunks.push(item.unwrap());
        }
        let usage = chunks
            .last()
            .and_then(|c| c.usage.as_ref())
            .expect("finish chunk must carry usage");
        assert_eq!(
            usage.prompt_tokens, 37,
            "input_tokens reported only on message_delta must be harvested (#952)",
        );
        assert_eq!(usage.completion_tokens, 5);
        assert_eq!(usage.cache_creation_tokens, 4);
        assert_eq!(usage.cache_read_tokens, 9);
    }

    #[tokio::test]
    async fn streaming_upstream_error_surfaces_before_stream_start() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(500).set_body_string("oops"))
            .mount(&server)
            .await;

        let bridge = AnthropicBridge::new();
        let ctx = sample_ctx(&server.uri());
        match bridge.chat_stream(&req(), &ctx).await {
            Ok(_) => panic!("expected upstream error"),
            Err(BridgeError::UpstreamStatus { status: 500, .. }) => {}
            Err(other) => panic!("unexpected: {other:?}"),
        }
    }

    /// AISIX-Cloud#1222 scenario 3: Anthropic reports mid-stream
    /// failures as an in-band `event: error` frame inside the 200
    /// stream. Pre-fix the frame deserialized into the `Other`
    /// catch-all and was silently swallowed — the truncated stream
    /// then looked like a clean completion.
    #[tokio::test]
    async fn streaming_in_band_error_event_surfaces_as_typed_error() {
        let server = MockServer::builder().start().await;
        let sse = "\
event: message_start\n\
data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stream\",\"model\":\"claude-sonnet-4-5\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":1}}}\n\n\
event: content_block_delta\n\
data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hel\"}}\n\n\
event: error\n\
data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&server)
            .await;

        let bridge = AnthropicBridge::new();
        let ctx = sample_ctx(&server.uri());
        let mut stream = bridge.chat_stream(&req(), &ctx).await.unwrap();

        let first = stream.next().await.expect("delta before the error");
        assert_eq!(first.unwrap().delta.content.as_deref(), Some("hel"));
        let err = stream
            .next()
            .await
            .expect("error event must surface, not be swallowed")
            .unwrap_err();
        match err {
            BridgeError::UpstreamInBand {
                status,
                message,
                parsed,
                wire,
            } => {
                // 529 is the documented HTTP status for overloaded_error.
                assert_eq!(status, Some(529));
                assert_eq!(message, "Overloaded");
                assert_eq!(
                    parsed.expect("view").kind.as_deref(),
                    Some("overloaded_error")
                );
                assert!(matches!(wire, aisix_gateway::UpstreamWire::Anthropic));
            }
            other => panic!("unexpected: {other:?}"),
        }
        assert!(stream.next().await.is_none(), "stream ends after the error");
    }

    #[test]
    fn resolve_base_honours_override() {
        // Default path: ProviderKey has no api_base → falls back to
        // ANTHROPIC_DEFAULT_BASE.
        let pk_default: ProviderKey =
            serde_json::from_str(r#"{"display_name":"x","api_key":"k"}"#).unwrap();
        let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk_default));
        assert!(!resolve_base(&ctx).unwrap().is_empty());

        // api_base override: trailing slash stripped.
        let pk_override: ProviderKey = serde_json::from_str(
            r#"{"display_name":"x","api_key":"k","api_base":"https://proxy.example.com/"}"#,
        )
        .unwrap();
        let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk_override));
        assert_eq!(resolve_base(&ctx).unwrap(), "https://proxy.example.com");
    }

    fn pk_with_base(api_base: &str) -> ProviderKey {
        let cfg = format!(r#"{{"display_name":"x","api_key":"k","api_base":"{api_base}"}}"#);
        serde_json::from_str(&cfg).unwrap()
    }

    /// All four Anthropic api_base forms a real operator might paste must
    /// collapse to the canonical bare host. The bridge appends
    /// `/v1/messages` itself at request time.
    #[test]
    fn anthropic_api_base_tolerance_bare_host_v1_and_full_messages_path() {
        let canonical = "https://api.anthropic.com";

        for form in [
            "https://api.anthropic.com",
            "https://api.anthropic.com/",
            "https://api.anthropic.com/v1",
            "https://api.anthropic.com/v1/",
            "https://api.anthropic.com/v1/messages",
            "https://api.anthropic.com/v1/messages/",
            "  https://api.anthropic.com  ",
        ] {
            let pk = pk_with_base(form);
            let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk));
            assert_eq!(
                resolve_base(&ctx).unwrap(),
                canonical,
                "form {form:?} should normalize to {canonical}",
            );
        }
    }

    #[test]
    fn positional_system_follows_the_endpoint_and_the_model_setting() {
        let req = ChatFormat::new(
            "alias",
            vec![
                aisix_gateway::ChatMessage::user("question"),
                aisix_gateway::ChatMessage::developer("reminder"),
            ],
        );
        let fetched = aisix_gateway::media_fetch::FetchedMedia::default();
        for (base, messages_base, setting, role) in [
            (None, None, None, "system"),
            (None, None, Some("preserve"), "system"),
            (None, None, Some("as_user"), "user"),
            (Some("https://compatible.example"), None, None, "user"),
            (
                Some("https://api.anthropic.com"),
                Some("https://compatible.example/v1"),
                None,
                "user",
            ),
            (
                Some("https://compatible.example"),
                Some("https://api.anthropic.com/v1/messages"),
                None,
                "system",
            ),
        ] {
            let mut pk = serde_json::json!({
                "display_name": "anthropic",
                "api_key": "sk-test",
                "provider": "anthropic",
                "api_base": base,
            });
            if let Some(base) = messages_base {
                pk["apis"] = serde_json::json!({"messages": {"base": base}});
            }
            let mut model = serde_json::json!({
                "display_name": "my-claude",
                "provider": "anthropic",
                "model_name": "claude-haiku-4-5",
                "provider_key_id": "11111111-1111-1111-1111-111111111111"
            });
            if let Some(setting) = setting {
                model["mid_conversation_system"] = setting.into();
            }
            let ctx = BridgeContext::new(
                "rid",
                Arc::new(serde_json::from_value(model).unwrap()),
                Arc::new(serde_json::from_value(pk).unwrap()),
            );
            let endpoint = messages_url(&ctx).unwrap();
            let (_, messages) = split_system_with(
                &req,
                is_anthropic_api(&endpoint),
                keeps_mid_system(&endpoint, &ctx.model),
                MediaUrls::Accepted,
                &fetched,
            )
            .unwrap();
            assert_eq!(
                messages.last().unwrap().role,
                role,
                "{endpoint:?}, {setting:?}"
            );
            assert_eq!(
                messages.last().unwrap().content.last().unwrap()["text"],
                "reminder"
            );
        }
    }

    /// Same normalization applies to a custom proxy host — operator pastes
    /// whichever form their proxy URL takes, all converge to the bare
    /// host the bridge can append `/v1/messages` to.
    #[test]
    fn anthropic_api_base_tolerance_custom_proxy_host() {
        let canonical = "https://proxy.example.com";

        for form in [
            "https://proxy.example.com",
            "https://proxy.example.com/v1",
            "https://proxy.example.com/v1/messages",
        ] {
            let pk = pk_with_base(form);
            let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk));
            assert_eq!(resolve_base(&ctx).unwrap(), canonical);
        }
    }

    /// Family-bridge safety: when `AnthropicBridge` serves a non-anthropic
    /// vendor with empty `api_base` it MUST refuse rather than fall back
    /// to `ANTHROPIC_DEFAULT_BASE` — that fallback would silently route
    /// the vendor's API key to `api.anthropic.com`. Mirror of the OpenAI
    /// guard in `crates/aisix-provider-openai/src/bridge.rs`.
    #[test]
    fn family_bridge_refuses_non_anthropic_vendor_with_empty_api_base() {
        for vendor in [
            "bedrock-anthropic",
            "vertex-anthropic",
            "BedrockAnthropic",
            " bedrock-anthropic ",
        ] {
            let pk: ProviderKey = serde_json::from_str(&format!(
                r#"{{"display_name":"x","api_key":"k","provider":"{vendor}","adapter":"anthropic"}}"#
            ))
            .unwrap();
            let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk));
            let err = resolve_base(&ctx).unwrap_err();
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

    /// Pure-anthropic PK without `api_base` falls back to
    /// `ANTHROPIC_DEFAULT_BASE` — the historical legacy behavior. The
    /// safety check above only fires for non-anthropic vendors.
    #[test]
    fn family_bridge_allows_anthropic_vendor_with_empty_api_base() {
        let pk: ProviderKey = serde_json::from_str(
            r#"{"display_name":"a","api_key":"sk-a","provider":"anthropic","adapter":"anthropic"}"#,
        )
        .unwrap();
        let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk));
        assert_eq!(resolve_base(&ctx).unwrap(), ANTHROPIC_DEFAULT_BASE);
    }

    /// Pre-Phase-A PK carries an empty `provider` string. The safety
    /// check must NOT fire here — those rows route via the compat
    /// shim in `crates/aisix-proxy/src/dispatch.rs::resolve_bridge`
    /// to the specialized "anthropic" bridge. The bridge itself must
    /// tolerate the legacy shape so the compat path doesn't 500.
    #[test]
    fn family_bridge_allows_legacy_empty_provider_with_empty_api_base() {
        let pk: ProviderKey =
            serde_json::from_str(r#"{"display_name":"x","api_key":"k"}"#).unwrap();
        let ctx = BridgeContext::new("rid", sample_model(), Arc::new(pk));
        assert_eq!(resolve_base(&ctx).unwrap(), ANTHROPIC_DEFAULT_BASE);
    }
}
