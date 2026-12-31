//! `POST /v1/chat/completions` handler.
//!
//! Flow:
//! 1. [`AuthenticatedKey`] extractor runs first — rejects unauthenticated
//!    requests with a 401 envelope.
//! 2. Parse [`ChatFormat`] from the JSON body.
//! 3. Resolve `req.model` against the snapshot's Model table → 404 if
//!    absent.
//! 4. Check the ApiKey's `allowed_models` whitelist → 403 if disallowed.
//! 5. Look up the matching `Bridge` on the Hub by `Model::provider()` →
//!    503 if no bridge registered.
//! 6. Rate-limit pre-commit; build [`BridgeContext`] and dispatch:
//!    - `stream == true`  → `chat_stream` + Sse response
//!    - otherwise          → `chat` + JSON response rendered as OpenAI
//! 7. On completion: record metrics + emit one structured access log
//!    line. Errors surface via [`ProxyError`] which carries the right
//!    status, error type, and (for rate-limits) Retry-After.

use aisix_cache::{semantic_prompt_text, Cache, CacheKey, SemanticCacheStore};
use aisix_core::models::CacheBackend;
use aisix_core::models::{CacheScope, SemanticCacheConfig};
use aisix_core::{AisixSnapshot, AppliedGuardrail};
use aisix_gateway::bridge::{ChatEvent, ChatEventStream};
use aisix_gateway::{BridgeError, ChatFormat, ChatResponse};
use aisix_guardrails::GuardrailVerdict;
use aisix_obs::{AccessLog, CapturedContent, LatencyLabels, UsageEvent, UsageLabels};
use axum::extract::State;
use axum::http::HeaderValue;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use futures::{Stream, StreamExt};
use std::borrow::Cow;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::attempt::RecordsStreamRefusal;
use crate::attempt::{attempt_error_message, routing_error_class, AttemptRecord, RoutingTelemetry};
use crate::auth::AuthenticatedKey;
use crate::chunk_window::{capture_held, push_captured, window_tool_scan, ChoiceTexts};
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::gemini::{self, Wire};
use crate::json::Unread;
use crate::request_body::{self, RequestBody};
use crate::routing::{is_retryable, RoutingRequest};
use crate::state::ProxyState;
use crate::stream_tail::StreamTail;
use crate::token_estimate::PromptInput;
use crate::usage_attr::CapturedRequest;

/// Header set on every non-streaming response indicating whether the
/// response came from the cache (`hit`), the upstream (`miss`), or the
/// upstream because the caller sent `Cache-Control: no-cache` (`bypass`).
pub const CACHE_HEADER: &str = "x-aisix-cache";

/// On a cache hit, which matching layer served it: `exact` or
/// `semantic`. Absent on miss/bypass.
pub const CACHE_LAYER_HEADER: &str = "x-aisix-cache-layer";

/// On a semantic cache hit, the cosine similarity between the request
/// and the stored entry (4 decimal places). Absent otherwise.
pub const CACHE_SIMILARITY_HEADER: &str = "x-aisix-cache-similarity";

/// The provider, credential and bridge that serve `model`.
fn resolve_target<'m, 'b>(
    state: &ProxyState,
    snapshot: &AisixSnapshot,
    model: &'m aisix_core::Model,
    native_body: Option<&'b serde_json::Value>,
) -> Result<
    (
        &'m str,
        Arc<aisix_core::ResourceEntry<aisix_core::ProviderKey>>,
        ChatTarget<'b>,
    ),
    BridgeError,
> {
    let provider = crate::dispatch::require_provider(model)
        .map_err(|_| BridgeError::Config("model has no provider".into()))?;
    let pk = crate::dispatch::resolve_provider_key(snapshot, model).map_err(|e| match e {
        ProxyError::Bridge(e) => e,
        _ => BridgeError::Config("model references unknown provider_key_id".into()),
    })?;
    // Two-tier dispatch: specialized vendor (ProviderKey.provider) first,
    // then adapter family (ProviderKey.adapter).
    let target = ChatTarget::resolve(state, model, &pk.value, native_body).ok_or_else(|| {
        BridgeError::Config(format!(
            "no bridge registered for provider_key provider={:?} adapter={:?}",
            pk.value.provider, pk.value.adapter
        ))
    })?;
    Ok((provider, pk, target))
}

/// A target its own configuration keeps from being called is a failed
/// attempt like any other, so the row and the log say why it never serves.
fn record_unusable_target(
    state: &ProxyState,
    routing: &mut RoutingTelemetry,
    request_id: &str,
    attempt: &crate::routing::AttemptModel,
    is_routing_request: bool,
    fallback_statuses: &[u16],
    err: &BridgeError,
) {
    let name = attempt.model.display_name.as_str();
    let target = crate::attempt::AttemptTarget {
        display_name: name,
        target_model: if is_routing_request { name } else { "" },
        model_id: &attempt.id,
    };
    let (index, kind) = routing.begin_attempt(&state.runtime_status, target);
    routing.record(
        state,
        AttemptRecord {
            index,
            kind,
            target_model: target.target_model.to_owned(),
            target_model_id: attempt.id.clone(),
            provider_key_id: attempt.model.provider_key_id.clone().unwrap_or_default(),
            status: err.http_status(),
            success: false,
            error_class: routing_error_class(err).to_string(),
            error_message: attempt_error_message(err),
            latency_ms: 0,
            dispatched: false,
            request_error: false,
        },
    );
    crate::routing::log_attempt_failure(request_id, name, 1, err, true, fallback_statuses);
}

struct DispatchFailure {
    model_id: Option<String>,
    charge: Option<UpstreamCharge>,
    err: ProxyError,
    routing: RoutingTelemetry,
}

impl DispatchFailure {
    fn new(model_id: Option<String>, charge: Option<UpstreamCharge>, err: ProxyError) -> Self {
        Self {
            model_id,
            charge,
            err,
            routing: RoutingTelemetry::default(),
        }
    }

    fn with_routing(mut self, routing: RoutingTelemetry) -> Self {
        self.routing = routing;
        self
    }
}

// Per-attempt cooldown decision lives in `crate::cooldown` so every
// dispatch path (chat, messages, responses, audio, rerank) shares the
// same logic. See cooldown.rs for the audit context (#264 H-1).
use crate::answer_finish::{complete_chunks, complete_frames, AnswerFinish};
use crate::cooldown::decide_cooldown;

pub(crate) enum ChatTarget<'a> {
    Bridge(Arc<dyn aisix_gateway::Bridge>),
    /// The Gemini ingress body, forwarded natively: to the key's Gemini API
    /// when `platform` is `None`, else to that bridge's own Gemini routes.
    Gemini {
        raw: &'a serde_json::Value,
        platform: Option<Arc<dyn aisix_gateway::Bridge>>,
    },
}

impl<'a> ChatTarget<'a> {
    pub(crate) fn resolve(
        state: &ProxyState,
        model: &aisix_core::Model,
        key: &aisix_core::ProviderKey,
        gemini_body: Option<&'a serde_json::Value>,
    ) -> Option<Self> {
        if let Some(raw) = gemini_body.filter(|_| {
            crate::dispatch::serves_natively_with(model, Some(key), aisix_core::ApiSurface::Gemini)
        }) {
            return Some(Self::Gemini {
                raw,
                platform: None,
            });
        }
        let bridge = crate::dispatch::resolve_chat_bridge(&state.hub, key)?;
        if let Some(raw) = gemini_body {
            if model
                .upstream_model()
                .is_some_and(|m| bridge.serves_gemini_generate_content(m))
            {
                return Some(Self::Gemini {
                    raw,
                    platform: Some(bridge),
                });
            }
            if !matches!(bridge.wire_protocol(), "openai" | "azure-openai") {
                return None;
            }
        }
        Some(Self::Bridge(bridge))
    }

    fn wire(&self, client: &ClientContext) -> Wire {
        Wire::for_target(client, matches!(self, Self::Gemini { .. }))
    }

    /// The response, and for a native target the body as the upstream
    /// sent it.
    async fn chat(
        &self,
        req: &mut RequestBody<ChatFormat>,
        ctx: &aisix_gateway::BridgeContext,
    ) -> Result<(ChatResponse, Option<Vec<u8>>), BridgeError> {
        match self {
            Self::Gemini { raw, platform } => Box::pin(gemini::native::chat(
                ctx,
                &gemini::with_model_effort(raw, &ctx.model),
                platform.as_deref(),
            ))
            .await
            .map(|(resp, raw)| (resp, Some(raw))),
            Self::Bridge(_) if !req.has_messages() => Err(BridgeError::InvalidRequest(
                "contents has no messages representable in Chat Completions".into(),
            )),
            Self::Bridge(bridge) => match as_sent(bridge.as_ref(), req, ctx) {
                Some((bridge, body)) => bridge.send(body, ctx).await,
                None => {
                    let req = upstream_chat_request(req.value_mut(), ctx);
                    bridge.chat_cow(req, ctx).await
                }
            }
            .map(|resp| (resp, None)),
        }
    }

    async fn chat_stream(
        &self,
        req: &mut RequestBody<ChatFormat>,
        ctx: &aisix_gateway::BridgeContext,
        relay_created: Option<i64>,
    ) -> Result<Upstream, BridgeError> {
        match self {
            Self::Gemini { raw, platform } => Box::pin(gemini::native::frames(
                ctx,
                &gemini::with_model_effort(raw, &ctx.model),
                platform.as_deref(),
            ))
            .await
            .map(Upstream::Native),
            Self::Bridge(_) if !req.has_messages() => Err(BridgeError::InvalidRequest(
                "contents has no messages representable in Chat Completions".into(),
            )),
            Self::Bridge(bridge) => match as_sent(bridge.as_ref(), req, ctx) {
                Some((bridge, body)) => match relay_created {
                    Some(created) => bridge.relay_stream(body, ctx, req.model(), created).await,
                    None => bridge
                        .send_stream(body, ctx)
                        .await
                        .map(ChatEvent::from_chunks),
                },
                None => {
                    let req = upstream_chat_request(req.value_mut(), ctx);
                    bridge
                        .chat_stream_cow(req, ctx)
                        .await
                        .map(ChatEvent::from_chunks)
                }
            }
            .map(Upstream::Chunks),
        }
    }
}

/// The client's own bytes for the attempt, when nobody has read the request
/// and `bridge` can send them.
fn as_sent<'a>(
    bridge: &'a dyn aisix_gateway::Bridge,
    req: &RequestBody<ChatFormat>,
    ctx: &aisix_gateway::BridgeContext,
) -> Option<(&'a dyn aisix_gateway::ChatText, axum::body::Bytes)> {
    let sent = req.unparsed()?;
    let (bridge, needs) = request_body::forwards_chat(bridge, &ctx.model, &ctx.provider_key)?;
    let body = sent.chat_for(ctx.model.upstream_model()?, needs)?;
    ctx.note_chat_audio_format(sent.field("audio"));
    Some((bridge, body))
}

/// A streaming attempt's upstream: normalised chunks the relay renders for
/// its wire, or a native Gemini stream's own frames, relayed as sent.
enum Upstream {
    Chunks(ChatEventStream),
    Native(gemini::native::FrameStream),
}

impl Upstream {
    fn with_read_timeout(self, per_chunk: Option<Duration>) -> Self {
        match self {
            Self::Chunks(s) => Self::Chunks(crate::stream_timeout::with_read_timeout(s, per_chunk)),
            Self::Native(s) => Self::Native(crate::stream_timeout::with_read_timeout(s, per_chunk)),
        }
    }

    /// See [`crate::stream_timeout::feed_first_chunk_latency`].
    fn feed_first_chunk_latency(
        self,
        state: &ProxyState,
        model_id: &str,
        attempt_started: Instant,
    ) -> Self {
        use crate::stream_timeout::feed_first_chunk_latency;
        let status = &state.runtime_status;
        match self {
            Self::Chunks(s) => Self::Chunks(feed_first_chunk_latency(
                s,
                status,
                model_id,
                attempt_started,
                |_| true,
            )),
            Self::Native(s) => Self::Native(feed_first_chunk_latency(
                s,
                status,
                model_id,
                attempt_started,
                |frame| !frame.chunks.is_empty(),
            )),
        }
    }

    /// Wait for the first chunk (a native stream's first frame with data),
    /// so a failure there fails over before the response is committed.
    /// What was read goes back in front of the rest.
    async fn peek(self) -> Result<Self, BridgeError> {
        match self {
            Self::Chunks(mut up) => match up.next().await {
                Some(Ok(chunk)) => Ok(Self::Chunks(Box::pin(
                    futures::stream::once(std::future::ready(Ok(chunk))).chain(up),
                ))),
                Some(Err(e)) => Err(e),
                None => Err(BridgeError::StreamAborted),
            },
            Self::Native(mut up) => {
                let mut read = Vec::new();
                loop {
                    match up.next().await {
                        Some(Ok(frame)) if frame.error.is_some() => {
                            return Err(frame.error.expect("checked"));
                        }
                        Some(Ok(frame)) => {
                            let data = !frame.chunks.is_empty();
                            read.push(Ok(frame));
                            if data {
                                break;
                            }
                        }
                        Some(Err(e)) => return Err(e),
                        None => return Err(BridgeError::StreamAborted),
                    }
                }
                Ok(Self::Native(Box::pin(
                    futures::stream::iter(read).chain(up),
                )))
            }
        }
    }
}

/// `req` as one attempt sends it to a bridge: tagged thought signatures
/// resolved for the attempt's provider key, then the model's effort mapping.
pub(crate) fn upstream_chat_request<'a>(
    req: &'a ChatFormat,
    ctx: &aisix_gateway::BridgeContext,
) -> std::borrow::Cow<'a, ChatFormat> {
    use std::borrow::Cow;
    match aisix_gateway::tool_calls::chat_with_tagged_thought_signatures_resolved(
        Cow::Borrowed(req),
        &ctx.provider_key_id,
    ) {
        Cow::Borrowed(req) => crate::effort_mapping::chat_request(req, &ctx.model),
        Cow::Owned(resolved) => match crate::effort_mapping::chat_request(&resolved, &ctx.model) {
            Cow::Owned(mapped) => Cow::Owned(mapped),
            Cow::Borrowed(_) => Cow::Owned(resolved),
        },
    }
}

pub async fn chat_completions(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    // Issue #324: catch the JSON-extractor rejection here so we can
    // map it to OpenAI's documented 400 invalid_request_error wire
    // shape. Axum's `Json<T>` extractor returns 422 on JsonDataError
    // (valid-JSON-but-missing-required-field, e.g. no `model`),
    // which diverges from OpenAI — every SDK that branches on 400
    // vs 422 sees different semantics here than it does talking to
    // api.openai.com. Same discriminate-then-map pattern as
    // messages.rs (#336) which already handles this for /v1/messages.
    body: Result<Unread<ChatFormat>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let started = crate::attribution::request_started();
    let method = "POST";
    let path = "/v1/chat/completions";
    let body = body.and_then(|body| {
        RequestBody::read(body, request_body::CHAT_CONTENT, |bytes| {
            request_body::may_forward_chat(&state, &auth, bytes)
        })
    });
    let req = match body {
        Ok(req) => req,
        // Classify the body-extractor failure (malformed JSON vs 413 cap
        // vs transport read error) via the shared helper, then answer
        // through `reject` so the rejection lands in the access log and
        // the request metrics like every other terminal path here.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                method,
                path,
                &client.request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::OpenAi,
                crate::error::proxy_error_from_json_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };
    serve(&state, &auth, &client, req, None, started).await
}

pub(crate) async fn serve(
    state: &ProxyState,
    auth: &AuthenticatedKey,
    client: &ClientContext,
    mut req: RequestBody<ChatFormat>,
    native_body: Option<serde_json::Value>,
    started: Instant,
) -> Response {
    let method = "POST";
    let path = client.endpoint;
    let request_id = client.request_id.clone();
    let api_key_id = auth.entry.id.clone();
    let model_name = req.model().to_owned();
    crate::span_facts::note_request(client, req.is_streaming(), || Some(req.params()));

    // Filled by `dispatch` once the per-request guardrail chain resolves;
    // read below to attach `applied_guardrails` to the telemetry event on
    // both the success and failure (guardrail-block) paths (#379).
    let mut applied_guardrails: Vec<AppliedGuardrail> = Vec::new();
    // Filled by `dispatch` with per-detector PII mask counts (#932), same
    // dual-path lifecycle as `applied_guardrails`.
    let mut redaction_counts = crate::redact::RedactionCounts::new();
    // Filled by `dispatch` with monitor-mode guardrail observations
    // (AISIX-Cloud#562), same dual-path lifecycle as `applied_guardrails`.
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    // Filled by `dispatch` with the request's ENFORCE-mode audit handle
    // (AISIX-Cloud#1330 / #1024), same dual-path lifecycle again — the
    // guardrail-block path is exactly where a `blocked` hit is recorded.
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // One snapshot for the whole request (#941). Dispatch, the quota gate,
    // the terminal metric emits and the usage events all read this handle
    // instead of loading their own, so a request sees ONE config generation
    // rather than one per emit.
    let snapshot = state.load_dispatch_snapshot();
    let outcome = dispatch(
        state,
        &snapshot,
        auth,
        &mut req,
        native_body,
        &request_id,
        started,
        client,
        &mut applied_guardrails,
        &mut redaction_counts,
        &mut monitor_hits,
        &mut audit,
    )
    .await;

    match outcome {
        Ok(mut success) => {
            let status = 200;
            let elapsed = started.elapsed();
            // One ProviderKey lookup for both terminal metric emits and the
            // winner's usage event below (#941).
            let target_id = success
                .routing
                .winner()
                .map_or(success.model_id.as_str(), |winner| {
                    winner.target_model_id.as_str()
                });
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id)
                .for_attempt(target_id);
            // `telemetry_handled_by_stream` alone is NOT "the response is a
            // stream": the BUFFERED ensemble path sets it too, to mean "the
            // sub-call emits already covered this request". That one has no
            // later emitter to write a parked line, so the conjunction is
            // what keeps its line from disappearing.
            let streamed = req.is_streaming() && success.telemetry_handled_by_stream;
            let deferred_metrics = record_success(
                path,
                state,
                &pk,
                auth,
                &success.provider,
                &model_name,
                client.client_type(),
                req.is_streaming(),
                success.routing.fallback_count() > 0,
                status,
                &success,
                elapsed,
                streamed.then_some(started),
            );
            if let Some(deferred_metrics) = deferred_metrics {
                // A streamed response has no outcome yet: the head exists, nothing
                // has been delivered, and whether the caller reads it to the end
                // or walks away is minutes from being known. Park the line and
                // let whichever terminal emitter ends the request write it, with
                // that emitter's status, tokens and message (AISIX-Cloud#1571).
                crate::attribution::defer_access_log(
                    crate::attribution::PendingAccessLog::new(
                        method,
                        path,
                        &request_id,
                        &api_key_id,
                        started,
                    )
                    .with_model(&success.provider, &model_name)
                    .with_routing(&success.routing),
                    deferred_metrics,
                );
            } else {
                emit_access_log(
                    method,
                    path,
                    status,
                    elapsed,
                    Some(success.provider.as_str()),
                    Some(&model_name),
                    Some(&api_key_id),
                    success.prompt_tokens,
                    success.completion_tokens,
                    success.total_tokens,
                    &request_id,
                    Some(success.provider_request_id.as_str()),
                    &success.routing,
                    None,
                    Some(aisix_obs::CacheAccessLog {
                        status: success.cache_status.as_str(),
                        hit_layer: success.cache_hit_layer.map(|l| l.as_str()),
                    }),
                );
            }
            // Per #655: emit a zero-token event for each failed attempt
            // that preceded the winner (non-streaming fallover). No-op for
            // direct-model success, cache hits, and the single-attempt
            // streaming path.
            emit_failed_attempts(
                state,
                &snapshot,
                &request_id,
                &model_name,
                &api_key_id,
                client,
                &applied_guardrails,
                &success.routing.attempts,
                // The winner's success event carries the terminal trace spans.
                /* terminal_last */
                false,
                &audit,
                true,
            );
            // The streaming path wires the WINNER's telemetry into the SSE
            // stream's on_complete callback (it has to wait for the
            // terminal chunk to read the upstream's `usage` block). Calling
            // `emit_usage_event` here for streaming would double-emit — once
            // with all-zero tokens at handler return, then again with the
            // real values at stream end.
            if !success.telemetry_handled_by_stream {
                // Winning-attempt metadata (#655). Direct models / cache
                // hits have no recorded attempt → defaults (index 0,
                // "initial", empty target). `latency_ms` is scoped to the
                // winning attempt itself; the access log above carries the
                // user-perceived total.
                let winner = success.routing.winner();
                let winner_latency = winner
                    .map(|w| Duration::from_millis(u64::from(w.latency_ms)))
                    .unwrap_or(elapsed);
                // AISIX-Cloud#790: the event's model_id is the winning
                // TARGET's id so pricing resolves against it. With no
                // winner it is `Success::model_id`: a cache hit's
                // dispatchable id (empty for a group), an ensemble's own.
                let event_model_id = winner
                    .map(|w| w.target_model_id.as_str())
                    .unwrap_or(&success.model_id);
                emit_usage_event(
                    state,
                    &snapshot,
                    &pk,
                    &request_id,
                    event_model_id,
                    &model_name,
                    &api_key_id,
                    status,
                    winner_latency,
                    success.prompt_tokens.unwrap_or(0) as u32,
                    success.completion_tokens.unwrap_or(0) as u32,
                    UsageExtras {
                        cached_prompt_tokens: success.cached_prompt_tokens,
                        cache_write_tokens: success.cache_write_tokens,
                        modality: success.modality,
                        cache_creation_ttl: success.cache_creation_ttl,
                        reasoning_tokens: success.reasoning_tokens,
                        upstream_total_tokens: success.upstream_total_tokens,
                        reasoning_folded_into_completion: success.reasoning_folded_into_completion,
                        cache_creation_tokens: success.cache_creation_tokens,
                        cache_read_tokens: success.cache_read_tokens,
                        usage_estimated: success.usage_estimated,
                        estimated_counts: success.estimated_counts,
                        provider_request_id: success.provider_request_id.clone(),
                        provider_model_version: success.provider_model_version.clone(),
                        service_tier: success.service_tier.clone(),
                        finish_reason: success.finish_reason.clone(),
                        bypass_reason: success.bypass_reason.clone().unwrap_or_default(),
                        cache_status: success.cache_status.as_str().to_string(),
                        cache_hit_layer: success
                            .cache_hit_layer
                            .map(|l| l.as_str().to_string())
                            .unwrap_or_default(),
                        cache_similarity: success.cache_similarity,
                        cache_hit_saved_input_tokens: success.cache_hit_saved_input_tokens,
                        cache_hit_saved_output_tokens: success.cache_hit_saved_output_tokens,
                        // Non-streaming: nothing was streamed, so there is no
                        // upstream TTFT; the caller waited for the whole
                        // response, which is the request clock.
                        upstream_ttft_ms: 0,
                        downstream_latency_ms: crate::attempt::measured_ms(elapsed),
                        attempt_index: winner.map(|w| w.index).unwrap_or(0),
                        attempt_kind: winner.map(|w| w.kind).unwrap_or("initial").to_string(),
                        attempt_model: winner.map(|w| w.target_model.clone()).unwrap_or_default(),
                        error_class: String::new(),
                        error_message: String::new(),
                        applied_guardrails: applied_guardrails.clone(),
                        redacted_entity_counts: redaction_counts.clone(),
                        guardrail_monitor_hits: monitor_hits.clone(),
                    },
                    /* guardrail_blocked */ false,
                    client,
                    success.captured_content.take(),
                    /* terminal */ true,
                    // A cache hit records no attempt AND contacted no
                    // upstream; any other no-attempt success did.
                    /* dispatched */
                    winner.is_some() || success.cache_hit_layer.is_none(),
                    &audit,
                );
            }
            // Inject x-ratelimit-* headers so OpenAI SDK clients see the
            // current window state. We peek *after* the commit so
            // remaining-requests reflects the post-dispatch tally.
            let rl_limits = auth.key().rate_limit.clone().unwrap_or_default();
            if let Some(rl_status) = state.limiter.peek(&api_key_id, &rl_limits).await {
                crate::render::inject_ratelimit_headers(&mut success.response, &rl_status);
                // `model_name` is the caller's raw string; it must be
                // collapsed to the configured set before it becomes a
                // Prometheus label, exactly as the failure path below
                // does (#451, and the `Upstream::model` contract in
                // `request_metrics`). This family was the one that got
                // it wrong: a wildcard alias serves unboundedly many
                // concrete names off one row, so the raw value let a
                // caller mint a series per request.
                state.metrics.set_rate_limit_remaining(
                    &api_key_id,
                    auth.api_key_name()
                        .unwrap_or(crate::request_metrics::UNKNOWN),
                    &crate::usage_attr::metric_model_label(&snapshot, &model_name),
                    rl_status.rpm_remaining(),
                    rl_status.tpm_remaining(),
                );
            }
            // Correlation / routing headers — debug-only, behind
            // `proxy.expose_debug_headers` (AISIX-Cloud#1917).
            if state.expose_debug_headers {
                crate::dispatch_plan::insert_debug_headers(
                    success.response.headers_mut(),
                    &request_id,
                    success.served_by_target.as_deref(),
                    success.served_by_route.as_deref(),
                );
            }
            success.response
        }
        Err(failure) => {
            let DispatchFailure {
                model_id: resolved_model_id,
                charge,
                err,
                routing,
            } = failure;
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            // #911 [27]: bound the `model` metric label to the configured set.
            // A pre-resolution failure (model-not-found) carries an arbitrary
            // caller-supplied `model_name` that must never become a Prometheus
            // label (unbounded cardinality). The raw name still flows to the
            // per-request access log + usage events below (bounded by request
            // volume, not label cardinality).
            let metric_model = crate::usage_attr::metric_model_label(&snapshot, &model_name);
            // Access log: surface the upstream-billed counts when the
            // error fired AFTER the upstream call (output-content-filter
            // block). Pre-upstream errors (input filter, budget,
            // model-not-found) carry no charge — log None there so the
            // line reflects "request never reached the model".
            let (al_prompt, al_completion, al_total) = match charge.as_ref() {
                Some(c) => (
                    Some(u64::from(c.prompt_tokens)),
                    Some(u64::from(c.completion_tokens)),
                    Some(c.total_tokens),
                ),
                None => (None, None, None),
            };
            // Routing telemetry lives on the charge for an output-blocked
            // request (the upstream succeeded, then the output guardrail
            // blocked it); otherwise on the failure itself.
            let routing = charge
                .as_ref()
                .map(|c| c.routing.clone())
                .filter(|r| !r.attempts.is_empty())
                .unwrap_or(routing);
            // #890 req-2: record the FAILED request on the same rich request
            // metrics successes use, so a success rate is computable
            // (numerator outcome="success" over a denominator that includes
            // failures — previously these series were success-path-only).
            // AISIX-Cloud#1325: name the target the request died on. This
            // branch used to emit `Upstream::default()`, so a 502 from a
            // real provider landed on `provider="unknown"` while the same
            // key's successes landed on the real one.
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            let upstream = last_target.upstream(
                metric_model.as_ref(),
                req.is_streaming(),
                routing.fallback_count() > 0,
            );
            let caller = crate::request_metrics::Caller::new(auth);
            crate::request_metrics::record(
                state,
                path,
                caller,
                upstream,
                status,
                crate::attempt::error_source(&err),
                elapsed,
            );
            // The upstream billed the answer the output guardrail refused.
            if let Some(c) = charge.as_ref() {
                crate::request_metrics::record_usage(
                    state,
                    path,
                    caller,
                    upstream,
                    crate::request_metrics::Tokens {
                        input: c.prompt_tokens,
                        output: c.completion_tokens,
                        total: c.total_tokens.min(u64::from(u32::MAX)) as u32,
                        cached: c.cached_prompt_tokens,
                        cache_read: c.cache_read_tokens,
                        cache_creation: c.cache_creation_tokens,
                        client_type: client.client_type(),
                    },
                );
            }
            emit_access_log(
                method,
                path,
                status,
                elapsed,
                Some(last_target.provider()).filter(|p| *p != crate::request_metrics::UNKNOWN),
                Some(&model_name),
                Some(&api_key_id),
                al_prompt,
                al_completion,
                al_total,
                &request_id,
                None,
                &routing,
                Some(&err),
                // An answered-then-blocked request carries the gate's
                // verdict. For the rest `emit_access_log` falls back to the
                // request's attribution cell, which is how a stored body the
                // output guardrail refused still says the cache is what
                // answered it.
                charge.as_ref().map(|c| aisix_obs::CacheAccessLog {
                    status: c.cache_status.as_str(),
                    hit_layer: None,
                }),
            );
            // `resolved_model_id` is populated by `dispatch` once
            // `req.model` resolves against the snapshot: a direct model's
            // own id, so a guardrail / budget / rate-limit / bridge error
            // after that point still records the model that would have
            // served; empty for a routing / semantic group that failed
            // before selecting a target (its own id prices nothing); an
            // ensemble's id once its members ran. ContentFiltered
            // (guardrail) sets `guardrail_blocked` for the Blocked tab —
            // through the shared predicate every handler now reads, so the
            // family cannot answer this question two different ways
            // (AISIX-Cloud#1428).
            let guardrail_blocked = err.is_guardrail_block();
            let model_id_str = resolved_model_id.as_deref().unwrap_or("");
            // Every failure row of this request reports the (post-mask)
            // request body and, without an upstream answer, this error body
            // (AISIX-Cloud#1013, #1921).
            crate::usage_attr::note_failure_request(&snapshot, || {
                captured_request_json(req.value())
            });
            let gemini_response = if matches!(path, gemini::ENDPOINT | gemini::STREAM_ENDPOINT) {
                Some(err.gemini_response())
            } else {
                crate::usage_attr::note_client_error(&snapshot, &err);
                None
            };
            // Per #655: emit one zero-token event for each FAILED attempt.
            // `applied_guardrails` (resolved by `dispatch`) is recorded on
            // every attempt so an input-blocked / failed request still
            // reports which guardrails governed it.
            emit_failed_attempts(
                state,
                &snapshot,
                &request_id,
                &model_name,
                &api_key_id,
                client,
                &applied_guardrails,
                &routing.attempts,
                // All-failed (no charge): the last failed attempt is the
                // request's terminal emission. With a charge, the
                // billed-then-blocked event below is terminal instead.
                /* terminal_last */
                charge.is_none(),
                &audit,
                true,
            );
            // Terminal event:
            //  - output-blocked (charge present): the WINNING attempt was
            //    billed by the upstream then blocked — emit it with the
            //    charge tokens + guardrail_blocked + winner metadata.
            //  - all-targets-failed (charge None, attempts present): every
            //    attempt was already emitted above — nothing more.
            //  - pre-dispatch error (charge None, no attempts): emit a
            //    single terminal event (attempt 0, "initial").
            match charge {
                Some(c) => {
                    let winner = routing.winner();
                    // AISIX-Cloud#790: the billed-then-blocked event is the
                    // winning attempt's — carry its TARGET id.
                    let event_model_id = winner
                        .map(|w| w.target_model_id.as_str())
                        .unwrap_or(model_id_str);
                    // ...and its own latency, for the same reason the success
                    // path uses `winner_latency`: the preceding failed attempts
                    // already emitted theirs.
                    let winner_latency = winner
                        .map(|w| Duration::from_millis(u64::from(w.latency_ms)))
                        .unwrap_or(elapsed);
                    let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &c.provider_key_id);
                    emit_usage_event(
                        state,
                        &snapshot,
                        &pk,
                        &request_id,
                        event_model_id,
                        &model_name,
                        &api_key_id,
                        status,
                        winner_latency,
                        c.prompt_tokens,
                        c.completion_tokens,
                        UsageExtras {
                            cached_prompt_tokens: c.cached_prompt_tokens,
                            cache_write_tokens: c.cache_write_tokens,
                            modality: c.modality,
                            cache_creation_ttl: c.cache_creation_ttl,
                            reasoning_tokens: c.reasoning_tokens,
                            upstream_total_tokens: c.upstream_total_tokens,
                            reasoning_folded_into_completion: c.reasoning_folded_into_completion,
                            cache_creation_tokens: c.cache_creation_tokens,
                            cache_read_tokens: c.cache_read_tokens,
                            usage_estimated: c.usage_estimated,
                            estimated_counts: c.estimated_counts,
                            provider_request_id: c.provider_request_id,
                            provider_model_version: c.provider_model_version,
                            service_tier: c.service_tier,
                            finish_reason: c.finish_reason,
                            bypass_reason: c.bypass_reason,
                            cache_status: c.cache_status.as_str().to_string(),
                            // Output-blocked responses were upstream-served,
                            // never cache hits — no layer / similarity.
                            cache_hit_layer: String::new(),
                            cache_similarity: None,
                            cache_hit_saved_input_tokens: 0,
                            cache_hit_saved_output_tokens: 0,
                            upstream_ttft_ms: 0,
                            downstream_latency_ms: crate::attempt::measured_ms(elapsed),
                            attempt_index: winner.map(|w| w.index).unwrap_or(0),
                            attempt_kind: winner.map(|w| w.kind).unwrap_or("initial").to_string(),
                            attempt_model: winner
                                .map(|w| w.target_model.clone())
                                .unwrap_or_default(),
                            // The output guardrail's refusal is what ended
                            // the request, so it names itself like an input
                            // refusal does.
                            error_class: crate::attempt::error_class(&err).to_string(),
                            error_message: crate::attempt::gateway_error_message(&err),
                            // The chain governed the request even though it
                            // ultimately blocked on the output filter.
                            applied_guardrails: applied_guardrails.clone(),
                            // Input-side masking happened before the output
                            // block — the audit trail keeps it.
                            redacted_entity_counts: redaction_counts.clone(),
                            guardrail_monitor_hits: monitor_hits.clone(),
                        },
                        guardrail_blocked,
                        client,
                        None,
                        /* terminal */ true,
                        // Billed-then-blocked: the upstream answered.
                        /* dispatched */
                        true,
                        &audit,
                    );
                }
                None if routing.attempts.is_empty() => {
                    let terminal_index = crate::attribution::next_attempt_index();
                    emit_usage_event(
                        state,
                        &snapshot,
                        &crate::usage_attr::ResolvedPk::unresolved(),
                        &request_id,
                        model_id_str,
                        &model_name,
                        &api_key_id,
                        status,
                        elapsed,
                        /* prompt_tokens */ 0,
                        /* completion_tokens */ 0,
                        UsageExtras {
                            // An ensemble's failure exits have already
                            // emitted their panel (and judge) rows, which
                            // record no routing attempt; this row follows
                            // them, and like every other synthesized row
                            // that follows attempt rows it names no kind.
                            attempt_index: terminal_index,
                            attempt_kind: if terminal_index == 0 { "initial" } else { "" }
                                .to_string(),
                            // Bounded ProxyError class so the dashboard can
                            // show why the request never reached an upstream.
                            error_class: crate::attempt::error_class(&err).to_string(),
                            error_message: crate::attempt::gateway_error_message(&err),
                            // Input-blocked / pre-upstream errors still record
                            // the resolved guardrail chain (empty if it failed
                            // before resolution).
                            applied_guardrails: applied_guardrails.clone(),
                            // Input masking may have fired before the failure.
                            redacted_entity_counts: redaction_counts.clone(),
                            guardrail_monitor_hits: monitor_hits.clone(),
                            // Read off the audit handle rather than
                            // `dispatch`'s local: a failure unwinds through
                            // `DispatchFailure`, which never carried the
                            // bypass, so a request that failed open and then
                            // errored used to report an empty reason.
                            bypass_reason: crate::usage_attr::bypass_reason(&audit),
                            // A stored answer the output guardrail refused.
                            cache_status: attributed
                                .cache_hit_layer
                                .map(|_| CacheStatus::Hit.as_str().to_string())
                                .unwrap_or_default(),
                            cache_hit_layer: attributed
                                .cache_hit_layer
                                .unwrap_or_default()
                                .to_string(),
                            ..UsageExtras::default()
                        },
                        guardrail_blocked,
                        client,
                        None,
                        /* terminal */ true,
                        // Pre-dispatch failure: no upstream was contacted;
                        // `elapsed` is handler time, not an upstream call.
                        /* dispatched */
                        false,
                        &audit,
                    );
                }
                None => {
                    // All attempts failed; each was emitted above (the last
                    // one carrying the captured request body — and, per
                    // AISIX-Cloud#1279, the trace's terminal spans).
                }
            }
            gemini_response.unwrap_or_else(|| err.into_response())
        }
    }
}

/// Everything needed to populate post-call telemetry for a successful
/// request. For streaming we don't yet have token totals, so those are
/// `None` and `total_tokens` stays at 0.
struct Success {
    response: Response,
    provider: String,
    /// The `model_id` the event reports when no winning attempt names a
    /// target. A cache hit sets the addressed entry's dispatchable id
    /// (empty for a routing / semantic group); an ensemble its own id. The
    /// upstream paths set the entry's id, which their winner overrides.
    model_id: String,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    total_tokens: Option<u64>,
    /// True when the token counters were filled by the local estimator
    /// because the upstream response carried no usage block
    /// (AISIX-Cloud#1074). Lands on `UsageEvent::usage_estimated`.
    usage_estimated: bool,
    estimated_counts: aisix_obs::EstimatedCounts,
    /// Provider-specific cache + reasoning token counters. Default 0
    /// for providers that don't expose them; cp-api falls back to the
    /// standard prompt / completion rate when these are 0.
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    modality: aisix_gateway::ModalityTokens,
    cache_creation_ttl: aisix_gateway::CacheCreationTtl,
    reasoning_tokens: u32,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
    /// Recorded-usage counterparts of the folded fields above; see
    /// `UsageStats::upstream_total_tokens` / `reasoning_folded_into_completion`.
    upstream_total_tokens: u32,
    reasoning_folded_into_completion: u32,
    /// Provider response `id` (OpenAI chat.completion.id or Anthropic
    /// message id) — empty when the cached path served the request
    /// (re-using a stored response's id would mislead reconciliation).
    provider_request_id: String,
    /// Resolved model the provider actually billed. On a cache HIT it is
    /// the model the ORIGINAL upstream reported for the stored body — the
    /// producer — not anything about this request.
    provider_model_version: String,
    /// The tier the upstream reported it served on; see
    /// `UsageEvent::service_tier`.
    service_tier: Option<String>,
    provider_key_id: String,
    upstream_model: String,
    /// finish_reason / stop_reason as the upstream returned it. Empty
    /// for streaming (no terminal event yet) and cache hits.
    finish_reason: String,
    /// Set when at least one guardrail returned `Bypass` (remote-API
    /// guardrail upstream unreachable + `fail_open=true`). The first
    /// bypass reason wins. Goes onto `usage_events.guardrail_bypassed_reason`
    /// so a compliance audit can see what slipped past during a Bedrock
    /// outage. `None` when nothing was bypassed.
    ///
    /// A Block does not clear it: an input hook that failed open on a
    /// prompt the provider then answered is still a bypass, whatever the
    /// output hook went on to decide — which is why the billed-then-blocked
    /// event carries this through `UpstreamCharge`.
    ///
    /// Threaded here rather than read back off the audit handle — which is
    /// where every other handler gets it — because the per-attempt and
    /// ensemble sub-call emitters are handed the value captured EARLIER in
    /// the request, which a request-scoped snapshot cannot express. The two
    /// agree by construction: both are the first `Bypass` the chain folded.
    bypass_reason: Option<String>,
    /// Cache outcome for this request. `disabled` when no enabled
    /// cache_policy is in snapshot for the env; `miss` when the cache
    /// was consulted but no entry matched; `hit` when a stored entry
    /// served the response. Lands on `usage_events.cache_status` for
    /// the dashboard's /logs column. See `aisix-core::CachePolicy`
    /// (Stage 2) and `aisix-cache::Cache` for the source of truth.
    cache_status: CacheStatus,
    /// On a cache hit, the matching layer that served it. `None` on
    /// every other outcome. Lands on `usage_events.cache_hit_layer`.
    cache_hit_layer: Option<CacheHitLayer>,
    /// On a semantic cache hit, the request↔entry cosine similarity.
    /// `None` otherwise. Lands on `usage_events.cache_similarity`.
    cache_similarity: Option<f32>,
    /// True when telemetry emission is wired into the SSE stream's
    /// on_complete callback (streaming path). The top-level handler
    /// must NOT call `emit_usage_event` again — that would emit one
    /// event with all-zero tokens at handler return on top of the real
    /// one from stream completion. Always false for non-streaming
    /// paths (handler emits inline with `success.prompt_tokens` etc.).
    telemetry_handled_by_stream: bool,
    /// On a cache HIT, the prompt + completion tokens of the cached
    /// response — the work the upstream would have repeated had the
    /// cache not served the request. Both 0 on miss / disabled. cp-api
    /// prices these into the saved cost on ingestion: the DP records
    /// tokens, cp-api owns pricing. See #88.
    cache_hit_saved_input_tokens: u32,
    cache_hit_saved_output_tokens: u32,
    /// Display name of the routing target that actually served this
    /// request (AISIX-Cloud#410). Surfaces in the `x-aisix-served-by`
    /// response header (when `proxy.expose_debug_headers` is enabled) so
    /// callers can tell which target inside a routing group won the
    /// failover loop.
    ///
    /// `None` in two cases:
    ///   - Direct (non-routing) model — `display_name` of the served
    ///     target equals `req.model`, so the header would be redundant.
    ///   - Cache hit — we don't know which target produced the stored
    ///     response. Re-stamping a stale name would lie.
    ///
    /// Streaming routing responses still set this to the selected target.
    /// The streaming path attempts only that target and does not fail over
    /// mid-stream, but the header remains useful because callers asked for
    /// the routing group's display name.
    served_by_target: Option<String>,
    /// Name of the semantic route that matched this request (#641).
    /// Surfaces in the `x-aisix-route` response header (when
    /// `proxy.expose_debug_headers` is enabled) so callers can see which
    /// intent the router resolved to. `None` for non-semantic
    /// requests and for a semantic request that fell through to `default`.
    served_by_route: Option<String>,
    routing: RoutingTelemetry,
    /// Captured request/response content for the observability fan-out, built
    /// (gated on the snapshot's content-capturing exporters) where the request
    /// and upstream response are both in scope. `None` when no exporter
    /// captures content, and on the streaming path (filled at stream end). It
    /// is forwarded only to `fan_out`, never to the CP telemetry sink.
    captured_content: Option<CapturedContent>,
}

/// Cache decision attached to every successful request. Wire shape
/// (lowercase string) is what cp-api persists in
/// `dpmgr_usage_events.cache_status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheStatus {
    /// No enabled cache policy in snapshot — gate skipped the lookup.
    /// Stage 3 will refine this to "no policy matched applies_to".
    Disabled,
    /// Cache consulted, no entry matched. The successful upstream
    /// response is stored on the way out so future identical requests
    /// hit. Maps to `x-aisix-cache: miss` on the response header.
    Miss,
    /// Cache consulted, entry returned without an upstream call. Maps
    /// to `x-aisix-cache: hit` on the response header.
    Hit,
    /// The gate was open but the caller sent `Cache-Control: no-cache`,
    /// so the read path was skipped and the upstream served the
    /// request. Maps to `x-aisix-cache: bypass` on the response header.
    Bypass,
}

impl CacheStatus {
    /// Lowercase wire string the DP ships to cp-api in `cache_status`.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            CacheStatus::Disabled => "disabled",
            CacheStatus::Miss => "miss",
            CacheStatus::Hit => "hit",
            CacheStatus::Bypass => "bypass",
        }
    }
}

/// Which matching layer served a cache hit. Surfaced on the
/// [`CACHE_LAYER_HEADER`] response header and the usage event's
/// `cache_hit_layer` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheHitLayer {
    /// The exact-fingerprint (L1) layer: a byte-identical request.
    Exact,
    /// The embedding-similarity (L2) layer: a semantically similar
    /// request cleared the policy's threshold.
    Semantic,
}

impl CacheHitLayer {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            CacheHitLayer::Exact => "exact",
            CacheHitLayer::Semantic => "semantic",
        }
    }
}

/// Request-side `Cache-Control` directives the gate honors (per-request
/// bypass): `no-cache` skips the read path but still stores the fresh
/// response; `no-store` suppresses the write. Anything else in the
/// header is ignored.
#[derive(Debug, Clone, Copy, Default)]
struct CacheControlDirectives {
    no_cache: bool,
    no_store: bool,
}

fn cache_control_directives(headers: &axum::http::HeaderMap) -> CacheControlDirectives {
    let mut out = CacheControlDirectives::default();
    for value in headers.get_all(axum::http::header::CACHE_CONTROL) {
        let Ok(s) = value.to_str() else { continue };
        for token in s.split(',') {
            // Token match only — RFC 9111 request directives we honor
            // carry no arguments, and an argument form (`no-cache=...`)
            // deliberately does NOT match rather than over-matching.
            let token = token.trim();
            if token.eq_ignore_ascii_case("no-cache") {
                out.no_cache = true;
            } else if token.eq_ignore_ascii_case("no-store") {
                out.no_store = true;
            }
        }
    }
    out
}

/// Everything the semantic (L2) layer needs for this request, resolved
/// once at the gate: the store for the policy's backend, the policy's
/// semantic config, the resolved embedding model, the candidate
/// partition, and the canonical request text to embed. Built only when
/// the matched policy configures semantic matching, the embedding model
/// resolves, AND the request is embeddable — `None` runs the policy
/// exact-only.
struct SemanticGateCtx {
    store: Arc<dyn SemanticCacheStore>,
    cfg: SemanticCacheConfig,
    /// Resolved at gate time so the partition can carry the embedding
    /// model's identity, and so a dangling reference is one metric'd
    /// warn instead of a per-lookup surprise.
    embed_entry: Arc<aisix_core::ResourceEntry<aisix_core::Model>>,
    policy_id: String,
    policy_name: String,
    generation: u32,
    /// Candidate partition: the request scope fingerprint PLUS the
    /// embedding model's resource id + dimensions. Vectors from two
    /// different embedding models live in unrelated spaces — cosine
    /// across them is meaningless — so swapping a policy's
    /// `embedding_model` (even at equal dimensions) must orphan the old
    /// entries rather than compare against them.
    scope_fp: String,
    text: String,
}

/// Embed the request text for the cache's semantic layer. `None` on any
/// failure — the cache is an optimization layer, so a broken embedding
/// path degrades to an ordinary miss instead of failing the request.
async fn cache_semantic_embed(
    state: &ProxyState,
    snapshot: &AisixSnapshot,
    sem: &SemanticGateCtx,
    request_id: &str,
) -> Option<Vec<f32>> {
    let started = Instant::now();
    // Same deadline chain as the semantic router's embed call: the
    // policy knob wins, then the embedding model's own `timeout`, then
    // the deployment default — a hung embedding upstream must not stall
    // the cache gate unbounded either.
    let embed_deadline = sem.cfg.embedding_timeout().or_else(|| {
        crate::routing::effective_timeouts(&sem.embed_entry.value, None, state.default_timeouts)
            .request
    });
    match crate::semantic::embed_texts(
        &state.hub,
        snapshot,
        &sem.embed_entry,
        embed_deadline,
        request_id,
        aisix_obs::InternalCallPurpose::SemanticCacheEmbedding,
        vec![sem.text.clone()],
    )
    .await
    {
        Ok(vectors) => {
            state
                .metrics
                .record_cache_semantic_embed(&sem.policy_name, started.elapsed());
            vectors.into_iter().next()
        }
        Err(err) => {
            tracing::warn!(
                target: "aisix::cache",
                policy_name = %sem.policy_name,
                error = %crate::semantic::embed_failure_text(&err),
                "cache semantic embedding call failed; request proceeds uncached",
            );
            state
                .metrics
                .record_cache_semantic_embed_failure(&sem.policy_name, "embed");
            None
        }
    }
}

/// Which half of the cache subsystem a degradation belongs to. They fail
/// and recover independently, and only the semantic half costs an
/// embedding call, so they are reported separately.
#[derive(Clone, Copy)]
enum CacheHalf {
    Exact,
    Semantic,
}

/// True when this failure is the FIRST of an outage, so the caller logs
/// it at WARN and the rest of the outage at debug. How hard and how long
/// the backend is failing is `aisix_redis_failures_total{operation}`; the
/// log line only has to say that it started.
///
/// `backend` is the matched policy's, and only `redis` participates. A
/// memory-backed policy shares neither the connection nor the failure
/// mode, and it essentially cannot fail — so counting its successes
/// would re-arm the latch on every such request and bring the per-request
/// flood straight back in a deployment that runs both kinds of policy.
fn note_cache_failed(state: &ProxyState, backend: Option<CacheBackend>, half: CacheHalf) -> bool {
    let (Some(CacheBackend::Redis), Some(backends)) = (backend, state.cache.as_ref()) else {
        return true;
    };
    match half {
        CacheHalf::Exact => backends.note_exact_failure(),
        CacheHalf::Semantic => backends.note_semantic_failure(),
    }
}

/// Re-arm [`note_cache_failed`], so a LATER outage is reported again.
fn note_cache_ok(state: &ProxyState, backend: Option<CacheBackend>, half: CacheHalf) {
    let (Some(CacheBackend::Redis), Some(backends)) = (backend, state.cache.as_ref()) else {
        return;
    };
    match half {
        CacheHalf::Exact => backends.note_exact_success(),
        CacheHalf::Semantic => backends.note_semantic_success(),
    }
}

/// Read path of the cache gate: exact (L1) lookup first, then — on an
/// exact miss, when the policy configures it — the semantic (L2)
/// similarity lookup. A semantic hit backfills the exact layer so the
/// same wording takes the cheap L1 path next time.
///
/// `semantic_embedding` hands the L2 request embedding back to the
/// caller on a miss, so the post-upstream write reuses it instead of
/// paying a second embedding call.
#[allow(clippy::too_many_arguments)]
async fn resolve_cache_hit(
    state: &ProxyState,
    snapshot: &AisixSnapshot,
    cache: &Arc<dyn Cache>,
    key: &str,
    scope_epoch_key: &str,
    ttl: Option<Duration>,
    semantic_gate: Option<&SemanticGateCtx>,
    request_id: &str,
    semantic_embedding: &mut Option<Vec<f32>>,
    policy_backend: Option<CacheBackend>,
) -> Option<(ChatResponse, CacheHitLayer, Option<f32>)> {
    match cache.get(key).await {
        Ok(Some(cached)) => {
            note_cache_ok(state, policy_backend, CacheHalf::Exact);
            return Some((cached, CacheHitLayer::Exact, None));
        }
        Ok(None) => note_cache_ok(state, policy_backend, CacheHalf::Exact),
        // Once per outage, not once per request: the count lives on
        // `aisix_redis_failures_total`, and a cache Redis can now stay
        // unreachable from boot onwards.
        Err(err) if note_cache_failed(state, policy_backend, CacheHalf::Exact) => {
            tracing::warn!(error = %err, key = %key, "cache lookup failed");
        }
        Err(err) => {
            tracing::debug!(error = %err, key = %key, "cache lookup failed");
        }
    }
    let sem = semantic_gate?;
    let vector = cache_semantic_embed(state, snapshot, sem, request_id).await?;
    let observed_epoch = state
        .cache
        .as_ref()
        .map(|b| b.write_epochs().snapshot(scope_epoch_key));
    match sem
        .store
        .lookup(
            &sem.policy_id,
            sem.generation,
            &sem.scope_fp,
            &vector,
            sem.cfg.threshold,
        )
        .await
    {
        Ok(Some(hit)) => {
            // A hit is a success too: without this a semantic cache that
            // recovered and went straight to serving hits would leave the
            // latch set, and the NEXT outage's first failure would report
            // at debug.
            note_cache_ok(state, policy_backend, CacheHalf::Semantic);
            // Backfill TTL is capped at the matched entry's own
            // remaining lifetime: a paraphrase near expiry must not
            // grant the stored response a fresh full TTL, or repeated
            // paraphrases could keep stale data alive indefinitely.
            let remaining = hit
                .expires_at
                .saturating_duration_since(std::time::Instant::now());
            let backfill_ttl = ttl.map(|t| t.min(remaining)).unwrap_or(remaining);
            if !backfill_ttl.is_zero() {
                // Coordinate against concurrent post-upstream refreshes or
                // oversized invalidations in the same scope partition so a
                // pre-refresh L2 hit cannot overwrite L1 after the refresh.
                let epoch_guard = match (state.cache.as_ref(), observed_epoch) {
                    (Some(backends), Some(ep)) => {
                        backends
                            .write_epochs()
                            .lock_if_unchanged(scope_epoch_key, ep)
                            .await
                    }
                    _ => None,
                };
                if state.cache.is_none() || epoch_guard.is_some() {
                    // The backfill is an exact-half write, so it reports
                    // under the exact latch like the other two.
                    match cache
                        .put_with_ttl(key, hit.response.clone(), backfill_ttl)
                        .await
                    {
                        Ok(()) => note_cache_ok(state, policy_backend, CacheHalf::Exact),
                        Err(err) if note_cache_failed(state, policy_backend, CacheHalf::Exact) => {
                            tracing::warn!(error = %err, key = %key, "cache backfill write failed");
                        }
                        Err(err) => {
                            tracing::debug!(error = %err, key = %key, "cache backfill write failed");
                        }
                    }
                }
            }
            // 4-dp similarity everywhere it surfaces (header, usage
            // event) so the stored value matches what callers see.
            let similarity = (hit.similarity * 10_000.0).round() / 10_000.0;
            Some((hit.response, CacheHitLayer::Semantic, Some(similarity)))
        }
        Ok(None) => {
            note_cache_ok(state, policy_backend, CacheHalf::Semantic);
            *semantic_embedding = Some(vector);
            None
        }
        Err(err) => {
            if note_cache_failed(state, policy_backend, CacheHalf::Semantic) {
                tracing::warn!(
                    target: "aisix::cache",
                    policy_name = %sem.policy_name,
                    error = %err,
                    "semantic cache lookup failed",
                );
            } else {
                tracing::debug!(
                    target: "aisix::cache",
                    policy_name = %sem.policy_name,
                    error = %err,
                    "semantic cache lookup failed",
                );
            }
            state
                .metrics
                .record_cache_semantic_store_failure(&sem.policy_name, "lookup");
            // The embedding is still good — keep it for the write path.
            *semantic_embedding = Some(vector);
            None
        }
    }
}

/// Generated output text for the token-estimation fallback
/// (AISIX-Cloud#1074) — the non-streaming analog of the stream loop's
/// `est_output_text` accumulation: message content + reasoning +
/// tool-call name/argument text. Only built when estimation runs.
pub(crate) fn estimation_output_text(resp: &aisix_gateway::ChatResponse) -> String {
    let mut out = String::new();
    // Every choice was generated, and is billed.
    for message in resp.messages() {
        out.push_str(&message.content_str());
        if let Some(s) = message.reasoning_text() {
            out.push_str(&s);
        }
        let calls = message
            .extra
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten();
        for tc in calls {
            for text in crate::token_estimate::tool_call_texts(tc) {
                out.push_str(text);
            }
        }
        if let Some(f) = message.extra.get("function_call") {
            for key in ["name", "arguments"] {
                if let Some(t) = f.get(key).and_then(|v| v.as_str()) {
                    out.push_str(t);
                }
            }
        }
    }
    out
}

/// Token-estimation fallback for a non-streaming `/v1/chat/completions`
/// response (AISIX-Cloud#1074): the token counters the upstream never
/// reported, counted locally. Per counter, so a number it did report
/// always stands, `0` included.
async fn estimate_missing_chat_usage(
    resp: &aisix_gateway::ChatResponse,
    upstream_model: &str,
    prompt: impl FnOnce() -> crate::token_estimate::PromptInput,
    rate: impl FnOnce() -> Option<crate::token_estimate::RateCommit>,
    attempt_started: Option<Instant>,
) -> crate::token_estimate::Filled {
    let (p, c) = (
        resp.usage.reported_prompt_tokens(),
        resp.usage.reported_completion_tokens(),
    );
    if p.is_some() && c.is_some() {
        return crate::token_estimate::Filled::reported(p, c);
    }
    let est = crate::token_estimate::Estimator::new(
        upstream_model,
        crate::headroom::final_prompt(prompt),
    );
    Box::pin(crate::token_estimate::fill_missing_recorded(
        est,
        resp.usage.clone(),
        Some(estimation_output_text(resp)),
        rate,
        attempt_started,
    ))
    .await
}

/// `answer` with an empty string for an `id` or `model` that is missing or
/// null, which a passthrough route relays all the same. `None` when both are
/// there.
fn with_unnamed_fields(answer: &serde_json::Value) -> Option<serde_json::Value> {
    let fields = answer.as_object()?;
    let unnamed = ["id", "model"].map(|k| (k, fields.get(k).is_none_or(|v| v.is_null())));
    if !unnamed.iter().any(|(_, unnamed)| *unnamed) {
        return None;
    }
    let mut answer = answer.clone();
    for (key, _) in unnamed.iter().filter(|(_, unnamed)| *unnamed) {
        answer[*key] = "".into();
    }
    Some(answer)
}

/// This endpoint's record of a buffered answer a passthrough route relays.
/// `call` is `None` where a missing count must stay missing. A body the
/// endpoint could not decode records the usage it reports alone.
pub(crate) async fn read_relayed_answer(
    answer: &serde_json::Value,
    call: Option<crate::token_estimate::RelayedCall<'_>>,
) -> crate::token_estimate::AnswerRecord {
    use aisix_provider_openai::wire;
    use serde::Deserialize as _;
    let decoded = wire::OpenAiResponse::deserialize(answer);
    let decoded = decoded.or_else(|e| match with_unnamed_fields(answer) {
        Some(answer) => wire::OpenAiResponse::deserialize(&answer),
        None => Err(e),
    });
    let Ok(resp) = decoded.map(wire::response_into_chat_response) else {
        let usage = answer
            .get("usage")
            .and_then(|u| wire::OpenAiUsage::deserialize(u).ok())
            .map(wire::into_usage)
            .unwrap_or_default();
        return crate::token_estimate::AnswerRecord {
            charged_tokens: chat_committed_tokens(&usage),
            usage,
            ..Default::default()
        };
    };
    let filled = match call {
        Some(call) => {
            estimate_missing_chat_usage(
                &resp,
                call.model,
                || crate::token_estimate::PromptInput::ChatWire(call.request.clone()),
                || call.rate(chat_committed_tokens),
                Some(call.attempt_started),
            )
            .await
        }
        None => crate::token_estimate::Filled::reported(
            Some(resp.usage.prompt_tokens),
            Some(resp.usage.completion_tokens),
        ),
    };
    crate::token_estimate::AnswerRecord {
        provider_request_id: crate::usage_attr::sanitize_provider_response_id(&resp.id),
        provider_model_version: resp.model,
        finish_reason: finish_reason_label(&resp.finish_reason),
        service_tier: resp.service_tier.map(|t| t.as_str().to_owned()),
        ..crate::token_estimate::AnswerRecord::filled(resp.usage, &filled, chat_committed_tokens)
    }
}

/// Carry the locally-estimated counters onto the response body the client
/// receives, so the client-visible `usage` and the usage record are one
/// number: a caller told `completion_tokens: 0` for a reply it can read
/// has no way to reconcile that with what the dashboard bills. The
/// estimate is reported in the ordinary usage shape — there is no
/// client-facing marker saying it was estimated, and `usage_estimated` on
/// the usage record stays the way to tell.
///
/// Applied at the client exit, and that placement carries two guarantees
/// the call site cannot state for itself. It runs AFTER the cache write,
/// so a cache entry stores what the UPSTREAM reported and a hit re-derives
/// the estimate from its own request instead of replaying these numbers as
/// the provider's — losing `usage_estimated` on every hit row. And it runs
/// AFTER the quota total, which keeps reading the upstream's own
/// `total_tokens` through `cache_inclusive_total`, so nothing about what
/// is billed changes: a provider counting overhead we cannot see is still
/// not corrected downward.
///
/// The chat stream's `include_usage` frame, the bridged `/v1/messages`
/// exits, the buffered native `/v1/messages` passthrough, every
/// `/v1/responses` exit (native and bridged), `/v1/completions` and
/// `/v1/embeddings` fill the same way, for the same reason. Only the native
/// `/v1/messages` stream still relays the provider's usage as it reported
/// it.
fn apply_estimated_usage(
    usage: &mut aisix_gateway::chat::UsageStats,
    prompt_tokens: u32,
    completion_tokens: u32,
) {
    usage.prompt_tokens = prompt_tokens;
    usage.completion_tokens = completion_tokens;
    // A total reported beside a counter that was left out describes
    // numbers the client is no longer being told, so it no longer adds up. Zeroing
    // it makes the projection derive prompt + completion — the arithmetic
    // it uses when no total was reported at all, and the rule the bridged
    // `/v1/responses` exit already applies.
    usage.total_tokens = 0;
}

/// #1074 ensemble sub-call token fallback. A sub-call backend (a panel
/// member, or the judge) that reports no usage would otherwise record
/// silent zeros; estimate the prompt from that sub-call's own request
/// (`req`: the client request for a panel member — every member shares the
/// inbound messages — or the synthesis request for the judge) and the
/// completion from the sub-call's answer text. `model` is the sub-call's
/// resolved **upstream** model (not the operator alias) so the tokenizer
/// encoding matches the real backend, consistent with the direct and
/// streaming-judge paths. Returns `(prompt, completion, usage_estimated)`
/// under the #794 or-semantics: a non-zero upstream value always wins,
/// estimation fills only zeros. One helper so every sub-call emit site
/// (non-streaming panel + judge, streaming panel) can't drift apart.
fn estimate_subcall_tokens(
    req: impl FnOnce() -> ChatFormat,
    model: &str,
    usage: &aisix_gateway::chat::UsageStats,
    output_text: &str,
) -> (u32, u32, bool) {
    let (p, c) = (
        usage.reported_prompt_tokens(),
        usage.reported_completion_tokens(),
    );
    if p.is_some() && c.is_some() {
        return (usage.prompt_tokens, usage.completion_tokens, false);
    }
    let est = crate::token_estimate::Estimator::new(
        model,
        crate::token_estimate::PromptInput::Chat(Box::new(req())),
    );
    let filled = crate::token_estimate::fill_missing(&est, p, c, Some(output_text));
    (
        filled.prompt_tokens,
        filled.completion_tokens,
        filled.estimated,
    )
}

/// The token cost a non-streamed chat call commits to its rate-limit
/// layers for `usage`.
fn chat_committed_tokens(usage: &aisix_gateway::chat::UsageStats) -> u64 {
    cache_inclusive_total(
        u64::from(usage.total_tokens),
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.cache_creation_tokens,
        usage.cache_read_tokens,
    )
}

/// Preserve any provider-reported overhead while ensuring Anthropic-shaped
/// cache counters, which sit beside input tokens, are included in the
/// canonical total used for quotas and Prometheus.
pub(crate) fn cache_inclusive_total(
    reported_total: u64,
    prompt_tokens: u32,
    completion_tokens: u32,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
) -> u64 {
    reported_total.max(crate::usage_attr::total_tokens_with_cache(
        prompt_tokens,
        completion_tokens,
        cache_creation_tokens,
        cache_read_tokens,
    ))
}

#[derive(Clone)]
pub(crate) struct EffectiveSubcallUsage {
    pub(crate) usage: aisix_gateway::chat::UsageStats,
    pub(crate) estimated: bool,
}

/// Resolve one ensemble sub-call's final accounting once, then share it
/// between its UsageEvent, request-level Prometheus aggregate, and quota
/// commit. The client-facing response still carries only upstream-reported
/// usage; local estimates remain telemetry-only.
pub(crate) fn effective_subcall_usage(
    req: impl FnOnce() -> ChatFormat,
    model: &str,
    reported: &aisix_gateway::chat::UsageStats,
    output_text: &str,
) -> EffectiveSubcallUsage {
    let (prompt_tokens, completion_tokens, estimated) =
        estimate_subcall_tokens(req, model, reported, output_text);
    let mut usage = reported.clone();
    usage.prompt_tokens = prompt_tokens;
    usage.completion_tokens = completion_tokens;
    usage.total_tokens = cache_inclusive_total(
        u64::from(reported.total_tokens),
        prompt_tokens,
        completion_tokens,
        usage.cache_creation_tokens,
        usage.cache_read_tokens,
    )
    .min(u64::from(u32::MAX)) as u32;
    EffectiveSubcallUsage { usage, estimated }
}

/// Which counts [`effective_subcall_usage`] estimated: the ones the upstream
/// left out that the estimate changed.
fn subcall_estimated_counts(
    reported: &aisix_gateway::chat::UsageStats,
    effective: &aisix_gateway::chat::UsageStats,
) -> aisix_obs::EstimatedCounts {
    aisix_obs::EstimatedCounts {
        prompt: reported.reported_prompt_tokens().is_none()
            && effective.prompt_tokens != reported.prompt_tokens,
        completion: reported.reported_completion_tokens().is_none()
            && effective.completion_tokens != reported.completion_tokens,
    }
}

/// Compute the value of [`Success::served_by_target`] for a request.
///
/// Centralises the "should we surface routing identity?" policy so
/// the same rule applies on every dispatch branch (non-streaming
/// success, streaming success, cache hit). The rule is:
///
/// - Routing-group request **and** an attempt won → `Some(target)`.
/// - Anything else (direct model, no winner, cache hit) → `None`.
///
/// `None` is the wire signal "this was not a routing request" — the
/// `x-aisix-served-by` response header (sent only with
/// `proxy.expose_debug_headers`) is emitted only when the returned
/// `Option` is `Some`, so its presence alone tells callers that
/// failover routing fired. Direct-model responses must never
/// carry the header.
fn served_by_target_for_routing(
    is_routing_request: bool,
    served_target: Option<String>,
) -> Option<String> {
    if is_routing_request {
        served_target
    } else {
        None
    }
}

#[cfg(test)]
mod served_by_target_tests {
    use super::served_by_target_for_routing;

    #[test]
    fn direct_model_returns_none_even_when_a_target_was_captured() {
        // A direct model still walks the attempt loop (with one
        // candidate), so `served_target` may be `Some`. The routing
        // flag is what gates header emission — direct models must
        // never carry `x-aisix-served-by`.
        assert_eq!(
            served_by_target_for_routing(false, Some("gpt-4-direct".into())),
            None,
        );
    }

    #[test]
    fn direct_model_with_no_target_is_none() {
        assert_eq!(served_by_target_for_routing(false, None), None);
    }

    #[test]
    fn routing_request_passes_winning_target_through() {
        assert_eq!(
            served_by_target_for_routing(true, Some("healthy-target".into())),
            Some("healthy-target".into()),
        );
    }

    #[test]
    fn routing_request_with_no_winner_is_none() {
        // All targets failed: header omitted. The caller is already
        // surfacing an error response; routing identity is moot.
        assert_eq!(served_by_target_for_routing(true, None), None);
    }
}

/// Returns `Ok(Success)` on the happy path, or `Err((resolved_model_id, err))`
/// where `resolved_model_id` is `Some(id)` once the request's `req.model`
/// has been resolved against the snapshot, and `None` for errors that
/// fire before resolution (empty messages, ModelNotFound). The caller
/// surfaces this id on the failure-path telemetry event so the
/// dashboard's `/logs` page can show the model that was targeted by a
/// guardrail-blocked / budget-exceeded / bridge-failed request.
/// Upstream-billed token counts attached to dispatch errors that fired
/// AFTER the upstream call already responded. Today this is populated
/// only on the output-content-filter block path: the gateway received a
/// full upstream response (which the provider has already charged for),
/// then the output guardrail decided to block delivery to the client.
/// The customer is still on the hook for those tokens, so the charge
/// flows up to the handler so its `usage_events` row reflects the bill.
///
/// `None` on every other error path — input-filter blocks, budget
/// failures, rate-limit rejections, model-not-found, etc. all happen
/// BEFORE any upstream call and the customer pays nothing.
struct UpstreamCharge {
    /// UUID of the resolved ProviderKey. Threaded through so
    /// `emit_usage_event` can look up `telemetry_tags` even on the
    /// output-guardrail-block path (where dispatch reached the
    /// upstream and billed the request). Empty if for some reason the
    /// charge was assembled without a known PK.
    provider_key_id: String,
    prompt_tokens: u32,
    completion_tokens: u32,
    /// The cache-inclusive total a served answer reports.
    total_tokens: u64,
    /// True when the counters above were filled by the local estimator
    /// (AISIX-Cloud#1074) — the billed-then-blocked upstream response
    /// carried no usage block.
    usage_estimated: bool,
    estimated_counts: aisix_obs::EstimatedCounts,
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    modality: aisix_gateway::ModalityTokens,
    cache_creation_ttl: aisix_gateway::CacheCreationTtl,
    reasoning_tokens: u32,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
    upstream_total_tokens: u32,
    reasoning_folded_into_completion: u32,
    provider_request_id: String,
    provider_model_version: String,
    service_tier: Option<String>,
    finish_reason: String,
    /// First bypass reason observed on this request (input or output
    /// guardrail returned `Bypass` because a remote-API guardrail was
    /// unreachable + `fail_open=true`). Empty string = no bypass.
    /// Carried so the output-block telemetry surfaces "this blocked
    /// request had a degraded input check" — without this, an operator
    /// auditing a guardrail bypass would only see the bypass on
    /// successfully-served requests, never on output-blocked ones.
    bypass_reason: String,
    /// Cache outcome decided BEFORE the output guardrail ran. The
    /// dashboard's cache-status filter counts misses vs disabled vs
    /// hits — without forwarding it on the output-block path the
    /// blocked-but-billed request is mis-bucketed as "no cache decision".
    cache_status: CacheStatus,
    routing: RoutingTelemetry,
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    // `&mut` so mask-action PII guardrails (#932) can rewrite the request
    // text in place before it reaches semantic routing, the cache key, or
    // the upstream.
    req: &mut RequestBody<ChatFormat>,
    mut native_body: Option<serde_json::Value>,
    request_id: &str,
    started: Instant,
    client: &ClientContext,
    // Out-param: filled with the resolved chain's `{kind, hook}` set as soon
    // as the guardrail chain is resolved, so the caller can attach it to the
    // telemetry event on BOTH the success and error (guardrail-block) paths
    // without threading a field through every `Success`/`DispatchFailure`
    // construction site. Stays empty for requests rejected before resolution.
    applied_out: &mut Vec<AppliedGuardrail>,
    // Out-param: per-detector PII mask counts (#932), same lifecycle as
    // `applied_out`. Input-side counts land here as soon as the request is
    // rewritten; the non-streaming output side merges in later. Streaming
    // output counts travel via `StreamCompletion` instead (the event is
    // emitted at end-of-stream).
    redactions_out: &mut crate::redact::RedactionCounts,
    // Out-param: monitor-mode guardrail observations (AISIX-Cloud#562),
    // same lifecycle as `redactions_out`.
    monitor_hits_out: &mut Vec<aisix_core::GuardrailMonitorHit>,
    // Out-param: the request's ENFORCE-mode audit handle (AISIX-Cloud#1330),
    // same lifecycle as `applied_out` — and filled at the same line, for the
    // same reason: the concrete chain is about to be erased to
    // `Arc<dyn Guardrail>`, which carries neither `applied()` nor the log.
    audit_out: &mut crate::usage_attr::GuardrailAudit,
) -> Result<Success, DispatchFailure> {
    // Reasoning state a Responses upstream returned, sealed into a replayed
    // turn's `thinking_blocks`, comes off the Claude state it parsed as
    // before routing, caching or any target reads it.
    let envelope_key = crate::job_ids::envelope_key(state, snapshot);
    if req.found().gateway_state {
        crate::responses_upstream::open_replayed(req.value_mut(), envelope_key.as_ref());
    }
    if !req.has_messages() && !native_body.as_ref().is_some_and(gemini::has_execution) {
        // Refused ahead of model resolution, but a resolvable name still
        // reports the model it addressed, like every later refusal.
        let model_id = crate::model_resolve::resolve_model(snapshot, req.model())
            .map(|entry| crate::model_resolve::dispatchable_entry_id(&entry).to_string());
        return Err(DispatchFailure::new(
            model_id,
            None,
            ProxyError::InvalidRequest("messages array must not be empty".into()),
        ));
    }

    // Largest content cap any enabled content-capturing exporter wants, or
    // `None` when none do — computed once so each response path (cache hit /
    // upstream) only captures when an exporter actually consumes it.
    let content_cap = crate::usage_attr::content_cap(snapshot);
    let virtual_entry =
        crate::model_resolve::resolve_model(snapshot, req.model()).ok_or_else(|| {
            DispatchFailure::new(
                None,
                None,
                ProxyError::ModelNotFound(req.model().to_owned()),
            )
        })?;
    let model_id = virtual_entry.id.clone();

    // Every error from here on — and a response-cache hit — carries the
    // `model_id` its event reports when no attempt answers for it: the
    // entry's own id when the caller addressed a direct model, empty for a
    // group — before a target is selected nothing dispatchable was
    // involved, and once one is, the attempt rows name it.
    // Pre-upstream errors carry `None` for the charge — by definition
    // they fire before any provider billing happens. The output-filter
    // path below is the only site that builds a `Some(UpstreamCharge)`
    // (manually, not via this helper).
    let unattempted_model_id =
        crate::model_resolve::dispatchable_entry_id(&virtual_entry).to_string();
    let with_model =
        |e: ProxyError| DispatchFailure::new(Some(unattempted_model_id.clone()), None, e);

    if !auth.key().can_access(snapshot, req.model()) {
        return Err(with_model(ProxyError::ModelForbidden(
            req.model().to_owned(),
        )));
    }

    // Client-IP allowlist gate (#557): reject before any guardrail / upstream
    // work when the resolved source IP is outside the model's allowed_cidrs.
    crate::dispatch::check_ip_access(&virtual_entry.value, &client.source_ip)
        .map_err(with_model)?;
    if client.endpoint != "/v1/chat/completions" {
        crate::dispatch::refuse_ensemble(&virtual_entry.value).map_err(with_model)?;
    }
    let semantic_routes =
        crate::semantic::authorize_routes(snapshot, &virtual_entry.value, req.model(), auth.key())
            .map_err(with_model)?;
    if req.found().gateway_state {
        crate::request_file_ids::open_chat(
            req.value_mut(),
            &crate::job_ids::IdOpener::new(state, snapshot, auth),
        )
        .map_err(with_model)?;
    }

    // Resolve the per-request guardrail chain from the index.
    // Done once here; `resolved_chain` is reused for both the input
    // check below, the output check later, and the streaming output
    // guardrail context.
    let guardrail_ctx = aisix_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_id,
        model_tags: Some(&virtual_entry.value.tags),
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let resolved = state.resolve_output_guardrails(&guardrail_ctx);
    // Attachments bind the addressed entry, including routing and semantic
    // models. Ensemble and the Gemini inbound endpoint keep their own paths.
    let headroom = (client.endpoint == "/v1/chat/completions")
        .then(|| crate::headroom::policy(&resolved, client))
        .flatten();
    // Capture the applied `{kind, hook}` set before the concrete chain is
    // erased to `Arc<dyn Guardrail>` (the trait has no `applied()`). Fill the
    // caller's out-param so the failure path can surface it too, and keep a
    // local copy for the streaming on_complete closure below.
    let applied_guardrails = resolved.applied().to_vec();
    *applied_out = applied_guardrails.clone();
    // Taken HERE for the same reason `applied()` is: below, the concrete
    // chain is erased to `Arc<dyn Guardrail>`, which has no `audit_log()`
    // (AISIX-Cloud#1330 / #1024). The semantic guardrail rides the
    // resolved chain as an ordinary `kind: "semantic"` row (#1363) —
    // the MVP-era env-injected re-wrap that used to lose this handle is
    // gone.
    *audit_out = resolved.audit_log();
    // Masks text only an exporter reads, so it records nothing on the request.
    let capture_chain = content_cap.map(|_| Arc::new(resolved.without_audit()));
    let resolved_chain: std::sync::Arc<dyn aisix_guardrails::Guardrail> =
        std::sync::Arc::new(resolved);

    // Input guardrails. Run before reservation so a blocked prompt
    // doesn't burn an RPM slot — content-policy refusals shouldn't
    // count against quota. Bypass (remote-API guardrail unavailable
    // + fail_open=true) doesn't short-circuit; the reason is stashed
    // and attached to the telemetry event when the request finishes.
    let mut bypass_reason: Option<String> = None;
    // A chain that is empty reads nothing, and the request can stay unparsed.
    let input_verdict = if resolved_chain.is_empty() {
        GuardrailVerdict::Allow
    } else {
        let req = req.value_mut();
        let policy_req = native_body
            .as_ref()
            .filter(|raw| resolved_chain.runs_on_input() && gemini::needs_policy_input(raw))
            .map(|raw| gemini::policy_input(&req.model, raw))
            .transpose()
            .map_err(&with_model)?;
        // The segment walker below borrows `req` mutably, so the addressed
        // model is taken first.
        let addressed_model = req.model.clone();
        let signed = crate::redact::chat_signed_reasoning_texts(req);
        let screened = crate::redact::Screening {
            chain: resolved_chain.as_ref(),
            dir: crate::redact::Direction::Input,
            model: Some(addressed_model.as_str()),
            signed,
            unreleased: Vec::new(),
            joined: false,
            redactions: redactions_out,
            monitor_hits: monitor_hits_out,
        }
        .run(
            &mut (&mut *req, native_body.as_mut(), policy_req),
            |(req, native, policy_req), rewritten| {
                use crate::redact::WholeText;
                let Some(raw) = native.as_deref().filter(|_| rewritten) else {
                    return WholeText::Request(Cow::Borrowed(policy_req.as_ref().unwrap_or(req)));
                };
                let reread = if gemini::needs_policy_input(raw) {
                    gemini::policy_input(&req.model, raw)
                } else {
                    gemini::translate(&req.model, req.is_streaming(), raw)
                };
                match reread {
                    Ok(chat) => WholeText::Request(Cow::Owned(chat)),
                    Err(_) => WholeText::raw_request(&req.model, raw),
                }
            },
            |g, (req, native, _)| match native {
                Some(raw) => gemini::redact(g, raw),
                None => crate::redact::redact_chat_format(g, req),
            },
        )
        .await;
        // Everything downstream reads `req`: semantic routing, the cache keys and
        // the captured content, so it carries the masks before any of them runs.
        if let Some(raw) = native_body.as_ref().filter(|_| screened.rewritten) {
            *req = gemini::translate(&req.model, req.is_streaming(), raw).map_err(&with_model)?;
        }
        screened.verdict
    };
    match input_verdict {
        GuardrailVerdict::Allow => {}
        GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } => {
            // The verdict's `reason` carries matched-pattern detail
            // (e.g. `"input blocked by literal \"forbidden-token\""`).
            // Keep it for operator logs but DO NOT propagate it to the
            // wire envelope — see #153. The redacted public message
            // carries only the firing guardrail's name (#519 B.4b) so
            // callers can't enumerate the blocklist by inspecting
            // error responses.
            // AISIX-Cloud#1013: the blocked request's body is captured
            // into full-content exporters, so run the mask-action rewrite
            // BEFORE returning — otherwise the capture would export the
            // pre-mask text the success path would have masked. (Remote
            // segment masks — moderate_body's Bedrock pass — are still
            // skipped: the request is dead, don't burn a provider call;
            // those entities were never locally detected.)
            // Neither recorded nor counted: `masked` means the request went on.
            if let Some(chain) = capture_chain.as_ref() {
                crate::redact::redact_chat_format(chain.as_ref(), req.value_mut());
            }
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "input",
                model = %req.model(),
                reason = %reason,
                "guardrail blocked request"
            );
            return Err(with_model(crate::error::guardrail_block_error(
                "request",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            )));
        }
        GuardrailVerdict::Bypass { reason } => {
            bypass_reason = Some(reason);
        }
    }

    if headroom.is_some() || virtual_entry.value.is_ensemble() || virtual_entry.value.is_semantic()
    {
        // Compression edits what the gateway writes. The other two read the
        // request and wait for a model of their own, without the client's
        // bytes, which would be another copy.
        req.value_mut();
    }

    // Nothing changes the request from here on, so what a failure row reports
    // of it is also what the success paths capture. Boxed to keep this future
    // small: every request allocates it, with capture or without.
    let captured_prompt =
        CapturedRequest::new(content_cap, || captured_request_json(req.value())).map(Box::new);
    if let Some(request) = &captured_prompt {
        request.note_for_failure();
    }

    // Key-level budgets, decided from the pushed budget documents.
    crate::budget::enforce_key(state, snapshot, auth).map_err(&with_model)?;

    // Multi-layer rate-limit reservation (api_key inline + model inline + policies).
    // `mut` so a routing dispatch can fold the winning target's model-layer
    // reservation into it once the winner is known (AISIX-Cloud#1087).
    let model_rl = crate::quota::ModelRateLimit::from_model(
        req.model(),
        &virtual_entry.id,
        &virtual_entry.value,
    );
    // A semantic router asks its embedding or classifier model for the
    // target, so its request passes the limits before a target is resolved,
    // as on `/v1/messages` and `/v1/responses`. Resolving any other entry
    // calls no model, and those requests reserve below: one that no target
    // can serve has consumed nothing.
    let reserves_first = virtual_entry.value.is_semantic();
    let mut reservation = aisix_ratelimit::MultiReservation::default();
    if reserves_first {
        reservation = crate::quota::enforce_rate_limit(state, snapshot, auth, Some(&model_rl))
            .await
            .map_err(&with_model)?;
    }

    // Resolve the attempt-list of underlying Model entries. A semantic
    // router embeds the request and scores it against route examples to
    // pick its single target; a routing group walks targets per strategy;
    // a direct model dispatches to itself. Either way the dispatch loop
    // below drives the resulting attempt list, so semantic routing reuses
    // the full streaming / failover / telemetry machinery and only adds
    // the "which target + which route" decision. `semantic_route` carries
    // the matched route name (None on a fall-through to `default` or a
    // non-semantic request) for the `x-aisix-route` response header.
    let credential_surface = if native_body.is_some() {
        crate::dispatch::CredentialSurface::Gemini
    } else {
        crate::dispatch::CredentialSurface::Chat
    };
    let budget_gate =
        crate::budget::gate(state, snapshot).with_credential_surface(credential_surface);
    let bypass_chat_cache = AtomicBool::new(false);
    let gemini_target = |model: &aisix_core::Model| {
        let target = model
            .provider_key_id
            .as_deref()
            .and_then(|id| snapshot.provider_keys.get_by_id(id))
            .and_then(|key| ChatTarget::resolve(state, model, &key.value, native_body.as_ref()));
        // A native reply has fields outside ChatFormat. A discarded target
        // could have populated this alias's cache through the Chat endpoint.
        if !matches!(target, Some(ChatTarget::Bridge(_))) {
            bypass_chat_cache.store(true, Ordering::Relaxed);
        }
        target.is_some()
    };
    let pin = if !crate::context_pin::may_route(&virtual_entry.value) {
        None
    } else if let Some(raw) = native_body.as_ref() {
        crate::context_pin::gemini_contents(raw)
    } else if req.found().gateway_state {
        crate::context_pin::chat(req.value())
    } else {
        None
    };
    let plan = crate::dispatch_plan::plan(
        state,
        snapshot,
        req.model(),
        &virtual_entry,
        semantic_routes,
        request_id,
        |blocks| crate::semantic::chat_prompt(req.value(), blocks),
        RoutingRequest {
            tags: &client.routing_tags,
            headers: Some(&client.headers),
            api_key_id: auth.entry.id.as_str(),
            source_ip: &client.source_ip,
            context_origin: pin.as_ref(),
            target_filter: Some(if native_body.is_some() {
                crate::routing::TargetFilter::Gemini(&gemini_target)
            } else {
                crate::routing::TargetFilter::Chat
            }),
            counting: false,
            budget: Some(&budget_gate),
            checked_ancestor_tags: None,
            client: Some(client),
        },
        crate::semantic::SessionRequest {
            metadata: req.extra("metadata"),
            updates_pins: true,
        },
    )
    .await;
    let plan = crate::quota::refund_unplanned(plan, &mut reservation)
        .await
        .map_err(&with_model)?;
    let bypass_chat_cache = bypass_chat_cache.into_inner();
    let attempt_models = &plan.attempts;
    let semantic_route = plan.semantic_route.clone();

    // For non-routing requests, surface a misconfigured bridge as a
    // proper 503 rather than burying it inside a generic Bridge error.
    // Routing requests rely on the loop's `is_retryable` path so a
    // single bad provider doesn't take down the whole request.
    //
    // Skip an ensemble entry: it intentionally carries no
    // provider/provider_key_id (those live on its panel/judge members),
    // so `require_provider` would 400 here. Its members are resolved
    // and dispatched in `dispatch_ensemble`, branched below.
    if attempt_models.len() == 1 && !virtual_entry.value.is_ensemble() {
        let only = &attempt_models[0].model;
        // Pre-flight the PK-based two-tier dispatch so a missing
        // family/specialized bridge surfaces as 503 here, before
        // we commit to a long upstream call.
        let usable = crate::dispatch::require_provider(only)
            .and_then(|_| crate::dispatch::resolve_provider_key(snapshot, only))
            .and_then(|pk_entry| {
                ChatTarget::resolve(state, only, &pk_entry.value, native_body.as_ref())
                    .map(|_| ())
                    .ok_or(ProxyError::ProviderUnavailable)
            });
        if let Err(err) = usable {
            // The chosen target was never called: a semantic router's
            // request, reserved above, gives its reservation back.
            std::mem::take(&mut reservation).refund().await;
            return Err(with_model(err));
        }
    }

    if !reserves_first {
        reservation = crate::quota::enforce_rate_limit(state, snapshot, auth, Some(&model_rl))
            .await
            .map_err(&with_model)?;
    }
    plan.reserve_group(state, snapshot, auth, &mut reservation)
        .await
        .map_err(&with_model)?;

    let now = created_ts();

    // Ensemble path: fan the request out to the panel + judge instead of
    // dispatching a single upstream. Branches here — after the single
    // entry-level rate-limit reservation, before the streaming/failover
    // machinery — because an ensemble entry has no provider/provider_key_id
    // and no `routing.targets`, so the attempt loop below does not apply to
    // it. `dispatch_ensemble` owns the fan-out, judge synthesis, output
    // guardrail, token commit, and per-sub-call telemetry.
    if virtual_entry.value.is_ensemble() {
        return Box::pin(dispatch_ensemble(
            state,
            auth,
            snapshot,
            &virtual_entry,
            req.value(),
            request_id,
            now,
            reservation,
            &resolved_chain,
            &applied_guardrails,
            audit_out,
            bypass_reason,
            &model_id,
            &auth.entry.id,
            client,
            redactions_out.clone(),
            monitor_hits_out.clone(),
        ))
        .await;
    }

    // Streaming path (#554): walk the target list with first-chunk
    // fallback. For each target we connect, then peek the first stream
    // chunk under the per-chunk read timeout (`stream_timeout`, falling
    // back to `timeout`). A first-chunk failure — connect error, an error
    // chunk, an empty stream, or a read timeout — fails over to the next
    // target before any bytes reach the client, exactly like the
    // non-streaming loop. The peeked chunk is re-prepended so the SSE pump
    // sees the full stream; the wrapper keeps enforcing the read timeout on
    // the remaining chunks, so a mid-stream stall terminates the response
    // (no fallback once the 200 is committed).
    //
    // Boxed when it runs: a request that does not stream carries none of it.
    let streaming = req.is_streaming();
    let mut dispatch_stream = async || -> Result<Success, DispatchFailure> {
        let retry_on_429 = plan.retry_on_429(&virtual_entry.value);
        let fallback_statuses: &[u16] = plan.fallback_statuses(&virtual_entry.value);
        let is_routing_request = crate::dispatch_plan::is_routing_request(&virtual_entry.value);
        let mut stream_routing = RoutingTelemetry::for_request(&virtual_entry.value.display_name)
            .with_trace(client.trace.clone());
        let mut last_err: Option<BridgeError> = None;
        // The un-flattened per-target quota rejection, kept only while it
        // is the loop's LATEST failure: on exhaustion it is surfaced
        // instead of its flattened BridgeError twin so the 429 keeps the
        // structured `error.policy` attribution (AISIX-Cloud#892).
        let mut last_reserve_reject: Option<ProxyError> = None;

        struct StreamWin {
            wire: Wire,
            model: aisix_core::Model,
            /// Snapshot id of the winning target — the emitted event's
            /// `model_id` (AISIX-Cloud#790). Equals the requested
            /// entry's id for direct (non-routing) requests.
            target_id: String,
            provider_lc: String,
            pk_id: String,
            upstream: Upstream,
            idx: u32,
            kind: &'static str,
            /// When this attempt began. The end-of-stream UsageEvent
            /// reports `attempt_started.elapsed()` so `latency_ms` covers
            /// this attempt alone, matching the failed-attempt events and
            /// the non-streaming winner (#655 contract in `usage.rs`).
            attempt_started: Instant,
            in_flight: crate::health::InFlightGuard,
        }
        let mut won: Option<StreamWin> = None;
        // The winning target's own model-layer reservation (routing dispatch
        // only) — folded into `reservation` after the loop so the stream hold
        // and post-stream token accounting cover the member's limits too
        // (AISIX-Cloud#1087).
        let mut won_member_reservation: Option<aisix_ratelimit::MultiReservation> = None;
        let requested_model = req.model().to_owned();
        let mut target_gate = crate::quota::TargetGate::new(
            plan.quota_parent(&virtual_entry),
            &requested_model,
            credential_surface,
        );

        'targets: for (target_idx, attempt) in attempt_models.iter().enumerate() {
            let model = &attempt.model;
            let (provider, pk_entry, target) =
                match resolve_target(state, snapshot, model, native_body.as_ref()) {
                    Ok(resolved) => resolved,
                    Err(err) => {
                        record_unusable_target(
                            state,
                            &mut stream_routing,
                            request_id,
                            attempt,
                            is_routing_request,
                            fallback_statuses,
                            &err,
                        );
                        last_reserve_reject = None;
                        last_err = Some(err);
                        continue 'targets;
                    }
                };

            // Streaming deadline (#554): bound the connect by the effective
            // stream timeout; the read-timeout wrapper below enforces the
            // same budget on the first and subsequent chunks.
            let mut ctx = crate::dispatch::bridge_ctx(
                request_id,
                &attempt.id,
                Arc::new(model.clone()),
                &pk_entry.id,
                Arc::new(pk_entry.value.clone()),
                Some(client),
            );
            // Effective streaming budget, resolved target → group →
            // `upstream.stream_timeout_ms`/`timeout_ms`. Used for the
            // connect deadline (above) AND the per-chunk read timeout +
            // first-chunk peek below, so the budget is applied
            // consistently.
            let timeouts = plan.timeouts(model, &virtual_entry.value, state.default_timeouts);
            let stream_budget = timeouts.stream;
            if let Some(d) = stream_budget {
                ctx = ctx.with_deadline(d);
            }
            // A bridge that has to answer this streaming request with a
            // non-streaming upstream leg (the structured-output tool
            // route) measures that leg against the end-to-end budget,
            // not against the per-chunk one set above.
            ctx = ctx.with_non_streaming_deadline(timeouts.request);

            // How many times to re-hit the SAME target (with backoff) on a
            // retryable failure before failing over to the next one.
            // Resolved per target, not once per request: the budget belongs
            // to the upstream being hit, so a group may mix a target that
            // tolerates three retries with one that tolerates none.
            // Streaming used to skip `retries` entirely (AISIX-Cloud#1119);
            // a direct model used to be pinned at zero because the knob only
            // existed on the group.
            let budget = crate::routing::effective_retries(
                model,
                plan.group_retries(&virtual_entry.value),
                state.default_retries,
                target_idx + 1 < attempt_models.len(),
            );

            for attempt_idx in 0..=budget.attempts {
                let target_model = if is_routing_request {
                    model.display_name.clone()
                } else {
                    String::new()
                };
                let attempt_target = crate::attempt::AttemptTarget {
                    display_name: &model.display_name,
                    target_model: &target_model,
                    model_id: &attempt.id,
                };
                let (idx, kind) =
                    stream_routing.begin_attempt(&state.runtime_status, attempt_target);
                // Check budget and rate limits before contacting this target.
                let member_reservation = match target_gate
                    .reserve(
                        state,
                        snapshot,
                        auth,
                        &mut reservation,
                        &model.display_name,
                        &attempt.id,
                        model,
                        client,
                    )
                    .await
                {
                    Ok(r) => {
                        last_reserve_reject = None;
                        r
                    }
                    Err(e) => {
                        stream_routing.record_admission_refusal(
                            state,
                            (idx, kind),
                            attempt_target,
                            &pk_entry.id,
                            &e,
                        );
                        if matches!(
                            e,
                            ProxyError::RateLimit(_) | ProxyError::PolicyRateLimit { .. }
                        ) {
                            last_err = Some(BridgeError::upstream_status_with_retry_after(
                                429,
                                format!(
                                    "routing target {:?} is over its model rate limit: {e}",
                                    model.display_name
                                ),
                                crate::quota::retry_after_of(&e).map(Duration::from_secs),
                            ));
                        }
                        last_reserve_reject =
                            Some(crate::quota::sooner_refusal(last_reserve_reject, e));
                        continue 'targets;
                    }
                };
                let attempt_started = Instant::now();
                // least_busy: this target counts as in-flight from here on. The
                // winner's guard moves into the on_complete closure, like
                // `stream_concurrency_hold`, so the count stays raised until
                // the stream completes or is cancelled.
                let in_flight = state.runtime_status.begin_in_flight(&attempt.id);
                // Connect, then — only when a streaming budget is configured
                // ON THE RESOURCES — peek the first chunk so a slow or
                // erroring first token fails over before the 200 is
                // committed. The deployment-default budget does not peek
                // (see `TimeoutBudget::stream_configured`): it stays a read
                // timeout, so the 200 commits directly and the SSE
                // heartbeats cover the wait for the first token. The
                // read-timeout wrapper is a no-op when the budget is None.
                let attempt_stream: Result<Upstream, BridgeError> =
                    // Mapped per attempt and handed over by value: a rewritten
                    // request is a whole-request copy, which the bridge drops
                    // once it has built the wire body rather than keeping it
                    // for the upstream wait.
                    match crate::headroom::scope(
                        crate::headroom::Attempt {
                            state,
                            snapshot,
                            client,
                            auth,
                            target_gate: &target_gate,
                            model,
                            model_id: &attempt.id,
                            provider_key_id: &pk_entry.id,
                            reservations: [Some(&reservation), member_reservation.as_ref()],
                            streaming: true,
                        }
                        .bind(headroom.as_ref()),
                        target.chat_stream(req, &ctx,
                            (target.wire(client) == Wire::OpenAi
                                && resolved_chain.is_empty()
                                && content_cap.is_none()).then_some(now),
                        ),
                    ).await {
                        Err(e) => Err(e),
                        Ok(up) => {
                            let up = up.with_read_timeout(stream_budget);
                            if timeouts.stream_configured {
                                // The peeked chunk goes back in front, so the
                                // relay sees the whole stream (and records TTFT
                                // on it); the wrapper keeps enforcing the read
                                // timeout on the rest.
                                crate::token_estimate::first_chunk_recorded_on_cancel(
                                    attempt_started,
                                    crate::token_estimate::RateCommit::new(
                                        &state.limiter,
                                        [Some(&reservation), member_reservation.as_ref()],
                                        chat_committed_tokens,
                                    ),
                                    up.peek(),
                                )
                                .await
                            } else {
                                Ok(up.feed_first_chunk_latency(state, &attempt.id, attempt_started))
                            }
                        }
                    };
                let latency_ms = crate::attempt::measured_ms(attempt_started.elapsed());
                match attempt_stream {
                    Ok(upstream) => {
                        state.health.record_success(&model.display_name);
                        state.runtime_status.mark_healthy(&attempt.id);
                        // Feed the least_latency EWMA with the time to the
                        // first chunk, awaited above; a stream that was not
                        // peeked feeds it itself.
                        if timeouts.stream_configured {
                            state.runtime_status.record_latency(&attempt.id, latency_ms);
                        }
                        stream_routing.record(
                            state,
                            AttemptRecord {
                                index: idx,
                                kind,
                                target_model,
                                target_model_id: attempt.id.clone(),
                                provider_key_id: pk_entry.id.clone(),
                                status: 200,
                                success: true,
                                error_class: String::new(),
                                error_message: String::new(),
                                latency_ms,
                                dispatched: true,
                                request_error: false,
                            },
                        );
                        won = Some(StreamWin {
                            wire: target.wire(client).for_attempt(&ctx),
                            model: model.clone(),
                            target_id: attempt.id.clone(),
                            provider_lc: provider.to_ascii_lowercase(),
                            pk_id: pk_entry.id.clone(),
                            upstream,
                            idx,
                            kind,
                            attempt_started,
                            in_flight,
                        });
                        won_member_reservation = member_reservation;
                        break 'targets;
                    }
                    Err(err) => {
                        // Released before the backoff, which has no request
                        // at the target.
                        drop(in_flight);
                        target_gate
                            .settle_failed(
                                &reservation,
                                member_reservation,
                                crate::attempt::spent_a_request(&err),
                            )
                            .await;
                        stream_routing.record(
                            state,
                            AttemptRecord {
                                index: idx,
                                kind,
                                target_model,
                                target_model_id: attempt.id.clone(),
                                provider_key_id: pk_entry.id.clone(),
                                status: err.http_status(),
                                success: false,
                                error_class: routing_error_class(&err).to_string(),
                                error_message: attempt_error_message(&err),
                                latency_ms,
                                dispatched: err.reached_upstream(),
                                request_error: crate::attempt::names_a_request_error(&err),
                            },
                        );
                        let retryable = is_retryable(&err, retry_on_429, fallback_statuses);
                        let moves_on = retryable || crate::routing::target_misconfigured(&err);
                        crate::routing::log_attempt_failure(
                            request_id,
                            &model.display_name,
                            attempt_idx + 1,
                            &err,
                            moves_on,
                            fallback_statuses,
                        );
                        if retryable && !crate::attempt::names_a_request_error(&err) {
                            state.health.record_failure(&model.display_name);
                        }
                        if let Some((ttl, reason)) =
                            decide_cooldown(&err, attempt.model.cooldown.as_ref())
                        {
                            state.runtime_status.mark_cooldown(&attempt.id, ttl, reason);
                        }
                        let retry_after = crate::routing::retry_after_hint(&err);
                        // An unconfigured budget does not spend itself on a
                        // timeout — see `RetryBudget::covers`. Fail-over is
                        // unaffected: the outer loop still moves on.
                        let budget_covers = budget.covers(&err);
                        last_reserve_reject = None;
                        last_err = Some(err);
                        if !moves_on {
                            break 'targets;
                        }
                        if !retryable || attempt_idx == budget.attempts || !budget_covers {
                            break;
                        }
                        // Upstream `Retry-After` when it gave one, else
                        // exponential backoff + jitter, before re-hitting the
                        // SAME target (#788 P2); cross-target fail-over (the
                        // outer loop) stays immediate.
                        let backoff =
                            crate::routing::retry_backoff((attempt_idx + 1) as u32, retry_after);
                        tracing::debug!(
                            target_model = %model.display_name,
                            next_attempt = attempt_idx + 2,
                            backoff_ms = backoff.as_millis() as u64,
                            "backing off before same-target retry",
                        );
                        tokio::time::sleep(backoff).await;
                    }
                }
            }
        }

        let Some(won) = won else {
            target_gate.refund_unserved(&mut reservation).await;
            // When the loop's LAST failure was a per-target quota
            // rejection, surface the un-flattened ProxyError: same 429 +
            // Retry-After as the BridgeError twin, plus the structured
            // `error.policy` attribution (AISIX-Cloud#892).
            if let Some(e) = last_reserve_reject {
                return Err(with_model(e).with_routing(stream_routing));
            }
            let err = last_err.unwrap_or_else(|| {
                BridgeError::Config("streaming routing exhausted with no targets".into())
            });
            return Err(with_model(ProxyError::Bridge(err)).with_routing(stream_routing));
        };
        let StreamWin {
            wire,
            model,
            target_id: winner_target_id,
            provider_lc: provider,
            pk_id,
            upstream,
            idx: winner_idx,
            kind: winner_kind,
            attempt_started: winner_attempt_started,
            in_flight: in_flight_hold,
        } = won;
        let model = &model;
        // Hold concurrency for the stream's full lifetime instead of
        // releasing it at handler return. RPM was already counted by
        // pre_commit; TPM is updated retroactively on stream-end by
        // `add_tokens_post_stream`. The borrow-based reservation can't be
        // carried into the stream, so convert it into an owned guard that
        // releases the permit(s) on drop — i.e. when the stream completes
        // or is cancelled (the guard is moved into the on_complete closure,
        // which the CompleteOnDrop guard fires on both paths). Pre-fix the
        // permit was released here, letting a key capped at N run far more
        // than N simultaneous streams (#450).
        //
        // Fold the winning target's model-layer reservation in first, so the
        // stream hold keeps its concurrency slot(s) and `post_stream_keys`
        // bills its TPM/TPD at stream end too (AISIX-Cloud#1087).
        if let Some(member) = won_member_reservation.take() {
            reservation.merge(member);
        }
        let post_stream_keys = reservation.keys();
        let tail = StreamTail::new(
            &state.livez,
            (
                std::mem::take(&mut reservation).into_stream_hold(),
                in_flight_hold,
            ),
        );
        let tail_c = tail.clone();
        // Capture everything the stream-completion callback needs so
        // it can fire `emit_usage_event` once the terminal SSE chunk
        // has yielded its `usage` block. Telemetry emission has to
        // wait until end-of-stream because OpenAI / Anthropic only
        // populate `usage` on the last chunk; emitting at handler
        // return (the non-streaming path's spot) would record zeros.
        let limiter = Arc::clone(&state.limiter);
        let state_for_telem = state.clone();
        let metrics_for_stream = state.metrics.clone();
        let request_id_for_telem = request_id.to_string();
        // AISIX-Cloud#790: the per-attempt event carries the winning
        // TARGET's id, not the group's — pricing resolves against the
        // target. (Equal for direct models.)
        let model_id_for_telem = winner_target_id;
        let api_key_id_for_telem = auth.entry.id.clone();
        let team_id_for_metrics = auth.key().team_id.clone();
        let user_id_for_metrics = auth.key().user_id.clone();
        let provider_for_metrics = provider.to_ascii_lowercase();
        let model_for_metrics = req.model().to_owned();
        // Latency histograms label with the BOUNDED model (emit-chokepoint
        // rule): a wildcard-served alias must not mint per-suffix series.
        let (bounded_model_for_metrics, bounded_upstream_for_metrics) = {
            let (m, u) = crate::usage_attr::metric_model_label_pair(
                snapshot,
                req.model(),
                model.upstream_model().unwrap_or("unknown"),
            );
            (m.into_owned(), u.into_owned())
        };
        let user_name_for_metrics = auth.user_name().map(str::to_owned);
        let api_key_name_for_metrics = auth.api_key_name().map(str::to_owned);
        let team_name_for_metrics = auth.team_name().map(str::to_owned);
        // Captured for the stream-end telemetry closure so
        // emit_usage_event can look up `telemetry_tags` for per-PK
        // attribution (#302 M17 / AISIX-Cloud#436). The metrics
        // variant above is `&str`-scoped to inner scopes that consume
        // it as a borrow; the telem variant is owned for the move
        // into the on_complete closure.
        let provider_key_id_for_telem = pk_id.clone();
        let upstream_model_for_metrics = model.upstream_model().unwrap_or("unknown").to_string();
        let bypass_reason_for_telem = bypass_reason.clone().unwrap_or_default();
        // Applied guardrail set (#379), owned for the move into on_complete so
        // the streamed-response telemetry event records which guardrails ran.
        let applied_guardrails_for_telem = applied_guardrails.clone();
        // Same line, same reason: the chain does not survive into the
        // on_complete closure, so the audit handle is cloned here and read
        // at stream end — where the held-back output hook has just recorded
        // whatever it masked (AISIX-Cloud#1330 / #1024).
        let audit_for_telem = audit_out.clone();
        // Input-side PII mask counts (#932), captured before the stream so
        // the end-of-stream event merges them with the output-side counts
        // accumulated in `comp.redacted_entity_counts`.
        let input_redactions_for_telem = redactions_out.clone();
        // Input-side monitor hits (AISIX-Cloud#562), merged with the
        // output-side hits accumulated in `comp.monitor_hits`.
        let input_monitor_hits_for_telem = monitor_hits_out.clone();
        // Downstream client attribution (#492) moved into the on_complete
        // closure so streamed responses log the same IP/UA as non-streaming.
        let client_for_telem = client.clone();
        // Per-attempt target name for the on_complete winner event. The
        // real per-attempt RoutingTelemetry was accumulated by the
        // fallback loop above (`stream_routing`).
        let attempt_model_for_telem = if is_routing_request {
            model.display_name.clone()
        } else {
            String::new()
        };
        // Per #204: pass the resolved guardrail chain so the streaming
        // path can run output guardrails at end-of-stream
        // (buffer-then-check). Mirrors the non-streaming
        // `resolved_chain.check_output(...)` call site below.
        //
        // Fast-path: skip the context entirely when the resolved chain
        // for this request is empty (no attachment matched). When `None`,
        // `build_sse_stream` skips per-chunk accumulation — both noise on
        // the hot path for the dominant guardrail-free deployment.
        let stream_guardrail = if resolved_chain.is_empty() {
            None
        } else {
            Some(StreamGuardrailContext {
                chain: Arc::clone(&resolved_chain),
                capture_chain: capture_chain.clone(),
                model_name: req.model().to_owned(),
            })
        };
        // Capture the prompt for content-capturing exporters; the response is
        // assembled inside the stream into `comp.response_text`. Both gated on
        // `content_cap` (None on the common content-free path).
        let captured_prompt_for_telem = captured_prompt.clone();
        // #790: the bridge sets `stream_options.include_usage` on every
        // streaming upstream leg, whatever the client sent — the usage that
        // produces is for the gateway's own accounting. It reaches the
        // client only when the client itself asked for usage.
        let client_requested_usage = req.include_usage();
        // Token-estimation fallback context (AISIX-Cloud#1074): the
        // request is copied here because the stream owns it until an
        // end-of-stream Drop — where the borrow is long gone. Tokenized
        // only if the upstream never reports usage.
        let estimator = crate::token_estimate::Estimator::new(
            &upstream_model_for_metrics,
            crate::headroom::final_prompt(|| req.prompt(PromptInput::chat_text)),
        );
        let on_complete = move |comp: StreamCompletion| {
            // Rate-limit accounting (TPM cap) for all layers.
            for key in &post_stream_keys {
                limiter.add_tokens_post_stream(key, comp.token_charge());
            }
            if let Some(failure) = &comp.failure {
                failure.count_against(
                    &state_for_telem,
                    &model_id_for_telem,
                    winner_attempt_started,
                );
            }
            // A stream can outlive several config generations, so the
            // terminal emits read a FRESH snapshot rather than the one
            // the request started on (#941) — one load and one
            // ProviderKey lookup for the usage event, `record_usage`
            // and the TTFT labels below, which each used to do their
            // own.
            let snap = state_for_telem.snapshot.load();
            let pk = crate::usage_attr::ResolvedPk::resolve(&snap, &provider_key_id_for_telem)
                .for_attempt(&model_id_for_telem);
            // A stream the consumer abandoned mid-flight is reported as
            // 499, one an upstream error ended as that error's status —
            // on the usage event and on every latency histogram below.
            let terminal_status = stream_terminal_status(&comp);
            let stream_error =
                crate::attempt::stream_error_fields(comp.refusal.as_ref(), comp.failure.as_ref());
            // Telemetry: emit with the actual upstream-reported counts.
            emit_usage_event(
                &state_for_telem,
                &snap,
                &pk,
                &request_id_for_telem,
                &model_id_for_telem,
                &model_for_metrics,
                &api_key_id_for_telem,
                // The upstream work still happened, so the event is
                // emitted however the stream ended — only its outcome
                // differs.
                terminal_status,
                // Scoped to the winning attempt, not the request: the
                // failed attempts before it emit their own events and
                // `started` would double-count them (plus the pre-dispatch
                // work and the retry backoff). The access log keeps the
                // request-level figure.
                crate::attribution::stream_elapsed(winner_attempt_started),
                comp.prompt_tokens,
                comp.completion_tokens,
                UsageExtras {
                    cached_prompt_tokens: comp.cached_prompt_tokens,
                    cache_write_tokens: comp.cache_write_tokens,
                    modality: comp.modality,
                    cache_creation_ttl: comp.cache_creation_ttl,
                    reasoning_tokens: comp.reasoning_tokens,
                    upstream_total_tokens: comp.upstream_total_tokens.unwrap_or(0),
                    reasoning_folded_into_completion: comp.reasoning_folded_into_completion,
                    cache_creation_tokens: comp.cache_creation_tokens,
                    cache_read_tokens: comp.cache_read_tokens,
                    usage_estimated: comp.usage_estimated,
                    estimated_counts: comp.estimated_counts,
                    provider_request_id: comp.provider_request_id,
                    provider_model_version: comp.provider_model_version,
                    service_tier: comp.service_tier,
                    finish_reason: comp.finish_reason,
                    // Per #204 audit H1: merge input-side bypass
                    // (`bypass_reason_for_telem` captured before
                    // the upstream stream started) with the
                    // output-side bypass observed at end-of-stream
                    // (`comp.bypass_reason`). First-bypass-wins,
                    // matching the non-streaming convention.
                    bypass_reason: if !bypass_reason_for_telem.is_empty() {
                        bypass_reason_for_telem
                    } else {
                        comp.bypass_reason
                    },
                    // TODO(streaming-cache): when streaming responses
                    // become cacheable, this constant `Disabled` will
                    // silently mis-bucket cached streamed responses.
                    // Propagate the dispatch path's `cache_status`
                    // local at that point. Tracking issue to be filed
                    // alongside the streaming-cache implementation.
                    cache_status: CacheStatus::Disabled.as_str().to_string(),
                    cache_hit_layer: String::new(),
                    cache_similarity: None,
                    cache_hit_saved_input_tokens: 0,
                    cache_hit_saved_output_tokens: 0,
                    upstream_ttft_ms: comp.upstream_ttft_ms,
                    downstream_latency_ms: comp.downstream_latency_ms,
                    // #554: the winning attempt may be a fallback target,
                    // not the initial one — record the real index/kind.
                    attempt_index: winner_idx,
                    attempt_kind: winner_kind.to_string(),
                    attempt_model: attempt_model_for_telem.clone(),
                    error_class: stream_error.0.clone(),
                    error_message: stream_error.1.clone(),
                    applied_guardrails: applied_guardrails_for_telem.clone(),
                    redacted_entity_counts: {
                        let mut merged = input_redactions_for_telem.clone();
                        crate::redact::merge_counts(&mut merged, comp.redacted_entity_counts);
                        merged
                    },
                    guardrail_monitor_hits: {
                        let mut merged = input_monitor_hits_for_telem.clone();
                        merged.extend(comp.monitor_hits);
                        merged
                    },
                },
                comp.guardrail_blocked,
                &client_for_telem,
                // Prompt captured up front, response assembled across the
                // stream into `comp.response_text`; both gated on the cap.
                captured_prompt_for_telem.map(|request| request.answered(&comp.response_text)),
                // The stream's Drop-guard emit IS the request's end —
                // body EOF or client drop.
                /* terminal */
                true,
                /* dispatched */ true,
                &audit_for_telem,
            );
            // #1002: comp.total_tokens is the cache-inclusive total (an
            // Anthropic upstream bridged to an OpenAI-shape client folds
            // cache tokens into total_tokens per #679).
            crate::request_metrics::record_usage(
                &state_for_telem,
                client_for_telem.endpoint,
                crate::request_metrics::Caller {
                    api_key_id: &api_key_id_for_telem,
                    api_key_name: api_key_name_for_metrics.as_deref().unwrap_or("unknown"),
                    team_id: team_id_for_metrics.as_deref().unwrap_or("unknown"),
                    team_name: team_name_for_metrics.as_deref().unwrap_or("unknown"),
                    user_id: user_id_for_metrics.as_deref().unwrap_or("unknown"),
                    user_name: user_name_for_metrics.as_deref().unwrap_or("unknown"),
                },
                crate::request_metrics::Upstream {
                    provider: &provider_for_metrics,
                    model: &model_for_metrics,
                    upstream_model: &bounded_upstream_for_metrics,
                    pk: pk.labels(),
                    stream: true,
                    // The serving target is fixed once the stream
                    // commits, so fallback attribution is the
                    // pre-stream winner's attempt kind.
                    is_fallback: winner_kind == "fallback",
                },
                crate::request_metrics::Tokens {
                    input: comp.prompt_tokens,
                    output: comp.completion_tokens,
                    total: comp.total_tokens.min(u64::from(u32::MAX)) as u32,
                    cached: comp.cached_prompt_tokens,
                    cache_read: comp.cache_read_tokens,
                    cache_creation: comp.cache_creation_tokens,
                    client_type: client_for_telem.client_type(),
                },
            );
            metrics_for_stream.record_ttft(
                LatencyLabels {
                    endpoint: client_for_telem.endpoint,
                    model: &bounded_model_for_metrics,
                    provider: &provider_for_metrics,
                    status: terminal_status,
                    streaming: true,
                    details: UsageLabels {
                        endpoint: client_for_telem.endpoint,
                        inbound_protocol: crate::inbound_protocol_for_endpoint(
                            client_for_telem.endpoint,
                        ),
                        upstream_protocol: pk.labels().protocol(),
                        provider: &provider_for_metrics,
                        model: &bounded_model_for_metrics,
                        upstream_model: &bounded_upstream_for_metrics,
                        provider_key_id: pk.labels().id(),
                        provider_key_name: pk.labels().name(),
                        api_key_id: &api_key_id_for_telem,
                        api_key_name: api_key_name_for_metrics.as_deref().unwrap_or("unknown"),
                        team_id: team_id_for_metrics.as_deref().unwrap_or("unknown"),
                        team_name: team_name_for_metrics.as_deref().unwrap_or("unknown"),
                        user_id: user_id_for_metrics.as_deref().unwrap_or("unknown"),
                        user_name: user_name_for_metrics.as_deref().unwrap_or("unknown"),
                    },
                },
                Duration::from_millis(u64::from(comp.upstream_ttft_ms)),
                Duration::from_millis(u64::from(comp.downstream_latency_ms)),
            );
            // Release the concurrency permit(s) now that the stream has
            // completed (or was cancelled). on_complete is fired by the
            // CompleteOnDrop guard on both paths, so the permit is held
            // for the stream's full lifetime and never leaked (#450).
            // The least_busy in-flight count has the same lifetime.
            tail_c.release();
        };
        let answer_finish = AnswerFinish::for_request(req.model(), req.extra("n"));
        let response = match upstream {
            Upstream::Chunks(upstream) => {
                let upstream = if wire == Wire::OpenAi {
                    crate::responses_upstream::seal_stream(upstream, envelope_key.clone())
                } else {
                    upstream
                };
                let upstream = crate::answer_finish::complete_events(upstream, answer_finish);
                let sse_stream = build_sse_stream(
                    wire,
                    upstream,
                    now,
                    stream_guardrail,
                    started,
                    winner_attempt_started,
                    req.model().to_owned(),
                    content_cap,
                    client_requested_usage,
                    // Single upstream: nothing pre-incurred, so no usage to fold in.
                    None,
                    Some(estimator),
                    tail,
                    on_complete,
                );
                let mut response = Sse::new(sse_stream);
                if let Some(d) = crate::sse_keepalive::interval() {
                    response = response.keep_alive(wire.keep_alive(d));
                }
                response.into_response()
            }
            Upstream::Native(frames) => {
                let relay = build_native_relay(
                    complete_frames(frames, answer_finish.clone()),
                    answer_finish,
                    stream_guardrail,
                    started,
                    winner_attempt_started,
                    content_cap,
                    Some(estimator),
                    tail,
                    on_complete,
                );
                let mut response = Response::new(axum::body::Body::from_stream(
                    crate::sse_keepalive::with_gemini_heartbeat(
                        relay,
                        crate::sse_keepalive::interval(),
                    ),
                ));
                response.headers_mut().insert(
                    axum::http::header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream"),
                );
                response.headers_mut().insert(
                    axum::http::header::CACHE_CONTROL,
                    HeaderValue::from_static("no-cache"),
                );
                response
            }
        };
        Ok(Success {
            response,
            provider: provider.to_ascii_lowercase(),
            model_id: model_id.clone(),
            // Token totals are populated on the SSE stream's terminal
            // chunk and forwarded into telemetry from on_complete; the
            // top-level handler skips its own `emit_usage_event` for
            // streaming via `telemetry_handled_by_stream` below.
            prompt_tokens: None,
            usage_estimated: false,
            estimated_counts: Default::default(),
            completion_tokens: None,
            total_tokens: None,
            cached_prompt_tokens: 0,
            cache_write_tokens: None,
            modality: Default::default(),
            cache_creation_ttl: Default::default(),
            reasoning_tokens: 0,
            upstream_total_tokens: 0,
            reasoning_folded_into_completion: 0,
            cache_creation_tokens: 0,
            cache_read_tokens: 0,
            provider_request_id: String::new(),
            provider_model_version: String::new(),
            service_tier: None,
            provider_key_id: pk_id.clone(),
            upstream_model: model.upstream_model().unwrap_or("unknown").to_string(),
            finish_reason: String::new(),
            bypass_reason: bypass_reason.clone(),
            // Streaming responses aren't cached at this layer — see
            // crates/aisix-cache/src/lib.rs. Always surface as
            // `disabled` on the streaming path.
            cache_status: CacheStatus::Disabled,
            cache_hit_layer: None,
            cache_similarity: None,
            cache_hit_saved_input_tokens: 0,
            cache_hit_saved_output_tokens: 0,
            telemetry_handled_by_stream: true,
            // #554: the served target is whichever one won the first-chunk
            // race (may be a fallback). The helper enforces the
            // "direct model → None" rule consistently with the
            // non-streaming and cache paths.
            served_by_target: served_by_target_for_routing(
                is_routing_request,
                Some(model.display_name.clone()),
            ),
            served_by_route: semantic_route.clone(),
            routing: stream_routing,
            // Streaming content capture lands in C3b.
            captured_content: None,
        })
    };
    if streaming {
        return Box::pin(dispatch_stream()).await;
    }

    // Policy gate (Stage 3): the cache is only consulted when at
    // least one enabled `CachePolicy` in the snapshot has an
    // `applies_to` clause that matches THIS request. cp-api owns
    // the policy CRUD surface (`/api/environments/:env/cache_policies`,
    // see Stage 1); kine fans out the rows; the loader populates
    // `snapshot.cache_policies` (see aisix-etcd). Stage 4 will add
    // per-policy `ttl_seconds` propagation into the cache backend.
    //
    // Among the enabled policies whose `parsed_applies_to()` accepts
    // (req.model, auth.entry.id), one naming a model or a key goes before
    // one for every request, then the lowest id. We grab the WHOLE
    // matching entry (not just `any`) so the backend selection and the
    // post-call write below can use that policy's `backend` and
    // `ttl_seconds`.
    let matched_policy = snapshot
        .cache_policies
        .entries()
        .into_iter()
        .filter(|entry| !bypass_chat_cache && entry.value.enabled)
        .filter_map(|entry| {
            let applies_to = entry.value.parsed_applies_to(snapshot);
            let matches = applies_to.matches(req.model(), &auth.entry.id)
                // A wildcard row is addressed by the names it serves.
                || matches!(
                    &applies_to,
                    aisix_core::models::AppliesTo::Model(name)
                        if snapshot.models.get_by_name(name)
                            .is_some_and(|row| row.id == virtual_entry.id)
                );
            matches.then(|| (applies_to == aisix_core::models::AppliesTo::All, entry))
        })
        .min_by(|(a_all, a), (b_all, b)| a_all.cmp(b_all).then_with(|| a.id.cmp(&b.id)))
        .map(|(_, entry)| entry);

    // #519 B.8: the matched policy's `backend` selects the cache
    // instance. `memory` always resolves; `redis` resolves only when
    // the deployment configured `cache.redis` — otherwise caching is
    // INACTIVE for this request (`cache_status = disabled`, warn once
    // per policy inside `for_policy_backend`). Never fall back to
    // node-local memory: the operator asked for a shared cache, and a
    // silent memory stand-in would serve per-node answers while the
    // dashboard claims redis semantics.
    let policy_cache: Option<Arc<dyn Cache>> = match (matched_policy.as_ref(), state.cache.as_ref())
    {
        (Some(entry), Some(backends)) => backends
            .for_policy_backend(entry.value.backend, &entry.id, &entry.value.name)
            .cloned(),
        _ => None,
    };
    // Which backend's degradation the gate is reporting on. See
    // `note_cache_failed`.
    let policy_backend = matched_policy.as_ref().map(|entry| entry.value.backend);
    let matched_policy_ttl = policy_cache
        .as_ref()
        .and(matched_policy.as_ref())
        .map(|entry| Duration::from_secs(u64::from(entry.value.ttl_seconds)));

    // Per-request bypass: standard `Cache-Control` request directives.
    // `no-cache` skips the read path (both layers) but still refreshes
    // the stored entry on success; `no-store` suppresses the writes.
    let cc = cache_control_directives(client.headers.as_ref());

    // Cache lookup keyed on the *virtual* model name so a re-request
    // hits the cache regardless of which target served the original,
    // scoped by the matched policy (id + purge generation) and — under
    // `scope: api_key` — by the caller, so entries never leak across
    // policies, purges, or callers.
    let cache_key_full = match (policy_cache.as_ref(), matched_policy.as_ref()) {
        (Some(_), Some(entry)) => {
            let scope_api_key = match entry.value.scope {
                CacheScope::ApiKey => Some(auth.entry.id.as_str()),
                CacheScope::Env => None,
            };
            Some(
                CacheKey::from_request(req.value())
                    .with_scope(&entry.id, entry.value.purge_generation, scope_api_key)
                    .with_context_compression(headroom.as_ref().map(|p| p.cache_key.as_str())),
            )
        }
        _ => None,
    };
    let cache_key = cache_key_full.as_ref().map(|k| k.fingerprint());
    let cache_scope_fp = cache_key_full.as_ref().map(|k| k.scope_fingerprint());

    let cache_status = if policy_cache.is_some() {
        if cc.no_cache {
            CacheStatus::Bypass
        } else {
            CacheStatus::Miss
        }
    } else {
        CacheStatus::Disabled
    };

    // Semantic (L2) context — present only when the matched policy
    // carries a `semantic` block, its backend has a semantic store, and
    // this request is embeddable (all-text messages). Absent, the
    // policy runs exact-only.
    let semantic_gate: Option<SemanticGateCtx> =
        match (matched_policy.as_ref(), cache_key_full.as_ref()) {
            (Some(entry), Some(key_full)) => entry.value.semantic.as_ref().and_then(|cfg| {
                let store = state
                    .cache
                    .as_ref()?
                    .semantic_for_policy_backend(entry.value.backend, &entry.id, &entry.value.name)?
                    .clone();
                let text = semantic_prompt_text(req.value())?;
                let embedding_model = aisix_core::models::resolve_model_ref(
                    snapshot,
                    &cfg.embedding_model,
                    cfg.embedding_model_id.as_deref(),
                );
                let embed_entry = match snapshot.models.get_by_name(&embedding_model) {
                    Some(e) if e.value.is_embedding() => e.clone(),
                    other => {
                        // A stable config error, not a per-request one:
                        // log once per policy, count every request.
                        if state
                            .cache
                            .as_ref()
                            .is_some_and(|c| c.semantic_resolve_warn_once(&entry.id))
                        {
                            tracing::warn!(
                                target: "aisix::cache",
                                policy_name = %entry.value.name,
                                embedding_model = %embedding_model,
                                found = other.is_some(),
                                "cache policy references a missing or non-embedding \
                                 embedding_model; semantic matching is skipped until \
                                 the reference resolves",
                            );
                        }
                        state
                            .metrics
                            .record_cache_semantic_embed_failure(&entry.value.name, "resolve");
                        return None;
                    }
                };
                let dims = embed_entry
                    .value
                    .embedding
                    .as_ref()
                    .map(|e| e.dimensions)
                    .unwrap_or(0);
                // Partition = scope fingerprint + embedding model
                // identity (resource id, upstream model name, and
                // dimensions — the upstream name catches an in-place
                // `model_name` edit that keeps id + dims): see the
                // `SemanticGateCtx::scope_fp` docs.
                let scope_fp = format!(
                    "{}:{}:{}:{}",
                    key_full.scope_fingerprint(),
                    embed_entry.id,
                    embed_entry.value.model_name.as_deref().unwrap_or(""),
                    dims
                );
                Some(SemanticGateCtx {
                    store,
                    cfg: cfg.clone(),
                    embed_entry,
                    policy_id: entry.id.clone(),
                    policy_name: entry.value.name.clone(),
                    generation: entry.value.purge_generation,
                    scope_fp,
                    text,
                })
            }),
            _ => None,
        };

    // Everything the cache needs from the full key is taken above. It
    // carries a canonical copy of every message — base64 images included —
    // so it must not stay alive across the upstream call below.
    drop(cache_key_full);

    // Handed from the read path (L2 miss) to the write path so a full
    // miss costs exactly one embedding call.
    let mut semantic_embedding: Option<Vec<f32>> = None;

    // Boxed when it runs, like the streaming path.
    let mut answer_from_cache = async |cache: &Arc<dyn Cache>,
                                       key: &String|
           -> Option<Result<Success, DispatchFailure>> {
        let resolved = if cc.no_cache {
            None
        } else {
            resolve_cache_hit(
                state,
                snapshot,
                cache,
                key,
                cache_scope_fp.as_deref().unwrap_or(key.as_str()),
                matched_policy_ttl,
                semantic_gate.as_ref(),
                request_id,
                &mut semantic_embedding,
                policy_backend,
            )
            .await
        };
        // Cached Chat audio can omit its format. Only the winning upstream
        // attempt knows which format it requested for the Gemini media part.
        let resolved = resolved.filter(|(cached, _, _)| {
            native_body.is_none()
                || cached.messages().all(|m| {
                    !m.extra.get("audio").is_some_and(|audio| {
                        audio["data"].is_string() && !audio["format"].is_string()
                    })
                })
        });
        match resolved {
            Some((mut cached, hit_layer, hit_similarity)) => {
                // The request is now answered from the cache and will
                // contact no upstream, whichever way it exits — so correct
                // the target attribution HERE, before the output guardrail
                // below can return a block. Doing it at the success exit
                // left a blocked hit reporting the target the
                // single-candidate pre-flight had written
                // (AISIX-Cloud#1571).
                let entry_model = &virtual_entry.value;
                crate::attribution::note_cache_hit_entry(entry_model, hit_layer.as_str());
                // Counted here too, so a blocked hit is counted as one.
                state.metrics.record_cache_event(
                    matched_policy
                        .as_ref()
                        .map(|e| e.value.name.as_str())
                        .unwrap_or_default(),
                    match hit_layer {
                        CacheHitLayer::Exact => "hit_exact",
                        CacheHitLayer::Semantic => "hit_semantic",
                    },
                );
                std::mem::take(&mut reservation)
                    .commit_tokens(aisix_ratelimit::TokenCharge::NONE)
                    .await;
                // #448: a cache hit is client-visible output just like a
                // fresh upstream response, so it must run output guardrails
                // before being returned — not bypass them. Entries are stored
                // masked (see the write below), but entries written before a
                // rule was added/tightened must still be masked here.
                let cached_verdict = crate::redact::screen_response(
                    resolved_chain.as_ref(),
                    &mut cached,
                    redactions_out,
                    monitor_hits_out,
                    crate::redact::chat_response_whole_text,
                    crate::redact::redact_chat_response,
                )
                .await
                .verdict;
                match cached_verdict {
                    GuardrailVerdict::Block {
                        reason,
                        guardrail_name,
                        unavailable,
                    } => {
                        tracing::warn!(
                            guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                            guardrail_hook = "output",
                            model = %req.model(),
                            reason = %reason,
                            "guardrail blocked cached response",
                        );
                        return Some(Err(with_model(crate::error::guardrail_block_error(
                            "response",
                            guardrail_name.as_deref(),
                            unavailable.as_deref(),
                        ))));
                    }
                    GuardrailVerdict::Bypass { reason } => {
                        if bypass_reason.is_none() {
                            bypass_reason = Some(reason);
                        }
                    }
                    _ => {}
                }
                let prompt = cached.usage.prompt_tokens as u64;
                let completion = cached.usage.completion_tokens as u64;
                let total = cached.usage.total_tokens as u64;
                // Snapshot the cache / reasoning counters BEFORE the
                // value moves into render_response below. Cache hits
                // replay the original upstream's usage — we already
                // paid the cost first time around — so the dashboard's
                // "of which N were cache hits" stat reflects the
                // original event accurately.
                let cached_prompt_tokens = cached.usage.cached_prompt_tokens;
                let cache_write_tokens = cached.usage.cache_write_tokens;
                let modality = cached.usage.modality;
                let cache_creation_ttl = cached.usage.cache_creation_ttl;
                let reasoning_tokens = cached.usage.reasoning_tokens;
                // The replayed body carries it to the caller, so the row
                // reports it too — the exported output message requires it.
                let finish_reason = finish_reason_label(&cached.finish_reason);
                let upstream_total_tokens = cached.usage.upstream_total_tokens;
                let reasoning_folded_into_completion =
                    cached.usage.reasoning_folded_into_completion;
                let cache_creation_tokens = cached.usage.cache_creation_tokens;
                let cache_read_tokens = cached.usage.cache_read_tokens;
                // The model the ORIGINAL upstream reported for this body —
                // the one fact the stored response records about the target
                // that produced it, and the same field the fresh-response
                // path fills from `upstream.model` (AISIX-Cloud#1571).
                // Snapshotted here for the same reason as the counters
                // above: `cached` moves into `render_response` below.
                let producer_model = cached.model.clone();
                // A hit dispatched to nothing, so every target-shaped
                // field here describes the ENTRY the caller addressed and
                // never a target. For a direct model the two coincide:
                // provider / provider_key_id / model_name are static
                // properties of its row, true whether or not a request
                // ever left. For a Model Group they do not exist, and
                // reading them off `attempt_models[0]` — whichever
                // candidate THIS request's strategy happened to rank first
                // — named a target that never ran, and named a different
                // one on every hit of the same entry under `round_robin`
                // (AISIX-Cloud#1571). Which target produced the entry is
                // recorded nowhere, so a group hit reports `unknown`
                // rather than a guess.
                let provider_label = entry_model
                    .provider
                    .as_deref()
                    .map(|p| p.to_ascii_lowercase())
                    .unwrap_or_else(|| "unknown".into());
                let provider_key_id = entry_model
                    .provider_key_id
                    .clone()
                    .unwrap_or_else(|| "unknown".into());
                let upstream_model = entry_model
                    .upstream_model()
                    .unwrap_or("unknown")
                    .to_string();
                // Token-estimation fallback (AISIX-Cloud#1074): a stored
                // response whose original upstream never reported usage
                // replays zeros — fill them like the fresh-response path
                // so hit rows (and their saved-token stats) don't record
                // silent zeros.
                // Every backend keeps which counts the upstream reported, so
                // a reported `0` stands here as it did on the miss.
                let reported = cached.usage.reported;
                let (prompt, completion, total, usage_estimated, estimated_counts) =
                    if reported.prompt_tokens(prompt as u32).is_none()
                        || reported.completion_tokens(completion as u32).is_none()
                    {
                        // Tokenizer encoding for the replayed body: the entry's
                        // own upstream mapping when it has one, and otherwise
                        // the model the STORED response reports — the one fact
                        // the entry holds about the target that produced it. A
                        // group has no mapping of its own, and a candidate's
                        // would be the same guess the block above just stopped
                        // making.
                        let est = crate::token_estimate::Estimator::new(
                            entry_model.upstream_model().unwrap_or(&producer_model),
                            req.prompt(|req| PromptInput::Chat(Box::new(req.clone()))),
                        );
                        let filled = crate::token_estimate::fill_missing_pooled(
                            est,
                            reported.prompt_tokens(prompt as u32),
                            reported.completion_tokens(completion as u32),
                            Some(estimation_output_text(&cached)),
                        )
                        .await;
                        if filled.estimated {
                            let total = crate::usage_attr::total_tokens_with_cache(
                                filled.prompt_tokens,
                                filled.completion_tokens,
                                cache_creation_tokens,
                                cache_read_tokens,
                            );
                            (
                                filled.prompt_tokens as u64,
                                filled.completion_tokens as u64,
                                total,
                                true,
                                filled.counts,
                            )
                        } else {
                            (prompt, completion, total, false, Default::default())
                        }
                    } else {
                        (prompt, completion, total, false, Default::default())
                    };
                let total = cache_inclusive_total(
                    total,
                    prompt.min(u64::from(u32::MAX)) as u32,
                    completion.min(u64::from(u32::MAX)) as u32,
                    cache_creation_tokens,
                    cache_read_tokens,
                );
                // AISIX-Cloud#1074: a hit replaying a body whose original
                // upstream never reported usage answers the client with the
                // same estimate its own usage row gets — the fresh-response
                // exit below does this too, and a hit is not a different
                // kind of answer to the caller.
                let mut cached = cached;
                if usage_estimated {
                    apply_estimated_usage(
                        &mut cached.usage,
                        prompt.min(u64::from(u32::MAX)) as u32,
                        completion.min(u64::from(u32::MAX)) as u32,
                    );
                }
                let wire = Wire::for_target(client, false);
                if wire == Wire::OpenAi {
                    crate::responses_upstream::seal_message(
                        &mut cached.message,
                        envelope_key.as_ref(),
                    );
                }
                let (mut response, captured_content) =
                    wire.unary(now, cached, req.model(), captured_prompt.as_deref());
                if state.expose_debug_headers {
                    response
                        .headers_mut()
                        .insert(CACHE_HEADER, HeaderValue::from_static("hit"));
                    response.headers_mut().insert(
                        CACHE_LAYER_HEADER,
                        HeaderValue::from_static(hit_layer.as_str()),
                    );
                    if let Some(similarity) = hit_similarity {
                        if let Ok(v) = HeaderValue::try_from(format!("{similarity:.4}")) {
                            response.headers_mut().insert(CACHE_SIMILARITY_HEADER, v);
                        }
                    }
                }
                Some(Ok(Success {
                    response,
                    provider: provider_label,
                    // No target served this request: a group's own id is
                    // not a model that served, so a group hit names none.
                    model_id: unattempted_model_id.clone(),
                    prompt_tokens: Some(prompt),
                    completion_tokens: Some(completion),
                    total_tokens: Some(total),
                    usage_estimated,
                    estimated_counts,
                    cached_prompt_tokens,
                    cache_write_tokens,
                    modality,
                    cache_creation_ttl,
                    reasoning_tokens,
                    upstream_total_tokens,
                    reasoning_folded_into_completion,
                    cache_creation_tokens,
                    cache_read_tokens,
                    // The stored response's `id` stays out: re-using a
                    // provider response id would mislead reconciliation,
                    // since this request never reached the upstream.
                    provider_request_id: String::new(),
                    // The model version does NOT stay out. It answers
                    // "which model produced the body you were served",
                    // which a hit can still answer truthfully and which
                    // nothing else on the row does — for a Model Group it
                    // is the only thing that names the producer at all
                    // (AISIX-Cloud#1571). Empty only when the stored
                    // response carried no model name.
                    provider_model_version: producer_model,
                    service_tier: None,
                    provider_key_id,
                    upstream_model,
                    finish_reason,
                    bypass_reason: bypass_reason.clone(),
                    cache_status: CacheStatus::Hit,
                    cache_hit_layer: Some(hit_layer),
                    cache_similarity: hit_similarity,
                    // The whole point of #88: cache hit replays the
                    // upstream's prompt + completion tokens. Surfacing
                    // them as a dedicated counter (rather than relying
                    // on the existing prompt_tokens column + cache_status
                    // filter) lets cp-api price the saved cost
                    // without joining on the status enum.
                    cache_hit_saved_input_tokens: prompt.try_into().unwrap_or(u32::MAX),
                    cache_hit_saved_output_tokens: completion.try_into().unwrap_or(u32::MAX),
                    telemetry_handled_by_stream: false,
                    // Cache hits don't carry routing-target identity:
                    // the stored response is decoupled from whichever
                    // target produced it on the original miss. See the
                    // `served_by_target` field docs on `Success`.
                    served_by_target: None,
                    served_by_route: None,
                    routing: RoutingTelemetry::default(),
                    captured_content,
                }))
            }
            None => {
                // Consulted-but-not-served: count the outcome now
                // (`miss` or `bypass`) so the metric reflects every gate
                // decision, including requests that later fail upstream.
                state.metrics.record_cache_event(
                    matched_policy
                        .as_ref()
                        .map(|e| e.value.name.as_str())
                        .unwrap_or_default(),
                    cache_status.as_str(),
                );
                None
            }
        }
    };
    if let (Some(cache), Some(key)) = (policy_cache.as_ref(), cache_key.as_ref()) {
        if let Some(answer) = Box::pin(answer_from_cache(cache, key)).await {
            return answer;
        }
    }

    // Walk the target list. Retry the current target first, then fail over
    // to later targets only after retries are exhausted. Non-retryable
    // (non-429 4xx) errors stop immediately, except a target's own
    // misconfiguration, which goes straight to the next target.
    let mut last_err: Option<BridgeError> = None;
    // See the streaming loop: latest per-target quota rejection, surfaced
    // un-flattened on exhaustion for `error.policy` attribution (#892).
    let mut last_reserve_reject: Option<ProxyError> = None;
    let mut chosen_provider: Option<String> = None;
    let mut chosen_provider_key_id: Option<String> = None;
    let mut chosen_upstream_model: Option<String> = None;
    // Display name of the target whose attempt finally succeeded. Used
    // to populate the `x-aisix-served-by` response header for routing
    // requests (AISIX-Cloud#410). Stays `None` until an attempt wins.
    let mut chosen_target_display_name: Option<String> = None;
    let mut winner_wire = Wire::for_target(client, false);
    let mut upstream: Option<aisix_gateway::ChatResponse> = None;
    // The winning native target's body, as the upstream sent it.
    let mut native_raw: Option<Vec<u8>> = None;
    let retry_on_429 = plan.retry_on_429(&virtual_entry.value);
    let fallback_statuses: &[u16] = plan.fallback_statuses(&virtual_entry.value);
    let is_routing_request = crate::dispatch_plan::is_routing_request(&virtual_entry.value);
    let mut routing = RoutingTelemetry::for_request(&virtual_entry.value.display_name)
        .with_trace(client.trace.clone());
    // The winning target's own model-layer reservation (routing dispatch
    // only) — folded into `reservation` at the commit point below so the
    // member's TPM/TPD bills with the request-level layers
    // (AISIX-Cloud#1087).
    let mut won_member_reservation: Option<aisix_ratelimit::MultiReservation> = None;
    let requested_model = req.model().to_owned();
    let mut target_gate = crate::quota::TargetGate::new(
        plan.quota_parent(&virtual_entry),
        &requested_model,
        credential_surface,
    );

    'targets: for (target_idx, attempt) in attempt_models.iter().enumerate() {
        let model = &attempt.model;
        let (provider, pk_entry, target) =
            match resolve_target(state, snapshot, model, native_body.as_ref()) {
                Ok(resolved) => resolved,
                Err(err) => {
                    record_unusable_target(
                        state,
                        &mut routing,
                        request_id,
                        attempt,
                        is_routing_request,
                        fallback_statuses,
                        &err,
                    );
                    last_reserve_reject = None;
                    last_err = Some(err);
                    continue;
                }
            };

        // Per-attempt non-streaming deadline (#554): an elapsed `timeout`
        // surfaces as a retryable `BridgeError::Timeout`, so a slow target
        // fails over to the next one via the loop below.
        let mut ctx = crate::dispatch::bridge_ctx(
            request_id,
            &attempt.id,
            Arc::new(model.clone()),
            &pk_entry.id,
            Arc::new(pk_entry.value.clone()),
            Some(client),
        );
        if let Some(d) = plan
            .timeouts(model, &virtual_entry.value, state.default_timeouts)
            .request
        {
            ctx = ctx.with_deadline(d);
        }
        // Per-target retry budget — see the streaming loop above.
        let budget = crate::routing::effective_retries(
            model,
            plan.group_retries(&virtual_entry.value),
            state.default_retries,
            target_idx + 1 < attempt_models.len(),
        );

        for attempt_idx in 0..=budget.attempts {
            // Per-attempt telemetry kind (#655): the first attempt overall
            // is "initial"; a different target than the previous attempt is
            // a "fallback"; the same target again is a "retry".
            // Routing target name only for routing groups; a direct model
            // leaves it empty since `model_id` already identifies it.
            let target_model = if is_routing_request {
                model.display_name.clone()
            } else {
                String::new()
            };
            let attempt_target = crate::attempt::AttemptTarget {
                display_name: &model.display_name,
                target_model: &target_model,
                model_id: &attempt.id,
            };
            let (attempt_index, kind) =
                routing.begin_attempt(&state.runtime_status, attempt_target);

            // Check budget and rate limits before contacting this target.
            let member_reservation = match target_gate
                .reserve(
                    state,
                    snapshot,
                    auth,
                    &mut reservation,
                    &model.display_name,
                    &attempt.id,
                    model,
                    client,
                )
                .await
            {
                Ok(r) => {
                    last_reserve_reject = None;
                    r
                }
                Err(e) => {
                    routing.record_admission_refusal(
                        state,
                        (attempt_index, kind),
                        attempt_target,
                        &pk_entry.id,
                        &e,
                    );
                    if matches!(
                        e,
                        ProxyError::RateLimit(_) | ProxyError::PolicyRateLimit { .. }
                    ) {
                        last_err = Some(BridgeError::upstream_status_with_retry_after(
                            429,
                            format!(
                                "routing target {:?} is over its model rate limit: {e}",
                                model.display_name
                            ),
                            crate::quota::retry_after_of(&e).map(Duration::from_secs),
                        ));
                    }
                    last_reserve_reject =
                        Some(crate::quota::sooner_refusal(last_reserve_reject, e));
                    continue 'targets;
                }
            };

            let attempt_started = Instant::now();
            // least_busy: count this target as in-flight for the upstream
            // call. The response is fully buffered, so the target is done
            // once `bridge.chat` returns.
            let in_flight = state.runtime_status.begin_in_flight(&attempt.id);
            // Mapped per attempt and handed over by value: a rewritten request
            // is a whole-request copy, which the bridge drops once it has
            // built the wire body rather than keeping it for the upstream wait.
            let result = crate::headroom::scope(
                crate::headroom::Attempt {
                    state,
                    snapshot,
                    client,
                    auth,
                    target_gate: &target_gate,
                    model,
                    model_id: &attempt.id,
                    provider_key_id: &pk_entry.id,
                    reservations: [Some(&reservation), member_reservation.as_ref()],
                    streaming: false,
                }
                .bind(headroom.as_ref()),
                target.chat(req, &ctx),
            )
            .await;
            let attempt_latency_ms = crate::attempt::measured_ms(attempt_started.elapsed());
            drop(in_flight);
            match result {
                Ok((resp, raw)) => {
                    native_raw = raw;
                    state.health.record_success(&model.display_name);
                    state.runtime_status.mark_healthy(&attempt.id);
                    // Feed the least_latency EWMA with this attempt's
                    // round-trip latency.
                    state
                        .runtime_status
                        .record_latency(&attempt.id, attempt_latency_ms);
                    chosen_provider = Some(provider.to_ascii_lowercase());
                    chosen_provider_key_id = Some(pk_entry.id.clone());
                    chosen_upstream_model =
                        Some(model.upstream_model().unwrap_or("unknown").to_string());
                    chosen_target_display_name = Some(model.display_name.clone());
                    routing.record(
                        state,
                        AttemptRecord {
                            index: attempt_index,
                            kind,
                            target_model,
                            target_model_id: attempt.id.clone(),
                            provider_key_id: pk_entry.id.clone(),
                            status: 200,
                            success: true,
                            error_class: String::new(),
                            error_message: String::new(),
                            latency_ms: attempt_latency_ms,
                            dispatched: true,
                            request_error: false,
                        },
                    );
                    won_member_reservation = member_reservation;
                    winner_wire = target.wire(client).for_attempt(&ctx);
                    upstream = Some(resp);
                    break;
                }
                Err(err) => {
                    target_gate
                        .settle_failed(
                            &reservation,
                            member_reservation,
                            crate::attempt::spent_a_request(&err),
                        )
                        .await;
                    routing.record(
                        state,
                        AttemptRecord {
                            index: attempt_index,
                            kind,
                            target_model,
                            target_model_id: attempt.id.clone(),
                            provider_key_id: pk_entry.id.clone(),
                            status: err.http_status(),
                            success: false,
                            error_class: routing_error_class(&err).to_string(),
                            error_message: attempt_error_message(&err),
                            latency_ms: attempt_latency_ms,
                            dispatched: err.reached_upstream(),
                            request_error: crate::attempt::names_a_request_error(&err),
                        },
                    );
                    let retryable = is_retryable(&err, retry_on_429, fallback_statuses);
                    let moves_on = retryable || crate::routing::target_misconfigured(&err);
                    crate::routing::log_attempt_failure(
                        request_id,
                        &model.display_name,
                        attempt_idx + 1,
                        &err,
                        moves_on,
                        fallback_statuses,
                    );
                    if retryable && !crate::attempt::names_a_request_error(&err) {
                        state.health.record_failure(&model.display_name);
                    }
                    // Cooldown decision is independent of retry — a
                    // non-retryable 401 still cools down because the
                    // same key will keep failing for upcoming
                    // requests; a retryable 502 also cools down so
                    // the next request prefers a different target.
                    if let Some((ttl, reason)) =
                        decide_cooldown(&err, attempt.model.cooldown.as_ref())
                    {
                        state.runtime_status.mark_cooldown(&attempt.id, ttl, reason);
                    }
                    let retry_after = crate::routing::retry_after_hint(&err);
                    // See `RetryBudget::covers`: a default budget skips
                    // same-target retries for timeouts. Fail-over is
                    // unaffected.
                    let budget_covers = budget.covers(&err);
                    last_reserve_reject = None;
                    last_err = Some(err);
                    if !moves_on {
                        break 'targets;
                    }
                    if !retryable || attempt_idx == budget.attempts || !budget_covers {
                        break;
                    }
                    // #788 P2: upstream `Retry-After` when supplied, else
                    // exponential backoff + jitter, before retrying the SAME
                    // target, so a transiently-failing upstream gets a pause
                    // instead of being hammered. Cross-target fallover (the
                    // outer loop) stays immediate.
                    let backoff =
                        crate::routing::retry_backoff((attempt_idx + 1) as u32, retry_after);
                    tracing::debug!(
                        target_model = %model.display_name,
                        next_attempt = attempt_idx + 2,
                        backoff_ms = backoff.as_millis() as u64,
                        "backing off before same-target retry",
                    );
                    tokio::time::sleep(backoff).await;
                }
            }
        }
        if upstream.is_some() {
            break;
        }
    }

    let Some(mut upstream) = upstream else {
        target_gate.refund_unserved(&mut reservation).await;
        // Prefer the un-flattened quota rejection when it was the last
        // failure — keeps `error.policy` attribution (AISIX-Cloud#892).
        if let Some(e) = last_reserve_reject {
            return Err(with_model(e).with_routing(routing));
        }
        // Bubble the most recent BridgeError through ProxyError::Bridge.
        let err = last_err.unwrap_or_else(|| {
            BridgeError::Config("routing exhausted with no targets attempted".into())
        });
        return Err(with_model(ProxyError::Bridge(err)).with_routing(routing));
    };
    let provider_name = chosen_provider.unwrap_or_else(|| "unknown".into());
    let provider_key_id = chosen_provider_key_id.unwrap_or_else(|| "unknown".into());
    let upstream_model = chosen_upstream_model.unwrap_or_else(|| "unknown".into());

    // Output guardrail. Tokens still count against quota — the upstream
    // already burned them — so commit before the check, and refuse the
    // refusal-write to the cache so a re-request gets a fresh chance.
    //
    // Token-estimation fallback (AISIX-Cloud#1074): when the upstream
    // response carries no usage block, fill the missing counters locally
    // BEFORE the quota commit and telemetry below so neither records
    // silent zeros. The same numbers reach the client, but only at the
    // exit below — see `apply_estimated_usage` for why the cache write and
    // the quota total in between must still see the upstream's own.
    let crate::token_estimate::Filled {
        prompt_tokens: prompt_tokens_u32,
        completion_tokens: completion_tokens_u32,
        estimated: usage_estimated,
        counts: estimated_counts,
    } = estimate_missing_chat_usage(
        &upstream,
        &upstream_model,
        || req.prompt(|req| PromptInput::Chat(Box::new(req.clone()))),
        || {
            crate::token_estimate::RateCommit::new(
                &state.limiter,
                [Some(&reservation), won_member_reservation.as_ref()],
                chat_committed_tokens,
            )
        },
        // The winning attempt is already settled.
        None,
    )
    .await;
    let prompt = prompt_tokens_u32 as u64;
    let completion = completion_tokens_u32 as u64;
    let total = cache_inclusive_total(
        u64::from(upstream.usage.total_tokens),
        prompt_tokens_u32,
        completion_tokens_u32,
        upstream.usage.cache_creation_tokens,
        upstream.usage.cache_read_tokens,
    );
    // Snapshot the cache / reasoning counters + provider identity before
    // the upstream gets moved into render_response below — we need them
    // on the Success struct for telemetry.
    let cached_prompt_tokens = upstream.usage.cached_prompt_tokens;
    let cache_write_tokens = upstream.usage.cache_write_tokens;
    let modality = upstream.usage.modality;
    let cache_creation_ttl = upstream.usage.cache_creation_ttl;
    let reasoning_tokens = upstream.usage.reasoning_tokens;
    let upstream_total_tokens = upstream.usage.upstream_total_tokens;
    let reasoning_folded_into_completion = upstream.usage.reasoning_folded_into_completion;
    let cache_creation_tokens = upstream.usage.cache_creation_tokens;
    let cache_read_tokens = upstream.usage.cache_read_tokens;
    let provider_request_id = crate::usage_attr::sanitize_provider_response_id(&upstream.id);
    let provider_model_version = upstream.model.clone();
    let service_tier = upstream
        .service_tier
        .as_ref()
        .map(|t| t.as_str().to_owned());
    let finish_reason = finish_reason_label(&upstream.finish_reason);
    // Fold the winning target's model-layer reservation in so one commit
    // bills the member's TPM/TPD alongside the request-level layers
    // (AISIX-Cloud#1087).
    if let Some(member) = won_member_reservation.take() {
        reservation.merge(member);
    }
    reservation
        .commit_tokens(aisix_ratelimit::TokenCharge::new(total, usage_estimated))
        .await;

    // What the upstream billed for an answer the caller does not get.
    let charge = |bypass_reason: Option<String>, routing: RoutingTelemetry| UpstreamCharge {
        provider_key_id: provider_key_id.clone(),
        prompt_tokens: prompt_tokens_u32,
        completion_tokens: completion_tokens_u32,
        total_tokens: total,
        usage_estimated,
        estimated_counts,
        cached_prompt_tokens,
        cache_write_tokens,
        modality,
        cache_creation_ttl,
        reasoning_tokens,
        upstream_total_tokens,
        reasoning_folded_into_completion,
        cache_creation_tokens,
        cache_read_tokens,
        provider_request_id: provider_request_id.clone(),
        provider_model_version: provider_model_version.clone(),
        service_tier: service_tier.clone(),
        finish_reason: finish_reason.clone(),
        bypass_reason: bypass_reason.unwrap_or_default(),
        cache_status,
        routing,
    };
    // Not retried or failed over: the upstream answered, and billed it.
    if let Some(failure) = upstream.failure() {
        return Err(DispatchFailure::new(
            Some(model_id.clone()),
            Some(charge(bypass_reason, routing.clone())),
            ProxyError::Bridge(failure),
        )
        .with_routing(routing));
    }

    let output_verdict = crate::redact::screen_response(
        resolved_chain.as_ref(),
        &mut upstream,
        redactions_out,
        monitor_hits_out,
        crate::redact::chat_response_whole_text,
        crate::redact::redact_chat_response,
    )
    .await
    .verdict;
    match output_verdict {
        GuardrailVerdict::Allow => {}
        GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } => {
            // Output filter fires AFTER the upstream call, so the
            // provider has already billed for these tokens. Surface
            // the captured upstream `UsageStats` to the handler so
            // `usage_events` reflects the bill — silently zeroing
            // them would let the customer's dashboard underreport
            // tokens they paid the provider for.
            //
            // `bypass_reason` and `cache_status` are also forwarded
            // so an output-blocked request stays comparable to a
            // succeeded-but-billed one in the dashboard's bypass /
            // cache-status filters. Without these, an operator
            // auditing input-bypass would never see them on
            // output-blocked requests.
            let charge = charge(bypass_reason.clone(), routing.clone());
            // Per #153, the verdict's `reason` carries the matched-
            // pattern detail (the actual forbidden text from the
            // model's response). Echoing that back to the caller is
            // a real bypass of the output guardrail's purpose:
            // anyone who can trigger the rule can extract the model's
            // forbidden output via the error envelope. Redact on
            // the wire — naming only the guardrail that fired (#519
            // B.4b) — and keep the rich detail in tracing for ops.
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "output",
                model = %req.model(),
                reason = %reason,
                "guardrail blocked response"
            );
            return Err(DispatchFailure::new(
                Some(model_id.clone()),
                Some(charge),
                crate::error::guardrail_block_error(
                    "response",
                    guardrail_name.as_deref(),
                    unavailable.as_deref(),
                ),
            )
            .with_routing(routing));
        }
        GuardrailVerdict::Bypass { reason } => {
            // First bypass wins — input bypass already populated
            // bypass_reason if it fired, in which case we keep the
            // earlier signal (it's the policy that failed first).
            if bypass_reason.is_none() {
                bypass_reason = Some(reason);
            }
        }
    }

    // `upstream` is masked by here, before the cache write below, so cached
    // entries are stored masked — the matched values don't persist at rest.
    let prior_usage = headroom
        .as_ref()
        .and_then(|_| crate::attribution::headroom_usage());
    if let Some(prior) = &prior_usage {
        if usage_estimated {
            apply_estimated_usage(
                &mut upstream.usage,
                prompt_tokens_u32,
                completion_tokens_u32,
            );
        }
        // Both cache layers replay the same usage the caller saw. Billing and
        // quota have already consumed each provider round independently.
        upstream.usage = crate::headroom::combine_client_usage(&upstream.usage, prior);
    }

    // Cache write is gated on the same policy as the lookup at the
    // top of dispatch — without a matching enabled cache_policy in
    // snapshot, we skip both read AND write so the cache backend
    // doesn't fill up with entries that no policy ever asked for.
    //
    // `matched_policy_ttl` carries the policy's `ttl_seconds`; we feed
    // it to `put_with_ttl` so each entry expires per its own policy,
    // not the cache backend's global fallback. Backends without
    // per-entry support (defined via `Cache::put_with_ttl`'s default
    // impl) silently fall back to `put`.
    //
    // Boxed when it runs, like the lookup.
    let mut write_cache = async |ttl: Duration, cache: &Arc<dyn Cache>, key: &String| {
        let exact_accepts = cache.accepts_entry(key, &upstream);
        let sem_accepts = semantic_gate.as_ref().is_none_or(|sem| {
            sem.store
                .accepts_entry(&sem.scope_fp, key, &upstream, sem.cfg.max_entries)
        });
        // Compute or reuse the semantic embedding OUTSIDE the stripe mutex.
        // When the semantic store will reject the response on size (`!sem_accepts`),
        // skip the remote embedding call entirely and invalidate L2 directly below.
        let vector = match semantic_gate.as_ref() {
            Some(sem) if sem_accepts => match semantic_embedding.take() {
                Some(v) => Some(v),
                None if cc.no_cache => cache_semantic_embed(state, snapshot, sem, request_id).await,
                None => None,
            },
            _ => None,
        };

        let scope_epoch_key = cache_scope_fp.as_deref().unwrap_or(key.as_str());
        let _write_epoch_guard = match state.cache.as_ref() {
            Some(backends) => Some(backends.write_epochs().begin_write(scope_epoch_key).await),
            None => None,
        };

        // Update or invalidate L2 FIRST so no concurrent L2 lookup can observe
        // a stale value after L1 is invalidated or refreshed.
        if let Some(sem) = semantic_gate.as_ref() {
            let sem_res = match (sem_accepts, vector) {
                (true, Some(vector)) => {
                    sem.store
                        .store(
                            &sem.policy_id,
                            sem.generation,
                            &sem.scope_fp,
                            key,
                            vector,
                            upstream.clone(),
                            ttl,
                            sem.cfg.max_entries,
                        )
                        .await
                }
                _ => {
                    // Response exceeded L2's size/entry budget or embedding
                    // failed: purge any pre-existing L2 entry for this exact
                    // key across both memory and Redis backends so L2 cannot
                    // continue serving or backfilling a stale response.
                    sem.store
                        .invalidate_exact(&sem.policy_id, sem.generation, &sem.scope_fp, key)
                        .await
                }
            };
            match sem_res {
                // Re-armed here too, not only on the lookup: a
                // `no-cache` request skips the lookup entirely, so
                // the write/invalidation is the only success that half sees.
                Ok(()) => note_cache_ok(state, policy_backend, CacheHalf::Semantic),
                Err(err) => {
                    if note_cache_failed(state, policy_backend, CacheHalf::Semantic) {
                        tracing::warn!(
                            target: "aisix::cache",
                            policy_name = %sem.policy_name,
                            error = %err,
                            "semantic cache write failed",
                        );
                    } else {
                        tracing::debug!(
                            target: "aisix::cache",
                            policy_name = %sem.policy_name,
                            error = %err,
                            "semantic cache write failed",
                        );
                    }
                    state
                        .metrics
                        .record_cache_semantic_store_failure(&sem.policy_name, "store");
                }
            }
        }

        if exact_accepts {
            match cache.put_with_ttl(key, upstream.clone(), ttl).await {
                Ok(()) => note_cache_ok(state, policy_backend, CacheHalf::Exact),
                Err(err) if note_cache_failed(state, policy_backend, CacheHalf::Exact) => {
                    tracing::warn!(error = %err, key = %key, "cache write failed");
                }
                Err(err) => tracing::debug!(error = %err, key = %key, "cache write failed"),
            }
        } else {
            match cache.invalidate(key).await {
                Ok(()) => note_cache_ok(state, policy_backend, CacheHalf::Exact),
                Err(err) if note_cache_failed(state, policy_backend, CacheHalf::Exact) => {
                    tracing::warn!(error = %err, key = %key, "cache invalidate failed");
                }
                Err(err) => tracing::debug!(error = %err, key = %key, "cache invalidate failed"),
            }
        }
    };
    if let (Some(ttl), Some(cache), Some(key), false, false, false) = (
        matched_policy_ttl,
        policy_cache.as_ref(),
        cache_key.as_ref(),
        // `Cache-Control: no-store` suppresses both layers' writes.
        cc.no_store || crate::attribution::headroom_compression_failed(),
        // Generated images run to megabytes each.
        upstream.messages().any(|m| m.extra.contains_key("images")),
        // OpenRouter reports a generation that broke off as a `200` whose
        // choice finished with `error`; what it holds is not the answer.
        std::iter::once(&upstream.finish_reason)
            .chain(upstream.more_choices.iter().map(|c| &c.finish_reason))
            .any(|r| matches!(r, aisix_gateway::FinishReason::Other(name) if name == "error")),
    ) {
        Box::pin(write_cache(ttl, cache, key)).await;
    }

    // AISIX-Cloud#1074: the client reads the same counters the usage record
    // got. Deliberately here and not at the estimate above — the cache
    // entry and the quota total in between must see what the upstream
    // itself reported.
    if usage_estimated && prior_usage.is_none() {
        apply_estimated_usage(
            &mut upstream.usage,
            prompt_tokens_u32,
            completion_tokens_u32,
        );
    }
    if winner_wire == Wire::OpenAi {
        crate::responses_upstream::seal_message(&mut upstream.message, envelope_key.as_ref());
    }
    let capture = captured_prompt.as_deref();
    let (mut response, captured_content) = match native_raw {
        Some(raw) => gemini::native_unary(raw, upstream, capture),
        None => winner_wire.unary(now, upstream, req.model(), capture),
    };
    // Header only when the gate was open — policy-disabled requests have
    // no cache header at all so a user can tell at a glance whether the
    // gate ran. `bypass` = the caller's `Cache-Control: no-cache`
    // skipped the read path.
    match cache_status {
        _ if !state.expose_debug_headers => {}
        CacheStatus::Miss => {
            response
                .headers_mut()
                .insert(CACHE_HEADER, HeaderValue::from_static("miss"));
        }
        CacheStatus::Bypass => {
            response
                .headers_mut()
                .insert(CACHE_HEADER, HeaderValue::from_static("bypass"));
        }
        _ => {}
    }

    // Header presence is the wire signal for "routing happened" —
    // see `served_by_target_for_routing`. The helper covers all
    // three branches (non-streaming, streaming, cache hit) with the
    // same policy so a refactor can't silently flip one of them.
    let served_by_target = served_by_target_for_routing(
        crate::dispatch_plan::is_routing_request(&virtual_entry.value),
        chosen_target_display_name,
    );

    Ok(Success {
        response,
        provider: provider_name,
        model_id,
        prompt_tokens: Some(prompt),
        completion_tokens: Some(completion),
        total_tokens: Some(total),
        usage_estimated,
        estimated_counts,
        cached_prompt_tokens,
        cache_write_tokens,
        modality,
        cache_creation_ttl,
        reasoning_tokens,
        upstream_total_tokens,
        reasoning_folded_into_completion,
        cache_creation_tokens,
        cache_read_tokens,
        provider_request_id,
        provider_model_version,
        service_tier,
        provider_key_id,
        upstream_model,
        finish_reason,
        bypass_reason,
        cache_status,
        cache_hit_layer: None,
        cache_similarity: None,
        // Cache-saved counters are zero on the upstream-served path —
        // the request *did* hit the upstream, no work was saved.
        cache_hit_saved_input_tokens: 0,
        cache_hit_saved_output_tokens: 0,
        telemetry_handled_by_stream: false,
        served_by_target,
        served_by_route: semantic_route.clone(),
        routing,
        captured_content,
    })
}

/// Orchestrate one ensemble request: fan out to the panel + judge via
/// [`crate::ensemble::run_ensemble`], run the output guardrail on the
/// synthesized answer, commit the aggregate token usage against the
/// single entry-level reservation, and emit one usage event per
/// sub-call (each panel member + the judge), all sharing `request_id`.
///
/// Lives here (not in `ensemble.rs`) so it can use the chat.rs-private
/// `Success` / `DispatchFailure` types, `emit_usage_event`, and
/// `UsageExtras`. The pure fan-out / min-responses / judge-synthesis
/// logic stays in `ensemble.rs`; this is only the dispatch glue.
///
/// `created_ts` is the shared `created` unix timestamp for the rendered
/// response. `reservation` is the SINGLE entry-level reservation taken
/// in `dispatch` — ensemble does not add per-sub-call reservations.
#[allow(clippy::too_many_arguments)]
async fn dispatch_ensemble(
    state: &ProxyState,
    auth: &AuthenticatedKey,
    snapshot: &aisix_core::AisixSnapshot,
    virtual_entry: &aisix_core::ResourceEntry<aisix_core::Model>,
    req: &ChatFormat,
    request_id: &str,
    created_ts: i64,
    reservation: aisix_ratelimit::MultiReservation,
    resolved_chain: &Arc<dyn aisix_guardrails::Guardrail>,
    applied_guardrails: &[AppliedGuardrail],
    // The request's ENFORCE-mode audit handle, threaded beside
    // `applied_guardrails` because the erased chain above carries neither
    // (AISIX-Cloud#1330). The ensemble's judge event is the request's
    // terminal one, so it is the event that must report the parent chain's
    // enforced hits.
    audit: &crate::usage_attr::GuardrailAudit,
    mut bypass_reason: Option<String>,
    model_id: &str,
    api_key_id: &str,
    client: &ClientContext,
    // Input-side PII mask counts (#932) captured by `dispatch` before the
    // fan-out. Ensemble telemetry is emitted per sub-call inside this
    // function (the handler's main emit is skipped), so the counts ride
    // the judge event — the ensemble's terminal event.
    input_redactions: crate::redact::RedactionCounts,
    // Input-side monitor hits (AISIX-Cloud#562), same lifecycle as
    // `input_redactions`.
    input_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
) -> Result<Success, DispatchFailure> {
    let started = Instant::now();
    // Refusals before any member is called: like any group that selected
    // no target, the ensemble reports no `model_id` of its own.
    let refuse_before_panel = |e: ProxyError| DispatchFailure::new(Some(String::new()), None, e);

    // The ensemble executor needs every panel member's full answer to
    // synthesize, so a tool-USING request can't be fanned out coherently
    // (panel members might emit tool calls the judge can't reconcile).
    // `tools` / `tool_choice` are flattened keys in `ChatFormat.extra`,
    // not struct fields. Reject only when tools is a NON-EMPTY array, or
    // `tool_choice` forces a call — an empty `tools: []` (which many SDKs
    // always send) means "no tools" and must still fan out. `tool_choice`
    // values `"none"` / `"auto"` don't force a call.
    let has_tools = req
        .extra
        .get("tools")
        .is_some_and(|v| v.as_array().is_none_or(|a| !a.is_empty()));
    let forces_tool = req
        .extra
        .get("tool_choice")
        .is_some_and(|v| v != "none" && v != "auto");
    if has_tools || forces_tool {
        return Err(refuse_before_panel(ProxyError::InvalidRequest(
            "ensemble models do not support tools".into(),
        )));
    }
    // `is_ensemble()` is the branch guard, so `ensemble` is always Some
    // here; surface a 400 rather than panic if a future refactor breaks
    // that invariant.
    let ensemble_cfg = virtual_entry.value.ensemble.as_ref().ok_or_else(|| {
        refuse_before_panel(ProxyError::InvalidRequest(
            "model is not an ensemble".into(),
        ))
    })?;
    // Resolve the panel's and the judge's model references once, here, so
    // every read below sees one spelling. A member or judge written as
    // `model_id` follows a rename of the model it points at; one whose id
    // resolves to nothing keeps the id as its name and is reported as the
    // missing member it is, exactly as a dangling `model` is.
    let ensemble_cfg = ensemble_cfg.with_refs_resolved(snapshot);
    let ensemble_cfg = &ensemble_cfg;

    let effective_panel_member_usage =
        |member: &crate::ensemble::PanelOutcome| -> EffectiveSubcallUsage {
            EffectiveSubcallUsage {
                usage: member.effective_usage.clone(),
                estimated: member.usage_estimated,
            }
        };
    let row_ctx = EnsembleRowCtx {
        request_id: request_id.to_string(),
        client_model: req.model.clone(),
        api_key_id: api_key_id.to_string(),
        applied_guardrails: applied_guardrails.to_vec(),
        audit: audit.clone(),
        client: client.clone(),
        started,
    };
    // Emit the panel's rows: one per member that answered (already billed)
    // and one per member that failed, each at its panel slot, plus the
    // judge's own row when the judge call failed. Defined before the
    // `run_ensemble` match so every failure exit emits them too. `bypass`
    // is passed per call (not captured) so the closure holds no borrow of
    // the mutable `bypass_reason`; `blocked` sets the answered rows'
    // `guardrail_blocked` flag.
    let emit_panel_rows = |panel: &[crate::ensemble::PanelOutcome],
                           failed: &[crate::ensemble::SubcallFailure],
                           judge_failed: Option<&crate::ensemble::SubcallFailure>,
                           blocked: bool,
                           bypass: &str| {
        let answered: Vec<(u32, EnsembleSubcall)> = panel
            .iter()
            .map(|member| (member.slot, EnsembleSubcall::of(snapshot, member)))
            .collect();
        emit_ensemble_rows(
            state,
            snapshot,
            &row_ctx,
            &answered,
            failed,
            judge_failed,
            blocked,
            bypass,
        );
    };
    // Failure exits bill every sub-call the upstream did, even when it
    // omitted usage. Share the same normalized accounting used by
    // UsageEvent emission so quota and telemetry cannot diverge.
    let billed_charge = |panel: &[crate::ensemble::PanelOutcome],
                         failed: &[crate::ensemble::SubcallFailure],
                         judge: Option<&crate::ensemble::SubcallFailure>| {
        crate::ensemble::billed_calls(panel, failed.iter().chain(judge)).fold(
            aisix_ratelimit::TokenCharge::NONE,
            |acc, member| {
                let effective = effective_panel_member_usage(member);
                aisix_ratelimit::TokenCharge::new(
                    acc.tokens + u64::from(effective.usage.total_tokens),
                    acc.estimated || effective.estimated,
                )
            },
        )
    };

    let caller = crate::ensemble::ProxyModelCaller {
        state,
        auth,
        snapshot,
        request_id,
        client,
        routing_parent: crate::quota::RoutingParent {
            name: &virtual_entry.value.display_name,
            entry_id: &virtual_entry.id,
            tags: Some(&virtual_entry.value.tags),
            group: None,
        },
    };

    // Until one of the request's own exits settles them, the sub-calls that
    // already returned are the cancel guard's to report (see
    // `PendingEnsemble`).
    let progress = Arc::new(crate::ensemble::EnsembleProgress::default());
    crate::attribution::publish_ensemble(PendingEnsemble {
        ctx: row_ctx.clone(),
        entry_keys: reservation.keys(),
        stream: req.is_streaming(),
        progress: Arc::clone(&progress),
        bypass: bypass_reason.clone().unwrap_or_default(),
        tokens_owed: true,
    });

    // Streaming ensemble (OPTION A): the panel must be buffered to synthesize,
    // so phases 1-2 run NON-streaming; only the judge's tokens are streamed,
    // by reusing `build_sse_stream` exactly as the single-upstream path does.
    //
    // TODO(follow-up): keep the socket warm during the panel phase. The panel
    // fan-out runs BEFORE the `Sse` is constructed, so it is not covered by the
    // 15s keep-alive below. This is no worse than the non-streaming ensemble
    // path, which likewise holds the socket bytes-free across panel + judge;
    // warming it would need an early SSE handshake before the panel completes.
    if req.is_streaming() {
        // Emit the already-billed panel survivors, then build the failure,
        // for every exit before the stream exists. Every surviving panel member
        // round-tripped an upstream and must be billed, exactly like the
        // non-streaming error paths. `charge: None` — the per-member events
        // already carry the bill. `panel` is borrowed so the call site still
        // owns it to compute `survivor_total` for the commit.
        let input_bypass = bypass_reason.as_deref().unwrap_or_default();
        let emit_panel_then_fail = |panel: &[crate::ensemble::PanelOutcome],
                                    failed: &[crate::ensemble::SubcallFailure],
                                    judge_failed: Option<&crate::ensemble::SubcallFailure>,
                                    proxy_err: ProxyError|
         -> DispatchFailure {
            emit_panel_rows(
                panel,
                failed,
                judge_failed,
                /* blocked */ false,
                input_bypass,
            );
            DispatchFailure::new(Some(model_id.to_string()), None, proxy_err)
        };
        // The judge's row on a streaming exit that fails it before its
        // stream exists, the same row the buffered judge's failure gets.
        let judge_index = ensemble_cfg.panel.len() as u32;
        let judge_failure = |err: &BridgeError, rate_limited: bool, started: Instant| {
            crate::ensemble::SubcallFailure::new(
                judge_index,
                "judge",
                &ensemble_cfg.judge.model,
                err,
                rate_limited,
                started,
            )
        };

        // Phases 1-2 + judge-request construction. An exhausted panel bills
        // the survivors and returns 502 (same status mapping as the
        // non-streaming `InsufficientPanel` path).
        let panel_run =
            crate::ensemble::run_ensemble_panel(req, ensemble_cfg, &caller, &progress).await;
        if panel_run.is_err() {
            crate::attribution::settle_ensemble();
        }
        let (panel, failed, candidates, judge_req) = match panel_run {
            Ok(outcome) => outcome,
            Err(crate::ensemble::EnsembleError::InsufficientPanel { panel, failed, .. }) => {
                let failure = emit_panel_then_fail(
                    &panel,
                    &failed,
                    None,
                    ProxyError::Bridge(BridgeError::upstream_status(
                        502,
                        "ensemble panel did not reach the required number of responses",
                    )),
                );
                reservation
                    .commit_tokens(billed_charge(&panel, &failed, None))
                    .await;
                return Err(failure);
            }
            // `run_ensemble_panel` never returns `Judge` (it stops before
            // the judge call), but the enum is non-exhaustive to us here.
            Err(crate::ensemble::EnsembleError::Judge {
                panel,
                source,
                failed,
                judge,
            }) => {
                let failure = emit_panel_then_fail(&panel, &failed, Some(&judge), source);
                reservation
                    .commit_tokens(billed_charge(&panel, &failed, Some(&judge)))
                    .await;
                return Err(failure);
            }
        };

        // #614: field-wise panel usage sum (not just total_tokens) folded into
        // the client-facing terminal usage chunk via build_sse_stream's
        // `base_usage`, so a streamed ensemble reports the full panel+judge
        // aggregate — matching the non-streaming path.
        let panel_usage_sum = crate::ensemble::billed_calls(&panel, &failed)
            .fold(aisix_gateway::chat::UsageStats::default(), |acc, p| {
                acc.saturating_add(&p.usage)
            });
        // From here to the stream's completion the published
        // `PendingEnsemble` still speaks for the panel if the caller leaves.
        let panel_spent = billed_charge(&panel, &failed, None);

        // The judge's prompt renders the caller's messages, so it is rebuilt
        // where it is needed (`build_judge_req` below) rather than held
        // through the judge's upstream wait.
        drop(judge_req);
        // Resolve the judge model from the snapshot. Effectively unreachable
        // (the panel calls already resolved member names against the same
        // snapshot, and the judge is required config), but stay total: bill the
        // panel + fail rather than panic if the entry vanished mid-request.
        let Some(judge_entry) = snapshot.models.get_by_name(&ensemble_cfg.judge.model) else {
            crate::attribution::settle_ensemble();
            let err = BridgeError::InvalidUpstreamConfig(
                "ensemble judge references an unknown model".into(),
            );
            let failure = emit_panel_then_fail(
                &panel,
                &failed,
                Some(&judge_failure(&err, false, Instant::now())),
                ProxyError::Bridge(err),
            );
            reservation.commit_tokens(panel_spent).await;
            return Err(failure);
        };
        let judge_model = &judge_entry.value;
        // Stream the judge's synthesized answer: the request the executor
        // builds, flipped to streaming (it is built non-streaming for the
        // buffered path), with the judge's effort mapping applied.
        let build_judge_req = || {
            let mut judge_req =
                crate::ensemble::judge_request(req, &ensemble_cfg.judge, &candidates);
            judge_req.stream = Some(true);
            match crate::effort_mapping::chat_request(&judge_req, judge_model) {
                std::borrow::Cow::Owned(mapped) => mapped,
                std::borrow::Cow::Borrowed(_) => judge_req,
            }
        };
        let judge_pk = match crate::dispatch::resolve_provider_key(snapshot, judge_model) {
            Ok(pk) => pk,
            Err(e) => {
                tracing::warn!(error = %e, "ensemble judge provider key unresolved");
                crate::attribution::settle_ensemble();
                let err = match e {
                    ProxyError::Bridge(e) => e,
                    _ => BridgeError::InvalidUpstreamConfig(
                        "ensemble judge has an unresolved provider key".into(),
                    ),
                };
                let failure = emit_panel_then_fail(
                    &panel,
                    &failed,
                    Some(&judge_failure(&err, false, Instant::now())),
                    ProxyError::Bridge(err),
                );
                reservation.commit_tokens(panel_spent).await;
                return Err(failure);
            }
        };
        let selected_judge_key = crate::dispatch::selected_provider_key(
            snapshot,
            judge_model,
            Some(client),
            crate::dispatch::CredentialSurface::Chat,
        );
        let scoped = crate::budget::gate(state, snapshot).check_scoped_model(
            judge_model,
            &[Some(&virtual_entry.value.tags)],
            selected_judge_key.as_deref(),
        );
        let judge_budget = crate::budget::prefer_exhausted(scoped, || {
            crate::budget::current_resource_gate(state).map_or(Ok(()), |budget| {
                budget.check_attempt(
                    auth,
                    Some(&virtual_entry.value.tags),
                    None,
                    Some(&judge_model.tags),
                    selected_judge_key.as_deref(),
                    true,
                )
            })
        });
        if let Err(refused) = judge_budget {
            crate::attribution::settle_ensemble();
            let judge = crate::ensemble::SubcallFailure::admission_refusal(
                judge_index,
                "judge",
                &ensemble_cfg.judge.model,
                &refused,
                Instant::now(),
            );
            let failure = emit_panel_then_fail(&panel, &failed, Some(&judge), refused);
            reservation.commit_tokens(panel_spent).await;
            return Err(failure);
        }
        let Some(judge_bridge) = crate::dispatch::resolve_chat_bridge(&state.hub, &judge_pk.value)
        else {
            crate::attribution::settle_ensemble();
            let err = BridgeError::Config("ensemble judge has no registered bridge".into());
            let failure = emit_panel_then_fail(
                &panel,
                &failed,
                Some(&judge_failure(&err, false, Instant::now())),
                ProxyError::Bridge(err),
            );
            reservation.commit_tokens(panel_spent).await;
            return Err(failure);
        };
        let mut judge_ctx = crate::dispatch::bridge_ctx(
            request_id,
            &judge_entry.id,
            Arc::new(judge_model.clone()),
            &judge_pk.id,
            Arc::new(judge_pk.value.clone()),
            Some(client),
        );
        // The deadlines a direct stream of this model gets, within the
        // ensemble's own per-call one, which the buffered judge is under too.
        let within_ensemble =
            |limit: Option<Duration>| limit.into_iter().chain(ensemble_cfg.timeout()).min();
        let judge_timeouts =
            crate::routing::effective_timeouts(judge_model, None, state.default_timeouts);
        let judge_stream_timeout = within_ensemble(judge_timeouts.stream);
        if let Some(deadline) = judge_stream_timeout {
            judge_ctx = judge_ctx.with_deadline(deadline);
        }
        judge_ctx = judge_ctx.with_non_streaming_deadline(within_ensemble(judge_timeouts.request));

        // #620: enforce the judge's OWN model rate limit for the streamed
        // synthesis too. The panel was reserved per-member in
        // `run_ensemble_panel` (via `ProxyModelCaller::call`), and the
        // non-streaming judge is reserved on that same path — but the streaming
        // judge is dispatched here via `chat_stream`, bypassing it. Reserve
        // before opening the stream so a rate-limited judge fails fast (429);
        // the slot is then held for the stream's lifetime and the judge's own
        // tokens are added post-stream, mirroring the entry reservation below.
        let judge_rl = crate::quota::ModelRateLimit::from_model(
            &ensemble_cfg.judge.model,
            &judge_entry.id,
            &judge_entry.value,
        );
        let judge_reservation = match crate::quota::reserve_ensemble(
            state,
            snapshot,
            auth,
            &judge_rl,
            Some(crate::quota::RoutingParent {
                name: &virtual_entry.value.display_name,
                entry_id: &virtual_entry.id,
                tags: Some(&virtual_entry.value.tags),
                group: None,
            }),
            selected_judge_key.as_deref(),
            crate::quota::EnsembleQuota::SingleAttempt,
        )
        .await
        {
            Ok(r) => r,
            Err(_) => {
                crate::attribution::settle_ensemble();
                let err =
                    BridgeError::upstream_status(429, "rate limit exceeded for the ensemble judge");
                let failure = emit_panel_then_fail(
                    &panel,
                    &failed,
                    Some(&judge_failure(&err, true, Instant::now())),
                    ProxyError::Bridge(err),
                );
                reservation.commit_tokens(panel_spent).await;
                return Err(failure);
            }
        };

        // The judge is this response's upstream call, so its own clock is
        // what `upstream_ttft_ms` should be measured against — `started`
        // additionally covers the whole panel that ran before it.
        let judge_started = Instant::now();
        let judge_stream = match crate::attribution::capture_subcall_response(
            judge_index,
            true,
            judge_bridge.chat_stream_cow(std::borrow::Cow::Owned(build_judge_req()), &judge_ctx),
        )
        .await
        {
            Ok(s) => s,
            // Judge connect failed AFTER the panel round-tripped: bill the
            // panel (same invariant as the non-streaming judge-failure path),
            // then surface the bridge error (5xx → 502, 4xx preserved).
            Err(be) => {
                crate::attribution::settle_ensemble();
                let mut failed_judge = judge_failure(&be, false, judge_started);
                if failed_judge.dispatched {
                    failed_judge.provider_key_id.clone_from(&judge_pk.id);
                }
                let failure = emit_panel_then_fail(
                    &panel,
                    &failed,
                    Some(&failed_judge),
                    ProxyError::Bridge(be),
                );
                reservation.commit_tokens(panel_spent).await;
                return Err(failure);
            }
        };

        let judge_model_id = judge_entry.id.clone();
        let judge_provider_key_id = judge_pk.id.clone();
        if crate::attribution::attempt_used_provider_key(judge_index) {
            crate::attribution::note_confirmed_provider_key(&judge_provider_key_id);
        }
        let judge_attempt_model = ensemble_cfg.judge.model.clone();
        let judge_attempt_index = judge_index;

        // Output guardrail context — built the same way as the single-upstream
        // streaming path (skip entirely when the resolved chain is empty).
        let stream_guardrail = if resolved_chain.is_empty() {
            None
        } else {
            Some(StreamGuardrailContext {
                chain: Arc::clone(resolved_chain),
                // The ensemble's stream captures no content.
                capture_chain: None,
                model_name: req.model.clone(),
            })
        };
        // #790: the client only receives the terminal usage-only chunk when it
        // asked for `stream_options.include_usage`. Computed exactly as the
        // single-upstream path does.
        let client_requested_usage = req.include_usage();
        // Content-capturing exporters: the ensemble streams the JUDGE answer,
        // so content capture would mirror the single-upstream path. v1 keeps
        // the ensemble content-free (matching the non-streaming ensemble path,
        // which also passes `content: None`), so no per-chunk accumulation.
        let content_cap: Option<u32> = None;

        // Owned clones for the on_complete telemetry closure (mirrors the
        // single-upstream path's capture block).
        let state_for_telem = state.clone();
        let request_id_for_telem = request_id.to_string();
        let client_model_for_telem = req.model.clone();
        let api_key_id_for_telem = api_key_id.to_string();
        let applied_guardrails_for_telem = applied_guardrails.to_vec();
        // See the single-upstream streaming path.
        let audit_for_telem = audit.clone();
        let client_for_telem = client.clone();
        let bypass_for_telem = bypass_reason.clone().unwrap_or_default();
        // Input-side PII mask counts (#932); merged with the streamed judge's
        // output-side counts on the terminal (judge) event.
        let input_redactions_for_telem = input_redactions.clone();
        // Input-side monitor hits (AISIX-Cloud#562), merged the same way.
        let input_monitor_hits_for_telem = input_monitor_hits.clone();

        // What the stream's completion owes the panel: its rows, and its
        // charge through the helper an abandoned stream settles with too.
        // Resolved here because `on_complete` cannot borrow this frame.
        let panel_charge = EnsembleCharge::new(
            state,
            snapshot,
            reservation.keys(),
            crate::ensemble::billed_calls(&panel, &failed)
                .fold(aisix_gateway::chat::UsageStats::default(), |acc, p| {
                    acc.saturating_add(&p.effective_usage)
                }),
            panel_spent.estimated,
            &row_ctx,
        );
        let panel_rows: Vec<(u32, EnsembleSubcall)> = panel
            .iter()
            .map(|p| (p.slot, EnsembleSubcall::of(snapshot, p)))
            .collect();
        let row_ctx_for_telem = row_ctx.clone();
        // Hold concurrency for the stream's full lifetime (#450); its token
        // accounting rides `panel_charge`, which snapshotted its keys.
        let stream_concurrency_hold = reservation.into_stream_hold();
        // #620: hold the judge's own concurrency slot for the stream lifetime
        // and add its tokens post-stream, the same way the entry reservation is
        // handled (snapshot keys before consuming into the owned guard).
        let judge_post_stream_keys = judge_reservation.keys();
        let judge_concurrency_hold = judge_reservation.into_stream_hold();
        let tail = StreamTail::new(
            &state.livez,
            (stream_concurrency_hold, judge_concurrency_hold),
        );
        let tail_c = tail.clone();

        // Token-estimation fallback (AISIX-Cloud#1074) for the streamed
        // judge: `comp` carries the JUDGE's stream-only counts, so the
        // estimator gets the judge's own request (panel members buffered
        // their usage separately).
        let judge_estimator = crate::token_estimate::Estimator::new(
            judge_model.upstream_model().unwrap_or("unknown"),
            crate::token_estimate::PromptInput::chat_text(&build_judge_req()),
        );
        let wire = Wire::for_target(client, false);
        let sse_stream = build_sse_stream(
            wire,
            // The judge writes one answer, whatever `n` the caller sent.
            ChatEvent::from_chunks(complete_chunks(
                crate::stream_timeout::with_read_timeout(judge_stream, judge_stream_timeout),
                AnswerFinish::single(&req.model),
            )),
            created_ts,
            stream_guardrail,
            crate::attribution::request_started(),
            judge_started,
            // Re-stamp the client-facing ensemble model name (e.g. "council")
            // onto every chunk — never the judge's upstream model id.
            req.model.clone(),
            content_cap,
            client_requested_usage,
            Some(panel_usage_sum),
            Some(judge_estimator),
            tail,
            move |comp: StreamCompletion| {
                // Fresh snapshot at stream end, shared by every emit in this
                // closure (#941) — see the single-model streaming path.
                let snap = state_for_telem.snapshot.load();
                let terminal_status = stream_terminal_status(&comp);
                // Telemetry: one event per panel member (attempt_kind "panel",
                // index = its slot) carrying that member's own buffered usage
                // or, for a member that failed, its error, then one judge
                // event (attempt_kind "judge", index = panel size) from the
                // streamed `StreamCompletion`. All share `request_id`. This
                // mirrors the non-streaming ensemble's per-sub-call emission,
                // moved into on_complete because the judge counts only land on
                // the terminal SSE chunk.
                // The stream owns the panel from here, whichever way it ended.
                crate::attribution::settle_ensemble();
                emit_ensemble_rows(
                    &state_for_telem,
                    &snap,
                    &row_ctx_for_telem,
                    &panel_rows,
                    &failed,
                    None,
                    comp.guardrail_blocked,
                    &bypass_for_telem,
                );
                panel_charge.settle_stream(&judge_post_stream_keys, &comp);
                let judge_pk =
                    crate::usage_attr::ResolvedPk::resolve(&snap, &judge_provider_key_id)
                        .for_attempt(&judge_model_id);
                let stream_error = crate::attempt::stream_error_fields(
                    comp.refusal.as_ref(),
                    comp.failure.as_ref(),
                );
                emit_usage_event(
                    &state_for_telem,
                    &snap,
                    &judge_pk,
                    &request_id_for_telem,
                    &judge_model_id,
                    &client_model_for_telem,
                    &api_key_id_for_telem,
                    // The judge's stream is the one the caller reads: its
                    // abandonment or upstream failure is the request's.
                    terminal_status,
                    crate::attribution::response_elapsed(started),
                    comp.prompt_tokens,
                    comp.completion_tokens,
                    UsageExtras {
                        cached_prompt_tokens: comp.cached_prompt_tokens,
                        cache_write_tokens: comp.cache_write_tokens,
                        modality: comp.modality,
                        cache_creation_ttl: comp.cache_creation_ttl,
                        reasoning_tokens: comp.reasoning_tokens,
                        upstream_total_tokens: comp.upstream_total_tokens.unwrap_or(0),
                        reasoning_folded_into_completion: comp.reasoning_folded_into_completion,
                        cache_creation_tokens: comp.cache_creation_tokens,
                        cache_read_tokens: comp.cache_read_tokens,
                        usage_estimated: comp.usage_estimated,
                        estimated_counts: comp.estimated_counts,
                        provider_request_id: comp.provider_request_id,
                        provider_model_version: comp.provider_model_version,
                        service_tier: comp.service_tier,
                        finish_reason: comp.finish_reason,
                        bypass_reason: if !bypass_for_telem.is_empty() {
                            bypass_for_telem.clone()
                        } else {
                            comp.bypass_reason
                        },
                        cache_status: CacheStatus::Disabled.as_str().to_string(),
                        upstream_ttft_ms: comp.upstream_ttft_ms,
                        // The judge's stream is what the caller sees, so its
                        // event carries the request-scoped figure; the panel
                        // members' sub-call events leave it 0.
                        downstream_latency_ms: comp.downstream_latency_ms,
                        attempt_index: judge_attempt_index,
                        attempt_kind: "judge".to_string(),
                        attempt_model: judge_attempt_model.clone(),
                        error_class: stream_error.0.clone(),
                        error_message: stream_error.1.clone(),
                        applied_guardrails: applied_guardrails_for_telem.clone(),
                        redacted_entity_counts: {
                            let mut merged = input_redactions_for_telem.clone();
                            crate::redact::merge_counts(&mut merged, comp.redacted_entity_counts);
                            merged
                        },
                        guardrail_monitor_hits: {
                            let mut merged = input_monitor_hits_for_telem.clone();
                            merged.extend(comp.monitor_hits);
                            merged
                        },
                        ..UsageExtras::default()
                    },
                    comp.guardrail_blocked,
                    &client_for_telem,
                    /* content */ None,
                    // The streaming ensemble emits nothing after the judge
                    // — this IS the request's terminal emission, same as
                    // the single-model stream guard (AISIX-Cloud#1279).
                    /* terminal */
                    true,
                    /* dispatched */ true,
                    &audit_for_telem,
                );
                // Release the concurrency permit(s) now the stream is done
                // (or was cancelled) — on_complete fires on both paths (#450).
                tail_c.release();
            },
        );
        let mut response = Sse::new(sse_stream);
        if let Some(d) = crate::sse_keepalive::interval() {
            response = response.keep_alive(wire.keep_alive(d));
        }
        return Ok(Success {
            response: response.into_response(),
            // No single provider/model/key governs an ensemble response.
            provider: "ensemble".to_string(),
            model_id: model_id.to_string(),
            // Token totals land on the SSE terminal chunk and are forwarded
            // into telemetry from on_complete; the handler skips its own
            // emission via `telemetry_handled_by_stream`.
            prompt_tokens: None,
            completion_tokens: None,
            total_tokens: None,
            usage_estimated: false,
            estimated_counts: Default::default(),
            cached_prompt_tokens: 0,
            cache_write_tokens: None,
            modality: Default::default(),
            cache_creation_ttl: Default::default(),
            reasoning_tokens: 0,
            upstream_total_tokens: 0,
            reasoning_folded_into_completion: 0,
            cache_creation_tokens: 0,
            cache_read_tokens: 0,
            provider_request_id: String::new(),
            provider_model_version: String::new(),
            service_tier: None,
            provider_key_id: crate::request_metrics::UNKNOWN.to_string(),
            upstream_model: crate::request_metrics::UNKNOWN.to_string(),
            finish_reason: String::new(),
            bypass_reason,
            cache_status: CacheStatus::Disabled,
            cache_hit_layer: None,
            cache_similarity: None,
            cache_hit_saved_input_tokens: 0,
            cache_hit_saved_output_tokens: 0,
            // Per-sub-call usage is emitted from on_complete; suppress the
            // handler's own entry-level emission.
            telemetry_handled_by_stream: true,
            // Not a routing request — no `x-aisix-served-by` header.
            served_by_target: None,
            served_by_route: None,
            routing: RoutingTelemetry::default(),
            captured_content: None,
        });
    }

    let mut outcome =
        match crate::ensemble::run_ensemble(req, ensemble_cfg, &caller, &progress).await {
            Ok(outcome) => outcome,
            Err(err) => {
                crate::attribution::settle_ensemble();
                // Both error variants carry the panel members that already
                // succeeded — those hit upstream and were billed, so the
                // "successful panel members are always billed" invariant must
                // hold on the failure exits too (same class as the output-block
                // path). Extract the survivors + the client-facing ProxyError,
                // then commit + emit them BEFORE returning, beside a row for
                // each member that failed and, on a judge failure, the judge's
                // own failed row. `charge: None` — the per-member events
                // already carry the bill, so passing a charge would double-count.
                //
                // `EnsembleError::http_status` is the single source of truth for
                // the status (judge → its bridge status; exhausted panel → 502);
                // read it before destructuring.
                let status = err.http_status();
                let (panel, failed, judge_failed, proxy_err) = match err {
                    crate::ensemble::EnsembleError::Judge {
                        source,
                        panel,
                        failed,
                        judge,
                    } => {
                        // Carry the bridge error itself so its full envelope +
                        // status mapping survives (richer than a bare status).
                        (panel, failed, Some(judge), source)
                    }
                    crate::ensemble::EnsembleError::InsufficientPanel { panel, failed, .. } => (
                        panel,
                        failed,
                        None,
                        ProxyError::Bridge(BridgeError::upstream_status(
                            status,
                            "ensemble panel did not reach the required number of responses",
                        )),
                    ),
                };
                let input_bypass = bypass_reason.as_deref().unwrap_or_default();
                emit_panel_rows(
                    &panel,
                    &failed,
                    judge_failed.as_deref(),
                    /* blocked */ false,
                    input_bypass,
                );
                reservation
                    .commit_tokens(billed_charge(&panel, &failed, judge_failed.as_deref()))
                    .await;
                return Err(DispatchFailure::new(
                    Some(model_id.to_string()),
                    None,
                    proxy_err,
                ));
            }
        };

    // Aggregate client-facing usage: every billed sub-call (panel members
    // + judge) counts against quota, since each one already hit an
    // upstream. Commit once against the single entry-level reservation.
    let judge_usage = outcome.response.usage.clone();
    let effective_panel: Vec<EffectiveSubcallUsage> =
        crate::ensemble::billed_calls(&outcome.panel, &outcome.failed)
            .map(effective_panel_member_usage)
            .collect();
    let effective_judge = EffectiveSubcallUsage {
        usage: outcome.judge_effective_usage.clone(),
        estimated: outcome.judge_usage_estimated,
    };
    let panel_total: u64 = effective_panel
        .iter()
        .map(|u| u64::from(u.usage.total_tokens))
        .sum();
    let total_tokens = panel_total + u64::from(effective_judge.usage.total_tokens);
    let usage_estimated = effective_judge.estimated || effective_panel.iter().any(|u| u.estimated);
    crate::attribution::note_ensemble_tokens_charged();
    reservation
        .commit_tokens(aisix_ratelimit::TokenCharge::new(
            total_tokens,
            usage_estimated,
        ))
        .await;

    // Emit one usage event per sub-call (each panel member + the judge),
    // all sharing `request_id`. `attempt_kind` is `"panel"` / `"judge"`;
    // `attempt_index` is the member's slot for the panel and the panel size
    // for the judge. A member that failed gets its own row at its slot.
    //
    // This MUST run before the output-guardrail check on BOTH paths
    // (allow and block): the panel + judge tokens are already committed
    // above, so skipping these events on a block would under-report panel
    // usage to cp-api. The `emit_subcalls` closure is therefore defined
    // here and invoked from each branch of the guardrail match below —
    // never from the post-match continuation alone.
    // Takes `outcome` as a parameter (not a capture) so the Allow branch
    // below can mask `outcome.response` in place (#932) between the
    // guardrail check and this emit. `redactions` lands on the judge
    // event — the ensemble's terminal telemetry event.
    let emit_subcalls = |outcome: &crate::ensemble::EnsembleOutcome,
                         blocked: bool,
                         bypass: &str,
                         redactions: &crate::redact::RedactionCounts,
                         hits: &[aisix_core::GuardrailMonitorHit],
                         terminal_judge: bool| {
        emit_panel_rows(&outcome.panel, &outcome.failed, None, blocked, bypass);
        let judge_model_id = subcall_model_id(snapshot, &outcome.judge_model);
        let judge_pk =
            crate::usage_attr::ResolvedPk::resolve(snapshot, &outcome.judge_provider_key_id)
                .for_attempt(&judge_model_id);
        emit_usage_event(
            state,
            snapshot,
            &judge_pk,
            request_id,
            &judge_model_id,
            &req.model,
            api_key_id,
            200,
            started.elapsed(),
            effective_judge.usage.prompt_tokens,
            effective_judge.usage.completion_tokens,
            UsageExtras {
                cached_prompt_tokens: effective_judge.usage.cached_prompt_tokens,
                cache_write_tokens: effective_judge.usage.cache_write_tokens,
                modality: effective_judge.usage.modality,
                cache_creation_ttl: effective_judge.usage.cache_creation_ttl,
                reasoning_tokens: effective_judge.usage.reasoning_tokens,
                upstream_total_tokens: effective_judge.usage.upstream_total_tokens,
                reasoning_folded_into_completion: effective_judge
                    .usage
                    .reasoning_folded_into_completion,
                cache_creation_tokens: effective_judge.usage.cache_creation_tokens,
                cache_read_tokens: effective_judge.usage.cache_read_tokens,
                usage_estimated: effective_judge.estimated,
                estimated_counts: subcall_estimated_counts(&judge_usage, &effective_judge.usage),
                provider_request_id: crate::usage_attr::sanitize_provider_response_id(
                    &outcome.response.id,
                ),
                provider_model_version: outcome.response.model.clone(),
                service_tier: crate::ensemble::tier_value(&outcome.response),
                finish_reason: finish_reason_label(&outcome.response.finish_reason),
                bypass_reason: bypass.to_string(),
                cache_status: CacheStatus::Disabled.as_str().to_string(),
                attempt_index: ensemble_cfg.panel.len() as u32,
                attempt_kind: "judge".to_string(),
                attempt_model: outcome.judge_model.clone(),
                applied_guardrails: applied_guardrails.to_vec(),
                redacted_entity_counts: redactions.clone(),
                guardrail_monitor_hits: hits.to_vec(),
                ..UsageExtras::default()
            },
            blocked,
            client,
            /* content */ None,
            // The judge event is the ensemble's final emission. On the
            // success path it is the request's terminal event (nothing
            // else emits — `telemetry_handled_by_stream` suppresses the
            // handler's own emit); on the blocked path the outer error
            // arm emits the real terminal carrying the caller's status,
            // so the judge stays non-terminal there (AISIX-Cloud#1279).
            /* terminal */
            terminal_judge,
            /* dispatched */ true,
            audit,
        );
    };

    // Output guardrail on the synthesized answer — same contract as the
    // non-streaming path. The tokens are already committed above and the
    // per-sub-call usage events fire inside each branch (so a block still
    // bills the full panel + judge): on a block we therefore pass
    // `charge: None` rather than a judge-only `UpstreamCharge`, which
    // would double-count the judge AND still miss the panel.
    let mut ensemble_redactions = input_redactions.clone();
    let mut ensemble_monitor_hits = input_monitor_hits.clone();
    let ensemble_verdict = crate::redact::screen_response(
        resolved_chain.as_ref(),
        &mut outcome.response,
        &mut ensemble_redactions,
        &mut ensemble_monitor_hits,
        crate::redact::chat_response_whole_text,
        crate::redact::redact_chat_response,
    )
    .await
    .verdict;
    match ensemble_verdict {
        GuardrailVerdict::Allow => {}
        GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } => {
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "output",
                model = %req.model,
                reason = %reason,
                "guardrail blocked ensemble response"
            );
            // Block is not a bypass, so the output guardrail did not mutate
            // `bypass_reason`; carry the input-only bypass (if any).
            crate::attribution::settle_ensemble();
            emit_subcalls(
                &outcome,
                true,
                &bypass_reason.clone().unwrap_or_default(),
                // The outer error arm's terminal event carries both.
                &crate::redact::RedactionCounts::new(),
                &[],
                /* terminal_judge */ false,
            );
            return Err(DispatchFailure::new(
                Some(model_id.to_string()),
                None,
                crate::error::guardrail_block_error(
                    "response",
                    guardrail_name.as_deref(),
                    unavailable.as_deref(),
                ),
            ));
        }
        GuardrailVerdict::Bypass { reason } => {
            // First bypass wins — keep an earlier input bypass if present.
            if bypass_reason.is_none() {
                bypass_reason = Some(reason);
            }
        }
    }
    // Allow / Bypass continuation: emit the (non-blocked) sub-call events
    // with the final bypass value (which an output bypass above may have set).
    crate::attribution::settle_ensemble();
    emit_subcalls(
        &outcome,
        false,
        &bypass_reason.clone().unwrap_or_default(),
        &ensemble_redactions,
        &ensemble_monitor_hits,
        /* terminal_judge */ true,
    );

    // The synthesized answer is the client-facing response, rendered with
    // the requested (ensemble) model name. `telemetry_handled_by_stream`
    // is reused as the "telemetry already emitted, do not double-emit"
    // flag — `chat_completions` skips its own `emit_usage_event` when it
    // is set, exactly as it does for the streaming path.
    // #614: the client-facing response reports the AGGREGATE usage — every
    // panel member plus the judge (api7/AISIX-Cloud#804) — so the caller sees
    // the full fan-out cost, not just the judge sub-call's. The per-sub-call
    // breakdown stays in the usage events emitted above (`judge_usage` carried
    // the judge-only count for its event; starting the fold from it adds the
    // judge once, then every panel member).
    let aggregate_usage = crate::ensemble::billed_calls(&outcome.panel, &outcome.failed)
        .fold(judge_usage.clone(), |acc, p| acc.saturating_add(&p.usage));
    let metric_usage = effective_panel
        .iter()
        .fold(effective_judge.usage.clone(), |acc, p| {
            acc.saturating_add(&p.usage)
        });
    outcome.response.usage = aggregate_usage.clone();
    let (response, _) =
        Wire::for_target(client, false).unary(created_ts, outcome.response, &req.model, None);
    Ok(Success {
        response,
        // No single provider/model/key governs an ensemble response.
        provider: "ensemble".to_string(),
        model_id: model_id.to_string(),
        // Per-sub-call UsageEvents were emitted above, while record_success
        // consumes these aggregate fields for the request-level Prometheus
        // token families keyed by the ensemble alias.
        prompt_tokens: Some(u64::from(metric_usage.prompt_tokens)),
        completion_tokens: Some(u64::from(metric_usage.completion_tokens)),
        total_tokens: Some(u64::from(metric_usage.total_tokens)),
        usage_estimated: false,
        estimated_counts: Default::default(),
        cached_prompt_tokens: metric_usage.cached_prompt_tokens,
        cache_write_tokens: metric_usage.cache_write_tokens,
        modality: metric_usage.modality,
        cache_creation_ttl: metric_usage.cache_creation_ttl,
        reasoning_tokens: metric_usage.reasoning_tokens,
        // Request-level aggregate for Prometheus; the per-sub-call
        // UsageEvents above carry each upstream's own totals.
        upstream_total_tokens: 0,
        reasoning_folded_into_completion: 0,
        cache_creation_tokens: metric_usage.cache_creation_tokens,
        cache_read_tokens: metric_usage.cache_read_tokens,
        provider_request_id: String::new(),
        provider_model_version: String::new(),
        service_tier: None,
        provider_key_id: crate::request_metrics::UNKNOWN.to_string(),
        upstream_model: crate::request_metrics::UNKNOWN.to_string(),
        finish_reason: String::new(),
        bypass_reason,
        cache_status: CacheStatus::Disabled,
        cache_hit_layer: None,
        cache_similarity: None,
        cache_hit_saved_input_tokens: 0,
        cache_hit_saved_output_tokens: 0,
        // Telemetry already emitted per-sub-call above; suppress the
        // handler's own entry-level emission.
        telemetry_handled_by_stream: true,
        // Not a routing request — no `x-aisix-served-by` header.
        served_by_target: None,
        served_by_route: None,
        routing: RoutingTelemetry::default(),
        captured_content: None,
    })
}

/// Wire-shape label for `FinishReason`. cp-api stores this verbatim
/// in `dpmgr_usage_events.finish_reason`; the dashboard reads it back
/// to distinguish normal stops from truncation / content_filter.
fn finish_reason_label(reason: &aisix_gateway::FinishReason) -> String {
    use aisix_gateway::FinishReason;
    match reason {
        FinishReason::Stop => "stop".into(),
        FinishReason::Length => "length".into(),
        FinishReason::ContentFilter => "content_filter".into(),
        FinishReason::ToolCalls => "tool_calls".into(),
        FinishReason::Other(s) => s.clone(),
        FinishReason::Failed(_) => "error".into(),
    }
}

#[allow(clippy::too_many_arguments)]
fn record_success(
    endpoint: &'static str,
    state: &ProxyState,
    // Resolved once by the caller and shared by `record` + `record_usage`
    // below, which each used to look the same row up (#941).
    pk: &crate::usage_attr::ResolvedPk<'_>,
    auth: &AuthenticatedKey,
    provider: &str,
    model: &str,
    // #890 req-4 client type + req-1/req-2 dimensions.
    client_type: &str,
    stream: bool,
    is_fallback: bool,
    status: u16,
    s: &Success,
    elapsed: Duration,
    // `Some(request start)` when the response is a stream whose terminal
    // emitter owns the request's end: its request samples are returned to be
    // parked beside the access-log line instead of recorded at the head.
    stream_started: Option<std::time::Instant>,
) -> Option<crate::request_metrics::PendingRequestMetrics> {
    let caller = crate::request_metrics::Caller::new(auth);
    let request_upstream = crate::request_metrics::Upstream {
        provider,
        model,
        upstream_model: &s.upstream_model,
        pk: pk.labels(),
        stream,
        is_fallback,
    };
    let deferred = match stream_started {
        Some(started) => Some(
            crate::request_metrics::PendingRequestMetrics::at_stream_end(
                state,
                endpoint,
                caller,
                request_upstream,
                started,
            ),
        ),
        None => {
            crate::request_metrics::record(
                state,
                endpoint,
                caller,
                request_upstream,
                status,
                aisix_obs::ErrorSource::None,
                elapsed,
            );
            None
        }
    };
    // Non-streaming path only; streaming tokens arrive in the SSE
    // on_complete and are recorded there. All-zero is a no-op, which is what
    // the streaming branch reaching here produces.
    // #1002: `s.total_tokens` is the cache-inclusive canonical total.
    // A response-cache hit reached no upstream, so it read and wrote none of
    // its prompt cache.
    let prompt_cache = |tokens: u32| match s.cache_hit_layer {
        Some(_) => 0,
        None => tokens,
    };
    crate::request_metrics::record_usage(
        state,
        endpoint,
        caller,
        crate::request_metrics::Upstream {
            provider,
            model,
            upstream_model: &s.upstream_model,
            pk: pk.labels(),
            stream,
            is_fallback,
        },
        crate::request_metrics::Tokens {
            input: s.prompt_tokens.unwrap_or(0).min(u64::from(u32::MAX)) as u32,
            output: s.completion_tokens.unwrap_or(0).min(u64::from(u32::MAX)) as u32,
            total: s.total_tokens.unwrap_or(0).min(u64::from(u32::MAX)) as u32,
            cached: prompt_cache(s.cached_prompt_tokens),
            cache_read: prompt_cache(s.cache_read_tokens),
            cache_creation: prompt_cache(s.cache_creation_tokens),
            client_type,
        },
    );
    deferred
}

/// Push one telemetry event onto the CP-side sink **and** fan it out
/// to every per-env OTLP/HTTP exporter in the live snapshot.
/// Non-blocking on both legs: the CP sink drops on full queue, the
/// OTLP fan-out detaches a tokio task per exporter. Centralised here
/// so success / error / streaming / cache-hit paths share one event
/// construction and the two emit legs stay in lockstep.
#[allow(clippy::too_many_arguments)]
fn emit_usage_event(
    state: &ProxyState,
    // The request's snapshot and the attempt's ProviderKey, both resolved
    // by the caller (#941). Each event names its OWN attempt's key — a
    // panel member, a judge, a failed fallback — so the resolution belongs
    // at the call site, not here.
    snap: &aisix_core::AisixSnapshot,
    pk: &crate::usage_attr::ResolvedPk<'_>,
    request_id: &str,
    model_id: &str,
    requested_model: &str,
    api_key_id: &str,
    status_code: u16,
    elapsed: Duration,
    prompt_tokens: u32,
    completion_tokens: u32,
    extras: UsageExtras,
    guardrail_blocked: bool,
    client: &ClientContext,
    content: Option<CapturedContent>,
    // Whether this event ends the request (AISIX-Cloud#1279): the terminal
    // event carries the trace's SERVER + logical spans; a non-terminal one
    // (a failed attempt, an ensemble panel member / judge sub-call) carries
    // its own attempt span alone.
    terminal: bool,
    // Whether the work this event describes actually reached an upstream.
    // A cache hit and a pre-dispatch error pass false; `emit_usage` then
    // drops the handler time they pass as `elapsed` from the upstream
    // latency and fabricates no upstream CLIENT span.
    dispatched: bool,
    // The request's enforced-guardrail audit handle (AISIX-Cloud#1330).
    audit: &crate::usage_attr::GuardrailAudit,
) {
    // Per-PK telemetry attribution tags. An unresolved key (the
    // pre-dispatch error paths) yields default (all empty / false) tags →
    // wire fields skip-serialize → cp-api stores NULL. See
    // AISIX-Cloud#436.
    let tags = pk.telemetry_tags();
    let mut event = UsageEvent {
        request_id: request_id.to_string(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        model_id: model_id.to_string(),
        api_key_id: api_key_id.to_string(),
        requested_model: requested_model.to_string(),
        prompt_tokens,
        completion_tokens: aisix_gateway::chat::recorded_completion_tokens(
            prompt_tokens,
            completion_tokens,
            extras.reasoning_tokens,
            extras.reasoning_folded_into_completion,
            extras.upstream_total_tokens,
        ),
        total_tokens: extras.upstream_total_tokens,
        cached_prompt_tokens: extras.cached_prompt_tokens,
        cache_write_tokens: extras.cache_write_tokens,
        modality_tokens: extras.modality,
        cache_creation_ttl: extras.cache_creation_ttl,
        reasoning_tokens: extras.reasoning_tokens,
        cache_creation_tokens: extras.cache_creation_tokens,
        cache_read_tokens: extras.cache_read_tokens,
        usage_estimated: extras.usage_estimated,
        estimated_counts: extras.estimated_counts,
        upstream_latency_ms: crate::attempt::measured_ms(elapsed),
        downstream_latency_ms: extras.downstream_latency_ms,
        status_code,
        provider_request_id: extras.provider_request_id,
        provider_model_version: extras.provider_model_version,
        service_tier: extras.service_tier,
        finish_reason: extras.finish_reason,
        guardrail_blocked,
        guardrail_bypassed_reason: extras.bypass_reason,
        applied_guardrails: extras.applied_guardrails,
        redacted_entity_counts: extras.redacted_entity_counts,
        guardrail_monitor_hits: extras.guardrail_monitor_hits,
        // Guardrails run once per REQUEST, not once per attempt, so only the
        // terminal event carries them — a superseded attempt (or an ensemble
        // panel member) would otherwise repeat the same hit.
        guardrail_enforced_hits: crate::usage_attr::terminal_enforced_hits(terminal, audit),
        guardrail_scores: crate::usage_attr::terminal_guardrail_scores(terminal, audit),
        cache_status: extras.cache_status,
        cache_hit_layer: extras.cache_hit_layer,
        cache_similarity: extras.cache_similarity,
        cache_hit_saved_input_tokens: extras.cache_hit_saved_input_tokens,
        cache_hit_saved_output_tokens: extras.cache_hit_saved_output_tokens,
        upstream_ttft_ms: extras.upstream_ttft_ms,
        inbound_protocol: crate::inbound_protocol_for_endpoint(client.endpoint).to_string(),
        attempt_index: extras.attempt_index,
        attempt_kind: extras.attempt_kind,
        attempt_model: extras.attempt_model,
        error_class: extras.error_class,
        error_message: extras.error_message,
        // Per-PK telemetry attribution (#302 M17 / AISIX-Cloud#436).
        // Source struct is `aisix_core::TelemetryTags`; the wire
        // shape is flat strings + a bool, with skip_serializing_if
        // covering legacy PKs that pre-date attribution.
        // Each operator-defined string is run through `sanitize_tag`
        // as defence-in-depth against log/JSON injection downstream
        // (PR #382 audit MEDIUM-3; admission-side cap tracked
        // separately).
        provider_kind: sanitize_tag(tags.kind.map(|k| k.as_str().to_owned()).unwrap_or_default()),
        provider_featured: tags.featured,
        branded_provider: sanitize_tag(tags.branded_provider.unwrap_or_default()),
        pk_label: sanitize_tag(tags.pk_label.unwrap_or_default()),
        byo_label: sanitize_tag(tags.byo_label.unwrap_or_default()),
        // Downstream client attribution (#492). Already sanitised in the
        // extractor (control-char strip + cap); IP is a formatted addr.
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        request_headers: client.request_headers.clone(),
        // MCP attribution does not apply to the chat path.
        ..Default::default()
    };
    event.reasoning_unfolded_from_completion =
        completion_tokens.saturating_sub(event.completion_tokens);
    crate::usage_attr::apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
    crate::usage_attr::report_findings(&mut event, terminal, audit);
    // Handler label "chat" matches the documented enumeration for
    // `aisix_usage_events_emitted_total` (#408). Keep `&'static str`
    // so prometheus cardinality stays bounded. Both emit legs (CP sink +
    // per-env exporter fan-out) go through the shared chokepoint, which
    // also snapshots the trace spans (AISIX-Cloud#1279).
    let usage_model =
        crate::usage_attr::usage_event_model_label(snap, &event.requested_model).into_owned();
    crate::usage_attr::emit_usage(
        state,
        snap,
        crate::operation::CHAT,
        event,
        crate::usage_attr::usage_attribution(&usage_model, pk),
        content.as_ref(),
        client.trace.as_ref(),
        terminal,
        dispatched,
    );
}

/// Defence-in-depth sanitiser for operator-defined `ProviderKey
/// .telemetry_tags` string fields before they hit the wire.
///
/// Tag values are operator-controlled (set via the dashboard's
/// provider-key form, persisted in etcd). A malicious operator with
/// PK-write privileges could craft a label like
/// `"production\u{0a}injected-internal-key: secret"` that, while
/// safely JSON-escaped on this gateway↔cp-api hop, may forge log
/// lines or muddle downstream consumers (cp-api logs, dashboards,
/// log-aggregation pipelines) if any of them ever uses
/// non-strict line-oriented parsing.
///
/// We mitigate two ways:
///   1. Strip ASCII control characters (`\n`, `\r`, `\0`, etc.)
///   2. Cap length at 256 chars
///
/// The right place to enforce this in depth is at PK admission
/// (cp-api / dashboard validation on `display_name` / tag fields).
/// This sanitiser is a belt-and-suspenders guard on the emit side
/// — it cannot prevent a malicious tag from being *stored*, but it
/// can prevent the stored value from corrupting downstream logs.
///
/// PR #382 audit MEDIUM-3.
/// The structured output parts of a buffered chat answer, read the way the
/// caller receives it (`aisix_obs::output`).
fn refusal_text(message: &aisix_gateway::ChatMessage) -> Option<&str> {
    let refusal = message.extra.get("refusal").and_then(|r| r.as_str());
    refusal.filter(|text| !text.is_empty())
}

/// A message's text followed by its refusal, the order a stream's capture
/// reads them in.
pub(crate) fn answer_with_refusal(
    message: &aisix_gateway::ChatMessage,
) -> std::borrow::Cow<'_, str> {
    let text = message.content_str();
    match refusal_text(message) {
        None => text,
        Some(refusal) if text.is_empty() => refusal.into(),
        Some(refusal) => format!("{text}{refusal}").into(),
    }
}

pub(crate) fn chat_message_output(
    message: &aisix_gateway::ChatMessage,
    cap: usize,
) -> Option<aisix_obs::OutputCapture> {
    let reasoning = message.reasoning_text();
    let refusal = refusal_text(message);
    let answer = answer_with_refusal(message);
    let mut message = serde_json::to_value(message).unwrap_or_default();
    // Reasoning the upstream answered as content parts is captured as
    // reasoning, as it is from `reasoning_content`.
    if let (Some(reasoning), Some(fields)) = (reasoning, message.as_object_mut()) {
        fields
            .entry("reasoning_content")
            .or_insert_with(|| reasoning.into_owned().into());
    }
    if refusal.is_some() {
        message["content"] = answer.into();
    }
    let body = serde_json::json!({"choices": [{"index": 0, "message": message}]});
    Some(aisix_obs::OutputCollector::from_body(
        aisix_obs::OutputWire::OpenAiChat,
        cap,
        &body,
    ))
}

pub(crate) fn sanitize_tag(s: String) -> String {
    if s.is_empty() {
        return s;
    }
    // Clean-input fast path: within the cap (≤256 bytes ⇒ ≤256 chars)
    // and no control characters means the filtered copy would be
    // byte-identical — return the input without re-collecting. This
    // runs several times per request (tags, user-agent, PK names).
    if s.len() <= 256 && !s.chars().any(|c| c.is_control()) {
        return s;
    }
    s.chars().filter(|c| !c.is_control()).take(256).collect()
}

/// The request as an exporter's captured prompt, in the shape the caller wrote
/// it: a block-array message's `content` is the array, not the derived text
/// `ChatMessage` serializes beside `content_blocks`, which would count its text
/// twice and hide its blocks from the structured content reader. Base64 media
/// is omitted here too, so this prompt, held to the end of a stream, stays
/// small.
pub(crate) fn captured_request_json(req: &ChatFormat) -> String {
    let has_blocks = |m: &aisix_gateway::ChatMessage| {
        m.content_blocks.is_some() || m.extra.contains_key("images")
    };
    if !req.messages.iter().any(has_blocks) {
        return serde_json::to_string(req).unwrap_or_default();
    }
    let Ok(mut body) = serde_json::to_value(req) else {
        return String::new();
    };
    for message in body
        .get_mut("messages")
        .and_then(serde_json::Value::as_array_mut)
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_object_mut)
    {
        if let Some(blocks) = message.shift_remove("content_blocks") {
            message.insert("content".into(), blocks);
        }
    }
    aisix_obs::sink::omit_base64_media(&mut body);
    body.to_string()
}

/// Provider-detail bundle for `emit_usage_event`. Grouped here so the
/// helper signature stays under the clippy-too-many-arguments bar
/// without losing the structural relationship between the seven new
/// fields. All seven default to "" / 0, which is exactly the
/// "no provider info / no cache or reasoning detail" case (error path,
/// streaming pre-Phase-2).
#[derive(Default)]
struct UsageExtras {
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    modality: aisix_gateway::ModalityTokens,
    cache_creation_ttl: aisix_gateway::CacheCreationTtl,
    reasoning_tokens: u32,
    /// `UsageStats::upstream_total_tokens` — the event's `total_tokens`.
    upstream_total_tokens: u32,
    /// `UsageStats::reasoning_folded_into_completion`, subtracted back out
    /// of the recorded completion.
    reasoning_folded_into_completion: u32,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
    /// True when any token counter was filled by the local estimator
    /// because the upstream reported no usage (AISIX-Cloud#1074). Lands
    /// on `UsageEvent::usage_estimated`.
    usage_estimated: bool,
    estimated_counts: aisix_obs::EstimatedCounts,
    provider_request_id: String,
    provider_model_version: String,
    service_tier: Option<String>,
    finish_reason: String,
    /// Set when at least one guardrail returned `Bypass` for this
    /// request (remote-API guardrail upstream unreachable +
    /// `fail_open=true`). Goes onto
    /// `dpmgr_usage_events.guardrail_bypassed_reason`. Default empty
    /// string = no bypass; cp-api stores NULL in that case.
    bypass_reason: String,
    /// Lowercased `CacheStatus` (`"hit"` / `"miss"` / `"disabled"` /
    /// `"bypass"`). Empty default for the error path where the cache
    /// lookup never fired. Goes onto `dpmgr_usage_events.cache_status`.
    cache_status: String,
    /// On a cache hit, the matching layer (`"exact"` / `"semantic"`).
    /// Empty otherwise. Goes onto `usage_events.cache_hit_layer`.
    cache_hit_layer: String,
    /// On a semantic cache hit, the request↔entry cosine similarity.
    /// `None` otherwise. Goes onto `usage_events.cache_similarity`.
    cache_similarity: Option<f32>,
    /// On a cache HIT, the cached response's prompt + completion
    /// tokens. Zero otherwise. cp-api prices the saved cost on ingest
    /// from these + its pricing catalog (see #88).
    cache_hit_saved_input_tokens: u32,
    cache_hit_saved_output_tokens: u32,
    /// Attempt-scoped time to the upstream's first generated chunk.
    upstream_ttft_ms: u32,
    /// Request-scoped time until the caller got its first usable byte.
    /// Set only on the attempt that delivered the terminal response;
    /// left 0 on the others so a request carries exactly one figure.
    downstream_latency_ms: u32,
    // ─── Per-attempt telemetry (#655) ───
    /// 0-based attempt index within the request.
    attempt_index: u32,
    /// `"initial"` / `"retry"` / `"fallback"`. Empty defaults to
    /// `"initial"` on the wire.
    attempt_kind: String,
    /// Routing target display name for this attempt; empty for direct.
    attempt_model: String,
    /// Bounded error class for a failed attempt; empty on success.
    error_class: String,
    /// Short error message for a failed attempt; empty on success.
    error_message: String,
    /// The `{kind, hook}` set of guardrails that governed this request,
    /// captured at chain-resolve time. Lands on
    /// `dpmgr_usage_events.applied_guardrails` so the dashboard can show
    /// which guardrails ran (#379). Empty for the guardrail-free path and
    /// for requests rejected before resolution.
    applied_guardrails: Vec<AppliedGuardrail>,
    /// Per-detector PII mask counts for this request, input + output
    /// merged (#932). Lands on `usage_events.redacted_entity_counts`.
    /// Detector names only, never matched values. Empty = no redaction.
    redacted_entity_counts: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations for this request, input +
    /// output merged (AISIX-Cloud#562). Lands on
    /// `usage_events.guardrail_monitor_hits`. Empty = no monitor hit.
    guardrail_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
}

/// Emit one zero-token `UsageEvent` per FAILED attempt of a request
/// (#655). The winning attempt (and pre-dispatch errors) are emitted
/// separately by the caller. No-op when there are no failed attempts
/// (direct-model success / pre-dispatch error). Each event shares the
/// request's `request_id` (the trace key) and carries this attempt's
/// status / error / latency.
#[allow(clippy::too_many_arguments)]
fn emit_failed_attempts(
    state: &ProxyState,
    snap: &aisix_core::AisixSnapshot,
    request_id: &str,
    requested_model: &str,
    api_key_id: &str,
    client: &ClientContext,
    applied_guardrails: &[AppliedGuardrail],
    attempts: &[AttemptRecord],
    // AISIX-Cloud#1279: on the all-failed path the LAST failed attempt's
    // event is the request's terminal emission (there is no other), so it
    // carries the trace's SERVER + logical spans. False on the success
    // path, where the winner's event is the terminal one.
    terminal_last: bool,
    // The request's enforced-guardrail audit handle (AISIX-Cloud#1330);
    // stamped only on the event this call marks terminal.
    audit: &crate::usage_attr::GuardrailAudit,
    usage_key_known: bool,
) {
    let last_failed = attempts.iter().rposition(|a| !a.success);
    for (i, rec) in attempts.iter().enumerate().filter(|(_, a)| !a.success) {
        // Each failed attempt hit its own target, hence its own key.
        let pk = crate::usage_attr::ResolvedPk::resolve(snap, &rec.provider_key_id)
            .for_attempt(&rec.target_model_id)
            .with_usage_key_if(usage_key_known);
        emit_usage_event(
            state,
            snap,
            &pk,
            request_id,
            // Each failed attempt records the TARGET it actually hit
            // (AISIX-Cloud#790), not the group it was resolved from.
            &rec.target_model_id,
            requested_model,
            api_key_id,
            rec.status,
            Duration::from_millis(u64::from(rec.latency_ms)),
            /* prompt_tokens */ 0,
            /* completion_tokens */ 0,
            UsageExtras {
                attempt_index: rec.index,
                attempt_kind: rec.kind.to_string(),
                attempt_model: rec.target_model.clone(),
                error_class: rec.error_class.clone(),
                error_message: rec.error_message.clone(),
                applied_guardrails: applied_guardrails.to_vec(),
                // Same reason as the pre-dispatch failure event: the
                // bypass is a request-scoped fact and every attempt of a
                // request that failed open went upstream unscreened.
                bypass_reason: crate::usage_attr::bypass_reason(audit),
                ..UsageExtras::default()
            },
            /* guardrail_blocked */ false,
            client,
            None,
            /* terminal */ terminal_last && Some(i) == last_failed,
            // The record's own network-boundary fact: a rate-limit-refused
            // attempt never reached an upstream.
            /* dispatched */
            rec.dispatched,
            audit,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_access_log(
    method: &str,
    path: &str,
    status: u16,
    latency: Duration,
    provider: Option<&str>,
    model: Option<&str>,
    api_key_id: Option<&str>,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    total_tokens: Option<u64>,
    request_id: &str,
    // Winning attempt's provider response id; empty when unknown at this
    // point (streaming, cache hit, guardrail block, pre-dispatch error).
    provider_request_id: Option<&str>,
    routing: &RoutingTelemetry,
    error: Option<&ProxyError>,
    // How the response cache answered, for a caller that holds the verdict
    // — the buffered success exit, the only one that can tell a miss from
    // a bypass. `None` falls back to the request's attribution cell, which
    // records a HIT and nothing else, so an exit that never saw the gate
    // still reports one (AISIX-Cloud#1571).
    cache: Option<aisix_obs::CacheAccessLog<'_>>,
) {
    let (error_kind, error) = match error {
        Some(e) => {
            let (kind, msg) = crate::attempt::access_log_error(e);
            (Some(kind), Some(msg))
        }
        None => (None, None),
    };
    // Per #655 the access log stays ONE line per request (the transport
    // plane), carrying user-perceived `latency` + the final status plus a
    // routing summary. The per-attempt detail lives in telemetry only.
    let summary = routing.access_log_summary();
    let target = crate::attribution::AccessLogTarget::current();
    crate::attribution::emit_access_log(AccessLog {
        method,
        path,
        status,
        latency,
        duration: latency,
        provider,
        model,
        upstream_model: target.upstream_model(),
        provider_key_id: target.provider_key_id(),
        api_key_id,
        prompt_tokens,
        completion_tokens,
        total_tokens,
        request_id,
        provider_request_id: provider_request_id.filter(|s| !s.is_empty()),
        served_by_model: summary.served_by_model,
        routing_attempt_count: summary.attempt_count,
        routing_fallback_count: summary.fallback_count,
        error_kind,
        error: error.as_deref(),
        mcp: None,
        cache: cache.or_else(|| target.cache()),
        request_body_bytes: None,
        response_body_bytes: None,
    });
}

fn created_ts() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Build the SSE stream for a streaming chat response.
///
/// As chunks flow through, we observe each chunk's `usage` field. The
/// upstream typically emits the final usage block on the *last* chunk
/// (OpenAI when `stream_options.include_usage=true`; Anthropic on the
/// `message_delta` carrying `output_tokens`). We carry forward the
/// most recently seen `total_tokens` and, on stream end, hand it to
/// `on_complete` so the caller can post-account it against TPM/TPD.
///
/// Pre-fix the streaming path called `reservation.commit_tokens(0)`
/// up front and never revisited the counter, leaving TPM caps silently
/// bypassed for all streaming traffic and the cost/usage telemetry
/// reporting `$0`. See issue #108.
///
/// `on_complete` runs **once** at end-of-stream. It also runs on the
/// disconnect path (the Drop of the upstream Stream returning `None`
/// — the same loop exit). Errors mid-stream still terminate the loop
/// normally, so partial-response cases commit whatever tokens were
/// observed.
/// What `build_sse_stream` extracts from the upstream stream and hands
/// to `on_complete` once the terminal chunk arrives. Sourced from the
/// `usage` block on whichever chunk carried it (typically the last one
/// before `[DONE]`) plus the most-recently-seen `chunk.id` /
/// `chunk.model` / `chunk.finish_reason`. Each numeric field defaults
/// to 0 (and string field to "") when the upstream never emits a
/// `usage` block — for example, an OpenAI streaming request without
/// `stream_options.include_usage=true`. Callers are responsible for
/// treating 0 as "no signal" the same way the non-streaming path
/// treats `prompt_tokens.unwrap_or(0)`.
#[derive(Default)]
struct StreamCompletion {
    prompt_tokens: u32,
    completion_tokens: u32,
    /// Which of the two counts above a usage frame reported.
    usage_reported: aisix_gateway::ReportedCounts,
    estimated_counts: aisix_obs::EstimatedCounts,
    /// `u64` because the rate-limit accounting consumer (TPM cap)
    /// uses u64; cp-api's wire-shape `prompt_tokens` is u32 but
    /// cumulative-tokens accounting can overflow u32 over a long key.
    total_tokens: u64,
    /// See `aisix_gateway::chat::merge_stream_upstream_total`; `None`
    /// until a usage frame arrives.
    upstream_total_tokens: Option<u32>,
    /// The latest usage frame's value, not the max: Gemini decides the
    /// fold per frame, and only the final frame's decision matches the
    /// max-merged completion.
    reasoning_folded_into_completion: u32,
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    modality: aisix_gateway::ModalityTokens,
    cache_creation_ttl: aisix_gateway::CacheCreationTtl,
    reasoning_tokens: u32,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
    provider_request_id: String,
    provider_model_version: String,
    service_tier: Option<String>,
    finish_reason: String,
    /// `true` when an OUTPUT guardrail blocked the response at
    /// end-of-stream (per #204). Read by the on_complete telemetry
    /// closure so `usage_events.guardrail_blocked` reflects the
    /// streaming-blocked path the same way the non-streaming path
    /// already does.
    guardrail_blocked: bool,
    /// The refusal that `guardrail_blocked` records; see
    /// [`crate::attempt::RecordsStreamRefusal`].
    refusal: Option<crate::attempt::StreamRefusal>,
    /// First Bypass reason observed at end-of-stream (per #204
    /// audit H1). The non-streaming path captures Bypass into the
    /// telemetry envelope so operators can audit which policy
    /// fail-opened on a streamed response. Empty string = no bypass.
    /// First-bypass-wins matches the non-streaming convention.
    bypass_reason: String,
    /// Attempt-scoped time to the UPSTREAM's first generated chunk.
    /// Set once when that chunk arrives in `build_sse_stream`.
    upstream_ttft_ms: u32,
    /// Request-scoped time until the first chunk was handed DOWNSTREAM.
    /// Under a hold-back output guardrail this trails
    /// `upstream_ttft_ms` by the scan; without one they nearly coincide.
    /// 0 when the stream ended before any content reached the client.
    downstream_latency_ms: u32,
    /// Count of SSE events the **consumer actually pulled** from the
    /// stream — incremented on the post-yield resume in
    /// `build_sse_stream`. `async_stream::stream!` semantics: code
    /// AFTER a `yield` runs only when the consumer asks for the
    /// next item, so this counter is a reliable "delivered-to-the-
    /// client" signal even when the consumer disconnects mid-stream.
    ///
    /// `CompleteOnDrop::drop` uses this to gate `completion_tokens`:
    /// if the consumer disconnected before any chunk reached them
    /// (`chunks_delivered == 0`), the upstream's `usage` block is
    /// irrelevant — the customer must not be billed for tokens that
    /// never crossed the wire. Issue #419.
    chunks_delivered: u32,
    /// Assembled assistant text for content-capturing exporters, accumulated
    /// across chunks ONLY when an exporter wants full content (bounded to the
    /// capture cap). Empty otherwise. Read by the on_complete telemetry
    /// closure; never reaches the CP sink.
    response_text: String,
    /// Generated output (content + reasoning + tool-call text) accumulated
    /// for the token-estimation fallback (AISIX-Cloud#1074). Always on —
    /// the terminal usage chunk that would make it unnecessary arrives
    /// only at end-of-stream — but bounded to
    /// `token_estimate::OUTPUT_ACCUMULATION_CAP`. Unlike `response_text`
    /// this never leaves the process: it is tokenized in
    /// `CompleteOnDrop::drop` when the upstream reported no usage, then
    /// discarded.
    est_output_text: String,
    /// True when `CompleteOnDrop::drop` filled any token counter from the
    /// local estimator because the upstream never reported it. Threaded
    /// into `UsageEvent::usage_estimated` by the on_complete closure.
    usage_estimated: bool,
    /// Per-detector PII mask counts applied to the held stream at release
    /// (#932). Merged with the input-side counts by the on_complete
    /// telemetry closure. Detector names only, never matched values.
    redacted_entity_counts: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations made by the end-of-stream
    /// output checks (AISIX-Cloud#562). Merged with the input-side hits
    /// by the on_complete telemetry closure.
    monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// `true` once the generator reached its own end — upstream EOF with
    /// nothing held back, an error frame, or an output-guardrail block. It
    /// stays `false` only when the consumer went away first, because `async_stream::stream!`
    /// then simply stops resuming the body and the tail never runs. That
    /// makes it the one signal at the Drop site that distinguishes a
    /// delivered response from an abandoned one, which the telemetry
    /// closure turns into `499` (see `CLIENT_CLOSED_REQUEST`).
    ///
    /// Distinct from `chunks_delivered`: a stream can deliver chunks and
    /// still be abandoned midway, and a zero-chunk stream can still
    /// legitimately reach its end (an immediate error frame).
    reached_end: bool,
    /// Whether any chunk carried something an answer is made of
    /// ([`carries_answer`]).
    answered: bool,
    /// The upstream error that ended the stream after its `200` went out,
    /// if one did. The terminal usage event reports it instead of a `200`.
    failure: Option<crate::attempt::StreamFailure>,
}

/// Whether `chunk` carries something an answer is made of: generated output
/// of any kind, or a finish reason. A role, usage and stream metadata are not.
fn carries_answer(chunk: &aisix_gateway::ChatChunk) -> bool {
    let d = &chunk.delta;
    chunk.finish_reason.is_some()
        || d.content.as_deref().is_some_and(|t| !t.is_empty())
        || d.reasoning_content
            .as_deref()
            .is_some_and(|t| !t.is_empty())
        || d.tool_calls.as_ref().is_some_and(|calls| !calls.is_empty())
        || d.audio.is_some()
        || !d.reasoning_blocks.is_empty()
        || d.extra.values().any(|v| !v.is_null())
}

impl StreamCompletion {
    /// Record a stream the upstream closed without a single piece of an
    /// answer: a failure, as on `/v1/messages` and `/v1/responses`.
    fn record_empty_stream(&mut self) -> aisix_gateway::BridgeError {
        let err = aisix_gateway::BridgeError::StreamAborted;
        self.failure = Some(crate::attempt::StreamFailure {
            error_message: crate::responses_bridge::EMPTY_STREAM_MESSAGE.to_string(),
            ..crate::attempt::StreamFailure::from_bridge(&err)
        });
        err
    }

    fn observe_source(&mut self, id: &str, model: &str) {
        if !id.is_empty() {
            self.provider_request_id = crate::usage_attr::sanitize_provider_response_id(id);
        }
        if !model.is_empty() {
            model.clone_into(&mut self.provider_model_version);
        }
    }

    /// Record what `chunk` says of the answer, and what it generated.
    fn observe_answer(&mut self, chunk: &aisix_gateway::ChatChunk) {
        self.observe_source(&chunk.id, &chunk.model);
        if let Some(tier) = &chunk.service_tier {
            self.service_tier = Some(tier.as_str().to_owned());
        }
        self.answered |= carries_answer(chunk);
        // The record describes choice zero, including its finish reason, as a
        // buffered answer's does.
        if let Some(fr) = chunk
            .finish_reason
            .as_ref()
            .filter(|_| chunk.choice_index == 0)
        {
            self.finish_reason = finish_reason_label(fr);
        }
        // Token-estimation accumulator (AISIX-Cloud#1074): all
        // generated output — content, reasoning, tool-call text —
        // bounded to its own cap. Always on: whether the fallback
        // is needed is only known at end-of-stream.
        {
            use crate::token_estimate::push_capped;
            if let Some(text) = chunk.delta.content.as_deref() {
                push_capped(&mut self.est_output_text, text);
            }
            if let Some(text) = chunk.delta.reasoning_content.as_deref() {
                push_capped(&mut self.est_output_text, text);
            }
            for tc in chunk.delta.tool_calls.iter().flatten() {
                for text in crate::token_estimate::tool_call_texts(tc) {
                    push_capped(&mut self.est_output_text, text);
                }
            }
            if let Some(f) = chunk.delta.extra.get("function_call") {
                for key in ["name", "arguments"] {
                    if let Some(t) = f.get(key).and_then(|v| v.as_str()) {
                        push_capped(&mut self.est_output_text, t);
                    }
                }
            }
        }
    }

    /// Fold one usage report into `stream_usage` and the record.
    fn observe_usage(
        &mut self,
        u: &aisix_gateway::chat::UsageStats,
        stream_usage: &mut Option<aisix_gateway::chat::UsageStats>,
    ) {
        let acc = match stream_usage.as_ref() {
            Some(prev) => prev.max_fieldwise(u),
            None => u.clone(),
        };
        self.prompt_tokens = acc.prompt_tokens;
        self.completion_tokens = acc.completion_tokens;
        self.usage_reported = acc.reported;
        self.total_tokens = acc.total_tokens as u64;
        self.cache_write_tokens = acc.cache_write_tokens;
        self.modality = acc.modality;
        self.cache_creation_ttl = acc.cache_creation_ttl;
        self.cached_prompt_tokens = acc.cached_prompt_tokens;
        self.reasoning_tokens = acc.reasoning_tokens;
        self.cache_creation_tokens = acc.cache_creation_tokens;
        self.cache_read_tokens = acc.cache_read_tokens;
        aisix_gateway::chat::merge_stream_upstream_total(
            &mut self.upstream_total_tokens,
            u.upstream_total_tokens,
        );
        self.reasoning_folded_into_completion = u.reasoning_folded_into_completion;
        *stream_usage = Some(acc);
    }

    /// What the stream charges to its TPM/TPD layers.
    fn token_charge(&self) -> aisix_ratelimit::TokenCharge {
        aisix_ratelimit::TokenCharge::new(self.total_tokens, self.usage_estimated)
    }
}

impl crate::attempt::RecordsStreamRefusal for StreamCompletion {
    fn refusal_slots(&mut self) -> (&mut bool, &mut Option<crate::attempt::StreamRefusal>) {
        (&mut self.guardrail_blocked, &mut self.refusal)
    }
}

/// The terminal usage-event status of a chat stream; see
/// [`crate::attempt::guarded_stream_status`].
fn stream_terminal_status(comp: &StreamCompletion) -> u16 {
    crate::attempt::guarded_stream_status(
        comp.guardrail_blocked,
        comp.reached_end,
        comp.failure.as_ref(),
    )
}

/// Parameters needed to run output-guardrail evaluation at
/// end-of-stream. Per #204 the streaming path used to skip output
/// guardrails entirely — a `kind: "keyword"` deny-list could be
/// trivially bypassed by setting `stream: true`. Buffer-then-check
/// is the right cadence for blocking guardrails (per-chunk evaluation
/// would still leak prefix bytes 1..N-1 by the time chunk N matches).
struct StreamGuardrailContext {
    chain: Arc<dyn aisix_guardrails::Guardrail>,
    /// `chain` without the request's audit log, for masking the content
    /// capture; `None` when nothing captures content.
    capture_chain: Option<Arc<aisix_guardrails::GuardrailChain>>,
    /// Surface in tracing only; the wire envelope is intentionally
    /// generic per #153 ("response blocked by content policy").
    model_name: String,
}

fn subcall_model_id(snap: &AisixSnapshot, display_name: &str) -> String {
    snap.models
        .get_by_name(display_name)
        .map(|entry| entry.id.clone())
        .unwrap_or_default()
}

/// The request-scoped inputs every ensemble sub-call row carries, owned so
/// they can outlive the dispatch frame (a stream's completion, a guard that
/// fires on drop).
#[derive(Clone)]
struct EnsembleRowCtx {
    request_id: String,
    client_model: String,
    api_key_id: String,
    applied_guardrails: Vec<AppliedGuardrail>,
    audit: crate::usage_attr::GuardrailAudit,
    client: ClientContext,
    started: Instant,
}

/// A failed ensemble sub-call's row: the zero-token row a failed routing
/// attempt gets (`emit_failed_attempts`), or one with the usage of an answer
/// the upstream broke off, naming the member's own model and key, at `index`.
fn emit_failed_subcall(
    state: &ProxyState,
    snap: &AisixSnapshot,
    ctx: &EnsembleRowCtx,
    failure: &crate::ensemble::SubcallFailure,
    index: u32,
    bypass: &str,
) {
    if let Some(billed) = &failure.billed {
        let sub = EnsembleSubcall::of(snap, billed);
        let extras = UsageExtras {
            error_class: failure.error_class.to_string(),
            error_message: failure.error_message.clone(),
            ..sub.extras(ctx, failure.kind, index, bypass)
        };
        sub.emit_extras(
            state,
            snap,
            ctx,
            failure.status,
            extras,
            /* blocked */ false,
        );
        return;
    }
    let target = snap.models.get_by_name(&failure.model);
    let target_model_id = target
        .as_ref()
        .map(|entry| entry.id.clone())
        .unwrap_or_default();
    let usage_key_known = !failure.provider_key_id.is_empty();
    let provider_key_id = if usage_key_known {
        failure.provider_key_id.clone()
    } else {
        target
            .and_then(|entry| entry.value.provider_key_id.clone())
            .unwrap_or_default()
    };
    emit_failed_attempts(
        state,
        snap,
        &ctx.request_id,
        &ctx.client_model,
        &ctx.api_key_id,
        &ctx.client,
        &ctx.applied_guardrails,
        &[AttemptRecord {
            index,
            kind: failure.kind,
            target_model: failure.model.clone(),
            target_model_id,
            provider_key_id,
            status: failure.status,
            success: false,
            error_class: failure.error_class.to_string(),
            error_message: failure.error_message.clone(),
            latency_ms: failure.latency_ms,
            dispatched: failure.dispatched,
            request_error: false,
        }],
        /* terminal_last */ false,
        &ctx.audit,
        usage_key_known,
    );
}

/// Emit an ensemble's panel rows in `attempt_index` order — each member
/// that answered (`answered`, keyed by slot) and each that failed — then
/// the judge's row when the judge call failed. A successful judge's row is
/// the caller's to emit: it carries the request's terminal fields.
#[allow(clippy::too_many_arguments)]
fn emit_ensemble_rows(
    state: &ProxyState,
    snap: &AisixSnapshot,
    ctx: &EnsembleRowCtx,
    answered: &[(u32, EnsembleSubcall)],
    failed: &[crate::ensemble::SubcallFailure],
    judge_failed: Option<&crate::ensemble::SubcallFailure>,
    blocked: bool,
    bypass: &str,
) {
    let mut rows: Vec<(
        u32,
        Result<&EnsembleSubcall, &crate::ensemble::SubcallFailure>,
    )> = answered
        .iter()
        .map(|(slot, row)| (*slot, Ok(row)))
        .chain(failed.iter().map(|f| (f.index, Err(f))))
        .collect();
    rows.sort_by_key(|(index, _)| *index);
    for (index, row) in rows {
        match row {
            Ok(row) => row.emit(state, snap, ctx, "panel", index, blocked, bypass),
            Err(failure) => emit_failed_subcall(state, snap, ctx, failure, index, bypass),
        }
    }
    if let Some(judge) = judge_failed {
        emit_failed_subcall(state, snap, ctx, judge, judge.index, bypass);
    }
}

/// One ensemble sub-call that round-tripped an upstream, resolved for its
/// usage row.
struct EnsembleSubcall {
    model_id: String,
    provider_key_id: String,
    attempt_model: String,
    usage: aisix_gateway::chat::UsageStats,
    usage_estimated: bool,
    estimated_counts: aisix_obs::EstimatedCounts,
    service_tier: Option<String>,
}

impl EnsembleSubcall {
    fn of(snap: &AisixSnapshot, outcome: &crate::ensemble::PanelOutcome) -> Self {
        Self {
            model_id: subcall_model_id(snap, &outcome.model),
            provider_key_id: outcome.provider_key_id.clone(),
            attempt_model: outcome.model.clone(),
            usage: outcome.effective_usage.clone(),
            usage_estimated: outcome.usage_estimated,
            estimated_counts: subcall_estimated_counts(&outcome.usage, &outcome.effective_usage),
            service_tier: outcome.service_tier.clone(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit(
        &self,
        state: &ProxyState,
        snap: &AisixSnapshot,
        ctx: &EnsembleRowCtx,
        attempt_kind: &str,
        attempt_index: u32,
        blocked: bool,
        bypass: &str,
    ) {
        let extras = self.extras(ctx, attempt_kind, attempt_index, bypass);
        self.emit_extras(state, snap, ctx, 200, extras, blocked);
    }

    fn extras(
        &self,
        ctx: &EnsembleRowCtx,
        attempt_kind: &str,
        attempt_index: u32,
        bypass: &str,
    ) -> UsageExtras {
        UsageExtras {
            cached_prompt_tokens: self.usage.cached_prompt_tokens,
            cache_write_tokens: self.usage.cache_write_tokens,
            modality: self.usage.modality,
            cache_creation_ttl: self.usage.cache_creation_ttl,
            reasoning_tokens: self.usage.reasoning_tokens,
            upstream_total_tokens: self.usage.upstream_total_tokens,
            reasoning_folded_into_completion: self.usage.reasoning_folded_into_completion,
            cache_creation_tokens: self.usage.cache_creation_tokens,
            cache_read_tokens: self.usage.cache_read_tokens,
            usage_estimated: self.usage_estimated,
            estimated_counts: self.estimated_counts,
            service_tier: self.service_tier.clone(),
            bypass_reason: bypass.to_string(),
            cache_status: CacheStatus::Disabled.as_str().to_string(),
            attempt_index,
            attempt_kind: attempt_kind.to_string(),
            attempt_model: self.attempt_model.clone(),
            applied_guardrails: ctx.applied_guardrails.clone(),
            ..UsageExtras::default()
        }
    }

    fn emit_extras(
        &self,
        state: &ProxyState,
        snap: &AisixSnapshot,
        ctx: &EnsembleRowCtx,
        status: u16,
        extras: UsageExtras,
        blocked: bool,
    ) {
        let pk = crate::usage_attr::ResolvedPk::resolve(snap, &self.provider_key_id)
            .for_attempt(&self.model_id);
        emit_usage_event(
            state,
            snap,
            &pk,
            &ctx.request_id,
            &self.model_id,
            &ctx.client_model,
            &ctx.api_key_id,
            status,
            ctx.started.elapsed(),
            self.usage.prompt_tokens,
            self.usage.completion_tokens,
            extras,
            blocked,
            &ctx.client,
            /* content */ None,
            /* terminal */ false,
            /* dispatched */ true,
            &ctx.audit,
        );
    }
}

/// What an ensemble's sub-calls charge beyond their own rows: their tokens
/// against the entry's rate-limit layers, and the request-level Prometheus
/// families under the ensemble alias. A streaming ensemble's completion and
/// every abandoned ending (the caller left before the stream could complete)
/// settle through [`EnsembleCharge::settle_stream`], so the two cannot charge
/// differently; an abandoned non-streaming run settles through
/// [`EnsembleCharge::settle_abandoned`].
struct EnsembleCharge {
    state: ProxyState,
    /// The entry reservation's layers, which a completed run would commit.
    entry_keys: Vec<aisix_ratelimit::BucketKey>,
    /// The panel's (or, abandoned, every returned sub-call's) usage.
    usage: aisix_gateway::chat::UsageStats,
    /// Whether any sub-call in `usage` was estimated.
    usage_estimated: bool,
    bounded_model: String,
    metric_caller: crate::request_metrics::Owned,
    client: ClientContext,
}

impl EnsembleCharge {
    fn new(
        state: &ProxyState,
        snapshot: &AisixSnapshot,
        entry_keys: Vec<aisix_ratelimit::BucketKey>,
        usage: aisix_gateway::chat::UsageStats,
        usage_estimated: bool,
        rows: &EnsembleRowCtx,
    ) -> Self {
        Self {
            state: state.clone(),
            entry_keys,
            usage,
            usage_estimated,
            bounded_model: crate::usage_attr::metric_model_label(snapshot, &rows.client_model)
                .into_owned(),
            metric_caller: crate::request_metrics::Caller::from_api_key_id(
                snapshot,
                &rows.api_key_id,
            ),
            client: rows.client.clone(),
        }
    }

    /// Settle a streaming ensemble with what its judge streamed: `comp` is
    /// the judge's completion, or `StreamCompletion::default()` when the
    /// request was abandoned before the judge produced anything — which
    /// charges the panel alone and reports the request as a `499`.
    fn settle_stream(&self, judge_keys: &[aisix_ratelimit::BucketKey], comp: &StreamCompletion) {
        let state = &self.state;
        let limiter = &state.limiter;
        // Rate-limit accounting: the panel tokens (already round-tripped)
        // plus the streamed judge's final total, against every layer.
        let panel_total = u64::from(self.usage.total_tokens);
        let entry_charge = aisix_ratelimit::TokenCharge::new(
            panel_total + comp.total_tokens,
            self.usage_estimated || comp.usage_estimated,
        );
        for key in &self.entry_keys {
            limiter.add_tokens_post_stream(key, entry_charge);
        }
        // #620: the judge's own model bucket gets only the judge's
        // streamed tokens (each panel member was billed per-member).
        let judge_charge = comp.token_charge();
        for key in judge_keys {
            limiter.add_tokens_post_stream(key, judge_charge);
        }
        let terminal_status = stream_terminal_status(comp);
        let aggregate_input = self.usage.prompt_tokens.saturating_add(comp.prompt_tokens);
        let aggregate_output = self
            .usage
            .completion_tokens
            .saturating_add(comp.completion_tokens);
        let aggregate_cached = self
            .usage
            .cached_prompt_tokens
            .saturating_add(comp.cached_prompt_tokens);
        let aggregate_cache_read = self
            .usage
            .cache_read_tokens
            .saturating_add(comp.cache_read_tokens);
        let aggregate_cache_creation = self
            .usage
            .cache_creation_tokens
            .saturating_add(comp.cache_creation_tokens);
        let aggregate_total = cache_inclusive_total(
            panel_total.saturating_add(comp.total_tokens),
            aggregate_input,
            aggregate_output,
            aggregate_cache_creation,
            aggregate_cache_read,
        )
        .min(u64::from(u32::MAX)) as u32;
        // The per-sub-call UsageEvents preserve billing attribution.
        // Prometheus token families are request-level, so record the
        // client-visible panel+judge aggregate against the ensemble alias
        // rather than dropping the request from those series entirely.
        self.record_tokens(
            /* stream */ true,
            crate::request_metrics::Tokens {
                input: aggregate_input,
                output: aggregate_output,
                total: aggregate_total,
                cached: aggregate_cached,
                cache_read: aggregate_cache_read,
                cache_creation: aggregate_cache_creation,
                client_type: self.client.client_type(),
            },
        );
        let caller = self.metric_caller.as_caller();
        let ensemble_pk = crate::usage_attr::ResolvedPk::resolve(
            &state.snapshot.load(),
            crate::request_metrics::UNKNOWN,
        );
        let details = UsageLabels {
            endpoint: self.client.endpoint,
            inbound_protocol: crate::inbound_protocol_for_endpoint(self.client.endpoint),
            upstream_protocol: ensemble_pk.labels().protocol(),
            provider: "ensemble",
            model: &self.bounded_model,
            upstream_model: crate::request_metrics::UNKNOWN,
            provider_key_id: ensemble_pk.labels().id(),
            provider_key_name: ensemble_pk.labels().name(),
            api_key_id: caller.api_key_id,
            api_key_name: caller.api_key_name,
            team_id: caller.team_id,
            team_name: caller.team_name,
            user_id: caller.user_id,
            user_name: caller.user_name,
        };
        let labels = LatencyLabels {
            endpoint: self.client.endpoint,
            model: &self.bounded_model,
            // Matches the legacy series: no single provider governs an
            // ensemble response.
            provider: "ensemble",
            status: terminal_status,
            streaming: true,
            details,
        };
        // The end-to-end histogram rides the parked request metrics
        // (`request_metrics`, `downstream` only for an ensemble).
        state.metrics.record_ttft(
            labels,
            Duration::from_millis(u64::from(comp.upstream_ttft_ms)),
            Duration::from_millis(u64::from(comp.downstream_latency_ms)),
        );
    }

    /// Settle a non-streaming ensemble whose handler was dropped before it
    /// returned: the tokens of every sub-call that returned, against the
    /// entry's layers when `tokens_owed` (the run had not committed them
    /// yet), and the request-level token families the handler would have
    /// recorded from its `Success`.
    fn settle_abandoned(&self, tokens_owed: bool) {
        if tokens_owed {
            for key in &self.entry_keys {
                self.state.limiter.add_tokens_post_stream(
                    key,
                    aisix_ratelimit::TokenCharge::new(
                        u64::from(self.usage.total_tokens),
                        self.usage_estimated,
                    ),
                );
            }
        }
        self.record_tokens(
            /* stream */ false,
            crate::request_metrics::Tokens {
                input: self.usage.prompt_tokens,
                output: self.usage.completion_tokens,
                total: self.usage.total_tokens,
                cached: self.usage.cached_prompt_tokens,
                cache_read: self.usage.cache_read_tokens,
                cache_creation: self.usage.cache_creation_tokens,
                client_type: self.client.client_type(),
            },
        );
    }

    fn record_tokens(&self, stream: bool, tokens: crate::request_metrics::Tokens<'_>) {
        let ensemble_pk = crate::usage_attr::ResolvedPk::resolve(
            &self.state.snapshot.load(),
            crate::request_metrics::UNKNOWN,
        );
        crate::request_metrics::record_usage(
            &self.state,
            self.client.endpoint,
            self.metric_caller.as_caller(),
            crate::request_metrics::Upstream {
                provider: "ensemble",
                model: &self.bounded_model,
                upstream_model: crate::request_metrics::UNKNOWN,
                pk: ensemble_pk.labels(),
                stream,
                is_fallback: false,
            },
            tokens,
        );
    }
}

/// An ensemble's sub-calls that already returned, published into the
/// request's attribution cell (`attribution::publish_ensemble`) for as long as
/// a cancelled request would owe their rows and charge: from before the
/// fan-out until one of the request's own exits settles them
/// (`attribution::settle_ensemble`). `ClientCancelGuard` reads it through
/// [`emit_abandoned_ensemble`]: a caller that leaves before then takes the
/// handler future with it, so nothing in that future can speak for these
/// sub-calls. A streaming ensemble keeps it published past the response head,
/// until the stream's `on_complete` settles it, because a body dropped before
/// its first poll drops `on_complete` uncalled.
pub(crate) struct PendingEnsemble {
    ctx: EnsembleRowCtx,
    /// The entry reservation's layers, which a completed run would charge.
    entry_keys: Vec<aisix_ratelimit::BucketKey>,
    stream: bool,
    /// Filled by the executor as each sub-call returns.
    progress: Arc<crate::ensemble::EnsembleProgress>,
    /// The input guardrail's fail-open reason, which every sub-call row of
    /// the request carries.
    bypass: String,
    /// Cleared (`attribution::note_ensemble_tokens_charged`) once the run has
    /// charged its tokens to the entry layers.
    pub(crate) tokens_owed: bool,
}

/// Emit the rows of a cancelled request's returned ensemble sub-calls from
/// `first_index` on, and charge them as the completed run would have: their
/// tokens to the entry layers (unless the run already had) and the
/// request-level ensemble token families — for a stream through
/// [`EnsembleCharge::settle_stream`], the helper a stream's completion uses,
/// so the two cannot charge differently. Returns the index after the last
/// row, which the cancel guard's own 499 row takes. Called only by
/// `cancel::emit`.
pub(crate) fn emit_abandoned_ensemble(
    state: &ProxyState,
    snap: &AisixSnapshot,
    pending: PendingEnsemble,
    first_index: u32,
) -> u32 {
    let (panel, judge) = pending.progress.take();
    if panel.is_empty() && judge.is_none() {
        return first_index;
    }
    // With no sub-call the upstream billed there is no charge to settle,
    // exactly as when nothing had returned.
    let charged = judge.is_some()
        || panel.iter().any(|member| {
            member
                .as_ref()
                .map_or_else(|f| f.billed.is_some(), |_| true)
        });
    let mut index = first_index;
    let mut usage = aisix_gateway::chat::UsageStats::default();
    let mut usage_estimated = false;
    for member in panel {
        match member {
            Ok(outcome) => {
                usage = usage.saturating_add(&outcome.effective_usage);
                usage_estimated |= outcome.usage_estimated;
                EnsembleSubcall::of(snap, &outcome).emit(
                    state,
                    snap,
                    &pending.ctx,
                    "panel",
                    index,
                    /* blocked */ false,
                    &pending.bypass,
                );
            }
            Err(failure) => {
                if let Some(billed) = &failure.billed {
                    usage = usage.saturating_add(&billed.effective_usage);
                    usage_estimated |= billed.usage_estimated;
                }
                emit_failed_subcall(state, snap, &pending.ctx, &failure, index, &pending.bypass);
            }
        }
        index += 1;
    }
    if let Some(judge) = judge {
        usage = usage.saturating_add(&judge.outcome.effective_usage);
        usage_estimated |= judge.outcome.usage_estimated;
        let sub = EnsembleSubcall::of(snap, &judge.outcome);
        let extras = UsageExtras {
            provider_request_id: crate::usage_attr::sanitize_provider_response_id(
                &judge.response_id,
            ),
            provider_model_version: judge.response_model,
            finish_reason: finish_reason_label(&judge.finish_reason),
            ..sub.extras(&pending.ctx, "judge", index, &pending.bypass)
        };
        sub.emit_extras(
            state,
            snap,
            &pending.ctx,
            200,
            extras,
            /* blocked */ false,
        );
        index += 1;
    }
    if !charged {
        return index;
    }
    let charge = EnsembleCharge::new(
        state,
        snap,
        pending.entry_keys,
        usage,
        usage_estimated,
        &pending.ctx,
    );
    if pending.stream {
        charge.settle_stream(&[], &StreamCompletion::default());
    } else {
        charge.settle_abandoned(pending.tokens_owed);
    }
    index
}

/// Fires `on_complete` with whatever `StreamCompletion` has been
/// accumulated when the guard is dropped. The async_stream body holds
/// this guard for the whole stream lifetime so on_complete fires
/// reliably on BOTH normal completion AND mid-stream cancellation.
///
/// Why this is necessary: code AFTER a `yield` in `async_stream::stream!{}`
/// only runs when the consumer pulls. If axum drops the response
/// future (client disconnect, request timeout, etc.), the generator
/// is dropped at its last suspension point and post-yield code never
/// runs. Pre-Drop-guard, that meant a streaming chat with a client
/// disconnect emitted ZERO telemetry events — the customer was billed
/// upstream, the gateway recorded nothing. Drop runs on cancellation,
/// so the captured `StreamCompletion` (potentially zeros if the
/// disconnect beat the upstream's `usage` chunk) is always shipped.
struct CompleteOnDrop<F: FnOnce(StreamCompletion)> {
    /// `Option<(closure, accumulator)>` — Drop calls the closure
    /// exactly once via `.take()`, so manual disarm before the
    /// natural drop is also safe (we don't currently use that, but
    /// it leaves the door open).
    slot: Option<(F, StreamCompletion)>,
    /// Shared counter of SSE events that crossed the wire to the
    /// consumer. Written by `DeliveryCounter` on each `poll_next ->
    /// Ready(Some(_))`. Read at Drop time to gate completion-side
    /// counters (issue #419).
    ///
    /// Why a shared atomic rather than a field on `StreamCompletion`
    /// incremented post-yield: `async_stream::stream!` resumes
    /// post-yield code only on the **next** consumer poll, so a
    /// consumer that pulls N chunks then disconnects leaves the
    /// counter at N-1, not N. Counting at the wrapper's `poll_next`
    /// returning `Ready(Some(_))` is exact — that's the moment the
    /// item handed to the consumer.
    delivered: Arc<AtomicU32>,
    /// Token-estimation fallback (AISIX-Cloud#1074): when the stream
    /// ends with no upstream-reported usage, Drop fills the missing
    /// counters from this estimator (prompt from the captured request,
    /// completion from `est_output_text`) and sets `usage_estimated`.
    estimate: crate::token_estimate::StreamEstimate,
}

/// What the stream's estimate counts, after the #419 gate: the completion
/// side only once something was delivered.
fn chat_estimate_inputs(
    c: &StreamCompletion,
    delivered: u32,
) -> crate::token_estimate::EstimateInputs<'_> {
    crate::token_estimate::EstimateInputs {
        upstream_prompt: c.usage_reported.prompt_tokens(c.prompt_tokens),
        upstream_completion: if delivered == 0 {
            None
        } else {
            c.usage_reported.completion_tokens(c.completion_tokens)
        },
        output: (delivered > 0).then_some(c.est_output_text.as_str()),
        // The output buffer only grows: its length identifies it.
        output_revision: 0,
    }
}

/// A finished stream's record: the #419 gate, then the estimate of what the
/// upstream never reported.
fn settle_completion(
    c: &mut StreamCompletion,
    estimate: &mut crate::token_estimate::StreamEstimate,
    delivered: u32,
) {
    c.chunks_delivered = delivered;
    // Issue #419 — cost-leak gate. If the consumer disconnected
    // before any chunk was delivered (e.g. AbortController.abort()
    // mid-`upstream.next().await`, or axum dropped the response
    // future before the first chunk was pulled), the upstream's
    // `usage` block is meaningless for billing — no completion
    // tokens crossed the wire to the client. Zero out the
    // completion-side counters but keep `prompt_tokens` and the
    // cache counts Anthropic reports beside it (the prompt was
    // processed by upstream regardless, and the industry contract
    // is "prompts always billed").
    if delivered == 0 {
        c.completion_tokens = 0;
        c.reasoning_tokens = 0;
        c.modality.completion_audio_tokens = None;
        c.modality.completion_image_tokens = None;
        // The upstream's total describes counters no longer being
        // recorded.
        c.upstream_total_tokens = None;
        c.total_tokens = c.prompt_tokens as u64;
    }
    // Token-estimation fallback (AISIX-Cloud#1074), after the #419
    // gate so a zero-delivered disconnect never bills estimated
    // completion tokens (the prompt still fills — upstream processed
    // it regardless, same "prompts always billed" contract). Runs
    // only for counters the upstream left at zero; a stream with a
    // real usage chunk is untouched.
    let filled = estimate.fill(chat_estimate_inputs(c, delivered));
    if let Some(filled) = filled.filter(|filled| filled.estimated) {
        c.prompt_tokens = filled.prompt_tokens;
        c.completion_tokens = filled.completion_tokens;
        c.usage_estimated = true;
        c.estimated_counts = filled.counts;
        // Estimation only fills counters the upstream never
        // reported, so the cache adders are zero or upstream-
        // authoritative — the recompute stays consistent with
        // `total_tokens_with_cache`.
        c.total_tokens = crate::usage_attr::total_tokens_with_cache(
            c.prompt_tokens,
            c.completion_tokens,
            c.cache_creation_tokens,
            c.cache_read_tokens,
        );
    }
    c.total_tokens = cache_inclusive_total(
        c.total_tokens,
        c.prompt_tokens,
        c.completion_tokens,
        c.cache_creation_tokens,
        c.cache_read_tokens,
    );
}

/// This endpoint's reading of a stream a passthrough route relays.
pub(crate) struct ChatStreamReader {
    comp: StreamCompletion,
    usage: Option<aisix_gateway::chat::UsageStats>,
    indexer: aisix_provider_openai::wire::ToolCallIndexer,
    estimate: crate::token_estimate::StreamEstimate,
}

impl ChatStreamReader {
    pub(crate) fn new(model: &str, request: bytes::Bytes) -> Self {
        let prompt = crate::token_estimate::PromptInput::ChatWire(request);
        Self {
            comp: StreamCompletion::default(),
            usage: None,
            indexer: Default::default(),
            estimate: crate::token_estimate::StreamEstimate::new(Some(
                crate::token_estimate::Estimator::new(model, prompt),
            )),
        }
    }
}

#[async_trait::async_trait]
impl crate::token_estimate::StreamReader for ChatStreamReader {
    fn observe(&mut self, event: &serde_json::Value) -> bool {
        use aisix_provider_openai::wire;
        use serde::Deserialize as _;
        let decoded = wire::OpenAiStreamChunk::deserialize(event);
        let decoded = decoded.or_else(|e| match with_unnamed_fields(event) {
            Some(event) => wire::OpenAiStreamChunk::deserialize(&event),
            None => Err(e),
        });
        match decoded {
            Ok(chunk) => {
                for chunk in wire::stream_chunk_into_chat_chunks(chunk, &mut self.indexer) {
                    self.comp.observe_answer(&chunk);
                    if let Some(u) = &chunk.usage {
                        self.comp.observe_usage(u, &mut self.usage);
                    }
                }
            }
            // A frame the endpoint could not decode still reports its usage.
            Err(_) => {
                if let Some(u) = event
                    .get("usage")
                    .and_then(|u| wire::OpenAiUsage::deserialize(u).ok())
                {
                    self.comp
                        .observe_usage(&wire::into_usage(u), &mut self.usage);
                }
            }
        }
        event
            .get("choices")
            .is_some_and(serde_json::Value::is_array)
    }

    fn reported(&self) -> bool {
        self.usage.as_ref().is_some_and(|u| {
            u.reported_prompt_tokens().is_some()
                || u.reported_completion_tokens().is_some()
                || u.upstream_total_tokens > 0
        })
    }

    async fn count_ahead(&mut self, delivered: bool) {
        self.estimate
            .count_ahead(chat_estimate_inputs(&self.comp, u32::from(delivered)))
            .await;
    }

    fn settle(
        mut self: Box<Self>,
        delivered: bool,
        estimate: bool,
    ) -> crate::token_estimate::AnswerRecord {
        if !estimate {
            self.estimate.disable();
        }
        let mut c = self.comp;
        settle_completion(&mut c, &mut self.estimate, u32::from(delivered));
        crate::token_estimate::AnswerRecord {
            charged_tokens: c.total_tokens,
            usage: aisix_gateway::chat::UsageStats {
                cached_prompt_tokens: c.cached_prompt_tokens,
                cache_write_tokens: c.cache_write_tokens,
                modality: c.modality,
                cache_creation_ttl: c.cache_creation_ttl,
                reasoning_tokens: c.reasoning_tokens,
                cache_creation_tokens: c.cache_creation_tokens,
                cache_read_tokens: c.cache_read_tokens,
                upstream_total_tokens: c.upstream_total_tokens.unwrap_or(0),
                ..aisix_gateway::chat::UsageStats::new(c.prompt_tokens, c.completion_tokens)
            },
            usage_estimated: c.usage_estimated,
            estimated_counts: c.estimated_counts,
            provider_request_id: c.provider_request_id,
            provider_model_version: c.provider_model_version,
            finish_reason: c.finish_reason,
            service_tier: c.service_tier,
        }
    }
}

impl<F: FnOnce(StreamCompletion)> CompleteOnDrop<F> {
    fn comp(&mut self) -> &mut StreamCompletion {
        &mut self
            .slot
            .as_mut()
            .expect("CompleteOnDrop guard accessed after take")
            .1
    }

    /// Count the estimate ahead on the estimation pool (see
    /// [`crate::token_estimate::CountedAhead`]), from the same inputs
    /// [`Self::complete`] will count. Called before the terminal `[DONE]`
    /// is released and again at the stream's end.
    /// `frame_next` says a frame is about to be released, so it counts as
    /// delivered.
    async fn count_ahead(&mut self, frame_next: bool) {
        let delivered = self.delivered.load(Ordering::Relaxed);
        let delivered = if frame_next {
            delivered.max(1)
        } else {
            delivered
        };
        if let Some((_, c)) = &self.slot {
            self.estimate
                .count_ahead(chat_estimate_inputs(c, delivered))
                .await;
        }
    }

    /// The estimate for the client's `include_usage` frame, which is about
    /// to be released: counted ahead and left for [`Self::complete`], so the
    /// frame and the usage record carry one number. `None` when nothing was
    /// estimated.
    async fn usage_frame_estimate(&mut self) -> Option<crate::token_estimate::Filled> {
        let delivered = self.delivered.load(Ordering::Relaxed).max(1);
        let (_, c) = self.slot.as_ref()?;
        self.estimate
            .counted_ahead(chat_estimate_inputs(c, delivered))
            .await
            .filter(|filled| filled.estimated)
    }

    /// Complete the stream once, from the count ahead when it still fits
    /// and otherwise counting inline (Drop cannot wait).
    fn complete(&mut self) {
        let Some((f, mut c)) = self.slot.take() else {
            return;
        };
        // The stream ended before a chunk carried what the upstream had
        // already reported.
        if let Some(started) = aisix_gateway::response_tap::take_started_usage() {
            c.observe_usage(&started, &mut None);
        }
        // Snapshot the wire-delivered count for telemetry visibility
        // AND for the cost-leak gate below.
        let delivered = self.delivered.load(Ordering::Relaxed);
        settle_completion(&mut c, &mut self.estimate, delivered);
        f(c);
    }
}

impl<F: FnOnce(StreamCompletion)> Drop for CompleteOnDrop<F> {
    fn drop(&mut self) {
        self.complete();
    }
}

#[allow(clippy::too_many_arguments)]
fn build_sse_stream<F>(
    wire: Wire,
    upstream: ChatEventStream,
    created: i64,
    output_guardrail: Option<StreamGuardrailContext>,
    // Request clock — when the gateway received the request. Measures
    // what the CALLER waited for (`downstream_latency_ms`).
    started: Instant,
    // Attempt clock — when this upstream attempt began. Measures how the
    // UPSTREAM behaved (`upstream_ttft_ms`), so retries and pre-dispatch
    // work don't inflate it.
    attempt_started: Instant,
    // Customer-facing model name (alias / routing group), re-stamped
    // onto every SSE chunk's `model` field per AISIX-Cloud#410. Owned
    // so it can move into the `async_stream::stream!` closure.
    client_facing_model: String,
    // Largest content cap any content-capturing exporter wants, or `None` to
    // skip response accumulation entirely (the common, content-free path).
    content_cap: Option<u32>,
    // Whether the CLIENT asked for `stream_options.include_usage`. The
    // gateway asks the upstream regardless (#790, for telemetry); the
    // terminal usage-only chunk is forwarded only when this is true.
    client_requested_usage: bool,
    // Usage already incurred before this stream begins — the buffered panel
    // members of an ensemble (#614). Folded into the client-facing terminal
    // usage chunk so the caller sees the full panel+judge aggregate; the
    // `on_complete` (`comp`) counts stay stream-only. `None` for
    // single-upstream callers, which fold nothing in.
    base_usage: Option<aisix_gateway::chat::UsageStats>,
    // Token-estimation fallback context (AISIX-Cloud#1074); see
    // `CompleteOnDrop::estimator`.
    estimator: Option<crate::token_estimate::Estimator>,
    tail: StreamTail,
    on_complete: F,
) -> impl Stream<Item = Result<Event, Infallible>>
where
    F: FnOnce(StreamCompletion) + Send + 'static,
{
    // Shared counter for delivered SSE events. Written by the
    // `DeliveryCounter` wrapper below on each `poll_next ->
    // Ready(Some(_))`; read by `CompleteOnDrop::drop` to gate
    // completion-side counters when the consumer disconnected before
    // any chunk reached the wire (#419).
    let delivered = Arc::new(AtomicU32::new(0));
    let delivered_for_drop = Arc::clone(&delivered);
    let wrapper = tail.clone();
    let inner = async_stream::stream! {
        // Hold on_complete + the running StreamCompletion accumulator
        // inside a Drop guard so on_complete fires even on client-
        // disconnect cancellation. See `CompleteOnDrop` above for the
        // why; tl;dr without this, async_stream! body code after a
        // yield only runs on consumer pulls.
        let mut guard = CompleteOnDrop {
            slot: Some((on_complete, StreamCompletion::default())),
            delivered: delivered_for_drop,
            estimate: crate::token_estimate::StreamEstimate::new(estimator),
        };
        futures::pin_mut!(upstream);
        // Per #204: accumulate the assistant's content across chunks
        // so the output guardrail can evaluate the full response at
        // end-of-stream. Allocates only when an output guardrail is
        // configured AND the upstream actually emits content; for
        // requests without an output guardrail this is a no-op
        // borrow of the empty string.
        let mut content_buffer = if output_guardrail.is_some() {
            Some(ChoiceTexts::default())
        } else {
            None
        };
        // #448 parity for streaming: accumulate tool-call text (function name +
        // arguments) so the end-of-stream output check scans tool calls too.
        // The chat non-streaming path (`guardrail_output_text`) and /v1/messages
        // streaming already scan tool calls, but chat streaming buffered only
        // `delta.content` — a blocked literal in tool-call `arguments` leaked.
        // Under BufferFull the held-content budget below bounds it (a stream
        // that overflows is refused, or released unscanned and no longer
        // collected). Under Window every window re-scans the whole buffer, so
        // the chain's folded hold cap bounds it, and outgrowing that cap is a
        // buffer trip like any other (#513, #1029). The live-forward monitor
        // path holds nothing back, so it collects all of it, like the content
        // buffer above. Allocated only with a guardrail.
        let mut tool_calls_buf = if output_guardrail.is_some() {
            Some(ChoiceTexts::default())
        } else {
            None
        };
        // P2 (#379) / #466: streamed-output policy folded over the output-hook
        // guardrails. EndOfStreamCheck (reached only when no output-hook
        // guardrail is present) leaves the live-forward path below byte-for-byte
        // unchanged. Window / BufferFull hold content back until it scans clean
        // (BufferFull is now the secure default for output-blocking guardrails).
        let stream_policy = output_guardrail
            .as_ref()
            .map(|ctx| ctx.chain.stream_output_policy())
            .unwrap_or_default();
        let hold_back = stream_policy.holds_back();
        let mut window_tool_calls_cap = match stream_policy {
            aisix_guardrails::StreamOutputPolicy::Window { .. } => stream_policy.hold_cap(),
            _ => None,
        };
        // Set once the tool-call text outgrows `window_tool_calls_cap`; the
        // text past it is no longer collected for the window scans.
        let mut tool_calls_overflowed = false;
        // What is held under BufferFull (#513): content, which
        // `max_buffer_bytes` caps, and the raw bytes it bounds too.
        let mut held = crate::held_content::HeldBuffer::default();
        // Content chunks withheld from the wire until their window (or the
        // whole response) scans clean. Hold-back path only. Held PRE-render
        // (#932): the BufferFull release rewrites masked spans across the
        // held chunks before they are rendered + serialised at drain time.
        let mut pending: Vec<aisix_gateway::ChatChunk> = Vec::new();
        let mut pending_bytes = crate::held_content::HeldBytes::default();
        // Window mode: the text since the last release plus the context kept
        // from it, per channel; bounded to ~window_size (plus a held tail
        // under `hold_tail`), unlike content_buffer (whole response).
        let mut window = output_guardrail.as_ref().and_then(|ctx| {
            crate::chunk_window::ChunkWindow::new(&ctx.chain, &stream_policy)
        });
        // Set when a BufferFull cap is exceeded with fail-open: stop
        // holding and forward the remainder live.
        let mut cap_released = false;
        // Set once the held text is in the content capture.
        let mut held_captured = false;
        // Accumulate the upstream's `usage` block + per-chunk metadata
        // across the stream. Providers typically populate `usage` on
        // the terminal chunk only; using "max" rather than "last" makes
        // the bookkeeping robust to a provider that double-emits.
        // `chunk.id` / `chunk.model` / `chunk.finish_reason` use
        // last-seen-wins because those are stable per stream.
        //
        // Per docs/api-proxy.md §5: "If the upstream stream
        // terminates abnormally, aisix sends a final error chunk
        // and closes the response without `[DONE]`." Track whether
        // an error has been yielded so we can skip the closing
        // `[DONE]` — without this skip, a downstream SDK that
        // treats `[DONE]` as clean-completion would mis-interpret
        // the truncated response as a successful one.
        let mut errored = false;
        let mut first_chunk_seen = false;
        let mut stream_usage: Option<aisix_gateway::chat::UsageStats> = None;
        let mut last_usage: Option<aisix_gateway::chat::UsageStats> = None;
        let mut last_usage_fields = aisix_gateway::chat::ProviderFields::default();
        let mut last_chunk_id = String::new();
        let mut stream_id = crate::render::StreamId::default();
        let mut last_chunk_model = String::new();
        let mut last_chunk_tier = None;
        // Render + serialise one held/live chunk into an SSE Event.
        // Serialisation of these plain structs can't realistically fail;
        // the Err arm mirrors the pre-hold-back defensive error frame.
        let mut encoder = gemini::Encoder::default();
        macro_rules! chunk_event {
            ($chunk:expr) => {{
                // The caller's wait ends here — not when the upstream chunk
                // arrived; a hold-back guardrail can sit between the two.
                // Every content chunk is rendered through this macro, on
                // both the live-forward and the hold-back release paths, so
                // this catches the first one either way. Written straight
                // into the accumulator rather than a local so a client that
                // disconnects mid-stream still reports what it waited for.
                if guard.comp().downstream_latency_ms == 0 {
                    guard.comp().downstream_latency_ms =
                        crate::attempt::measured_ms(started.elapsed());
                }
                let mut chunk = $chunk;
                // Content capture: the response as it goes out, for the
                // observability fan-out, bounded to the cap so a long stream
                // can't grow the buffer without limit. Only when an exporter
                // wants full content.
                if let Some(cap) = content_cap {
                    push_captured(&mut guard.comp().response_text, &chunk, cap as usize);
                }
                stream_id.stamp(&mut chunk.id);
                encoder.chunk(wire, created, chunk, &client_facing_model)
            }};
        }
        // An upstream error left text held: the content capture ends with it
        // as the mask rules rewrite it (a window member's rewrites first;
        // they never went out, so they count for nothing), never as
        // generated. Taken before the error frame, since a client that
        // closes on it drops the stream at that yield. What a guardrail
        // refused is not captured at all.
        macro_rules! capture_held_once {
            () => {
                if let (Some(cap), Some(chain), false) = (
                    content_cap,
                    output_guardrail.as_ref().and_then(|ctx| ctx.capture_chain.as_ref()),
                    pending.is_empty() || held_captured,
                ) {
                    if let Some(w) = window.as_mut() {
                        w.held_rewrites(&mut pending);
                    } else if chain.masks_output_remotely() {
                        // Held whole, the text has not been to the member
                        // that masks it, so it stays out of the capture.
                        pending.clear();
                    }
                    capture_held(&mut guard.comp().response_text, &pending, chain.as_ref(), cap as usize);
                    // Unread after the last call site.
                    #[allow(unused_assignments)]
                    {
                        held_captured = true;
                    }
                }
            };
        }
        while let Some(item) = upstream.next().await {
            let maybe_chunk = match item {
                Ok(event) => {
                    // Record TTFT on the first upstream chunk of ANY type,
                    // role-only preambles included — the industry convention
                    // (LiteLLM, caller-side gateways), so the figure matches
                    // what external observers report (AISIX-Cloud#1225).
                    if !first_chunk_seen {
                        first_chunk_seen = true;
                        guard.comp().upstream_ttft_ms =
                            crate::attempt::measured_ms(attempt_started.elapsed());
                        crate::attribution::note_upstream_first_frame();
                    }
                    let chunk = match event {
                        ChatEvent::Text(frame) => {
                            // Eligibility is fixed before dispatch. Usage, completion,
                            // cancellation and timeouts still use the common stream.
                            debug_assert!(wire == Wire::OpenAi && output_guardrail.is_none() && content_cap.is_none());
                            let comp = guard.comp();
                            comp.observe_source(&frame.id, &frame.model);
                            comp.answered |= !frame.content.is_empty();
                            crate::token_estimate::push_capped(&mut comp.est_output_text, &frame.content);
                            if comp.downstream_latency_ms == 0 {
                                comp.downstream_latency_ms = crate::attempt::measured_ms(started.elapsed());
                            }
                            last_chunk_id = frame.id;
                            last_chunk_model = frame.model;
                            yield Ok::<_, Infallible>(Event::default().data(frame.data));
                            continue;
                        }
                        ChatEvent::Chunk(chunk) => chunk,
                    };
                    if !chunk.id.is_empty() {
                        last_chunk_id.clone_from(&chunk.id);
                    }
                    if !chunk.model.is_empty() {
                        last_chunk_model.clone_from(&chunk.model);
                    }
                    if chunk.service_tier.is_some() {
                        last_chunk_tier.clone_from(&chunk.service_tier);
                    }
                    let comp = guard.comp();
                    comp.observe_answer(&chunk);
                    // Accumulate the assistant's content for the output
                    // guardrail. Window mode keeps only the current window
                    // (bounded memory); other modes accumulate the whole
                    // response in content_buffer. No-op without a guardrail.
                    if cap_released {
                        // Past a fail-open cap the rest goes out unscanned.
                    } else if let Some(w) = window.as_mut() {
                        w.push_text(&chunk);
                    } else if let Some(buf) = content_buffer.as_mut() {
                        buf.push_answer(&chunk);
                    }
                    // #448 streaming parity: collect tool-call name + arguments
                    // for the output guardrail. `delta.tool_calls` streams as
                    // partial JSON objects; concatenate their text WITHOUT a
                    // separator so a literal split across deltas reassembles.
                    // Each call is its own channel of its choice.
                    let calls = crate::chunk_window::chunk_calls(&chunk);
                    if let (false, Some(buf), false, false) = (
                        calls.is_empty(),
                        tool_calls_buf.as_mut(),
                        cap_released,
                        tool_calls_overflowed,
                    ) {
                        for (channel, tc) in calls {
                            let parts = crate::chunk_window::tool_call_parts(&tc);
                            if let Some((cap, _)) = window_tool_calls_cap {
                                if buf.len() + parts.len() > cap {
                                    tool_calls_overflowed = true;
                                    break;
                                }
                            }
                            buf.push_call(chunk.choice_index, channel, parts);
                        }
                    }
                    if let Some(u) = chunk.usage.as_ref().or(chunk.accounting_usage.as_ref()) {
                        guard.comp().observe_usage(u, &mut stream_usage);
                    }
                    // What a caller sees of usage on a chat stream is the
                    // same whichever bridge served it: with `include_usage`,
                    // one usage-only chunk after every other chunk (emitted
                    // at EOF below); without it, none. So every report is
                    // taken off the chunk here — already folded into `comp`
                    // above — and a chunk left with nothing for the caller
                    // is dropped. A bridge may report on the finish chunk,
                    // on several chunks (Gemini's running counts), or on a
                    // usage-only chunk the gateway asked the upstream for
                    // (#790); the client sees the last report.
                    let mut chunk = chunk;
                    if let Some(ctx) = output_guardrail.as_ref().filter(|_| hold_back && !cap_released) {
                        crate::redact::redact_chunk_fields(
                            ctx.chain.as_ref(),
                            &mut chunk,
                            &mut guard.comp().redacted_entity_counts,
                        );
                    }
                    let reported = chunk.accounting_usage.take().is_some();
                    let reported = match chunk.usage.take() {
                        Some(u) => {
                            last_usage = Some(u);
                            true
                        }
                        None => reported,
                    };
                    if reported && chunk.finish_reason.is_none() && chunk.has_no_payload() {
                        last_usage_fields = chunk.provider_fields;
                        continue;
                    }
                    // Another publisher's reasoning state has no place on
                    // this wire; a chunk carrying only that is not a frame.
                    if chunk.carries_only_internal_state() {
                        continue;
                    }
                    Some(chunk)
                }
                Err(err) => {
                    errored = true;
                    crate::attempt::StreamFailure::record(&mut guard.comp().failure, &err);
                    capture_held_once!();
                    let etype = err.error_type();
                    yield Ok::<_, Infallible>(gemini::stream_error(
                        wire, err.http_status(), error_frame_payload(etype, &err.stream_frame_message()),
                        gemini::native_error(&err),
                    ));
                    None
                }
            };
            let Some(chunk) = maybe_chunk else {
                continue;
            };
            // The tool-call text just outgrew the Window hold cap. This chunk
            // is not on the wire yet, so fail-closed can still refuse it.
            if let (Some((max_buffer_bytes, fail_open)), true, Some(ctx)) =
                (window_tool_calls_cap, tool_calls_overflowed, output_guardrail.as_ref())
            {
                if fail_open {
                    let comp = guard.comp();
                    if comp.bypass_reason.is_empty() {
                        comp.bypass_reason = crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned();
                    }
                    crate::guardrail_stream::release_output_buffer_unscanned(ctx.chain.as_ref());
                    // Recorded once; the remainder is released by window unscanned.
                    window_tool_calls_cap = None;
                } else {
                    tracing::warn!(
                        guardrail_name = crate::guardrail_stream::output_buffer_owner(ctx.chain.as_ref()),
                        guardrail_hook = "output",
                        max_buffer_bytes,
                        "streamed tool-call arguments exceeded max_buffer_bytes; failing closed",
                    );
                    errored = true;
                    guard.comp().record_refusal(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED));
                    ctx.chain.record_output_buffer_exceeded();
                    yield Ok::<_, Infallible>(gemini::guardrail_event(
                        wire, None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED),
                    ));
                    break;
                }
            }
            if !hold_back || cap_released {
                // The EndOfStreamCheck path and a released BufferFull cap
                // forward straight to the wire. (Error frames yielded in
                // the Err arm above also bypass the hold; the `errored`
                // skip at end-of-stream then drops any held unscanned
                // content — fail closed.)
                if let Some(ev) = chunk_event!(chunk) {
                    yield Ok::<_, Infallible>(ev);
                }
            } else if window.as_ref().is_some_and(|w| w.passes(&pending, &chunk)) {
                if let Some(ev) = chunk_event!(chunk) {
                    yield Ok::<_, Infallible>(ev);
                }
            } else {
                // Hold-back: withhold this chunk until its window (or the
                // whole response) scans clean.
                let chunk_raw = crate::held_content::chat_chunk_raw(&chunk);
                pending_bytes.add(chunk_raw);
                let mut over_cap: Option<(usize, bool)> = None;
                if let (Some(w), Some(ctx)) = (window.as_mut(), output_guardrail.as_ref()) {
                    // Tool-call text is folded into every window scan (#558)
                    // so a blocked tool-call arg is caught BEFORE the held
                    // events carrying it are released.
                    let tc_len = tool_calls_buf.as_ref().map_or(0, ChoiceTexts::len);
                    let synth = {
                        let comp = guard.comp();
                        let (id, model) = (comp.provider_request_id.clone(), comp.provider_model_version.clone());
                        let usage = aisix_gateway::UsageStats::new(comp.prompt_tokens, comp.completion_tokens);
                        move |text: String| aisix_gateway::ChatResponse { provider_fields: Default::default(), logprobs: None, more_choices: Vec::new(),
                            id: id.clone(),
                            model: model.clone(),
                            message: aisix_gateway::ChatMessage::assistant(text),
                            finish_reason: aisix_gateway::FinishReason::Stop,
                            usage: usage.clone(),
                            service_tier: None,
                        }
                    };
                    // Copied: a client that leaves during the scan drops this stream.
                    let mut bypass = guard.comp().bypass_reason.clone();
                    let mut counts = crate::redact::RedactionCounts::new();
                    let mut hits = Vec::new();
                    let step = w
                        .hold(&mut pending, chunk, |stopped| tool_calls_buf.as_ref().map(|b| window_tool_scan(stopped, tc_len, || b.joined(), || b.window_scan())).unwrap_or_default(), tc_len, |stopped| match tool_calls_buf.as_ref() { Some(b) if !stopped => b.streaming_calls(), _ => Vec::new() }, crate::chunk_window::ToolTextCut { cap: &mut window_tool_calls_cap, stopped: &mut tool_calls_overflowed }, synth, &mut counts, &mut hits, &mut bypass)
                        .await;
                    {
                        let comp = guard.comp();
                        comp.bypass_reason = bypass;
                        comp.monitor_hits.extend(hits);
                        crate::redact::merge_counts(&mut comp.redacted_entity_counts, counts);
                    }
                    match step {
                        crate::chunk_window::WindowStep::Held => {}
                        crate::chunk_window::WindowStep::OverCap { max_buffer_bytes, fail_open } => {
                            over_cap = Some((max_buffer_bytes, fail_open));
                        }
                        crate::chunk_window::WindowStep::Blocked { reason, guardrail_name, unavailable } => {
                            tracing::warn!(
                                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                                guardrail_hook = "output",
                                model = %ctx.model_name,
                                reason = %reason,
                                "guardrail blocked streaming response (window)",
                            );
                            errored = true;
                            guard.comp().record_refusal(guardrail_name.as_deref(), unavailable.as_deref());
                            yield Ok::<_, Infallible>(gemini::guardrail_event(
                                wire, guardrail_name.as_deref(), unavailable.as_deref(),
                            ));
                            break;
                        }
                        crate::chunk_window::WindowStep::Released(chunks) => {
                            for chunk in chunks {
                                if let Some(ev) = chunk_event!(chunk) {
                                    yield Ok::<_, Infallible>(ev);
                                }
                            }
                            pending_bytes.set(w.held_raw());
                        }
                    }
                } else if let aisix_guardrails::StreamOutputPolicy::BufferFull {
                    max_buffer_bytes,
                    on_exceeded_fail_open,
                } = &stream_policy
                {
                    held.hold(
                        crate::held_content::chat_delta(&chunk.delta),
                        chunk_raw.saturating_sub(crate::held_content::chat_chunk_images_raw(&chunk)),
                    );
                    pending.push(chunk);
                    if held.exceeds(*max_buffer_bytes) {
                        over_cap = Some((*max_buffer_bytes, *on_exceeded_fail_open));
                    }
                }
                if let Some((max_buffer_bytes, on_exceeded_fail_open)) = over_cap {
                    if on_exceeded_fail_open {
                        // Fail-open overflow releases the held chunks
                        // unscanned — the operator opted into that
                        // trade-off via `on_buffer_exceeded: fail_open` —
                        // with the masks a window member already decided
                        // for them.
                        cap_released = true;
                        if let Some(w) = window.as_mut() {
                            let counts = w.held_rewrites(&mut pending);
                            crate::redact::merge_counts(&mut guard.comp().redacted_entity_counts, counts);
                        }
                        {
                            let comp = guard.comp();
                            if comp.bypass_reason.is_empty() {
                                comp.bypass_reason =
                                    crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned();
                            }
                        }
                        if let Some(ctx) = output_guardrail.as_ref() {
                            crate::guardrail_stream::release_output_buffer_unscanned(
                                ctx.chain.as_ref(),
                            );
                        }
                        for chunk in pending.drain(..) {
                            if let Some(ev) = chunk_event!(chunk) {
                                yield Ok::<_, Infallible>(ev);
                            }
                        }
                        pending_bytes.clear();
                    } else {
                        tracing::warn!(
                            guardrail_name = output_guardrail.as_ref().and_then(|ctx| crate::guardrail_stream::output_buffer_owner(ctx.chain.as_ref())),
                            guardrail_hook = "output",
                            max_buffer_bytes,
                            "streaming response exceeded max_buffer_bytes; failing closed",
                        );
                        errored = true;
                        guard.comp().record_refusal(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED));
                        if let Some(ctx) = output_guardrail.as_ref() {
                            ctx.chain.record_output_buffer_exceeded();
                        }
                        yield Ok::<_, Infallible>(gemini::guardrail_event(
                            wire, None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED),
                        ));
                        break;
                    }
                }
            }
            // Delivery is counted by the outer DeliveryCounter wrapper
            // at poll_next time, not here — async_stream's yield
            // suspends BEFORE the consumer has actually pulled, so
            // a post-yield increment under-counts by 1 on every
            // abort path (#419, audit follow-up).
        }
        crate::attribution::note_upstream_stream_ended();
        if !errored && !guard.comp().answered {
            tracing::warn!(model = %client_facing_model, "chat upstream returned an empty stream");
            errored = true;
            let err = guard.comp().record_empty_stream();
            yield Ok::<_, Infallible>(gemini::stream_error(
                wire,
                err.http_status(),
                error_frame_payload(err.error_type(), crate::responses_bridge::EMPTY_STREAM_MESSAGE),
                None,
            ));
        }
        // Upstream EOF: the answer is delivered unless chunks are still held
        // back, which the release below settles. Recorded BEFORE the
        // end-of-stream guardrail work, which awaits remote provider calls
        // and is a routine drop point: a caller that has the whole answer and
        // leaves there must not be reported as having abandoned it. Same rule
        // as the sibling streams in messages.rs and responses_bridge.rs.
        guard.comp().reached_end =
            errored || !hold_back || cap_released || pending.is_empty();
        // The `include_usage` chunk. An ensemble's (#617) is the judge's
        // field-wise max plus the panel sum, as reported, like the buffered
        // ensemble's body, whether or not the judge reported any; a single upstream's is the last report with the
        // counters it left at zero estimated (`apply_estimated_usage`).
        // Stamped like the last chunk.
        let final_usage = if !client_requested_usage || wire == Wire::Native {
            None
        } else if let Some(base_usage) = base_usage.as_ref() {
            Some(stream_usage.unwrap_or_default().saturating_add(base_usage))
        } else if errored {
            last_usage
        } else {
            match guard.usage_frame_estimate().await {
                Some(filled) => {
                    // Built on the merged reports the record is counted
                    // from, so a counter reported only for accounting (an
                    // Anthropic `message_start`'s input and cache counts)
                    // reaches the client as the record bills it.
                    let mut usage = stream_usage.unwrap_or_default();
                    apply_estimated_usage(
                        &mut usage,
                        filled.prompt_tokens,
                        filled.completion_tokens,
                    );
                    Some(usage)
                }
                None => last_usage,
            }
        };
        if let (Some(final_usage), false) = (final_usage, errored) {
            let chunk = aisix_gateway::ChatChunk { provider_fields: last_usage_fields, choice_index: 0, logprobs: None,
                id: std::mem::take(&mut last_chunk_id),
                model: std::mem::take(&mut last_chunk_model),
                delta: Default::default(),
                finish_reason: None,
                usage: Some(final_usage),
                service_tier: last_chunk_tier.take(), accounting_usage: None, };
            if !hold_back || cap_released {
                if let Some(ev) = chunk_event!(chunk) {
                    yield Ok::<_, Infallible>(ev);
                }
            } else {
                pending_bytes.add(crate::held_content::chat_chunk_raw(&chunk));
                pending.push(chunk);
            }
        }
        // Per #204: run the output guardrail on the accumulated
        // assistant content BEFORE emitting `[DONE]`. Buffer-then-
        // check is the right cadence for a blocking guardrail:
        // per-chunk evaluation would still leak prefix bytes
        // 1..N-1 to the caller by the time chunk N matches the
        // forbidden literal — the secret reaches the wire
        // regardless. We accept the latency cost (whole completion
        // buffered) in exchange for the security control.
        //
        // Skip the check entirely when:
        //   - no output guardrail is configured (`content_buffer` is `None`)
        //   - the upstream stream errored (already sending error frame; no `[DONE]`)
        // The `errored` skip means a partially-streamed forbidden
        // literal would have already reached the caller — but per
        // docs §5 abnormal termination, the gateway has already
        // signaled the failure via SSE error event. Running the
        // guardrail on the partial would only add a second error
        // frame, not retroactively redact the leak.
        if !errored && !cap_released
            && hold_back {
                // Final scan of the held content (the last partial window,
                // or — for BufferFull — the whole response), then release
                // the held events if it scans clean.
                if let Some(ctx) = output_guardrail.as_ref() {
                    // Scan content + tool-call text together (#448 streaming
                    // parity) so blocked content in tool-call arguments can't
                    // leak. Joined with a newline; either part may be empty.
                    let tc_part = tool_calls_buf.as_ref().map(ChoiceTexts::joined).unwrap_or_default();
                    let synth = {
                        let comp = guard.comp();
                        let (id, model) = (comp.provider_request_id.clone(), comp.provider_model_version.clone());
                        let usage = aisix_gateway::UsageStats::new(comp.prompt_tokens, comp.completion_tokens);
                        move |text: String| aisix_gateway::ChatResponse { provider_fields: Default::default(), logprobs: None, more_choices: Vec::new(),
                            id: id.clone(),
                            model: model.clone(),
                            message: aisix_gateway::ChatMessage::assistant(text),
                            finish_reason: aisix_gateway::FinishReason::Stop,
                            usage: usage.clone(),
                            service_tier: None,
                        }
                    };
                    // What a window member rewrote and is still held goes
                    // into the end-of-stream pass as rewritten.
                    if let Some(w) = window.as_mut() {
                        let counts = w.held_rewrites(&mut pending);
                        crate::redact::merge_counts(&mut guard.comp().redacted_entity_counts, counts);
                    }
                    // Each window member scans what it has not; otherwise the
                    // whole response. Consulted with no text as well: a
                    // `custom` row decides for itself.
                    let mut seg_counts = crate::redact::RedactionCounts::new();
                    let mut seg_hits = Vec::new();
                    let verdict = match window.as_mut() {
                        Some(w) => {
                            let rest = w.scan_rest(&tc_part, &synth).await;
                            // The segment pass still reads text a member holds
                            // even when no member had anything left to scan.
                            if rest.is_some() || crate::chunk_window::holds_text(&pending) {
                                let (verdict, hits) = rest.unwrap_or((
                                    aisix_guardrails::GuardrailVerdict::Allow,
                                    Vec::new(),
                                ));
                                guard.comp().monitor_hits.extend(hits);
                                let verdict = crate::redact::moderate_body(
                                    ctx.chain.as_ref(),
                                    crate::redact::Direction::Output,
                                    None,
                                    verdict,
                                    &mut seg_counts,
                                    &mut seg_hits,
                                    |g| crate::redact::redact_chat_chunks(g, &mut pending),
                                )
                                .await;
                                Some(verdict)
                            } else {
                                None
                            }
                        }
                        None => {
                            let none = ChoiceTexts::default();
                            let whole = whole_scan_response(
                                synth(String::new()),
                                content_buffer.as_ref().unwrap_or(&none),
                                tool_calls_buf.as_ref().unwrap_or(&none),
                                "",
                            );
                            let screened = crate::redact::screen_response(
                                ctx.chain.as_ref(),
                                &mut (&mut pending, whole),
                                &mut seg_counts,
                                &mut seg_hits,
                                |(pending, whole), rewritten| {
                                    if !rewritten {
                                        return crate::redact::chat_response_whole_text(whole, false);
                                    }
                                    let (content, calls) =
                                        crate::chunk_window::held_texts(pending.iter());
                                    crate::redact::WholeText::Response(Cow::Owned(
                                        whole_scan_response(synth(String::new()), &content, &calls, ""),
                                    ))
                                },
                                |g, (pending, _)| crate::redact::redact_chat_chunks(g, pending),
                            )
                            .await;
                            Some(screened.verdict)
                        }
                    };
                    let blocked = if let Some(verdict) = verdict {
                        guard.comp().monitor_hits.extend(seg_hits);
                        // A remote mask rewrote the held chunks; the capture
                        // reads them as they go out.
                        crate::redact::merge_counts(
                            &mut guard.comp().redacted_entity_counts,
                            seg_counts,
                        );
                        match verdict {
                            aisix_guardrails::GuardrailVerdict::Block {
                                reason,
                                guardrail_name,
                                unavailable,
                            } => {
                                tracing::warn!(
                                    guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                                    guardrail_hook = "output",
                                    model = %ctx.model_name,
                                    reason = %reason,
                                    "guardrail blocked streaming response",
                                );
                                errored = true;
                                guard.comp().record_refusal(guardrail_name.as_deref(), unavailable.as_deref());
                                yield Ok::<_, Infallible>(gemini::guardrail_event(
                                    wire, guardrail_name.as_deref(), unavailable.as_deref(),
                                ));
                                true
                            }
                            aisix_guardrails::GuardrailVerdict::Bypass { reason } => {
                                let comp = guard.comp();
                                if comp.bypass_reason.is_empty() {
                                    comp.bypass_reason = reason;
                                }
                                false
                            }
                            _ => false,
                        }
                    } else {
                        false
                    };
                    if !blocked {
                        // #932: mask-action PII rules rewrite the held chunks
                        // before anything reaches the wire (channel reassembly
                        // — a masked span can cross chunk boundaries). Without
                        // a window the screening above did.
                        if window.is_some() {
                            let counts =
                                crate::redact::redact_chat_chunks(ctx.chain.as_ref(), &mut pending);
                            crate::redact::merge_counts(
                                &mut guard.comp().redacted_entity_counts,
                                counts,
                            );
                        }
                        let mut releasing = pending.drain(..);
                        while let Some(chunk) = releasing.next() {
                            if releasing.len() == 0 {
                                guard.comp().reached_end = true;
                            }
                            if let Some(ev) = chunk_event!(chunk) {
                                yield Ok::<_, Infallible>(ev);
                            }
                        }
                        pending_bytes.clear();
                    }
                }
            }
        // Stream completed normally. Yield [DONE] BEFORE the guard
        // drops at end-of-scope so the SSE sentinel reaches the
        // client before the on_complete telemetry fan-out. (Any
        // ordering relationship between the two is non-causal — both
        // are independent side effects on this thread — but matching
        // the prior "on_complete then [DONE]" intent feels right.)
        // For providers that don't emit `usage` in the stream the
        // accumulator's numeric fields stay 0; on_complete callers
        // must treat 0 as "no signal" (cp-api does — its pricing
        // catalog falls back to the standard rate when absent).
        //
        // Per docs §5: skip `[DONE]` on abnormal termination so SDK
        // consumers can detect truncation. The `errored` flag is
        // set by the loop above whenever an error event is yielded
        // OR by the output-guardrail check above on a Block verdict.
        guard.count_ahead(!errored).await;
        let observes = !errored && !hold_back && output_guardrail.is_some();
        if !errored {
            if let Some(end) = encoder.finish(wire) {
                if observes {
                    tail.terminal();
                }
                yield Ok::<_, Infallible>(end);
            }
        }
        // A chain that holds nothing back only observes, so its check of
        // what went out keeps no one waiting for the end of the response.
        if let (true, Some(content), Some(ctx)) =
            (observes, content_buffer.as_ref(), output_guardrail.as_ref())
        {
            tail.over();
            // Content + tool-call text (#448 parity).
            let none = ChoiceTexts::default();
            let calls = tool_calls_buf.as_ref().unwrap_or(&none);
            let synthesized = whole_scan_response(stream_scan_response(guard.comp())(String::new()), content, calls, "");
            // Every kind that reads slots judges the ones the buffered
            // branch's mask walker would rewrite, not the joined text
            // above (#1027), so a monitor observes what `block` would do.
            let segments = crate::redact::collect_segments(|g| {
                ChoiceTexts::offer(content, calls, g);
            });
            let comp = guard.comp();
            check_sent_output(ctx, &synthesized, segments, &mut comp.monitor_hits, &mut comp.bypass_reason).await;
        }
        guard.count_ahead(false).await;
        guard.complete();
        // On client disconnect, the generator
        // drops at the suspension point inside the loop; Drop fires
        // there with whatever StreamCompletion has been captured up
        // to that point — `reached_end` still false.
    };
    // Hyper polls this generator after the request-id middleware has
    // returned, so re-attach the request span here — while we're still
    // on the handler's stack and it is current. Without it the
    // end-of-stream output-guardrail checks below log without a
    // `request_id` and can't be traced back to the caller's
    // `x-aisix-request-id` (AISIX-Cloud#1060).
    DeliveryCounter {
        inner: Box::pin(wrapper.wrap(crate::request_id::in_request_span(inner))),
        delivered,
    }
}

/// What an output check of a stream reads: `text` as the response so far.
fn stream_scan_response(comp: &StreamCompletion) -> impl Fn(String) -> ChatResponse {
    let (id, model) = (
        comp.provider_request_id.clone(),
        comp.provider_model_version.clone(),
    );
    let usage = aisix_gateway::UsageStats::new(comp.prompt_tokens, comp.completion_tokens);
    move |text: String| ChatResponse {
        provider_fields: Default::default(),
        logprobs: None,
        more_choices: Vec::new(),
        id: id.clone(),
        model: model.clone(),
        message: aisix_gateway::ChatMessage::assistant(text),
        finish_reason: aisix_gateway::FinishReason::Stop,
        usage: usage.clone(),
        service_tier: None,
    }
}

/// What the output guardrails read of a streamed response at its end: a
/// message per choice, and `extra` with the first. `frame` carries what is not
/// text.
fn whole_scan_response(
    frame: ChatResponse,
    content: &ChoiceTexts,
    calls: &ChoiceTexts,
    extra: &str,
) -> ChatResponse {
    let mut texts = ChoiceTexts::joined_by_choice(content, calls);
    match texts.first_mut() {
        Some(first) => *first = join_lines(first, extra),
        None => texts.push(extra.to_owned()),
    }
    let (message, more_choices) = crate::guardrail_stream::choice_messages(texts);
    ChatResponse {
        message,
        more_choices,
        ..frame
    }
}

/// Append `text` to a content capture bounded by `cap`.
fn push_capture(capture: &mut String, cap: Option<u32>, text: &str) {
    if let Some(cap) = cap {
        if capture.len() < cap as usize {
            capture.push_str(text);
        }
    }
}

fn sse_data_frame(data: String) -> bytes::Bytes {
    bytes::Bytes::from(format!("data: {data}\n\n"))
}

/// Relay a native Gemini stream's own frames (see
/// [`gemini::native::frames`]) to the client as the upstream sent them,
/// accounting for them as [`build_sse_stream`] does for chunks. An output
/// guardrail holds, masks and refuses whole frames: a `window` chain through
/// [`crate::sse_window::FrameWindow`], a `buffer_full` one by holding the
/// whole response, and one that does not hold scans once at the end. A mask
/// is spliced into the frames that carried the value, and the candidate it
/// rewrote loses its log probabilities and the answer text its grounding
/// quotes; every other byte is the upstream's.
// `refuse!` also ends the stream past the loop, where its flags go unread.
#[allow(clippy::too_many_arguments, unused_assignments)]
fn build_native_relay<F>(
    upstream: gemini::native::FrameStream,
    mut answer_finish: AnswerFinish,
    output_guardrail: Option<StreamGuardrailContext>,
    started: Instant,
    attempt_started: Instant,
    content_cap: Option<u32>,
    estimator: Option<crate::token_estimate::Estimator>,
    tail: StreamTail,
    on_complete: F,
) -> impl Stream<Item = Result<bytes::Bytes, Infallible>>
where
    F: FnOnce(StreamCompletion) + Send + 'static,
{
    use crate::sse_window::FrameEnd;
    use aisix_guardrails::{GuardrailVerdict, StreamOutputPolicy};
    let delivered = Arc::new(AtomicU32::new(0));
    let delivered_for_drop = Arc::clone(&delivered);
    let wrapper = tail.clone();
    let inner = async_stream::stream! {
        let mut guard = CompleteOnDrop {
            slot: Some((on_complete, StreamCompletion::default())),
            delivered: delivered_for_drop,
            estimate: crate::token_estimate::StreamEstimate::new(estimator),
        };
        let mut upstream = upstream;
        let policy = output_guardrail
            .as_ref()
            .map(|ctx| ctx.chain.stream_output_policy())
            .unwrap_or_default();
        let hold_back = policy.holds_back();
        let mut window = output_guardrail.as_ref().and_then(|ctx| {
            crate::sse_window::FrameWindow::new(&ctx.chain, &policy, gemini::native::frame_class)
        });
        let buffer_cap = match &policy {
            StreamOutputPolicy::BufferFull { max_buffer_bytes, on_exceeded_fail_open }
                if hold_back && window.is_none() =>
            {
                Some((*max_buffer_bytes, *on_exceeded_fail_open))
            }
            _ => None,
        };
        // Whether frames are held back; `false` from the start for a chain
        // that only scans at the end.
        let mut holding = hold_back;
        // A fail-open cap released what was held: the rest goes out unscanned.
        let mut released = false;
        // The whole response, under `buffer_full`.
        let mut held: Vec<u8> = Vec::new();
        let mut held_bytes = crate::held_content::HeldBytes::default();
        let mut held_content = crate::held_content::HeldBuffer::default();
        // What a scan of the whole response reads, when no window does.
        let mut content = ChoiceTexts::default();
        let mut tool_calls = ChoiceTexts::default();
        // Arguments streamed as `partialArgs`, which the chunks do not carry.
        let mut partial_args = gemini::native::PartialArgsText::default();
        let mut stream_usage: Option<aisix_gateway::chat::UsageStats> = None;
        let mut first_chunk_seen = false;
        let mut errored = false;
        let mut held_captured = false;
        macro_rules! emit {
            ($bytes:expr) => {{
                let bytes: Vec<u8> = $bytes;
                if !bytes.is_empty() {
                    if guard.comp().downstream_latency_ms == 0 {
                        guard.comp().downstream_latency_ms =
                            crate::attempt::measured_ms(started.elapsed());
                    }
                    yield Ok::<_, Infallible>(bytes::Bytes::from(bytes));
                }
            }};
        }
        // A stream that stops on an upstream error ends its content capture
        // with the text still held, as the mask rules rewrite it. Taken
        // before that frame goes out. What a guardrail refused is not
        // captured at all.
        macro_rules! capture_held_once {
            () => {
                if let (Some(_), Some(chain), false, true) = (
                    content_cap,
                    output_guardrail.as_ref().and_then(|ctx| ctx.capture_chain.as_ref()),
                    held_captured,
                    holding,
                ) {
                    let mut text = match window.as_mut() {
                        Some(w) => w.held_text(),
                        // Held whole, the text has not been to a member
                        // outside the gateway that masks it.
                        None if chain.masks_output_remotely() => String::new(),
                        None => gemini::native::frames_text(&held),
                    };
                    crate::redact::redact_captured_output(chain.as_ref(), &mut text);
                    push_capture(&mut guard.comp().response_text, content_cap, &text);
                    held_captured = true;
                }
            };
        }
        macro_rules! refuse {
            ($name:expr, $unavailable:expr) => {{
                let (name, unavailable): (Option<String>, Option<String>) = ($name, $unavailable);
                errored = true;
                guard.comp().record_refusal(name.as_deref(), unavailable.as_deref());
                yield Ok::<_, Infallible>(sse_data_frame(gemini::stream_error_body(
                    422,
                    crate::error::guardrail_block_frame_payload(name.as_deref(), unavailable.as_deref()),
                    None,
                )));
            }};
        }
        while let Some(item) = upstream.next().await {
            let frame = match item {
                Ok(frame) => frame,
                Err(err) => {
                    crate::attempt::StreamFailure::record(&mut guard.comp().failure, &err);
                    capture_held_once!();
                    errored = true;
                    yield Ok::<_, Infallible>(sse_data_frame(gemini::stream_error_body(
                        err.http_status(),
                        error_frame_payload(err.error_type(), &err.stream_frame_message()),
                        gemini::native_error(&err),
                    )));
                    break;
                }
            };
            if !first_chunk_seen && !frame.chunks.is_empty() {
                first_chunk_seen = true;
                guard.comp().upstream_ttft_ms = crate::attempt::measured_ms(attempt_started.elapsed());
                crate::attribution::note_upstream_first_frame();
            }
            let mut finished = false;
            for chunk in &frame.chunks {
                let comp = guard.comp();
                if !chunk.id.is_empty() {
                    comp.provider_request_id =
                        crate::usage_attr::sanitize_provider_response_id(&chunk.id);
                }
                if !chunk.model.is_empty() {
                    comp.provider_model_version = chunk.model.clone();
                }
                if let Some(tier) = &chunk.service_tier {
                    comp.service_tier = Some(tier.as_str().to_owned());
                }
                comp.answered |= carries_answer(chunk);
                answer_finish.observe(chunk);
                // The output message describes candidate zero, including its finish reason.
                if let Some(fr) = chunk.finish_reason.as_ref() {
                    finished = true;
                    if chunk.choice_index == 0 {
                        comp.finish_reason = finish_reason_label(fr);
                    }
                }
                {
                    use crate::token_estimate::push_capped;
                    if let Some(text) = chunk.delta.content.as_deref() {
                        push_capped(&mut comp.est_output_text, text);
                    }
                    if let Some(text) = chunk.delta.reasoning_content.as_deref() {
                        push_capped(&mut comp.est_output_text, text);
                    }
                    for f in chunk.delta.tool_calls.iter().flatten().filter_map(|tc| tc.get("function")) {
                        for key in ["name", "arguments"] {
                            if let Some(t) = f.get(key).and_then(|v| v.as_str()) {
                                push_capped(&mut comp.est_output_text, t);
                            }
                        }
                    }
                }
                if let Some(u) = chunk.usage.as_ref() {
                    let acc = match stream_usage.as_ref() {
                        Some(prev) => prev.max_fieldwise(u),
                        None => u.clone(),
                    };
                    comp.prompt_tokens = acc.prompt_tokens;
                    comp.completion_tokens = acc.completion_tokens;
                    comp.usage_reported = acc.reported;
                    comp.total_tokens = acc.total_tokens as u64;
                    comp.cache_write_tokens = acc.cache_write_tokens;
                    comp.modality = acc.modality;
                    comp.cache_creation_ttl = acc.cache_creation_ttl;
                    comp.cached_prompt_tokens = acc.cached_prompt_tokens;
                    comp.reasoning_tokens = acc.reasoning_tokens;
                    comp.cache_creation_tokens = acc.cache_creation_tokens;
                    comp.cache_read_tokens = acc.cache_read_tokens;
                    aisix_gateway::chat::merge_stream_upstream_total(
                        &mut comp.upstream_total_tokens,
                        u.upstream_total_tokens,
                    );
                    comp.reasoning_folded_into_completion = u.reasoning_folded_into_completion;
                    stream_usage = Some(acc);
                }
                // A whole-response scan reads each candidate's text and each
                // tool call; a window reads the frames themselves.
                if output_guardrail.is_some() && window.is_none() && !released {
                    content.push_answer(chunk);
                    for (channel, tc) in crate::chunk_window::chunk_calls(chunk) {
                        let parts = crate::chunk_window::tool_call_parts(&tc);
                        tool_calls.push_call(chunk.choice_index, channel, parts);
                    }
                }
            }
            if output_guardrail.is_some() && window.is_none() && !released {
                gemini::native::push_partial_args_text(&frame.raw, &mut partial_args);
            }
            if let Some(err) = frame.error.as_ref() {
                // Google's own error frame goes out as Google sent it.
                crate::attempt::StreamFailure::record(&mut guard.comp().failure, err);
                capture_held_once!();
                errored = true;
                if aisix_gateway::wants_upstream_error_body() {
                    crate::attribution::note_client_error_body(
                        String::from_utf8_lossy(&frame.raw).into_owned(),
                    );
                }
                yield Ok::<_, Infallible>(bytes::Bytes::from(frame.raw));
                break;
            }
            let raw = frame.raw;
            if !holding {
                let raw = match window.as_ref() {
                    Some(w) => gemini::native::drop_grounding_text(raw, |key| w.rewrote(key)),
                    None => raw,
                };
                if content_cap.is_some() {
                    let text = gemini::native::frames_text(&raw);
                    push_capture(&mut guard.comp().response_text, content_cap, &text);
                }
                if finished {
                    guard.count_ahead(true).await;
                    if output_guardrail.is_some() && !released && answer_finish.is_complete() {
                        tail.terminal();
                    }
                }
                emit!(raw);
                continue;
            }
            if let (Some(w), Some(ctx)) = (window.as_mut(), output_guardrail.as_ref()) {
                let synth = stream_scan_response(guard.comp());
                let mut hits = Vec::new();
                // Copied: a client that leaves during the scan drops this stream.
                    let mut bypass = guard.comp().bypass_reason.clone();
                let (mut out, end) = w.offer_all(&raw, &synth, &mut hits, &mut bypass).await;
                {
                    let comp = guard.comp();
                    comp.bypass_reason = bypass;
                    comp.monitor_hits.extend(hits);
                    crate::redact::merge_counts(&mut comp.redacted_entity_counts, w.take_counts());
                    push_capture(&mut comp.response_text, content_cap, &w.take_wire_text());
                }
                let mut refusal = None;
                match end {
                    None => {}
                    Some(FrameEnd::Blocked { reason, guardrail_name, unavailable }) => {
                        tracing::warn!(
                            guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                            guardrail_hook = "output",
                            model = %ctx.model_name,
                            reason = %reason,
                            "guardrail blocked streaming response (window)",
                        );
                        refusal = Some((guardrail_name, unavailable));
                    }
                    Some(FrameEnd::OverCap { max_buffer_bytes, fail_open: false, .. }) => {
                        tracing::warn!(
                            guardrail_name = crate::guardrail_stream::output_buffer_owner(ctx.chain.as_ref()),
                            guardrail_hook = "output",
                            max_buffer_bytes,
                            "streaming response exceeded max_buffer_bytes; failing closed",
                        );
                        ctx.chain.record_output_buffer_exceeded();
                        refusal = Some((None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned())));
                    }
                    Some(FrameEnd::OverCap { fail_open: true, rest, .. }) => {
                        crate::guardrail_stream::release_output_buffer_unscanned(ctx.chain.as_ref());
                        let comp = guard.comp();
                        if comp.bypass_reason.is_empty() {
                            comp.bypass_reason = crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned();
                        }
                        push_capture(&mut comp.response_text, content_cap, &w.held_text());
                        push_capture(&mut comp.response_text, content_cap, &w.text_of(&rest));
                        out.extend(w.release_unscanned(&rest));
                        holding = false;
                        released = true;
                    }
                }
                if finished && refusal.is_none() {
                    guard.count_ahead(true).await;
                }
                out = gemini::native::drop_grounding_text(out, |key| w.rewrote(key));
                emit!(out);
                if let Some((name, unavailable)) = refusal {
                    refuse!(name, unavailable);
                    break;
                }
                continue;
            }
            if let (Some((max_buffer_bytes, fail_open)), Some(ctx)) = (buffer_cap, output_guardrail.as_ref()) {
                let content_len: usize = frame.chunks.iter().map(|c| crate::held_content::chat_delta(&c.delta)).sum();
                held_content.hold(content_len, raw.len());
                held.extend_from_slice(&raw);
                held_bytes.set(held.len());
                if held_content.exceeds(max_buffer_bytes) {
                    if fail_open {
                        crate::guardrail_stream::release_output_buffer_unscanned(ctx.chain.as_ref());
                        let comp = guard.comp();
                        if comp.bypass_reason.is_empty() {
                            comp.bypass_reason = crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned();
                        }
                        if content_cap.is_some() {
                            push_capture(&mut comp.response_text, content_cap, &gemini::native::frames_text(&held));
                        }
                        holding = false;
                        released = true;
                        held_bytes.clear();
                        emit!(std::mem::take(&mut held));
                    } else {
                        tracing::warn!(
                            guardrail_name = crate::guardrail_stream::output_buffer_owner(ctx.chain.as_ref()),
                            guardrail_hook = "output",
                            max_buffer_bytes,
                            "streaming response exceeded max_buffer_bytes; failing closed",
                        );
                        ctx.chain.record_output_buffer_exceeded();
                        refuse!(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned()));
                        break;
                    }
                }
            }
        }
        crate::attribution::note_upstream_stream_ended();
        if !errored && !guard.comp().answered {
            tracing::warn!("native Gemini upstream returned an empty stream");
            errored = true;
            let err = guard.comp().record_empty_stream();
            yield Ok::<_, Infallible>(sse_data_frame(gemini::stream_error_body(
                err.http_status(),
                error_frame_payload(err.error_type(), crate::responses_bridge::EMPTY_STREAM_MESSAGE),
                None,
            )));
        }
        // Delivered unless frames are still held; see `build_sse_stream`.
        guard.comp().reached_end = errored
            || !holding
            || match window.as_ref() {
                Some(w) => !w.holds_frames(),
                None => held.is_empty(),
            };
        if let (false, Some(ctx)) = (errored, output_guardrail.as_ref()) {
            if released {
                // Released past a fail-open cap: nothing left to scan.
            } else if let Some(mut w) = window.take() {
                // Each member scans what it has not, then the segment pass
                // masks the held frames.
                let synth = stream_scan_response(guard.comp());
                let rest = w.scan_rest(&synth).await;
                let mut out = Vec::new();
                let mut refusal = None;
                if rest.is_some() || w.holds_text() {
                    let (verdict, hits) = rest.unwrap_or((GuardrailVerdict::Allow, Vec::new()));
                    guard.comp().monitor_hits.extend(hits);
                    let (mut frames, _held_share) = w.take_held_counted();
                    let mut seg_counts = crate::redact::RedactionCounts::new();
                    let mut seg_hits = Vec::new();
                    let verdict = crate::redact::moderate_body(
                        ctx.chain.as_ref(),
                        crate::redact::Direction::Output,
                        None,
                        verdict,
                        &mut seg_counts,
                        &mut seg_hits,
                        |g| match gemini::native::redact_frames(g, &frames) {
                            Some((rewritten, counts)) => {
                                frames = rewritten;
                                counts
                            }
                            None => crate::redact::RedactionCounts::new(),
                        },
                    )
                    .await;
                    {
                        let comp = guard.comp();
                        comp.monitor_hits.extend(seg_hits);
                        crate::redact::merge_counts(&mut comp.redacted_entity_counts, seg_counts);
                    }
                    match verdict {
                        GuardrailVerdict::Block { reason, guardrail_name, unavailable } => {
                            tracing::warn!(
                                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                                guardrail_hook = "output",
                                model = %ctx.model_name,
                                reason = %reason,
                                "guardrail blocked streaming response",
                            );
                            refusal = Some((guardrail_name, unavailable));
                        }
                        verdict => {
                            if let GuardrailVerdict::Bypass { reason } = verdict {
                                let comp = guard.comp();
                                if comp.bypass_reason.is_empty() {
                                    comp.bypass_reason = reason;
                                }
                            }
                            if let Some((rewritten, counts)) =
                                gemini::native::redact_frames(ctx.chain.as_ref(), &frames)
                            {
                                frames = rewritten;
                                crate::redact::merge_counts(&mut guard.comp().redacted_entity_counts, counts);
                            }
                            let (bytes, text) = w.finish(&frames, &|_| None);
                            out.extend(bytes);
                            push_capture(&mut guard.comp().response_text, content_cap, &text);
                        }
                    }
                } else {
                    let frames = w.take_held();
                    let (bytes, _) = w.finish(&frames, &|_| None);
                    out.extend(bytes);
                }
                {
                    let comp = guard.comp();
                    crate::redact::merge_counts(&mut comp.redacted_entity_counts, w.take_counts());
                    push_capture(&mut comp.response_text, content_cap, &w.take_wire_text());
                }
                if refusal.is_none() {
                    guard.count_ahead(true).await;
                    guard.comp().reached_end = true;
                }
                out = gemini::native::drop_grounding_text(out, |key| w.rewrote(key));
                emit!(out);
                if let Some((name, unavailable)) = refusal {
                    refuse!(name, unavailable);
                }
            } else if hold_back {
                // `buffer_full`: scan the whole response, then mask and
                // release it.
                let synth = stream_scan_response(guard.comp());
                let whole = whole_scan_response(
                    synth(String::new()),
                    &content,
                    &tool_calls,
                    &partial_args.text(),
                );
                let mut seg_counts = crate::redact::RedactionCounts::new();
                let mut seg_hits = Vec::new();
                let verdict = crate::redact::screen_response(
                    ctx.chain.as_ref(),
                    &mut (&mut held, whole),
                    &mut seg_counts,
                    &mut seg_hits,
                    |(held, whole), rewritten| {
                        if !rewritten {
                            return crate::redact::chat_response_whole_text(whole, false);
                        }
                        let (content, calls, partial) = gemini::native::held_texts(held);
                        crate::redact::WholeText::Response(Cow::Owned(whole_scan_response(
                            synth(String::new()),
                            &content,
                            &calls,
                            &partial.text(),
                        )))
                    },
                    |g, (held, _)| match gemini::native::redact_frames(g, held) {
                        Some((rewritten, counts)) => {
                            **held = rewritten;
                            counts
                        }
                        None => crate::redact::RedactionCounts::new(),
                    },
                )
                .await
                .verdict;
                {
                    let comp = guard.comp();
                    comp.monitor_hits.extend(seg_hits);
                    crate::redact::merge_counts(&mut comp.redacted_entity_counts, seg_counts);
                }
                match verdict {
                    GuardrailVerdict::Block { reason, guardrail_name, unavailable } => {
                        tracing::warn!(
                            guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                            guardrail_hook = "output",
                            model = %ctx.model_name,
                            reason = %reason,
                            "guardrail blocked streaming response",
                        );
                        refuse!(guardrail_name, unavailable);
                    }
                    verdict => {
                        if let GuardrailVerdict::Bypass { reason } = verdict {
                            let comp = guard.comp();
                            if comp.bypass_reason.is_empty() {
                                comp.bypass_reason = reason;
                            }
                        }
                        if content_cap.is_some() {
                            let text = gemini::native::frames_text(&held);
                            push_capture(&mut guard.comp().response_text, content_cap, &text);
                        }
                        held_bytes.clear();
                        guard.count_ahead(true).await;
                        guard.comp().reached_end = true;
                        emit!(std::mem::take(&mut held));
                    }
                }
            } else {
                // A chain that does not hold only observes: one check of
                // what went out, which keeps no one waiting.
                tail.over();
                let whole = whole_scan_response(
                    stream_scan_response(guard.comp())(String::new()),
                    &content,
                    &tool_calls,
                    &partial_args.text(),
                );
                let segments = crate::redact::collect_segments(|g| {
                    ChoiceTexts::offer(&content, &tool_calls, g);
                    partial_args.offer(g);
                });
                let comp = guard.comp();
                check_sent_output(ctx, &whole, segments, &mut comp.monitor_hits, &mut comp.bypass_reason).await;
            }
        }
        drop(held_bytes);
        guard.count_ahead(false).await;
        guard.complete();
    };
    DeliveryCounter {
        inner: Box::pin(wrapper.wrap(crate::request_id::in_request_span(inner))),
        delivered,
    }
}

/// Stream wrapper that increments `delivered` on every `poll_next ->
/// Ready(Some(_))`. This is the canonical "consumer actually received
/// this item" signal — it fires AT the moment axum's SSE driver pulls
/// the event off. Pair with `CompleteOnDrop` so the Drop guard can
/// read the exact count even on mid-stream cancellation. Issue #419.
///
/// The inner stream is `Pin<Box<dyn Stream<...> + Send>>` so this
/// wrapper itself is `Unpin` and avoids the `forbid(unsafe_code)`
/// pin-projection dance. The boxing is per-request and negligible
/// against the rest of the chat-completion hot path.
struct DeliveryCounter<T> {
    inner: std::pin::Pin<Box<dyn Stream<Item = T> + Send>>,
    delivered: Arc<AtomicU32>,
}

impl<T> Stream for DeliveryCounter<T> {
    type Item = T;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        match self.inner.as_mut().poll_next(cx) {
            std::task::Poll::Ready(Some(item)) => {
                self.delivered.fetch_add(1, Ordering::Relaxed);
                std::task::Poll::Ready(Some(item))
            }
            other => other,
        }
    }
}

/// The end-of-stream check of a response already sent live: `response` is
/// what the kinds that read a joined text judge, `segments` what the others
/// do. Only a chain that observes reaches it, so its verdict can no longer
/// change the response.
async fn check_sent_output(
    ctx: &StreamGuardrailContext,
    response: &aisix_gateway::ChatResponse,
    segments: Vec<aisix_guardrails::ScanSegment>,
    monitor_hits: &mut Vec<aisix_core::models::GuardrailMonitorHit>,
    bypass_reason: &mut String,
) {
    let chain: &dyn aisix_guardrails::Guardrail = ctx.chain.as_ref();
    let (verdict, hits) = chain.check_output_non_segment_observed(response).await;
    monitor_hits.extend(hits);
    let verdict = crate::redact::moderate_body_local_given(
        chain,
        crate::redact::Direction::Output,
        None,
        verdict,
        &mut crate::redact::RedactionCounts::new(),
        monitor_hits,
        Some(segments),
        |_| crate::redact::RedactionCounts::new(),
    )
    .await;
    match verdict {
        GuardrailVerdict::Block {
            reason,
            guardrail_name,
            ..
        } => {
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "output",
                model = %ctx.model_name,
                reason = %reason,
                "output guardrail returned a block after the response was sent",
            );
        }
        GuardrailVerdict::Bypass { reason } if bypass_reason.is_empty() => *bypass_reason = reason,
        _ => {}
    }
}

/// `a` and `b` on lines of their own, either left out when empty.
fn join_lines(a: &str, b: &str) -> String {
    match (a.is_empty(), b.is_empty()) {
        (_, true) => a.to_owned(),
        (true, false) => b.to_owned(),
        (false, false) => format!("{a}\n{b}"),
    }
}

/// Build the `data:` payload for an SSE `event: error` frame.
/// The OpenAI Node SDK calls `JSON.parse(sse.data)` BEFORE checking
/// `sse.event === "error"`, so a plain-string payload yields a
/// `SyntaxError` ("Could not parse message into JSON: ...") on the
/// SDK side rather than the typed `APIError` callers expect. Emit
/// the OpenAI error envelope shape per
/// <https://platform.openai.com/docs/guides/error-codes/api-errors>:
/// `{"error": {"message": "...", "type": "..."}}`.
fn error_frame_payload(error_type: &str, message: &str) -> String {
    serde_json::to_string(&serde_json::json!({
        "error": {
            "message": message,
            "type": error_type,
        }
    }))
    // unreachable in practice — `serde_json::to_string` of a
    // `Value` cannot fail. The fallback emits a minimal valid
    // envelope so SDK consumers' `JSON.parse` still succeeds.
    .unwrap_or_else(|_| {
        r#"{"error":{"message":"error","type":"internal_error"}}"#.into()
    })
}

#[cfg(test)]
mod cooldown_tests {
    use super::*;
    use aisix_core::CooldownConfig;
    use std::time::Duration as StdDuration;

    fn upstream(status: u16) -> BridgeError {
        BridgeError::upstream_status(status, "boom")
    }

    fn upstream_with_retry_after(status: u16, secs: u64) -> BridgeError {
        BridgeError::upstream_status_with_retry_after(
            status,
            "rate limited",
            Some(StdDuration::from_secs(secs)),
        )
    }

    /// The minimum an operator has to write to turn cooldown on. Every
    /// default-knob test below runs against it, because an absent
    /// `enabled` is now "off" and would make them all vacuously pass.
    fn enabled() -> CooldownConfig {
        CooldownConfig {
            enabled: Some(true),
            ..Default::default()
        }
    }

    #[test]
    fn no_cooldown_config_never_cools_down() {
        // AISIX-Cloud#1499: a model whose operator never configured
        // cooldown stays in rotation, whatever the upstream returns.
        // Every status in the old built-in trigger list, plus the
        // transport categories that used to fire on the same default.
        for status in [401, 408, 429, 500, 502, 503, 504, 529] {
            assert!(
                decide_cooldown(&upstream(status), None).is_none(),
                "status={status} cooled down a model with no cooldown config"
            );
        }
        assert!(decide_cooldown(&BridgeError::Transport("conn refused".into()), None).is_none());
        assert!(decide_cooldown(&BridgeError::StreamAborted, None).is_none());
        assert!(decide_cooldown(
            &BridgeError::Timeout {
                cause: String::new(),
                elapsed_ms: 30_000
            },
            None
        )
        .is_none());
        // A present block that never says `enabled: true` is the same
        // "not asked for" — this is the shape the console writes when
        // the operator only touched another knob.
        let tuned = CooldownConfig {
            default_seconds: Some(90),
            ..Default::default()
        };
        assert!(decide_cooldown(&upstream(429), Some(&tuned)).is_none());
    }

    #[test]
    fn default_config_cooldowns_429() {
        let (ttl, reason) = decide_cooldown(&upstream(429), Some(&enabled())).unwrap();
        assert_eq!(ttl, StdDuration::from_secs(30));
        assert_eq!(reason, "upstream_rate_limited");
    }

    #[test]
    fn default_config_cooldowns_401_even_though_non_retryable() {
        // H1 contract: 401 cools down. Non-retryable upstream errors
        // (auth failure) should still take the target out of rotation,
        // because the same key will keep failing on subsequent
        // requests. The retry-vs-cooldown split is the whole point.
        let (ttl, reason) = decide_cooldown(&upstream(401), Some(&enabled())).unwrap();
        assert_eq!(ttl, StdDuration::from_secs(30));
        assert_eq!(reason, "upstream_auth_failure");
    }

    #[test]
    fn default_config_cooldowns_408() {
        let (_, reason) = decide_cooldown(&upstream(408), Some(&enabled())).unwrap();
        assert_eq!(reason, "upstream_request_timeout");
    }

    #[test]
    fn default_config_cooldowns_5xx() {
        for status in [500, 502, 503, 504, 529] {
            let (_, reason) = decide_cooldown(&upstream(status), Some(&enabled())).unwrap();
            assert_eq!(reason, "upstream_server_error", "status={status}");
        }
    }

    #[test]
    fn default_config_skips_400_and_other_4xx() {
        // Caller bugs (400, 403, 422) are not cooldown signals — the
        // model didn't fail, the request did.
        assert!(decide_cooldown(&upstream(400), Some(&enabled())).is_none());
        assert!(decide_cooldown(&upstream(403), Some(&enabled())).is_none());
        assert!(decide_cooldown(&upstream(422), Some(&enabled())).is_none());
    }

    #[test]
    fn default_config_cooldowns_timeout_and_transport_errors() {
        assert!(decide_cooldown(
            &BridgeError::Timeout {
                cause: String::new(),
                elapsed_ms: 30_000
            },
            Some(&enabled())
        )
        .is_some());
        assert!(decide_cooldown(
            &BridgeError::Transport("conn refused".into()),
            Some(&enabled())
        )
        .is_some());
        assert!(decide_cooldown(&BridgeError::StreamAborted, Some(&enabled())).is_some());
        assert!(decide_cooldown(
            &BridgeError::UpstreamDecode("bad json".into()),
            Some(&enabled())
        )
        .is_none());
    }

    #[test]
    fn config_disabled_skips_cooldown() {
        let cfg = CooldownConfig {
            enabled: Some(false),
            ..Default::default()
        };
        assert!(decide_cooldown(&upstream(429), Some(&cfg)).is_none());
        assert!(decide_cooldown(&upstream(500), Some(&cfg)).is_none());
    }

    #[test]
    fn config_override_trigger_statuses_excludes_429() {
        // Operator wants 429 to NOT cool down (e.g. heavy retry policy
        // already handles burst). 500s still cool down.
        let cfg = CooldownConfig {
            trigger_statuses: Some(vec![500, 502, 503]),
            ..enabled()
        };
        assert!(decide_cooldown(&upstream(429), Some(&cfg)).is_none());
        assert!(decide_cooldown(&upstream(503), Some(&cfg)).is_some());
    }

    #[test]
    fn honor_retry_after_uses_upstream_hint() {
        let (ttl, _) =
            decide_cooldown(&upstream_with_retry_after(429, 75), Some(&enabled())).unwrap();
        assert_eq!(ttl, StdDuration::from_secs(75));
    }

    #[test]
    fn honor_retry_after_clamps_to_max_seconds() {
        // Upstream is misbehaving — Retry-After: 100000. Clamp to
        // configured max so we don't lose the target for hours.
        let cfg = CooldownConfig {
            max_seconds: Some(60),
            ..enabled()
        };
        let (ttl, _) =
            decide_cooldown(&upstream_with_retry_after(429, 100_000), Some(&cfg)).unwrap();
        assert_eq!(ttl, StdDuration::from_secs(60));
    }

    #[test]
    fn honor_retry_after_disabled_falls_back_to_default() {
        let cfg = CooldownConfig {
            honor_retry_after: Some(false),
            default_seconds: Some(45),
            ..enabled()
        };
        let (ttl, _) = decide_cooldown(&upstream_with_retry_after(429, 5), Some(&cfg)).unwrap();
        assert_eq!(ttl, StdDuration::from_secs(45));
    }

    #[test]
    fn trigger_on_timeout_false_disables_timeout_cooldown() {
        let cfg = CooldownConfig {
            trigger_on_timeout: Some(false),
            ..enabled()
        };
        assert!(decide_cooldown(
            &BridgeError::Timeout {
                cause: String::new(),
                elapsed_ms: 1
            },
            Some(&cfg)
        )
        .is_none());
    }

    #[test]
    fn config_error_never_cools_down() {
        // Misconfig = WE are wrong; cooling down doesn't help.
        assert!(
            decide_cooldown(&BridgeError::Config("bad key".into()), Some(&enabled())).is_none()
        );
    }
}

#[cfg(test)]
mod sanitize_tag_tests {
    use super::*;

    #[test]
    fn sanitize_tag_empty_stays_empty() {
        assert_eq!(sanitize_tag(String::new()), "");
    }

    #[test]
    fn sanitize_tag_strips_newlines_carriage_returns_and_nul() {
        // Injection attempt: a label that, if echoed verbatim into a
        // line-oriented log on the cp-api side, would forge an
        // "injected-internal-key: secret" line. Sanitiser must strip
        // all control chars including \r and \0.
        let evil = "production\ninjected-internal-key: secret\r\0".to_string();
        let safe = sanitize_tag(evil);
        assert!(!safe.contains('\n'));
        assert!(!safe.contains('\r'));
        assert!(!safe.contains('\0'));
        // Visible chars survive untouched.
        assert!(safe.starts_with("production"));
        assert!(safe.contains("injected-internal-key: secret"));
    }

    #[test]
    fn sanitize_tag_caps_length_at_256() {
        let huge = "a".repeat(10_000);
        let safe = sanitize_tag(huge);
        assert_eq!(safe.len(), 256);
    }

    #[test]
    fn sanitize_tag_preserves_normal_ascii_and_unicode() {
        // Real-world labels include hyphens, slashes, spaces, and
        // non-ASCII (operator might label a team in their language).
        let normal = "team-α / prod-east-1".to_string();
        assert_eq!(sanitize_tag(normal.clone()), normal);
    }
}

#[cfg(test)]
mod complete_on_drop_tests {
    //! Issue #419: streaming-abort cost-leak gate.
    //!
    //! The DP's streaming SSE generator (`build_sse_stream`) wraps an
    //! `on_complete` callback in a `CompleteOnDrop` guard so the
    //! callback fires reliably on BOTH normal stream completion AND
    //! mid-stream cancellation. Before the gate, the upstream's
    //! `usage` block populated `completion_tokens` regardless of
    //! whether any chunk actually reached the client — a customer
    //! who aborted mid-await was still billed for tokens the gateway
    //! never delivered.
    //!
    //! Delivery counting is driven by the `DeliveryCounter` stream
    //! wrapper: every `poll_next -> Ready(Some(_))` increments the
    //! shared `Arc<AtomicU32>`. `CompleteOnDrop::drop` reads that
    //! atomic and gates the completion-side counters on zero.
    //!
    //! These tests exercise the Drop logic directly — no real
    //! upstream stream, no axum, no httptest. Construct a
    //! StreamCompletion, set the shared atomic to simulate "N
    //! chunks delivered to the consumer", drop, observe the
    //! callback args.
    use super::{
        apply_estimated_usage, cache_inclusive_total, effective_subcall_usage,
        estimate_missing_chat_usage, estimate_subcall_tokens, subcall_estimated_counts, AtomicU32,
        CompleteOnDrop, StreamCompletion,
    };
    use aisix_gateway::chat::UsageStats;
    use std::sync::{Arc, Mutex};

    /// Build the guard with `delivered_count` pre-set on the
    /// shared atomic, drop it, return whatever on_complete received.
    fn drop_and_capture(comp: StreamCompletion, delivered_count: u32) -> StreamCompletion {
        let captured: Arc<Mutex<Option<StreamCompletion>>> = Arc::new(Mutex::new(None));
        let cap = captured.clone();
        let delivered = Arc::new(AtomicU32::new(delivered_count));
        {
            let guard = CompleteOnDrop {
                slot: Some((
                    move |c: StreamCompletion| {
                        *cap.lock().unwrap() = Some(c);
                    },
                    comp,
                )),
                delivered,
                estimate: Default::default(),
            };
            drop(guard);
        }
        let out = captured.lock().unwrap().take().expect("on_complete fired");
        out
    }

    /// Same as [`drop_and_capture`] but with a token estimator armed
    /// (AISIX-Cloud#1074) — the request is one user message "Hello".
    fn drop_and_capture_with_estimator(
        comp: StreamCompletion,
        delivered_count: u32,
    ) -> StreamCompletion {
        let captured: Arc<Mutex<Option<StreamCompletion>>> = Arc::new(Mutex::new(None));
        let cap = captured.clone();
        let delivered = Arc::new(AtomicU32::new(delivered_count));
        let req = aisix_gateway::chat::ChatFormat::new(
            "relay-model",
            vec![aisix_gateway::chat::ChatMessage {
                reasoning_blocks: Vec::new(),
                role: aisix_gateway::chat::Role::User,
                content: Some("Hello".into()),
                content_blocks: None,
                name: None,
                tool_call_id: None,
                extra: serde_json::Map::new(),
            }],
        );
        {
            let guard = CompleteOnDrop {
                slot: Some((
                    move |c: StreamCompletion| {
                        *cap.lock().unwrap() = Some(c);
                    },
                    comp,
                )),
                delivered,
                estimate: crate::token_estimate::StreamEstimate::new(Some(
                    crate::token_estimate::Estimator::new(
                        "relay-model",
                        crate::token_estimate::PromptInput::Chat(Box::new(req)),
                    ),
                )),
            };
            drop(guard);
        }
        let out = captured.lock().unwrap().take().expect("on_complete fired");
        out
    }

    /// AISIX-Cloud#1074: a stream that ended with no upstream usage
    /// fills prompt + completion from the estimator and flags the
    /// completion. Expected prompt: 3 per-message + "user" (1) +
    /// "Hello" (1) + 3 reply priming = 8 (o200k fallback encoding);
    /// completion: "Hello world" = 2.
    #[test]
    fn estimator_fills_missing_usage_at_drop() {
        let comp = StreamCompletion {
            est_output_text: "Hello world".into(),
            chunks_delivered: 0, // set by Drop, ignored on input
            ..Default::default()
        };
        let out = drop_and_capture_with_estimator(comp, 3);
        assert_eq!(out.prompt_tokens, 8);
        assert_eq!(out.completion_tokens, 2);
        assert_eq!(out.total_tokens, 10);
        assert!(out.usage_estimated);
    }

    /// AISIX-Cloud#1074 × #419: a zero-delivered disconnect still
    /// estimates the prompt (prompts are always billed) but must NOT
    /// bill estimated completion tokens for content that never
    /// crossed the wire.
    #[test]
    fn estimator_respects_zero_delivered_gate() {
        let comp = StreamCompletion {
            est_output_text: "Hello world".into(),
            ..Default::default()
        };
        let out = drop_and_capture_with_estimator(comp, 0);
        assert_eq!(out.prompt_tokens, 8);
        assert_eq!(
            out.completion_tokens, 0,
            "nothing delivered → nothing billed"
        );
        assert_eq!(out.total_tokens, 8);
        assert!(out.usage_estimated);
    }

    /// The captured prompt as the sinks read it: built from the parsed request
    /// the handler holds, not from the wire shape the caller sent.
    #[test]
    fn captured_chat_request_reports_its_blocks_and_omits_base64_media() {
        let payload = "QUJD".repeat(100);
        let uri = format!("data:image/png;base64,{payload}");
        let text = "t".repeat(1000);
        let req: aisix_gateway::ChatFormat = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {"url": uri}},
                ]},
                {"role": "assistant", "content": "x", "images": [
                    {"type": "image_url", "image_url": {"url": uri}, "index": 0},
                ]},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": uri}},
                ]},
            ],
        }))
        .unwrap();
        let prompt = crate::chat::captured_request_json(&req);
        assert!(!prompt.contains(&payload));
        assert_eq!(
            prompt.matches(&text).count(),
            1,
            "a block's text is not counted twice"
        );
        let captured = aisix_obs::CapturedContent::new(&prompt, "", 64 * 1024);
        assert!(!captured.prompt_truncated);
        let structured = aisix_obs::genai::structured_content(
            aisix_obs::genai::PromptWire::OpenAiChat,
            &captured.prompt,
            "",
            None,
            "",
        );
        let input: serde_json::Value =
            serde_json::from_str(&structured.input_messages.unwrap()).unwrap();
        let image = serde_json::json!({
            "type": "blob",
            "modality": "image",
            "mime_type": "image/png",
            "content": format!("[aisix: base64 data uri omitted, {} bytes]", uri.len()),
        });
        assert_eq!(
            input[0]["parts"],
            serde_json::json!([{"type": "text", "content": text}, image])
        );
        assert_eq!(
            input[1]["parts"],
            serde_json::json!([{"type": "text", "content": "x"}, image])
        );
        assert_eq!(input[2]["parts"], serde_json::json!([image]));
    }

    /// AISIX-Cloud#1074: upstream-reported usage wins — the armed
    /// estimator must not touch a stream that carried a real usage
    /// block, and the event stays unflagged.
    #[test]
    fn estimator_leaves_upstream_usage_untouched() {
        let comp = StreamCompletion {
            prompt_tokens: 17,
            completion_tokens: 23,
            total_tokens: 40,
            est_output_text: "Hello world".into(),
            ..Default::default()
        };
        let out = drop_and_capture_with_estimator(comp, 5);
        assert_eq!(out.prompt_tokens, 17);
        assert_eq!(out.completion_tokens, 23);
        assert_eq!(out.total_tokens, 40);
        assert!(!out.usage_estimated);
    }

    /// AISIX-Cloud#1074: the client-visible usage carries the same filled
    /// counters the usage record gets, per counter — a number the upstream
    /// reported stands, a zero is filled, and a total built beside that
    /// zero is recomputed from what the client is actually told.
    ///
    /// `Usage::from_stats` is asserted through `render_response` because
    /// the client reads the projection, not the struct: a filled
    /// `completion_tokens` beside an echoed stale `total_tokens` would
    /// hand the caller a total that does not add up.
    #[tokio::test]
    async fn non_streaming_usage_fill_reaches_the_client_projection() {
        let req = subcall_req("Hello");
        let mut resp = chat_response_for_estimation("Hello world", UsageStats::new(17, 0));
        // The upstream reported a total beside the zero completion count.
        resp.usage.total_tokens = 17;

        let crate::token_estimate::Filled {
            prompt_tokens: prompt,
            completion_tokens: completion,
            estimated,
            ..
        } = estimate_missing_chat_usage(
            &resp,
            "relay-model",
            || crate::token_estimate::PromptInput::Chat(Box::new(req.clone())),
            || None,
            None,
        )
        .await;
        assert!(estimated);
        assert_eq!(prompt, 17, "a reported counter stands");
        assert_eq!(completion, 2, "the zero is filled");

        apply_estimated_usage(&mut resp.usage, prompt, completion);
        let rendered = crate::render::render_response(0, resp, "m");
        assert_eq!(rendered.usage.prompt_tokens, 17);
        assert_eq!(rendered.usage.completion_tokens, 2);
        assert_eq!(
            rendered.usage.total_tokens, 19,
            "the total the client reads is prompt + completion"
        );
    }

    /// The mirror half: a response whose upstream reported both counters is
    /// left alone, so no estimate can displace real numbers.
    #[tokio::test]
    async fn non_streaming_usage_fill_leaves_reported_usage_alone() {
        let req = subcall_req("Hello");
        let mut resp = chat_response_for_estimation("Hello world", UsageStats::new(17, 23));
        resp.usage.total_tokens = 99;

        let crate::token_estimate::Filled {
            prompt_tokens: prompt,
            completion_tokens: completion,
            estimated,
            ..
        } = estimate_missing_chat_usage(
            &resp,
            "relay-model",
            || crate::token_estimate::PromptInput::Chat(Box::new(req.clone())),
            || None,
            None,
        )
        .await;
        assert!(!estimated);
        assert_eq!((prompt, completion), (17, 23));

        let rendered = crate::render::render_response(0, resp, "m");
        assert_eq!(rendered.usage.prompt_tokens, 17);
        assert_eq!(rendered.usage.completion_tokens, 23);
        assert_eq!(
            rendered.usage.total_tokens, 99,
            "a total the upstream reported is not second-guessed"
        );
    }

    /// An ensemble sub-call's row names which of its counts were estimated,
    /// so dropping its total can fold reasoning reported beside a completion.
    #[test]
    fn a_subcall_names_the_counts_its_estimate_filled() {
        let req = || subcall_req("Hello");
        let left_out = UsageStats {
            completion_tokens: 20,
            reasoning_tokens: 30,
            upstream_total_tokens: 50,
            reported: aisix_gateway::ReportedCounts {
                prompt: false,
                completion: true,
            },
            ..Default::default()
        };
        let effective = effective_subcall_usage(req, "relay-model", &left_out, "Hello world");
        assert!(effective.estimated);
        let counts = subcall_estimated_counts(&left_out, &effective.usage);
        assert!(counts.prompt && !counts.completion);

        let zero = UsageStats {
            reported: aisix_gateway::ReportedCounts::BOTH,
            ..left_out
        };
        let effective = effective_subcall_usage(req, "relay-model", &zero, "Hello world");
        assert!(!effective.estimated);
        assert_eq!(
            subcall_estimated_counts(&zero, &effective.usage),
            aisix_obs::EstimatedCounts::default()
        );

        // A completion left out beside reported reasoning is named as the
        // estimated count, so its row does not fold the reasoning in
        // (pinned on the emitted rows by `usage-estimated-total-e2e`).
        let completion_left_out = UsageStats {
            prompt_tokens: 10,
            completion_tokens: 0,
            reasoning_tokens: 3,
            upstream_total_tokens: 15,
            reported: aisix_gateway::ReportedCounts {
                prompt: true,
                completion: false,
            },
            ..Default::default()
        };
        let effective =
            effective_subcall_usage(req, "relay-model", &completion_left_out, "Hello world");
        assert!(effective.estimated);
        let counts = subcall_estimated_counts(&completion_left_out, &effective.usage);
        assert!(!counts.prompt && counts.completion);
    }

    /// A count the upstream reported as `0` is a count, not a gap: it is
    /// recorded and rendered as reported, with nothing estimated.
    #[tokio::test]
    async fn non_streaming_usage_keeps_a_reported_zero() {
        let req = subcall_req("Hello");
        let mut resp = chat_response_for_estimation(
            "Hello world",
            UsageStats {
                reported: aisix_gateway::ReportedCounts {
                    prompt: true,
                    completion: true,
                },
                ..UsageStats::new(0, 2)
            },
        );
        resp.usage.total_tokens = 2;

        let filled = estimate_missing_chat_usage(
            &resp,
            "relay-model",
            || crate::token_estimate::PromptInput::Chat(Box::new(req.clone())),
            || None,
            None,
        )
        .await;
        assert!(!filled.estimated);
        assert_eq!((filled.prompt_tokens, filled.completion_tokens), (0, 2));
    }

    /// The estimate must NOT reach the quota total or the cache entry —
    /// only the client body. `estimate_missing_chat_usage` therefore leaves
    /// the response untouched, and the upstream's own `total_tokens` is
    /// still what `cache_inclusive_total` sees. A provider that reports a
    /// bare total larger than the counters it broke out (overhead we
    /// cannot see) would otherwise be silently corrected downward — i.e.
    /// under-billed.
    #[tokio::test]
    async fn estimating_does_not_change_what_is_billed() {
        let req = subcall_req("Hello");
        // A degenerate upstream: a bare total, no breakdown at all.
        let resp = chat_response_for_estimation("Hello world", UsageStats::new(0, 0));
        let mut resp = resp;
        resp.usage.total_tokens = 42;

        let crate::token_estimate::Filled {
            prompt_tokens: prompt,
            completion_tokens: completion,
            estimated,
            ..
        } = estimate_missing_chat_usage(
            &resp,
            "relay-model",
            || crate::token_estimate::PromptInput::Chat(Box::new(req.clone())),
            || None,
            None,
        )
        .await;
        assert!(estimated);
        assert_eq!(
            (
                resp.usage.prompt_tokens,
                resp.usage.completion_tokens,
                resp.usage.total_tokens
            ),
            (0, 0, 42),
            "the response the cache stores is still the upstream's own",
        );
        assert_eq!(
            cache_inclusive_total(u64::from(resp.usage.total_tokens), prompt, completion, 0, 0),
            42,
            "the reported total still wins over the smaller estimate",
        );
    }

    fn chat_response_for_estimation(
        text: &str,
        usage: UsageStats,
    ) -> aisix_gateway::chat::ChatResponse {
        aisix_gateway::chat::ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "id".into(),
            model: "relay-model".into(),
            message: aisix_gateway::chat::ChatMessage {
                reasoning_blocks: Vec::new(),
                role: aisix_gateway::chat::Role::Assistant,
                content: Some(text.into()),
                content_blocks: None,
                name: None,
                tool_call_id: None,
                extra: serde_json::Map::new(),
            },
            finish_reason: aisix_gateway::chat::FinishReason::Stop,
            usage,
            service_tier: None,
        }
    }

    fn subcall_req(user: &str) -> aisix_gateway::chat::ChatFormat {
        aisix_gateway::chat::ChatFormat::new(
            "relay-model",
            vec![aisix_gateway::chat::ChatMessage {
                reasoning_blocks: Vec::new(),
                role: aisix_gateway::chat::Role::User,
                content: Some(user.into()),
                content_blocks: None,
                name: None,
                tool_call_id: None,
                extra: serde_json::Map::new(),
            }],
        )
    }

    /// #796: the shared ensemble sub-call estimator fills a fully-missing
    /// usage block — prompt from the sub-call's request (one user "Hello"
    /// = 8 in the o200k fallback), completion from its answer text
    /// ("Hello world" = 2) — and flags it.
    #[test]
    fn estimate_subcall_fills_missing_usage() {
        let usage = aisix_gateway::chat::UsageStats::default();
        let (prompt, completion, estimated) = estimate_subcall_tokens(
            || subcall_req("Hello"),
            "relay-model",
            &usage,
            "Hello world",
        );
        assert_eq!(prompt, 8);
        assert_eq!(completion, 2);
        assert!(estimated);
    }

    /// #796: a sub-call whose backend DID report usage is returned
    /// verbatim and unflagged — the answer text is ignored.
    #[test]
    fn estimate_subcall_preserves_reported_usage() {
        let usage = aisix_gateway::chat::UsageStats {
            prompt_tokens: 17,
            completion_tokens: 23,
            total_tokens: 40,
            ..Default::default()
        };
        let (prompt, completion, estimated) = estimate_subcall_tokens(
            || subcall_req("Hello"),
            "relay-model",
            &usage,
            "Hello world",
        );
        assert_eq!(prompt, 17);
        assert_eq!(completion, 23);
        assert!(!estimated);
    }

    /// #796: per-field or-semantics — a reported prompt is kept while a
    /// missing completion is estimated (and the record is flagged).
    #[test]
    fn estimate_subcall_fills_only_missing_side() {
        let usage = aisix_gateway::chat::UsageStats {
            prompt_tokens: 17,
            completion_tokens: 0,
            total_tokens: 17,
            ..Default::default()
        };
        let (prompt, completion, estimated) = estimate_subcall_tokens(
            || subcall_req("Hello"),
            "relay-model",
            &usage,
            "Hello world",
        );
        assert_eq!(prompt, 17, "reported prompt preserved");
        assert_eq!(completion, 2, "missing completion estimated");
        assert!(estimated);
    }

    #[test]
    fn effective_subcall_usage_is_cache_inclusive_and_preserves_overhead() {
        let reported = aisix_gateway::chat::UsageStats {
            prompt_tokens: 7,
            completion_tokens: 11,
            // Bedrock Converse reports a total that can exclude the two
            // separate cache counters.
            total_tokens: 18,
            cache_creation_tokens: 5,
            cache_read_tokens: 3,
            ..Default::default()
        };
        let effective =
            effective_subcall_usage(|| subcall_req("Hello"), "relay-model", &reported, "reply");
        assert_eq!(effective.usage.total_tokens, 26);
        assert!(!effective.estimated);

        let with_overhead = cache_inclusive_total(31, 7, 11, 5, 3);
        assert_eq!(with_overhead, 31, "provider-reported overhead is preserved");
    }

    #[test]
    fn no_chunks_delivered_zeroes_completion_tokens() {
        // Simulated state: upstream emitted a usage block populating
        // completion_tokens=5, but the consumer aborted before any
        // chunk crossed the wire (DeliveryCounter atomic stayed 0).
        // Drop must zero completion-side counters so the customer
        // isn't billed for tokens that never reached them.
        let comp = StreamCompletion {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
            reasoning_tokens: 2,
            cache_creation_tokens: 1,
            cache_read_tokens: 1,
            modality: aisix_gateway::ModalityTokens {
                prompt_audio_tokens: Some(4),
                completion_audio_tokens: Some(3),
                completion_image_tokens: Some(2),
                ..Default::default()
            },
            ..Default::default()
        };

        let out = drop_and_capture(comp, 0);
        assert_eq!(
            (
                out.modality.prompt_audio_tokens,
                out.modality.completion_audio_tokens,
                out.modality.completion_image_tokens,
            ),
            (Some(4), None, None)
        );

        assert_eq!(
            out.completion_tokens, 0,
            "completion_tokens must zero when delivered==0 (#419)"
        );
        assert_eq!(out.reasoning_tokens, 0, "reasoning_tokens must zero");
        assert_eq!(
            (out.cache_creation_tokens, out.cache_read_tokens),
            (1, 1),
            "the prompt's cache counts stay with the prompt"
        );
        assert_eq!(
            out.prompt_tokens, 10,
            "prompt_tokens preserved — prompt was processed regardless of delivery"
        );
        assert_eq!(
            out.total_tokens, 12,
            "total_tokens recomputed from the prompt side when completion-side zeroed"
        );
        assert_eq!(out.chunks_delivered, 0, "Drop must persist delivered count");
    }

    #[test]
    fn one_chunk_delivered_preserves_completion_tokens() {
        // At least one chunk reached the consumer (could be a
        // role-only chunk + abort, or full stream + clean exit).
        // Either way, the upstream usage block is the source of
        // truth — pass through unchanged.
        let comp = StreamCompletion {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
            reasoning_tokens: 2,
            ..Default::default()
        };

        let out = drop_and_capture(comp, 1);

        assert_eq!(
            out.completion_tokens, 5,
            "completion_tokens preserved when delivered>=1"
        );
        assert_eq!(out.reasoning_tokens, 2);
        assert_eq!(out.total_tokens, 15);
        assert_eq!(out.prompt_tokens, 10);
        assert_eq!(out.chunks_delivered, 1);
    }

    #[test]
    fn no_chunks_no_prompt_zero_total() {
        // Edge: connection dropped so early the upstream didn't even
        // confirm prompt_tokens. Drop produces a clean zeroed
        // completion-side AND prompt_tokens=0.
        let comp = StreamCompletion::default(); // all zeros

        let out = drop_and_capture(comp, 0);

        assert_eq!(out.completion_tokens, 0);
        assert_eq!(out.prompt_tokens, 0);
        assert_eq!(out.total_tokens, 0);
        assert_eq!(out.chunks_delivered, 0);
    }

    #[test]
    fn many_chunks_delivered_preserves_full_state() {
        // Normal stream completion: dozens of chunks pulled, full
        // upstream usage block received, Drop fires on natural exit
        // of the async_stream body. All fields pass through.
        let comp = StreamCompletion {
            prompt_tokens: 100,
            completion_tokens: 250,
            total_tokens: 350,
            cached_prompt_tokens: 30,
            reasoning_tokens: 50,
            ..Default::default()
        };

        let out = drop_and_capture(comp, 42);

        assert_eq!(out.prompt_tokens, 100);
        assert_eq!(out.completion_tokens, 250);
        assert_eq!(out.total_tokens, 350);
        assert_eq!(out.cached_prompt_tokens, 30);
        assert_eq!(out.reasoning_tokens, 50);
        assert_eq!(out.chunks_delivered, 42);
    }
}

#[cfg(test)]
mod delivery_counter_tests {
    //! Integration-style test for the `DeliveryCounter` wrapper +
    //! `CompleteOnDrop` collaboration (audit follow-up to the
    //! original #419 fix). The audit's HIGH-1 finding showed that
    //! the original post-yield approach under-counted by 1 on
    //! every abort path. This test would have caught that.
    //!
    //! Builds a real `Stream` via async_stream::stream!, pulls N
    //! items via `.next().await`, drops the stream, asserts the
    //! `chunks_delivered` value the on_complete callback received
    //! matches N exactly.
    use super::{AtomicU32, CompleteOnDrop, DeliveryCounter, StreamCompletion};
    use futures::Stream;
    use futures::StreamExt;
    use std::sync::{Arc, Mutex};

    /// Build a minimal stream that mirrors `build_sse_stream`'s
    /// shape: an async_stream yielding N units, wrapped in
    /// CompleteOnDrop + DeliveryCounter. The on_complete callback
    /// stores the received StreamCompletion in `captured`.
    fn build_test_stream(
        items: u32,
        captured: Arc<Mutex<Option<StreamCompletion>>>,
    ) -> impl Stream<Item = u32> {
        let delivered = Arc::new(AtomicU32::new(0));
        let delivered_for_drop = Arc::clone(&delivered);
        let inner = async_stream::stream! {
            let mut guard = CompleteOnDrop {
                slot: Some((
                    move |c: StreamCompletion| {
                        *captured.lock().unwrap() = Some(c);
                    },
                    StreamCompletion {
                        prompt_tokens: 10,
                        completion_tokens: 5,
                        total_tokens: 15,
                        ..Default::default()
                    },
                )),
                delivered: delivered_for_drop,
                estimate: Default::default(),
            };
            // Silence unused-field warning on the test side; guard
            // is held by the body for its full lifetime.
            let _ = &mut guard;
            for i in 0..items {
                yield i;
            }
        };
        DeliveryCounter {
            inner: Box::pin(inner),
            delivered,
        }
    }

    // NOTE: there is no "zero polls" test case here — `async_stream`
    // only runs its body on the first poll, so creating a stream
    // without ever polling means the inner guard is never even
    // constructed, and on_complete cannot fire. That's not the
    // production failure mode (#419) anyway: axum's Sse driver always
    // polls at least once. The zero-delivered case is covered
    // synthetically in `complete_on_drop_tests` where the Drop logic
    // is exercised directly.

    #[tokio::test]
    async fn pulling_one_chunk_then_drop_yields_one_delivered() {
        // This is the canary case the audit flagged: under the old
        // post-yield approach, this would have come back as 0
        // (off-by-one). With DeliveryCounter at poll_next, the count
        // is 1 — gate skipped, completion_tokens preserved.
        let captured = Arc::new(Mutex::new(None));
        {
            let stream = build_test_stream(5, captured.clone());
            futures::pin_mut!(stream);
            let v = stream.next().await;
            assert_eq!(v, Some(0));
            // Consumer aborts here. Drop fires.
        }
        let out = captured.lock().unwrap().take().expect("on_complete fired");
        assert_eq!(
            out.chunks_delivered, 1,
            "delivery counter must reflect the 1 pull"
        );
        assert_eq!(
            out.completion_tokens, 5,
            "completion_tokens preserved when delivered>=1"
        );
    }

    #[tokio::test]
    async fn pulling_three_then_drop_yields_three_delivered() {
        let captured = Arc::new(Mutex::new(None));
        {
            let stream = build_test_stream(5, captured.clone());
            futures::pin_mut!(stream);
            assert_eq!(stream.next().await, Some(0));
            assert_eq!(stream.next().await, Some(1));
            assert_eq!(stream.next().await, Some(2));
            // 3 pulls; abort.
        }
        let out = captured.lock().unwrap().take().expect("on_complete fired");
        assert_eq!(out.chunks_delivered, 3);
    }

    #[tokio::test]
    async fn pulling_full_stream_yields_count_equal_to_items() {
        let captured = Arc::new(Mutex::new(None));
        {
            let stream = build_test_stream(4, captured.clone());
            futures::pin_mut!(stream);
            let collected: Vec<u32> = stream.by_ref().collect().await;
            assert_eq!(collected, vec![0, 1, 2, 3]);
            // Stream is exhausted; consumer drops naturally.
        }
        let out = captured.lock().unwrap().take().expect("on_complete fired");
        assert_eq!(
            out.chunks_delivered, 4,
            "exact match — DeliveryCounter fires on every Ready(Some)"
        );
    }
}

#[cfg(test)]
mod refusal_capture_tests {
    use super::*;
    use aisix_guardrails::{GuardrailChain, GuardrailVerdict, StreamOutputPolicy};
    use async_trait::async_trait;
    use futures::StreamExt;

    /// Blocks any window that reads "bomb".
    struct Bomb;

    #[async_trait]
    impl aisix_guardrails::Guardrail for Bomb {
        fn name(&self) -> &'static str {
            "bomb"
        }
        fn stream_output_policy(&self) -> StreamOutputPolicy {
            StreamOutputPolicy::Window {
                size_chars: 8,
                overlap_chars: 2,
                max_buffer_bytes: 1 << 20,
                on_exceeded_fail_open: false,
                hold_tail: false,
            }
        }
        async fn check_output(&self, resp: &aisix_gateway::ChatResponse) -> GuardrailVerdict {
            if resp.guardrail_output_text().contains("bomb") {
                GuardrailVerdict::block("bomb")
            } else {
                GuardrailVerdict::Allow
            }
        }
    }

    fn pii() -> Arc<dyn aisix_guardrails::Guardrail> {
        Arc::new(
            aisix_guardrails::PiiGuardrail::new(
                vec![
                    aisix_guardrails::builtin_rule("email", aisix_guardrails::PiiAction::Mask)
                        .unwrap(),
                ],
                aisix_core::models::GuardrailHookPoint::Output,
                1 << 20,
                false,
            )
            .with_stream_window(8, 2),
        )
    }

    fn chunk(text: &str) -> Result<aisix_gateway::ChatChunk, BridgeError> {
        Ok(aisix_gateway::ChatChunk {
            provider_fields: Default::default(),
            id: "chatcmpl-x".to_owned(),
            model: "m".to_owned(),
            choice_index: 0,
            delta: serde_json::from_value(serde_json::json!({ "content": text })).unwrap(),
            finish_reason: None,
            logprobs: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        })
    }

    /// The content capture of a stream refused on "bomb", read up to the
    /// refusal frame and then closed there (as a client closing on the frame
    /// does) or read to its end.
    async fn capture(close_at_refusal: bool) -> String {
        let chain = Arc::new(GuardrailChain::new(vec![Arc::new(Bomb), pii()]));
        let upstream: aisix_gateway::ChatChunkStream = futures::stream::iter(vec![
            chunk("hello "),
            chunk("world "),
            chunk("ka"),
            chunk("bomb jo@example.com!"),
            chunk(" never sent"),
        ])
        .chain(futures::stream::pending())
        .boxed();
        let captured = Arc::new(std::sync::Mutex::new(None::<String>));
        let slot = Arc::clone(&captured);
        let sse = build_sse_stream(
            gemini::Wire::OpenAi,
            ChatEvent::from_chunks(upstream),
            0,
            Some(StreamGuardrailContext {
                chain: chain.clone(),
                capture_chain: Some(chain),
                model_name: "m".to_owned(),
            }),
            Instant::now(),
            Instant::now(),
            "m".to_owned(),
            Some(1 << 16),
            false,
            None,
            None,
            crate::stream_tail::StreamTail::new(&Default::default(), ()),
            move |c: StreamCompletion| *slot.lock().unwrap() = Some(c.response_text.clone()),
        );
        let mut sse = Box::pin(sse);
        let refused = async {
            loop {
                let ev = sse.next().await.expect("the stream ended before refusing");
                if format!("{:?}", ev.unwrap()).contains("content_filter") {
                    break;
                }
            }
            if !close_at_refusal {
                while sse.next().await.is_some() {}
            }
        };
        tokio::time::timeout(std::time::Duration::from_secs(5), refused)
            .await
            .expect("no refusal frame, or no end after it");
        drop(sse);
        let text = captured.lock().unwrap().clone();
        text.expect("no completion")
    }

    #[tokio::test]
    async fn the_text_a_refusal_withheld_is_not_captured() {
        for close_at_refusal in [true, false] {
            let text = capture(close_at_refusal).await;
            assert!(text.starts_with("hello"), "{close_at_refusal}: {text:?}");
            assert!(
                !text.contains("bomb") && !text.contains("jo@") && !text.contains("REDACTED"),
                "{close_at_refusal}: {text:?}"
            );
        }
    }
}

#[cfg(test)]
mod estimation_output_text_tests {
    use super::*;

    #[test]
    fn counts_custom_tool_call_name_and_input() {
        let mut message = aisix_gateway::ChatMessage::assistant(String::new());
        message.extra.insert(
            "tool_calls".into(),
            serde_json::json!([
                {"id": "call_1", "type": "function",
                 "function": {"name": "lookup", "arguments": "{\"q\":1}"}},
                {"id": "call_2", "type": "custom",
                 "custom": {"name": "apply_patch", "input": "*** Begin Patch"}}
            ]),
        );
        let resp = aisix_gateway::ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: String::new(),
            model: String::new(),
            message,
            finish_reason: aisix_gateway::FinishReason::ToolCalls,
            usage: aisix_gateway::UsageStats::new(0, 0),
            service_tier: None,
        };
        assert_eq!(
            estimation_output_text(&resp),
            "lookup{\"q\":1}apply_patch*** Begin Patch"
        );
    }
}
