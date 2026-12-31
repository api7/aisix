//! `POST /v1/responses` — OpenAI Responses API pass-through.
//!
//! The Responses API is an OpenAI-specific endpoint that lets callers
//! interact with the stateful responses surface (`gpt-4o` + tools). The
//! gateway proxies it transparently:
//!
//! 1. Authenticate and authorise the API key + model.
//! 2. Validate the model is an OpenAI provider.
//! 3. Rewrite the `model` field to the upstream model name.
//! 4. Relay the reply — streaming SSE and non-streaming JSON both work.
//!    The body is the upstream's own, byte for byte, except the
//!    caller-facing `model` name (see [`crate::model_echo`]).
//!
//! Only OpenAI models support this endpoint. Non-OpenAI models receive a
//! 400 with an explanatory message.

use aisix_core::ApiSurface;
use aisix_gateway::{ChatFormat, ChatMessage, Role};
use aisix_obs::{
    content_capture_cap, AccessLog, CapturedContent, LatencyLabels, UsageEvent, UsageLabels,
};
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;
use serde_json::Value;
use std::borrow::Cow;
use std::sync::Arc;
use std::time::{Duration, Instant};
use uuid::Uuid;

use crate::answer_finish::AnswerFinish;
use crate::attempt::{
    attempt_error_from_proxy, attempt_reached_upstream, ms_since, AttemptInfo, AttemptRecord,
    RoutingTelemetry,
};
use crate::auth::AuthenticatedKey;
use crate::chat::sanitize_tag;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::guardrail_stream::{synth_chat_response, EosOutputScan};
use crate::json::{Json, Unread};
use crate::request_body::{self, RequestBody, Unparsed};
use crate::sse_window::ToolPiece;
use crate::state::ProxyState;
use crate::stream_tail::StreamTail;
use crate::usage_attr::{total_tokens_with_cache, ResolvedPk};

/// Per-request payload from a successful dispatch — carries the
/// response + provider label + the bits of usage data needed for
/// UsageEvent emission (#404). On the verbatim streaming path the
/// emission is owned by the response stream's Drop guard (#808), so
/// `usage = None` here and `usage_handled_by_stream = true` tells the
/// handler not to double-emit.
struct ResponseDispatchSuccess {
    response: Response,
    provider: String,
    /// Set on the non-streaming 2xx path and the buffered output-guardrail
    /// path (both parse the full body here). `None` on the verbatim
    /// streaming path, where the stream's Drop guard emits the UsageEvent
    /// from the terminal SSE event instead (#808).
    usage: Option<ResponseUsage>,
    /// UUID of the resolved Model row — needed for UsageEvent
    /// `model_id` field. Always present on success.
    model_id: String,
    /// UUID of the resolved ProviderKey for the winning target — feeds the
    /// per-PK telemetry attribution tags (provider_kind / branded_provider /
    /// pk_label / …) on the emitted UsageEvent (AISIX-Cloud#867). Empty when
    /// the target carried no provider_key_id.
    provider_key_id: String,
    /// The provider-side model name the winning attempt actually called,
    /// for the `upstream_model` metric label (AISIX-Cloud#1234). Same value
    /// chat + messages report, so a query can group all three endpoints by
    /// the model the provider was billed for rather than the alias.
    upstream_model: String,
    /// Per-attempt routing telemetry (#655): the failed attempts that
    /// preceded the winner plus the winning attempt itself.
    routing: RoutingTelemetry,
    /// #543: set when an OUTPUT guardrail blocked this response. The
    /// upstream already billed, so this is returned as a "success" carrying
    /// the billed `usage` + a 422 body, and the emitted UsageEvent is marked
    /// `guardrail_blocked` so the dashboard's Blocked tab + budget ledger see
    /// it (silently zeroing the tokens would underreport spend the operator
    /// paid the provider for).
    guardrail_blocked: bool,
    /// The refusal's own text, from [`crate::attempt::gateway_error_message`],
    /// so the usage event names the block the way an input refusal does.
    /// Empty when nothing was blocked.
    guardrail_block_message: String,
    /// `true` on the verbatim streaming path: the response stream's Drop
    /// guard owns the UsageEvent emit (parsed from the terminal SSE event),
    /// so the top-level handler must NOT emit the winner event again (#808).
    usage_handled_by_stream: bool,
    /// Captured request/response content for content-capturing exporters
    /// (AISIX-Cloud#947). `Some` only when an enabled exporter opted into
    /// `content_mode = full`; threaded to `fan_out` via the handler's emit,
    /// never to the CP sink. `None` on the streaming paths, whose
    /// end-of-stream emit owns the capture.
    captured_content: Option<CapturedContent>,
    /// Per-detector PII mask counts applied to the response body (#932),
    /// non-streaming + buffered paths. Merged with the input-side counts by
    /// the handler before the terminal emit. Empty on the live streaming
    /// paths — their end-of-stream closures own the output-side counts.
    output_redactions: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations on the response side
    /// (AISIX-Cloud#562), same lifecycle as `output_redactions`.
    output_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
}

impl ResponseDispatchSuccess {
    fn telemetry_outcome(&self) -> (u16, Option<&crate::attempt::StreamFailure>) {
        let failure = self
            .usage
            .as_ref()
            .and_then(|usage| usage.failure.as_ref())
            .filter(|_| !self.guardrail_blocked);
        let status =
            failure.map_or_else(|| self.response.status().as_u16(), |failure| failure.status);
        (status, failure)
    }
}

/// Dispatch error carrying the per-attempt telemetry accumulated before
/// the request ultimately failed (#655). Mirrors `chat::DispatchFailure`.
struct ResponsesDispatchError {
    err: ProxyError,
    routing: RoutingTelemetry,
}

impl From<ProxyError> for ResponsesDispatchError {
    /// Pre-attempt `?` failures (model-not-found, auth, budget) carry no
    /// recorded attempts.
    fn from(err: ProxyError) -> Self {
        Self {
            err,
            routing: RoutingTelemetry::default(),
        }
    }
}

/// Subset of the OpenAI Responses-API `usage` block the gateway
/// surfaces for telemetry (plus the two Anthropic cache counters carried
/// only on the #825 cross-provider bridge path). Other fields (`total_tokens`,
/// `output_tokens_details.audio_tokens`, etc.) are intentionally
/// dropped here — cp-api's `dpmgr_usage_events` table records only
/// the ones below.
#[derive(Default, Clone)]
struct ResponseUsage {
    /// `true` once the upstream stream reached EOF and nothing of it is held
    /// back, i.e. the response was delivered in full. Stays `false` when the consumer went away first,
    /// which is what the telemetry closure turns into `499`.
    ///
    /// Without a hold, set at upstream EOF rather than after the end-of-stream
    /// guardrail scan: SDK clients routinely close right after the terminal frame and
    /// drop this generator at that await, and such a request was delivered
    /// in full — marking it later would report it as abandoned.
    reached_end: bool,
    prompt_tokens: u32,
    completion_tokens: u32,
    /// Which of the two counts above the upstream reported.
    usage_reported: aisix_gateway::ReportedCounts,
    /// True when any token counter was filled by the local estimator
    /// because the upstream reported no usage (AISIX-Cloud#1074).
    usage_estimated: bool,
    estimated_counts: aisix_obs::EstimatedCounts,
    /// o1/o3/GPT-5 class models surface reasoning tokens as a
    /// subset of `completion_tokens` via
    /// `usage.output_tokens_details.reasoning_tokens`. Zero for
    /// models that don't expose this.
    reasoning_tokens: u32,
    /// OpenAI prompt-cache hit count, subset of `prompt_tokens`,
    /// surfaced via `usage.input_tokens_details.cached_tokens`.
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    modality: aisix_gateway::ModalityTokens,
    cache_creation_ttl: aisix_gateway::CacheCreationTtl,
    /// Anthropic `cache_creation_input_tokens` (cache write). Always 0 on
    /// the verbatim OpenAI path; carried for the cross-provider bridge
    /// path (#825) so an Anthropic-backed /v1/responses call bills cache
    /// writes the same way /v1/messages does.
    cache_creation_tokens: u32,
    /// Anthropic `cache_read_input_tokens` (cache read). Always 0 on the
    /// verbatim OpenAI path (OpenAI surfaces cache hits via
    /// `cached_prompt_tokens` instead).
    cache_read_tokens: u32,
    /// The upstream's own `usage.total_tokens` (0 = not reported); see
    /// `UsageStats::upstream_total_tokens`.
    upstream_total_tokens: u32,
    /// See `UsageStats::reasoning_folded_into_completion`. Always 0 on the
    /// verbatim path.
    reasoning_folded_into_completion: u32,
    /// Attempt-scoped time to the upstream's first streamed frame, whatever
    /// its type (`response.created` included) — see
    /// `UsageEvent::upstream_ttft_ms`. 0 on the non-streaming paths. Before
    /// this existed `/v1/responses` reported no TTFT at all, so codex-class
    /// clients showed blank.
    upstream_ttft_ms: u32,
    /// Request-scoped time until the caller got its first response bytes.
    /// 0 until the stream forwards something (or the handler stamps it on
    /// the non-streaming paths).
    downstream_latency_ms: u32,
    /// Responses-API response object `id` (`resp_…`), or the bridged
    /// upstream's own id on the #825 cross-provider path. Empty when the
    /// upstream returned no id (AISIX-Cloud#1289).
    provider_request_id: String,
    /// The model the upstream reported answering with.
    provider_model_version: String,
    /// The tier the upstream reported serving on: the Response object's
    /// `service_tier`, or the bridged upstream's on the #825 path.
    service_tier: Option<String>,
    /// The upstream failure that ended a stream after its `200` went out.
    /// `None` on the non-streaming paths, whose failures never get this far.
    failure: Option<crate::attempt::StreamFailure>,
}

pub async fn responses(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    // Result-wrapped so an extractor-layer 413 maps to the OpenAI
    // envelope — see completions.rs.
    body: Result<Unread<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let started = crate::attribution::request_started();
    let body = body.and_then(|body| {
        RequestBody::read(body, request_body::RESPONSES_CONTENT, |bytes| {
            request_body::may_forward(&state, &auth, ApiSurface::Responses, bytes)
        })
    });
    let mut body = match body {
        Ok(body) => body,
        // Answer through `reject` — see completions.rs.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/responses",
                &client.request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::OpenAi,
                crate::error::proxy_error_from_json_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };
    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();
    // Before anything reads the body: no gateway context tag or sealed id
    // may reach a guardrail, a log, or an upstream.
    let (affinity, opened) = if body.found().gateway_state {
        crate::responses_affinity::ContextAffinity::open_request(
            body.value_mut(),
            &crate::job_ids::IdOpener::new(&state, &snapshot, &auth),
        )
    } else {
        (Default::default(), Ok(()))
    };
    let request_id = client.request_id.clone();
    crate::span_facts::note_request(
        &client,
        body.is_object()
            .then(|| aisix_obs::GenAiRequestParams::from_openai_responses(&body)),
    );
    if let Some(trace) = &client.trace {
        if declares_additional_tools(&body) {
            trace.note_declares_additional_tools();
        }
    }
    let api_key_id = auth.entry.id.clone();

    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    // Read once here rather than off `body` at each terminal emit: dispatch
    // never rewrites the field, and the failure paths must label the request
    // with what the caller asked for.
    let stream_requested = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // Filled by `dispatch` with per-detector PII mask counts (#932); attached
    // to the terminal usage event on both the success and failure paths.
    let mut redaction_counts = crate::redact::RedactionCounts::new();
    // Filled by `dispatch` with monitor-mode guardrail observations
    // (AISIX-Cloud#562), same lifecycle as `redaction_counts`.
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    // Filled by `dispatch` at chain resolution with the request's
    // ENFORCE-mode audit handle (AISIX-Cloud#1330 / #1024), same lifecycle
    // again — read back by whichever emit below is the terminal one.
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    match dispatch(
        &state,
        &snapshot,
        &auth,
        &mut body,
        &affinity,
        opened,
        &request_id,
        started,
        &client,
        &mut redaction_counts,
        &mut monitor_hits,
        &mut audit,
    )
    .await
    {
        Ok(success) => {
            // #932: fold the non-streaming response-side mask counts into
            // the per-request total before the terminal emit below.
            crate::redact::merge_counts(&mut redaction_counts, success.output_redactions.clone());
            monitor_hits.extend(success.output_monitor_hits.clone());
            let elapsed = started.elapsed();
            // A failed response object or held-back failure event goes out
            // as a 200. The usage event, access log and metrics record the
            // upstream failure. A guardrail refusal keeps its own status.
            let (terminal_status, failure) = success.telemetry_outcome();
            let terminal_error_source = failure.map_or_else(
                || {
                    crate::attempt::answered_error_source(
                        success.guardrail_blocked,
                        &success.routing,
                    )
                },
                |failure| crate::attempt::error_source_of_class(failure.error_class),
            );
            // ONE ProviderKey lookup for both the metric emit and the
            // winner's usage event below (#941).
            let pk = ResolvedPk::resolve(&snapshot, &success.provider_key_id)
                .for_attempt(&success.model_id);
            let request_upstream = crate::request_metrics::Upstream {
                provider: &success.provider,
                model: &model_name,
                upstream_model: &success.upstream_model,
                pk: pk.labels(),
                stream: stream_requested,
                is_fallback: success.routing.fallback_count() > 0,
            };
            // See the note in `messages.rs`: the flag alone is not "the
            // response is a stream".
            if stream_requested && success.usage_handled_by_stream {
                // A streamed response has no outcome yet: the head exists, nothing
                // has been delivered, and whether the caller reads it to the end
                // or walks away is minutes from being known. Park the line and
                // let whichever terminal emitter ends the request write it, with
                // that emitter's status, tokens and message (AISIX-Cloud#1571).
                crate::attribution::defer_access_log(
                    crate::attribution::PendingAccessLog::new(
                        "POST",
                        "/v1/responses",
                        &request_id,
                        &api_key_id,
                        started,
                    )
                    .with_model(&success.provider, &model_name)
                    .with_routing(&success.routing),
                    crate::request_metrics::PendingRequestMetrics::at_stream_end(
                        &state,
                        "/v1/responses",
                        crate::request_metrics::Caller::new(&auth),
                        request_upstream,
                        started,
                    ),
                );
            } else {
                emit_access_log(
                    &model_name,
                    &success.provider,
                    &api_key_id,
                    terminal_status,
                    elapsed,
                    &request_id,
                    success
                        .usage
                        .as_ref()
                        .map(|u| u.provider_request_id.as_str()),
                    &success.routing,
                    None,
                );
                crate::request_metrics::record(
                    &state,
                    "/v1/responses",
                    crate::request_metrics::Caller::new(&auth),
                    request_upstream,
                    terminal_status,
                    terminal_error_source,
                    elapsed,
                );
            }
            // Per #655: one zero-token UsageEvent per failed attempt that
            // preceded the winner (non-streaming failover).
            emit_failed_attempts(
                &state,
                &snapshot,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &success.routing,
                // The winner's event carries the terminal spans.
                /* terminal_last */
                false,
                // These are the attempts a WINNER superseded — the request
                // was served, so no guardrail refused it.
                /* guardrail_blocked */
                false,
                &audit,
            );
            // Issue #404: emit UsageEvent so cp-api's budget ledger
            // and customer-facing /logs analytics see /v1/responses
            // spend. Pre-#404 the responses handler dropped the event
            // entirely — every o1/o3/GPT-5 traffic via Responses API
            // was invisible to budget enforcement and billing
            // reconciliation.
            //
            // #808: the verbatim streaming path can't extract usage
            // synchronously here (the SSE bytes are consumed by the client
            // after this handler returns), so its UsageEvent is emitted from
            // the response stream's Drop guard, which parses the terminal
            // `response.completed` event. `usage_handled_by_stream` guards
            // against a double-emit; `usage` is `None` on that path.
            if !success.usage_handled_by_stream {
                if let Some(mut usage) = success.usage {
                    // Non-streaming: the caller waited for the complete
                    // response, which is exactly the request clock. Streamed
                    // responses stamp this from inside the stream and never
                    // reach this branch (`usage` is None there).
                    usage.downstream_latency_ms = crate::attempt::measured_ms(elapsed);
                    // Winning-attempt classification (#655). Direct models
                    // have no recorded attempt → AttemptInfo defaults.
                    let winner = success.routing.winner();
                    let mut attempt = winner.map(AttemptInfo::from_record).unwrap_or_default();
                    if let Some(failure) = usage
                        .failure
                        .as_ref()
                        .filter(|_| !success.guardrail_blocked)
                    {
                        failure.apply_to(&mut attempt);
                    }
                    // An output guardrail's refusal names itself like an
                    // input refusal does.
                    if success.guardrail_blocked {
                        attempt.error_class = crate::attempt::GUARDRAIL_BLOCK_CLASS.to_string();
                        attempt.error_message = success.guardrail_block_message.clone();
                    }
                    // `latency_ms` is scoped to the winning attempt — the
                    // failed ones before it emitted their own events, so
                    // `elapsed` would double-count them. Access log keeps the
                    // request-level total.
                    let winner_latency = winner
                        .map(|w| Duration::from_millis(u64::from(w.latency_ms)))
                        .unwrap_or(elapsed);
                    emit_usage_event(
                        &state,
                        &snapshot,
                        &pk,
                        &request_id,
                        &success.model_id,
                        &model_name,
                        &model_name,
                        crate::request_metrics::Caller::new(&auth),
                        &success.provider,
                        &success.upstream_model,
                        terminal_status,
                        winner_latency,
                        &usage,
                        &client,
                        attempt,
                        success.guardrail_blocked,
                        redaction_counts.clone(),
                        monitor_hits.clone(),
                        success.captured_content.as_ref(),
                        /* terminal */ true,
                        /* dispatched */ true,
                        &audit,
                    );
                }
            }
            success.response
        }
        Err(ResponsesDispatchError { err, routing }) => {
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            emit_access_log(
                &model_name,
                last_target.provider(),
                &api_key_id,
                status,
                elapsed,
                &request_id,
                None,
                &routing,
                Some(&err),
            );
            let metric_model = crate::usage_attr::metric_model_label(&snapshot, &model_name);
            // The failed request counts on the detailed families too, so a
            // success rate over /v1/responses has the failures in its
            // denominator.
            // AISIX-Cloud#1325: name the target the request died on. This
            // branch used to emit `Upstream::default()`, so a 502 from a
            // real provider landed on `provider="unknown"` while the same
            // key's successes landed on the real one.
            crate::request_metrics::record(
                &state,
                "/v1/responses",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(
                    metric_model.as_ref(),
                    stream_requested,
                    routing.fallback_count() > 0,
                ),
                status,
                crate::attempt::error_source(&err),
                elapsed,
            );
            // AISIX-Cloud#1428: a guardrail refusal IS this failure, so the
            // terminal event must say so — it is what the dashboard's
            // "Guardrail blocks" view filters on. Every other 4xx/5xx class
            // leaves the flag alone.
            let guardrail_blocked = err.is_guardrail_block();
            // Every failure row of this request reports the (post-mask)
            // request body and, without an upstream answer, this error body
            // (AISIX-Cloud#1013, #1921).
            crate::usage_attr::note_failure_request(&snapshot, || captured_request(body.value()));
            crate::usage_attr::note_client_error(&snapshot, &err);
            // Per #655: emit one zero-token UsageEvent per FAILED attempt so
            // the dashboard's Logs tab surfaces each failed upstream try.
            emit_failed_attempts(
                &state,
                &snapshot,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &routing,
                // All-failed: the last failed attempt is the terminal
                // emission; the pre-dispatch branch below covers empty.
                /* terminal_last */
                !routing.attempts.is_empty(),
                guardrail_blocked,
                &audit,
            );
            // Pre-dispatch failure (model-not-found, auth, budget) records no
            // attempts — emit a single terminal event carrying the failure
            // class. `model_id` is the addressed model's own id when it is a
            // direct model, empty for a group (no target was selected) or a
            // name that never resolved. When attempts were recorded, each
            // was already emitted.
            if routing.attempts.is_empty() {
                emit_zero_token_event(
                    &state,
                    &snapshot,
                    &request_id,
                    &crate::attribution::unattempted_model_id(&model_name),
                    &model_name,
                    &api_key_id,
                    // Pre-dispatch failure resolved no provider key → wire NULL.
                    "",
                    status,
                    elapsed,
                    &client,
                    AttemptInfo {
                        kind: "initial".to_string(),
                        error_class: crate::attempt::error_class(&err).to_string(),
                        error_message: crate::attempt::gateway_error_message(&err),
                        ..Default::default()
                    },
                    guardrail_blocked,
                    // Input masking may have fired before the failure.
                    redaction_counts.clone(),
                    monitor_hits.clone(),
                    None,
                    /* terminal */ true,
                    // Pre-dispatch failure: no upstream contacted.
                    /* dispatched */
                    false,
                    &audit,
                );
            }
            err.into_response()
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    // `&mut` so mask-action PII guardrails (#932) can rewrite the request
    // text in place before it reaches the upstream.
    body: &mut RequestBody,
    // The context tags `responses` removed from `body`.
    affinity: &crate::responses_affinity::ContextAffinity,
    // Whether the caller may use the stored objects `body` names.
    opened: Result<(), ProxyError>,
    request_id: &str,
    // Request-scoped clock + downstream client attribution, threaded so the
    // streaming path's Drop guard can stamp latency + client IP/UA on the
    // end-of-stream UsageEvent it emits (#808).
    started: Instant,
    client: &ClientContext,
    // Out-param: per-detector PII mask counts (#932). Input-side counts land
    // here as soon as the request is rewritten; the non-streaming output side
    // arrives via `ResponseDispatchSuccess::output_redactions`; streaming
    // output counts travel via the stream completion instead.
    redactions_out: &mut crate::redact::RedactionCounts,
    // Out-param: monitor-mode guardrail observations (AISIX-Cloud#562),
    // same lifecycle as `redactions_out`.
    monitor_hits_out: &mut Vec<aisix_core::GuardrailMonitorHit>,
    // Out-param: the request's ENFORCE-mode audit handle, cloned off the
    // resolved chain (AISIX-Cloud#1330). Handed back rather than read here
    // because the terminal event is built by the caller — and, on the
    // streaming paths, from a closure that runs after both frames are gone.
    audit_out: &mut crate::usage_attr::GuardrailAudit,
) -> Result<ResponseDispatchSuccess, ResponsesDispatchError> {
    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ProxyError::InvalidRequest("`model` field missing".into()))?
        .to_string();

    let model_entry = crate::model_resolve::resolve_model(snapshot, &model_name)
        .ok_or_else(|| ProxyError::ModelNotFound(model_name.clone()))?;

    if !auth.key().can_access(snapshot, &model_name) {
        return Err(ProxyError::ModelForbidden(model_name.clone()).into());
    }

    // Client-IP allowlist gate (#557): reject before guardrails / upstream.
    crate::dispatch::check_ip_access(&model_entry.value, &client.source_ip)?;
    crate::dispatch::refuse_ensemble(&model_entry.value)?;
    let semantic_routes =
        crate::semantic::authorize_routes(snapshot, &model_entry.value, &model_name, auth.key())?;
    opened?;

    // #719: /v1/responses must run input guardrails like /v1/chat/completions
    // and /v1/messages. Before this, user input reached the upstream without
    // any configured content/DLP check, so a content block enforced on the
    // chat surface was bypassable simply by calling /v1/responses (the same
    // violent input that 422s on chat returned 200 with the content echoed
    // here). Translate the Responses-API body into the internal ChatFormat
    // and run the resolved input guardrail chain; a Block short-circuits
    // before dispatch. (Input Bypass is not applied to the outgoing
    // Responses body — only Block is enforced, matching /v1/messages.)
    //
    // #542: run this BEFORE the rate-limit reservation so a content-policy
    // block doesn't burn an RPM slot (matching /v1/chat/completions).
    let guardrail_ctx = aisix_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_entry.id,
        model_tags: Some(&model_entry.value.tags),
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    // Arc so the chain can be cloned into the cross-provider streaming
    // response body (which outlives this handler) for end-of-stream output
    // guardrails (#825), mirroring /v1/messages.
    let resolved_chain = Arc::new(state.resolve_output_guardrails(&guardrail_ctx));
    let headroom = (body.get("background") != Some(&Value::Bool(true)))
        .then(|| crate::headroom::policy(&resolved_chain, client))
        .flatten();
    *audit_out = resolved_chain.audit_log();
    if aisix_guardrails::Guardrail::runs_on_input(resolved_chain.as_ref()) {
        let body = body.value_mut();
        let verdict = crate::redact::Screening {
            chain: resolved_chain.as_ref(),
            dir: crate::redact::Direction::Input,
            model: Some(model_name.as_str()),
            signed: Vec::new(),
            unreleased: Vec::new(),
            joined: false,
            redactions: redactions_out,
            monitor_hits: monitor_hits_out,
        }
        .run(
            body,
            |body, _| {
                crate::redact::WholeText::Request(std::borrow::Cow::Owned(responses_input_to_chat(
                    &model_name,
                    body,
                )))
            },
            crate::redact::redact_responses_request,
        )
        .await
        .verdict;
        if let aisix_guardrails::GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } = verdict
        {
            // Per #153 the matched-pattern detail stays in ops logs only; the
            // wire envelope names only the guardrail that fired (#519 B.4b)
            // so callers can't enumerate the blocklist by probing error
            // responses.
            // AISIX-Cloud#1013: mask before returning so the failure
            // content capture exports post-mask text (see chat.rs).
            if crate::usage_attr::content_cap(snapshot).is_some() {
                crate::redact::redact_responses_request(&resolved_chain.without_audit(), body);
            }
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "input",
                model = %model_name,
                reason = %reason,
                "guardrail blocked /v1/responses request",
            );
            return Err(crate::error::guardrail_block_error(
                "request",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            )
            .into());
        }
    }

    crate::usage_attr::note_failure_request(snapshot, || captured_request(body.value()));
    if headroom.is_some() || model_entry.value.is_semantic() {
        // Compression edits what the gateway writes. A semantic router reads
        // the request and waits for a model of its own, without the client's
        // bytes, which would be another copy.
        body.value_mut();
    }

    let model_rl =
        crate::quota::ModelRateLimit::from_model(&model_name, &model_entry.id, &model_entry.value);
    let mut reservation = crate::quota::enforce(state, snapshot, auth, Some(&model_rl)).await?;

    // Resolve the attempt list (routing-aware). A Model Group walks its
    // targets in order; a direct model resolves to itself (#471). Those
    // targets whose Provider Key serves `/v1/responses` natively take the
    // verbatim passthrough; every other target is bridged through ChatFormat
    // (#825), so a group can mix and fail over across both kinds.
    // A semantic router picks its target here, shared with
    // /v1/chat/completions; a model-group target then selects its members
    // with the same context affinity a caller addressing it gets.
    let declares_additional_tools = declares_additional_tools(body);
    let credential_surface = crate::dispatch::CredentialSurface::Responses {
        additional_tools: declares_additional_tools,
    };
    let budget_gate =
        crate::budget::gate(state, snapshot).with_credential_surface(credential_surface);
    let pin = (crate::context_pin::may_route(&model_entry.value) && body.found().gateway_state)
        .then(|| {
            affinity.pin(
                body.value(),
                crate::job_ids::envelope_key(state, snapshot).as_ref(),
            )
        })
        .flatten();
    let plan = crate::dispatch_plan::plan(
        state,
        snapshot,
        &model_name,
        &model_entry,
        semantic_routes,
        request_id,
        |blocks| crate::semantic::responses_prompt(body.value(), blocks),
        crate::routing::RoutingRequest {
            tags: &client.routing_tags,
            headers: Some(&client.headers),
            api_key_id: auth.entry.id.as_str(),
            source_ip: &client.source_ip,
            context_origin: pin.as_ref(),
            target_filter: Some(crate::routing::TargetFilter::Responses {
                additional_tools: declares_additional_tools,
            }),
            counting: false,
            budget: Some(&budget_gate),
            checked_ancestor_tags: None,
            client: Some(client),
        },
        crate::semantic::SessionRequest {
            metadata: body.get("metadata"),
            updates_pins: true,
        },
    )
    .await;
    let plan = crate::quota::refund_unplanned(plan, &mut reservation).await?;
    plan.reserve_group(state, snapshot, auth, &mut reservation)
        .await?;
    // The winning streaming attempt takes the reservation into its
    // end-of-stream guard. Buffered responses commit it after dispatch.
    let mut reservation = Some(reservation);
    let attempt_models = &plan.attempts;
    let retry_on_429 = plan.retry_on_429(&model_entry.value);
    let fallback_statuses: &[u16] = plan.fallback_statuses(&model_entry.value);
    // Also arms the per-target quota pass the request gate deferred a
    // routing/semantic parent's model-property policies to, and the
    // context-affinity response-id pin: a semantic router can serve
    // successive turns from different targets, exactly like a group.
    let is_routing_request = crate::dispatch_plan::is_routing_request(&model_entry.value);
    let mut routing = RoutingTelemetry::for_request(&model_entry.value.display_name)
        .with_trace(client.trace.clone());
    // Walk the targets, failing over on a retryable failure. Streaming and
    // non-streaming share this loop: the per-target dispatch branches
    // internally and, for streaming, only returns Ok once the first chunk
    // has arrived under `stream_timeout` (#554) — so the 200 is committed to
    // exactly one target and a slow first chunk fails over.
    let mut last_err: Option<ProxyError> = None;
    let sealer = crate::job_ids::ResponseSealer::new(state, snapshot, auth);
    let mut target_gate = crate::quota::TargetGate::new(
        plan.quota_parent(&model_entry),
        &model_name,
        credential_surface,
    );
    'targets: for (target_idx, target) in attempt_models.iter().enumerate() {
        // Resolved ProviderKey UUID for this target — feeds the per-PK
        // telemetry attribution tags on the emitted UsageEvent
        // (AISIX-Cloud#867). Recorded on the AttemptRecord (success + failure)
        // so both the winner and each failed-attempt event can attribute it.
        let pk_id = target.model.provider_key_id.clone().unwrap_or_default();
        // Before anything can refuse the target, or the refusal is logged
        // against the previous one.
        crate::attribution::note_target(&target.model, &pk_id);
        // Same-target retries before failing over, honoured exactly like
        // chat.rs / messages.rs (#641) and resolved per target so a direct
        // model gets a budget too.
        let budget = crate::routing::effective_retries(
            &target.model,
            plan.group_retries(&model_entry.value),
            state.default_retries,
            target_idx + 1 < attempt_models.len(),
        );
        // Deadlines resolved target → group → deployment default, next to
        // the retry budget so the two knobs stay in lockstep.
        let timeouts = plan.timeouts(&target.model, &model_entry.value, state.default_timeouts);
        // A target — a group's or a direct model — that cannot read some
        // tagged ciphertext gets the request without it, rather than a
        // certain 400. Built once per target: every same-target retry sends
        // the same body.
        let stripped_body = body
            .found()
            .gateway_state
            .then(|| {
                affinity.body_for_target(
                    snapshot,
                    body.value(),
                    &target.id,
                    target.model.provider_key_id.as_deref(),
                )
            })
            .flatten();
        for attempt_idx in 0..=budget.attempts {
            // Upstream `Retry-After` when the last failure carried one, else
            // exponential backoff + jitter, before re-hitting the SAME target
            // (#641); cross-target fall-over (the outer loop) stays immediate.
            if attempt_idx > 0 {
                let hint = last_err.as_ref().and_then(|e| match e {
                    ProxyError::Bridge(be) => crate::routing::retry_after_hint(be),
                    _ => None,
                });
                tokio::time::sleep(crate::routing::retry_backoff(attempt_idx as u32, hint)).await;
            }
            let target_model = if is_routing_request {
                target.model.display_name.clone()
            } else {
                String::new()
            };
            let attempt_target = crate::attempt::AttemptTarget {
                display_name: &target.model.display_name,
                target_model: &target_model,
                model_id: &target.id,
            };
            let (idx, kind) = routing.begin_attempt(&state.runtime_status, attempt_target);
            let attempt_started = Instant::now();
            // Winning-attempt classification (#655) for the streaming path's
            // end-of-stream UsageEvent. The non-streaming / buffered paths emit
            // from the handler and ignore it.
            let attempt = AttemptInfo {
                index: idx,
                kind: kind.to_string(),
                model: target_model.clone(),
                ..Default::default()
            };
            // Reserve THIS target's own model rate-limit layers before
            // dispatching to it (AISIX-Cloud#1087). Over-limit → record a
            // 429 attempt and move on to the remaining targets in strategy
            // order (same-target retries can't help — the window won't
            // reset mid-loop).
            let mut member_reservation = match target_gate
                .reserve(
                    state,
                    snapshot,
                    auth,
                    reservation.get_or_insert_with(Default::default),
                    &target.model.display_name,
                    &target.id,
                    &target.model,
                    client,
                )
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    routing.record_admission_refusal(
                        state,
                        (idx, kind),
                        attempt_target,
                        &pk_id,
                        &e,
                    );
                    last_err = Some(crate::quota::sooner_refusal(last_err, e));
                    continue 'targets;
                }
            };
            let native = crate::dispatch::responses_served_natively(
                snapshot,
                &target.model,
                declares_additional_tools,
            );
            let as_sent = native
                && body.unparsed().is_some_and(|sent| {
                    !sent.found.gateway_state
                        && !sent.found.additional_tools
                        && !sent.found.image_tool
                        && request_body::forwards(snapshot, &target.model, ApiSurface::Responses)
                });
            if !as_sent {
                // Without the client's bytes, which would be a third copy of
                // the request for as long as the upstream takes.
                body.value_mut();
            }
            let body = &*body;
            let attempt_body = || stripped_body.as_ref().unwrap_or_else(|| body.value());
            let mark = affinity.response_mark(
                &target.id,
                target.model.provider_key_id.as_deref(),
                is_routing_request,
            );
            let compression = crate::headroom::Attempt {
                state,
                snapshot,
                client,
                auth,
                target_gate: &target_gate,
                model: &target.model,
                model_id: &target.id,
                provider_key_id: &pk_id,
                reservations: [reservation.as_ref(), member_reservation.as_ref()],
                streaming: body.streams(),
            }
            .bind(headroom.as_ref());
            let result = crate::headroom::scope(compression, async {
                if native {
                    let native_body;
                    let body = if let Some(sent) = body.unparsed() {
                        TargetBody::AsSent(sent)
                    } else {
                        let body = attempt_body();
                        native_body = crate::responses_affinity::strip_state_envelopes(body);
                        TargetBody::Written(native_body.as_ref().unwrap_or(body))
                    };
                    responses_to_target(
                        state,
                        snapshot,
                        body,
                        mark.sealed(sealer.clone(), &target.model.display_name),
                        &target.model,
                        &target.id,
                        timeouts,
                        request_id,
                        resolved_chain.clone(),
                        started,
                        attempt_started,
                        &model_name,
                        &auth.entry.id,
                        client,
                        attempt,
                        &mut reservation,
                        &mut member_reservation,
                        redactions_out.clone(),
                        monitor_hits_out.clone(),
                    )
                    .await
                } else {
                    Box::pin(responses_cross_provider_to_target(
                        state,
                        snapshot,
                        attempt_body(),
                        mark,
                        &target.model,
                        &target.id,
                        timeouts,
                        request_id,
                        resolved_chain.clone(),
                        started,
                        attempt_started,
                        &model_name,
                        &auth.entry.id,
                        client,
                        attempt,
                        &mut reservation,
                        &mut member_reservation,
                        redactions_out.clone(),
                        monitor_hits_out.clone(),
                    ))
                    .await
                }
            })
            .await;
            match result {
                Ok(mut success) => {
                    let latency_ms = crate::attribution::answered_attempt_ms(attempt_started);
                    // Feed the least_latency EWMA for this target. A stream
                    // whose first chunk was not awaited here feeds it itself.
                    if timeouts.stream_configured || !success.usage_handled_by_stream {
                        state.runtime_status.record_latency(&target.id, latency_ms);
                    }
                    let (status, failure) = success.telemetry_outcome();
                    let (error_class, error_message) = failure
                        .map(|failure| {
                            (
                                failure.error_class.to_string(),
                                failure.error_message.clone(),
                            )
                        })
                        .unwrap_or_default();
                    routing.record(
                        state,
                        AttemptRecord {
                            index: idx,
                            kind,
                            target_model,
                            target_model_id: target.id.clone(),
                            provider_key_id: pk_id.clone(),
                            status,
                            success: true,
                            error_class,
                            error_message,
                            latency_ms,
                            dispatched: true,
                            request_error: false,
                        },
                    );
                    // A live stream counts its own when it ends.
                    if let Some(failure) = failure {
                        failure.count_against(state, &target.id, attempt_started);
                    }
                    success.routing = routing;
                    // #911 [21]: TPM/TPD is enforced for /v1/responses like
                    // chat + embeddings. A buffered attempt that reached its
                    // output guardrail committed before the check, and the
                    // streaming path `take()`-d the reservation into its
                    // end-of-stream guard (#688); this commits the rest (a
                    // response refused before any usage was read).
                    if !success.usage_handled_by_stream {
                        crate::quota::commit_answered_attempt(
                            &mut reservation,
                            &mut member_reservation,
                            success
                                .usage
                                .as_ref()
                                .map_or(aisix_ratelimit::TokenCharge::NONE, response_usage_charge),
                        )
                        .await;
                    }
                    if state.expose_debug_headers {
                        crate::dispatch_plan::insert_debug_headers(
                            success.response.headers_mut(),
                            request_id,
                            is_routing_request.then_some(target.model.display_name.as_str()),
                            plan.semantic_route.as_deref(),
                        );
                    }
                    return Ok(success);
                }
                Err(e) => {
                    target_gate
                        .settle_failed(
                            reservation.get_or_insert_with(Default::default),
                            member_reservation.take(),
                            crate::attempt::spent_a_request_from_proxy(&e),
                        )
                        .await;
                    let retryable = matches!(
                        &e,
                        ProxyError::Bridge(be) if crate::routing::is_retryable(be, retry_on_429, fallback_statuses)
                    );
                    if retryable && !crate::attempt::is_request_error(&e) {
                        state.health.record_failure(&target.model.display_name);
                    }
                    let moves_on =
                        retryable || crate::routing::target_unusable(snapshot, &target.model, &e);
                    crate::routing::log_attempt_failure(
                        request_id,
                        &target.model.display_name,
                        attempt_idx + 1,
                        &e,
                        moves_on,
                        fallback_statuses,
                    );
                    let (error_class, error_message) = attempt_error_from_proxy(&e);
                    routing.record(
                        state,
                        AttemptRecord {
                            index: idx,
                            kind,
                            target_model,
                            target_model_id: target.id.clone(),
                            provider_key_id: pk_id.clone(),
                            status: e.status().as_u16(),
                            success: false,
                            error_class,
                            error_message,
                            latency_ms: ms_since(attempt_started),
                            dispatched: attempt_reached_upstream(&e),
                            request_error: crate::attempt::is_request_error(&e),
                        },
                    );
                    // See `RetryBudget::covers`: a default budget skips
                    // same-target retries for timeouts; fail-over is unaffected.
                    let budget_covers = match &e {
                        ProxyError::Bridge(be) => budget.covers(be),
                        _ => true,
                    };
                    last_err = Some(e);
                    // Neither retryable nor the target's own configuration →
                    // stop entirely. Retryable → re-hit the
                    // same target until `retries` is exhausted, then fall over
                    // to the next target (the outer loop advances).
                    if !moves_on {
                        break 'targets;
                    }
                    if !retryable || attempt_idx == budget.attempts || !budget_covers {
                        break;
                    }
                }
            }
        }
    }

    if let Some(r) = reservation.as_mut() {
        target_gate.refund_unserved(r).await;
    }
    Err(ResponsesDispatchError {
        err: last_err.unwrap_or(ProxyError::ProviderUnavailable),
        routing,
    })
}

/// Translate a `/v1/responses` request body into the internal
/// [`ChatFormat`] so the input guardrail chain can scan the
/// user-supplied content (#719). Only scannable text matters here — this
/// is **not** a faithful Responses→Chat transform and is never sent
/// upstream; the original `body` is forwarded verbatim.
///
/// The Responses-API `input` field is either a bare string or an array of
/// input items; a message item is `{role, content}` whose `content` is a
/// string or an array of typed parts (`input_text` / `output_text` /
/// `text`). The optional top-level `instructions` maps to a system
/// message. Roles are preserved so the guardrail's user-vs-all message
/// selection behaves the same as on /v1/chat/completions.
/// <https://platform.openai.com/docs/api-reference/responses/create>
pub(crate) fn responses_input_to_chat(model: &str, body: &Value) -> ChatFormat {
    let mut messages = Vec::new();

    if let Some(instructions) = body.get("instructions").and_then(|v| v.as_str()) {
        if !instructions.is_empty() {
            messages.push(ChatMessage::system(instructions.to_string()));
        }
    }

    match body.get("input") {
        Some(Value::String(text)) => {
            if !text.is_empty() {
                messages.push(ChatMessage::user(text.clone()));
            }
        }
        Some(Value::Array(items)) => {
            for item in items {
                // A bare-string array element is treated as user text; an
                // object element is a message whose role we preserve.
                //
                // EVERY item becomes a message, including one that carries
                // no readable text. That is what keeps this view aligned
                // one-to-one with `input[]`, and the alignment is what
                // makes the latest-turn window agree with the mask
                // walkers in `crate::redact`, which compute the same
                // boundary off the raw wire and cannot tell that an item
                // held no text. Drop one here and the two halves disagree
                // on where the current turn starts — a replayed
                // `{"type": "reasoning", "encrypted_content": "…"}` (what
                // an agent client sends on every turn with reasoning
                // summaries off) or a `refusal`-only assistant message
                // would make the check pass see no model turn at all and
                // widen back to the whole conversation. An empty message
                // contributes nothing to any kind's scan, so keeping it
                // costs nothing.
                if let Some(text) = item.as_str() {
                    messages.push(ChatMessage::user(text.to_string()));
                    continue;
                }
                let text = responses_item_text(item);
                messages.push(match responses_item_role(item) {
                    Role::Assistant => ChatMessage::assistant(text),
                    Role::System | Role::Developer => ChatMessage::system(text),
                    Role::Tool | Role::Function => ChatMessage::tool(text),
                    Role::User => ChatMessage::user(text),
                });
            }
        }
        _ => {}
    }

    ChatFormat::new(model, messages)
}

/// The role a Responses-API `input[]` item replays.
///
/// This API does not spell every turn as a `role`-bearing message: a model
/// turn that called a tool is a bare `function_call` item, and the caller's
/// answer is a bare `function_call_output`. Reading only `role` therefore
/// used to report an agent's whole tool loop as user text, which both hid
/// the assistant turns from anything that reasons about conversation
/// structure and mislabelled tool results. The mapping below is the
/// Responses spelling of what `/v1/chat/completions` sends as an assistant
/// message with `tool_calls` followed by `role: "tool"` messages.
/// <https://platform.openai.com/docs/api-reference/responses/create>
pub(crate) fn responses_item_role(item: &Value) -> Role {
    match item.get("role").and_then(|v| v.as_str()) {
        Some("assistant") => return Role::Assistant,
        Some("system") | Some("developer") => return Role::System,
        Some(_) => return Role::User,
        None => {}
    }
    match item.get("type").and_then(|v| v.as_str()) {
        // The model asking for a tool, and its own reasoning.
        Some("function_call" | "custom_tool_call" | "reasoning") => Role::Assistant,
        // The caller answering that request.
        Some("function_call_output" | "custom_tool_call_output") => Role::Tool,
        _ => Role::User,
    }
}

/// Collect the plain, caller-supplied text of one Responses-API input
/// item, across every key on the `input`-item union that carries text the
/// model will see:
/// - `content` — message items;
/// - `output` — tool-result items (`function_call_output`,
///   `custom_tool_call_output`, `*_call_output`) the caller feeds back
///   (`tool_output_scan_text` for the first two);
/// - `reason` — an `mcp_approval_response` justification;
/// - `summary` — a `reasoning` item's summary parts;
/// - `name` plus `arguments` / `input` — a replayed tool call. These carry
///   caller-controlled text straight to the model and a `function_call`
///   item has none of the other four keys, so without them the whole item
///   collapsed to empty text and was dropped from the scan: a block rule
///   that fires on `/v1/chat/completions` (where the same replayed call
///   rides `extra["tool_calls"]` and IS scanned) was bypassable by moving
///   the payload into a tool call on this surface. The same pair the
///   output scanner reads for a generated call.
///
/// A call's `call_id` is not scanned: tool-call ids are opaque handles,
/// left out of scan text on every surface
/// (`aisix_gateway::tool_calls::tool_calls_scan_text`).
///
/// `arguments` / `input` are rewritten by the mask walker
/// (`redact::redact_responses_item`); `name` is NOT, exactly as a
/// `tool_calls` function name is scanned but never rewritten on the chat
/// wire — a tool name is structural, and masking it would break the call
/// it identifies. So a Mask rule can report a hit on a tool NAME and
/// forward it; a Block rule still refuses. That asymmetry is deliberate
/// and shared with `/v1/chat/completions`.
///
/// A `reasoning` item's `content[]` parts are covered by the `content`
/// key above. Reasoning replayed on the REQUEST is caller-supplied text
/// entering the model like any other, so it is scanned — and masked, at
/// the same two slots (`redact::redact_responses_item`). Reasoning the
/// model GENERATES is a separate question and stays out of the
/// output-guardrail scope.
///
/// All are user-controlled content entering the model — the
/// `/v1/chat/completions` equivalent (a `role:"tool"` message) is
/// scanned, so leaving any of these unscanned would let the #719
/// surface-switch bypass survive on that channel. Each slot is a string
/// or an array of typed parts; we gather the `text` of each part and
/// ignore non-text parts (images, files). These items carry no `role`,
/// so the caller maps them to a user message (scanned by every guardrail
/// kind). Reading a key absent on other item types is a harmless no-op.
/// <https://platform.openai.com/docs/api-reference/responses/create>
pub(crate) fn responses_item_text(item: &Value) -> String {
    let output = match item.get("type").and_then(Value::as_str) {
        Some("function_call_output" | "custom_tool_call_output") => tool_output_scan_text,
        _ => responses_value_text,
    };
    let text = |key| item.get(key).map(responses_value_text);
    [
        text("content"),
        item.get("output").map(output),
        text("reason"),
        text("summary"),
        text("name"),
        item_arguments(item)
            .map(|args| aisix_gateway::tool_calls::arguments_scan_text(&args).into_owned()),
    ]
    .into_iter()
    .flatten()
    .chain(item.get("input").map(responses_value_text))
    .filter(|s| !s.is_empty())
    .collect::<Vec<_>>()
    .join("\n")
}

/// A tool call item's `arguments` as JSON text: the encoded string, or a
/// `tool_search_call`'s JSON object, which that item carries unencoded.
fn item_arguments(item: &Value) -> Option<Cow<'_, str>> {
    match item.get("arguments")? {
        Value::String(args) => Some(args.as_str().into()),
        Value::Object(args)
            if !args.is_empty()
                && item.get("type").and_then(Value::as_str) == Some("tool_search_call") =>
        {
            serde_json::to_string(args).ok().map(Into::into)
        }
        _ => None,
    }
}

/// The text of a function or custom tool's result: a string, the text of
/// its content parts, and any other JSON the tool returned (an object, a
/// list of records) read as a call's arguments are. Content parts come in a
/// list: an object on its own is JSON whatever its `type`, and the bridge
/// sends all of it.
fn tool_output_scan_text(output: &Value) -> String {
    let element = |item: &Value| {
        if is_tool_output_part(item) {
            let text = item.get("text").and_then(Value::as_str);
            text.unwrap_or_default().to_owned()
        } else {
            aisix_gateway::tool_calls::arguments_value_scan_text(item)
        }
    };
    match output {
        Value::Array(items) => items
            .iter()
            .map(element)
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        output => aisix_gateway::tool_calls::arguments_value_scan_text(output),
    }
}

/// Whether one element of a tool result's list is a content part rather than
/// JSON the tool returned.
pub(crate) fn is_tool_output_part(item: &Value) -> bool {
    item.is_object() && crate::responses_bridge::is_content_part(item)
}

/// Plain text of one Responses-API content slot: a bare string, or the
/// concatenated text (or refusal) of an array of typed parts.
fn responses_value_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                let field = match p.get("type").and_then(Value::as_str) {
                    Some("refusal") => "refusal",
                    _ => "text",
                };
                p.get(field).and_then(Value::as_str)
            })
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// The request that goes to one target.
#[derive(Clone, Copy)]
enum TargetBody<'a> {
    /// The client's own bytes, but for the name of the model.
    AsSent(&'a Unparsed),
    Written(&'a Value),
}

/// Whether the request declares tools in its input.
fn declares_additional_tools(body: &RequestBody) -> bool {
    body.found().additional_tools
        && aisix_gateway::tool_calls::responses_declares_additional_tools(body.value())
}

/// Dispatch one concrete target's Responses-API passthrough. The caller
/// has already confirmed the target serves `/v1/responses` natively
/// ([`crate::dispatch::responses_served_natively`]) — which its vendor id implies
/// only for OpenAI itself, and which any vendor can declare — so the
/// URL is resolved per surface rather than from `api_base` alone.
#[allow(clippy::too_many_arguments)]
async fn responses_to_target(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    body: TargetBody<'_>,
    // The context tags this attempt's response carries back.
    mark: crate::responses_affinity::ResponseMark,
    model: &aisix_core::Model,
    model_id: &str,
    // Deadlines resolved by the caller across target → group → deployment
    // default (`routing::effective_timeouts`); this fn only applies them.
    timeouts: crate::routing::TimeoutBudget,
    request_id: &str,
    // Arc so the live-forward streaming path can carry the chain into its
    // end-of-stream observation (AISIX-Cloud#1010).
    chain: Arc<aisix_guardrails::GuardrailChain>,
    // #808: end-of-stream UsageEvent context for the verbatim streaming
    // path's Drop guard. Unused by the non-streaming / buffered paths,
    // which emit from the handler.
    started: Instant,
    // When THIS attempt began. The end-of-stream UsageEvent reports
    // `attempt_started.elapsed()` so `latency_ms` stays scoped to the
    // attempt (`started` spans the whole request — see `usage.rs`).
    attempt_started: Instant,
    requested_model: &str,
    api_key_id: &str,
    client_ctx: &ClientContext,
    attempt: AttemptInfo,
    reservation: &mut Option<aisix_ratelimit::MultiReservation>,
    // This target's own model-layer reservation (routing dispatch only,
    // AISIX-Cloud#1087). The streaming path folds it into `reservation`
    // before the take below; the non-streaming path leaves it for the
    // handler to commit alongside `reservation`.
    member_reservation: &mut Option<aisix_ratelimit::MultiReservation>,
    // Input-side PII mask counts (#932) for the verbatim streaming path's
    // end-of-stream emit; the non-streaming/buffered emits happen in the
    // handler, which already holds them.
    input_redactions: crate::redact::RedactionCounts,
    // Input-side monitor hits (AISIX-Cloud#562), same lifecycle as
    // `input_redactions`.
    input_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
) -> Result<ResponseDispatchSuccess, ProxyError> {
    let chain_arc = chain;
    let chain = chain_arc.as_ref();
    // Largest content cap any enabled content-capturing exporter wants, or
    // `None` when none do (AISIX-Cloud#947). The captured prompt is the
    // client-facing request body (post-#932-redaction), not the rewritten
    // outbound one, so the log shows what the caller sent.
    let content_cap = content_capture_cap(
        snapshot
            .observability_exporters
            .rows()
            .iter()
            .map(|e| &e.value),
    );
    let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;
    // Resolved PK id for per-PK telemetry attribution on the emitted
    // UsageEvent (AISIX-Cloud#867).
    let provider_key_id = pk_entry.id.clone();
    let api_key = crate::dispatch::require_api_key(&pk_entry.value, model)?.to_string();
    let upstream_model = crate::dispatch::require_upstream_model(model)?.to_string();

    // Only the outbound wire bytes outlive this block: the caller keeps its
    // body for fail-over, and reqwest holds these until the response head,
    // so a `Value` copy alive across the await would be a third copy of the
    // request (see `crate::util::outbound_json`).
    let (body_bytes, is_stream) = 'body: {
        let body = match body {
            TargetBody::AsSent(sent) => {
                // No image tool in it.
                crate::attribution::note_image_tool_request(&Value::Null);
                break 'body (sent.with_model(&upstream_model), sent.streams());
            }
            TargetBody::Written(body) => body,
        };
        let mapped = crate::effort_mapping::responses_request(body, model);
        // The common case only renames `model`: serialize the caller's body
        // with that one field swapped instead of deep-cloning it first, which
        // would be a second whole parsed request alive at the peak.
        let only_model_renamed = match &mapped {
            Cow::Borrowed(body) => {
                crate::util::model_only_fields(body, &pk_entry.value, Some("input"))
            }
            _ => None,
        };
        if let Some(fields) = only_model_renamed {
            crate::attribution::note_image_tool_request(&mapped);
            let wire = crate::util::ModelRenamed {
                fields,
                model: &upstream_model,
            };
            let is_stream = fields
                .get("stream")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            (crate::util::outbound_json(&wire)?, is_stream)
        } else {
            let mut body = mapped.into_owned();

            // Rewrite model field to upstream name.
            if let Some(m) = body.get_mut("model") {
                *m = Value::String(upstream_model.clone());
            }
            // A Gemini thought signature riding in a call id is for Gemini only.
            if let Some(input) = body.get_mut("input") {
                aisix_gateway::tool_calls::strip_thought_signatures_in_body(input);
            }

            // Apply the PK's `request.*` overrides to the outbound body, matching the
            // OpenAI bridge's chat() path and the /v1/messages passthrough. The
            // verbatim /v1/responses path builds the request directly (bypassing the
            // Hub), so without this the override pipeline silently no-ops for Codex
            // traffic (AISIX-Cloud#867 follow-up).
            if let Some(r) = pk_entry.value.request.as_ref() {
                aisix_provider_openai::overrides::apply_request_body_overrides(&mut body, r);
            }
            crate::attribution::note_image_tool_request(&body);
            let is_stream = body
                .get("stream")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            (crate::util::outbound_json(&body)?, is_stream)
        }
    };

    let azure = crate::dispatch::is_azure_key(&pk_entry.value);
    let (url, (auth_name, auth_hv), token_wait) = if azure {
        crate::dispatch::azure_upstream(
            &pk_entry,
            &upstream_model,
            aisix_provider_azure_openai::AzureOperation::Responses,
            if is_stream {
                timeouts.stream
            } else {
                timeouts.request
            },
        )
        .await
        .map_err(|e| {
            ProxyError::Bridge(crate::cooldown::note_failure(
                &state.runtime_status,
                model_id,
                model.cooldown.as_ref(),
                e,
            ))
        })?
    } else {
        let url = aisix_gateway::url_cache::cached_endpoint_url(
            &pk_entry.id,
            "proxy/responses",
            // Every resolve_base_url_for input (#1017) via the shared constructor.
            &crate::dispatch::pk_surface_url_fingerprint(
                &pk_entry.value,
                aisix_core::ApiSurface::Responses,
            ),
            || {
                let base = crate::dispatch::resolve_base_url_for(
                    &pk_entry.value,
                    aisix_core::ApiSurface::Responses,
                )?;
                Ok::<_, crate::error::ProxyError>(crate::dispatch::build_openai_url(
                    &base,
                    "/responses",
                ))
            },
        )?;
        let auth_hv = HeaderValue::from_str(&format!("Bearer {api_key}")).map_err(|e| {
            ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
                "api key contains invalid header chars: {e}"
            )))
        })?;
        (
            url,
            (axum::http::header::AUTHORIZATION, auth_hv),
            Duration::ZERO,
        )
    };

    // Build headers explicitly so the PK's `request.default_headers` and
    // `request.forward_client_headers` can inject operator/client headers.
    // Bridge-owned headers go in FIRST; `apply_request_headers` skips
    // already-present keys + the reserved auth blacklist, so neither can
    // clobber auth.
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(auth_name.clone(), auth_hv);
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    let rid_hv = HeaderValue::from_str(request_id).map_err(|e| {
        ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
            "request_id contains invalid header chars: {e}"
        )))
    })?;
    headers.insert(HeaderName::from_static("x-aisix-request-id"), rid_hv);
    aisix_gateway::apply_request_headers(
        &mut headers,
        &crate::dispatch::upstream_header_ctx(
            &pk_entry.value,
            &pk_entry.id,
            model,
            model_id,
            client_ctx,
        ),
        auth_name.as_str(),
    );

    let client = crate::http_client::client_for(pk_entry.value.upstream_connection().as_ref());
    let mut req = url
        .post_on(&client)
        .headers(headers)
        .body(body_bytes.clone());
    // #554: non-streaming gets the E2E request timeout via reqwest's
    // request-level timeout. Streaming must NOT use it (it would cap the
    // whole stream); the streaming branch below enforces the per-chunk
    // read timeout instead.
    if !is_stream {
        if let Some(d) = timeouts.request {
            req = req.timeout(d.saturating_sub(token_wait));
        }
    }
    let send_started = Instant::now();
    // least_busy: count this target as in-flight for the upstream call
    // (mirrors chat.rs). Non-streaming / error paths drop the guard at
    // function return; the streaming branch moves it into the
    // end-of-stream closure next to `stream_hold`, so the count stays
    // raised for the stream's full lifetime.
    let in_flight = state.runtime_status.begin_in_flight(model_id);
    // Streaming bounds the connect by the stream deadline (reqwest's
    // request-level timeout can't be used — it would cap the whole stream);
    // non-streaming relies on the request-level timeout set above.
    let connect_deadline = if is_stream { timeouts.stream } else { None };
    let outbound = aisix_gateway::headroom::prepare(
        req,
        aisix_gateway::headroom::Wire::Responses,
        &upstream_model,
    )
    .await?;
    let upstream_resp = crate::stream_timeout::send_prepared(
        outbound,
        connect_deadline.map(|d| d.saturating_sub(token_wait)),
        send_started,
    )
    .await
    .map_err(|be| {
        crate::cooldown::note_failure(&state.runtime_status, model_id, model.cooldown.as_ref(), be)
    })
    .map_err(ProxyError::Bridge)?;
    // Serialized once the upstream has answered, not before: a copy made
    // up front would be alive for the whole upstream wait.
    let captured_prompt = crate::usage_attr::CapturedRequest::new(content_cap, || match body {
        TargetBody::Written(body) => serde_json::to_string(body).unwrap_or_default(),
        // Not under a content cap: noting the failure request parsed it.
        TargetBody::AsSent(_) => crate::util::outbound_text(&body_bytes),
    });

    let status = upstream_resp.status();

    if !status.is_success() {
        let err = aisix_gateway::upstream_error_within(connect_deadline, upstream_resp, |resp| {
            crate::dispatch::held_route_http_error(azure, resp)
        })
        .await;
        if let Some((ttl, reason)) = crate::cooldown::decide_cooldown(&err, model.cooldown.as_ref())
        {
            state.runtime_status.mark_cooldown(model_id, ttl, reason);
        }
        return Err(ProxyError::Bridge(err));
    }

    state.health.record_success(&model.display_name);
    state.runtime_status.mark_healthy(model_id);

    // The target model's own vendor id, exactly as the bridged path and
    // every other endpoint label it. A literal was correct while this
    // path was reachable only from `provider == "openai"`; now that a key
    // declares which surfaces it serves, a `deepseek` (or `byo`) model
    // can take the verbatim passthrough too, and hard-coding "openai"
    // would split its metric series across two provider labels. The
    // billed amount is unaffected — the control plane prices the usage
    // event's tokens by the models it names, not by this label.
    let provider_label = model
        .provider
        .as_deref()
        .unwrap_or("unknown")
        .to_ascii_lowercase();

    // The relay branch follows what the upstream ACTUALLY sent, not the
    // request's `stream` flag — see `dispatch::upstream_body_is_sse`. A
    // JSON document answering `stream: true` takes the non-streaming
    // buffered scan+mask path below.
    //
    // That body needs its own deadline: the request-level timeout above was
    // deliberately NOT attached for a streaming request, and the per-chunk
    // read timeout lives on the SSE branch this response no longer takes,
    // so without one a stalled JSON body would be held with no bound at all.
    let buffered_body_deadline = if is_stream { timeouts.stream } else { None };
    let is_stream = is_stream && crate::dispatch::upstream_body_is_sse(upstream_resp.headers());

    if is_stream {
        let headers = upstream_resp.headers().clone();

        // #719: when an output-hook guardrail with a hold-back streaming
        // policy (Window/BufferFull — any block-capable output chain) is
        // attached, the streaming response can't be forwarded token-by-token
        // — a blocked phrase would already be on the wire before it scans
        // clean, the same surface-switch bypass via `stream:true`. A window
        // chain releases the frames window by window from the live relay
        // below (`VerbatimWindow`), refusing in-stream; a BufferFull chain
        // holds the whole SSE response here, scans the assistant output
        // text, then releases the bytes verbatim or blocks with 422. A
        // monitor-only chain resolves to
        // EndOfStreamCheck — it can never block, so it must never hold the
        // stream back nor fail closed on the buffer cap (AISIX-Cloud#1010);
        // it takes the live-forward path below, which scans at end-of-stream
        // for observation. Requests with no output-hook guardrail keep the
        // zero-copy verbatim passthrough.
        let output_policy = aisix_guardrails::Guardrail::stream_output_policy(chain);
        let hold_back =
            aisix_guardrails::Guardrail::runs_on_output(chain) && output_policy.holds_back();
        // A window policy releases the stream window by window from the
        // relay below, which sends the status and headers at once; the
        // others hold the whole response here.
        let window = hold_back
            .then(|| VerbatimWindow::new(&chain_arc, content_cap, &upstream_model))
            .flatten();
        let hold_back = hold_back && window.is_none();
        let mut upstream_body: std::pin::Pin<
            Box<dyn futures::Stream<Item = reqwest::Result<bytes::Bytes>> + Send>,
        > = Box::pin(aisix_gateway::upstream_sse_stream(upstream_resp));
        let mut buf: Vec<u8> = Vec::new();
        // Held until this dispatch returns: the scan below still reads `buf`.
        let mut buf_held = crate::held_content::HeldBytes::default();
        let mut upstream_ttft_ms = 0;
        // Set when the hold-back cap is exceeded under `on_buffer_exceeded:
        // fail_open`: what was held goes out unscanned, ahead of the rest of
        // the response on the live-forward path below, with no output scan.
        let mut fail_open_prefix: Option<Vec<u8>> = None;
        // The held response is all there is: its record, before the output
        // guardrails run, so a refused one keeps its usage and first-frame
        // latency.
        macro_rules! held_usage {
            ($buf:expr) => {{
                crate::attribution::note_upstream_stream_ended();
                let rate = || {
                    crate::token_estimate::RateCommit::new(
                        &state.limiter,
                        [reservation.as_ref(), member_reservation.as_ref()],
                        responses_committed_tokens,
                    )
                };
                let mut usage =
                    held_stream_usage($buf, &upstream_model, &body_bytes, rate, attempt_started)
                        .await;
                usage.upstream_ttft_ms = upstream_ttft_ms;
                usage
            }};
        }
        if hold_back {
            // Hold the whole SSE response back to scan it, but cap what is
            // held so a huge (or malicious) upstream response can't OOM the
            // gateway. Mirror the chat surface's BufferFull policy (#466):
            // count the model-generated content as it arrives (#513) and,
            // past the cap, fail closed — or, under fail-open, release it
            // unscanned. The cap and the overflow policy are the chain's
            // folded `max_buffer_bytes` / `on_buffer_exceeded`.
            let (max_buffer_bytes, on_exceeded_fail_open) = output_policy
                .hold_cap()
                .unwrap_or((aisix_guardrails::DEFAULT_STREAM_OUTPUT_BUFFER_BYTES, false));
            let stream = &mut upstream_body;
            // Effective streaming budget — applied to every buffered read,
            // consistent with the verbatim branch and the connect deadline.
            let read_to = timeouts.stream;
            let mut saw_chunk = false;
            // What `buf` holds (#513): content in `buf[..counted_upto]`,
            // which `max_buffer_bytes` caps (the SSE/JSON envelope is not
            // counted), and every raw byte, unterminated tail included.
            let mut held_content = crate::held_content::HeldBuffer::default();
            // A Responses stream repeats one logical output carrier in
            // delta, done, part, item, and terminal events. Keep that
            // bounded identity ledger across the entire held response.
            let mut responses_held_content = crate::held_content::ResponsesHeldContent::default();
            let mut counted_upto = 0usize;
            let mut exceeded = false;
            let mut finish = AnswerFinish::single(requested_model);
            loop {
                // #554: bound each read so a stalled upstream fails over —
                // the buffer path hasn't sent anything to the client yet, so
                // a read timeout is a retryable failure, not a truncation.
                let read = match read_to {
                    Some(d) => tokio::time::timeout(d, stream.next()).await.map_err(|_| {
                        aisix_gateway::BridgeError::Timeout {
                            elapsed_ms: d.as_millis() as u64,
                            cause: String::new(),
                        }
                    }),
                    None => Ok(stream.next().await),
                };
                let next = read.and_then(|chunk| {
                    chunk
                        .transpose()
                        .map_err(|e| aisix_gateway::upstream_body_read_error(&e, started))
                });
                let next = match next {
                    Ok(next) => next,
                    // The held answer is whole: it is released like any
                    // other, not retried.
                    Err(err) if finish.completes_despite(&err) => {
                        buf.truncate(counted_upto);
                        break;
                    }
                    Err(err) => {
                        crate::attempt::count_held_stream_cut(
                            &err,
                            state,
                            model_id,
                            attempt_started,
                        );
                        return Err(ProxyError::Bridge(crate::cooldown::note_failure(
                            &state.runtime_status,
                            model_id,
                            model.cooldown.as_ref(),
                            err,
                        )));
                    }
                };
                let Some(chunk) = next else {
                    // #554: an upstream that returns 200 then closes with zero
                    // bytes is a first-chunk failure — fail over rather than
                    // serving an empty 200, matching the verbatim branch. Only
                    // when a stream timeout is configured, so a model without
                    // one keeps the pre-#554 behavior.
                    if !saw_chunk && read_to.is_some() {
                        let err = crate::cooldown::note_failure(
                            &state.runtime_status,
                            model_id,
                            model.cooldown.as_ref(),
                            aisix_gateway::BridgeError::StreamAborted,
                        );
                        return Err(ProxyError::Bridge(err));
                    }
                    break;
                };
                saw_chunk = true;
                buf.extend_from_slice(&chunk);
                buf_held.set(buf.len());
                if upstream_ttft_ms == 0 && has_complete_responses_sse_event(&buf) {
                    upstream_ttft_ms = crate::attempt::measured_ms(attempt_started.elapsed());
                    crate::attribution::note_upstream_first_frame();
                }
                let end = counted_upto + crate::redact::last_frame_end(&buf[counted_upto..]);
                held_content.hold(
                    crate::held_content::responses_sse_held_frames(
                        &mut responses_held_content,
                        &buf[counted_upto..end],
                    ),
                    chunk.len(),
                );
                let arrived_from = std::mem::replace(&mut counted_upto, end);
                if held_content.exceeds(max_buffer_bytes) {
                    exceeded = true;
                    break;
                }
                if let Some(at) = late_failure_frame(&buf[arrived_from..end], &mut finish) {
                    counted_upto = arrived_from + at;
                    buf.truncate(counted_upto);
                    break;
                }
            }
            // Nor need a late failure's own frame be terminated.
            if !exceeded
                && crate::redact::frame_payload(&buf[counted_upto..])
                    .and_then(|payload| serde_json::from_str::<Value>(payload.trim()).ok())
                    .is_some_and(|event| is_late_failure(&event, &mut finish))
            {
                buf.truncate(counted_upto);
            }
            // A final frame the upstream never terminated is held content too.
            if !exceeded && counted_upto < buf.len() {
                held_content.hold(
                    crate::held_content::responses_sse_held_frames(
                        &mut responses_held_content,
                        &buf[counted_upto..],
                    ),
                    0,
                );
                exceeded = held_content.exceeds(max_buffer_bytes);
            }
            if exceeded && on_exceeded_fail_open {
                crate::guardrail_stream::release_output_buffer_unscanned(chain);
                fail_open_prefix = Some(std::mem::take(&mut buf));
            } else if exceeded {
                tracing::warn!(
                    guardrail_name = crate::guardrail_stream::output_buffer_owner(chain),
                    guardrail_hook = "output",
                    model = %model.display_name,
                    max_buffer_bytes,
                    "streaming /v1/responses output exceeded buffer cap; failing closed",
                );
                aisix_guardrails::Guardrail::record_output_buffer_exceeded(chain);
                // What arrived was generated and billed.
                let usage = held_usage!(&buf);
                crate::quota::commit_answered_attempt(
                    reservation,
                    member_reservation,
                    response_usage_charge(&usage),
                )
                .await;
                // At least one upstream frame may already have arrived.
                // Return the refusal as a terminal dispatch envelope so
                // that measured TTFT is emitted exactly once even though
                // the terminal usage frame was never reached.
                let block = crate::error::guardrail_block_error(
                    "response",
                    None,
                    Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED),
                );
                let guardrail_block_message = crate::attempt::gateway_error_message(&block);
                return Ok(ResponseDispatchSuccess {
                    response: block.into_response(),
                    provider: provider_label,
                    usage: Some(usage),
                    model_id: model_id.to_string(),
                    provider_key_id: provider_key_id.clone(),
                    upstream_model: upstream_model.clone(),
                    routing: RoutingTelemetry::default(),
                    guardrail_blocked: true,
                    guardrail_block_message,
                    usage_handled_by_stream: false,
                    captured_content: captured_prompt.map(|request| request.answered("")),
                    output_redactions: crate::redact::RedactionCounts::new(),
                    output_monitor_hits: Vec::new(),
                });
            }
        }
        if hold_back && fail_open_prefix.is_none() {
            // #1091/#1100: the two passes below read this buffer
            // differently — the line-based scan reads `data:` lines it can
            // parse, the frame-based redactor reads terminator-delimited
            // frames whose payload parses. Seal it first, so both read the
            // same frames and no frame reaches the client whose payload
            // neither could parse: a final frame missing only its terminator
            // gets it, and a frame whose payload is not one JSON document is
            // cut (its text still goes to the block scan below). Parsing is
            // the whole test — see `seal_buffered_sse` for what that leaves.
            let seal = crate::redact::seal_buffered_sse(&mut buf);
            if let crate::redact::SseTailSeal::Dropped { dropped } = seal.tail {
                tracing::warn!(
                    guardrail_hook = "output",
                    model = %model.display_name,
                    dropped,
                    "streaming /v1/responses ended on an SSE frame that could not be \
                     parsed; dropping it rather than releasing it past the output \
                     guardrail",
                );
            }
            if !seal.excised.is_empty() {
                tracing::warn!(
                    guardrail_hook = "output",
                    model = %model.display_name,
                    frames = seal.excised.len(),
                    dropped = seal.excised_bytes,
                    "streaming /v1/responses carried SSE frames whose payload is not one \
                     JSON document; dropping them rather than releasing them past the \
                     output guardrail (their text is still scanned)",
                );
            }
            // Nothing else arrived: the whole response was frames that
            // could not be scanned. Dropping them silently would hand
            // the caller an empty 200 with no signal, and there is no
            // scanned content to release — refuse, the same shape the
            // buffer-cap arm above and `/v1/messages` use. A buffer that
            // was empty to begin with is an empty upstream response and
            // is left alone.
            if buf.is_empty() && seal.cut_anything() {
                let usage = held_usage!(&buf);
                crate::quota::commit_answered_attempt(
                    reservation,
                    member_reservation,
                    response_usage_charge(&usage),
                )
                .await;
                let block = crate::error::guardrail_block_error(
                    "response",
                    None,
                    Some(crate::error::TAG_UNSCANNABLE_BODY),
                );
                let guardrail_block_message = crate::attempt::gateway_error_message(&block);
                return Ok(ResponseDispatchSuccess {
                    response: block.into_response(),
                    provider: provider_label,
                    usage: Some(usage),
                    model_id: model_id.to_string(),
                    provider_key_id: provider_key_id.clone(),
                    upstream_model: upstream_model.clone(),
                    routing: RoutingTelemetry::default(),
                    guardrail_blocked: true,
                    guardrail_block_message,
                    usage_handled_by_stream: false,
                    captured_content: captured_prompt.map(|request| request.answered("")),
                    output_redactions: crate::redact::RedactionCounts::new(),
                    output_monitor_hits: Vec::new(),
                });
            }
            let usage = held_usage!(&buf);
            if usage.usage_estimated {
                buf = estimated_usage_into_sse(&buf, &usage.filled());
            }
            crate::quota::commit_answered_attempt(
                reservation,
                member_reservation,
                response_usage_charge(&usage),
            )
            .await;
            let mut output_monitor_hits = Vec::new();
            let mut output_redactions = crate::redact::RedactionCounts::new();
            let unreleased = seal
                .excised
                .iter()
                .map(|text| aisix_guardrails::ScanSegment {
                    text: text.clone(),
                    role: aisix_guardrails::SegmentRole::ScanOnly,
                    in_latest_turn: true,
                    message: aisix_guardrails::MessageRef::default(),
                })
                .collect();
            let verdict = crate::redact::Screening {
                chain,
                dir: crate::redact::Direction::Output,
                model: None,
                signed: Vec::new(),
                unreleased,
                joined: false,
                redactions: &mut output_redactions,
                monitor_hits: &mut output_monitor_hits,
            }
            .run(
                &mut buf,
                |buf, _| {
                    let mut out_text = responses_sse_guardrail_text(buf);
                    // #1100: an excised frame is not released, but a forbidden
                    // literal inside it must still block the response — the
                    // block pass reads raw text, so it can scan a payload
                    // nothing could parse.
                    for payload in &seal.excised {
                        if !out_text.is_empty() {
                            out_text.push('\n');
                        }
                        out_text.push_str(payload);
                    }
                    crate::redact::WholeText::Response(std::borrow::Cow::Owned(
                        synth_chat_response(&upstream_model, out_text),
                    ))
                },
                |g, buf| match crate::redact::redact_responses_sse(g, buf) {
                    Some((rewritten, counts)) => {
                        *buf = rewritten;
                        counts
                    }
                    None => crate::redact::RedactionCounts::new(),
                },
            )
            .await
            .verdict;
            if let aisix_guardrails::GuardrailVerdict::Block {
                reason,
                guardrail_name,
                unavailable,
            } = verdict
            {
                // Per #153 the matched-pattern detail stays in ops logs only.
                tracing::warn!(
                    guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                    guardrail_hook = "output",
                    model = %model.display_name,
                    reason = %reason,
                    "guardrail blocked streaming /v1/responses response",
                );
                // The upstream completed and billed this request. Return the
                // refusal as a successful dispatch envelope so the handler
                // emits the terminal usage + TTFT observation with status
                // 422, matching the cross-provider and non-streaming paths.
                let block = crate::error::guardrail_block_error(
                    "response",
                    guardrail_name.as_deref(),
                    unavailable.as_deref(),
                );
                let guardrail_block_message = crate::attempt::gateway_error_message(&block);
                return Ok(ResponseDispatchSuccess {
                    response: block.into_response(),
                    provider: provider_label,
                    usage: Some(usage),
                    model_id: model_id.to_string(),
                    provider_key_id: provider_key_id.clone(),
                    upstream_model: upstream_model.clone(),
                    routing: RoutingTelemetry::default(),
                    guardrail_blocked: true,
                    guardrail_block_message,
                    usage_handled_by_stream: false,
                    output_redactions: crate::redact::RedactionCounts::new(),
                    output_monitor_hits,
                    captured_content: captured_prompt.map(|request| request.answered("")),
                });
            }
            // A `BufferFull` output chain buffers the whole response and
            // returns it here, never reaching the live relay that splices
            // frame-by-frame — so the same pass runs once over the buffer.
            // Without it, attaching such a guardrail would silently change
            // which model name the caller is told (after masking, so a mask
            // cannot reintroduce the upstream id).
            let buf = crate::model_echo::restamp_sse_buffer(
                &buf,
                requested_model,
                crate::model_echo::responses_snapshot_model,
            );
            {
                let mut finish = aisix_obs::ResponsesFinishObserver::default();
                finish.feed_sse(&buf);
                crate::attribution::note_responses_finish(finish.finish());
            }
            // Content capture (AISIX-Cloud#947): the assembled output text,
            // read from the POST-redaction buffer so masked PII stays masked
            // in the exported content.
            let captured_content = captured_prompt.map(|request| {
                let mut c = aisix_obs::OutputCollector::new(
                    aisix_obs::OutputWire::OpenAiResponses,
                    request.cap,
                );
                c.feed_sse(&buf);
                request
                    .answered(&responses_sse_output_text(&buf))
                    .with_output(Some(c.finish()))
            });
            // After every telemetry read above, which records the
            // upstream's own ids.
            let buf = mark.apply_to_sse_buffer(buf);
            let mut response = axum::response::Response::new(axum::body::Body::from(buf));
            apply_passthrough_headers(&mut response, &headers, request_id);
            return Ok(ResponseDispatchSuccess {
                response,
                provider: provider_label,
                usage: Some(usage),
                model_id: model_id.to_string(),
                provider_key_id: provider_key_id.clone(),
                upstream_model: upstream_model.clone(),
                routing: RoutingTelemetry::default(),
                guardrail_blocked: false,
                guardrail_block_message: String::new(),
                usage_handled_by_stream: false,
                output_redactions,
                output_monitor_hits,
                captured_content,
            });
        }

        // #554: enforce the per-chunk read timeout on the forwarded bytes.
        // When a `stream_timeout` is configured, peek the first byte so a
        // slow/erroring first token fails over before the 200 is committed;
        // without one, forward directly (pre-#554 behavior). A mid-stream
        // stall truncates the forwarded stream (no in-band error frame for
        // an opaque byte passthrough).
        let stream_budget = timeouts.stream;
        let read_timeout = crate::stream_timeout::ReadTimeoutSignal::default();
        let wrapped: std::pin::Pin<
            Box<dyn futures::Stream<Item = reqwest::Result<bytes::Bytes>> + Send>,
        > = Box::pin(crate::stream_timeout::with_read_timeout_bytes(
            upstream_body,
            stream_budget,
            read_timeout.clone(),
        ));
        let released_ttft_ms = fail_open_prefix.is_some().then_some(upstream_ttft_ms);
        let body_stream: std::pin::Pin<
            Box<dyn futures::Stream<Item = reqwest::Result<bytes::Bytes>> + Send>,
        > = if let Some(prefix) = fail_open_prefix {
            Box::pin(
                futures::stream::once(std::future::ready(Ok::<bytes::Bytes, reqwest::Error>(
                    bytes::Bytes::from(prefix),
                )))
                .chain(wrapped),
            )
        } else if timeouts.stream_configured {
            let mut wrapped = wrapped;
            let first_bytes = match wrapped.next().await {
                Some(Ok(b)) => b,
                Some(Err(e)) => {
                    let err = crate::dispatch::reqwest_error_to_bridge(&e, send_started);
                    if let Some((ttl, reason)) =
                        crate::cooldown::decide_cooldown(&err, model.cooldown.as_ref())
                    {
                        state.runtime_status.mark_cooldown(model_id, ttl, reason);
                    }
                    return Err(ProxyError::Bridge(err));
                }
                None => {
                    let err = read_timeout
                        .fired()
                        .unwrap_or(aisix_gateway::BridgeError::StreamAborted);
                    if let Some((ttl, reason)) =
                        crate::cooldown::decide_cooldown(&err, model.cooldown.as_ref())
                    {
                        state.runtime_status.mark_cooldown(model_id, ttl, reason);
                    }
                    return Err(ProxyError::Bridge(err));
                }
            };
            Box::pin(
                futures::stream::once(std::future::ready(Ok::<bytes::Bytes, reqwest::Error>(
                    first_bytes,
                )))
                .chain(wrapped),
            )
        } else {
            wrapped
        };
        let body_stream = if timeouts.stream_configured {
            body_stream
        } else {
            crate::stream_timeout::feed_first_chunk_latency(
                body_stream,
                &state.runtime_status,
                model_id,
                attempt_started,
                |_| true,
            )
        };
        // #808: wrap the verbatim byte stream so the terminal
        // `response.completed` SSE event's `usage` block is parsed in-flight
        // and a UsageEvent is emitted from the stream's Drop guard at
        // end-of-stream (or client-disconnect). Bytes forward unchanged apart
        // from the caller-facing `model` on the snapshot frames — see
        // [`crate::model_echo`]. Pre-#808 this
        // path dropped the event entirely, so every streaming /v1/responses
        // call (e.g. all Codex traffic, which always streams) was invisible
        // to the dashboard Logs and the budget ledger.
        let state_c = state.clone();
        // The chain does not survive into the end-of-stream closure, so
        // clone the audit handle here and read it there — the streaming
        // paths are where an output-hook mask actually lands
        // (AISIX-Cloud#1330 / #1024).
        let audit_c = chain.audit_log();
        let request_id_c = request_id.to_string();
        let model_id_c = model_id.to_string();
        let requested_model_c = requested_model.to_string();
        let provider_key_id_c = provider_key_id.clone();
        let provider_c = provider_label.clone();
        let upstream_model_c = upstream_model.clone();
        let (metric_model, metric_upstream_model) = crate::usage_attr::metric_model_label_pair(
            snapshot,
            requested_model,
            &upstream_model_c,
        );
        let metric_caller = crate::request_metrics::Caller::from_api_key_id(snapshot, api_key_id);
        let metric_model = metric_model.into_owned();
        let metric_upstream_model = metric_upstream_model.into_owned();
        let client_c = client_ctx.clone();
        // #688: carry the reservation into the end-of-stream guard — keys drive
        // post-stream TPM/TPD accounting, the hold keeps the concurrency slot(s)
        // until the stream ends. `take()` leaves the handler's `reservation` as
        // `None` so it won't also `commit_tokens`.
        // Fold this target's model-layer reservation in first (AISIX-Cloud#1087)
        // so the guard covers the member's limits too; `take()` leaves it `None`
        // so the handler won't also commit it.
        if let Some(member) = member_reservation.take() {
            match reservation.as_mut() {
                Some(main) => main.merge(member),
                None => *reservation = Some(member),
            }
        }
        let post_stream_keys = reservation.as_ref().map(|r| r.keys()).unwrap_or_default();
        let tail = StreamTail::new(
            &state.livez,
            (reservation.take().map(|r| r.into_stream_hold()), in_flight),
        );
        let tail_c = tail.clone();
        let limiter_c = std::sync::Arc::clone(&state.limiter);
        // AISIX-Cloud#1010: a monitor-only output chain (EndOfStreamCheck —
        // the only way an output-hook chain reaches this live-forward branch)
        // still gets its end-of-stream scan, so would-block / would-mask
        // observations reach telemetry. `None` without an output hook.
        let eos_scan = (aisix_guardrails::Guardrail::runs_on_output(chain)
            && released_ttft_ms.is_none()
            && window.is_none())
        .then(|| EosOutputScan::new(Arc::clone(&chain_arc), upstream_model.clone()));
        // Token-estimation fallback context (AISIX-Cloud#1074): the closure
        // runs at end-of-stream Drop, so it keeps the wire bytes (a shared
        // `Bytes`, no copy) and parses them only if the upstream never
        // reports usage.
        let estimator_c = crate::token_estimate::Estimator::new(
            &upstream_model,
            crate::headroom::final_prompt(|| {
                crate::token_estimate::PromptInput::ResponsesWire(body_bytes.clone())
            }),
        );
        let parsed_stream = build_responses_passthrough_stream(
            body_stream,
            read_timeout,
            started,
            attempt_started,
            released_ttft_ms,
            content_cap,
            eos_scan,
            requested_model.to_string(),
            mark,
            // Token-estimation fallback (AISIX-Cloud#1074): the stream's
            // guard fills the missing counters BEFORE the TPM accounting and
            // the emit below.
            Some(estimator_c),
            window,
            tail,
            move |usage, out_text, outcome: StreamOutputOutcome| {
                // Streams that reach here are committed 200s — the
                // `!status.is_success()` guard above returned early on errors.
                // #688: apply the terminal token cost to TPM/TPD and release the
                // concurrency hold now the stream has ended (sync analog of the
                // reservation's async `commit_tokens`, which this closure can't await).
                let charge = response_usage_charge(&usage);
                for key in &post_stream_keys {
                    limiter_c.add_tokens_post_stream(key, charge);
                }
                // least_busy: stream over — this target is no longer
                // in-flight.
                tail_c.release();
                if let Some(failure) = &usage.failure {
                    failure.count_against(&state_c, &model_id_c, attempt_started);
                }
                // Content capture (AISIX-Cloud#947): prompt captured up front,
                // output text assembled by the stream wrapper (empty when no
                // exporter wants content).
                let captured_content = captured_prompt.map(|request| request.answered(&out_text));
                let attempt_elapsed = crate::attribution::stream_elapsed(attempt_started);
                // A stream the consumer abandoned mid-flight is reported as
                // 499. An upstream failure after the headers — a transport
                // error, a read timeout, an in-band `error` or
                // `response.failed` event — is recorded as that failure's
                // status and error.
                // A window's refusal bills the upstream tokens but is
                // recorded as a 422 marked guardrail_blocked, as the
                // cross-provider stream records one.
                let guardrail_blocked = outcome.refusal.is_some();
                let terminal_status = crate::attempt::guarded_stream_status(
                    guardrail_blocked,
                    usage.reached_end,
                    usage.failure.as_ref(),
                );
                let snap_c = state_c.snapshot.load();
                let pk_c = ResolvedPk::resolve(&snap_c, &provider_key_id_c);
                // The window's masks join the input-side counts; the
                // end-of-stream scan's (or the windows') monitor observations
                // ride along with the input-side hits (AISIX-Cloud#1010).
                let mut monitor_hits = input_monitor_hits.clone();
                monitor_hits.extend(outcome.hits);
                let mut redactions = input_redactions.clone();
                crate::redact::merge_counts(&mut redactions, outcome.redactions);
                // A stream can outlive several config generations, so the
                // end-of-stream emit reads a FRESH snapshot rather than the
                // one the request started on (#941).
                emit_usage_event(
                    &state_c,
                    &snap_c,
                    &pk_c,
                    &request_id_c,
                    &model_id_c,
                    &requested_model_c,
                    &metric_model,
                    metric_caller.as_caller(),
                    &provider_c,
                    &metric_upstream_model,
                    // The upstream work still happened, so the event is
                    // emitted however the stream ended — only its outcome
                    // differs.
                    terminal_status,
                    // Attempt-scoped: any failed attempt before this one
                    // emitted its own event.
                    attempt_elapsed,
                    &usage,
                    &client_c,
                    {
                        let mut attempt = attempt;
                        if let Some(r) = outcome.refusal.as_ref() {
                            r.apply_to(&mut attempt);
                        } else if let Some(f) = usage.failure.as_ref() {
                            f.apply_to(&mut attempt);
                        }
                        attempt
                    },
                    guardrail_blocked,
                    redactions,
                    monitor_hits,
                    captured_content.as_ref(),
                    /* terminal */ true,
                    /* dispatched */ true,
                    &audit_c,
                );
            },
        );
        let mut response = axum::response::Response::new(axum::body::Body::from_stream(
            crate::sse_keepalive::with_heartbeat(
                Box::pin(parsed_stream),
                crate::sse_keepalive::interval(),
            ),
        ));
        apply_passthrough_headers(&mut response, &headers, request_id);

        Ok(ResponseDispatchSuccess {
            response,
            provider: provider_label,
            // The Drop guard owns the emit; the handler must not double-emit.
            usage: None,
            model_id: model_id.to_string(),
            provider_key_id,
            upstream_model: upstream_model.clone(),
            routing: RoutingTelemetry::default(),
            guardrail_blocked: false,
            guardrail_block_message: String::new(),
            usage_handled_by_stream: true,
            // The Drop guard's emit carries the counts.
            output_redactions: crate::redact::RedactionCounts::new(),
            output_monitor_hits: Vec::new(),
            // The Drop guard's emit carries the captured content too.
            captured_content: None,
        })
    } else {
        let mut json_body: Value =
            crate::dispatch::json_body_within(upstream_resp, buffered_body_deadline, send_started)
                .await
                .and_then(|body| match responses_body_in_band_error(&body) {
                    Some(err) => Err(err),
                    None => Ok(body),
                })
                .map_err(|be| {
                    crate::cooldown::note_failure(
                        &state.runtime_status,
                        model_id,
                        model.cooldown.as_ref(),
                        be,
                    )
                })
                .map_err(ProxyError::Bridge)?;
        crate::attribution::note_upstream_wait_end(true);

        // Extract the upstream-reported usage block for telemetry
        // emission. Pulled here (before the response is moved into
        // `Json::into_response`) so the success struct can carry
        // typed counters rather than re-parsing JSON downstream.
        // Token-estimation fallback (AISIX-Cloud#1074): a count the body's
        // usage leaves out is filled locally, in the record and in the body
        // the client reads. A body with no `usage` object at all becomes a
        // wholly-estimated record instead of None.
        let usage = {
            let u = read_response_answer(
                &json_body,
                &upstream_model,
                body_bytes.clone(),
                || {
                    crate::token_estimate::RateCommit::new(
                        &state.limiter,
                        [reservation.as_ref(), member_reservation.as_ref()],
                        responses_committed_tokens,
                    )
                },
                Some(attempt_started),
                /* estimate */ true,
            )
            .await;
            if u.usage_estimated {
                estimated_usage_into_response(&mut json_body, &u.filled());
            }
            Some(u)
        };
        crate::quota::commit_answered_attempt(
            reservation,
            member_reservation,
            usage
                .as_ref()
                .map_or(aisix_ratelimit::TokenCharge::NONE, response_usage_charge),
        )
        .await;

        // #719: run the output guardrail chain on the assistant's text so a
        // configured output block isn't bypassable by calling /v1/responses
        // (the input half is enforced in `dispatch`). Only when an
        // output-hook guardrail is attached; otherwise this is a no-op.
        let mut output_redactions = crate::redact::RedactionCounts::new();
        let mut output_monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
        if aisix_guardrails::Guardrail::runs_on_output(chain) {
            let verdict = crate::redact::screen_response(
                chain,
                &mut json_body,
                &mut output_redactions,
                &mut output_monitor_hits,
                |body, _| {
                    crate::redact::WholeText::Response(std::borrow::Cow::Owned(
                        synth_chat_response(&upstream_model, responses_output_scan_text(body)),
                    ))
                },
                crate::redact::redact_responses_response,
            )
            .await
            .verdict;
            if let aisix_guardrails::GuardrailVerdict::Block {
                reason,
                guardrail_name,
                unavailable,
            } = verdict
            {
                // Per #153 the matched-pattern detail stays in ops logs only.
                tracing::warn!(
                    guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                    guardrail_hook = "output",
                    model = %model.display_name,
                    reason = %reason,
                    "guardrail blocked /v1/responses response",
                );
                // #543: the provider already billed for this response, so
                // return a 422 body BUT carry the billed `usage` (marked
                // guardrail_blocked) — recording zero tokens would let the
                // customer's ledger underreport spend they were charged for.
                // This is the output analog of chat.rs's UpstreamCharge.
                let block = crate::error::guardrail_block_error(
                    "response",
                    guardrail_name.as_deref(),
                    unavailable.as_deref(),
                );
                let guardrail_block_message = crate::attempt::gateway_error_message(&block);
                return Ok(ResponseDispatchSuccess {
                    response: block.into_response(),
                    provider: provider_label,
                    usage,
                    model_id: model_id.to_string(),
                    provider_key_id: provider_key_id.clone(),
                    upstream_model: upstream_model.clone(),
                    routing: RoutingTelemetry::default(),
                    guardrail_blocked: true,
                    guardrail_block_message,
                    usage_handled_by_stream: false,
                    output_redactions: crate::redact::RedactionCounts::new(),
                    // Hits observed by the blocking check still count.
                    output_monitor_hits,
                    // AISIX-Cloud#1013: the billed-then-blocked event carries
                    // the (post-mask) prompt; the blocked output itself stays
                    // out of the log — blocking it and then archiving it would
                    // defeat the block.
                    captured_content: captured_prompt.map(|request| request.answered("")),
                });
            }
        }

        // Echo the model name the caller addressed, not the id the upstream
        // answered with — the same contract the bridged half of this endpoint
        // already honours, so `/v1/responses` stops answering differently
        // depending on which provider happens to be behind the alias.
        crate::model_echo::restamp_body(&mut json_body, requested_model);

        crate::attribution::note_responses_result(&json_body);
        // Content capture (AISIX-Cloud#947): the assistant's assembled output
        // text, read from the POST-redaction body so masked PII stays masked
        // in the exported content.
        let captured_content = captured_prompt.map(|request| {
            let output = aisix_obs::OutputCollector::from_body(
                aisix_obs::OutputWire::OpenAiResponses,
                request.cap,
                &json_body,
            );
            request
                .answered(&responses_output_text(&json_body))
                .with_output(Some(output))
        });

        crate::headroom::add_wire_usage(aisix_gateway::headroom::Wire::Responses, &mut json_body);
        // Last, after every telemetry read of the body.
        mark.apply_to_body(&mut json_body);
        Ok(ResponseDispatchSuccess {
            response: Json(json_body).into_response(),
            provider: provider_label,
            usage,
            model_id: model_id.to_string(),
            provider_key_id,
            upstream_model,
            routing: RoutingTelemetry::default(),
            guardrail_blocked: false,
            guardrail_block_message: String::new(),
            usage_handled_by_stream: false,
            output_redactions,
            output_monitor_hits,
            captured_content,
        })
    }
}

/// The chat request a Responses body becomes for `model`, a target without a
/// native Responses API. `/v1/responses` sends it and
/// `/v1/responses/input_tokens` counts it.
pub(crate) fn inbound_chat(
    requested_model: &str,
    body: &Value,
    model: &aisix_core::Model,
    provider_key_id: &str,
    envelope_key: Option<&aisix_gateway::reasoning_envelope::EnvelopeKey>,
) -> Result<ChatFormat, ProxyError> {
    // Translated, the body can no longer reach a Responses upstream to be
    // judged there.
    let refuse_unless = |field: &str, expected: &str, valid: fn(&Value) -> bool| match body
        .get(field)
        .filter(|v| !v.is_null())
    {
        Some(v) if !valid(v) => Err(ProxyError::InvalidRequest(format!(
            "invalid {field}: must be {expected}"
        ))),
        _ => Ok(()),
    };
    for field in ["temperature", "top_p"] {
        refuse_unless(field, "a number", Value::is_number)?;
    }
    for field in ["max_output_tokens", "max_tokens"] {
        refuse_unless(
            field,
            "a non-negative integer no larger than 4294967295",
            |v| v.as_u64().is_some_and(|n| u32::try_from(n).is_ok()),
        )?;
    }
    // A rewritten body is a whole-request copy, dropped with this frame.
    let outbound_body = crate::effort_mapping::responses_request(body, model);
    let mut chat = crate::responses_bridge::responses_request_to_chat(
        requested_model,
        outbound_body.as_ref(),
        provider_key_id,
        envelope_key,
    );
    chat.thoughts_requested =
        aisix_gateway::chat::effort_asks_for_thoughts(body.pointer("/reasoning/effort"));
    Ok(chat)
}

/// Dispatch one non-OpenAI target by bridging the Responses-API request
/// through the gateway's canonical [`ChatFormat`] and the provider
/// [`Bridge`](aisix_gateway::Bridge), then re-encoding the response back
/// into the Responses-API shape (#825). This is what lets clients like
/// `codex` — which speak only the OpenAI Responses API — reach an
/// Anthropic (or any other) backend. Mirrors `messages::cross_provider_dispatch`.
#[allow(clippy::too_many_arguments)]
async fn responses_cross_provider_to_target(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    body: &Value,
    // The context tags this attempt's response carries back.
    mark: crate::responses_affinity::ResponseMark,
    model: &aisix_core::Model,
    model_id: &str,
    // Deadlines resolved by the caller across target → group → deployment
    // default (`routing::effective_timeouts`); this fn only applies them.
    timeouts: crate::routing::TimeoutBudget,
    request_id: &str,
    chain: Arc<aisix_guardrails::GuardrailChain>,
    started: Instant,
    // When THIS attempt began — see `responses_to_target`.
    attempt_started: Instant,
    requested_model: &str,
    api_key_id: &str,
    client_ctx: &ClientContext,
    attempt: AttemptInfo,
    reservation: &mut Option<aisix_ratelimit::MultiReservation>,
    // This target's own model-layer reservation (routing dispatch only,
    // AISIX-Cloud#1087). The streaming path folds it into `reservation`
    // before the take below; the non-streaming path leaves it for the
    // handler to commit alongside `reservation`.
    member_reservation: &mut Option<aisix_ratelimit::MultiReservation>,
    // Input-side PII mask counts (#932), merged into the streamed judge
    // path's end-of-stream emit; non-streaming emits happen in the handler.
    input_redactions: crate::redact::RedactionCounts,
    // Input-side monitor hits (AISIX-Cloud#562), same lifecycle as
    // `input_redactions`.
    input_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
) -> Result<ResponseDispatchSuccess, ProxyError> {
    use aisix_gateway::Bridge;

    // Content capture (AISIX-Cloud#947), same contract as the verbatim
    // target: prompt = the client-facing Responses request body
    // (post-#932-redaction), gated on an exporter actually wanting content.
    let content_cap = content_capture_cap(
        snapshot
            .observability_exporters
            .rows()
            .iter()
            .map(|e| &e.value),
    );

    let provider = model
        .provider
        .as_deref()
        .ok_or_else(|| {
            ProxyError::InvalidRequest(format!("model `{requested_model}` has no provider prefix"))
        })?
        .to_string();
    let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;
    // Resolved PK id for per-PK telemetry attribution on the emitted
    // UsageEvent (AISIX-Cloud#867).
    let provider_key_id = pk_entry.id.clone();
    // Reasoning state rides the turn sealed under the environment's key;
    // without one it is not carried.
    let envelope_key = crate::job_ids::envelope_key(state, snapshot);
    let bridge: Arc<dyn Bridge> = crate::dispatch::resolve_chat_bridge(&state.hub, &pk_entry.value)
        .ok_or(ProxyError::ProviderUnavailable)?;

    // Faithful Responses → ChatFormat transform; `chat.model` stays the
    // operator-facing name so the bridge re-resolves the upstream id via
    // `ctx.model.upstream_model()` exactly like chat.rs.
    let chat = inbound_chat(
        requested_model,
        body,
        model,
        &provider_key_id,
        envelope_key.as_ref(),
    )?;
    aisix_gateway::headroom::note_question(&chat);
    // `custom` tools and namespace sub-tools travel upstream as plain
    // function tools, so only the request's own tool list can tell the
    // reply translators which item each of the model's calls goes back as;
    // the request also supplies the settings every Response object echoes.
    let mut reply = crate::responses_bridge::ResponsesReplyContext::from_request(body);
    if let Some(sent) = mark.previous_response_id_sent() {
        reply.echo_previous_response_id(sent);
    }

    let is_stream = chat.is_streaming();
    let mut ctx = crate::dispatch::bridge_ctx(
        request_id,
        model_id,
        Arc::new(model.clone()),
        &provider_key_id,
        Arc::new(pk_entry.value.clone()),
        Some(client_ctx),
    );
    let connect_deadline = if is_stream {
        timeouts.stream
    } else {
        timeouts.request
    };
    if let Some(d) = connect_deadline {
        ctx = ctx.with_deadline(d);
    }
    // See chat.rs: the structured-output tool route answers a streaming
    // request with a non-streaming upstream leg, which is entitled to
    // the end-to-end budget rather than the per-chunk one.
    if is_stream {
        ctx = ctx.with_non_streaming_deadline(timeouts.request);
    }
    let provider_label = provider.to_ascii_lowercase();

    // least_busy: count this target as in-flight for the upstream call
    // (mirrors chat.rs). Non-streaming / error paths drop the guard at
    // function return; the streaming branch moves it into the
    // end-of-stream closure next to `stream_hold`, so the count stays
    // raised for the stream's full lifetime.
    let in_flight = state.runtime_status.begin_in_flight(model_id);

    if is_stream {
        let upstream = bridge
            .chat_stream_cow(std::borrow::Cow::Owned(chat), &ctx)
            .await
            .map_err(|err| {
                if let Some((ttl, reason)) =
                    crate::cooldown::decide_cooldown(&err, model.cooldown.as_ref())
                {
                    state.runtime_status.mark_cooldown(model_id, ttl, reason);
                }
                ProxyError::Bridge(err)
            })?;
        // Serialized once the upstream has answered, not before: a copy made
        // up front would be alive for the whole upstream wait.
        let captured_prompt =
            crate::usage_attr::CapturedRequest::new(content_cap, || captured_request(body));
        // #554: peek the first chunk so a slow/erroring first token fails
        // over before the 200 is committed (when a stream budget is set);
        // the wrapper keeps enforcing the per-chunk read timeout either way.
        let stream_budget = timeouts.stream;
        let upstream = crate::stream_timeout::with_read_timeout(upstream, stream_budget);
        let upstream: aisix_gateway::ChatChunkStream = if timeouts.stream_configured {
            let mut upstream = upstream;
            let first_chunk = match crate::token_estimate::first_chunk_recorded_on_cancel(
                attempt_started,
                crate::token_estimate::RateCommit::new(
                    &state.limiter,
                    [reservation.as_ref(), member_reservation.as_ref()],
                    responses_committed_tokens,
                ),
                upstream.next(),
            )
            .await
            {
                Some(Ok(chunk)) => chunk,
                Some(Err(err)) => {
                    if let Some((ttl, reason)) =
                        crate::cooldown::decide_cooldown(&err, model.cooldown.as_ref())
                    {
                        state.runtime_status.mark_cooldown(model_id, ttl, reason);
                    }
                    return Err(ProxyError::Bridge(err));
                }
                None => {
                    let err = aisix_gateway::BridgeError::StreamAborted;
                    if let Some((ttl, reason)) =
                        crate::cooldown::decide_cooldown(&err, model.cooldown.as_ref())
                    {
                        state.runtime_status.mark_cooldown(model_id, ttl, reason);
                    }
                    return Err(ProxyError::Bridge(err));
                }
            };
            Box::pin(
                futures::stream::once(std::future::ready(Ok::<_, aisix_gateway::BridgeError>(
                    first_chunk,
                )))
                .chain(upstream),
            )
        } else {
            crate::stream_timeout::feed_first_chunk_latency(
                upstream,
                &state.runtime_status,
                model_id,
                attempt_started,
                |_| true,
            )
        };
        // Health tracks the concrete resolved target, not the (possibly
        // group-alias) requested model — matching the non-streaming branch.
        state.health.record_success(&model.display_name);
        state.runtime_status.mark_healthy(model_id);

        let response_id = mark.response_id(format!("resp_{}", Uuid::new_v4().simple()));
        let created_at = chrono::Utc::now().timestamp();
        let encoder = crate::responses_bridge::ResponsesSseEncoder::new(
            response_id,
            requested_model,
            created_at,
            reply,
        )
        .with_provider_key(&provider_key_id)
        .with_envelope_key(envelope_key.clone());
        // Only an output-hook guardrail needs the streamed response text.
        // When attached with a hold-back policy (any block-capable chain),
        // the bridge holds the output until it scans clean (#719 secure
        // default): window by window under `Window`, the whole response
        // under `BufferFull`, capped the same way the verbatim path is so a
        // huge response can't OOM the gateway. A
        // monitor-only chain resolves to EndOfStreamCheck — it can never
        // block, so the bridge forwards live and scans at end-of-stream for
        // observation only (AISIX-Cloud#1010).
        let output_guardrail = (!chain.is_empty()
            && aisix_guardrails::Guardrail::runs_on_output(chain.as_ref()))
        .then(|| chain.clone());
        let output_policy = aisix_guardrails::Guardrail::stream_output_policy(chain.as_ref());
        let hold_back = output_policy.holds_back();
        let (max_buffer_bytes, on_exceeded_fail_open) = output_policy
            .hold_cap()
            .unwrap_or((aisix_guardrails::DEFAULT_STREAM_OUTPUT_BUFFER_BYTES, false));

        let state_c = state.clone();
        // The chain does not survive into the end-of-stream closure, so
        // clone the audit handle here and read it there — the streaming
        // paths are where an output-hook mask actually lands
        // (AISIX-Cloud#1330 / #1024).
        let audit_c = chain.audit_log();
        let request_id_c = request_id.to_string();
        let model_id_c = model_id.to_string();
        let requested_model_c = requested_model.to_string();
        let provider_key_id_c = provider_key_id.clone();
        let provider_c = provider_label.clone();
        let upstream_model_c = model.upstream_model().unwrap_or("unknown").to_string();
        let (metric_model, metric_upstream_model) = crate::usage_attr::metric_model_label_pair(
            snapshot,
            requested_model,
            &upstream_model_c,
        );
        let metric_caller = crate::request_metrics::Caller::from_api_key_id(snapshot, api_key_id);
        let metric_model = metric_model.into_owned();
        let metric_upstream_model = metric_upstream_model.into_owned();
        let client_c = client_ctx.clone();
        let attempt_c = attempt.clone();
        // #688: carry the reservation into the end-of-stream guard — keys drive
        // post-stream TPM/TPD accounting, the hold keeps the concurrency slot(s)
        // until the stream ends. `take()` leaves the handler's `reservation` as
        // `None` so it won't also `commit_tokens`.
        // Fold this target's model-layer reservation in first (AISIX-Cloud#1087)
        // so the guard covers the member's limits too; `take()` leaves it `None`
        // so the handler won't also commit it.
        if let Some(member) = member_reservation.take() {
            match reservation.as_mut() {
                Some(main) => main.merge(member),
                None => *reservation = Some(member),
            }
        }
        let post_stream_keys = reservation.as_ref().map(|r| r.keys()).unwrap_or_default();
        let tail = StreamTail::new(
            &state.livez,
            (reservation.take().map(|r| r.into_stream_hold()), in_flight),
        );
        let tail_c = tail.clone();
        let limiter_c = std::sync::Arc::clone(&state.limiter);
        // Token-estimation fallback context (AISIX-Cloud#1074): the request
        // body is copied because the stream owns it until an end-of-stream
        // Drop. Tokenized only if the bridged upstream never reports usage.
        let estimator = crate::token_estimate::Estimator::new(
            model.upstream_model().unwrap_or("unknown"),
            crate::headroom::final_prompt(|| {
                crate::token_estimate::PromptInput::responses_text(body)
            }),
        );
        let sse_body = crate::responses_bridge::build_responses_bridge_stream(
            upstream,
            encoder,
            started,
            attempt_started,
            output_guardrail,
            hold_back,
            max_buffer_bytes,
            on_exceeded_fail_open,
            requested_model.to_string(),
            content_cap,
            Some(estimator),
            tail,
            move |comp| {
                // #688: apply the terminal token cost to TPM/TPD and release the
                // concurrency hold now the stream has ended (sync analog of the
                // reservation's async `commit_tokens`). Tokens count even on an
                // output-guardrail block — the upstream still billed them.
                let streamed_tokens = crate::chat::cache_inclusive_total(
                    u64::from(comp.upstream_total_tokens.unwrap_or(0)),
                    comp.prompt_tokens,
                    comp.completion_tokens,
                    comp.cache_creation_tokens,
                    comp.cache_read_tokens,
                );
                let charge =
                    aisix_ratelimit::TokenCharge::new(streamed_tokens, comp.usage_estimated);
                for key in &post_stream_keys {
                    limiter_c.add_tokens_post_stream(key, charge);
                }
                // least_busy: stream over — this target is no longer
                // in-flight.
                tail_c.release();
                if let Some(failure) = &comp.failure {
                    failure.count_against(&state_c, &model_id_c, attempt_started);
                }
                let usage = ResponseUsage {
                    reached_end: comp.reached_end,
                    prompt_tokens: comp.prompt_tokens,
                    completion_tokens: comp.completion_tokens,
                    usage_reported: comp.usage_reported,
                    estimated_counts: comp.estimated_counts,
                    reasoning_tokens: comp.reasoning_tokens,
                    cached_prompt_tokens: comp.cached_prompt_tokens,
                    cache_write_tokens: comp.cache_write_tokens,
                    modality: comp.modality,
                    cache_creation_ttl: comp.cache_creation_ttl,
                    cache_creation_tokens: comp.cache_creation_tokens,
                    cache_read_tokens: comp.cache_read_tokens,
                    upstream_total_tokens: comp.upstream_total_tokens.unwrap_or(0),
                    reasoning_folded_into_completion: comp.reasoning_folded_into_completion,
                    usage_estimated: comp.usage_estimated,
                    upstream_ttft_ms: comp.upstream_ttft_ms,
                    downstream_latency_ms: comp.downstream_latency_ms,
                    provider_request_id: comp.provider_request_id,
                    provider_model_version: comp.provider_model_version,
                    service_tier: comp.service_tier,
                    failure: comp.failure.clone(),
                };
                // A clean stream is a committed 200; an output-guardrail block
                // (or fail-closed overflow) bills the upstream tokens but is
                // recorded as a 422 marked guardrail_blocked, matching the
                // non-streaming path so the Blocked tab + ledger see it. An
                // abandoned stream is a 499, one an upstream failure ended
                // carries that failure's status and error.
                let status = crate::attempt::guarded_stream_status(
                    comp.guardrail_blocked,
                    comp.reached_end,
                    comp.failure.as_ref(),
                );
                let mut attempt_c = attempt_c;
                if let Some(r) = comp.refusal.as_ref() {
                    r.apply_to(&mut attempt_c);
                } else if let Some(f) = comp.failure.as_ref().filter(|_| !comp.guardrail_blocked) {
                    f.apply_to(&mut attempt_c);
                }
                // Content capture (AISIX-Cloud#947): prompt captured up front,
                // response assembled across the bridged stream into
                // `comp.response_text` (empty when no exporter wants content
                // or when the response was blocked before release; a window
                // hold's refused stream still reports what went out).
                let captured_content = captured_prompt
                    .filter(|_| !comp.guardrail_blocked || comp.capture_refused)
                    .map(|request| request.answered(&comp.response_text));
                let attempt_elapsed = crate::attribution::stream_elapsed(attempt_started);
                let snap_c = state_c.snapshot.load();
                let pk_c =
                    ResolvedPk::resolve(&snap_c, &provider_key_id_c).for_attempt(&model_id_c);
                // A stream can outlive several config generations, so the
                // end-of-stream emit reads a FRESH snapshot rather than the
                // one the request started on (#941).
                emit_usage_event(
                    &state_c,
                    &snap_c,
                    &pk_c,
                    &request_id_c,
                    &model_id_c,
                    &requested_model_c,
                    &metric_model,
                    metric_caller.as_caller(),
                    &provider_c,
                    &metric_upstream_model,
                    status,
                    // Attempt-scoped — see the sibling verbatim path.
                    attempt_elapsed,
                    &usage,
                    &client_c,
                    attempt_c,
                    comp.guardrail_blocked,
                    // #932: input-side counts merged with the hold-back
                    // release's output-side counts.
                    {
                        let mut merged = input_redactions.clone();
                        crate::redact::merge_counts(&mut merged, comp.redacted_entity_counts);
                        merged
                    },
                    {
                        let mut merged = input_monitor_hits.clone();
                        merged.extend(comp.monitor_hits);
                        merged
                    },
                    captured_content.as_ref(),
                    /* terminal */ true,
                    /* dispatched */ true,
                    &audit_c,
                );
            },
        );
        let mut response = axum::response::Response::new(sse_body);
        response.headers_mut().insert(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        response.headers_mut().insert(
            axum::http::header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache"),
        );
        if let Ok(hv) = HeaderValue::from_str(request_id) {
            response
                .headers_mut()
                .insert(HeaderName::from_static("x-aisix-request-id"), hv);
        }
        return Ok(ResponseDispatchSuccess {
            response,
            provider: provider_label,
            usage: None,
            model_id: model_id.to_string(),
            provider_key_id,
            upstream_model: model.upstream_model().unwrap_or("unknown").to_string(),
            routing: RoutingTelemetry::default(),
            guardrail_blocked: false,
            guardrail_block_message: String::new(),
            usage_handled_by_stream: true,
            // The stream's end-of-stream emit carries the counts.
            output_redactions: crate::redact::RedactionCounts::new(),
            output_monitor_hits: Vec::new(),
            // The stream's end-of-stream emit carries the captured content.
            captured_content: None,
        });
    }

    // Non-streaming.
    let mut resp = bridge
        .chat_cow(std::borrow::Cow::Owned(chat), &ctx)
        .await
        .map_err(|err| {
            if let Some((ttl, reason)) =
                crate::cooldown::decide_cooldown(&err, model.cooldown.as_ref())
            {
                state.runtime_status.mark_cooldown(model_id, ttl, reason);
            }
            ProxyError::Bridge(err)
        })?;
    crate::attribution::note_upstream_wait_end(true);
    // Serialized once the upstream has answered, not before: a copy made
    // up front would be alive for the whole upstream wait.
    let captured_prompt =
        crate::usage_attr::CapturedRequest::new(content_cap, || captured_request(body));
    state.health.record_success(&model.display_name);
    state.runtime_status.mark_healthy(model_id);

    let usage = {
        let mut u = ResponseUsage {
            // Non-streaming: the response was received in full or this code
            // would not run.
            reached_end: true,
            prompt_tokens: resp.usage.prompt_tokens,
            completion_tokens: resp.usage.completion_tokens,
            usage_reported: resp.usage.reported,
            estimated_counts: Default::default(),
            reasoning_tokens: resp.usage.reasoning_tokens,
            cached_prompt_tokens: resp.usage.cached_prompt_tokens,
            cache_write_tokens: resp.usage.cache_write_tokens,
            modality: resp.usage.modality,
            cache_creation_ttl: resp.usage.cache_creation_ttl,
            cache_creation_tokens: resp.usage.cache_creation_tokens,
            cache_read_tokens: resp.usage.cache_read_tokens,
            upstream_total_tokens: resp.usage.upstream_total_tokens,
            reasoning_folded_into_completion: resp.usage.reasoning_folded_into_completion,
            usage_estimated: false,
            upstream_ttft_ms: 0,
            downstream_latency_ms: 0,
            // The bridged upstream's own id, not the `resp_…` re-encoded
            // below — that one is minted here and means nothing to the
            // provider (AISIX-Cloud#1289).
            provider_request_id: crate::usage_attr::sanitize_provider_response_id(&resp.id),
            provider_model_version: resp.model.clone(),
            service_tier: resp.service_tier.as_ref().map(|t| t.as_str().to_owned()),
            failure: None,
        };
        // Token-estimation fallback (AISIX-Cloud#1074): fill counters the
        // bridged upstream never reported, and carry the SAME numbers into
        // the Responses JSON re-encoded below. The client-visible usage and
        // the usage record are one number: a caller told `output_tokens: 0`
        // for a response it can read the text of has no way to reconcile
        // that with what the dashboard bills. The estimate is reported in
        // the ordinary usage shape — there is no client-facing marker
        // saying it was estimated.
        if u.has_missing_count() {
            let est = crate::token_estimate::Estimator::new(
                model.upstream_model().unwrap_or("unknown"),
                crate::headroom::final_prompt(|| {
                    crate::token_estimate::PromptInput::Responses(body.clone())
                }),
            );
            let filled = crate::token_estimate::fill_missing_recorded(
                est,
                u.usage_stats(),
                Some(crate::chat::estimation_output_text(&resp)),
                || {
                    crate::token_estimate::RateCommit::new(
                        &state.limiter,
                        [reservation.as_ref(), member_reservation.as_ref()],
                        responses_committed_tokens,
                    )
                },
                Some(attempt_started),
            )
            .await;
            if filled.estimated {
                u.apply_estimate(&filled);
                resp.usage.prompt_tokens = filled.prompt_tokens;
                resp.usage.completion_tokens = filled.completion_tokens;
                // A total the upstream reported beside a missing counter
                // no longer adds up once that counter is filled; zeroing it
                // makes the projection derive prompt + completion, the
                // same arithmetic it uses when no total was reported.
                resp.usage.total_tokens = 0;
            }
        }
        u
    };
    crate::quota::commit_answered_attempt(
        reservation,
        member_reservation,
        response_usage_charge(&usage),
    )
    .await;

    // The provider broke off mid-answer. Not retried or failed over: the
    // upstream answered, and billed it.
    if let Some(failure) = resp.failure() {
        let failed = Some(crate::attempt::StreamFailure::from_bridge(&failure));
        let error = ProxyError::Bridge(failure);
        if let Some(request) = &captured_prompt {
            request.note_for_failure();
        }
        crate::usage_attr::note_client_error(snapshot, &error);
        return Ok(ResponseDispatchSuccess {
            response: error.into_response(),
            provider: provider_label,
            usage: Some(ResponseUsage {
                failure: failed,
                ..usage
            }),
            model_id: model_id.to_string(),
            provider_key_id,
            upstream_model: model.upstream_model().unwrap_or("unknown").to_string(),
            routing: RoutingTelemetry::default(),
            guardrail_blocked: false,
            guardrail_block_message: String::new(),
            usage_handled_by_stream: false,
            output_redactions: crate::redact::RedactionCounts::new(),
            output_monitor_hits: Vec::new(),
            captured_content: None,
        });
    }

    // #719: run output guardrails on the bridged response before re-encoding
    // it as Responses JSON — the assistant text + tool calls are
    // client-visible output, scanned the same way /v1/chat/completions does.
    let mut output_redactions = crate::redact::RedactionCounts::new();
    let mut output_monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    if aisix_guardrails::Guardrail::runs_on_output(chain.as_ref()) {
        if let Some(calls) = resp.message.extra.get_mut("tool_calls") {
            reply.mark_custom_calls(calls);
        }
        let verdict = crate::redact::screen_response(
            chain.as_ref(),
            &mut resp,
            &mut output_redactions,
            &mut output_monitor_hits,
            crate::redact::chat_response_whole_text,
            crate::redact::redact_chat_response,
        )
        .await
        .verdict;
        if let aisix_guardrails::GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } = verdict
        {
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "output",
                model = %requested_model,
                reason = %reason,
                "guardrail blocked /v1/responses (cross-provider) response",
            );
            // #543: the upstream already billed — return the 422 body but
            // carry the billed usage (marked guardrail_blocked) so the
            // ledger doesn't underreport spend.
            let block = crate::error::guardrail_block_error(
                "response",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            );
            let guardrail_block_message = crate::attempt::gateway_error_message(&block);
            return Ok(ResponseDispatchSuccess {
                response: block.into_response(),
                provider: provider_label,
                usage: Some(usage),
                model_id: model_id.to_string(),
                provider_key_id: provider_key_id.clone(),
                upstream_model: model.upstream_model().unwrap_or("unknown").to_string(),
                routing: RoutingTelemetry::default(),
                guardrail_blocked: true,
                guardrail_block_message,
                usage_handled_by_stream: false,
                output_redactions: crate::redact::RedactionCounts::new(),
                // Hits observed by the blocking check still count.
                output_monitor_hits,
                // AISIX-Cloud#1013: the billed-then-blocked event carries
                // the (post-mask) prompt; the blocked output itself stays
                // out of the log — blocking it and then archiving it would
                // defeat the block.
                captured_content: captured_prompt.map(|request| request.answered("")),
            });
        }
    }

    if aisix_gateway::headroom::is_active() {
        if let Some(prior) = crate::attribution::headroom_usage() {
            resp.usage = crate::headroom::combine_client_usage(&resp.usage, &prior);
        }
    }
    let created_at = chrono::Utc::now().timestamp();
    let mut json_body = crate::responses_bridge::chat_response_to_responses_json(
        &resp,
        requested_model,
        created_at,
        &reply,
        &provider_key_id,
        envelope_key.as_ref(),
    );
    crate::attribution::note_responses_result(&json_body);
    // Content capture (AISIX-Cloud#947): the client-visible Responses JSON
    // (post-redaction) is the source, so the exported text matches what the
    // caller received.
    let captured_content = captured_prompt.map(|request| {
        let output = aisix_obs::OutputCollector::from_body(
            aisix_obs::OutputWire::OpenAiResponses,
            request.cap,
            &json_body,
        );
        request
            .answered(&responses_output_text(&json_body))
            .with_output(Some(output))
    });
    mark.apply_to_body(&mut json_body);
    let mut response = Json(json_body).into_response();
    if let Ok(hv) = HeaderValue::from_str(request_id) {
        response
            .headers_mut()
            .insert(HeaderName::from_static("x-aisix-request-id"), hv);
    }
    Ok(ResponseDispatchSuccess {
        response,
        provider: provider_label,
        usage: Some(usage),
        model_id: model_id.to_string(),
        provider_key_id,
        upstream_model: model.upstream_model().unwrap_or("unknown").to_string(),
        routing: RoutingTelemetry::default(),
        guardrail_blocked: false,
        guardrail_block_message: String::new(),
        usage_handled_by_stream: false,
        output_redactions,
        output_monitor_hits,
        captured_content,
    })
}

/// The request a bridged attempt captures for content export: the client's
/// body without the carried-state envelopes it replays, which are opaque
/// state rather than prompt.
pub(crate) fn captured_request(body: &Value) -> String {
    let stripped = crate::responses_affinity::strip_state_envelopes(body);
    serde_json::to_string(stripped.as_ref().unwrap_or(body)).unwrap_or_default()
}

/// The usage record of a held-back stream, read off what of it is in `buf`:
/// a count its terminal event left out, or that never came, is estimated
/// from `request` and the text that did.
async fn held_stream_usage(
    buf: &[u8],
    upstream_model: &str,
    request: &bytes::Bytes,
    rate: impl FnOnce() -> Option<crate::token_estimate::RateCommit>,
    attempt_started: Instant,
) -> ResponseUsage {
    let mut usage = responses_sse_usage(buf).unwrap_or_default();
    // The usage gate is independent of the id: a stream whose terminal frame
    // reported no usage still names the upstream call it was
    // (AISIX-Cloud#1289).
    if usage.provider_request_id.is_empty() {
        usage.provider_request_id = responses_sse_provider_request_id(buf);
    }
    if usage.has_missing_count() {
        let est = crate::token_estimate::Estimator::new(
            upstream_model,
            crate::headroom::final_prompt(|| {
                crate::token_estimate::PromptInput::ResponsesWire(request.clone())
            }),
        );
        let filled = crate::token_estimate::fill_missing_recorded(
            est,
            usage.usage_stats(),
            Some(responses_sse_estimate_text(buf)),
            rate,
            Some(attempt_started),
        )
        .await;
        if filled.estimated {
            usage.apply_estimate(&filled);
        }
    }
    usage
}

/// Pull the usage counters out of a Responses-API response object. `None`
/// when it carries no `usage` object; otherwise each count is taken as
/// reported, and `usage_reported` says which ones the upstream left out, for
/// the caller to estimate (AISIX-Cloud#1074). Spec:
/// <https://platform.openai.com/docs/api-reference/responses/object>
///
/// What the image tool spent is noted on the request as well.
fn extract_response_usage(body: &Value) -> Option<ResponseUsage> {
    crate::attribution::note_image_tool_usage(body);
    let usage = body.get("usage").filter(|u| u.is_object())?;
    let count = |key: &str| usage.get(key).and_then(Value::as_u64).map(|n| n as u32);
    let (prompt_tokens, completion_tokens) = (count("input_tokens"), count("output_tokens"));
    let reasoning_tokens = usage
        .get("output_tokens_details")
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    let cached_prompt_tokens = usage
        .get("input_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    let cache_write_tokens = usage
        .pointer("/input_tokens_details/cache_write_tokens")
        .and_then(Value::as_u64)
        .map(|n| n.min(u32::MAX as u64) as u32);
    let upstream_total_tokens = usage
        .get("total_tokens")
        .and_then(Value::as_u64)
        .map_or(0, |n| n.min(u32::MAX as u64) as u32);
    Some(ResponseUsage {
        // Parsed from a fully buffered response body, so by definition the
        // response was delivered in full.
        reached_end: true,
        prompt_tokens: prompt_tokens.unwrap_or(0),
        completion_tokens: completion_tokens.unwrap_or(0),
        usage_reported: aisix_gateway::ReportedCounts {
            prompt: prompt_tokens.is_some(),
            completion: completion_tokens.is_some(),
        },
        usage_estimated: false,
        estimated_counts: Default::default(),
        reasoning_tokens,
        cached_prompt_tokens,
        cache_write_tokens,
        modality: aisix_gateway::ModalityTokens::from_openai_details(
            usage.get("input_tokens_details"),
            usage.get("output_tokens_details"),
        ),
        cache_creation_ttl: aisix_gateway::CacheCreationTtl::from_openai_cache_write_details(
            usage.pointer("/input_tokens_details/cache_write_tokens_details"),
        ),
        // OpenAI verbatim path: no Anthropic-style cache counters.
        cache_creation_tokens: 0,
        cache_read_tokens: 0,
        upstream_total_tokens,
        reasoning_folded_into_completion: 0,
        // Carried across by the caller (`drain_responses_sse_frames`), which
        // measured these before this terminal frame arrived.
        upstream_ttft_ms: 0,
        downstream_latency_ms: 0,
        // `resp_…` straight off the upstream's own response object
        // (AISIX-Cloud#1289). On the streaming path the caller carries the
        // id it saw on an earlier frame across this replacement, so an
        // upstream that only stamps it on `response.created` still records.
        provider_request_id: crate::usage_attr::provider_response_id(body),
        provider_model_version: response_model(body),
        service_tier: response_service_tier(body),
        failure: None,
    })
}

/// Write an estimate into the `usage` of a Response object the client reads,
/// so it reports the counts its usage record carries: the counts the
/// upstream reported stand, the ones it left out are filled, and the total
/// is recomputed as input + output, since one reported beside a missing
/// count does not add up once that count is filled. An answer that failed or
/// has not finished owes no usage, so it keeps what the upstream sent.
fn estimated_usage_into_response(response: &mut Value, filled: &crate::token_estimate::Filled) {
    let Some(response) = response.as_object_mut() else {
        return;
    };
    if matches!(
        response.get("status").and_then(Value::as_str),
        Some("failed" | "cancelled" | "queued" | "in_progress")
    ) {
        return;
    }
    let usage = response
        .entry("usage")
        .or_insert_with(|| Value::Object(Default::default()));
    if !usage.is_object() {
        *usage = Value::Object(Default::default());
    }
    let Some(usage) = usage.as_object_mut() else {
        return;
    };
    if filled.counts.prompt {
        usage.insert("input_tokens".into(), filled.prompt_tokens.into());
    }
    if filled.counts.completion {
        usage.insert("output_tokens".into(), filled.completion_tokens.into());
    }
    let count = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
    let total = count("input_tokens") + count("output_tokens");
    usage.insert("total_tokens".into(), total.into());
}

/// [`estimated_usage_into_response`] on the terminal event of a streamed
/// Responses document; every other frame is left as the upstream sent it.
fn estimated_usage_into_sse(buf: &[u8], filled: &crate::token_estimate::Filled) -> Vec<u8> {
    crate::model_echo::splice_sse_buffer(buf, |payload| {
        let mut event: Value = serde_json::from_slice(payload).ok()?;
        if !is_terminal_response_event(&event) {
            return None;
        }
        estimated_usage_into_response(event.get_mut("response")?, filled);
        serde_json::to_vec(&event).ok()
    })
}

/// The model a Response object says answered; empty when it does not say.
fn response_model(response: &Value) -> String {
    response
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

/// A Response object's top-level `service_tier` — the tier the upstream
/// actually served on, which can differ from the one requested.
fn response_service_tier(response: &Value) -> Option<String> {
    response
        .get("service_tier")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// The served tier a terminal Responses stream event reports, whether or
/// not it carries usage. Only a terminal snapshot is read: the earlier ones
/// (`response.created`, `response.in_progress`) can still name the tier the
/// request asked for, such as `auto`.
fn terminal_response_service_tier(event: &Value) -> Option<String> {
    matches!(
        event.get("type").and_then(Value::as_str),
        Some("response.completed" | "response.incomplete" | "response.failed")
    )
    .then(|| event.get("response").and_then(response_service_tier))
    .flatten()
}

/// Pull usage out of one parsed Responses-API SSE event if it is a terminal
/// event that carries the authoritative `usage` block (#808). The full usage
/// rides `response.completed`, and **also `response.incomplete` /
/// `response.failed`** which fire on `max_output_tokens` truncation or
/// cancellation — billing those keeps streaming parity with non-streaming.
/// The `usage` lives under the nested `response` object (unlike the
/// non-streaming body where it is top-level), so the same `extract_response_usage`
/// gate is applied to `json.response`.
/// <https://platform.openai.com/docs/api-reference/responses-streaming>
fn parse_responses_terminal_usage(json: &Value) -> Option<ResponseUsage> {
    is_terminal_response_event(json)
        .then(|| json.get("response").and_then(extract_response_usage))
        .flatten()
}

pub(crate) fn is_terminal_response_event(json: &Value) -> bool {
    matches!(
        json.get("type").and_then(|t| t.as_str()),
        Some("response.completed" | "response.incomplete" | "response.failed")
    )
}

impl ResponseUsage {
    /// Whether the upstream left the prompt or the completion count out.
    fn has_missing_count(&self) -> bool {
        self.usage_reported
            .prompt_tokens(self.prompt_tokens)
            .is_none()
            || self
                .usage_reported
                .completion_tokens(self.completion_tokens)
                .is_none()
    }

    /// The estimate applied, as [`Self::apply_estimate`] took it.
    fn filled(&self) -> crate::token_estimate::Filled {
        crate::token_estimate::Filled {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            estimated: self.usage_estimated,
            counts: self.estimated_counts,
        }
    }

    fn apply_estimate(&mut self, filled: &crate::token_estimate::Filled) {
        self.prompt_tokens = filled.prompt_tokens;
        self.completion_tokens = filled.completion_tokens;
        self.usage_estimated = true;
        self.estimated_counts = filled.counts;
    }

    fn usage_stats(&self) -> aisix_gateway::UsageStats {
        aisix_gateway::UsageStats {
            cached_prompt_tokens: self.cached_prompt_tokens,
            cache_write_tokens: self.cache_write_tokens,
            modality: self.modality,
            cache_creation_ttl: self.cache_creation_ttl,
            reasoning_tokens: self.reasoning_tokens,
            cache_creation_tokens: self.cache_creation_tokens,
            cache_read_tokens: self.cache_read_tokens,
            upstream_total_tokens: self.upstream_total_tokens,
            reasoning_folded_into_completion: self.reasoning_folded_into_completion,
            reported: self.usage_reported,
            ..aisix_gateway::UsageStats::new(self.prompt_tokens, self.completion_tokens)
        }
    }
}

/// The token cost a non-streamed `/v1/responses` call commits to its
/// rate-limit layers for `usage`.
fn responses_committed_tokens(usage: &aisix_gateway::UsageStats) -> u64 {
    crate::chat::cache_inclusive_total(
        u64::from(usage.upstream_total_tokens),
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.cache_creation_tokens,
        usage.cache_read_tokens,
    )
}

/// [`responses_committed_tokens`] for an attempt's recorded usage.
fn response_usage_charge(usage: &ResponseUsage) -> aisix_ratelimit::TokenCharge {
    aisix_ratelimit::TokenCharge::new(
        crate::chat::cache_inclusive_total(
            u64::from(usage.upstream_total_tokens),
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.cache_creation_tokens,
            usage.cache_read_tokens,
        ),
        usage.usage_estimated,
    )
}

/// A buffered Response object's usage record. A count its `usage` leaves out
/// is estimated from `request`, the body the upstream was sent.
async fn read_response_answer(
    answer: &Value,
    upstream_model: &str,
    request: bytes::Bytes,
    rate: impl FnOnce() -> Option<crate::token_estimate::RateCommit>,
    attempt_started: Option<Instant>,
    estimate: bool,
) -> ResponseUsage {
    let mut u = extract_response_usage(answer).unwrap_or_default();
    u.failure = failed_response_in_band_error(answer)
        .as_ref()
        .map(crate::attempt::StreamFailure::from_bridge);
    // `extract_response_usage` returns None on a body with no `usage`
    // object, which would drop a perfectly good top-level `id`
    // (AISIX-Cloud#1289).
    if u.provider_request_id.is_empty() {
        u.provider_request_id = crate::usage_attr::provider_response_id(answer);
    }
    if u.provider_model_version.is_empty() {
        u.provider_model_version = response_model(answer);
    }
    if u.service_tier.is_none() {
        u.service_tier = response_service_tier(answer);
    }
    if estimate && u.has_missing_count() {
        let est = crate::token_estimate::Estimator::new(
            upstream_model,
            crate::headroom::final_prompt(|| {
                crate::token_estimate::PromptInput::ResponsesWire(request)
            }),
        );
        let filled = crate::token_estimate::fill_missing_recorded(
            est,
            u.usage_stats(),
            Some(responses_estimate_text(answer)),
            rate,
            attempt_started,
        )
        .await;
        if filled.estimated {
            u.apply_estimate(&filled);
        }
    }
    u
}

impl ResponseUsage {
    fn into_record(self, finish: Option<&'static str>) -> crate::token_estimate::AnswerRecord {
        let usage = self.usage_stats();
        crate::token_estimate::AnswerRecord {
            charged_tokens: responses_committed_tokens(&usage),
            usage,
            usage_estimated: self.usage_estimated,
            estimated_counts: self.estimated_counts,
            provider_request_id: self.provider_request_id,
            finish_reason: finish.unwrap_or_default().to_owned(),
            service_tier: self.service_tier,
            provider_model_version: self.provider_model_version,
        }
    }
}

/// [`crate::attribution::note_image_tool_request`] for a relayed `request`,
/// read only when `answer` used the image tool and leaves its model out.
fn note_relayed_image_tool(answer: &Value, request: &[u8]) {
    if answer.pointer("/tool_usage/image_gen").is_some()
        && crate::hosted_tools::image_tool_model(answer).is_none()
    {
        if let Ok(request) = serde_json::from_slice::<Value>(request) {
            crate::attribution::note_image_tool_request(&request);
        }
    }
}

/// This endpoint's record of a buffered answer a passthrough route relays.
/// `call` is `None` where a missing count must stay missing.
pub(crate) async fn read_relayed_answer(
    answer: &Value,
    call: Option<crate::token_estimate::RelayedCall<'_>>,
) -> crate::token_estimate::AnswerRecord {
    if let Some(call) = call {
        note_relayed_image_tool(answer, call.request);
    }
    read_response_answer(
        answer,
        call.map_or("", |call| call.model),
        call.map(|call| call.request.clone()).unwrap_or_default(),
        || call.and_then(|call| call.rate(responses_committed_tokens)),
        call.map(|call| call.attempt_started),
        call.is_some(),
    )
    .await
    .into_record(aisix_obs::responses_finish_reason(answer))
}

/// This endpoint's reading of a stream a passthrough route relays.
pub(crate) struct ResponsesStreamReader {
    request: bytes::Bytes,
    usage: Option<ResponseUsage>,
    capture: SseTextCapture,
    finish: Option<&'static str>,
    estimate: crate::token_estimate::StreamEstimate,
}

impl ResponsesStreamReader {
    pub(crate) fn new(model: &str, request: bytes::Bytes) -> Self {
        let prompt = crate::token_estimate::PromptInput::ResponsesWire(request.clone());
        Self {
            request,
            usage: None,
            capture: SseTextCapture::new(crate::token_estimate::OUTPUT_ACCUMULATION_CAP),
            finish: None,
            estimate: crate::token_estimate::StreamEstimate::new(Some(
                crate::token_estimate::Estimator::new(model, prompt),
            )),
        }
    }
}

#[async_trait::async_trait]
impl crate::token_estimate::StreamReader for ResponsesStreamReader {
    fn observe(&mut self, event: &Value) -> bool {
        if let Some(answer) = event
            .get("response")
            .filter(|_| is_terminal_response_event(event))
        {
            note_relayed_image_tool(answer, &self.request);
        }
        fold_responses_event(&mut self.usage, event);
        self.capture.observe(event);
        if is_terminal_response_event(event) {
            self.finish = event
                .get("response")
                .and_then(aisix_obs::responses_finish_reason);
        }
        event
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|kind| kind.starts_with("response."))
    }

    fn reported(&self) -> bool {
        self.usage.as_ref().is_some_and(|u| {
            let reported = u.usage_reported;
            reported.prompt_tokens(u.prompt_tokens).is_some()
                || reported.completion_tokens(u.completion_tokens).is_some()
        })
    }

    async fn count_ahead(&mut self, _delivered: bool) {
        self.estimate
            .count_ahead(responses_estimate_inputs(
                self.usage.as_ref(),
                &self.capture.estimate_text(),
                self.capture.revision,
            ))
            .await;
    }

    fn settle(
        mut self: Box<Self>,
        _delivered: bool,
        estimate: bool,
    ) -> crate::token_estimate::AnswerRecord {
        if !estimate {
            self.estimate.disable();
        }
        let mut usage = self.usage.unwrap_or_default();
        let filled = self.estimate.fill(responses_estimate_inputs(
            Some(&usage),
            &self.capture.estimate_text(),
            self.capture.revision,
        ));
        if let Some(filled) = filled.filter(|filled| filled.estimated) {
            usage.apply_estimate(&filled);
        }
        usage.into_record(self.finish)
    }
}

pub(crate) fn response_usage_with_partial_counts(
    body: &Value,
) -> Option<aisix_gateway::UsageStats> {
    extract_response_usage(body).map(|u| u.usage_stats())
}

/// Whether the buffered prefix contains at least one complete, parseable
/// Responses SSE event. Comments, keepalives, `[DONE]`, and partial frames
/// do not stop the TTFT clock.
fn has_complete_responses_sse_event(bytes: &[u8]) -> bool {
    let mut offset = 0;
    while let Some(end) = aisix_gateway::sse::find_frame_end(&bytes[offset..]) {
        let frame = &bytes[offset..offset + end];
        // Whole payload, not the first `data:` line (#1100). Only COMPLETE
        // frames count, so this walks them rather than taking the whole
        // prefix: a partial frame can hold complete JSON without its
        // terminator, and that must not stop the clock early.
        if crate::redact::frame_payload(frame).is_some_and(|p| {
            let p = p.trim();
            p != "[DONE]" && serde_json::from_str::<Value>(p).is_ok()
        }) {
            return true;
        }
        offset += end;
    }
    false
}

/// Scan a fully-buffered Responses-API SSE body for the terminal event's
/// usage block (#808). Used by the `BufferFull` output-guardrail path, which
/// already holds the whole response. Returns `None` (skip emission, matching
/// the non-streaming gate) when no terminal event carried a usage block.
fn responses_sse_usage(bytes: &[u8]) -> Option<ResponseUsage> {
    let mut usage: Option<ResponseUsage> = None;
    let mut failure = None;
    let mut tier = None;
    let mut model = String::new();
    // Per frame, like the scan and the redaction pass (#1100): a terminal
    // event written over several `data:` lines parses only once they are
    // joined, and reading one line at a time would bill it from the token
    // estimator instead of the provider's own counters.
    for payload in crate::redact::sse_frame_payloads(bytes) {
        let data = payload.trim();
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        if let Ok(json) = serde_json::from_str::<Value>(data) {
            if let Some(u) = parse_responses_terminal_usage(&json) {
                usage = Some(u);
            }
            if let Some(t) = terminal_response_service_tier(&json) {
                tier = Some(t);
            }
            if let Some(m) = json
                .get("response")
                .map(response_model)
                .filter(|m| !m.is_empty())
            {
                model = m;
            }
            if let Some(err) = responses_in_band_error(&json) {
                crate::attempt::StreamFailure::record(&mut failure, &err);
            }
        }
    }
    // A held-back response that failed in-band is sent as a 200 carrying the
    // failure event, like the live relay's; its usage records the failure.
    if failure.is_some() {
        usage.get_or_insert_with(Default::default).failure = failure;
    }
    if tier.is_some() {
        usage.get_or_insert_with(Default::default).service_tier = tier;
    }
    if !model.is_empty() {
        usage
            .get_or_insert_with(Default::default)
            .provider_model_version = model;
    }
    usage
}

/// The `resp_…` carried by any frame of a fully-buffered Responses-API SSE
/// body — `response.created` is the first, so this survives a stream whose
/// terminal frame reported no usage and therefore produced no
/// [`ResponseUsage`] (AISIX-Cloud#1289).
fn responses_sse_provider_request_id(bytes: &[u8]) -> String {
    // Same framing as everything else that reads this buffer (#1100).
    for payload in crate::redact::sse_frame_payloads(bytes) {
        let data = payload.trim();
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        if let Ok(json) = serde_json::from_str::<Value>(data) {
            if let Some(r) = json.get("response") {
                let id = crate::usage_attr::provider_response_id(r);
                if !id.is_empty() {
                    return id;
                }
            }
        }
    }
    String::new()
}

/// Fold one event of a Responses stream into its usage record.
fn fold_responses_event(acc: &mut Option<ResponseUsage>, json: &Value) {
    // `resp_…` off any frame that carries the response object —
    // `response.created` is the first, so a stream that dies
    // before its terminal frame still records which upstream call
    // it was (AISIX-Cloud#1289).
    if let Some(id) = json
        .get("response")
        .and_then(|r| r.get("id"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        acc.get_or_insert_with(Default::default).provider_request_id =
            crate::usage_attr::sanitize_provider_response_id(id);
    }
    if let Some(model) = json
        .get("response")
        .map(response_model)
        .filter(|m| !m.is_empty())
    {
        acc.get_or_insert_with(Default::default)
            .provider_model_version = model;
    }
    if let Some(u) = parse_responses_terminal_usage(json) {
        // The terminal frame replaces the token counters; carry
        // the latency figures and the id observed before it
        // across — an upstream that stamps the id only on
        // `response.created` would otherwise lose it here.
        let (ttft, down, prev_id, prev_model, prev_failure) = acc
            .as_ref()
            .map(|a| {
                (
                    a.upstream_ttft_ms,
                    a.downstream_latency_ms,
                    a.provider_request_id.clone(),
                    a.provider_model_version.clone(),
                    a.failure.clone(),
                )
            })
            .unwrap_or_default();
        let provider_request_id = if u.provider_request_id.is_empty() {
            prev_id
        } else {
            u.provider_request_id.clone()
        };
        let provider_model_version = if u.provider_model_version.is_empty() {
            prev_model
        } else {
            u.provider_model_version.clone()
        };
        *acc = Some(ResponseUsage {
            upstream_ttft_ms: ttft,
            downstream_latency_ms: down,
            provider_request_id,
            provider_model_version,
            failure: prev_failure,
            ..u
        });
    }
    if let Some(tier) = terminal_response_service_tier(json) {
        acc.get_or_insert_with(Default::default).service_tier = Some(tier);
    }
    if let Some(err) = responses_in_band_error(json) {
        crate::attempt::StreamFailure::record(
            &mut acc.get_or_insert_with(Default::default).failure,
            &err,
        );
    }
}

/// Drain every complete SSE frame from `buf`, updating `acc` with the latest
/// terminal-event usage (#808) and feeding each parsed event to the optional
/// content capture (AISIX-Cloud#947). A frame ends at the first blank line;
/// an incomplete trailing frame is left in `buf` for the next chunk. Reuses
/// the shared SSE framing helpers from the `/v1/messages` passthrough so the
/// two surfaces parse identically. Each frame is also appended to `out` with
/// the client-facing `model` restamped onto the snapshot frames that carry
/// one.
///
/// `out` is what the client receives, so the relay forwards whole frames
/// rather than raw chunks — a value can only be spliced once the frame
/// carrying it has arrived in full, and the Responses snapshot events are
/// spread across the whole stream (`response.created` first,
/// `response.completed` last). A frame is the SSE protocol's atomic unit, so
/// holding a partial one back is not observable to a conforming client;
/// `buf` retains only that partial tail.
#[allow(clippy::too_many_arguments)]
fn drain_responses_sse_frames(
    buf: &mut Vec<u8>,
    acc: &mut Option<ResponseUsage>,
    mut capture: Option<&mut SseTextCapture>,
    attempt_started: Instant,
    first_frame_seen: &mut bool,
    client_facing_model: &str,
    mark: &crate::responses_affinity::ResponseMark,
    out: &mut Vec<u8>,
    finish: &mut AnswerFinish,
) -> DrainedFrames {
    let mut terminal = false;
    // Frames are read in place and their bytes dropped from `buf` once, at
    // the end: a chunk of many frames would otherwise shift its remainder
    // down once per frame.
    let mut taken = 0;
    while let Some(end) = aisix_gateway::sse::find_frame_end(&buf[taken..]) {
        let frame = buf[taken..taken + end].to_vec();
        taken += end;
        let restamped = crate::model_echo::restamp_sse_frame(
            &frame,
            client_facing_model,
            crate::model_echo::responses_snapshot_model,
        );
        let forwarded = restamped.as_deref().unwrap_or(&frame);
        let forwarded_from = out.len();
        match mark.apply_to_sse_frame(forwarded) {
            Some(tagged) => out.extend_from_slice(&tagged),
            None => out.extend_from_slice(forwarded),
        }
        // Whole payload, not the first `data:` line (#1100): a frame whose
        // JSON is written over several `data:` lines parses only once they
        // are joined. Reading one line at a time leaves the terminal
        // `response.completed` unparseable, and the buffered path then
        // bills the request from the token estimator instead of the
        // provider's own counters. This site only READS the frame — the
        // bytes forwarded to the client are `frame` itself.
        if let Some(payload) = crate::redact::frame_payload(&frame) {
            let data = payload.trim();
            if data == "[DONE]" {
                continue;
            }
            if let Ok(json) = serde_json::from_str::<Value>(data) {
                if is_late_failure(&json, finish) {
                    out.truncate(forwarded_from);
                    buf.clear();
                    return DrainedFrames {
                        terminal,
                        late_failure: true,
                    };
                }
                terminal |= is_terminal_response_event(&json);
                // First parsed frame of ANY type (`response.created`
                // included) → upstream TTFT. The industry convention
                // (LiteLLM, caller-side gateways) stamps the same event, so
                // the figure matches external observers. A generated-output
                // whitelist here reported the END of a silent thinking
                // phase on hidden-reasoning upstreams — AISIX-Cloud#1225.
                if !*first_frame_seen {
                    *first_frame_seen = true;
                    acc.get_or_insert_with(Default::default).upstream_ttft_ms =
                        crate::attempt::measured_ms(attempt_started.elapsed());
                    crate::attribution::note_upstream_first_frame();
                }
                fold_responses_event(acc, &json);
                if let Some(c) = capture.as_deref_mut() {
                    c.observe(&json);
                }
            }
        }
    }
    buf.drain(..taken);
    DrainedFrames {
        terminal,
        late_failure: false,
    }
}

/// What [`drain_responses_sse_frames`] met beside the frames it forwarded.
struct DrainedFrames {
    terminal: bool,
    /// An error event after the finished answer: it and whatever follows it
    /// are not forwarded.
    late_failure: bool,
}

/// Note in `finish` the event that ends a finished answer, and tell whether
/// `event` is a failure reported after one.
fn is_late_failure(event: &Value, finish: &mut AnswerFinish) -> bool {
    if matches!(
        event.get("type").and_then(Value::as_str),
        Some("response.completed" | "response.incomplete")
    ) {
        finish.finished_with(0, "stop");
    }
    responses_in_band_error(event).is_some_and(|err| finish.completes_despite(&err))
}

/// Where in `frames`, whole SSE frames, a late failure's own frame begins.
fn late_failure_frame(frames: &[u8], finish: &mut AnswerFinish) -> Option<usize> {
    let mut at = 0;
    while let Some(len) = aisix_gateway::sse::find_frame_end(&frames[at..]) {
        let event = crate::redact::frame_payload(&frames[at..at + len])
            .and_then(|payload| serde_json::from_str::<Value>(payload.trim()).ok());
        if event.is_some_and(|event| is_late_failure(&event, finish)) {
            return Some(at);
        }
        at += len;
    }
    None
}

/// The upstream failure a Responses-API stream event reports, if it is one:
/// an `error` event or `response.failed`, whose Response carries
/// `error: {code, message}`. The `error` event comes in two shapes — the
/// flat one of the published `ResponseErrorEvent` (`{type, code, message,
/// param}`, what openai-python parses and what this crate emits) and the
/// one the Codex CLI reads, which nests those fields under `error` — so the
/// nested value wins when present. Read the way an in-band error on any other wire
/// is, so a code that names no HTTP status maps as one with none.
pub(crate) fn responses_in_band_error(event: &Value) -> Option<aisix_gateway::BridgeError> {
    let failure = match event.get("type").and_then(Value::as_str)? {
        "error" => match event.get("error") {
            Some(nested) if !nested.is_null() => response_in_band_failure(event),
            _ => response_in_band_failure(&serde_json::json!({ "error": {
                "message": event.get("message"),
                "code": event.get("code"),
                "param": event.get("param"),
            }})),
        },
        "response.failed" => response_in_band_failure(&event["response"]),
        _ => return None,
    };
    Some(failure)
}

/// The diagnostic carried by a failed Responses object that is relayed to the caller.
pub(crate) fn failed_response_in_band_error(body: &Value) -> Option<aisix_gateway::BridgeError> {
    (body.get("object").and_then(Value::as_str) == Some("response")
        && body.get("status").and_then(Value::as_str) == Some("failed"))
    .then(|| response_in_band_failure(body))
}

fn response_in_band_failure(body: &Value) -> aisix_gateway::BridgeError {
    aisix_gateway::capture_in_band_error_value(body, aisix_gateway::UpstreamWire::OpenAI)
        .unwrap_or_else(|| aisix_gateway::BridgeError::UpstreamInBand {
            status: None,
            message: "upstream reported the response failed".to_string(),
            parsed: None,
            wire: aisix_gateway::UpstreamWire::OpenAI,
        })
}

/// The failure a buffered 2xx Responses body reports in place of an answer:
/// a bare error envelope. A response object is the answer even when its own
/// `error` is set (`status: "failed"`) and is relayed as sent.
pub(crate) fn responses_body_in_band_error(body: &Value) -> Option<aisix_gateway::BridgeError> {
    if body.get("object").and_then(Value::as_str) == Some("response") {
        return None;
    }
    aisix_gateway::capture_in_band_error_value(body, aisix_gateway::UpstreamWire::OpenAI)
}

/// Streamed output-text accumulator for content-capturing exporters
/// (AISIX-Cloud#947). Mirrors `responses_sse_output_text`'s precedence: a
/// terminal `response.*` event's full output (incl. tool-call items) wins;
/// concatenated `*.delta` text is the fallback for streams that abort before
/// a terminal object. Delta accumulation is bounded to the capture cap so a
/// long stream can't grow the buffer without limit.
pub(crate) struct SseTextCapture {
    cap: usize,
    deltas: crate::sse_window::ScanText,
    terminal: Option<String>,
    /// Reasoning, which only [`Self::estimate_text`] reads.
    reasoning: String,
    /// The same events as a guardrail reads them, for [`Self::scan_text`];
    /// kept with `event_segments` only.
    scan_deltas: crate::sse_window::ScanText,
    /// What the events that are not deltas carry, each text once in its
    /// role, for [`Self::offer`]; `None` when no monitor will read it.
    event_segments: Option<EventSegments>,
    /// Text a refusal withheld: generated, so [`Self::estimate_text`] reads
    /// it, and never sent, so the capture does not.
    withheld: String,
    /// Bumped each time a terminal snapshot replaces the text
    /// [`Self::estimate_text`] returns, which can leave its length unchanged.
    revision: u32,
}

impl SseTextCapture {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            cap,
            deltas: crate::sse_window::ScanText::default(),
            terminal: None,
            reasoning: String::new(),
            scan_deltas: crate::sse_window::ScanText::default(),
            event_segments: None,
            withheld: String::new(),
            revision: 0,
        }
    }

    /// Keep what [`Self::offer`] and [`Self::scan_text`] read.
    fn keep_segments(mut self) -> Self {
        self.event_segments = Some(EventSegments::default());
        self
    }

    /// Offer what [`Self::scan_text`] reads, each text in the role
    /// [`crate::redact::redact_responses_sse`] gives it.
    fn offer(&self, chain: &dyn aisix_guardrails::Guardrail) {
        use aisix_guardrails::SegmentRole;
        let Some(events) = &self.event_segments else {
            return;
        };
        events.deltas.offer(chain);
        for s in &events.rest {
            match s.role {
                SegmentRole::Rewritable if events.deltas.is_empty() => {
                    let _ = chain.redact_output_text(&s.text);
                }
                SegmentRole::Rewritable | SegmentRole::Echo => {
                    let _ = chain.redact_output_echo(&s.text);
                }
                role => chain.observe_unrewritable(&s.text, role, true),
            }
        }
    }

    /// Feed one parsed SSE event's JSON.
    pub(crate) fn observe(&mut self, json: &Value) {
        if let Some(events) = &mut self.event_segments {
            events.observe(json, self.cap);
        }
        match json.get("type").and_then(|t| t.as_str()) {
            Some("response.completed" | "response.incomplete" | "response.failed") => {
                if let Some(resp) = json.get("response") {
                    let full = responses_output_text(resp);
                    if !full.is_empty() {
                        self.terminal = Some(full);
                        self.revision += 1;
                    }
                    let reasoning = responses_reasoning_text(resp);
                    if !reasoning.is_empty() {
                        self.reasoning = reasoning;
                        self.revision += 1;
                    }
                }
                if self.event_segments.is_some() {
                    push_responses_scan_text(&mut self.scan_deltas, json);
                }
            }
            Some("response.reasoning_text.delta" | "response.reasoning_summary_text.delta") => {
                if let Some(delta) = json.get("delta").and_then(Value::as_str) {
                    crate::token_estimate::push_capped(&mut self.reasoning, delta);
                }
            }
            _ => {
                if self.deltas.len() < self.cap {
                    push_responses_text(&mut self.deltas, json);
                    if self.event_segments.is_some() {
                        push_responses_scan_text(&mut self.scan_deltas, json);
                    }
                }
            }
        }
    }

    /// Append text a window still held when the upstream failed.
    fn push_held(&mut self, text: &str) {
        if self.deltas.len() < self.cap {
            self.deltas.push(None, text);
            if self.event_segments.is_some() {
                self.scan_deltas.push(None, text);
            }
        }
    }

    /// The captured output text: terminal full output when seen, else the
    /// accumulated deltas. `CapturedContent::new` re-truncates to the cap.
    pub(crate) fn into_text(self) -> String {
        self.terminal
            .unwrap_or_else(|| self.deltas.plain().to_owned())
    }

    /// What the model generated, for the token estimate: the reasoning, then
    /// what [`Self::into_text`] returns.
    fn estimate_text(&self) -> Cow<'_, str> {
        let text: Cow<'_, str> = match &self.terminal {
            Some(terminal) => terminal.into(),
            None if self.withheld.is_empty() => self.deltas.plain().into(),
            None => format!("{}{}", self.deltas.plain(), self.withheld).into(),
        };
        if self.reasoning.is_empty() {
            text
        } else {
            format!("{}\n{text}", self.reasoning).into()
        }
    }

    /// All authoritative output carriers for the end-of-stream monitor.
    /// Capture retains its terminal preference, but a monitor must observe a
    /// visible standalone `.done`/item/part event even if the terminal
    /// snapshot later disagrees with it. Empty without [`Self::keep_segments`].
    fn scan_text(&self) -> String {
        debug_assert!(self.event_segments.is_some(), "needs `keep_segments`");
        self.scan_deltas.text().into_owned()
    }
}

/// The texts of a Responses stream in the roles a segment guardrail reads
/// them, kept for a stream whose frames outgrow the live copy.
#[derive(Default)]
struct EventSegments {
    deltas: crate::sse_window::ScanText,
    rest: Vec<aisix_guardrails::ScanSegment>,
    /// What `rest` holds, to add each once.
    known: std::collections::HashSet<aisix_guardrails::ScanSegment>,
}

impl EventSegments {
    fn observe(&mut self, json: &Value, cap: usize) {
        if json.get("delta").is_some() {
            if self.deltas.len() < cap {
                push_responses_scan_text(&mut self.deltas, json);
            }
            return;
        }
        let mut event = json.clone();
        for s in crate::redact::collect_segments(|g| {
            crate::redact::redact_responses_aggregate(
                g,
                crate::redact::Direction::Output,
                &mut event,
                &mut crate::redact::RedactionCounts::new(),
            )
        }) {
            if self.known.insert(s.clone()) {
                self.rest.push(s);
            }
        }
    }
}

/// Drop guard that fires `on_complete` exactly once with the usage parsed from
/// the stream's terminal SSE event — on normal end-of-stream AND on
/// client-disconnect (the async-stream generator drops at its suspension
/// point), mirroring the `/v1/messages` and chat.rs CompleteOnDrop pattern.
/// `None` means no terminal usage was seen (e.g. an abort before completion);
/// the emit then records a zero-token 200 so the request still appears in the
/// dashboard Logs. The second callback argument is the captured output text
/// (AISIX-Cloud#947) — empty when no exporter wants content. The third is the
/// end-of-stream scan's monitor observations (AISIX-Cloud#1010) — the Drop
/// (disconnect) path passes none: the response never completed, so there is
/// nothing final to observe, matching the chat surface's disconnect behavior.
struct ResponsesUsageGuard<F: FnOnce(ResponseUsage, String, StreamOutputOutcome)> {
    slot: Option<(F, Option<ResponseUsage>, Option<SseTextCapture>)>,
    /// Token-estimation fallback (AISIX-Cloud#1074): a stream that ends
    /// without a terminal usage event (client abort, relay that omits
    /// usage) fills the missing counters from the request + the assembled
    /// output text before `on_complete` runs.
    estimate: crate::token_estimate::StreamEstimate,
    /// What the output chain decided: the monitor hits (the end-of-stream
    /// scan's, kept here once it is done so a disconnect during the count
    /// after it still reports them), and under a window hold its masks and
    /// refusal.
    outcome: StreamOutputOutcome,
}

/// What the output chain decided on a streamed verbatim response.
#[derive(Default)]
struct StreamOutputOutcome {
    hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// Set when a window refused the stream.
    refusal: Option<crate::attempt::StreamRefusal>,
    /// Masks a window applied to what went out.
    redactions: crate::redact::RedactionCounts,
}

impl<F: FnOnce(ResponseUsage, String, StreamOutputOutcome)> ResponsesUsageGuard<F> {
    fn parts(&mut self) -> (&mut Option<ResponseUsage>, Option<&mut SseTextCapture>) {
        let slot = self
            .slot
            .as_mut()
            .expect("ResponsesUsageGuard accessed after take");
        (&mut slot.1, slot.2.as_mut())
    }

    /// Count the estimate ahead on the estimation pool (see
    /// [`crate::token_estimate::CountedAhead`]), from the same inputs
    /// [`Self::complete`] will count.
    async fn count_ahead(&mut self) {
        if let Some((_, usage, capture)) = &self.slot {
            let text = capture.as_ref().map(SseTextCapture::estimate_text);
            let text = text.as_deref().unwrap_or_default();
            let revision = capture.as_ref().map_or(0, |c| c.revision);
            self.estimate
                .count_ahead(responses_estimate_inputs(usage.as_ref(), text, revision))
                .await;
        }
    }

    /// [`Self::count_ahead`], returning the count while leaving it for
    /// [`Self::complete`]; `None` when nothing was estimated.
    async fn counted_ahead(&mut self) -> Option<crate::token_estimate::Filled> {
        let (_, usage, capture) = self.slot.as_ref()?;
        let text = capture.as_ref().map(SseTextCapture::estimate_text);
        let text = text.as_deref().unwrap_or_default();
        let revision = capture.as_ref().map_or(0, |c| c.revision);
        self.estimate
            .counted_ahead(responses_estimate_inputs(usage.as_ref(), text, revision))
            .await
            .filter(|filled| filled.estimated)
    }

    /// Complete the stream once, from the count ahead when it still fits
    /// and otherwise counting inline (Drop cannot wait).
    fn complete(&mut self) {
        let Some((f, usage, capture)) = self.slot.take() else {
            return;
        };
        let outcome = std::mem::take(&mut self.outcome);
        let mut usage = usage.unwrap_or_default();
        let revision = capture.as_ref().map_or(0, |c| c.revision);
        let generated = capture.as_ref().map(SseTextCapture::estimate_text);
        let filled = self.estimate.fill(responses_estimate_inputs(
            Some(&usage),
            generated.as_deref().unwrap_or_default(),
            revision,
        ));
        drop(generated);
        let out_text = capture.map(SseTextCapture::into_text).unwrap_or_default();
        if let Some(filled) = filled.filter(|filled| filled.estimated) {
            usage.apply_estimate(&filled);
        }
        f(usage, out_text, outcome);
    }
}

/// What the passthrough stream's estimate counts: the upstream counters
/// and the captured output text, whose revision the capture bumps when a
/// terminal snapshot replaces it.
fn responses_estimate_inputs<'a>(
    usage: Option<&ResponseUsage>,
    text: &'a str,
    revision: u32,
) -> crate::token_estimate::EstimateInputs<'a> {
    crate::token_estimate::EstimateInputs {
        upstream_prompt: usage.and_then(|u| u.usage_reported.prompt_tokens(u.prompt_tokens)),
        upstream_completion: usage
            .and_then(|u| u.usage_reported.completion_tokens(u.completion_tokens)),
        output: Some(text),
        output_revision: revision,
    }
}

impl<F: FnOnce(ResponseUsage, String, StreamOutputOutcome)> Drop for ResponsesUsageGuard<F> {
    fn drop(&mut self) {
        self.complete();
    }
}

/// Whether `raw` carries a terminal Responses event.
fn sse_has_terminal_event(raw: &[u8]) -> bool {
    crate::sse_window::split_frames(raw).iter().any(|f| {
        crate::redact::frame_payload(f)
            .and_then(|p| serde_json::from_str::<Value>(p.trim()).ok())
            .is_some_and(|v| is_terminal_response_event(&v))
    })
}

/// The window channel of the message part whose `ty` deltas frame `v` is of.
pub(crate) fn text_channel(ty: &str, v: &Value) -> String {
    let item = v
        .get("item_id")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| {
            v.get("output_index")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                .to_string()
        });
    let part = v.get("content_index").and_then(Value::as_u64).unwrap_or(0);
    format!("{ty}/{item}/{part}")
}

/// How a window hold reads a Responses frame: each message part's text and
/// refusal is a channel; reasoning is never scanned; a tool call's
/// arguments (and a custom tool's input) are scanned whole with every
/// window.
fn responses_frame_class(v: &Value) -> crate::sse_window::FrameClass {
    use crate::json_splice::PathSeg::{Index, Key};
    use crate::sse_window::FrameClass;
    let ty = v.get("type").and_then(Value::as_str).unwrap_or("");
    // The tool call a piece belongs to: its arguments join across deltas,
    // apart from its name and from every other call.
    let call_key = || {
        v.get("item_id")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| {
                v.get("item")
                    .and_then(|i| i.get("id"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .or_else(|| {
                v.get("output_index")
                    .and_then(Value::as_u64)
                    .map(|i| i.to_string())
            })
    };
    let delta = || {
        v.get("delta")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned()
    };
    let item_type = v
        .get("item")
        .and_then(|i| i.get("type"))
        .and_then(Value::as_str);
    // Counted from its deltas, as text is: the `.done`, part and item
    // events repeat what the deltas carried.
    let reasoning = || {
        FrameClass::Reasoning(if ty.ends_with(".delta") {
            delta().len()
        } else {
            0
        })
    };
    match ty {
        "response.output_text.delta" | "response.refusal.delta" => {
            FrameClass::text(text_channel(ty, v), delta(), &["delta"])
        }
        t if t.starts_with("response.reasoning") => reasoning(),
        "response.output_item.added" | "response.output_item.done"
            if item_type == Some("reasoning") =>
        {
            reasoning()
        }
        "response.function_call_arguments.delta" | "response.mcp_call_arguments.delta" => {
            FrameClass::Tool(vec![ToolPiece::arguments(call_key(), delta())])
        }
        // A custom tool's input is free-form text, not a JSON document.
        "response.custom_tool_call_input.delta" => {
            FrameClass::Tool(vec![ToolPiece::of(call_key(), delta())])
        }
        "response.output_text.done" | "response.refusal.done" => {
            let field = if ty == "response.output_text.done" {
                "text"
            } else {
                "refusal"
            };
            let text = v.get(field).and_then(Value::as_str).unwrap_or("");
            FrameClass::summaries(vec![(
                aggregate_key(v.get("item_id"), v),
                text.to_owned(),
                vec![Key(field.to_owned())],
            )])
        }
        "response.content_part.added" | "response.content_part.done" => {
            let mut slots = Vec::new();
            part_texts(
                v,
                v.get("item_id"),
                v.get("part"),
                &[Key("part".into())],
                &mut slots,
            );
            FrameClass::summaries(slots)
        }
        "response.output_item.added" | "response.output_item.done"
            if item_type == Some("message") =>
        {
            let mut slots = Vec::new();
            message_texts(v.get("item"), &[Key("item".into())], &mut slots);
            FrameClass::summaries(slots)
        }
        "response.output_item.added" => {
            let item = v.get("item");
            let name = match item.and_then(|i| i.get("name")) {
                Some(Value::String(name)) => Some(ToolPiece::name(
                    call_key().map(|i| format!("{i}/name")),
                    name.clone(),
                )),
                _ => None,
            };
            let pieces: Vec<_> = name.into_iter().chain(item.and_then(whole_call)).collect();
            if pieces.is_empty() {
                FrameClass::Other
            } else {
                FrameClass::Tool(pieces)
            }
        }
        // A call's whole arguments, which its deltas, if any, already
        // carried.
        "response.output_item.done" => FrameClass::summaries_and_calls(
            Vec::new(),
            v.get("item").and_then(whole_call).into_iter().collect(),
        ),
        "response.function_call_arguments.done" | "response.mcp_call_arguments.done" => {
            FrameClass::summaries_and_calls(
                Vec::new(),
                whole_arguments(v.get("arguments").and_then(Value::as_str))
                    .into_iter()
                    .collect(),
            )
        }
        "response.custom_tool_call_input.done" => FrameClass::summaries_and_calls(
            Vec::new(),
            whole_input(v.get("input").and_then(Value::as_str))
                .into_iter()
                .collect(),
        ),
        _ => match v
            .get("response")
            .and_then(|r| r.get("output"))
            .and_then(Value::as_array)
        {
            // `response.created` / `.in_progress` / `.completed` /
            // `.incomplete` / `.failed` repeat the output so far.
            Some(output) => {
                let mut slots = Vec::new();
                for (j, item) in output.iter().enumerate() {
                    if item.get("type").and_then(Value::as_str) == Some("message") {
                        let at = [Key("response".into()), Key("output".into()), Index(j)];
                        message_texts(Some(item), &at, &mut slots);
                    }
                }
                let calls = output.iter().filter_map(whole_call).collect();
                FrameClass::summaries_and_calls(slots, calls)
            }
            None => FrameClass::Other,
        },
    }
}

/// The whole arguments (or custom tool input) a tool call item carries.
fn whole_call(item: &Value) -> Option<ToolPiece> {
    if matches!(
        item.get("type").and_then(Value::as_str)?,
        "message" | "reasoning"
    ) {
        return None;
    }
    whole_arguments(item_arguments(item).as_deref())
        .or_else(|| whole_input(item.get("input").and_then(Value::as_str)))
}

fn whole_arguments(arguments: Option<&str>) -> Option<ToolPiece> {
    arguments
        .filter(|a| !a.is_empty())
        .map(|a| ToolPiece::arguments(None, a.to_owned()))
}

fn whole_input(input: Option<&str>) -> Option<ToolPiece> {
    input
        .filter(|i| !i.is_empty())
        .map(|i| ToolPiece::of(None, i.to_owned()))
}

/// The channel an aggregate's text is scanned on when it repeats no text
/// the stream carried: one per message part, apart from its deltas'.
fn aggregate_key(item_id: Option<&Value>, at: &Value) -> String {
    format!(
        "aggregate/{}/{}",
        item_id.and_then(Value::as_str).unwrap_or(""),
        at.get("content_index").and_then(Value::as_u64).unwrap_or(0)
    )
}

type AggregateSlot = (String, String, Vec<crate::json_splice::PathSeg>);

/// The texts of a message item's content parts, at `at`.
fn message_texts(
    item: Option<&Value>,
    at: &[crate::json_splice::PathSeg],
    out: &mut Vec<AggregateSlot>,
) {
    use crate::json_splice::PathSeg::{Index, Key};
    let Some(item) = item else { return };
    let parts = item.get("content").and_then(Value::as_array);
    for (i, part) in parts.into_iter().flatten().enumerate() {
        let mut path = at.to_vec();
        path.extend([Key("content".into()), Index(i)]);
        let at_part = serde_json::json!({ "content_index": i });
        part_texts(&at_part, item.get("id"), Some(part), &path, out);
    }
}

/// The text of an `output_text` content part at `at`, or a `refusal`
/// part's refusal. Reasoning parts are not output text.
fn part_texts(
    v: &Value,
    item_id: Option<&Value>,
    part: Option<&Value>,
    at: &[crate::json_splice::PathSeg],
    out: &mut Vec<AggregateSlot>,
) {
    let Some(part) = part else { return };
    let field = match part.get("type").and_then(Value::as_str) {
        Some("output_text") => "text",
        Some("refusal") => "refusal",
        _ => return,
    };
    if let Some(text) = part.get(field).and_then(Value::as_str) {
        let mut path = at.to_vec();
        path.push(crate::json_splice::PathSeg::Key(field.to_owned()));
        out.push((aggregate_key(item_id, v), text.to_owned(), path));
    }
}

/// The window hold of a verbatim `/v1/responses` stream, and what its
/// refusal frames continue from.
pub(crate) struct VerbatimWindow {
    hold: crate::sse_window::FrameWindow,
    chain: Arc<aisix_guardrails::GuardrailChain>,
    /// Masks the content capture's held text; records nothing on the request.
    capture_chain: Option<aisix_guardrails::GuardrailChain>,
    /// Recomputes masks already applied, to find the frames that repeat a
    /// masked text; records nothing on the request.
    quiet_chain: aisix_guardrails::GuardrailChain,
    upstream_model: String,
    /// The Response object of the last `response.created` /
    /// `response.in_progress` that went out, as JSON text: it is held to the
    /// end of the stream and repeats the request's tools.
    snapshot: Option<String>,
    /// The `sequence_number` after the last one that went out.
    next_seq: u64,
}

type Refusal = (Option<String>, Option<String>);

impl VerbatimWindow {
    pub(crate) fn new(
        chain: &Arc<aisix_guardrails::GuardrailChain>,
        content_cap: Option<u32>,
        upstream_model: &str,
    ) -> Option<Self> {
        let policy = aisix_guardrails::Guardrail::stream_output_policy(chain.as_ref());
        let dyn_chain: Arc<dyn aisix_guardrails::Guardrail> = chain.clone();
        let hold = crate::sse_window::FrameWindow::new(&dyn_chain, &policy, responses_frame_class)?;
        Some(Self {
            hold,
            chain: Arc::clone(chain),
            capture_chain: content_cap.map(|_| chain.without_audit()),
            quiet_chain: chain.without_audit(),
            upstream_model: upstream_model.to_owned(),
            snapshot: None,
            next_seq: 0,
        })
    }

    /// Note what went out: the capture reads it, and a refusal continues its
    /// numbering and Response object.
    fn sent<F: FnOnce(ResponseUsage, String, StreamOutputOutcome)>(
        &mut self,
        guard: &mut ResponsesUsageGuard<F>,
        out: &[u8],
    ) {
        let (_, mut capture) = guard.parts();
        for f in crate::sse_window::split_frames(out) {
            let Some(v) = crate::redact::frame_payload(&f)
                .and_then(|p| serde_json::from_str::<Value>(p.trim()).ok())
            else {
                continue;
            };
            if let Some(seq) = v.get("sequence_number").and_then(Value::as_u64) {
                self.next_seq = self.next_seq.max(seq + 1);
            }
            if matches!(
                v.get("type").and_then(Value::as_str),
                Some("response.created" | "response.in_progress")
            ) {
                self.snapshot = v.get("response").map(Value::to_string);
            }
            if let Some(c) = capture.as_deref_mut() {
                c.observe(&v);
            }
        }
    }

    /// Offer the complete frames of `raw`. Returns what goes out, the
    /// refusal that ends the stream, if any, and whether the rest of the
    /// stream goes out live (a fail-open cap released what was held).
    async fn offer<F: FnOnce(ResponseUsage, String, StreamOutputOutcome)>(
        &mut self,
        guard: &mut ResponsesUsageGuard<F>,
        raw: &[u8],
    ) -> (Vec<u8>, Option<Refusal>, bool) {
        let mut hits = Vec::new();
        let mut bypass = String::new();
        let model = self.upstream_model.clone();
        // The frames carry the id the caller gets; a scan names the upstream's.
        if let Some(usage) = guard.parts().0 {
            self.hold.note_upstream_id(&usage.provider_request_id);
        }
        let (mut out, end) = self
            .hold
            .offer_all(
                raw,
                |t| crate::guardrail_stream::synth_chat_response(&model, t),
                &mut hits,
                &mut bypass,
            )
            .await;
        guard.outcome.hits.extend(hits);
        crate::redact::merge_counts(&mut guard.outcome.redactions, self.hold.take_counts());
        self.sent(guard, &out);
        let mut live = false;
        let refusal = match end {
            None => None,
            Some(crate::sse_window::FrameEnd::Blocked {
                reason,
                guardrail_name,
                unavailable,
            }) => {
                tracing::warn!(
                    guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                    guardrail_hook = "output",
                    model = %self.upstream_model,
                    reason = %reason,
                    "guardrail blocked streaming /v1/responses response (window)",
                );
                Some((guardrail_name, unavailable))
            }
            Some(crate::sse_window::FrameEnd::OverCap {
                max_buffer_bytes,
                fail_open: false,
                ..
            }) => {
                tracing::warn!(
                    guardrail_name = crate::guardrail_stream::output_buffer_owner(self.chain.as_ref()),
                    guardrail_hook = "output",
                    model = %self.upstream_model,
                    max_buffer_bytes,
                    "streaming /v1/responses output exceeded buffer cap; failing closed",
                );
                aisix_guardrails::Guardrail::record_output_buffer_exceeded(self.chain.as_ref());
                Some((
                    None,
                    Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned()),
                ))
            }
            Some(crate::sse_window::FrameEnd::OverCap { rest, .. }) => {
                crate::guardrail_stream::release_output_buffer_unscanned(self.chain.as_ref());
                let unscanned = self.hold.release_unscanned(&rest);
                self.sent(guard, &unscanned);
                out.extend(unscanned);
                live = true;
                None
            }
        };
        (out, refusal, live)
    }

    /// End of stream: each member scans what it has not, then the segment
    /// pass masks the held frames as the hold-back release does; what passes
    /// is appended to `out`.
    async fn finish<F: FnOnce(ResponseUsage, String, StreamOutputOutcome)>(
        &mut self,
        guard: &mut ResponsesUsageGuard<F>,
        out: &mut Vec<u8>,
    ) -> Option<Refusal> {
        // An upstream failure with no output is the provider's answer, and
        // reaches the client as such.
        let failed = guard
            .parts()
            .0
            .as_ref()
            .is_some_and(|u| u.failure.is_some());
        if failed && !self.hold.saw_output() {
            let held = self.hold.take_held();
            self.sent(guard, &held);
            out.extend(held);
            return None;
        }
        let model = self.upstream_model.clone();
        let synth = |t: String| crate::guardrail_stream::synth_chat_response(&model, t);
        let rest = self.hold.scan_rest(&synth).await;
        let (mut held, _held_share) = self.hold.take_held_counted();
        let original = held.clone();
        let whole = self.hold.channel_texts();
        if rest.is_some() || !held.is_empty() {
            let (verdict, hits) =
                rest.unwrap_or((aisix_guardrails::GuardrailVerdict::Allow, Vec::new()));
            guard.outcome.hits.extend(hits);
            let mut seg_counts = crate::redact::RedactionCounts::new();
            let mut seg_hits = Vec::new();
            let verdict = crate::redact::moderate_body(
                self.chain.as_ref(),
                crate::redact::Direction::Output,
                None,
                verdict,
                &mut seg_counts,
                &mut seg_hits,
                |g| match crate::redact::redact_responses_sse_after_deltas(g, &held, &whole) {
                    Some((rewritten, counts)) => {
                        held = rewritten;
                        counts
                    }
                    None => crate::redact::RedactionCounts::new(),
                },
            )
            .await;
            guard.outcome.hits.extend(seg_hits);
            crate::redact::merge_counts(&mut guard.outcome.redactions, seg_counts);
            if let aisix_guardrails::GuardrailVerdict::Block {
                reason,
                guardrail_name,
                unavailable,
            } = verdict
            {
                tracing::warn!(
                    guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                    guardrail_hook = "output",
                    model = %self.upstream_model,
                    reason = %reason,
                    "guardrail blocked streaming /v1/responses response",
                );
                let (_, text) = self.hold.finish(&held, &|_| None);
                Self::withhold(guard, &text);
                return Some((guardrail_name, unavailable));
            }
            if let Some((rewritten, counts)) =
                crate::redact::redact_responses_sse_after_deltas(self.chain.as_ref(), &held, &whole)
            {
                held = rewritten;
                crate::redact::merge_counts(&mut guard.outcome.redactions, counts);
            }
            self.hold.carry_rewrites(&original, &held);
            // An aggregate repeating no text the stream carried is text of
            // its own, which the wire redactor above leaves to the relay.
            if let Some((rewritten, counts)) = self.hold.redact_frames(&held, self.chain.as_ref()) {
                held = rewritten;
                crate::redact::merge_counts(&mut guard.outcome.redactions, counts);
            }
        }
        let held = self.hold.keep_frames(&original, held);
        let quiet = &self.quiet_chain;
        let mask =
            |t: &str| aisix_guardrails::Guardrail::redact_output_text(quiet, t).map(|r| r.text);
        let (bytes, _) = self.hold.finish(&held, &mask);
        crate::redact::merge_counts(&mut guard.outcome.redactions, self.hold.take_counts());
        self.sent(guard, &bytes);
        out.extend(bytes);
        None
    }

    /// The held text of a stream an upstream error stops, masked by the
    /// chain's local rules, into the accumulator the stream is estimated and
    /// exported from.
    fn capture_held<F: FnOnce(ResponseUsage, String, StreamOutputOutcome)>(
        &mut self,
        guard: &mut ResponsesUsageGuard<F>,
    ) {
        let mut text = self.hold.held_text();
        if let Some(chain) = self.capture_chain.as_ref() {
            crate::redact::redact_captured_output(chain, &mut text);
        }
        if let (_, Some(capture)) = guard.parts() {
            capture.push_held(&text);
        }
    }

    /// Count the text a refusal withholds, which the capture leaves out.
    fn withhold<F: FnOnce(ResponseUsage, String, StreamOutputOutcome)>(
        guard: &mut ResponsesUsageGuard<F>,
        text: &str,
    ) {
        if let (_, Some(capture)) = guard.parts() {
            crate::token_estimate::push_capped(&mut capture.withheld, text);
        }
    }

    /// Record the refusal and render the frames that end the stream on it:
    /// the flat `error` event, then `response.failed`, as the cross-provider
    /// relay ends a refused stream.
    async fn refuse<F: FnOnce(ResponseUsage, String, StreamOutputOutcome)>(
        &mut self,
        guard: &mut ResponsesUsageGuard<F>,
        guardrail_name: Option<&str>,
        unavailable: Option<&str>,
    ) -> bytes::Bytes {
        Self::withhold(guard, &self.hold.held_text());
        guard
            .outcome
            .refusal
            .get_or_insert_with(|| crate::attempt::StreamRefusal::new(guardrail_name, unavailable));
        guard.count_ahead().await;
        refusal_frames(
            self.snapshot.as_deref(),
            self.next_seq,
            guardrail_name,
            unavailable,
        )
    }
}

/// The frames a refused Responses stream ends on. Without `response.failed` a
/// client such as Codex takes the end for a dropped connection and sends the
/// request again.
pub(crate) fn refusal_frames(
    // The JSON text of the Response object the stream opened with, if one was
    // seen.
    snapshot: Option<&str>,
    next_seq: u64,
    guardrail_name: Option<&str>,
    unavailable: Option<&str>,
) -> bytes::Bytes {
    let message = crate::error::guardrail_block_message("response", guardrail_name, unavailable);
    let mut frames =
        crate::responses_bridge::responses_error_frame(next_seq, "content_filter", &message);
    let mut response = snapshot
        .and_then(|text| serde_json::from_str::<Value>(text).ok())
        .unwrap_or_else(|| serde_json::json!({"object": "response"}));
    if let Some(obj) = response.as_object_mut() {
        obj.insert("status".into(), "failed".into());
        obj.insert(
            "error".into(),
            serde_json::json!({"code": "invalid_prompt", "message": message}),
        );
        obj.insert("output".into(), serde_json::json!([]));
        obj.insert("usage".into(), Value::Null);
    }
    frames.push_str(&format!(
        "event: response.failed\ndata: {}\n\n",
        serde_json::json!({
            "type": "response.failed",
            "sequence_number": next_seq + 1,
            "response": response,
        })
    ));
    crate::error::note_client_error_frame(&frames);
    bytes::Bytes::from(frames)
}

/// Wrap a Responses-API upstream byte stream so the terminal event's usage is
/// parsed in-flight and `on_complete` fires once at end-of-stream (or
/// client-disconnect) with the accumulated counts (#808) plus the captured
/// output text (AISIX-Cloud#947, empty when `content_cap` is `None`) and the
/// end-of-stream scan's monitor hits (AISIX-Cloud#1010, empty without
/// `eos_scan`). Bytes forward unchanged apart from the caller-facing
/// `model` on the snapshot frames — the client sees the exact upstream
/// SSE wire shape.
#[allow(clippy::too_many_arguments)]
fn build_responses_passthrough_stream<S, F>(
    upstream: S,
    // Set when `upstream` ended on a read timeout rather than its own end.
    read_timeout: crate::stream_timeout::ReadTimeoutSignal,
    // Request clock — what the CALLER waited for.
    started: Instant,
    // Attempt clock — how the UPSTREAM behaved.
    attempt_started: Instant,
    // Already measured when `upstream` replays bytes held back earlier;
    // `None` stamps it on the first frame this relay sees.
    upstream_ttft_ms: Option<u32>,
    content_cap: Option<u32>,
    eos_scan: Option<EosOutputScan>,
    // The model name the caller addressed, restamped onto the snapshot
    // frames so a streamed response echoes the alias like a buffered one.
    client_facing_model: String,
    // Context tags applied to the forwarded frames only; the usage and
    // capture parsers read each frame as the upstream sent it.
    mark: crate::responses_affinity::ResponseMark,
    // Token-estimation fallback context (AISIX-Cloud#1074); see
    // `ResponsesUsageGuard::estimator`.
    estimator: Option<crate::token_estimate::Estimator>,
    // Set under a window output policy: frames go out as each window scans
    // clean.
    mut window: Option<VerbatimWindow>,
    stream_tail: StreamTail,
    on_complete: F,
) -> impl futures::Stream<Item = Result<bytes::Bytes, axum::BoxError>>
where
    S: futures::Stream<Item = reqwest::Result<bytes::Bytes>> + Send + 'static,
    F: FnOnce(ResponseUsage, String, StreamOutputOutcome) + Send + 'static,
{
    // The scan and the token-estimation fallback read the same assembled
    // output text the capture produces, so the accumulator is now ALWAYS
    // on (AISIX-Cloud#1074) — whether estimation is needed is only known
    // at end-of-stream — with the estimation cap as the floor. The cap
    // bounds delta accumulation; a terminal event's full output text is
    // instead bounded by MAX_SSE_FRAME_BYTES (an oversized frame
    // never parses). The end-of-stream scan reads all of it, so with one
    // the accumulator is unbounded; `CapturedContent::new` re-truncates
    // to the exporter cap either way.
    let capture_cap = Some(if eos_scan.is_some() {
        usize::MAX
    } else {
        content_cap
            .map(|cap| cap as usize)
            .unwrap_or(0)
            .max(crate::token_estimate::OUTPUT_ACCUMULATION_CAP)
    });
    // Re-attach the request span: the body is polled after the request-id
    // middleware returns, so the end-of-stream output-guardrail scan
    // (`EosOutputScan::observe`) would otherwise log without a
    // `request_id` (AISIX-Cloud#1060).
    let wrapper = stream_tail.clone();
    wrapper.wrap(crate::request_id::in_request_span(async_stream::stream! {
        let mut guard = ResponsesUsageGuard {
            slot: Some((
                on_complete,
                upstream_ttft_ms.map(|upstream_ttft_ms| ResponseUsage {
                    upstream_ttft_ms,
                    ..Default::default()
                }),
                capture_cap.map(SseTextCapture::new).map(|c| {
                    if eos_scan.is_some() {
                        c.keep_segments()
                    } else {
                        c
                    }
                }),
            )),
            estimate: crate::token_estimate::StreamEstimate::new(estimator),
            outcome: StreamOutputOutcome::default(),
        };
        futures::pin_mut!(upstream);
        let mut buf: Vec<u8> = Vec::new();
        // The window a fail-open cap released: it no longer holds or scans,
        // only rewrites the frames that repeat a whole text.
        let mut released: Option<VerbatimWindow> = None;
        let mut first_frame_seen = upstream_ttft_ms.is_some();
        let mut finish = AnswerFinish::single(&client_facing_model);
        // The upstream failed after its finished answer: the response ends
        // here.
        let mut late_failure = false;
        let mut live_copy: Option<Vec<u8>> = eos_scan.is_some().then(Vec::new);
        while let Some(item) = if late_failure { None } else { upstream.next().await } {
            if let Ok(bytes) = &item {
                // Accumulate, then drain every COMPLETE frame — restamped with
                // the caller's model name — into `forward`. The client receives
                // whole frames, never a partial one; `buf` keeps the trailing
                // remainder until its terminator arrives.
                buf.extend_from_slice(bytes);
                let mut forward: Vec<u8> = Vec::new();
                let (usage_acc, capture) = guard.parts();
                // Under a window the capture reads what goes out.
                let drained = drain_responses_sse_frames(
                    &mut buf,
                    usage_acc,
                    capture.filter(|_| window.is_none() && released.is_none()),
                    attempt_started,
                    &mut first_frame_seen,
                    &client_facing_model,
                    &mark,
                    &mut forward,
                    &mut finish,
                );
                let terminal = drained.terminal;
                late_failure = drained.late_failure;
                // Bound the frame buffer: the happy path drains complete frames
                // above so `buf` only holds a partial trailing frame. A
                // non-conformant upstream streaming bytes without a blank-line
                // terminator would otherwise grow `buf` unboundedly; release the
                // un-terminated remainder downstream rather than OOM. Delivery is
                // preserved — only this frame's usage parse and model restamp
                // are lost.
                //
                // The restamp cannot be recovered here, and not for want of
                // trying: at the cap the frame is genuinely still arriving, so
                // its JSON is incomplete, so `json_splice` refuses it and falls
                // back to verbatim by design.
                if buf.len() > aisix_gateway::sse::MAX_SSE_FRAME_BYTES {
                    if let Some(win) = window.as_mut() {
                        // Held text cannot be released past a frame no scan
                        // can read: refuse, as the hold-back relays do.
                        tracing::warn!(
                            guardrail_hook = "output",
                            buffered = buf.len(),
                            "streaming /v1/responses buffered an unterminated SSE frame past \
                             the cap; failing closed rather than releasing it unscanned",
                        );
                        let (out, refusal, _) = win.offer(&mut guard, &forward).await;
                        if !out.is_empty() {
                            yield Ok(bytes::Bytes::from(out));
                        }
                        let (name, unavailable) = refusal
                            .unwrap_or((None, Some(crate::error::TAG_UNSCANNABLE_BODY.to_owned())));
                        if let Some(win) = window.as_mut() {
                            yield Ok(win.refuse(&mut guard, name.as_deref(), unavailable.as_deref()).await);
                        }
                        return;
                    }
                    tracing::warn!(
                        buffered = buf.len(),
                        "responses stream: SSE frame buffer exceeded cap without a \
                         terminator; releasing it unparsed (usage parsing and model \
                         restamp skipped)"
                    );
                    forward.append(&mut buf);
                }
                if let Some(win) = window.as_mut() {
                    let (out, refusal, live) = win.offer(&mut guard, &forward).await;
                    if live {
                        released = window.take();
                    }
                    if !out.is_empty() {
                        let mut out = out;
                        let (usage_acc, _) = guard.parts();
                        let acc = usage_acc.get_or_insert_with(Default::default);
                        if acc.downstream_latency_ms == 0 {
                            acc.downstream_latency_ms =
                                crate::attempt::measured_ms(started.elapsed());
                        }
                        if sse_has_terminal_event(&out) {
                            if let Some(filled) = guard.counted_ahead().await {
                                out = estimated_usage_into_sse(&out, &filled);
                            }
                            // Some clients close the connection right here.
                            let (usage_acc, _) = guard.parts();
                            usage_acc.get_or_insert_with(Default::default).reached_end =
                                refusal.is_none();
                        }
                        yield Ok(bytes::Bytes::from(out));
                    }
                    if let Some((guardrail_name, unavailable)) = refusal {
                        if let Some(win) = window.as_mut() {
                            yield Ok(win.refuse(&mut guard, guardrail_name.as_deref(), unavailable.as_deref()).await);
                        }
                        return;
                    }
                    continue;
                }
                // Nothing completed yet — keep reading rather than yielding an
                // empty chunk.
                if forward.is_empty() {
                    continue;
                }
                // The first forward is what the caller waited for.
                let (usage_acc, _) = guard.parts();
                let acc = usage_acc.get_or_insert_with(Default::default);
                if acc.downstream_latency_ms == 0 {
                    acc.downstream_latency_ms =
                        crate::attempt::measured_ms(started.elapsed());
                }
                // Past a fail-open cap, a frame repeating a whole text reads
                // as the client received it, masks decided before included.
                if let Some(win) = released.as_mut() {
                    forward = win.hold.release_unscanned(&forward);
                    win.sent(&mut guard, &forward);
                }
                // The terminal event reports the usage the record gets,
                // estimate included, so it is counted before it is released.
                if terminal {
                    if let Some(filled) = guard.counted_ahead().await {
                        forward = estimated_usage_into_sse(&forward, &filled);
                    }
                    // Some clients close the connection right here.
                    let (usage_acc, _) = guard.parts();
                    usage_acc.get_or_insert_with(Default::default).reached_end = true;
                    if eos_scan.is_some() {
                        stream_tail.terminal();
                    }
                }
                crate::messages::keep_live_copy(&mut live_copy, &forward);
                yield Ok(bytes::Bytes::from(forward));
                continue;
            }
            // A mid-stream Err is forwarded as-is.
            if let Err(e) = &item {
                let err = crate::dispatch::reqwest_error_to_bridge(e, attempt_started);
                if finish.completes_despite(&err) {
                    late_failure = true;
                    break;
                }
                let (usage_acc, _) = guard.parts();
                crate::attempt::StreamFailure::record(
                    &mut usage_acc.get_or_insert_with(Default::default).failure,
                    &err,
                );
            }
            if let Some(win) = window.as_mut() {
                win.capture_held(&mut guard);
                guard.count_ahead().await;
                yield item.map_err(Into::into);
                return;
            }
            guard.count_ahead().await;
            yield item.map_err(Into::into);
        }
        crate::attribution::note_upstream_stream_ended();
        // An answer the upstream stopped part-way through ends as a transport
        // failure does, once what it did send has gone out.
        let mut cut_short: Option<axum::BoxError> = None;
        if let Some(e) = read_timeout.fired() {
            if finish.completes_despite(&e) {
                late_failure = true;
            } else {
                let (usage_acc, _) = guard.parts();
                crate::attempt::StreamFailure::record(
                    &mut usage_acc.get_or_insert_with(Default::default).failure,
                    &e,
                );
                cut_short = Some(e.into());
            }
        }
        if late_failure {
            // The terminal event already went by; a frame left unfinished
            // after it is part of the failure.
            buf.clear();
        }
        // A non-conformant upstream can end without terminating its last
        // frame. Those bytes were never forwarded (they are still the partial
        // tail), so release them now rather than truncating the response.
        //
        // Restamp it on the way out. Mid-stream a fragment is a frame still
        // arriving and must be held, but the upstream has now ended: this is
        // a final frame it never terminated, and on this surface that is
        // `response.completed` — the event an SDK builds its final Response
        // object from. Same reasoning as `model_echo::restamp_sse_buffer`,
        // and this path reaches it without any guardrail attached.
        if let Some(mut win) = window.take() {
            // A final frame the upstream never terminated is completed and
            // offered like the rest; one that does not parse is dropped.
            let mut tail: Vec<u8> = Vec::new();
            if !buf.is_empty() {
                let pad: &[u8] = if buf.ends_with(b"\n") { b"\n" } else { b"\n\n" };
                buf.extend_from_slice(pad);
                let (usage_acc, _) = guard.parts();
                drain_responses_sse_frames(
                    &mut buf,
                    usage_acc,
                    None,
                    attempt_started,
                    &mut first_frame_seen,
                    &client_facing_model,
                    &mark,
                    &mut tail,
                    &mut finish,
                );
                tail.append(&mut buf);
            }
            let (mut out, refusal, _) = win.offer(&mut guard, &tail).await;
            {
                // Delivered unless something still has to go out.
                let (usage_acc, _) = guard.parts();
                usage_acc.get_or_insert_with(Default::default).reached_end =
                    out.is_empty() && !win.hold.holds_frames();
            }
            let refusal = match refusal {
                Some(r) => Some(r),
                None => win.finish(&mut guard, &mut out).await,
            };
            if !out.is_empty() {
                let (usage_acc, _) = guard.parts();
                let acc = usage_acc.get_or_insert_with(Default::default);
                if acc.downstream_latency_ms == 0 {
                    acc.downstream_latency_ms =
                        crate::attempt::measured_ms(started.elapsed());
                }
                if sse_has_terminal_event(&out) {
                    if let Some(filled) = guard.counted_ahead().await {
                        out = estimated_usage_into_sse(&out, &filled);
                    }
                }
                let (usage_acc, _) = guard.parts();
                usage_acc.get_or_insert_with(Default::default).reached_end = refusal.is_none();
                yield Ok(bytes::Bytes::from(out));
            }
            if let Some((guardrail_name, unavailable)) = refusal {
                yield Ok(win.refuse(&mut guard, guardrail_name.as_deref(), unavailable.as_deref()).await);
                return;
            }
            guard.count_ahead().await;
            guard.complete();
            if let Some(err) = cut_short {
                yield Err(crate::passthrough_route::abort_relay(err).await);
            }
            return;
        }
        if !buf.is_empty() {
            // Parse it before releasing it. On this surface the unterminated
            // final frame is `response.completed`, which carries the
            // authoritative token counts and `response.id`: forwarding it to
            // the caller while never reading it handed them real usage in the
            // body and recorded estimated counts, with no provider request id,
            // in the UsageEvent. Completing the terminator the upstream left
            // off lets the normal drain read it; the drain consumes `buf`, and
            // stripping back exactly what was added hands the client its own
            // bytes.
            //
            // Pad by what is MISSING, not a fixed `\n\n`: a tail already
            // ending in one `\n` needs one more, and padding two would make
            // `find_frame_end` end the frame one byte early, so the strip
            // below would eat the newline the upstream actually sent.
            let pad: &[u8] = if buf.ends_with(b"\n") { b"\n" } else { b"\n\n" };
            buf.extend_from_slice(pad);
            let mut drained: Vec<u8> = Vec::new();
            let (usage_acc, capture) = guard.parts();
            let DrainedFrames { terminal, .. } = drain_responses_sse_frames(
                &mut buf,
                usage_acc,
                capture.filter(|_| released.is_none()),
                attempt_started,
                &mut first_frame_seen,
                &client_facing_model,
                &mark,
                &mut drained,
                &mut finish,
            );
            let mut tail = match drained.len().checked_sub(pad.len()) {
                // Drop only the bytes this branch appended.
                Some(n) if drained.ends_with(pad) => drained[..n].to_vec(),
                _ => drained,
            };
            if let Some(win) = released.as_mut() {
                // Completed with its terminator to be read as a frame, then
                // handed back as the upstream sent it.
                let mut framed = tail.clone();
                framed.extend_from_slice(pad);
                let mut out = win.hold.release_unscanned(&framed);
                if out.ends_with(pad) {
                    out.truncate(out.len() - pad.len());
                }
                win.sent(&mut guard, &out);
                tail = out;
            }
            if terminal {
                if let Some(filled) = guard.counted_ahead().await {
                    tail = estimated_usage_into_sse(&tail, &filled);
                }
                if eos_scan.is_some() && cut_short.is_none() {
                    stream_tail.terminal();
                }
            }
            let (usage_acc, _) = guard.parts();
            let acc = usage_acc.get_or_insert_with(Default::default);
            if acc.downstream_latency_ms == 0 {
                acc.downstream_latency_ms =
                    crate::attempt::measured_ms(started.elapsed());
            }
            // The copy is walked frame by frame, so the final frame gets the
            // terminator the upstream left off.
            crate::messages::keep_live_copy(&mut live_copy, &[tail.as_slice(), b"\n\n"].concat());
            yield Ok(bytes::Bytes::from(tail));
        }
        // Upstream EOF — the response was delivered in full. Record that
        // before the scan below, which awaits a remote provider and is a
        // routine drop point for clients that close on the terminal frame.
        {
            let (usage_acc, _) = guard.parts();
            usage_acc.get_or_insert_with(Default::default).reached_end = true;
        }
        // Clean end-of-stream: run the monitor observation (needs async, so
        // it can't live in the Drop guard), then complete explicitly. The
        // scan awaits a remote guardrail provider, and SDK clients routinely
        // close the connection right after the terminal frame — dropping
        // this generator at that await. The guard therefore MUST stay armed
        // across the scan: its Drop then still emits the usage event (with
        // the captured text, without hits — same as any disconnect). Taking
        // the slot before the await would silently lose the event for a
        // fully-delivered stream.
        let hits = match eos_scan {
            Some(scan) => {
                if cut_short.is_none() {
                    stream_tail.over();
                }
                let (usage, capture) = guard.parts();
                let failed = usage.as_ref().is_some_and(|u| u.failure.is_some());
                let text = capture
                    .as_ref()
                    .map(|c| c.scan_text())
                    .unwrap_or_default();
                // The slots the buffered branch's mask walker would rewrite,
                // off the frames that went out; off the accumulated text once
                // their copy outgrew its bound (#1027).
                let segments = crate::redact::collect_segments(|g| {
                    if let Some(frames) = &live_copy {
                        let _ = crate::redact::redact_responses_sse(g, frames);
                    } else if let Some(c) = &capture {
                        c.offer(g);
                    }
                });
                // A failed stream with no text is not a response to judge.
                if text.is_empty() && failed {
                    Vec::new()
                } else {
                    scan.observe(&text, Some(segments)).await
                }
            }
            None => Vec::new(),
        };
        guard.outcome.hits.extend(hits);
        guard.count_ahead().await;
        guard.complete();
        if let Some(err) = cut_short {
            yield Err(crate::passthrough_route::abort_relay(err).await);
        }
    }))
}

/// Collect the assistant's output text from a Responses-API response object
/// for output-guardrail scanning (#719/#546):
/// - the `text` of every `output_text` content part of message items, and
/// - the `name` + `arguments` (function calls) / `input` (custom tool calls)
///   of tool-call items — these are **top-level** item fields, not under
///   `content[]`, so without scanning them a blocked literal placed in a
///   tool-call's arguments would bypass the output guardrail. The chat
///   surface scans tool-call output too (`ChatResponse::guardrail_output_text`,
///   the #448 fix); this keeps the surfaces symmetric.
///
/// Reasoning items are excluded (out of output-guardrail scope, matching
/// the chat surface). That used to be left to the shape — the comment here
/// said they carry `summary`, not `content`, so they are naturally
/// skipped — but a reasoning item DOES carry `content[]` with `text`
/// parts, and the walk below reads `content` off every item regardless of
/// type, so generated reasoning was reaching the output scan. The skip is
/// explicit now.
/// <https://platform.openai.com/docs/api-reference/responses/object>
pub(crate) fn responses_output_text(resp: &Value) -> String {
    responses_output_text_as(resp, false)
}

/// The text of a Response object's reasoning items, which are billed as
/// output but are no part of the answer.
fn responses_reasoning_text(resp: &Value) -> String {
    resp.get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("reasoning"))
        .flat_map(|item| [item.get("summary"), item.get("content")])
        .flatten()
        .map(responses_value_text)
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// What the model generated in a buffered Response object, for the token
/// estimate.
fn responses_estimate_text(resp: &Value) -> String {
    let reasoning = responses_reasoning_text(resp);
    let output = responses_output_text(resp);
    if reasoning.is_empty() {
        return output;
    }
    format!("{reasoning}\n{output}")
}

/// [`responses_estimate_text`] of a buffered SSE body.
fn responses_sse_estimate_text(bytes: &[u8]) -> String {
    let mut capture = SseTextCapture::new(crate::token_estimate::OUTPUT_ACCUMULATION_CAP);
    for payload in crate::redact::sse_frame_payloads(bytes) {
        if let Ok(event) = serde_json::from_str::<Value>(payload.trim()) {
            capture.observe(&event);
        }
    }
    capture.estimate_text().into_owned()
}

/// [`responses_output_text`] as a guardrail reads it: a tool call's
/// `arguments` by `aisix_gateway::tool_calls::arguments_scan_text`.
pub(crate) fn responses_output_scan_text(resp: &Value) -> String {
    responses_output_text_as(resp, true)
}

fn responses_output_text_as(resp: &Value, scan: bool) -> String {
    responses_output_texts(resp)
        .into_iter()
        .map(|piece| {
            if scan && piece.arguments {
                aisix_gateway::tool_calls::arguments_scan_text(&piece.text).into_owned()
            } else {
                piece.text
            }
        })
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Each client-visible text of a Response object's output, in order.
fn responses_output_texts(resp: &Value) -> Vec<ToolPiece> {
    resp.get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(responses_output_item_texts)
        .collect()
}

/// The client-visible texts on one Responses output item. This is shared by
/// terminal `response.*` snapshots and standalone `response.output_item.*`
/// stream events so either wire form receives the same output protection.
fn responses_output_item_texts(item: &Value) -> Vec<ToolPiece> {
    if item.get("type").and_then(|t| t.as_str()) == Some("reasoning") {
        return Vec::new();
    }
    let content = item.get("content").and_then(Value::as_array);
    // Tool-call items carry caller-visible model output under top-level
    // `name`/`arguments` (function_call) or `name`/`input` (custom tool).
    let text = |key| item.get(key).and_then(Value::as_str);
    content
        .into_iter()
        .flatten()
        .filter_map(responses_visible_part_text)
        .chain(text("name"))
        .map(|t| ToolPiece::of(None, t.to_owned()))
        .chain(item_arguments(item).map(|a| ToolPiece::arguments(None, a.into_owned())))
        .chain(text("input").map(|t| ToolPiece::of(None, t.to_owned())))
        .collect()
}

/// One client-visible Responses message part. A refusal has its own field,
/// unlike the ordinary text part types.
fn responses_visible_part_text(part: &Value) -> Option<&str> {
    match part.get("type").and_then(Value::as_str) {
        Some("output_text" | "text" | "input_text") => part.get("text").and_then(Value::as_str),
        Some("refusal") => part.get("refusal").and_then(Value::as_str),
        _ => None,
    }
}

/// The client-visible texts of one official Responses streaming event that
/// is not a delta. A standalone aggregate is authoritative: providers may
/// omit deltas and end after this frame, so it cannot rely on a later
/// terminal snapshot for output enforcement.
fn responses_whole_texts(event: &Value) -> Vec<ToolPiece> {
    let field = |key| event.get(key).and_then(Value::as_str);
    let text = |key| field(key).map(|t| ToolPiece::of(None, t.to_owned()));
    let pieces = |pieces: Vec<Option<ToolPiece>>| pieces.into_iter().flatten().collect();
    match event.get("type").and_then(Value::as_str) {
        Some("response.output_text.done") => pieces(vec![text("text")]),
        Some("response.refusal.done") => pieces(vec![text("refusal")]),
        Some("response.function_call_arguments.done" | "response.mcp_call_arguments.done") => {
            pieces(vec![
                text("name"),
                field("arguments").map(|a| ToolPiece::arguments(None, a.to_owned())),
            ])
        }
        Some("response.custom_tool_call_input.done") => pieces(vec![text("name"), text("input")]),
        Some("response.content_part.added" | "response.content_part.done") => pieces(vec![event
            .get("part")
            .and_then(responses_visible_part_text)
            .map(|t| ToolPiece::of(None, t.to_owned()))]),
        Some("response.output_item.added" | "response.output_item.done") => event
            .get("item")
            .map(responses_output_item_texts)
            .unwrap_or_default(),
        Some("response.completed" | "response.incomplete" | "response.failed") => event
            .get("response")
            .map(responses_output_texts)
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Collect the assistant's streamed output text from a buffered
/// Responses-API SSE response (#719/#546). Prefers the authoritative full
/// output carried on a terminal `response` event — `response.completed`,
/// **and also `response.incomplete` / `response.failed`**, which carry the
/// same full `output[]` (incl. tool-call items) and fire routinely (e.g.
/// `max_output_tokens` truncation). Falls back to concatenating the streamed
/// deltas when no terminal `response` object is present (truncated/aborted):
/// both `response.output_text.delta` / `response.refusal.delta` (assistant
/// text or refusal) and
/// `response.function_call_arguments.delta` (tool-call args stream via their
/// own event, NOT output_text) — otherwise blocked tool-call args would leak
/// on a stream that never reaches a terminal object. The `type` field on each
/// `data:` JSON line drives the dispatch.
/// <https://platform.openai.com/docs/api-reference/responses-streaming>
fn responses_sse_output_text(bytes: &[u8]) -> String {
    let mut deltas = String::new();
    // Per FRAME, not per line: a frame's payload is all of its `data:`
    // lines joined, so reading them one at a time both truncates such a
    // payload and disagrees with the redaction pass about what the frame
    // carries (#1100).
    for payload in crate::redact::sse_frame_payloads(bytes) {
        let data = payload.trim();
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        let json: Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(_) => continue,
        };
        match json.get("type").and_then(|t| t.as_str()) {
            Some("response.completed" | "response.incomplete" | "response.failed") => {
                if let Some(resp) = json.get("response") {
                    let full = responses_output_text(resp);
                    if !full.is_empty() {
                        return full;
                    }
                }
            }
            Some("response.output_text.delta" | "response.refusal.delta") => {
                if let Some(d) = json.get("delta").and_then(|d| d.as_str()) {
                    deltas.push_str(d);
                }
            }
            // Tool-call argument deltas across all tool kinds — function calls,
            // MCP tool calls, and custom tools each stream their args/input via
            // their own event, not output_text.delta. On a terminal `response`
            // object these are already covered by responses_output_text; this
            // matters only when the stream aborts before any terminal object.
            // Concatenate WITHOUT a separator — these are pieces of one call's
            // string; a separator would split a literal that streamed across
            // two deltas (e.g. "BLOCK"+"ME") and miss the match.
            Some(
                "response.function_call_arguments.delta"
                | "response.mcp_call_arguments.delta"
                | "response.custom_tool_call_input.delta",
            ) => {
                if let Some(d) = json.get("delta").and_then(|d| d.as_str()) {
                    deltas.push_str(d);
                }
            }
            _ => {}
        }
    }
    deltas
}

/// The text the buffered output guardrail evaluates. Unlike content capture
/// and token estimation, it reads every authoritative stream carrier: a clean
/// delta followed by a different `.done`, item, part, or terminal snapshot
/// must still block rather than being hidden by terminal precedence. A text
/// repeated exactly is read once.
pub(crate) fn responses_sse_guardrail_text(bytes: &[u8]) -> String {
    let mut text = crate::sse_window::ScanText::default();
    for payload in crate::redact::sse_frame_payloads(bytes) {
        let data = payload.trim();
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        let Ok(event) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        push_responses_scan_text(&mut text, &event);
    }
    text.text().into_owned()
}

/// Add what a guardrail reads of one Responses stream event to `text`: a
/// call's argument deltas join per call and are read whole
/// ([`ScanText::push_arguments`](crate::sse_window::ScanText::push_arguments)),
/// and an event that is not a delta adds each text the stream has not
/// carried yet.
fn push_responses_scan_text(text: &mut crate::sse_window::ScanText, event: &Value) {
    let Some(key) = responses_delta_key(event) else {
        for piece in responses_whole_texts(event) {
            if !text.carries(&piece) {
                piece.push_to(text);
            }
        }
        return;
    };
    let delta = event.get("delta").and_then(Value::as_str).unwrap_or("");
    if matches!(
        event.get("type").and_then(Value::as_str),
        Some("response.function_call_arguments.delta" | "response.mcp_call_arguments.delta")
    ) {
        text.push_arguments(Some(&key), delta);
    } else {
        text.push(Some(&key), delta);
    }
}

/// [`push_responses_scan_text`] with a call's arguments as the client reads
/// them, for the content capture and the token estimate.
fn push_responses_text(text: &mut crate::sse_window::ScanText, event: &Value) {
    let Some(key) = responses_delta_key(event) else {
        for piece in responses_whole_texts(event) {
            let piece = ToolPiece::of(None, piece.text);
            if !text.carries(&piece) {
                piece.push_to(text);
            }
        }
        return;
    };
    text.push(
        Some(&key),
        event.get("delta").and_then(Value::as_str).unwrap_or(""),
    );
}

/// The text a Responses `*.delta` event is a piece of: its item's part.
/// Deltas of one part join as sent; anything else is a text of its own
/// (`None`).
fn responses_delta_key(event: &Value) -> Option<String> {
    let kind = event.get("type").and_then(Value::as_str)?;
    if !matches!(
        kind,
        "response.output_text.delta"
            | "response.refusal.delta"
            | "response.function_call_arguments.delta"
            | "response.mcp_call_arguments.delta"
            | "response.custom_tool_call_input.delta"
    ) {
        return None;
    }
    let number = |field| event.get(field).and_then(Value::as_u64).unwrap_or(0);
    let item = match event.get("item_id").and_then(Value::as_str) {
        Some(id) => Cow::Borrowed(id),
        None => Cow::Owned(number("output_index").to_string()),
    };
    let part = number("content_index").to_string();
    Some([kind, &item, &part].join("/"))
}

/// Copy the upstream `content-type` onto the client response and stamp the
/// `x-aisix-request-id` header. Shared by the streaming verbatim-passthrough
/// and buffered hold-back paths.
fn apply_passthrough_headers(
    response: &mut Response,
    upstream_headers: &axum::http::HeaderMap,
    request_id: &str,
) {
    if let Some(ct) = upstream_headers.get("content-type") {
        if let Ok(hv) = HeaderValue::from_bytes(ct.as_bytes()) {
            response
                .headers_mut()
                .insert(axum::http::header::CONTENT_TYPE, hv);
        }
    }
    if let Ok(hv) = HeaderValue::from_str(request_id) {
        response
            .headers_mut()
            .insert(HeaderName::from_static("x-aisix-request-id"), hv);
    }
}

/// Issue #404: push one `UsageEvent` onto cp-api's telemetry sink
/// and fan it out to per-env OTLP exporters. Mirrors the shape of
/// `embeddings::emit_usage_event` (#402) for the fields that matter
/// to /v1/responses, with one extension: `reasoning_tokens` is
/// surfaced for o1/o3/GPT-5 class models. `inbound_protocol` is
/// `"openai"` — the Responses API is OpenAI-shaped on the wire even when
/// the resolved model is bridged to a non-OpenAI provider (#825).
///
/// Other fields left at `UsageEvent::default()`:
///   - cache_creation_tokens / cache_read_tokens — populated only on the
///     #825 cross-provider bridge path (Anthropic backends); 0 otherwise
///   - finish_reason — derived from the client-facing result at the
///     emission chokepoint (`usage_attr::emit_usage`)
///   - cache_status / cache_hit_* / ttft_ms — no caching/streaming
///     surface on Responses API non-streaming
///   - served_by_model / routing_* — Responses doesn't run routing
///
/// `provider_kind` / `provider_featured` / `branded_provider` / `pk_label` /
/// `byo_label` are populated from the resolved target's ProviderKey
/// `telemetry_tags` (AISIX-Cloud#867) — same lookup as `/v1/messages` and
/// `/v1/chat/completions`, so Codex (`/v1/responses`) logs carry the upstream
/// vendor + PK label the dashboard's Logs detail shows. Empty `provider_key_id`
/// (pre-dispatch error) bypasses the lookup → wire NULL.
#[allow(clippy::too_many_arguments)]
fn emit_usage_event(
    state: &ProxyState,
    // The request's snapshot, resolved by the caller (#941). The row
    // lookup stays here because each event names its OWN attempt's key,
    // but it is now ONE lookup feeding both the wire attribution tags and
    // the `provider_key_name` metric label.
    snap: &aisix_core::AisixSnapshot,
    // Resolved by the caller so the winning attempt's row is read ONCE for
    // both this event and the handler's `record` (#941 audit L2). The
    // stream-end callers resolve their own against a fresh snapshot.
    pk: &ResolvedPk<'_>,
    request_id: &str,
    model_id: &str,
    requested_model: &str,
    metric_model: &str,
    caller: crate::request_metrics::Caller<'_>,
    // Metric labels the UsageEvent has no field for (AISIX-Cloud#1234
    // follow-up): the wire struct is the CP contract, so they ride
    // alongside rather than in it.
    provider: &str,
    upstream_model: &str,
    status_code: u16,
    elapsed: Duration,
    usage: &ResponseUsage,
    client: &ClientContext,
    attempt: AttemptInfo,
    guardrail_blocked: bool,
    // Per-detector PII mask counts (#932), input + output merged. Detector
    // names only, never matched values. Empty = no redaction.
    redacted_entity_counts: crate::redact::RedactionCounts,
    // Monitor-mode guardrail observations (AISIX-Cloud#562), input +
    // output merged.
    guardrail_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    // Captured request/response content for content-capturing exporters
    // (AISIX-Cloud#947). Forwarded only to `fan_out`, never to the CP sink.
    content: Option<&CapturedContent>,
    // Whether this event ends the request (AISIX-Cloud#1279).
    terminal: bool,
    // Whether the work this event describes actually reached an upstream —
    // false for a pre-dispatch failure, whose `elapsed` is handler time.
    dispatched: bool,
    // The request's enforced-guardrail audit handle (AISIX-Cloud#1330).
    audit: &crate::usage_attr::GuardrailAudit,
) {
    let tags = pk.telemetry_tags();
    let mut event = UsageEvent {
        request_id: request_id.to_string(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        model_id: model_id.to_string(),
        api_key_id: caller.api_key_id.to_string(),
        requested_model: requested_model.to_string(),
        prompt_tokens: usage.prompt_tokens,
        completion_tokens: aisix_gateway::chat::recorded_completion_tokens(
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.reasoning_tokens,
            usage.reasoning_folded_into_completion,
            usage.upstream_total_tokens,
        ),
        total_tokens: usage.upstream_total_tokens,
        cached_prompt_tokens: usage.cached_prompt_tokens,
        cache_write_tokens: usage.cache_write_tokens,
        modality_tokens: usage.modality,
        cache_creation_ttl: usage.cache_creation_ttl,
        reasoning_tokens: usage.reasoning_tokens,
        // Anthropic cache counters (#825 cross-provider path); 0 on the
        // verbatim OpenAI path.
        cache_creation_tokens: usage.cache_creation_tokens,
        cache_read_tokens: usage.cache_read_tokens,
        usage_estimated: usage.usage_estimated,
        estimated_counts: usage.estimated_counts,
        upstream_latency_ms: crate::attempt::measured_ms(elapsed),
        upstream_ttft_ms: usage.upstream_ttft_ms,
        downstream_latency_ms: usage.downstream_latency_ms,
        status_code,
        provider_request_id: usage.provider_request_id.clone(),
        provider_model_version: usage.provider_model_version.clone(),
        service_tier: usage.service_tier.clone(),
        inbound_protocol: "openai".to_string(),
        attempt_index: attempt.index,
        attempt_kind: attempt.kind,
        attempt_model: attempt.model,
        error_class: attempt.error_class,
        error_message: attempt.error_message,
        provider_kind: sanitize_tag(tags.kind.map(|k| k.as_str().to_owned()).unwrap_or_default()),
        provider_featured: tags.featured,
        branded_provider: sanitize_tag(tags.branded_provider.unwrap_or_default()),
        pk_label: sanitize_tag(tags.pk_label.unwrap_or_default()),
        byo_label: sanitize_tag(tags.byo_label.unwrap_or_default()),
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        request_headers: client.request_headers.clone(),
        guardrail_blocked,
        redacted_entity_counts,
        guardrail_monitor_hits,
        // See `emit_zero_token_event`: request-scoped, so terminal only.
        applied_guardrails: crate::usage_attr::applied_guardrails(audit),
        guardrail_enforced_hits: crate::usage_attr::terminal_enforced_hits(terminal, audit),
        guardrail_scores: crate::usage_attr::terminal_guardrail_scores(terminal, audit),
        guardrail_bypassed_reason: crate::usage_attr::bypass_reason(audit),
        ..Default::default()
    };
    event.reasoning_unfolded_from_completion = usage
        .completion_tokens
        .saturating_sub(event.completion_tokens);
    crate::usage_attr::apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
    crate::usage_attr::report_findings(&mut event, terminal, audit);
    let usage_model = crate::usage_attr::usage_event_model_label(snap, requested_model);
    crate::usage_attr::emit_usage(
        state,
        snap,
        crate::operation::RESPONSES,
        event,
        crate::usage_attr::usage_attribution(&usage_model, pk),
        content,
        client.trace.as_ref(),
        terminal,
        dispatched,
    );
    // AISIX-Cloud#1044: token volume by inbound client type × model. Codex
    // traffic arrives on /v1/responses, so leaving this endpoint out of the
    // by-client series made an allowlisted client invisible in it. All three
    // usage-bearing paths (non-streaming, verbatim streaming, bridge
    // streaming) funnel through here. `requested_model` resolved at dispatch
    // on every path that reaches this emit, so the label is bounded by the
    // configured model set. The shared call below also keeps the per-key
    // `aisix_llm_*_tokens_total` families on the same path.
    // #1002: cache-inclusive total via the shared helper — cache counters are
    // non-zero only on the #825 Anthropic bridge path.
    let total_all = total_tokens_with_cache(
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.cache_creation_tokens,
        usage.cache_read_tokens,
    );
    crate::request_metrics::record_usage(
        state,
        "/v1/responses",
        caller,
        crate::request_metrics::Upstream {
            provider,
            model: metric_model,
            upstream_model,
            pk: pk.labels(),
            ..Default::default()
        },
        crate::request_metrics::Tokens {
            input: usage.prompt_tokens,
            output: usage.completion_tokens,
            total: total_all.min(u64::from(u32::MAX)) as u32,
            cached: usage.cached_prompt_tokens,
            cache_read: usage.cache_read_tokens,
            cache_creation: usage.cache_creation_tokens,
            client_type: client.client_type(),
        },
    );
    if usage.upstream_ttft_ms > 0 {
        let (bounded_model, bounded_upstream) =
            crate::usage_attr::metric_model_label_pair(snap, metric_model, upstream_model);
        let ttft = Duration::from_millis(u64::from(usage.upstream_ttft_ms));
        state.metrics.record_ttft(
            LatencyLabels {
                endpoint: "/v1/responses",
                model: bounded_model.as_ref(),
                provider,
                status: status_code,
                streaming: true,
                details: UsageLabels {
                    endpoint: "/v1/responses",
                    inbound_protocol: "openai",
                    upstream_protocol: pk.labels().protocol(),
                    provider,
                    model: bounded_model.as_ref(),
                    upstream_model: bounded_upstream.as_ref(),
                    provider_key_id: pk.labels().id(),
                    provider_key_name: pk.labels().name(),
                    api_key_id: caller.api_key_id,
                    api_key_name: caller.api_key_name,
                    team_id: caller.team_id,
                    team_name: caller.team_name,
                    user_id: caller.user_id,
                    user_name: caller.user_name,
                },
            },
            ttft,
            Duration::from_millis(u64::from(usage.downstream_latency_ms)),
        );
    }
}

/// Emit a zero-token `UsageEvent` for a failed / pre-dispatch attempt
/// (#655). Tokens stay 0; `status_code` + `error_*` carry the failure.
#[allow(clippy::too_many_arguments)]
fn emit_zero_token_event(
    state: &ProxyState,
    snap: &aisix_core::AisixSnapshot,
    request_id: &str,
    model_id: &str,
    requested_model: &str,
    api_key_id: &str,
    provider_key_id: &str,
    status_code: u16,
    elapsed: Duration,
    client: &ClientContext,
    attempt: AttemptInfo,
    // Whether the request ended in a guardrail refusal, from
    // [`ProxyError::is_guardrail_block`]. Request-scoped like the enforced
    // hits below, so it lands on the terminal event only
    // (AISIX-Cloud#1428).
    guardrail_blocked: bool,
    // Per-detector PII mask counts (#932): input masking may have fired
    // before the failure. Empty for most failure classes.
    redacted_entity_counts: crate::redact::RedactionCounts,
    // Monitor-mode guardrail observations (AISIX-Cloud#562) that fired
    // before the failure.
    guardrail_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    // AISIX-Cloud#1013: captured (post-mask) request body for failed
    // requests. Forwarded only to `fan_out`, never to the CP sink.
    content: Option<CapturedContent>,
    // Whether this event ends the request (AISIX-Cloud#1279): true for a
    // pre-dispatch / all-failed terminal, false for a superseded attempt.
    terminal: bool,
    // Whether this attempt actually reached an upstream — false on the
    // pre-dispatch path, true for a recorded failed attempt.
    dispatched: bool,
    // The request's enforced-guardrail audit handle (AISIX-Cloud#1330).
    audit: &crate::usage_attr::GuardrailAudit,
) {
    let pk = ResolvedPk::resolve(snap, provider_key_id).for_attempt(model_id);
    let tags = pk.telemetry_tags();
    let mut event = UsageEvent {
        request_id: request_id.to_string(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        model_id: model_id.to_string(),
        api_key_id: api_key_id.to_string(),
        requested_model: requested_model.to_string(),
        redacted_entity_counts,
        guardrail_monitor_hits,
        upstream_latency_ms: crate::attempt::measured_ms(elapsed),
        status_code,
        inbound_protocol: "openai".to_string(),
        attempt_index: attempt.index,
        attempt_kind: attempt.kind,
        attempt_model: attempt.model,
        error_class: attempt.error_class,
        error_message: attempt.error_message,
        provider_kind: sanitize_tag(tags.kind.map(|k| k.as_str().to_owned()).unwrap_or_default()),
        provider_featured: tags.featured,
        branded_provider: sanitize_tag(tags.branded_provider.unwrap_or_default()),
        pk_label: sanitize_tag(tags.pk_label.unwrap_or_default()),
        byo_label: sanitize_tag(tags.byo_label.unwrap_or_default()),
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        request_headers: client.request_headers.clone(),
        // Guardrails run once per REQUEST, not once per attempt, so a
        // superseded attempt's event would repeat the same hit per retry.
        // Only the terminal event carries them.
        applied_guardrails: crate::usage_attr::applied_guardrails(audit),
        guardrail_enforced_hits: crate::usage_attr::terminal_enforced_hits(terminal, audit),
        guardrail_scores: crate::usage_attr::terminal_guardrail_scores(terminal, audit),
        guardrail_bypassed_reason: crate::usage_attr::bypass_reason(audit),
        // Same rule, same reason as the hits above.
        guardrail_blocked: terminal && guardrail_blocked,
        ..Default::default()
    };
    crate::usage_attr::apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
    crate::usage_attr::report_findings(&mut event, terminal, audit);
    let usage_model = crate::usage_attr::usage_event_model_label(snap, requested_model);
    crate::usage_attr::emit_usage(
        state,
        snap,
        crate::operation::RESPONSES,
        event,
        crate::usage_attr::usage_attribution(&usage_model, &pk),
        content.as_ref(),
        client.trace.as_ref(),
        terminal,
        dispatched,
    );
}

/// Emit one zero-token `UsageEvent` per FAILED attempt of a `/v1/responses`
/// request (#655). The winner / terminal event is emitted separately.
#[allow(clippy::too_many_arguments)]
fn emit_failed_attempts(
    state: &ProxyState,
    snap: &aisix_core::AisixSnapshot,
    request_id: &str,
    requested_model: &str,
    api_key_id: &str,
    client: &ClientContext,
    routing: &RoutingTelemetry,
    // AISIX-Cloud#1279: on the all-failed path the LAST failed attempt's
    // event is the request's terminal emission, so it carries the trace's
    // SERVER + logical spans. False on the success path.
    terminal_last: bool,
    // Whether the request ended in a guardrail refusal (AISIX-Cloud#1428).
    // Rides the same event as the audit handle below, for the same reason.
    guardrail_blocked: bool,
    // The request's enforced-guardrail audit handle (AISIX-Cloud#1330);
    // stamped only on the event this call marks terminal.
    audit: &crate::usage_attr::GuardrailAudit,
) {
    let last_failed = routing.attempts.iter().rposition(|a| !a.success);
    for (i, rec) in routing
        .attempts
        .iter()
        .enumerate()
        .filter(|(_, a)| !a.success)
    {
        emit_zero_token_event(
            state,
            snap,
            request_id,
            // Each failed attempt records the TARGET it actually hit
            // (AISIX-Cloud#790), not the group it was resolved from.
            &rec.target_model_id,
            requested_model,
            api_key_id,
            &rec.provider_key_id,
            rec.status,
            Duration::from_millis(u64::from(rec.latency_ms)),
            client,
            AttemptInfo::from_record(rec),
            guardrail_blocked,
            // Failed attempts carry no per-request redaction detail; the
            // terminal event does.
            crate::redact::RedactionCounts::new(),
            Vec::new(),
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
    model: &str,
    provider: &str,
    api_key_id: &str,
    status: u16,
    elapsed: Duration,
    request_id: &str,
    // Winning attempt's provider response id; `None` when unknown at this
    // point (streaming, guardrail block, pre-dispatch error).
    provider_request_id: Option<&str>,
    routing: &RoutingTelemetry,
    error: Option<&ProxyError>,
) {
    let (error_kind, error) = match error {
        Some(e) => {
            let (kind, msg) = crate::attempt::access_log_error(e);
            (Some(kind), Some(msg))
        }
        None => (None, None),
    };
    // Per #655 the access log stays ONE line per request, carrying the
    // user-perceived `latency` + final status plus a routing summary.
    let summary = routing.access_log_summary();
    let target = crate::attribution::AccessLogTarget::current();
    crate::attribution::emit_access_log(AccessLog {
        method: "POST",
        path: "/v1/responses",
        status,
        latency: elapsed,
        duration: elapsed,
        provider: Some(provider),
        model: Some(model),
        upstream_model: target.upstream_model(),
        provider_key_id: target.provider_key_id(),
        api_key_id: Some(api_key_id),
        prompt_tokens: None,
        completion_tokens: None,
        total_tokens: None,
        request_id,
        provider_request_id: provider_request_id.filter(|s| !s.is_empty()),
        served_by_model: summary.served_by_model,
        routing_attempt_count: summary.attempt_count,
        routing_fallback_count: summary.fallback_count,
        error_kind,
        error: error.as_deref(),
        mcp: None,
        cache: None,
        request_body_bytes: None,
        response_body_bytes: None,
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_answer_of_newlines_is_estimated_as_generated() {
        let answer = |text: &str| {
            serde_json::json!({"output": [{"type": "message",
                "content": [{"type": "output_text", "text": text}]}]})
        };
        assert_eq!(super::responses_estimate_text(&answer("\n")), "\n");
        assert_eq!(super::responses_estimate_text(&answer("\nhi")), "\nhi");
    }

    /// Serializing the borrowed request with only `model` swapped gives the
    /// same bytes as cloning it, rewriting `model` and serializing the clone.
    #[test]
    fn model_renamed_matches_clone_and_rewrite() {
        for body in [
            serde_json::json!({
                "stream": true, "model": "alias", "input": [{"role": "user", "content": "hi"}],
                "tools": [], "metadata": {"model": "kept"}
            }),
            serde_json::json!({"model": null, "input": "quote: \" / slash: \\ / Unicode: 猫"}),
            serde_json::json!({"input": "no model field", "metadata": {"model": 42}}),
        ] {
            let fields = body.as_object().unwrap();
            let mut cloned = body.clone();
            if let Some(model) = cloned.get_mut("model") {
                *model = serde_json::Value::String("upstream\"猫".into());
            }
            assert_eq!(
                serde_json::to_vec(&crate::util::ModelRenamed {
                    fields,
                    model: "upstream\"猫"
                })
                .unwrap(),
                serde_json::to_vec(&cloned).unwrap()
            );
        }
    }

    #[test]
    fn model_rename_fast_path_keeps_every_body_rewrite() {
        use serde_json::json;
        let body = json!({"input": "hi"});
        for (request, rewrite) in [
            (json!(null), false),
            (json!({}), false),
            (json!({"default_headers": {"x-custom": "kept"}}), false),
            (
                json!({"param_renames": {"max_output_tokens": "max_tokens"}}),
                true,
            ),
            (json!({"param_constraints": {}}), true),
            (json!({"default_body_fields": {"store": false}}), true),
        ] {
            let pk = serde_json::from_value(json!({
                "display_name": "upstream", "api_key": "", "request": request
            }))
            .unwrap();
            assert_eq!(
                crate::util::model_only_fields(&body, &pk, Some("input")).is_none(),
                rewrite
            );
        }
        let fields = json!({"input": [{"type": "function_call", "call_id": "c__thought__sig"}]});
        let pk =
            serde_json::from_value(json!({"display_name": "upstream", "api_key": ""})).unwrap();
        assert!(crate::util::model_only_fields(&fields, &pk, Some("input")).is_none());
        let messages = json!({"messages": [{"type": "tool_use", "id": "c__thought__sig"}]});
        assert!(crate::util::model_only_fields(&messages, &pk, Some("messages")).is_none());
        assert!(crate::util::model_only_fields(&messages, &pk, None).is_some());
        assert!(crate::util::model_only_fields(&json!([]), &pk, None).is_none());
    }

    /// The two ways a Responses-API stream reports a failure in-band are
    /// both read as an upstream error — the `error` event in its flat and
    /// its nested shape alike; any other event is not one. A code
    /// naming no HTTP status maps as a status-less in-band error.
    #[test]
    fn responses_in_band_errors_are_read_from_both_failure_events() {
        let flat = serde_json::json!({
            "type": "error", "code": "server_error", "message": "boom", "param": null,
        });
        let nested = serde_json::json!({
            "type": "error", "sequence_number": 3,
            "error": {"type": "server_error", "code": null, "message": "nested boom", "param": null},
        });
        let failed = serde_json::json!({
            "type": "response.failed",
            "response": {"id": "resp_1", "error": {"code": "server_error", "message": "late boom"}},
        });
        for (event, message) in [
            (flat, "boom"),
            (nested, "nested boom"),
            (failed, "late boom"),
        ] {
            let err = super::responses_in_band_error(&event).expect("a failure event");
            assert_eq!(err.http_status(), 502);
            assert_eq!(
                crate::attempt::routing_error_class(&err),
                "upstream_in_band"
            );
            assert!(err.to_string().contains(message), "{err}");
        }
        for ty in [
            "response.completed",
            "response.incomplete",
            "response.output_text.delta",
        ] {
            assert!(super::responses_in_band_error(&serde_json::json!({"type": ty})).is_none());
        }
    }

    /// The Responses API spells a model's tool call as a bare
    /// `function_call` item with no `role`, and the caller's answer as a
    /// bare `function_call_output`. Reading only `role` reported both as
    /// user text — and, because a `function_call` carries none of the
    /// text keys the scan used to read, dropped the call entirely, so a
    /// payload parked in a replayed tool call reached the model unscanned
    /// while `/v1/chat/completions` screened the same replay.
    #[test]
    fn responses_input_maps_tool_loop_items_to_assistant_and_tool() {
        let body = serde_json::json!({
            "model": "m",
            "instructions": "be nice",
            "input": [
                {"role": "user", "content": "old"},
                {"role": "assistant", "type": "message",
                 "content": [{"type": "output_text", "text": "reply"}]},
                {"role": "user", "content": "call it"},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]},
                {"type": "function_call", "call_id": "c1",
                 "name": "lookup", "arguments": "{\"q\":\"SECRET\"}"},
                {"type": "function_call_output", "call_id": "c1", "output": "result"},
            ],
        });
        let chat = super::responses_input_to_chat("m", &body);
        let seen: Vec<_> = chat
            .messages
            .iter()
            .map(|m| (m.role, m.content_str().into_owned()))
            .collect();
        assert_eq!(seen.len(), 7, "{seen:?}");
        assert_eq!(seen[0].0, aisix_gateway::Role::System);
        assert_eq!(seen[1].0, aisix_gateway::Role::User);
        assert_eq!(seen[2].0, aisix_gateway::Role::Assistant);
        assert_eq!(seen[3].0, aisix_gateway::Role::User);
        assert_eq!(seen[4].0, aisix_gateway::Role::Assistant, "reasoning");
        assert_eq!(seen[5].0, aisix_gateway::Role::Assistant, "function_call");
        assert_eq!(seen[6].0, aisix_gateway::Role::Tool, "function_call_output");
        // The call's name and arguments are the scannable text.
        assert!(seen[5].1.contains("lookup"), "{:?}", seen[5]);
        assert!(seen[5].1.contains("SECRET"), "{:?}", seen[5]);
    }

    /// The check pass and the mask walkers each answer "where does the
    /// latest turn start" for their own representation, so a model turn
    /// that carries no readable text still has to reach the parsed view —
    /// otherwise a `latest_turn` row would refuse on history that the
    /// mask walkers correctly treat as out of window.
    #[test]
    fn responses_input_keeps_a_text_empty_assistant_item_as_a_boundary() {
        let body = serde_json::json!({
            "model": "m",
            "input": [
                {"role": "user", "content": "earlier"},
                {"type": "reasoning", "encrypted_content": "opaque"},
                {"role": "user", "content": "fresh"},
            ],
        });
        let chat = super::responses_input_to_chat("m", &body);
        let roles: Vec<_> = chat.messages.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            vec![
                aisix_gateway::Role::User,
                aisix_gateway::Role::Assistant,
                aisix_gateway::Role::User,
            ],
        );
        assert_eq!(chat.messages[1].content_str(), "", "no readable text");
        let window = aisix_guardrails::latest_turn_view(&chat);
        assert_eq!(window.messages.len(), 1);
        assert_eq!(window.messages[0].content_str(), "fresh");
    }

    /// The parsed view is one message per `input[]` item, whatever the
    /// item carries. That alignment is what lets the check pass and the
    /// mask walkers land on the same boundary; dropping the text-empty
    /// item here would move the last model turn to the end of the list
    /// and widen a `latest_turn` row back to the whole conversation.
    #[test]
    fn responses_input_keeps_one_message_per_item_even_when_text_is_empty() {
        let body = serde_json::json!({
            "model": "m",
            "input": [
                {"role": "user", "content": "earlier SECRET"},
                {"role": "assistant", "type": "message",
                 "content": [{"type": "output_text", "text": "answered"}]},
                {"type": "function_call_output", "call_id": "c1", "output": ""},
            ],
        });
        let chat = super::responses_input_to_chat("m", &body);
        assert_eq!(chat.messages.len(), 3);
        let window = aisix_guardrails::latest_turn_view(&chat);
        assert_eq!(
            window.messages.len(),
            1,
            "only the empty tool result is in the window: {:?}",
            window
                .messages
                .iter()
                .map(|m| (m.role, m.content_str().into_owned()))
                .collect::<Vec<_>>(),
        );
    }

    /// Naming a consequence of the role mapping so it is not rediscovered
    /// as a bug: two kinds screen only user-role messages under their
    /// DEFAULT `text_source` — `semantic` (`user_messages`) and
    /// `azure_content_safety_text_moderation` (`concatenate_user_content`)
    /// — so a replayed tool result on `/v1/responses` is now outside what
    /// they read, exactly as a `role: "tool"` message already is on
    /// `/v1/chat/completions`. Before the mapping it was mislabelled as
    /// user text and they happened to scan it. Operators who want it
    /// screened set `text_source` to the all-messages value, on either
    /// surface.
    #[test]
    fn a_replayed_tool_result_is_not_user_role_on_either_surface() {
        let responses = super::responses_input_to_chat(
            "m",
            &serde_json::json!({
                "model": "m",
                "input": [
                    {"type": "function_call_output", "call_id": "c1", "output": "RESULT"},
                ],
            }),
        );
        let chat: aisix_gateway::ChatFormat = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "tool", "tool_call_id": "c1", "content": "RESULT"},
            ],
        }))
        .unwrap();
        assert_eq!(responses.messages[0].role, aisix_gateway::Role::Tool);
        assert_eq!(
            responses.messages[0].role, chat.messages[0].role,
            "the two surfaces must agree on what a tool result is",
        );
    }

    /// A tool RESULT is the caller answering, so it lands on `Role::Tool`
    /// and stays inside the latest-turn window.
    #[test]
    fn responses_input_maps_a_tool_result_to_the_tool_role() {
        let body = serde_json::json!({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "PAYLOAD"},
            ],
        });
        let chat = super::responses_input_to_chat("m", &body);
        assert_eq!(chat.messages.len(), 2);
        assert_eq!(chat.messages[1].role, aisix_gateway::Role::Tool);
        assert_eq!(chat.messages[1].content_str(), "PAYLOAD");
    }

    use aisix_core::resource::ResourceEntry;
    use aisix_core::snapshot::SnapshotHandle;
    use aisix_core::{AisixSnapshot, ApiKey, Model, ProxyConfig};
    use aisix_gateway::Hub;
    use aisix_provider_anthropic::AnthropicBridge;
    use aisix_provider_openai::OpenAiBridge;
    use axum::body::to_bytes;
    use axum::http::{Request, StatusCode};
    use std::sync::Arc;
    use tower::ServiceExt;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn cfg() -> ProxyConfig {
        ProxyConfig {
            addr: "127.0.0.1:0".into(),
            request_body_limit_bytes: 1_048_576,
            real_ip: Default::default(),
            request_id: Default::default(),
            url_rewrites: Vec::new(),
            expose_debug_headers: false,
            tls: None,
            listeners: Vec::new(),
            workers: None,
            max_connections_per_worker: 4096,
        }
    }

    const OPENAI_PK_ID: &str = "11111111-1111-1111-1111-111111111111";
    const ANTHROPIC_PK_ID: &str = "22222222-2222-2222-2222-222222222222";

    fn openai_model(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{"display_name":"{name}","provider":"openai","model_name":"gpt-4o","provider_key_id":"{OPENAI_PK_ID}"}}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-1", m, 1)
    }

    fn anthropic_model(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{"display_name":"{name}","provider":"anthropic","model_name":"claude-3-haiku-20240307","provider_key_id":"{ANTHROPIC_PK_ID}"}}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-2", m, 1)
    }

    fn openai_pk(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-test","api_base":"{api_base}","provider":"openai","adapter":"openai"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(OPENAI_PK_ID, pk, 1)
    }

    /// An OpenAI PK carrying per-PK `request.*` overrides (AISIX-Cloud#867):
    /// a `default_body_fields` injection and a `default_headers` injection,
    /// so the verbatim Responses path can be asserted to apply both to the
    /// outbound upstream call.
    fn openai_pk_with_overrides(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-test","api_base":"{api_base}","provider":"openai","adapter":"openai","request":{{"default_body_fields":{{"safe_flag":true}},"default_headers":{{"x-custom":"trace-on"}}}}}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(OPENAI_PK_ID, pk, 1)
    }

    /// An OpenAI PK carrying per-PK telemetry attribution tags
    /// (AISIX-Cloud#867) so emitted UsageEvents can be asserted to surface the
    /// upstream vendor + PK label the dashboard's Logs detail shows.
    fn openai_pk_tagged(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-test","api_base":"{api_base}","provider":"openai","adapter":"openai","telemetry_tags":{{"kind":"catalog","featured":true,"branded_provider":"openai","pk_label":"prod-codex-key"}}}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(OPENAI_PK_ID, pk, 1)
    }

    fn new_snap_openai_tagged(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk_tagged(api_base));
        snap
    }

    fn anthropic_pk_at(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"anthropic-up","api_key":"sk-ant-test","api_base":"{api_base}","provider":"anthropic","adapter":"anthropic"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(ANTHROPIC_PK_ID, pk, 1)
    }

    fn new_snap_openai(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(api_base));
        snap
    }

    fn new_snap_anthropic_at(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(anthropic_pk_at(api_base));
        snap
    }

    fn apikey_entry(allowed: &[&str]) -> ResourceEntry<ApiKey> {
        let json = format!(
            r#"{{"key_hash":"8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891","allowed_models":{}}}"#,
            serde_json::to_string(&allowed).unwrap()
        );
        let k: ApiKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("k-1", k, 1)
    }

    fn build_app(snap: AisixSnapshot) -> axum::Router {
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        // #825: the cross-provider /v1/responses path bridges non-OpenAI
        // targets through the provider Bridge; register Anthropic so those
        // tests resolve a bridge.
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let handle = SnapshotHandle::new(snap);
        crate::build_router(crate::ProxyState::new(handle, hub, &cfg()).without_cache())
    }

    fn make_req(body: serde_json::Value) -> Request<axum::body::Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/responses")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap()
    }

    /// A keyword input guardrail, attached env-wide by
    /// `seed_env_scoped_guardrail` so it applies to every request. Blocks on a
    /// literal substring. Keyword is local (no remote call), so it's the
    /// deterministic stand-in for any input-hook guardrail kind.
    fn keyword_input_guardrail(literal: &str) -> ResourceEntry<aisix_core::Guardrail> {
        let json = format!(
            r#"{{"name":"test-block","enabled":true,"hook_point":"input","fail_open":false,"kind":"keyword","patterns":[{{"kind":"literal","value":"{literal}"}}]}}"#
        );
        let g: aisix_core::Guardrail = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("g-1", g, 1)
    }

    /// #719 (the core fix): a configured INPUT guardrail that blocks on
    /// /v1/chat/completions must also fire on /v1/responses. The same blocked
    /// input must return 422 content_filter here — not 200 with the input
    /// echoed back — and the upstream must never be contacted (`expect(0)`).
    #[tokio::test]
    async fn input_guardrail_blocks_string_input_returns_422_content_filter() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp_should_not_happen",
                "object": "response",
                "output": [{"type":"message","content":[{"type":"output_text","text":"echo: BLOCKME"}]}]
            })))
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "please BLOCKME now"
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
        // Per #153 the matched literal must not leak into the wire message.
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(!msg.contains("BLOCKME"), "blocklist literal leaked: {msg}");
    }

    /// A routing (group) parent over one member, so the same blocked
    /// request can be addressed either directly or through the group.
    fn routing_model(name: &str, target: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{"display_name":"{name}","routing":{{"strategy":"failover","targets":[{{"model":"{target}"}}]}}}}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(format!("router-{name}"), m, 1)
    }

    /// AISIX-Cloud#1428: an input-guardrail refusal on `/v1/responses` must
    /// emit a zero-token 422 UsageEvent marked `guardrail_blocked`, which is
    /// the exact predicate the dashboard's Logs "Guardrail blocks" view
    /// filters on. Before the fix the event carried the flag's `false`
    /// default, so the request appeared in the unfiltered feed and vanished
    /// from the Blocked one — which reads as the gateway having logged no
    /// guardrail activity at all.
    ///
    /// Driven over all four combinations the report names, because they
    /// take different code: a direct model refuses before any attempt is
    /// recorded (the terminal event is the pre-dispatch one), a group
    /// parent resolves its targets first, and `stream: true` changes which
    /// response the handler builds. The input hook runs before target
    /// selection either way, so all four must agree.
    #[tokio::test]
    async fn input_guardrail_block_marks_guardrail_blocked_usage_event() {
        use aisix_obs::UsageSink;

        for model in ["gpt-4o-resp", "resp-group"] {
            for stream in [false, true] {
                let upstream = MockServer::builder().start().await;
                Mock::given(method("POST"))
                    .and(path("/v1/responses"))
                    .respond_with(ResponseTemplate::new(200))
                    .expect(0)
                    .mount(&upstream)
                    .await;

                let snap = new_snap_openai(&upstream.uri());
                snap.models.insert(openai_model("gpt-4o-resp"));
                snap.models
                    .insert(routing_model("resp-group", "gpt-4o-resp"));
                snap.apikeys.insert(apikey_entry(&["*"]));
                crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

                let (tx, mut rx) = tokio::sync::mpsc::channel(8);
                let hub = Arc::new(Hub::new());
                hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
                let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
                    .without_cache()
                    .with_usage_sink(UsageSink::new(tx));

                let resp = crate::build_router(state)
                    .oneshot(make_req(serde_json::json!({
                        "model": model,
                        "input": "please BLOCKME now",
                        "stream": stream,
                    })))
                    .await
                    .unwrap();
                assert_eq!(
                    resp.status(),
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "model={model} stream={stream}"
                );

                let event = tokio::time::timeout(std::time::Duration::from_millis(1000), rx.recv())
                    .await
                    .expect("usage event must be emitted")
                    .expect("usage_sink sender dropped");
                assert!(
                    event.guardrail_blocked,
                    "model={model} stream={stream}: the refusal must be findable under \
                     guardrail_blocked=true"
                );
                assert_eq!(event.status_code, 422, "model={model} stream={stream}");
                // Nothing was sent upstream, so nothing is billed.
                assert_eq!(event.prompt_tokens, 0, "model={model} stream={stream}");
                assert_eq!(event.completion_tokens, 0, "model={model} stream={stream}");
                // The caller-addressed entry, group or not (AISIX-Cloud#790).
                assert_eq!(event.requested_model, model);
            }
        }
    }

    /// A provider that omits the blank line after its terminal
    /// `response.completed` used to cost the gateway that whole frame: it was
    /// forwarded to the caller but never parsed, so the body carried the real
    /// token counts while the UsageEvent carried estimates and no provider
    /// request id. At EOF the frame is complete, so it is parsed like any
    /// other — the caller's alias is stamped on it AND its usage is recorded.
    #[tokio::test]
    async fn streamed_unterminated_terminal_frame_is_still_parsed_for_usage() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // Note the absent trailing blank line on the last frame.
        let sse = "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_eof\",\"model\":\"gpt-4o-2024-11-20\"}}\n\nevent: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_eof\",\"model\":\"gpt-4o-2024-11-20\",\"usage\":{\"input_tokens\":31,\"output_tokens\":17,\"total_tokens\":48}}}";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));

        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hi",
                "stream": true,
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let streamed =
            String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();

        // Delivered, restamped, and NOT given a terminator it never had.
        assert!(streamed.contains(r#""model":"gpt-4o-resp""#), "{streamed}");
        assert!(!streamed.contains("gpt-4o-2024-11-20"), "{streamed}");
        assert!(
            streamed.ends_with("}}}"),
            "no invented terminator: {streamed}"
        );

        let event = tokio::time::timeout(std::time::Duration::from_millis(1000), rx.recv())
            .await
            .expect("usage event must be emitted")
            .expect("usage_sink sender dropped");
        // The authoritative counts off that frame, not a local estimate.
        assert_eq!(event.prompt_tokens, 31, "{streamed}");
        assert_eq!(event.completion_tokens, 17, "{streamed}");
        assert!(!event.usage_estimated, "the frame was read, not guessed");
        assert_eq!(event.provider_request_id, "resp_eof");
    }

    /// The same tail, but ending in ONE newline — a provider that wrote half
    /// its terminator. The EOF branch completes the terminator so the drain
    /// can read the frame, then strips back exactly what it added; padding a
    /// fixed `\n\n` here would end the frame a byte early and eat the newline
    /// the upstream really sent.
    #[tokio::test]
    async fn streamed_terminal_frame_with_a_half_terminator_keeps_its_own_bytes() {
        let upstream = MockServer::builder().start().await;
        let sse = "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_half\",\"model\":\"gpt-4o-2024-11-20\"}}\n\nevent: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_half\",\"model\":\"gpt-4o-2024-11-20\",\"usage\":{\"input_tokens\":5,\"output_tokens\":3,\"total_tokens\":8}}}\n";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg()).without_cache();

        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hi",
                "stream": true,
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let streamed =
            String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();

        assert!(
            streamed.contains(r#""model":"gpt-4o-resp""#),
            "{streamed:?}"
        );
        // The upstream's own single trailing newline survives — not stripped,
        // and not promoted to a full terminator it never sent.
        assert!(
            streamed.ends_with("}}}\n"),
            "the provider's own trailing newline must survive: {:?}",
            &streamed[streamed.len().saturating_sub(40)..]
        );
        assert!(!streamed.ends_with("}}}\n\n"), "no terminator invented");
    }

    /// #719: the Responses `input` array form (message items with typed
    /// content parts) must be scanned too — a blocked literal inside an
    /// `input_text` part blocks the call.
    #[tokio::test]
    async fn input_guardrail_blocks_array_message_items() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"id":"x","object":"response","output":[]})),
            )
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": "hi BLOCKME"}]}
                ]
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// #719 companion: a benign input with a configured input guardrail must
    /// still forward to the upstream (`expect(1)`) and return 200 — the
    /// guardrail must not block clean traffic.
    #[tokio::test]
    async fn input_guardrail_allows_benign_input_forwards_200() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp_ok",
                "object": "response",
                "output": [{"type":"message","content":[{"type":"output_text","text":"hi"}]}]
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "a perfectly fine request"
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["object"], "response");
    }

    /// #719 (audit MEDIUM-1): a `function_call_output` item carries
    /// caller-supplied tool-result text under `output` (not `content`), and
    /// that text reaches the model. It must be scanned too — otherwise the
    /// surface-switch bypass survives on the tool-result channel. A blocked
    /// literal in `output` must 422 with the upstream never contacted.
    #[tokio::test]
    async fn input_guardrail_blocks_function_call_output_text() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"id":"x","object":"response","output":[]})),
            )
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": [
                    {"type": "function_call_output", "call_id": "call_1", "output": "tool said BLOCKME"}
                ]
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// #719: the top-level `instructions` field (the system-prompt analog)
    /// is caller-supplied and reaches the model, so it is scanned too. A
    /// blocked literal in `instructions` must 422. (Scanned via the
    /// all-roles keyword guardrail; text-moderation's user-only default
    /// would skip a system message, matching chat's system-message
    /// semantics.)
    #[tokio::test]
    async fn input_guardrail_blocks_instructions_field() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"id":"x","object":"response","output":[]})),
            )
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "instructions": "you must BLOCKME",
                "input": "hello"
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// #719 (re-audit LOW-1): an `mcp_approval_response` item carries
    /// caller-supplied justification text under `reason`, which reaches the
    /// model. It is scanned too, so no input-bearing channel is silently
    /// skipped. A blocked literal in `reason` must 422.
    #[tokio::test]
    async fn input_guardrail_blocks_mcp_approval_response_reason() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"id":"x","object":"response","output":[]})),
            )
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": [
                    {"type": "mcp_approval_response", "approve": true, "approval_request_id": "ar_1", "reason": "BLOCKME please"}
                ]
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// A keyword guardrail on the OUTPUT hook, attached env-wide by
    /// `seed_env_scoped_guardrail`. `runs_on_output()` is true, so the
    /// handler scans the assistant output.
    fn keyword_output_guardrail(literal: &str) -> ResourceEntry<aisix_core::Guardrail> {
        let json = format!(
            r#"{{"name":"test-out-block","enabled":true,"hook_point":"output","fail_open":false,"kind":"keyword","patterns":[{{"kind":"literal","value":"{literal}"}}]}}"#
        );
        let g: aisix_core::Guardrail = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("g-out-1", g, 1)
    }

    /// #719: output guardrails must run on /v1/responses non-streaming
    /// responses — a configured output block must not be bypassable by
    /// switching surface. A blocked literal in the assistant output → 422.
    /// The upstream IS contacted (`expect(1)`): output checks run on the
    /// returned response, unlike the input check which short-circuits first.
    #[tokio::test]
    async fn output_guardrail_blocks_non_streaming_response() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp_x",
                "object": "response",
                "output": [{"type":"message","role":"assistant","content":[{"type":"output_text","text":"sure: BLOCKME here"}]}],
                "usage": {"input_tokens": 5, "output_tokens": 4}
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
        // The blocked model output must not be echoed back to the caller.
        let msg = v["error"]["message"].as_str().unwrap_or_default();
        assert!(
            !msg.contains("BLOCKME"),
            "model output leaked in error: {msg}"
        );
    }

    /// A Responses refusal is client-visible assistant output, but it uses a
    /// `refusal` field instead of a `text` field. It must not bypass output
    /// guardrails on the non-streaming route.
    #[tokio::test]
    async fn output_guardrail_blocks_non_streaming_refusal_response() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp_refusal",
                "object": "response",
                "output": [{"type":"message","role":"assistant","content":[{"type":"refusal","refusal":"sure: BLOCKME here"}]}],
                "usage": {"input_tokens": 5, "output_tokens": 4}
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
        assert!(
            !v["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("BLOCKME"),
            "model refusal leaked in error: {v}"
        );
    }

    /// #719 companion: a clean non-streaming response with an output
    /// guardrail configured passes through unchanged → 200 with body.
    #[tokio::test]
    async fn output_guardrail_allows_clean_non_streaming_response() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp_ok",
                "object": "response",
                "output": [{"type":"message","role":"assistant","content":[{"type":"output_text","text":"a clean answer"}]}],
                "usage": {"input_tokens": 5, "output_tokens": 3}
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["output"][0]["content"][0]["text"], "a clean answer");
    }

    /// #719: streaming /v1/responses must also enforce output guardrails —
    /// else `stream:true` bypasses the output block. The blocked content is
    /// held back (BufferFull): the client gets 422 and never the tokens.
    #[tokio::test]
    async fn output_guardrail_blocks_streaming_response_holds_back() {
        let upstream = MockServer::builder().start().await;
        let sse = "event: response.output_text.delta\n\
                   data: {\"type\":\"response.output_text.delta\",\"delta\":\"sure: BLOCKME\"}\n\n\
                   event: response.completed\n\
                   data: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"sure: BLOCKME\"}]}]}}\n\n\
                   data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        // The held-back content must never reach the client.
        assert!(
            !String::from_utf8_lossy(&bytes).contains("BLOCKME"),
            "streamed content leaked despite output block",
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// Streaming refusals use their own delta and aggregate events. The
    /// held-back stream must block before any refusal text reaches the wire.
    #[tokio::test]
    async fn output_guardrail_blocks_streaming_refusal_response_holds_back() {
        let upstream = MockServer::builder().start().await;
        let sse = "event: response.refusal.delta\n\
                   data: {\"type\":\"response.refusal.delta\",\"item_id\":\"msg_refusal\",\"output_index\":0,\"content_index\":0,\"delta\":\"sure: BLOCKME\"}\n\n\
                   event: response.refusal.done\n\
                   data: {\"type\":\"response.refusal.done\",\"item_id\":\"msg_refusal\",\"output_index\":0,\"content_index\":0,\"refusal\":\"sure: BLOCKME\"}\n\n\
                   event: response.completed\n\
                   data: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"refusal\",\"refusal\":\"sure: BLOCKME\"}]}]}}\n\n\
                   data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert!(
            !String::from_utf8_lossy(&bytes).contains("BLOCKME"),
            "streamed refusal leaked despite output block",
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// A Responses provider may emit only the final refusal event, without a
    /// delta or terminal response snapshot. The typed `/v1/responses` path
    /// must still hold and block it before it reaches the client.
    #[tokio::test]
    async fn output_guardrail_blocks_done_only_streaming_refusal() {
        let upstream = MockServer::builder().start().await;
        let sse = "event: response.refusal.done\n\
                   data: {\"type\":\"response.refusal.done\",\"item_id\":\"msg_refusal\",\"output_index\":0,\"content_index\":0,\"refusal\":\"sure: BLOCKME\"}\n\n\
                   data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert!(
            !String::from_utf8_lossy(&bytes).contains("BLOCKME"),
            "done-only refusal leaked despite output block",
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// #719 companion: a clean streaming response with an output guardrail
    /// is scanned then released in full → 200 + the SSE body.
    #[tokio::test]
    async fn output_guardrail_allows_clean_streaming_response() {
        let upstream = MockServer::builder().start().await;
        let sse = "event: response.output_text.delta\n\
                   data: {\"type\":\"response.output_text.delta\",\"delta\":\"a clean answer\"}\n\n\
                   data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let body = String::from_utf8_lossy(&bytes);
        assert!(
            body.contains("a clean answer"),
            "clean SSE body must be released in full",
        );
        assert!(
            body.starts_with("event: ") || body.starts_with("data: "),
            "SSE shape preserved on release",
        );
    }

    /// Anthropic Messages streaming SSE carrying a single text delta.
    fn anthropic_text_sse(text: &str) -> String {
        format!(
            "event: message_start\n\
             data: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_g\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-3-haiku-20240307\",\"content\":[],\"usage\":{{\"input_tokens\":5,\"output_tokens\":0}}}}}}\n\n\
             event: content_block_start\n\
             data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n\
             event: content_block_delta\n\
             data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{text}}}}}\n\n\
             event: content_block_stop\n\
             data: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n\
             event: message_delta\n\
             data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}},\"usage\":{{\"output_tokens\":3}}}}\n\n\
             event: message_stop\n\
             data: {{\"type\":\"message_stop\"}}\n\n",
            text = serde_json::to_string(text).unwrap(),
        )
    }

    /// #825 + #719: the cross-provider (bridged) streaming path must enforce
    /// output guardrails too — else `stream:true` against a non-OpenAI model
    /// bypasses the block. The bridge buffers the encoded SSE and, on a
    /// block, emits only a terminal `error` event; no output_text delta with
    /// the blocked literal reaches the client.
    #[tokio::test]
    async fn output_guardrail_blocks_streaming_cross_provider_response() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(anthropic_text_sse("sure: BLOCKME here")),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic_at(&upstream.uri());
        snap.models.insert(anthropic_model("claude-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"claude-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        // The SSE 200 is committed by the first-chunk failover peek; the block
        // surfaces as an in-band terminal error event.
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let body = String::from_utf8_lossy(&bytes);
        assert!(
            body.contains("content_filter"),
            "missing block error: {body}"
        );
        assert!(
            !body.contains("BLOCKME"),
            "blocked content leaked in stream: {body}"
        );
        assert!(
            !body.contains("response.output_text.delta"),
            "held-back deltas leaked: {body}"
        );
    }

    /// #825 companion: a clean bridged streaming response with an output
    /// guardrail is scanned then released in full.
    #[tokio::test]
    async fn output_guardrail_allows_clean_streaming_cross_provider_response() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(anthropic_text_sse("a clean answer")),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic_at(&upstream.uri());
        snap.models.insert(anthropic_model("claude-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"claude-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let body = String::from_utf8_lossy(&bytes);
        assert!(
            body.contains("a clean answer"),
            "clean body withheld: {body}"
        );
        assert!(body.contains("response.completed"));
    }

    /// #825: a blocked cross-provider STREAM still bills the upstream tokens
    /// but the emitted UsageEvent is marked guardrail_blocked (status 422) —
    /// matching the non-streaming path — so the dashboard's Blocked tab and
    /// the budget ledger see it rather than recording it as clean usage.
    #[tokio::test]
    async fn streaming_cross_provider_block_emits_guardrail_blocked_usage_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(anthropic_text_sse("sure: BLOCKME")),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic_at(&upstream.uri());
        snap.models.insert(anthropic_model("claude-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"claude-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        // Drain the body so the stream's Drop guard fires the usage event.
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert!(!String::from_utf8_lossy(&bytes).contains("BLOCKME"));

        let event = tokio::time::timeout(std::time::Duration::from_millis(1000), rx.recv())
            .await
            .expect("usage event must be emitted")
            .expect("usage_sink sender dropped");
        assert!(
            event.guardrail_blocked,
            "a blocked stream must mark guardrail_blocked"
        );
        assert_eq!(event.status_code, 422);
        // The upstream-billed tokens are still recorded.
        assert_eq!(event.prompt_tokens, 5);
        assert_eq!(event.completion_tokens, 3);
    }

    /// #719 (audit HIGH-1): the streaming hold-back buffer is capped so a
    /// huge (or malicious) upstream response can't OOM the gateway. A
    /// response exceeding the BufferFull cap fails closed (422) rather than
    /// being released unscanned — even when its content is otherwise clean.
    #[tokio::test]
    async fn output_guardrail_streaming_oversized_response_fails_closed() {
        let upstream = MockServer::builder().start().await;
        // One delta larger than the 256 KiB default BufferFull cap.
        let big = "x".repeat(300_000);
        let sse =
            format!("data: {{\"type\":\"response.output_text.delta\",\"delta\":\"{big}\"}}\n\ndata: [DONE]\n\n");
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "oversized streamed response must fail closed, not be released unscanned",
        );
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// `keyword_output_guardrail` with `enforcement_mode: monitor` — the
    /// chain resolves to `EndOfStreamCheck` (never holds back, never blocks).
    fn keyword_output_guardrail_monitor(literal: &str) -> ResourceEntry<aisix_core::Guardrail> {
        let json = format!(
            r#"{{"name":"test-out-mon","enabled":true,"hook_point":"output","fail_open":false,"enforcement_mode":"monitor","kind":"keyword","patterns":[{{"kind":"literal","value":"{literal}"}}]}}"#
        );
        let g: aisix_core::Guardrail = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("g-out-mon-1", g, 1)
    }

    /// AISIX-Cloud#1010: a MONITOR-mode output guardrail must never make a
    /// streaming /v1/responses request fail closed. Same oversized stream as
    /// the fail-closed test above, but the chain resolves to EndOfStreamCheck
    /// — the bytes forward live and the client gets the full 200 SSE, not a
    /// 422. Pre-fix, any output-hook guardrail (monitor included) forced the
    /// hold-back branch and a >256 KiB response was rejected with
    /// `content_filter` — a monitor rule "blocking", which it must never do.
    #[tokio::test]
    async fn monitor_output_guardrail_oversized_stream_released() {
        let upstream = MockServer::builder().start().await;
        let big = "x".repeat(300_000);
        let sse =
            format!("data: {{\"type\":\"response.output_text.delta\",\"delta\":\"{big}\"}}\n\ndata: [DONE]\n\n");
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail_monitor("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "a monitor-only chain must never fail a stream closed on the buffer cap",
        );
        let bytes = to_bytes(resp.into_body(), 4 * 1024 * 1024).await.unwrap();
        let body = String::from_utf8_lossy(&bytes);
        assert!(
            body.len() >= 300_000 && body.contains("[DONE]"),
            "the full SSE must be released, got {} bytes",
            body.len(),
        );
    }

    /// AISIX-Cloud#1010 companion: on the live-forward monitor path the
    /// end-of-stream scan still runs — a violating stream is delivered
    /// verbatim (200, content included) and the emitted usage event carries
    /// the `would_block` observation instead of `guardrail_blocked`.
    #[tokio::test]
    async fn monitor_output_guardrail_streams_live_and_records_would_block() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        let sse = "event: response.output_text.delta\n\
                   data: {\"type\":\"response.output_text.delta\",\"delta\":\"sure: BLOCKME\"}\n\n\
                   event: response.completed\n\
                   data: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"sure: BLOCKME\"}]}],\"usage\":{\"input_tokens\":5,\"output_tokens\":3}}}\n\n\
                   data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail_monitor("BLOCKME"));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert!(
            String::from_utf8_lossy(&bytes).contains("BLOCKME"),
            "monitor mode must deliver the stream verbatim",
        );

        let event = tokio::time::timeout(std::time::Duration::from_millis(1000), rx.recv())
            .await
            .expect("usage event must be emitted")
            .expect("usage_sink sender dropped");
        assert!(!event.guardrail_blocked);
        assert_eq!(event.status_code, 200);
        assert!(
            event
                .guardrail_monitor_hits
                .iter()
                .any(|h| h.hook == "output" && h.action == "would_block"),
            "the end-of-stream scan must record the would-block observation, got {:?}",
            event.guardrail_monitor_hits,
        );
    }

    /// The end-of-stream observation of a monitor rule awaits a remote
    /// provider after the terminal frame. The response ends without it, and
    /// the usage event goes out once it answered, with what it found.
    #[tokio::test]
    async fn monitor_scan_finishes_after_the_response_ended() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        let sse = "event: response.output_text.delta\n\
                   data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello there\"}\n\n\
                   event: response.completed\n\
                   data: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"hello there\"}]}],\"usage\":{\"input_tokens\":5,\"output_tokens\":3}}}\n\n\
                   data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        // Remote moderation backend that answers well after the response.
        let acs = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/contentsafety/text:analyze"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_secs(1))
                    .set_body_json(serde_json::json!({
                        "categoriesAnalysis": [{"category": "Hate", "severity": 6}],
                        "blocklistsMatch": []
                    })),
            )
            .mount(&acs)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let textmod_json = format!(
            r#"{{"name":"textmod-mon","enabled":true,"kind":"azure_content_safety_text_moderation","hook_point":"output","enforcement_mode":"monitor","endpoint":"{}","api_key":"k"}}"#,
            acs.uri()
        );
        let g: aisix_core::Guardrail = serde_json::from_str(&textmod_json).unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-textmod-mon", g, 1));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let body = tokio::time::timeout(
            std::time::Duration::from_millis(700),
            to_bytes(resp.into_body(), usize::MAX),
        )
        .await
        .expect("the response must not wait for the observation")
        .unwrap();
        assert!(String::from_utf8_lossy(&body).contains("[DONE]"));
        assert!(rx.try_recv().is_err());

        let event = tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv())
            .await
            .expect("the observation must still emit the usage event")
            .expect("usage_sink sender dropped");
        assert_eq!(event.status_code, 200);
        assert!(!event.guardrail_blocked);
        assert_eq!(event.prompt_tokens, 5);
        assert_eq!(event.completion_tokens, 3);
        assert!(
            event
                .guardrail_monitor_hits
                .iter()
                .any(|h| h.guardrail_name == "textmod-mon" && h.action == "would_block"),
            "{:?}",
            event.guardrail_monitor_hits,
        );
    }

    /// AISIX-Cloud#1010, cross-provider bridge path: a monitor-mode output
    /// guardrail must not hold back or fail the bridged stream on the buffer
    /// cap either. An oversized bridged response is released in full with no
    /// `content_filter` error frame, and the usage event stays an unblocked
    /// 200.
    #[tokio::test]
    async fn monitor_output_guardrail_oversized_cross_provider_stream_released() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        let big = serde_json::to_string(&"y".repeat(300_000)).unwrap();
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(anthropic_text_sse(&big)),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic_at(&upstream.uri());
        snap.models.insert(anthropic_model("claude-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail_monitor("BLOCKME"));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"claude-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 8 * 1024 * 1024).await.unwrap();
        let body = String::from_utf8_lossy(&bytes);
        assert!(
            body.contains(&"y".repeat(1000)),
            "the bridged stream must be released, not withheld",
        );
        assert!(
            !body.contains("content_filter"),
            "no fail-closed error frame on a monitor-only chain",
        );

        let event = tokio::time::timeout(std::time::Duration::from_millis(1000), rx.recv())
            .await
            .expect("usage event must be emitted")
            .expect("usage_sink sender dropped");
        assert!(!event.guardrail_blocked);
        assert_eq!(event.status_code, 200);
    }

    /// #546: output tool-call arguments must be scanned. A blocked literal in
    /// a `function_call` item's `arguments` (a top-level item field, not under
    /// `content[]`) must block the non-streaming response — else tool-call
    /// output is an output-guardrail bypass.
    #[tokio::test]
    async fn output_guardrail_blocks_tool_call_arguments_non_streaming() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp_tc",
                "object": "response",
                "output": [{
                    "type": "function_call",
                    "name": "lookup",
                    "arguments": "{\"q\":\"BLOCKME\"}"
                }],
                "usage": {"input_tokens": 5, "output_tokens": 4}
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// #546: tool-call arguments are scanned on the streaming path too (via
    /// the `response.completed` event), and held back — the args never reach
    /// the client.
    #[tokio::test]
    async fn output_guardrail_blocks_tool_call_arguments_streaming() {
        let upstream = MockServer::builder().start().await;
        let completed = serde_json::json!({
            "type": "response.completed",
            "response": {"output": [{
                "type": "function_call",
                "name": "lookup",
                "arguments": "{\"q\":\"BLOCKME\"}"
            }]}
        });
        let sse = format!("event: response.completed\ndata: {completed}\n\ndata: [DONE]\n\n");
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert!(
            !String::from_utf8_lossy(&bytes).contains("BLOCKME"),
            "tool-call arguments leaked despite output block",
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// #546 (audit HIGH): tool-call args on a `response.incomplete` terminal
    /// (fires routinely on `max_output_tokens` truncation — it carries the
    /// full `output[]`) must also be scanned and held back, not only
    /// `response.completed`. Same for `response.failed`.
    #[tokio::test]
    async fn output_guardrail_blocks_tool_call_on_incomplete_terminal() {
        let upstream = MockServer::builder().start().await;
        let incomplete = serde_json::json!({
            "type": "response.incomplete",
            "response": {"output": [{
                "type": "function_call",
                "name": "lookup",
                "arguments": "{\"q\":\"BLOCKME\"}"
            }]}
        });
        let sse = format!("event: response.incomplete\ndata: {incomplete}\n\ndata: [DONE]\n\n");
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert!(
            !String::from_utf8_lossy(&bytes).contains("BLOCKME"),
            "tool-call args leaked on response.incomplete terminal",
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// #546 (audit HIGH): a stream that ends WITHOUT a terminal `response`
    /// object but streamed tool-call argument deltas must still be scanned —
    /// args arrive via `response.function_call_arguments.delta`, not
    /// `output_text.delta`. The literal is split across two deltas to pin
    /// that they reassemble without a separator.
    #[tokio::test]
    async fn output_guardrail_blocks_tool_call_delta_without_terminal() {
        let upstream = MockServer::builder().start().await;
        let d1 = serde_json::json!({"type":"response.function_call_arguments.delta","delta":"{\"q\":\"BLOCK"});
        let d2 =
            serde_json::json!({"type":"response.function_call_arguments.delta","delta":"ME\"}"});
        let sse = format!(
            "event: response.function_call_arguments.delta\ndata: {d1}\n\n\
             event: response.function_call_arguments.delta\ndata: {d2}\n\ndata: [DONE]\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert!(
            !String::from_utf8_lossy(&bytes).contains("BLOCK"),
            "streamed tool-call args leaked with no terminal event",
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// #546 (re-audit): MCP tool-call argument deltas stream via their own
    /// event too; a no-terminal stream of `response.mcp_call_arguments.delta`
    /// carrying a blocked literal must still be scanned and held back.
    #[tokio::test]
    async fn output_guardrail_blocks_mcp_tool_call_delta_without_terminal() {
        let upstream = MockServer::builder().start().await;
        let d = serde_json::json!({"type":"response.mcp_call_arguments.delta","delta":"{\"q\":\"BLOCKME\"}"});
        let sse =
            format!("event: response.mcp_call_arguments.delta\ndata: {d}\n\ndata: [DONE]\n\n");
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi","stream":true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert!(!String::from_utf8_lossy(&bytes).contains("BLOCKME"));
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
    }

    /// #542: a guardrail-blocked request must NOT consume a rate-limit slot.
    /// With RPM=1 and a blocking guardrail, a blocked request followed by a
    /// benign one — the benign request must still succeed (the block didn't
    /// burn the only slot). Pre-fix (guardrail ran after `quota::enforce`) the
    /// block reserved+burned the slot, so the benign request got 429.
    #[tokio::test]
    async fn blocked_request_does_not_consume_rate_limit_slot() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id":"resp_ok","object":"response",
                "output":[{"type":"message","content":[{"type":"output_text","text":"hi"}]}],
                "usage":{"input_tokens":1,"output_tokens":1}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        // API key capped at RPM=1.
        let apikey: ApiKey = serde_json::from_str(
            r#"{"key_hash":"8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891","allowed_models":["*"],"rate_limit":{"rpm":1}}"#,
        )
        .unwrap();
        snap.apikeys.insert(ResourceEntry::new("k-1", apikey, 1));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));
        let app = build_app(snap);

        // Blocked by the guardrail — must NOT reserve the single RPM slot.
        let blocked = app
            .clone()
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"BLOCKME"}),
            ))
            .await
            .unwrap();
        assert_eq!(blocked.status(), StatusCode::UNPROCESSABLE_ENTITY);

        // Benign request — the slot must still be available.
        let ok = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hello"}),
            ))
            .await
            .unwrap();
        assert_eq!(
            ok.status(),
            StatusCode::OK,
            "a guardrail block must not burn the RPM slot (#542)",
        );
    }

    #[tokio::test]
    async fn unauthenticated_returns_401() {
        let snap = new_snap_openai("http://unused");
        let app = build_app(snap);

        let req = Request::builder()
            .method("POST")
            .uri("/v1/responses")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(r#"{"model":"m","input":"hi"}"#))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn unknown_model_returns_404() {
        let snap = new_snap_openai("http://unused");
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "no-such-model",
                "input": "hello"
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    /// #825: an Anthropic-backed model is no longer rejected on
    /// /v1/responses — the request is bridged through ChatFormat to the
    /// Anthropic Messages upstream and the reply is re-encoded into the
    /// Responses-API shape. This is the codex-against-Anthropic path.
    #[tokio::test]
    async fn non_openai_model_bridges_to_responses_shape() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "sk-ant-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_xprov",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-haiku-20240307",
                "content": [{"type": "text", "text": "Hi from Claude"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 9, "output_tokens": 4}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic_at(&upstream.uri());
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "input": "hello"
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["object"], "response");
        assert_eq!(body["status"], "completed");
        // Operator-facing model name echoed, not the upstream id.
        assert_eq!(body["model"], "claude-haiku");
        assert_eq!(body["output"][0]["type"], "message");
        assert_eq!(body["output"][0]["content"][0]["type"], "output_text");
        assert_eq!(body["output"][0]["content"][0]["text"], "Hi from Claude");
        assert_eq!(body["usage"]["input_tokens"], 9);
        assert_eq!(body["usage"]["output_tokens"], 4);
    }

    /// #825 streaming: a streamed Anthropic-backed /v1/responses call emits
    /// the canonical Responses SSE event sequence ending in
    /// `response.completed` (the exact codex-tui path).
    #[tokio::test]
    async fn non_openai_streaming_bridges_to_responses_sse() {
        let sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-3-haiku-20240307\",\"content\":[],\"usage\":{\"input_tokens\":6,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":3}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic_at(&upstream.uri());
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "input": "hi",
                "stream": true
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(
            text.contains("event: response.created"),
            "missing created: {text}"
        );
        assert!(text.contains("event: response.output_text.delta"));
        assert!(text.contains("\"delta\":\"Hi\""));
        assert!(text.contains("event: response.completed"));
    }

    #[tokio::test]
    async fn happy_path_forwards_to_upstream() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header("authorization", "Bearer sk-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp_abc",
                "object": "response",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "Hi"}]}]
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "Hello"
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["object"], "response");
    }

    #[tokio::test]
    async fn upstream_error_returns_502() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(500).set_body_string("Internal Server Error"))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "Hello"
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    }

    /// Issue #404: a successful non-streaming /v1/responses call must
    /// emit a `UsageEvent` onto the `usage_sink`. Pre-#404 the
    /// responses handler dropped the event entirely, so every
    /// o1/o3/GPT-5 traffic through Responses API was invisible to
    /// cp-api's budget ledger and customer-facing /logs analytics.
    /// This test pins the contract: after a 200 with a real
    /// upstream usage block, exactly one event arrives with the
    /// input_tokens / output_tokens / reasoning_tokens / cached
    /// counters and `inbound_protocol = "openai"`.
    #[tokio::test]
    async fn emits_usage_event_on_200_non_streaming_issue_404() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // Responses-API wire shape. Pin specific token counts so a
        // regression that swapped semantics (input vs output) or
        // dropped reasoning_tokens would fail here. Mirrors the
        // canonical OpenAI Responses API response object.
        let upstream_body = serde_json::json!({
            "id": "resp-abc",
            "object": "response",
            "model": "gpt-4o-2024-08-06",
            "output": [{
                "type": "message",
                "id": "msg-1",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hi"}]
            }],
            "usage": {
                "input_tokens": 17,
                "input_tokens_details": {"cached_tokens": 5},
                "output_tokens": 23,
                "output_tokens_details": {"reasoning_tokens": 8},
                "total_tokens": 40
            }
        });
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hello world"
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for /v1/responses 200")
            .expect("usage_sink sender dropped");

        assert_eq!(
            event.prompt_tokens, 17,
            "prompt_tokens must mirror upstream usage.input_tokens",
        );
        assert_eq!(
            event.completion_tokens, 23,
            "completion_tokens must mirror upstream usage.output_tokens",
        );
        assert_eq!(
            event.reasoning_tokens, 8,
            "reasoning_tokens must mirror usage.output_tokens_details.reasoning_tokens \
             (o1/o3/GPT-5 class models)",
        );
        assert_eq!(
            event.cached_prompt_tokens, 5,
            "cached_prompt_tokens must mirror usage.input_tokens_details.cached_tokens",
        );
        assert_eq!(event.status_code, 200);
        assert_eq!(event.api_key_id, "k-1");
        assert_eq!(event.model_id, "m-1");
        assert_eq!(event.inbound_protocol, "openai");
        assert!(!event.request_id.is_empty());
        assert!(!event.occurred_at.is_empty());
    }

    /// AISIX-Cloud#1289: `/v1/responses` must record the upstream's own
    /// response object id. Before this it was one of the fields the handler
    /// left at `UsageEvent::default()` ("not yet plumbed for non-chat
    /// handlers"), so a Codex-class call had no id an operator could take to
    /// the provider's console. Fails before the fix (empty), passes after.
    #[tokio::test]
    async fn records_the_provider_response_id_non_streaming_1289() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp_1289_nonstream",
                "object": "response",
                "model": "gpt-4o-2024-08-06",
                "output": [],
                "usage": {"input_tokens": 4, "output_tokens": 2}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));

        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hello"
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.provider_request_id, "resp_1289_nonstream");
        // The gateway's own id must survive alongside it, not be replaced.
        assert!(!ev.request_id.is_empty());
        assert_ne!(ev.request_id, ev.provider_request_id);
    }

    /// AISIX-Cloud#1289 follow-up: `extract_response_usage` returns `None` for
    /// a body without a `usage` object, so the estimation
    /// fallback (AISIX-Cloud#1074) works off a defaulted `ResponseUsage` — and
    /// used to drop a perfectly good top-level `id` with it. The estimated
    /// record must still name the upstream call it came from. Fails before the
    /// follow-up (empty), passes after.
    #[tokio::test]
    async fn records_the_provider_response_id_when_usage_is_estimated_1289() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp_1289_estimated",
                "object": "response",
                "model": "gpt-4o-2024-08-06",
                "output": [{
                    "type": "message",
                    "id": "msg_e",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hello there"}]
                }]
                // No `usage` block at all — the estimator fills the counters.
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));

        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hello"
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert!(
            ev.usage_estimated,
            "fixture has no usage block, so this must be the estimated path",
        );
        assert_eq!(ev.provider_request_id, "resp_1289_estimated");
    }

    /// The buffered-SSE reader takes the served tier off the terminal
    /// Response snapshot, never off an earlier one.
    #[test]
    fn buffered_sse_tier_is_the_terminal_snapshot_s() {
        let body = b"\
data: {\"type\":\"response.created\",\"response\":{\"id\":\"r\",\"service_tier\":\"auto\"}}\n\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n\
data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r\",\"service_tier\":\"priority\"}}\n\n\
data: [DONE]\n\n";
        assert_eq!(
            super::responses_sse_usage(body)
                .and_then(|u| u.service_tier)
                .as_deref(),
            Some("priority")
        );
        // A non-terminal snapshot can still name the requested tier.
        let created_only = b"\
data: {\"type\":\"response.created\",\"response\":{\"id\":\"r\",\"service_tier\":\"auto\"}}\n\n";
        assert!(super::responses_sse_usage(created_only).is_none());
    }

    /// The buffered-SSE reader (the `BufferFull` output-guardrail path holds
    /// the whole response) must find the id on `response.created` even when
    /// no terminal frame carried usage — that combination produces no
    /// `ResponseUsage` at all, which is exactly where the id used to vanish.
    #[test]
    fn buffered_sse_id_survives_a_stream_with_no_terminal_usage_1289() {
        let body = b"\
data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1289_buffered\"}}\n\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n\
data: [DONE]\n\n";
        assert!(
            super::responses_sse_usage(body).is_none(),
            "no terminal usage frame — the precondition for the lost-id case",
        );
        assert_eq!(
            super::responses_sse_provider_request_id(body),
            "resp_1289_buffered"
        );
    }

    /// AISIX-Cloud#1289, streaming: the id arrives on `response.created` and
    /// the terminal `response.completed` need not repeat it — this upstream
    /// deliberately omits it there. A reader that only looked at the terminal
    /// frame, or one that let the terminal frame overwrite what earlier
    /// frames established, records nothing; both are the failure this pins.
    #[tokio::test]
    async fn streaming_records_the_provider_response_id_from_response_created_1289() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let sse_body = "\
data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1289_stream\"}}\n\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n\
data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":9,\"output_tokens\":3}}}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse_body),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));

        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hi",
                "stream": true
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        // Draining runs the stream to completion → the end-of-stream emit.
        let _ = to_bytes(resp.into_body(), 65536).await.unwrap();

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for a streaming 200")
            .expect("usage event sender dropped");
        assert_eq!(ev.prompt_tokens, 9, "terminal-frame usage must still win");
        assert_eq!(
            ev.provider_request_id, "resp_1289_stream",
            "the id seen on response.created must survive the terminal frame",
        );
    }

    /// AISIX-Cloud#867: the verbatim-OpenAI /v1/responses path must apply the
    /// resolved ProviderKey's `request.*` overrides to the outbound call —
    /// both the `default_body_fields` injection (body) and the
    /// `default_headers` injection (header) must reach the upstream. The mock
    /// only matches (200) when BOTH the injected body field AND header are
    /// present, so a 200 proves the overrides were applied. Before the fix the
    /// outbound body/headers carried neither → mock wouldn't match → wiremock
    /// 404 → non-200.
    #[tokio::test]
    async fn responses_verbatim_applies_pk_request_overrides_issue_867() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(body_partial_json(serde_json::json!({"safe_flag": true})))
            .and(header("x-custom", "trace-on"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp-1",
                "object": "response",
                "output": [],
                "usage": {"input_tokens": 3, "output_tokens": 1}
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(openai_pk_with_overrides(&upstream.uri()));
        snap.models.insert(openai_model("gpt-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-resp",
                "input": "hi"
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
    }

    /// #543: an OUTPUT-blocked /v1/responses still records the billed
    /// upstream tokens (the provider already charged), marked
    /// `guardrail_blocked`, with status 422 — NOT a zero-token event. Zeroing
    /// would let the customer's budget ledger underreport spend they paid the
    /// provider for (the output analog of chat.rs's UpstreamCharge).
    #[tokio::test]
    async fn output_block_records_billed_tokens_issue_543() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let upstream_body = serde_json::json!({
            "id": "resp-blk",
            "object": "response",
            "output": [{"type":"message","role":"assistant","content":[{"type":"output_text","text":"sure: BLOCKME"}]}],
            "usage": {"input_tokens": 11, "output_tokens": 7}
        });
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model":"gpt-4o-resp","input":"hi"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("a UsageEvent must be emitted for an output-blocked response (#543)")
            .expect("usage_sink sender dropped");
        assert_eq!(
            event.prompt_tokens, 11,
            "billed input tokens must be recorded despite the block",
        );
        assert_eq!(
            event.completion_tokens, 7,
            "billed output tokens must be recorded despite the block",
        );
        assert_eq!(event.status_code, 422);
        assert!(
            event.guardrail_blocked,
            "the output-block event must be marked guardrail_blocked",
        );
    }

    /// Companion: an upstream 200 missing the `usage` block entirely
    /// (some relay / compat backends) now emits an ESTIMATED usage
    /// event (AISIX-Cloud#1074) — the call must not stay invisible to
    /// billing. (Pre-#1074 this edge kept the pre-#404 no-emit
    /// behaviour.)
    #[tokio::test]
    async fn estimates_usage_event_when_upstream_omits_usage_block() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // 200 OK but no `usage` field — should NOT emit.
        let upstream_body = serde_json::json!({
            "id": "resp-abc",
            "object": "response",
            "model": "gpt-4o-2024-08-06",
            "output": []
        });
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hello"
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("estimated UsageEvent must be emitted when `usage` is absent")
            .expect("usage_sink sender dropped");
        // input "hello" per the cookbook message scheme: 3 per-message
        // + "user" (1) + "hello" (1) + 3 reply priming = 8. Empty
        // `output` → completion stays 0.
        assert_eq!(event.prompt_tokens, 8);
        assert_eq!(event.completion_tokens, 0);
        assert!(
            event.usage_estimated,
            "locally-counted tokens must be flagged"
        );
    }

    /// A native stream that never reports usage estimates its prompt from the
    /// request, the same count the non-streaming path above gets.
    #[tokio::test]
    async fn estimates_prompt_when_native_stream_omits_usage() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let sse = "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-abc\",\"object\":\"response\",\"model\":\"gpt-4o-2024-08-06\",\"output\":[]}}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));

        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hello",
                "stream": true
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        to_bytes(resp.into_body(), 65536).await.unwrap();

        let event = tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage_sink sender dropped");
        assert_eq!(event.prompt_tokens, 8);
        assert!(event.usage_estimated);
    }

    /// #808: a streaming `/v1/responses` 200 (e.g. all Codex traffic, which
    /// always streams) MUST emit a UsageEvent with the tokens carried on the
    /// terminal `response.completed` event — pre-#808 the streaming path
    /// dropped the event entirely, so successful streamed calls were invisible
    /// to the dashboard Logs and the budget ledger while 4xx/5xx still logged.
    /// Bytes must still pass through verbatim (SSE shape preserved). Fails
    /// before the fix (no event), passes after.
    #[tokio::test]
    async fn streaming_path_emits_usage_event_from_terminal_event_issue_808() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // Real Responses-API streaming: deltas then a terminal
        // `response.completed` carrying the authoritative `usage` block
        // (nested under `response`, with reasoning + cached sub-counts).
        let sse_body = "\
data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\"}}\n\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n\
data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"usage\":{\"input_tokens\":11,\"output_tokens\":7,\"output_tokens_details\":{\"reasoning_tokens\":3},\"input_tokens_details\":{\"cached_tokens\":2}}}}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse_body),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hi",
                "stream": true
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        // Draining the body runs the stream to completion → the Drop guard
        // fires the end-of-stream emit. Bytes must survive verbatim.
        let body_bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert!(
            body_bytes.starts_with(b"data: "),
            "SSE shape must pass through verbatim",
        );
        assert!(
            body_bytes.windows(b"[DONE]".len()).any(|w| w == b"[DONE]"),
            "terminal frames must reach the client unchanged",
        );

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for a streaming 200 (#808)")
            .expect("usage event sender dropped");
        assert_eq!(ev.status_code, 200);
        assert_eq!(ev.inbound_protocol, "openai");
        assert_eq!(ev.prompt_tokens, 11);
        assert_eq!(ev.completion_tokens, 7);
        assert_eq!(ev.reasoning_tokens, 3);
        assert_eq!(ev.cached_prompt_tokens, 2);
        assert!(
            rx.try_recv().is_err(),
            "exactly one UsageEvent for a single streamed request",
        );
    }

    /// AISIX-Cloud#867: a streaming `/v1/responses` 200 (every Codex request,
    /// which always streams) MUST carry the resolved ProviderKey's telemetry
    /// attribution tags — provider_kind / provider_featured / branded_provider
    /// / pk_label — exactly like `/v1/messages` and `/v1/chat/completions`.
    /// Pre-fix the responses handler left these at default, so Codex logs were
    /// missing the upstream vendor + PK label that Claude-Code (Anthropic SDK)
    /// logs show. Fails before the fix (empty tags), passes after.
    #[tokio::test]
    async fn streaming_path_emits_provider_telemetry_tags_issue_867() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let sse_body = "\
data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\"}}\n\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n\
data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"usage\":{\"input_tokens\":11,\"output_tokens\":7}}}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse_body),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_openai_tagged(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hi",
                "stream": true
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = to_bytes(resp.into_body(), 65536).await.unwrap();

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for a streaming 200")
            .expect("usage event sender dropped");
        assert_eq!(ev.status_code, 200);
        assert_eq!(
            ev.provider_kind, "catalog",
            "provider_kind must mirror the resolved PK's telemetry_tags.kind",
        );
        assert!(
            ev.provider_featured,
            "provider_featured must mirror telemetry_tags.featured",
        );
        assert_eq!(
            ev.branded_provider, "openai",
            "branded_provider must mirror telemetry_tags.branded_provider",
        );
        assert_eq!(
            ev.pk_label, "prod-codex-key",
            "pk_label must mirror telemetry_tags.pk_label",
        );
    }

    /// AISIX-Cloud#867 (non-streaming sibling): the same per-PK telemetry
    /// attribution must land on a non-streaming `/v1/responses` 200, which
    /// emits from the handler via `ResponseDispatchSuccess.provider_key_id`
    /// (a different threading path than the streaming Drop guard above).
    #[tokio::test]
    async fn non_streaming_emits_provider_telemetry_tags_issue_867() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let upstream_body = serde_json::json!({
            "id": "resp-abc",
            "object": "response",
            "output": [{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}],
            "usage": {"input_tokens": 17, "output_tokens": 23}
        });
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai_tagged(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hello"
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for /v1/responses 200")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.provider_kind, "catalog");
        assert!(ev.provider_featured);
        assert_eq!(ev.branded_provider, "openai");
        assert_eq!(ev.pk_label, "prod-codex-key");
    }

    /// Per #655: a 5xx upstream now emits ONE zero-token UsageEvent for the
    /// failed attempt, so the dashboard's Logs tab surfaces the failure
    /// alongside its siblings. (Pre-#655 the responses handler dropped the
    /// event on the error path — the failed request was invisible.) The
    /// event carries the mapped status (502), zero tokens, an error class,
    /// and the initial-attempt classification.
    #[tokio::test]
    async fn upstream_5xx_emits_zero_token_failed_attempt_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(500).set_body_string("Internal"))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hello"
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        // A direct model now carries the deployment default retry budget (2),
        // so a persistent 5xx produces three attempts — initial + two retries
        // — each its own zero-token event. Before the per-model budget landed
        // the knob only existed on a model group, so this was one attempt.
        let mut events = Vec::new();
        for _ in 0..3 {
            let ev = tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv())
                .await
                .expect("a failed-attempt UsageEvent must be emitted within the timeout")
                .expect("the usage sink channel must not be closed");
            events.push(ev);
        }
        events.sort_by_key(|e| e.attempt_index);
        for ev in &events {
            assert_eq!(ev.status_code, 502, "failed attempt records the mapped 502");
            assert_eq!(ev.prompt_tokens, 0, "failed attempt has zero tokens");
            assert_eq!(ev.completion_tokens, 0, "failed attempt has zero tokens");
            assert_eq!(
                ev.error_class, "upstream_status",
                "500 upstream maps to an upstream_status error class",
            );
        }
        assert_eq!(
            events
                .iter()
                .map(|e| e.attempt_kind.as_str())
                .collect::<Vec<_>>(),
            vec!["initial", "retry", "retry"],
            "the retries re-hit the SAME model, so they are retries not fallbacks",
        );

        // No further events — the budget is exhausted and there is no
        // separate terminal event (the last attempt itself is terminal).
        let extra = tokio::time::timeout(std::time::Duration::from_millis(100), rx.recv()).await;
        if let Ok(Some(ev)) = extra {
            panic!(
                "expected exactly three events for an exhausted budget, got a fourth: \
                 attempt_index={} status_code={}",
                ev.attempt_index, ev.status_code,
            );
        }
    }

    /// A 200 with `usage: {}` (malformed — `input_tokens` is required
    /// by the Responses-API spec) now emits an ESTIMATED usage event
    /// (AISIX-Cloud#1074) instead of dropping the record. Same edge as
    /// the omitted-usage test but the gate is one layer deeper —
    /// `usage` exists but is empty. (Pre-#1074, per issue #404 audit
    /// MEDIUM-1, this dropped the event entirely.)
    #[tokio::test]
    async fn estimates_usage_event_when_usage_block_is_empty() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let upstream_body = serde_json::json!({
            "id": "resp-abc",
            "object": "response",
            "output": [],
            "usage": {}  // malformed — input_tokens required by spec
        });
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hi"
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("estimated UsageEvent must be emitted for malformed `usage: {}`")
            .expect("usage_sink sender dropped");
        // input "hi" counts per the cookbook message scheme: 3 per-message
        // + "user" (1) + "hi" (1) + 3 reply priming = 8. Empty output → 0.
        assert_eq!(event.prompt_tokens, 8);
        assert_eq!(event.completion_tokens, 0);
        assert!(
            event.usage_estimated,
            "locally-counted tokens must be flagged"
        );
    }

    /// #429 follow-up: a 200 whose `usage` carries
    /// `input_tokens` but omits `output_tokens` is still a real billable
    /// call. It MUST emit a UsageEvent with `completion_tokens = 0`
    /// (coercing the missing side to 0), NOT be dropped. Only a
    /// fully absent / input-less usage block skips.
    #[tokio::test]
    async fn emits_with_zero_output_when_output_tokens_missing() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let upstream_body = serde_json::json!({
            "id": "resp-abc",
            "object": "response",
            "output": [],
            "usage": { "input_tokens": 17 }  // missing output_tokens
        });
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-4o-resp",
                "input": "hi"
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must still be emitted when only output_tokens is missing")
            .expect("usage_sink sender dropped");
        assert_eq!(event.prompt_tokens, 17, "input side must be recorded");
        assert_eq!(
            event.completion_tokens, 0,
            "missing output_tokens must default to 0, not drop the event"
        );
    }

    /// AISIX-Cloud#947: the streamed content capture prefers the terminal
    /// `response.completed` event's full output over accumulated deltas —
    /// the terminal object is authoritative (includes tool-call items the
    /// deltas may have missed).
    #[test]
    fn sse_text_capture_prefers_terminal_full_output() {
        let mut cap = super::SseTextCapture::new(1024);
        cap.observe(&serde_json::json!({
            "type": "response.output_text.delta",
            "delta": "partial "
        }));
        cap.observe(&serde_json::json!({
            "type": "response.completed",
            "response": {
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "the full text"}]}
                ]
            }
        }));
        assert_eq!(cap.into_text(), "the full text");
    }

    /// AISIX-Cloud#947: a stream that aborts before any terminal event falls
    /// back to the concatenated deltas — including tool-call argument deltas,
    /// which stream via their own event type.
    #[test]
    fn sse_text_capture_falls_back_to_deltas_on_abort() {
        let mut cap = super::SseTextCapture::new(1024);
        cap.observe(&serde_json::json!({
            "type": "response.output_text.delta",
            "delta": "hello "
        }));
        cap.observe(&serde_json::json!({
            "type": "response.function_call_arguments.delta",
            "delta": "{\"city\":\"SF\"}"
        }));
        assert_eq!(cap.into_text(), "hello \n{\"city\":\"SF\"}");
    }

    /// A call's argument deltas are keyed by their item, so they join even
    /// when an upstream leaves `output_index` out.
    #[test]
    fn frame_class_keys_a_calls_deltas_by_item() {
        use crate::sse_window::{FrameClass, ToolPiece};
        let delta = serde_json::json!({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": "x"});
        assert_eq!(
            super::responses_frame_class(&delta),
            FrameClass::Tool(vec![ToolPiece::arguments(
                Some("fc_1".to_owned()),
                "x".to_owned()
            )])
        );
        let added = serde_json::json!({"type": "response.output_item.added", "output_index": 0, "item": {"id": "fc_1", "type": "function_call", "name": "f"}});
        assert_eq!(
            super::responses_frame_class(&added),
            FrameClass::Tool(vec![ToolPiece::name(
                Some("fc_1/name".to_owned()),
                "f".to_owned()
            )])
        );
    }

    /// Deltas of one part join as sent, so a value split across them is read
    /// whole; a different part, call or event starts a new line, so two
    /// texts never meet.
    #[test]
    fn stream_text_joins_a_parts_deltas_and_keeps_texts_apart() {
        let events = [
            serde_json::json!({"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": "say SPLIT"}),
            serde_json::json!({"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": "VALUE do_foo"}),
            serde_json::json!({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 1, "delta": "bar_x"}),
            serde_json::json!({"type": "response.output_text.done", "item_id": "msg_1", "output_index": 0, "content_index": 0, "text": "say SPLITVALUE do_foo"}),
        ];
        let mut cap = super::SseTextCapture::new(1024).keep_segments();
        for e in &events {
            cap.observe(e);
        }
        let sse: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
        for text in [
            cap.scan_text(),
            super::responses_sse_guardrail_text(sse.as_bytes()),
        ] {
            assert!(text.contains("SPLITVALUE"), "{text:?}");
            assert!(!text.contains("do_foobar_x"), "{text:?}");
            assert!(!text.contains("bar_xsay"), "{text:?}");
            // The `.done` repeats the deltas, and is read once.
            assert_eq!(text.matches("SPLITVALUE").count(), 1, "{text:?}");
        }
        cap.observe(
            &serde_json::json!({"type": "response.completed", "response": {"output": [
            {"type": "message", "content": [{"type": "output_text", "text": "ONLY_IN_SNAPSHOT"}]}]}}),
        );
        let text = cap.scan_text();
        assert!(text.contains("SPLITVALUE"), "{text:?}");
        assert!(text.contains("ONLY_IN_SNAPSHOT"), "{text:?}");
    }

    /// AISIX-Cloud#947: delta accumulation is bounded to the capture cap so
    /// a long stream can't grow the buffer without limit.
    #[test]
    fn sse_text_capture_bounds_delta_accumulation() {
        let mut cap = super::SseTextCapture::new(10);
        for _ in 0..100 {
            cap.observe(&serde_json::json!({
                "type": "response.output_text.delta",
                "delta": "0123456789"
            }));
        }
        let text = cap.into_text();
        // One push may land after the buffer crosses the cap; the point is
        // the accumulation stops near the cap instead of growing 100x.
        assert!(text.len() <= 20, "delta buffer must stay near the cap");
    }

    #[test]
    fn stream_text_reads_every_authoritative_output_carrier() {
        let cases = [
            (
                serde_json::json!({"type":"response.output_text.done","text":"OUTPUT_DONE"}),
                "OUTPUT_DONE",
            ),
            (
                serde_json::json!({"type":"response.refusal.done","refusal":"REFUSAL_DONE"}),
                "REFUSAL_DONE",
            ),
            (
                serde_json::json!({"type":"response.function_call_arguments.done","name":"lookup","arguments":"FUNCTION_DONE"}),
                "FUNCTION_DONE",
            ),
            (
                serde_json::json!({"type":"response.mcp_call_arguments.done","arguments":"MCP_DONE"}),
                "MCP_DONE",
            ),
            (
                serde_json::json!({"type":"response.custom_tool_call_input.done","input":"CUSTOM_DONE"}),
                "CUSTOM_DONE",
            ),
            (
                serde_json::json!({"type":"response.content_part.added","part":{"type":"refusal","refusal":"PART_ADDED"}}),
                "PART_ADDED",
            ),
            (
                serde_json::json!({"type":"response.output_item.done","item":{"type":"message","content":[{"type":"refusal","refusal":"ITEM_DONE"}]}}),
                "ITEM_DONE",
            ),
            (
                serde_json::json!({"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"refusal","refusal":"TERMINAL"}]}]}}),
                "TERMINAL",
            ),
        ];
        for (event, expected) in cases {
            for push in [super::push_responses_text, super::push_responses_scan_text] {
                let mut text = crate::sse_window::ScanText::default();
                push(&mut text, &event);
                assert!(text.text().contains(expected), "{event}");
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────
    // AISIX-Cloud#1330 / #1024 — `/v1/responses` is the other family the
    // handler-family rule names by hand: it carries Codex traffic, and a
    // chat-only test would stay green forever while this one silently
    // reported nothing.
    // ─────────────────────────────────────────────────────────────────

    /// The same in-process masking row the chat / messages tests use.
    fn masking_guardrail() -> ResourceEntry<aisix_core::models::Guardrail> {
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{
                "name": "eda-mask",
                "kind": "pii",
                "hook_point": "both",
                "detectors": [],
                "custom_patterns": [
                    {"name": "eda_version", "regex": "version\\s*:\\s*(\\d+(?:\\.\\d+)+)", "action": "mask", "replacement": "***"}
                ]
            }"#,
        )
        .unwrap();
        ResourceEntry::new("g-mask", row, 1)
    }

    /// `spans` is how many times the pattern occurs in what the upstream
    /// actually sent: the Responses streaming wire shape repeats the full
    /// text on the terminal `response.completed` event, so a value that
    /// appears once to a reader is two masked spans on the wire.
    #[track_caller]
    fn assert_masked_by_eda(event: &aisix_obs::UsageEvent, spans: u32) {
        let hits = &event.guardrail_enforced_hits;
        assert!(
            !hits.is_empty(),
            "the enforcing mask left no audit trail on the usage event: {event:?}",
        );
        let hit = hits
            .iter()
            .find(|h| h.hook == "output")
            .unwrap_or_else(|| panic!("no output-hook enforced hit in {hits:?}"));
        assert_eq!(hit.guardrail_name, "eda-mask");
        assert_eq!(hit.action, "masked");
        assert_eq!(hit.counts.get("eda_version").copied(), Some(spans));
        let wire = serde_json::to_string(event).expect("event serialises");
        assert!(
            !wire.contains("9.9.9"),
            "masked value reached the event: {wire}"
        );
    }

    /// Non-streaming `/v1/responses`.
    #[tokio::test]
    async fn responses_usage_event_carries_the_enforced_mask() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp-mask-1",
                "object": "response",
                "model": "gpt-4o-2024-08-06",
                "output": [{
                    "type": "message",
                    "id": "msg-1",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "the version: 9.9.9 build"}]
                }],
                "usage": {"input_tokens": 5, "output_tokens": 7, "total_tokens": 12}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, masking_guardrail());

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model": "gpt-4o-resp", "input": "hi"}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        assert!(body.contains("***"), "the response was not masked: {body}");

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage_sink sender dropped");
        assert_masked_by_eda(&event, 1);
    }

    /// Streaming `/v1/responses` — pitfall (1) of #1024 on the Codex path.
    #[tokio::test]
    async fn streaming_responses_usage_event_carries_the_enforced_mask() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let sse = "event: response.output_text.delta\n\
                   data: {\"type\":\"response.output_text.delta\",\"delta\":\"the version: 9.9.9 build\"}\n\n\
                   event: response.completed\n\
                   data: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"the version: 9.9.9 build\"}]}],\"usage\":{\"input_tokens\":5,\"output_tokens\":7,\"total_tokens\":12}}}\n\n\
                   data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, masking_guardrail());

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(
                serde_json::json!({"model": "gpt-4o-resp", "input": "hi", "stream": true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        // Drain the body so the stream's Drop guard fires the usage event.
        let streamed =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        assert!(
            streamed.contains("***"),
            "the stream was not masked: {streamed}"
        );
        assert!(
            !streamed.contains("9.9.9"),
            "the stream leaked the value: {streamed}"
        );

        let event = tokio::time::timeout(std::time::Duration::from_millis(1000), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage_sink sender dropped");
        // One value: the terminal event's repeat of it is not counted again.
        assert_masked_by_eda(&event, 1);
    }

    /// The live `/v1/responses` relay reads each frame to find the terminal
    /// event's usage. Reading only the FIRST `data:` line left a terminal
    /// frame written over several lines unparseable, and the counters then
    /// came from the local token estimator instead of the provider — which
    /// is invisible unless the assertion pins the exact numbers, because
    /// "usage exists" is true either way.
    #[test]
    fn drain_reads_a_terminal_frame_spread_over_several_data_lines() {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(
            b"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_ml\"}}\n\n",
        );
        // ONE frame, ONE JSON document, three `data:` lines.
        buf.extend_from_slice(
            b"event: response.completed\ndata: {\"type\":\"response.completed\",\ndata: \"response\":{\"id\":\"resp_ml\",\"usage\":\n\
              data: {\"input_tokens\":4321,\"output_tokens\":765,\"total_tokens\":5086}}}\n\n",
        );
        let mut acc = None;
        let mut out = Vec::new();
        let mut first = false;
        super::drain_responses_sse_frames(
            &mut buf,
            &mut acc,
            None,
            std::time::Instant::now(),
            &mut first,
            "client-facing",
            &Default::default(),
            &mut out,
            &mut super::AnswerFinish::single("client-facing"),
        );
        let usage = acc.expect("the terminal frame must be parsed");
        assert_eq!(usage.prompt_tokens, 4321);
        assert_eq!(usage.completion_tokens, 765);
        assert_eq!(usage.provider_request_id, "resp_ml");
    }

    #[test]
    fn only_a_terminal_event_marks_the_end_not_text_naming_it() {
        let drain = |frames: &[u8]| {
            let mut buf = frames.to_vec();
            super::drain_responses_sse_frames(
                &mut buf,
                &mut None,
                None,
                std::time::Instant::now(),
                &mut false,
                "client-facing",
                &Default::default(),
                &mut Vec::new(),
                &mut super::AnswerFinish::single("client-facing"),
            )
            .terminal
        };
        assert!(!drain(
            b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"response.completed\"}\n\n"
        ));
        assert!(drain(
            b"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\"}}\n\n"
        ));
    }

    /// Draining a chunk of many frames is linear in its bytes: shifting the
    /// remainder of `buf` down once per frame would move ~n²/2 bytes here,
    /// terabytes, where reading in place takes about a second unoptimised.
    /// Every complete frame is forwarded and the unfinished one stays.
    #[test]
    fn draining_one_large_chunk_is_linear() {
        let frame: &[u8] = b": keep-alive ping from the upstream\n\n";
        let count = 1_000_000;
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut buf = frame.repeat(count);
            buf.extend_from_slice(b"data: {\"type\"");
            let mut out = Vec::new();
            super::drain_responses_sse_frames(
                &mut buf,
                &mut None,
                None,
                std::time::Instant::now(),
                &mut false,
                "client-facing",
                &Default::default(),
                &mut out,
                &mut super::AnswerFinish::single("client-facing"),
            );
            let _ = tx.send((buf, out));
        });
        let (buf, out) = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("draining a large chunk did not finish in linear time");
        assert_eq!(buf, b"data: {\"type\"");
        assert_eq!(out, frame.repeat(count));
    }

    /// The same drain on a CRLF-framed stream with no `[DONE]` sentinel —
    /// what OpenAI's Responses API actually sends — must read identically.
    #[test]
    fn drain_reads_a_crlf_framed_stream_with_no_done_sentinel() {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b": keep-alive\r\n\r\n");
        buf.extend_from_slice(
            b"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_crlf\",\"usage\":{\"input_tokens\":11,\"output_tokens\":3,\"total_tokens\":14}}}\r\n\r\n",
        );
        let mut acc = None;
        let mut out = Vec::new();
        let mut first = false;
        super::drain_responses_sse_frames(
            &mut buf,
            &mut acc,
            None,
            std::time::Instant::now(),
            &mut first,
            "client-facing",
            &Default::default(),
            &mut out,
            &mut super::AnswerFinish::single("client-facing"),
        );
        let usage = acc.expect("a CRLF terminal frame must be parsed");
        assert_eq!(usage.prompt_tokens, 11);
        assert_eq!(usage.completion_tokens, 3);
        assert!(buf.is_empty(), "both complete frames were drained");
    }

    /// Generated reasoning is out of the output-guardrail scope. A
    /// `reasoning` item DOES carry `content[]` with `text` parts, and the
    /// walk reads `content` off every item regardless of type — so without
    /// an explicit skip the model's own reasoning reached the output scan
    /// on this surface while the chat and `/v1/messages` surfaces excluded
    /// it.
    #[test]
    fn responses_output_scan_excludes_generated_reasoning() {
        let resp = serde_json::json!({
            "output": [
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "SUMMARYSECRET"}],
                    "content": [{"type": "reasoning_text", "text": "REASONINGSECRET"}]
                },
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "the visible answer"}]
                },
                {"type": "function_call", "name": "lookup", "arguments": "{\"q\":\"argtext\"}"}
            ]
        });
        let scanned = super::responses_output_scan_text(&resp);
        assert!(!scanned.contains("REASONINGSECRET"), "got {scanned:?}");
        assert!(!scanned.contains("SUMMARYSECRET"), "got {scanned:?}");
        // The tool-call coverage the walk exists for is untouched.
        assert!(scanned.contains("the visible answer"));
        assert!(scanned.contains("lookup") && scanned.contains("argtext"));
    }

    /// Tool-call ids are opaque handles: neither a replayed call's
    /// `call_id` nor a result's reaches the scan, while the call's name and
    /// arguments do.
    #[test]
    fn responses_input_scan_leaves_out_call_ids() {
        let item = serde_json::json!({
            "type": "function_call", "id": "fc_ITEMID", "call_id": "call_BASEID__thought__SIGNATURE",
            "name": "lookup", "arguments": "{\"q\":\"argtext\"}"
        });
        let scanned = super::responses_item_text(&item);
        assert!(
            !scanned.contains("BASEID")
                && !scanned.contains("SIGNATURE")
                && !scanned.contains("ITEMID"),
            "got {scanned:?}"
        );
        assert!(
            scanned.contains("lookup") && scanned.contains("argtext"),
            "got {scanned:?}"
        );
        let output = serde_json::json!({
            "type": "function_call_output", "call_id": "call_BASEID", "output": "ok"
        });
        assert!(!super::responses_item_text(&output).contains("call_BASEID"));
    }

    /// The request side is the mirror: a `reasoning` item replayed by the
    /// caller is text entering the model, and both slots the mask rewrites
    /// have to be slots the scan reads.
    #[test]
    fn responses_input_scan_covers_replayed_reasoning_content_and_summary() {
        let item = serde_json::json!({
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "SUMMARYSECRET"}],
            "content": [{"type": "reasoning_text", "text": "REASONINGSECRET"}]
        });
        let scanned = super::responses_item_text(&item);
        assert!(scanned.contains("REASONINGSECRET"), "got {scanned:?}");
        assert!(scanned.contains("SUMMARYSECRET"), "got {scanned:?}");
    }

    /// A streamed `/v1/responses` relay writes ONE access-log line, at the
    /// stream's end rather than when the head went out, so each of the three
    /// endings reports its own outcome (AISIX-Cloud#1571).
    ///
    /// The upstream is a real chunked SSE server rather than a canned body:
    /// this family relays BYTES, so an upstream that answers in one chunk
    /// would hand the caller the whole stream in a single frame and the
    /// "walked away mid-stream" ending could not happen at all.
    #[tokio::test]
    async fn a_streamed_relay_writes_one_line_per_stream_ending() {
        let upstream = crate::test_log::spawn_sse_upstream(vec![
            "event: response.output_text.delta\n\
             data: {\"type\":\"response.output_text.delta\",\"delta\":\"a \"}\n\n"
                .to_string(),
            "event: response.output_text.delta\n\
             data: {\"type\":\"response.output_text.delta\",\"delta\":\"clean answer\"}\n\n"
                .to_string(),
            "event: response.completed\n\
             data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_stream\",\
             \"usage\":{\"input_tokens\":5,\"output_tokens\":2,\"total_tokens\":7}}}\n\n"
                .to_string(),
            "data: [DONE]\n\n".to_string(),
        ])
        .await;

        let snap = new_snap_openai(&upstream);
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg()).without_cache();
        let metrics = state.metrics.clone();
        let app = crate::build_router(state);

        let endings = crate::test_log::three_stream_endings(app, || {
            make_req(serde_json::json!({"model":"gpt-4o-resp","input":"hi","stream":true}))
        })
        .await;
        crate::test_log::assert_one_line_per_ending(&endings, "/v1/responses", "k-1");
        crate::test_log::assert_latency_is_time_to_first_token(&endings);
        crate::test_log::assert_request_families_follow_the_endings(
            &metrics,
            "/v1/responses",
            true,
        );
        assert_eq!(
            endings.delivered.field("provider_request_id").as_deref(),
            Some("resp_stream"),
            "the id rides the terminal frame, which only the end-of-stream line can see",
        );
    }

    /// A verbatim `/v1/responses` stream under a `pii` row in `window` mode,
    /// through the router with a usage sink: what the caller reads and the
    /// usage event it leaves.
    async fn verbatim_window_case(
        frames: &[serde_json::Value],
        row: serde_json::Value,
    ) -> (StatusCode, String, aisix_obs::UsageEvent) {
        let upstream = MockServer::builder().start().await;
        let mut sse = String::new();
        for (seq, f) in frames.iter().enumerate() {
            let mut f = f.clone();
            f["sequence_number"] = serde_json::json!(seq);
            sse.push_str(&format!(
                "event: {}\ndata: {f}\n\n",
                f["type"].as_str().unwrap()
            ));
        }
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;
        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("gpt-4o-resp"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let mut row = row;
        row["name"] = "window-row".into();
        row["kind"] = "pii".into();
        row["hook_point"] = "output".into();
        row["stream_processing_mode"] = "window".into();
        row["window_size"] = 24.into();
        row["window_overlap_size"] = 4.into();
        let row: aisix_core::models::Guardrail = serde_json::from_value(row).unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-window", row, 1));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(aisix_obs::UsageSink::new(tx));
        let resp = crate::build_router(state)
            .oneshot(make_req(
                serde_json::json!({"model": "gpt-4o-resp", "input": "hi", "stream": true}),
            ))
            .await
            .unwrap();
        let status = resp.status();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
        let event = tokio::time::timeout(std::time::Duration::from_millis(2000), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage_sink sender dropped");
        (status, body, event)
    }

    fn verbatim_frames(parts: &[&str], extra: Vec<serde_json::Value>) -> Vec<serde_json::Value> {
        use serde_json::json;
        let full: String = parts.concat();
        let mut f = vec![
            json!({"type": "response.created", "response": {"id": "resp_w", "status": "in_progress", "output": []}}),
            json!({"type": "response.output_item.added", "output_index": 0, "item": {"id": "msg_1", "type": "message", "role": "assistant", "content": []}}),
            json!({"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "output_index": 1, "summary_index": 0, "delta": "thinking"}),
        ];
        for d in parts {
            f.push(json!({"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": d}));
        }
        f.extend(extra);
        f.push(json!({"type": "response.output_text.done", "item_id": "msg_1", "output_index": 0, "content_index": 0, "text": full}));
        f.push(json!({"type": "response.content_part.done", "item_id": "msg_1", "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": full}}));
        f.push(json!({"type": "response.completed", "response": {"id": "resp_w", "status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": full}]}], "usage": {"input_tokens": 5, "output_tokens": 7, "total_tokens": 12}}}));
        f
    }

    const WINDOW_TEXT: [&str; 8] = [
        "The quick brown fox ",
        "jumps over. Mail ",
        "ann",
        "a@exam",
        "ple.com today. ",
        "More filler text to ",
        "fill the windows. ",
        "The end. ",
    ];

    #[tokio::test]
    async fn verbatim_window_masks_a_split_value_and_keeps_other_frames() {
        let (status, body, event) = verbatim_window_case(
            &verbatim_frames(&WINDOW_TEXT, Vec::new()),
            serde_json::json!({"detectors": [{"type": "email", "action": "mask"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains("example.com"), "{body}");
        assert!(body.contains("[EMAIL_REDACTED]"), "{body}");
        assert!(body.contains("\"delta\":\"thinking\""), "{body}");
        assert!(body.contains("The quick brown fox "), "{body}");
        assert!(body.contains("response.completed"), "{body}");
        assert!(!event.guardrail_blocked);
        assert_eq!(
            event.redacted_entity_counts.get("email").copied(),
            Some(1),
            "{:?}",
            event.redacted_entity_counts
        );
    }

    #[tokio::test]
    async fn verbatim_window_block_ends_on_an_in_stream_failure() {
        const JWT: &str = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
        let mut parts = WINDOW_TEXT.to_vec();
        parts.insert(6, JWT);
        parts.insert(7, " after. ");
        let (status, body, event) = verbatim_window_case(
            &verbatim_frames(&parts, Vec::new()),
            serde_json::json!({"detectors": [{"type": "email", "action": "mask"}, {"type": "jwt", "action": "block"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains(JWT), "{body}");
        assert!(body.contains("The quick brown fox "), "{body}");
        assert!(body.contains("\"code\":\"content_filter\""), "{body}");
        assert!(body.contains("response.failed"), "{body}");
        assert!(!body.contains("response.completed"), "{body}");
        assert!(event.guardrail_blocked);
        assert_eq!(event.status_code, 422);
    }

    #[tokio::test]
    async fn verbatim_window_fail_open_tool_cap_is_a_recorded_bypass() {
        use serde_json::json;
        let tool: Vec<_> = (0..12)
            .map(|i| json!({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 2, "delta": format!("{{\"n{i}\":\"{}\"}}", "a".repeat(30))}))
            .collect();
        let mut extra = vec![
            json!({"type": "response.output_item.added", "output_index": 2, "item": {"id": "fc_1", "type": "function_call", "call_id": "c1", "name": "lookup", "arguments": ""}}),
        ];
        extra.extend(tool);
        let (status, body, event) = verbatim_window_case(
            &verbatim_frames(&WINDOW_TEXT, extra),
            json!({"detectors": [{"type": "email", "action": "mask"}], "max_buffer_bytes": 200, "on_buffer_exceeded": "fail_open"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains("response.completed"), "{body}");
        assert_eq!(
            event.guardrail_bypassed_reason,
            crate::error::TAG_OUTPUT_BUFFER_EXCEEDED
        );
    }

    /// A value masked in a window that went out mid-stream is counted once,
    /// though the end of the stream still holds frames that repeat it: here
    /// only an argument-less tool call and `response.completed`.
    #[tokio::test]
    async fn verbatim_window_counts_a_released_mask_once_at_the_end() {
        use serde_json::json;
        let full: String = WINDOW_TEXT.concat();
        let mut frames = vec![
            json!({"type": "response.created", "response": {"id": "resp_w", "status": "in_progress", "output": []}}),
            json!({"type": "response.output_item.added", "output_index": 0, "item": {"id": "msg_1", "type": "message", "role": "assistant", "content": []}}),
        ];
        for d in WINDOW_TEXT {
            frames.push(json!({"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": d}));
        }
        frames.extend([
            json!({"type": "response.output_text.done", "item_id": "msg_1", "output_index": 0, "content_index": 0, "text": full}),
            json!({"type": "response.content_part.done", "item_id": "msg_1", "output_index": 0, "content_index": 0, "part": {"type": "output_text", "text": full}}),
            json!({"type": "response.output_item.done", "output_index": 0, "item": {"id": "msg_1", "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": full}]}}),
            json!({"type": "response.output_item.added", "output_index": 1, "item": {"id": "fc_1", "type": "function_call", "call_id": "c1", "name": "lookup", "arguments": ""}}),
            json!({"type": "response.output_item.done", "output_index": 1, "item": {"id": "fc_1", "type": "function_call", "call_id": "c1", "name": "lookup", "arguments": ""}}),
            json!({"type": "response.completed", "response": {"id": "resp_w", "status": "completed", "output": [
                {"type": "message", "content": [{"type": "output_text", "text": full}]},
                {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": ""},
            ], "usage": {"input_tokens": 5, "output_tokens": 7, "total_tokens": 12}}}),
        ]);
        let (status, body, event) = verbatim_window_case(
            &frames,
            json!({"detectors": [{"type": "email", "action": "mask"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains("example.com"), "{body}");
        assert!(body.contains("response.completed"), "{body}");
        // A tool call's empty arguments are never rewritten with the text.
        let item_done = body
            .split("\n\n")
            .find(|f| f.contains("response.output_item.done") && f.contains("fc_1"))
            .expect("the tool call's item.done went out");
        assert!(item_done.contains(r#""arguments":"""#), "{item_done}");
        assert_eq!(
            event.redacted_entity_counts.get("email").copied(),
            Some(1),
            "{:?}",
            event.redacted_entity_counts
        );
    }

    #[tokio::test]
    async fn verbatim_window_fail_closed_cap_refuses_the_held_token() {
        let long = "t".repeat(600);
        let mut parts = WINDOW_TEXT.to_vec();
        parts.push(&long);
        let (status, body, event) = verbatim_window_case(
            &verbatim_frames(&parts, Vec::new()),
            serde_json::json!({"detectors": [{"type": "email", "action": "mask"}], "max_buffer_bytes": 300, "on_buffer_exceeded": "fail_closed"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains(&long), "the held token went out");
        assert!(body.contains("response.failed"), "{body}");
        assert!(event.guardrail_blocked);
    }
}
