//! `POST /v1/messages` — Anthropic Messages API, any upstream.
//!
//! Two dispatch paths share this entry point:
//!
//! - **Anthropic upstream** (`Model.provider == anthropic`) — byte-for-byte
//!   passthrough to `{api_base}/v1/messages`. Preserves features the
//!   gateway-internal `ChatFormat` can't lossily round-trip (cache_control,
//!   thinking blocks, tool_use, image blocks). Adds `x-api-key` +
//!   `anthropic-version` headers, rewrites the `model` field to the
//!   upstream id, and relays the SSE response frame-by-frame — every byte
//!   as the provider wrote it except the caller-facing `model` name, which
//!   is restamped on `message_start` (see [`crate::model_echo`]).
//!
//! - **Non-Anthropic upstream** (`Model.provider == openai|gemini|deepseek`)
//!   — translates the Anthropic-shape body to the gateway's internal
//!   [`ChatFormat`], dispatches through the [`Hub`] to the matching
//!   [`Bridge`], and re-encodes the bridge's [`ChatResponse`] / chunk
//!   stream as Anthropic JSON or Anthropic SSE events
//!   (`message_start` / `content_block_*` / `message_delta` /
//!   `message_stop`). The translation helpers live in
//!   `aisix-provider-anthropic::wire`. Content blocks translate per the
//!   LiteLLM map (#722): text / image / document / tool_use /
//!   tool_result; thinking history blocks drop (non-replayable on the
//!   OpenAI wire).
//!
//! Both paths share the same auth, model lookup, allowed_models check,
//! access-log emission, metrics labels, and health tracker hooks.
//!
//! Errors use the Anthropic-shape envelope
//! `{type:"error", error:{type, message}}` (per
//! <https://docs.anthropic.com/en/api/errors>) so Claude SDKs and the
//! official `anthropic-sdk-python` envelope parser see a wire shape they
//! recognise. The inner `error.type` follows the Anthropic SDK's strict
//! `ErrorType` literal — `authentication_error` / `rate_limit_error` /
//! `api_error` / etc. — NOT the OpenAI envelope's DP-stable taxonomy.
//! See [`crate::error::ProxyError::into_anthropic_response`] for the
//! status-to-type mapping. (`/v1/chat/completions` continues to emit
//! the OpenAI-shape envelope with its DP-stable taxonomy.)

use aisix_core::{ApiSurface, AppliedGuardrail};
use aisix_obs::{
    content_capture_cap, AccessLog, CapturedContent, LatencyLabels, UsageEvent, UsageLabels,
};
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde_json::Value;
use std::pin::Pin;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use uuid::Uuid;

use crate::attempt::RecordsStreamRefusal;
use crate::attempt::{
    attempt_error_from_proxy, attempt_reached_upstream, ms_since, AttemptInfo, AttemptRecord,
    RoutingTelemetry,
};
use crate::auth::{AnthropicAuth, AuthenticatedKey};
use crate::chat::sanitize_tag;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::json::{Json, Unread};
use crate::request_body::{self, RequestBody, Unparsed};
use crate::state::ProxyState;
use crate::usage_attr::total_tokens_with_cache;

/// Anthropic API version header value injected on every forwarded request.
/// Shared with the `/v1/messages/count_tokens` handler so both Anthropic
/// passthrough paths pin the same version.
pub(crate) const ANTHROPIC_VERSION: &str = "2023-06-01";

pub async fn messages(
    State(state): State<ProxyState>,
    AnthropicAuth(auth): AnthropicAuth,
    client: ClientContext,
    body: Result<Unread<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let started = crate::attribution::request_started();
    let body = body.and_then(|body| {
        RequestBody::read(body, request_body::MESSAGES_CONTENT, |bytes| {
            request_body::may_forward(&state, &auth, ApiSurface::Messages, bytes)
        })
    });
    let mut body = match body {
        Ok(body) => body,
        Err(rej) => {
            // Classify the body-extractor failure (malformed JSON vs
            // 413 cap vs transport read error) via the shared helper so
            // /v1/messages and /v1/messages/count_tokens stay in lockstep
            // on the discrimination rules, then answer through `reject`,
            // which renders the Anthropic-shape envelope the Claude SDK
            // can parse (#336) and emits the access log + metrics.
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/messages",
                &client.request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::Anthropic,
                crate::error::proxy_error_from_json_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };
    let request_id = client.request_id.clone();
    crate::span_facts::note_request(
        &client,
        body.is_object()
            .then(|| aisix_obs::GenAiRequestParams::from_anthropic_messages(&body)),
    );
    let api_key_id = auth.entry.id.clone();

    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    // One snapshot for the whole request (#941): the handle this already
    // loaded to resolve the model now also serves dispatch, the terminal
    // metric emits and the usage events, instead of each loading its own.
    let snapshot = state.load_dispatch_snapshot();
    let model_id = crate::model_resolve::resolve_model(&snapshot, &model_name)
        .map(|e| e.id.clone())
        .unwrap_or_default();

    // Filled by `dispatch` once the per-request guardrail chain resolves;
    // read below to attach `applied_guardrails` to the telemetry event on both
    // the success and failure (input-block) paths (#379).
    let mut applied_guardrails: Vec<AppliedGuardrail> = Vec::new();
    // Filled by `dispatch` with per-detector PII mask counts (#932), same
    // dual-path lifecycle as `applied_guardrails`. Streaming output counts
    // travel via the stream builders' end-of-stream emit instead.
    let mut redaction_counts = crate::redact::RedactionCounts::new();
    // Filled by `dispatch` with monitor-mode guardrail observations
    // (AISIX-Cloud#562), same lifecycle as `redaction_counts`.
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    // Filled by `dispatch` with the request's ENFORCE-mode audit handle
    // (AISIX-Cloud#1330 / #1024), same dual-path lifecycle again — the
    // input-block path is exactly where a `blocked` hit is recorded.
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // #890 req-1: capture the client's streaming intent before dispatch
    // (which mutates the body).
    let stream_requested = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    match dispatch(
        &state,
        &snapshot,
        &auth,
        &mut body,
        &request_id,
        started,
        &client,
        &mut applied_guardrails,
        &mut redaction_counts,
        &mut monitor_hits,
        &mut audit,
    )
    .await
    {
        Ok(DispatchOutcome {
            response,
            provider_label,
            upstream_protocol,
            provider_key_id,
            upstream_model,
            metrics,
            usage_handled_by_stream,
            routing,
            captured_content,
            output_redactions,
            output_monitor_hits,
        }) => {
            // #932: fold the non-streaming response-side mask counts into
            // the per-request total before the terminal emit below.
            crate::redact::merge_counts(&mut redaction_counts, output_redactions);
            monitor_hits.extend(output_monitor_hits);
            let elapsed = started.elapsed();
            let refusal = response.as_ref().err();
            let status = refusal.map_or_else(
                || response.as_ref().map_or(200, |r| r.status().as_u16()),
                |err| err.status().as_u16(),
            );
            let guardrail_blocked = refusal.is_some_and(ProxyError::is_guardrail_block);
            if let Some(err) = refusal {
                crate::usage_attr::note_client_error_body(&snapshot, || err.anthropic_body());
            }
            // ONE ProviderKey lookup for both the metric emit and the
            // winner's usage event below (#941).
            let target_id = routing
                .winner()
                .map_or("", |winner| winner.target_model_id.as_str());
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &provider_key_id)
                .for_attempt(target_id);
            let request_upstream = crate::request_metrics::Upstream {
                provider: &provider_label,
                model: &model_name,
                upstream_model: &upstream_model,
                pk: pk.labels(),
                stream: stream_requested,
                is_fallback: routing.fallback_count() > 0,
            };
            // Conjoined with the request's own streaming flag rather than
            // resting on `usage_handled_by_stream` alone: a family that ever
            // reuses that flag to mean "already emitted" on a BUFFERED path,
            // the way chat's ensemble does, would park a line with no later
            // emitter to write it — and lose it silently.
            if stream_requested && usage_handled_by_stream {
                // A streamed response has no outcome yet: the head exists, nothing
                // has been delivered, and whether the caller reads it to the end
                // or walks away is minutes from being known. Park the line and
                // let whichever terminal emitter ends the request write it, with
                // that emitter's status, tokens and message (AISIX-Cloud#1571).
                crate::attribution::defer_access_log(
                    crate::attribution::PendingAccessLog::new(
                        "POST",
                        "/v1/messages",
                        &request_id,
                        &api_key_id,
                        started,
                    )
                    .with_model(&provider_label, &model_name)
                    .with_routing(&routing),
                    crate::request_metrics::PendingRequestMetrics::at_stream_end(
                        &state,
                        "/v1/messages",
                        crate::request_metrics::Caller::new(&auth),
                        request_upstream,
                        started,
                    ),
                );
            } else {
                emit_access_log(
                    &model_name,
                    &provider_label,
                    &api_key_id,
                    status,
                    elapsed,
                    &request_id,
                    Some(metrics.provider_request_id.as_str()),
                    &routing,
                    refusal,
                );
                crate::request_metrics::record(
                    &state,
                    "/v1/messages",
                    crate::request_metrics::Caller::new(&auth),
                    request_upstream,
                    status,
                    refusal.map_or_else(
                        || crate::attempt::answered_error_source(false, &routing),
                        crate::attempt::error_source,
                    ),
                    elapsed,
                );
            }
            // Per #655: one zero-token UsageEvent per failed attempt that
            // preceded the winner (non-streaming failover). No-op for a
            // first-try success and for the single-attempt streaming path.
            emit_failed_attempts_anthropic(
                &state,
                &snapshot,
                &request_id,
                &api_key_id,
                &provider_label,
                &model_name,
                &upstream_model,
                crate::request_metrics::Caller::new(&auth),
                &client,
                &applied_guardrails,
                &routing,
                // The winner's success event carries the terminal trace spans.
                /* terminal_last */
                false,
                // These are the attempts a WINNER superseded — the request
                // was served, so no guardrail refused it.
                /* guardrail_blocked */
                false,
                &audit,
            );
            if !usage_handled_by_stream {
                // Winning-attempt classification (#655). Direct models have
                // no recorded attempt → AttemptInfo defaults (index 0,
                // "initial", empty target). The streaming path emits the
                // winner from its Drop guard, so it is skipped here.
                let winner = routing.winner();
                // AISIX-Cloud#790: the event's model_id is the winning
                // TARGET's id so pricing resolves against it.
                let event_model_id = winner
                    .map(|w| w.target_model_id.as_str())
                    .unwrap_or(&model_id);
                let mut attempt = winner.map(AttemptInfo::from_record).unwrap_or_default();
                // A refusal names itself like one before the dispatch does.
                if let Some(err) = refusal {
                    attempt.error_class = crate::attempt::error_class(err).to_string();
                    attempt.error_message = crate::attempt::gateway_error_message(err);
                }
                // `latency_ms` is scoped to the winning attempt: the failed
                // attempts before it emitted their own events above, so
                // `elapsed` (whole request) would double-count them. The
                // access log carries the user-perceived total.
                let winner_latency = winner
                    .map(|w| Duration::from_millis(u64::from(w.latency_ms)))
                    .unwrap_or(elapsed);
                // Non-streaming: the caller waited for the complete response,
                // which is exactly the request clock. (The streaming paths
                // stamp this from inside the stream and skip this branch.)
                let mut metrics = metrics;
                metrics.downstream_latency_ms = crate::attempt::measured_ms(elapsed);
                emit_anthropic_usage_event(
                    &state,
                    &snapshot,
                    &pk,
                    upstream_protocol,
                    &request_id,
                    event_model_id,
                    &api_key_id,
                    &provider_label,
                    &model_name,
                    &model_name,
                    &upstream_model,
                    crate::request_metrics::Caller::new(&auth),
                    status,
                    winner_latency,
                    metrics,
                    &client,
                    attempt,
                    guardrail_blocked,
                    applied_guardrails.clone(),
                    redaction_counts.clone(),
                    monitor_hits.clone(),
                    captured_content,
                    /* terminal */ true,
                    /* dispatched */ true,
                    &audit,
                );
            }
            with_upstream_request_id(response.unwrap_or_else(ProxyError::into_anthropic_response))
        }
        Err(MessagesDispatchError { err, routing }) => {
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
            // #890 req-2: count the FAILED request on the rich request metrics
            // so a success rate is computable (denominator incl. failures).
            // AISIX-Cloud#1325: name the target the request died on. This
            // branch used to emit `Upstream::default()`, so a 502 from a
            // real provider landed on `provider="unknown"` while the same
            // key's successes landed on the real one.
            crate::request_metrics::record(
                &state,
                "/v1/messages",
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
            crate::usage_attr::note_failure_request(&snapshot, || {
                serde_json::to_string(body.value()).unwrap_or_default()
            });
            crate::usage_attr::note_client_error_body(&snapshot, || err.anthropic_body());
            // Per #655: emit one zero-token UsageEvent per FAILED attempt so
            // the dashboard's Logs tab surfaces each failed upstream try.
            emit_failed_attempts_anthropic(
                &state,
                &snapshot,
                &request_id,
                &api_key_id,
                "unknown",
                &model_name,
                "unknown",
                crate::request_metrics::Caller::new(&auth),
                &client,
                &applied_guardrails,
                &routing,
                // All-failed: the last failed attempt is the terminal
                // emission; the pre-dispatch branch below covers empty.
                /* terminal_last */
                !routing.attempts.is_empty(),
                guardrail_blocked,
                &audit,
            );
            // Pre-dispatch failure (model-not-found, auth, budget, guardrail
            // block before any upstream attempt) records no attempts — emit a
            // single terminal event carrying the failure class. When attempts
            // were recorded, each was already emitted above.
            if routing.attempts.is_empty() {
                emit_anthropic_usage_event(
                    &state,
                    &snapshot,
                    &crate::usage_attr::ResolvedPk::unresolved(),
                    // No attempt won, so no wire was spoken.
                    aisix_gateway::UPSTREAM_PROTOCOL_UNKNOWN,
                    &request_id,
                    &crate::attribution::unattempted_model_id(&model_name),
                    &api_key_id,
                    "unknown",
                    &model_name,
                    &model_name,
                    "unknown",
                    crate::request_metrics::Caller::new(&auth),
                    status,
                    elapsed,
                    AnthropicUsageMetrics::default(),
                    &client,
                    AttemptInfo {
                        kind: "initial".to_string(),
                        error_class: crate::attempt::error_class(&err).to_string(),
                        error_message: crate::attempt::gateway_error_message(&err),
                        ..Default::default()
                    },
                    guardrail_blocked,
                    applied_guardrails.clone(),
                    // Input masking may have fired before the failure.
                    redaction_counts.clone(),
                    monitor_hits.clone(),
                    None,
                    /* terminal */ true,
                    // Pre-dispatch failure: no upstream was contacted.
                    /* dispatched */
                    false,
                    &audit,
                );
            }
            // /v1/messages must return Anthropic-shape error envelope
            // `{type:"error", error:{type, message}}` so Claude SDKs
            // can parse it — closes #336. The DP-stable taxonomy
            // (`upstream_error`, `invalid_api_key`, …) is preserved
            // on the nested `error.type` per ai-gateway#327.
            with_upstream_request_id(err.into_anthropic_response())
        }
    }
}

/// `response` with the upstream's own `request-id`, which the Anthropic SDKs
/// read and Anthropic's support asks for.
fn with_upstream_request_id(mut response: Response) -> Response {
    if let Some(id) = crate::attribution::upstream_request_id_header() {
        response
            .headers_mut()
            .insert(HeaderName::from_static("request-id"), id);
    }
    response
}

/// Emit one zero-token `UsageEvent` per FAILED attempt of a `/v1/messages`
/// request (#655). The winner / pre-dispatch event is emitted separately.
/// No-op when there are no failed attempts. Each event shares `request_id`.
#[allow(clippy::too_many_arguments)]
fn emit_failed_attempts_anthropic(
    state: &ProxyState,
    snap: &aisix_core::AisixSnapshot,
    request_id: &str,
    api_key_id: &str,
    provider: &str,
    model: &str,
    upstream_model: &str,
    caller: crate::request_metrics::Caller<'_>,
    client: &ClientContext,
    applied_guardrails: &[AppliedGuardrail],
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
        let pk = crate::usage_attr::ResolvedPk::resolve(snap, &rec.provider_key_id)
            .for_attempt(&rec.target_model_id);
        emit_anthropic_usage_event(
            state,
            snap,
            &pk,
            // A failed attempt may not have got as far as choosing a
            // route, so the key's own wire is the best available answer.
            pk.labels().protocol(),
            request_id,
            // Each failed attempt records the TARGET it actually hit
            // (AISIX-Cloud#790), not the group it was resolved from.
            &rec.target_model_id,
            api_key_id,
            provider,
            model,
            model,
            upstream_model,
            caller,
            rec.status,
            Duration::from_millis(u64::from(rec.latency_ms)),
            AnthropicUsageMetrics::default(),
            client,
            AttemptInfo::from_record(rec),
            guardrail_blocked,
            applied_guardrails.to_vec(),
            // Failed attempts carry no per-request redaction detail; the
            // terminal (winner / pre-dispatch) event does.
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
async fn dispatch(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    body: &mut RequestBody,
    request_id: &str,
    started: Instant,
    client: &ClientContext,
    // Out-param: filled with the resolved chain's `{kind, hook}` set as soon as
    // the guardrail chain resolves, so `messages()` can attach it to telemetry
    // on both the success and error (input-block) paths. Empty for requests
    // rejected before resolution. The streaming paths capture the same set
    // directly from `resolved_chain` for their end-of-stream emit.
    applied_out: &mut Vec<AppliedGuardrail>,
    // Out-param: per-detector PII mask counts (#932), same lifecycle as
    // `applied_out`. Streaming output counts travel via the stream
    // builders' own end-of-stream emit instead.
    redactions_out: &mut crate::redact::RedactionCounts,
    // Out-param: monitor-mode guardrail observations (AISIX-Cloud#562),
    // same lifecycle as `redactions_out`.
    monitor_hits_out: &mut Vec<aisix_core::GuardrailMonitorHit>,
    // Out-param: the request's ENFORCE-mode audit handle, cloned off the
    // resolved chain at the same point `applied_out` is filled
    // (AISIX-Cloud#1330).
    audit_out: &mut crate::usage_attr::GuardrailAudit,
) -> Result<DispatchOutcome, MessagesDispatchError> {
    // Extract and resolve model.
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

    // #448 (#22): /v1/messages must run input guardrails like
    // /v1/chat/completions — previously prompts reached the upstream without
    // any content/DLP check. Translate the Anthropic-shaped body into the
    // internal ChatFormat and run the resolved input guardrail chain; a Block
    // short-circuits before dispatch. (Input Rewrite/Bypass on this endpoint
    // is not yet applied to the outgoing Anthropic body — only Block is
    // enforced here.)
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
    // Arc so the chain can be cloned into the streaming-response body
    // (which outlives this handler) for end-of-stream output guardrails.
    let resolved_chain = std::sync::Arc::new(state.resolve_output_guardrails(&guardrail_ctx));
    let headroom = crate::headroom::policy(&resolved_chain, client);
    // Surface the applied `{kind, hook}` set to the caller so the telemetry
    // event records which guardrails governed the request even when the input
    // check below blocks it (#379 / closes the anthropic gap in #519).
    *applied_out = resolved_chain.applied().to_vec();
    *audit_out = resolved_chain.audit_log();
    'input_screen: {
        if resolved_chain.is_empty() {
            break 'input_screen;
        }
        let body = body.value_mut();
        // Fail CLOSED when the body cannot be parsed into something
        // scannable. This used to be `if let Ok(chat) = ...`, so a shape
        // the gateway's Anthropic parser rejects skipped the guardrail
        // and was forwarded upstream anyway — the check was only as
        // complete as the parser, and the parser lags the provider by
        // construction. `/mcp` already takes this arm on an unscannable
        // body; this is the same rule on the LLM side.
        let chat = match aisix_provider_anthropic::parse_inbound_request_for_scan(body) {
            Ok(chat) => chat,
            // ...but only a guardrail that would have READ the request AND
            // refuses when it cannot evaluate can be the reason it is
            // refused. An output-hook-only chain is never offered this
            // body, and a `fail_open: true` row asked for the opposite
            // disposition; either way the body leaves exactly as it would
            // with no guardrail configured at all.
            Err(err)
                if !aisix_guardrails::Guardrail::refuses_unevaluable_input(
                    resolved_chain.as_ref(),
                ) =>
            {
                tracing::debug!(
                    guardrail_hook = "input",
                    model = %model_name,
                    error = %err,
                    "cannot scan /v1/messages body for guardrails; nothing \
                     attached both reads the request and fails closed",
                );
                // The request goes upstream unscreened, so it is a bypass
                // even though no member ran to report one — recorded under
                // the tag the fail-CLOSED direction refuses with, so one
                // unscannable body reads the same whichever way the chain
                // is configured.
                resolved_chain.record_unevaluable_input_bypass(crate::error::TAG_UNSCANNABLE_BODY);
                break 'input_screen;
            }
            Err(err) => {
                tracing::warn!(
                    guardrail_hook = "input",
                    model = %model_name,
                    error = %err,
                    "cannot scan /v1/messages body for guardrails; blocking",
                );
                crate::usage_attr::mask_unparsed_request(resolved_chain.as_ref(), body);
                return Err(crate::error::guardrail_block_error(
                    "request",
                    None,
                    Some(crate::error::TAG_UNSCANNABLE_BODY),
                )
                .into());
            }
        };
        // Signed `thinking` blocks are judged and never rewritten (#1104).
        let signed = crate::redact::anthropic_signed_reasoning_texts(body);
        let verdict = crate::redact::Screening {
            chain: resolved_chain.as_ref(),
            dir: crate::redact::Direction::Input,
            model: Some(model_name.as_str()),
            signed,
            unreleased: Vec::new(),
            joined: false,
            redactions: redactions_out,
            monitor_hits: monitor_hits_out,
        }
        .run(
            &mut (&mut *body, chat),
            |(body, chat), rewritten| crate::redact::anthropic_whole_text(body, chat, rewritten),
            |g, (body, _)| crate::redact::redact_anthropic_request(g, body),
        )
        .await
        .verdict;
        if let aisix_guardrails::GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } = verdict
        {
            // AISIX-Cloud#1013: mask before returning so the failure
            // content capture exports post-mask text (see chat.rs).
            if crate::usage_attr::content_cap(snapshot).is_some() {
                crate::redact::redact_anthropic_request(&resolved_chain.without_audit(), body);
            }
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "input",
                model = %model_name,
                reason = %reason,
                "guardrail blocked /v1/messages request",
            );
            return Err(crate::error::guardrail_block_error(
                "request",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            )
            .into());
        }
    }

    crate::usage_attr::note_failure_request(snapshot, || {
        serde_json::to_string(body.value()).unwrap_or_default()
    });
    if headroom.is_some() || model_entry.value.is_semantic() {
        // Compression edits what the gateway writes. A semantic router reads
        // the request and waits for a model of its own, without the client's
        // bytes, which would be another copy.
        body.value_mut();
    }

    let model_rl =
        crate::quota::ModelRateLimit::from_model(&model_name, &model_entry.id, &model_entry.value);
    let mut reservation = crate::quota::enforce(state, snapshot, auth, Some(&model_rl)).await?;

    // Resolve the attempt list. For a Model Group (routing model) this
    // walks `routing.targets` and health-filters them; for a direct
    // model it's just the model itself. Shared with /v1/chat/completions
    // so both endpoints dispatch Model Groups identically (#471).
    // A semantic router picks its target here (classifying the newest user
    // text), shared with /v1/chat/completions.
    let budget_gate = crate::budget::gate(state, snapshot)
        .with_credential_surface(crate::dispatch::CredentialSurface::Messages);
    let pin = (crate::context_pin::may_route(&model_entry.value) && body.found().gateway_state)
        .then(|| {
            crate::context_pin::messages(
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
        |blocks| crate::semantic::anthropic_prompt(body.value(), blocks),
        crate::routing::RoutingRequest {
            tags: &client.routing_tags,
            headers: Some(&client.headers),
            api_key_id: auth.entry.id.as_str(),
            source_ip: &client.source_ip,
            context_origin: pin.as_ref(),
            target_filter: Some(crate::routing::TargetFilter::Messages),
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
    // Routing target names only matter on the telemetry for a routed
    // request; a direct model leaves `attempt_model` empty (its `model_id`
    // already identifies it), matching chat.rs. The flag also arms the
    // per-target quota pass the request gate deferred a routing/semantic
    // parent's model-property policies to.
    let is_routing_request = crate::dispatch_plan::is_routing_request(&model_entry.value);
    let mut routing = RoutingTelemetry::for_request(&model_entry.value.display_name)
        .with_trace(client.trace.clone());

    // Walk targets, failing over to the next only on a retryable upstream
    // failure or a target unusable as configured. Any other error is
    // returned as-is. Streaming and non-streaming share this loop:
    // `dispatch_to_target` branches internally and, for streaming, only
    // returns Ok once the first chunk has arrived under `stream_timeout`
    // (#554) — so the 200 is committed to exactly one target and a slow
    // first chunk fails over like any other retryable error. Each attempt
    // (initial / same-target retry / fallover) becomes its own per-attempt
    // record (#655).
    let n = attempt_models.len();
    let mut last_err: Option<ProxyError> = None;
    let mut target_gate = crate::quota::TargetGate::new(
        plan.quota_parent(&model_entry),
        &model_name,
        crate::dispatch::CredentialSurface::Messages,
    );
    'targets: for (i, target) in attempt_models.iter().enumerate() {
        let pk_id = crate::dispatch::referenced_provider_key(snapshot, &target.model)
            .map(|e| e.id.clone())
            .unwrap_or_default();
        // How many times to re-hit the SAME target (with backoff) on a
        // retryable failure before failing over to the next target.
        // Honoured here exactly like chat.rs (#641), and resolved per target
        // so a direct model gets a budget too — it used to be pinned at zero
        // because the knob only existed on the group.
        let budget = crate::routing::effective_retries(
            &target.model,
            plan.group_retries(&model_entry.value),
            state.default_retries,
            i + 1 < n,
        );
        // Deadlines resolved target → group → deployment default, next to
        // the retry budget so the two knobs stay in lockstep.
        let timeouts = plan.timeouts(&target.model, &model_entry.value, state.default_timeouts);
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
            let attempt_started = Instant::now();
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
            match crate::headroom::scope(
                compression,
                dispatch_to_target(
                    state,
                    snapshot,
                    body,
                    target,
                    timeouts,
                    &model_name,
                    request_id,
                    started,
                    attempt_started,
                    &auth.entry.id,
                    &crate::request_metrics::Owned::from_auth(auth),
                    resolved_chain.clone(),
                    client,
                    AttemptInfo {
                        index: idx,
                        kind: kind.to_string(),
                        model: target_model.clone(),
                        ..Default::default()
                    },
                    &mut reservation,
                    &mut member_reservation,
                    redactions_out.clone(),
                    monitor_hits_out.clone(),
                ),
            )
            .await
            {
                Ok(mut outcome) => {
                    let latency_ms = crate::attribution::answered_attempt_ms(attempt_started);
                    // Feed the least_latency EWMA for this target. A stream
                    // whose first chunk was not awaited here feeds it itself.
                    if timeouts.stream_configured || !outcome.usage_handled_by_stream {
                        state.runtime_status.record_latency(&target.id, latency_ms);
                    }
                    let refusal = outcome.response.as_ref().err();
                    let (error_class, error_message) =
                        refusal.map(attempt_error_from_proxy).unwrap_or_default();
                    routing.record(
                        state,
                        AttemptRecord {
                            index: idx,
                            kind,
                            target_model,
                            target_model_id: target.id.clone(),
                            provider_key_id: outcome.provider_key_id.clone(),
                            status: refusal.map_or(200, |err| err.status().as_u16()),
                            success: true,
                            error_class,
                            error_message,
                            latency_ms,
                            dispatched: true,
                            request_error: false,
                        },
                    );
                    outcome.routing = routing;
                    // #911 [21]: TPM/TPD is enforced for /v1/messages like
                    // chat + embeddings. The non-streaming paths already
                    // committed before their output guardrail ran, and the
                    // streaming path `take()`-d the reservation into its
                    // end-of-stream guard (#688), so this is normally a no-op.
                    if !outcome.usage_handled_by_stream {
                        crate::quota::commit_answered_attempt(
                            &mut reservation,
                            &mut member_reservation,
                            messages_metrics_charge(&outcome.metrics),
                        )
                        .await;
                    }
                    if let (true, Ok(response)) =
                        (state.expose_debug_headers, &mut outcome.response)
                    {
                        crate::dispatch_plan::insert_debug_headers(
                            response.headers_mut(),
                            request_id,
                            is_routing_request.then_some(target.model.display_name.as_str()),
                            plan.semantic_route.as_deref(),
                        );
                    }
                    return Ok(outcome);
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
                    // stop entirely. Retryable → re-hit the same target until
                    // `retries` is exhausted, then fall over to the next target
                    // if there is one.
                    if !moves_on {
                        break 'targets;
                    }
                    if !retryable || attempt_idx == budget.attempts || !budget_covers {
                        if i + 1 >= n {
                            break 'targets;
                        }
                        break;
                    }
                }
            }
        }
    }
    if let Some(r) = reservation.as_mut() {
        target_gate.refund_unserved(r).await;
    }
    Err(MessagesDispatchError {
        err: last_err.unwrap_or(ProxyError::ProviderUnavailable),
        routing,
    })
}

/// Dispatch one concrete (non-routing) target Model. Branches on the wire
/// protocol the target's upstream speaks (`dispatch::speaks_anthropic`):
/// Anthropic-protocol upstreams go through the byte-for-byte passthrough,
/// everything else through the cross-provider translation.
#[allow(clippy::too_many_arguments)]
async fn dispatch_to_target(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    body: &mut RequestBody,
    target: &crate::routing::AttemptModel,
    // Deadlines resolved by the caller across target → group → deployment
    // default (`routing::effective_timeouts`); this fn only applies them.
    timeouts: crate::routing::TimeoutBudget,
    model_name: &str,
    request_id: &str,
    started: Instant,
    // When THIS attempt began. The streaming paths' end-of-stream
    // UsageEvent reports `attempt_started.elapsed()` so `latency_ms` stays
    // scoped to the attempt, matching the failed-attempt events and the
    // non-streaming winner (`usage.rs` #655 contract).
    attempt_started: Instant,
    api_key_id: &str,
    // The authenticated caller's metric identity, names included —
    // resolved once from the principal rather than looked up again.
    caller: &crate::request_metrics::Owned,
    resolved_chain: std::sync::Arc<aisix_guardrails::GuardrailChain>,
    client: &ClientContext,
    // Winning-attempt classification (#655) — used by the streaming paths
    // whose Drop guard owns the UsageEvent emit. Non-streaming paths emit
    // from the handler and ignore it.
    attempt: AttemptInfo,
    // #688: the streaming paths `take()` this to carry the concurrency hold +
    // post-stream token accounting into the end-of-stream guard. Left in place
    // on the non-streaming / error paths for the handler to commit or retry.
    reservation: &mut Option<aisix_ratelimit::MultiReservation>,
    // This target's own model-layer reservation (routing dispatch only,
    // AISIX-Cloud#1087). The streaming path folds it into `reservation`
    // before the take above so the end-of-stream guard covers the member's
    // limits; the non-streaming path leaves it for the handler to commit
    // alongside `reservation`.
    member_reservation: &mut Option<aisix_ratelimit::MultiReservation>,
    // Input-side PII mask counts (#932) — the streaming paths merge these
    // into their end-of-stream telemetry emit (the non-streaming emit
    // happens in `messages()`, which already holds them).
    input_redactions: crate::redact::RedactionCounts,
    // Input-side monitor hits (AISIX-Cloud#562), same lifecycle as
    // `input_redactions`.
    input_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
) -> Result<DispatchOutcome, ProxyError> {
    let model = &target.model;
    crate::dispatch::prepare_target_model(&state.hub, snapshot, model).await;
    // Anthropic-native clients prepend a billing-attribution line to the
    // system prompt that only Anthropic's own API consumes. It varies per
    // request in some deployments and sits at the very front of the
    // prompt, so forwarding it to any other upstream misses that
    // provider's prompt cache on every turn. Dropped here, once, so both
    // the passthrough and the cross-provider branch below are covered —
    // and after the handler's guardrail scan, which reads the caller's
    // body as it was sent. Anthropic's own API instead gets the history
    // without the unsigned thinking blocks this gateway rendered from
    // another upstream's reasoning: it rejects any signature that does not
    // verify. Per target, so a fail-over between the two kinds of upstream
    // sends each the history it accepts.
    //
    // Claude on Bedrock or Vertex AI is both: it is not Anthropic's API, and
    // it verifies thinking signatures exactly as Anthropic's API does.
    let platform = crate::dispatch::anthropic_platform_bridge(&state.hub, snapshot, model);
    let speaks_anthropic = platform.is_some() || crate::dispatch::speaks_anthropic(snapshot, model);
    let first_party = crate::dispatch::is_first_party_anthropic(snapshot, model);
    // None of the rewrites below has anything to do for these.
    let as_sent = body.unparsed().is_some_and(|sent| {
        let rewritten = if first_party {
            sent.found.refused_by_claude
        } else {
            sent.found.billing_line
        };
        platform.is_none()
            && !sent.found.gateway_state
            && !rewritten
            && request_body::forwards(snapshot, model, ApiSurface::Messages)
    });
    if !as_sent {
        // Without the client's bytes, which would be a third copy of the
        // request for as long as the upstream takes.
        body.value_mut();
    }
    let body = &*body;
    let replayed;
    let mut mapped_effort = aisix_core::MappedEffort::AsWritten;
    let body = if let Some(sent) = body.unparsed() {
        TargetBody::AsSent(sent)
    } else {
        // A natively forwarded history gets back the reasoning state its own
        // key sealed, and never an envelope; a translated one is unpacked by
        // the parse in `cross_provider_dispatch`.
        let body = body.value();
        replayed = if speaks_anthropic {
            crate::dispatch::replay_native_envelopes(
                state,
                snapshot,
                model,
                platform.is_some(),
                body,
            )
        } else {
            std::borrow::Cow::Borrowed(body)
        };
        let body = replayed.as_ref();
        let body = if first_party {
            aisix_provider_anthropic::claude_history(body)
        } else if platform.is_some() {
            match aisix_provider_anthropic::strip_billing_header_attribution(body) {
                std::borrow::Cow::Borrowed(b) => aisix_provider_anthropic::claude_history(b),
                std::borrow::Cow::Owned(b) => std::borrow::Cow::Owned(
                    aisix_provider_anthropic::claude_history(&b).into_owned(),
                ),
            }
        } else {
            aisix_provider_anthropic::strip_billing_header_attribution(body)
        };
        let mapped;
        (mapped, mapped_effort) = crate::effort_mapping::anthropic_request(body.as_ref(), model);
        // One owned-or-borrowed body for this target: a rewrite either step
        // made is the copy the passthrough edits in place, rather than a copy
        // of a copy held across the upstream wait.
        TargetBody::Written(match mapped {
            std::borrow::Cow::Owned(mapped) => std::borrow::Cow::Owned(mapped),
            std::borrow::Cow::Borrowed(_) => body,
        })
    };
    let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;

    let body = match body {
        TargetBody::Written(body) if !speaks_anthropic => {
            return Box::pin(cross_provider_dispatch(
                state,
                snapshot,
                &body,
                mapped_effort,
                model,
                &target.id,
                timeouts,
                &pk_entry.value,
                &pk_entry.id,
                model_name,
                request_id,
                started,
                attempt_started,
                api_key_id,
                caller,
                resolved_chain,
                client,
                attempt,
                reservation,
                member_reservation,
                input_redactions,
                input_monitor_hits,
            ))
            .await;
        }
        body => body,
    };

    anthropic_passthrough_dispatch(
        state,
        snapshot,
        body,
        platform,
        model,
        &target.id,
        timeouts,
        &pk_entry.value,
        &pk_entry.id,
        model_name,
        request_id,
        started,
        attempt_started,
        api_key_id,
        caller,
        resolved_chain,
        client,
        attempt,
        reservation,
        member_reservation,
        input_redactions,
        input_monitor_hits,
    )
    .await
}

/// The request that goes to one target.
enum TargetBody<'a> {
    /// The client's own bytes, but for the name of the model.
    AsSent(&'a Unparsed),
    /// The parsed request, with what this target needs changed.
    Written(std::borrow::Cow<'a, Value>),
}

/// Anthropic-protocol input -> Anthropic upstream: byte-for-byte
/// passthrough to `{api_base}/v1/messages`. Adds the `x-api-key` +
/// `anthropic-version` headers, rewrites the request `model` to the
/// upstream id, and relays the SSE response frame-by-frame, restamping the
/// caller-facing `model` on `message_start` (see [`crate::model_echo`]).
#[allow(clippy::too_many_arguments)]
async fn anthropic_passthrough_dispatch(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    body: TargetBody<'_>,
    // Set for Claude on a platform's own Messages routes
    // ([`crate::dispatch::anthropic_platform_bridge`]): the bridge sends the
    // body there and answers in the Anthropic wire, and everything after the
    // upstream answer is shared with Anthropic's own API.
    platform: Option<std::sync::Arc<dyn aisix_gateway::Bridge>>,
    model: &aisix_core::Model,
    model_id: &str,
    timeouts: crate::routing::TimeoutBudget,
    pk_value: &aisix_core::ProviderKey,
    pk_id: &str,
    model_name: &str,
    request_id: &str,
    started: Instant,
    // When THIS attempt began — see `dispatch_to_target`.
    attempt_started: Instant,
    api_key_id: &str,
    // The authenticated caller's metric identity, names included —
    // resolved once from the principal rather than looked up again.
    caller: &crate::request_metrics::Owned,
    resolved_chain: std::sync::Arc<aisix_guardrails::GuardrailChain>,
    client_ctx: &ClientContext,
    attempt: AttemptInfo,
    reservation: &mut Option<aisix_ratelimit::MultiReservation>,
    // This target's own model-layer reservation (AISIX-Cloud#1087); folded
    // into `reservation` before the streaming take so the end-of-stream
    // guard covers the member's limits.
    member_reservation: &mut Option<aisix_ratelimit::MultiReservation>,
    input_redactions: crate::redact::RedactionCounts,
    input_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
) -> Result<DispatchOutcome, ProxyError> {
    let upstream_model = crate::dispatch::require_upstream_model(model)?.to_string();
    let platform_is_some = platform.is_some();

    // The outbound body exists only as its wire bytes past this block: they
    // are what reqwest holds for the upstream wait, next to the caller's
    // body the handler keeps for fail-over, so an owned `Value` copy alive
    // across the await would be a third copy of the whole request. Later
    // readers (content capture, token estimation) work from the bytes; a
    // platform bridge writes its own, read back once it has answered.
    let (mut body_bytes, is_stream, platform_body) = 'body: {
        let body = match body {
            TargetBody::AsSent(sent) => {
                break 'body (sent.with_model(&upstream_model), sent.streams(), None)
            }
            TargetBody::Written(body) => body,
        };
        let only_model_renamed = match &body {
            std::borrow::Cow::Borrowed(body) if platform.is_none() => {
                crate::util::model_only_fields(body, pk_value, Some("messages"))
            }
            _ => None,
        };
        if let Some(fields) = only_model_renamed {
            let is_stream = fields
                .get("stream")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            (
                crate::util::outbound_json(&crate::util::ModelRenamed {
                    fields,
                    model: &upstream_model,
                })?,
                is_stream,
                None,
            )
        } else {
            let mut body = body.into_owned();

            // Rewrite the `model` field to the upstream value.
            if let Some(m) = body.get_mut("model") {
                *m = Value::String(upstream_model.clone());
            }
            // A Gemini thought signature riding in a tool id is for Gemini only.
            if let Some(messages) = body.get_mut("messages") {
                aisix_gateway::tool_calls::strip_thought_signatures_in_body(messages);
            }

            // Apply the PK's `request.*` override block to the outbound
            // body. Mirrors the OpenAI dispatch path's `prepare_outbound_body`
            // in `crates/aisix-provider-openai/src/bridge.rs:317-323`. The
            // OpenAI bridge applies the same primitives via the Hub dispatch,
            // but the Anthropic-passthrough path bypasses the Hub and builds
            // the request directly here — without this block the override
            // pipeline silently no-ops on `/v1/messages` (issue #302 §5
            // contract; tracked as ai-gateway#335 for the gap-as-shipped).
            if let Some(r) = pk_value.request.as_ref() {
                aisix_provider_openai::overrides::apply_request_body_overrides(&mut body, r);
            }
            // Check if the request wants streaming.
            let is_stream = body
                .get("stream")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            // A platform bridge adapts the body itself, so it takes the value.
            if platform.is_some() {
                (bytes::Bytes::new(), is_stream, Some(body))
            } else {
                (crate::util::outbound_json(&body)?, is_stream, None)
            }
        }
    };
    let upstream_streams = is_stream;

    let wire_protocol = match &platform {
        Some(bridge) => bridge.wire_protocol(),
        None => aisix_core::Adapter::Anthropic.wire_protocol(),
    };
    crate::attribution::note_egress_protocol(model_id, pk_id, wire_protocol);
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
    let answer = match &platform {
        None => {
            let api_key = crate::dispatch::require_api_key(pk_value, model)?;
            // Build the target URL. build_anthropic_url tolerates the rare case
            // where the customer mistakenly puts `/v1` in the Anthropic
            // api_base (the dashboard placeholder uses the OpenAI form, so
            // this is a copy-paste hazard).
            let url = aisix_gateway::url_cache::cached_endpoint_url(
                pk_id,
                "proxy/messages",
                // Every resolve_base_url_for input (#1017) via the shared constructor.
                &crate::dispatch::pk_surface_url_fingerprint(
                    pk_value,
                    aisix_core::ApiSurface::Messages,
                ),
                || {
                    let base = crate::dispatch::resolve_base_url_for(
                        pk_value,
                        aisix_core::ApiSurface::Messages,
                    )?;
                    Ok::<_, crate::error::ProxyError>(crate::dispatch::build_anthropic_url(
                        &base,
                        "/messages",
                    ))
                },
            )?;

            // Build the outbound HeaderMap explicitly so the PK's
            // `request.default_headers` / `request.forward_client_headers` can
            // inject operator-supplied and forwarded client headers via the
            // shared apply pipeline. The bridge-owned headers (x-api-key,
            // anthropic-version, content-type, x-aisix-request-id) are inserted
            // FIRST, which is what stops a `default_headers` entry clobbering
            // auth here (ai-gateway#337) — that merge is skip-if-present. Only a
            // header the operator explicitly forwards takes the credential slot.
            let mut headers = axum::http::HeaderMap::new();
            let api_key_hv = HeaderValue::from_str(api_key).map_err(|e| {
                ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
                    "api key contains invalid header chars: {e}"
                )))
            })?;
            headers.insert(HeaderName::from_static("x-api-key"), api_key_hv);
            headers.insert(
                HeaderName::from_static("anthropic-version"),
                HeaderValue::from_static(ANTHROPIC_VERSION),
            );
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
                &crate::dispatch::upstream_header_ctx(pk_value, pk_id, model, model_id, client_ctx),
                "x-api-key",
            );
            forward_client_anthropic_beta(&mut headers, client_ctx);

            let client = crate::http_client::client_for(pk_value.upstream_connection().as_ref());
            let mut req_builder = url
                .post_on(&client)
                .headers(headers)
                .body(body_bytes.clone());
            // #554: non-streaming gets the E2E request timeout via reqwest's
            // request-level timeout. Streaming must NOT use it (it would cap the
            // whole stream); the streaming branch below enforces the per-chunk
            // read timeout instead.
            if !is_stream {
                if let Some(d) = timeouts.request {
                    req_builder = req_builder.timeout(d);
                }
            }
            let outbound = aisix_gateway::headroom::prepare(
                req_builder,
                aisix_gateway::headroom::Wire::Messages,
                &upstream_model,
            )
            .await?;
            let upstream_resp =
                crate::stream_timeout::send_prepared(outbound, connect_deadline, send_started)
                    .await
                    .map_err(|be| {
                        crate::cooldown::note_failure(
                            &state.runtime_status,
                            model_id,
                            model.cooldown.as_ref(),
                            be,
                        )
                    })
                    .map_err(ProxyError::Bridge)?;

            let status = upstream_resp.status();

            if !status.is_success() {
                let err =
                    aisix_gateway::upstream_error_within(connect_deadline, upstream_resp, |resp| {
                        aisix_provider_anthropic::map_http_error(status, resp)
                    })
                    .await;
                // Apply the cross-request cooldown contract to the
                // Anthropic-passthrough path too — without this, a 401 / 429 /
                // 5xx via /v1/messages would never mark the direct model and
                // subsequent requests would keep hitting the same broken
                // upstream. See `crate::cooldown` for the shared decision.
                if let Some((ttl, reason)) =
                    crate::cooldown::decide_cooldown(&err, model.cooldown.as_ref())
                {
                    state.runtime_status.mark_cooldown(model_id, ttl, reason);
                }
                return Err(ProxyError::Bridge(err));
            }
            Upstream::Http(upstream_resp)
        }
        Some(bridge) => {
            let mut ctx = crate::dispatch::bridge_ctx(
                request_id,
                model_id,
                std::sync::Arc::new(model.clone()),
                pk_id,
                std::sync::Arc::new(pk_value.clone()),
                Some(client_ctx),
            );
            if let Some(d) = if upstream_streams {
                timeouts.stream
            } else {
                timeouts.request
            } {
                ctx = ctx.with_deadline(d);
            }
            // Media downloads are bounded by the end-to-end budget, not the
            // chunk gap a streaming deadline is.
            if upstream_streams {
                ctx = ctx.with_non_streaming_deadline(timeouts.request);
            }
            let native = bridge
                .anthropic_messages(platform_body.unwrap_or_default(), &ctx)
                .await
                .map_err(|be| {
                    crate::cooldown::note_failure(
                        &state.runtime_status,
                        model_id,
                        model.cooldown.as_ref(),
                        be,
                    )
                })
                .map_err(ProxyError::Bridge)?;
            body_bytes = ctx.sent_body.get().cloned().unwrap_or_default();
            Upstream::Native(native)
        }
    };

    // Update health trackers on success — both the display-name-keyed
    // observational signal AND the id-keyed runtime status that
    // routing filters consult.
    state.health.record_success(&model.display_name);
    state.runtime_status.mark_healthy(model_id);

    // The target model's own vendor id — same rule as the bridged path
    // and every other endpoint. The literal predates `apis`: it was
    // already wrong for `provider: "byo"` + `adapter: anthropic`, which
    // reports `byo` on /v1/chat/completions and reported `anthropic`
    // here, and a declared `messages` entry widens that to any vendor.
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
    let is_stream = match &answer {
        Upstream::Http(resp) => is_stream && crate::dispatch::upstream_body_is_sse(resp.headers()),
        Upstream::Native(native) => matches!(native, aisix_gateway::NativeMessages::Stream(_)),
    };

    if is_stream {
        // For SSE streaming: pass through the response body as a streaming
        // `text/event-stream` response.
        let (content_type, upstream_bytes, native_failure) = answer.into_sse();
        // #554: enforce the per-chunk read timeout on the forwarded bytes.
        // When a `stream_timeout` is configured, peek the first byte so a
        // slow/erroring first token fails over (the caller loops to the next
        // target) before the 200 is committed; without one, forward directly
        // (pre-#554 behavior). A mid-stream stall truncates the forwarded
        // stream — there is no in-band error frame for an opaque passthrough.
        let stream_budget = timeouts.stream;
        let read_timeout = crate::stream_timeout::ReadTimeoutSignal::default();
        let wrapped: std::pin::Pin<Box<dyn Stream<Item = reqwest::Result<Bytes>> + Send>> =
            Box::pin(crate::stream_timeout::with_read_timeout_bytes(
                upstream_bytes,
                stream_budget,
                read_timeout.clone(),
            ));
        let body_stream: std::pin::Pin<Box<dyn Stream<Item = reqwest::Result<Bytes>> + Send>> =
            if timeouts.stream_configured {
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
                    // Read timeout before the first byte, or an upstream that
                    // closed immediately: either way the caller fails over.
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
                    futures::stream::once(std::future::ready(Ok::<Bytes, reqwest::Error>(
                        first_bytes,
                    )))
                    .chain(wrapped),
                )
            } else {
                crate::stream_timeout::feed_first_chunk_latency(
                    wrapped,
                    &state.runtime_status,
                    model_id,
                    attempt_started,
                    |_| true,
                )
            };

        // Issue #245: parity with the OpenAI streaming fix (#225 /
        // #196). Pre-fix this path forwarded raw bytes and emitted a
        // UsageEvent with `prompt_tokens=0 completion_tokens=0` —
        // every streaming /v1/messages request billed as zero. Wrap
        // the byte stream in an Anthropic-shape SSE parser that
        // side-channels the upstream `usage` block (input_tokens from
        // `message_start`, running output_tokens from `message_delta`)
        // while forwarding bytes verbatim, then fires
        // `emit_anthropic_usage_event` from a Drop guard so the event
        // ships even on client-disconnect mid-stream (same
        // CompleteOnDrop pattern as chat.rs::build_sse_stream).
        let state_c = state.clone();
        let request_id_c = request_id.to_string();
        let model_id_c = model_id.to_string();
        let api_key_id_c = api_key_id.to_string();
        let provider_c = provider_label.clone();
        let model_name_c = model_name.to_string();
        let provider_key_id_c = pk_id.to_string();
        let upstream_model_c = upstream_model.clone();
        let (metric_model, metric_upstream_model) =
            crate::usage_attr::metric_model_label_pair(snapshot, model_name, &upstream_model_c);
        let metric_caller = caller.clone();
        let metric_model = metric_model.into_owned();
        let metric_upstream_model = metric_upstream_model.into_owned();
        // #492: log the same client IP/UA on streamed responses.
        let client_ctx_c = client_ctx.clone();
        // Winning-attempt classification (#655) for the stream-end emit.
        let attempt_c = attempt.clone();

        // Applied guardrail set (#379), owned for the move into the
        // end-of-stream telemetry closure.
        let applied_guardrails_c = resolved_chain.applied().to_vec();
        // Same line, same reason: the chain itself does not survive into the
        // Drop-guard emit, so the audit handle is cloned here and read at
        // stream end — where the output-hook mask has just been recorded
        // (AISIX-Cloud#1330 / #1024).
        let audit_c = resolved_chain.audit_log();
        let stream_guardrail = if resolved_chain.is_empty() {
            None
        } else {
            Some(resolved_chain.clone())
        };
        // Content capture: prompt up front; the response is already assembled
        // into `usage.response_text` by the frame parser and preserved (not
        // taken) when `content_cap` is set. Both gated.
        let content_cap = content_capture_cap(
            snapshot
                .observability_exporters
                .rows()
                .iter()
                .map(|e| &e.value),
        );
        let captured_prompt_c = crate::usage_attr::CapturedRequest::new(content_cap, || {
            crate::util::outbound_text(&body_bytes)
        });
        // #688: carry the rate-limit reservation into the end-of-stream guard.
        // The winning streaming attempt owns it now; the keys drive post-stream
        // TPM/TPD accounting and `into_stream_hold` keeps the concurrency slot(s)
        // until the stream ends (mirrors chat.rs). `take()` leaves the handler's
        // `reservation` as `None`, so it won't also `commit_tokens`.
        //
        // Fold this target's model-layer reservation in first (AISIX-Cloud#1087)
        // so the guard covers the member's limits too; `take()` leaves it `None`
        // for the same reason.
        if let Some(member) = member_reservation.take() {
            match reservation.as_mut() {
                Some(main) => main.merge(member),
                None => *reservation = Some(member),
            }
        }
        let post_stream_keys = reservation.as_ref().map(|r| r.keys()).unwrap_or_default();
        let tail = crate::stream_tail::StreamTail::new(
            &state.livez,
            (reservation.take().map(|r| r.into_stream_hold()), in_flight),
        );
        let tail_c = tail.clone();
        let limiter_c = std::sync::Arc::clone(&state.limiter);
        // Token-estimation fallback context (AISIX-Cloud#1074): the closure
        // runs at end-of-stream Drop, so it keeps the wire bytes (a shared
        // `Bytes`, no copy) and parses them only if the upstream never
        // reports usage.
        let estimator = crate::token_estimate::Estimator::new(
            &upstream_model,
            crate::headroom::final_prompt(|| {
                crate::token_estimate::PromptInput::AnthropicWire(body_bytes.clone())
            }),
        );
        let parsed_stream = build_anthropic_passthrough_stream(
            body_stream,
            read_timeout,
            native_failure,
            started,
            attempt_started,
            stream_guardrail,
            model_name.to_string(),
            content_cap,
            Some(estimator),
            ReasoningSealer::for_target(state, snapshot, model, platform_is_some, pk_id),
            tail,
            move |usage| {
                // Streaming responses that got this far are 200 — the
                // !status.is_success() guard above returned early on
                // upstream errors.
                //
                // #688: apply the terminal token cost to TPM/TPD and release the
                // concurrency hold now the stream has ended. `add_tokens_post_stream`
                // is the sync analog of the reservation's async `commit_tokens`
                // (this end-of-stream closure can't await); dropping the hold frees
                // the concurrency slot(s) held for the stream's full lifetime.
                let streamed_tokens = total_tokens_with_cache(
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    usage.cache_creation_tokens,
                    usage.cache_read_tokens,
                );
                let charge =
                    aisix_ratelimit::TokenCharge::new(streamed_tokens, usage.usage_estimated);
                for key in &post_stream_keys {
                    limiter_c.add_tokens_post_stream(key, charge);
                }
                // least_busy: stream over — this target is no longer
                // in-flight.
                tail_c.release();
                if let Some(failure) = &usage.failure {
                    failure.count_against(&state_c, &model_id_c, attempt_started);
                }

                let metrics = AnthropicUsageMetrics {
                    prompt_tokens: usage.prompt_tokens,
                    completion_tokens: usage.completion_tokens,
                    usage_reported: Default::default(),
                    estimated_counts: usage.estimated_counts,
                    // Anthropic upstream: the cache hit arrives as
                    // `cache_read_input_tokens`, never the OpenAI-shape subset.
                    cached_prompt_tokens: 0,
                    cache_write_tokens: None,
                    modality: Default::default(),
                    cache_creation_ttl: usage.cache_creation_ttl,
                    cache_creation_tokens: usage.cache_creation_tokens,
                    cache_read_tokens: usage.cache_read_tokens,
                    reasoning_tokens: usage.reasoning_tokens,
                    upstream_total_tokens: 0,
                    reasoning_folded_into_completion: 0,
                    usage_estimated: usage.usage_estimated,
                    provider_request_id: usage.provider_request_id,
                    provider_model_version: usage.provider_model_version,
                    service_tier: usage.service_tier,
                    finish_reason: usage.finish_reason,
                    upstream_ttft_ms: usage.upstream_ttft_ms,
                    downstream_latency_ms: usage.downstream_latency_ms,
                };
                let attempt_elapsed = crate::attribution::stream_elapsed(attempt_started);
                let terminal_status = crate::attempt::guarded_stream_status(
                    usage.guardrail_blocked,
                    usage.reached_end,
                    usage.failure.as_ref(),
                );
                let snap_c = state_c.snapshot.load();
                let pk_c = crate::usage_attr::ResolvedPk::resolve(&snap_c, &provider_key_id_c)
                    .for_attempt(&model_id_c);
                // A stream can outlive several config generations, so the
                // end-of-stream emit reads a FRESH snapshot rather than the
                // one the request started on (#941).
                emit_anthropic_usage_event(
                    &state_c,
                    &snap_c,
                    &pk_c,
                    wire_protocol,
                    &request_id_c,
                    &model_id_c,
                    &api_key_id_c,
                    &provider_c,
                    &model_name_c,
                    &metric_model,
                    &metric_upstream_model,
                    metric_caller.as_caller(),
                    // A stream the consumer abandoned mid-flight is reported
                    // as 499, matching LiteLLM. The upstream work still
                    // happened, so the event is emitted either way — only
                    // its outcome differs.
                    //
                    // A guardrail refusal is a 422, not an abandonment,
                    // whatever `reached_end` says: the hold-back-overflow
                    // arm returns mid-stream, so the flag is the only thing
                    // that tells "the gateway ended this" from "the caller
                    // went away".
                    //
                    // An upstream failure after the headers — a transport
                    // error, a read timeout, an in-band `error` event — is
                    // recorded as that failure's status and error.
                    terminal_status,
                    // Attempt-scoped: any failed attempt before this one
                    // emitted its own event.
                    attempt_elapsed,
                    metrics,
                    &client_ctx_c,
                    anthropic_stream_attempt(
                        &attempt_c,
                        usage.guardrail_blocked,
                        usage.refusal.as_ref(),
                        usage.failure.as_ref(),
                    ),
                    usage.guardrail_blocked,
                    applied_guardrails_c.clone(),
                    // #932: input-side mask counts captured before dispatch,
                    // merged with the hold-back release's output-side counts.
                    {
                        let mut merged = input_redactions.clone();
                        crate::redact::merge_counts(&mut merged, usage.redacted_entity_counts);
                        merged
                    },
                    {
                        let mut merged = input_monitor_hits.clone();
                        merged.extend(usage.monitor_hits);
                        merged
                    },
                    // Prompt captured up front; response assembled by the frame
                    // parser into `usage.response_text`. Both gated on the cap.
                    captured_prompt_c.map(|request| request.answered(&usage.response_text)),
                    // Drop-guard emit at stream end = the request's end.
                    /* terminal */
                    true,
                    /* dispatched */ true,
                    &audit_c,
                );
            },
        );

        let mut response = axum::response::Response::new(axum::body::Body::from_stream(
            crate::sse_keepalive::with_heartbeat(parsed_stream, crate::sse_keepalive::interval()),
        ));

        // Copy content-type from upstream (should be text/event-stream).
        response
            .headers_mut()
            .insert(axum::http::header::CONTENT_TYPE, content_type);
        // Set cache-control to no-cache for SSE.
        response.headers_mut().insert(
            axum::http::header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache"),
        );
        // Expose the request-id header.
        if let Ok(hv) = HeaderValue::from_str(request_id) {
            response
                .headers_mut()
                .insert(HeaderName::from_static("x-aisix-request-id"), hv);
        }

        // `usage_handled_by_stream: true` — the Drop guard inside
        // `build_anthropic_passthrough_stream` owns the UsageEvent
        // emission, so the top-level handler must NOT double-emit.
        // `metrics` here is unused on this path (the stream computes
        // the real counts at end-of-stream).
        Ok(DispatchOutcome {
            response: Ok(response),
            provider_label,
            upstream_protocol: wire_protocol,
            provider_key_id: pk_id.to_string(),
            upstream_model: upstream_model.clone(),
            metrics: AnthropicUsageMetrics::default(),
            usage_handled_by_stream: true,
            routing: RoutingTelemetry::default(),
            // Streaming content capture lands in C3b.
            captured_content: None,
            // Streaming: the end-of-stream closure owns the counts.
            output_redactions: crate::redact::RedactionCounts::new(),
            output_monitor_hits: Vec::new(),
        })
    } else {
        // Non-streaming: deserialise and re-serialise as JSON. Decode
        // failures cool down the target — a body the bridge can't
        // parse is a real upstream problem worth taking out of
        // rotation, not a caller bug.
        let mut json_body: Value = answer
            .into_json(buffered_body_deadline, send_started)
            .await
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

        let mut metrics = anthropic_metrics_from_response_json(&json_body);
        // Token-estimation fallback (AISIX-Cloud#1074): an
        // Anthropic-compatible relay may omit `usage` entirely — fill
        // the missing counters locally before the emit below, and tell
        // the client the same counts.
        fill_missing_anthropic_metrics(
            &mut metrics,
            &upstream_model,
            || {
                crate::token_estimate::PromptInput::Anthropic(crate::util::outbound_value(
                    &body_bytes,
                ))
            },
            || anthropic_estimation_output_text(&json_body),
            || {
                crate::token_estimate::RateCommit::new(
                    &state.limiter,
                    [reservation.as_ref(), member_reservation.as_ref()],
                    messages_committed_tokens,
                )
            },
            Some(attempt_started),
        )
        .await;
        if metrics.usage_estimated {
            estimated_usage_into_anthropic_body(&mut json_body, &metrics);
        }
        crate::quota::commit_answered_attempt(
            reservation,
            member_reservation,
            messages_metrics_charge(&metrics),
        )
        .await;

        // #448 (#22): run output guardrails on the passthrough response.
        // The body is forwarded verbatim, so extract its text (content
        // blocks, tool_use names and input) into a synthetic ChatResponse
        // for inspection before returning it.
        let mut output_redactions = crate::redact::RedactionCounts::new();
        let mut output_monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
        if !resolved_chain.is_empty() && json_body.get("content").is_some_and(Value::is_array) {
            let verdict = crate::redact::screen_response(
                resolved_chain.as_ref(),
                &mut json_body,
                &mut output_redactions,
                &mut output_monitor_hits,
                |body, _| {
                    crate::redact::WholeText::Response(std::borrow::Cow::Owned(
                        crate::guardrail_stream::synth_chat_response(
                            model_name,
                            anthropic_response_scan_text(body),
                        ),
                    ))
                },
                crate::redact::redact_anthropic_response,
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
                    model = %model_name,
                    reason = %reason,
                    "guardrail blocked /v1/messages passthrough response",
                );
                let block = crate::error::guardrail_block_error(
                    "response",
                    guardrail_name.as_deref(),
                    unavailable.as_deref(),
                );
                return Ok(DispatchOutcome {
                    response: Err(block),
                    provider_label,
                    upstream_protocol: wire_protocol,
                    provider_key_id: pk_id.to_string(),
                    upstream_model,
                    metrics,
                    usage_handled_by_stream: false,
                    routing: RoutingTelemetry::default(),
                    // The prompt alone: the refused answer stays out of
                    // the exported record.
                    captured_content: crate::usage_attr::content_cap(snapshot).map(|cap| {
                        CapturedContent::new(
                            &crate::util::outbound_text(&body_bytes),
                            "",
                            cap as usize,
                        )
                    }),
                    output_redactions,
                    output_monitor_hits,
                });
            }
        }

        // Restore the gateway-facing model name so callers see what they asked
        // for. Unconditional: the upstream is free to answer with an id other
        // than the one it was asked for (a dated snapshot, a server-side
        // remap), and the caller still addressed the alias.
        crate::model_echo::restamp_body(&mut json_body, model_name);
        if let Some(sealer) =
            ReasoningSealer::for_target(state, snapshot, model, platform_is_some, pk_id)
        {
            aisix_provider_anthropic::seal_reasoning_blocks(
                &mut json_body,
                &sealer.key,
                &sealer.provider_key,
            );
        }

        // Capture the prompt (the outbound request body) + assembled assistant
        // text for content-capturing exporters (gated). Built here, before
        // `json_body` is rendered into the response; threaded to `fan_out` via
        // `DispatchOutcome`, never to the CP sink.
        let captured_content = content_capture_cap(
            state
                .snapshot
                .load()
                .observability_exporters
                .rows()
                .iter()
                .map(|e| &e.value),
        )
        .map(|cap| {
            CapturedContent::new(
                &crate::util::outbound_text(&body_bytes),
                &anthropic_response_text(&json_body),
                cap as usize,
            )
            .with_output(Some(aisix_obs::OutputCollector::from_body(
                aisix_obs::OutputWire::AnthropicMessages,
                cap as usize,
                &json_body,
            )))
        });

        crate::headroom::add_wire_usage(aisix_gateway::headroom::Wire::Messages, &mut json_body);
        Ok(DispatchOutcome {
            response: Ok(Json(json_body).into_response()),
            provider_label,
            upstream_protocol: wire_protocol,
            provider_key_id: pk_id.to_string(),
            upstream_model,
            metrics,
            usage_handled_by_stream: false,
            routing: RoutingTelemetry::default(),
            captured_content,
            output_redactions,
            output_monitor_hits,
        })
    }
}

/// The caller's `anthropic-beta` reaches an Anthropic-wire upstream as sent:
/// it is part of the Messages contract, naming the beta features the body
/// relies on. A value the operator configured on the ProviderKey
/// (`default_headers`, `forward_client_headers`) was applied first and
/// stands. `anthropic-version` is not forwarded; the gateway speaks one
/// version of the wire.
pub(crate) fn forward_client_anthropic_beta(
    headers: &mut axum::http::HeaderMap,
    client: &ClientContext,
) {
    const ANTHROPIC_BETA: &str = "anthropic-beta";
    if headers.contains_key(ANTHROPIC_BETA) {
        return;
    }
    for value in client.headers.get_all(ANTHROPIC_BETA) {
        headers.append(HeaderName::from_static(ANTHROPIC_BETA), value.clone());
    }
}

/// What the upstream of an Anthropic-wire `/v1/messages` passthrough
/// answered: Anthropic's own API (or any endpoint speaking its wire) over
/// HTTP, or a platform bridge's native answer.
enum Upstream {
    Http(reqwest::Response),
    Native(aisix_gateway::NativeMessages),
}

type AnthropicSseStream = futures::stream::BoxStream<'static, reqwest::Result<Bytes>>;
const MESSAGE_STOP_FRAME: &[u8] = b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

type NativeFailure = Arc<OnceLock<aisix_gateway::BridgeError>>;

impl Upstream {
    /// The SSE body and the content type to answer it under. A platform
    /// stream's transport failure becomes an Anthropic `error` frame — the
    /// stream it interrupts is already committed.
    fn into_sse(self) -> (HeaderValue, AnthropicSseStream, Option<NativeFailure>) {
        let sse = HeaderValue::from_static("text/event-stream");
        match self {
            Self::Http(resp) => {
                let ct = resp
                    .headers()
                    .get(axum::http::header::CONTENT_TYPE)
                    .and_then(|v| HeaderValue::from_bytes(v.as_bytes()).ok())
                    .unwrap_or(sse);
                (ct, Box::pin(aisix_gateway::upstream_sse_stream(resp)), None)
            }
            Self::Native(aisix_gateway::NativeMessages::Stream(frames)) => {
                let failure = Arc::new(OnceLock::new());
                let native_failure = Arc::clone(&failure);
                let frames = async_stream::stream! {
                    futures::pin_mut!(frames);
                    while let Some(item) = frames.next().await {
                        match item {
                            Ok(bytes) => yield Ok(bytes),
                            Err(e) => {
                                let message = match &e {
                                    aisix_gateway::BridgeError::Transport(_) => "upstream stream failed".to_owned(),
                                    other => other.stream_frame_message(),
                                };
                                let _ = native_failure.set(e);
                                yield Ok(aisix_provider_anthropic::platform::error_frame(
                                    "api_error",
                                    &message,
                                ));
                                break;
                            }
                        }
                    }
                };
                (sse, Box::pin(frames), Some(failure))
            }
            Self::Native(aisix_gateway::NativeMessages::Json(_)) => {
                unreachable!("a JSON answer takes the buffered branch")
            }
        }
    }

    async fn into_json(
        self,
        deadline: Option<std::time::Duration>,
        started: Instant,
    ) -> Result<Value, aisix_gateway::BridgeError> {
        match self {
            Self::Http(resp) => {
                let body = crate::dispatch::json_body_within(resp, deadline, started).await?;
                match aisix_provider_anthropic::wire::body_in_band_error(&body) {
                    Some(err) => Err(err),
                    None => Ok(body),
                }
            }
            Self::Native(aisix_gateway::NativeMessages::Json(v)) => Ok(v),
            Self::Native(aisix_gateway::NativeMessages::Stream(_)) => {
                unreachable!("a stream takes the SSE branch")
            }
        }
    }
}

/// Token-estimation fallback for a non-streaming `/v1/messages` response
/// (AISIX-Cloud#1074): fill token counters the upstream never reported
/// and mark the metrics estimated. `output_text` is built lazily — only
/// when estimation actually runs.
async fn fill_missing_anthropic_metrics(
    metrics: &mut AnthropicUsageMetrics,
    upstream_model: &str,
    prompt: impl FnOnce() -> crate::token_estimate::PromptInput,
    output_text: impl FnOnce() -> String,
    rate: impl FnOnce() -> Option<crate::token_estimate::RateCommit>,
    attempt_started: Option<Instant>,
) {
    let reported = metrics.usage_reported;
    if reported.prompt_tokens(metrics.prompt_tokens).is_some()
        && reported
            .completion_tokens(metrics.completion_tokens)
            .is_some()
    {
        return;
    }
    let est = crate::token_estimate::Estimator::new(
        upstream_model,
        crate::headroom::final_prompt(prompt),
    );
    let filled = Box::pin(crate::token_estimate::fill_missing_recorded(
        est,
        metrics.usage_stats(),
        Some(output_text()),
        rate,
        attempt_started,
    ))
    .await;
    if filled.estimated {
        metrics.prompt_tokens = filled.prompt_tokens;
        metrics.completion_tokens = filled.completion_tokens;
        metrics.usage_estimated = true;
        metrics.estimated_counts = filled.counts;
    }
}

/// Write the estimate into the `usage` of a Messages body the client reads,
/// so it reports the counts its usage record carries: a count the upstream
/// reported stands, one it left out is filled. Anthropic usage has no total.
fn estimated_usage_into_anthropic_body(body: &mut Value, metrics: &AnthropicUsageMetrics) {
    let Some(body) = body.as_object_mut() else {
        return;
    };
    let usage = body
        .entry("usage")
        .or_insert_with(|| Value::Object(Default::default()));
    if !usage.is_object() {
        *usage = Value::Object(Default::default());
    }
    let Some(usage) = usage.as_object_mut() else {
        return;
    };
    if metrics.estimated_counts.prompt {
        usage.insert("input_tokens".into(), metrics.prompt_tokens.into());
    }
    if metrics.estimated_counts.completion {
        usage.insert("output_tokens".into(), metrics.completion_tokens.into());
    }
}

/// Generated output text for the token-estimation fallback: text blocks
/// plus `tool_use` name/input and `thinking` — the response-side analog
/// of the streaming accumulation. (`anthropic_response_text` below stays
/// text-only: it feeds content capture, whose shape is an established
/// contract.)
pub(crate) fn anthropic_estimation_output_text(body: &Value) -> String {
    let Some(blocks) = body.get("content").and_then(Value::as_array) else {
        return String::new();
    };
    let mut out = String::new();
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = block.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                }
            }
            Some("thinking") => {
                if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                    out.push_str(t);
                }
            }
            Some("tool_use") => {
                if let Some(n) = block.get("name").and_then(Value::as_str) {
                    out.push_str(n);
                }
                if let Some(input) = block.get("input") {
                    if !input.is_null() {
                        out.push_str(&input.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Extend the live-forward frame copy with `frames`, dropping the copy once
/// it would outgrow the end-of-stream scan bound.
pub(crate) fn keep_live_copy(copy: &mut Option<Vec<u8>>, frames: &[u8]) {
    if let Some(c) = copy.as_mut() {
        if c.len() + frames.len() <= aisix_guardrails::DEFAULT_STREAM_OUTPUT_BUFFER_BYTES {
            c.extend_from_slice(frames);
            return;
        }
    }
    *copy = None;
}

/// Whether a streamed `/v1/messages` relay holds the response back for the
/// output chain, as `(max_buffer_bytes, on_exceeded_fail_open)`; `None`
/// relays live.
///
/// A block- or mask-capable output chain holds, `Window` as well as
/// `BufferFull`: a verdict reached after the content went out cannot take it
/// back. A `Window` chain releases window by window as each scans clean, a
/// `BufferFull` one at the end. A monitor-only chain (`EndOfStreamCheck`)
/// relays live and is scanned once at end-of-stream.
fn anthropic_stream_hold_policy(
    chain: Option<&aisix_guardrails::GuardrailChain>,
) -> Option<(usize, bool)> {
    aisix_guardrails::Guardrail::stream_output_policy(chain?).hold_cap()
}

/// Concatenate the text from an Anthropic response's `content` blocks — the
/// assistant's assembled output text, for content-capturing exporters.
fn anthropic_response_text(body: &Value) -> String {
    body.get("content")
        .and_then(Value::as_array)
        .map(|blocks| {
            blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default()
}

/// Pull `usage.input_tokens` / `output_tokens` / `cache_creation_input_tokens`
/// / `cache_read_input_tokens`, plus `id`, `model`, `stop_reason` from
/// an Anthropic non-streaming response body. Best-effort: missing
/// fields land as zero / empty string.
fn anthropic_metrics_from_response_json(body: &Value) -> AnthropicUsageMetrics {
    let usage = body
        .get("usage")
        .map(aisix_gateway::chat::anthropic_usage_with_iterations);
    let usage = usage.as_deref();
    let count = |key: &str| {
        usage
            .and_then(|u| u.get(key))
            .and_then(Value::as_u64)
            .map(|n| n as u32)
    };
    let (prompt_tokens, completion_tokens) = (count("input_tokens"), count("output_tokens"));
    AnthropicUsageMetrics {
        usage_estimated: false,
        // Anthropic upstream: see the streaming sibling — no OpenAI-shape subset.
        cached_prompt_tokens: 0,
        cache_write_tokens: None,
        modality: Default::default(),
        cache_creation_ttl: aisix_gateway::CacheCreationTtl::from_anthropic(
            usage.and_then(|u| u.get("cache_creation")),
        ),
        reasoning_tokens: aisix_gateway::chat::anthropic_thinking_tokens(
            usage.and_then(|u| u.get("output_tokens_details")),
        ),
        upstream_total_tokens: 0,
        reasoning_folded_into_completion: 0,
        prompt_tokens: prompt_tokens.unwrap_or(0),
        completion_tokens: completion_tokens.unwrap_or(0),
        usage_reported: aisix_gateway::ReportedCounts {
            prompt: prompt_tokens.is_some(),
            completion: completion_tokens.is_some(),
        },
        estimated_counts: Default::default(),
        cache_creation_tokens: usage
            .and_then(|u| u.get("cache_creation_input_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
        cache_read_tokens: usage
            .and_then(|u| u.get("cache_read_input_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
        provider_request_id: crate::usage_attr::provider_response_id(body),
        service_tier: usage.and_then(aisix_gateway::chat::anthropic_usage_service_tier),
        provider_model_version: body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        finish_reason: body
            .get("stop_reason")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        upstream_ttft_ms: 0,
        // Non-streaming: stamped by the handler, which holds the request clock.
        downstream_latency_ms: 0,
    }
}

/// This endpoint's record of a buffered answer a passthrough route relays.
/// `call` is `None` where a missing count must stay missing.
pub(crate) async fn read_relayed_answer(
    answer: &Value,
    call: Option<crate::token_estimate::RelayedCall<'_>>,
) -> crate::token_estimate::AnswerRecord {
    let mut metrics = anthropic_metrics_from_response_json(answer);
    if let Some(call) = call {
        fill_missing_anthropic_metrics(
            &mut metrics,
            call.model,
            || crate::token_estimate::PromptInput::AnthropicWire(call.request.clone()),
            || anthropic_estimation_output_text(answer),
            || call.rate(messages_committed_tokens),
            Some(call.attempt_started),
        )
        .await;
    }
    let usage = metrics.usage_stats();
    crate::token_estimate::AnswerRecord {
        charged_tokens: messages_committed_tokens(&usage),
        usage,
        usage_estimated: metrics.usage_estimated,
        estimated_counts: metrics.estimated_counts,
        provider_request_id: metrics.provider_request_id,
        provider_model_version: metrics.provider_model_version,
        finish_reason: metrics.finish_reason,
        service_tier: metrics.service_tier,
    }
}

/// The chat request an Anthropic Messages body becomes for a target that is
/// not served on the Anthropic wire. `/v1/messages` sends it and
/// `/v1/messages/count_tokens` counts it.
pub(crate) fn inbound_chat(
    body: &Value,
    mapped_effort: aisix_core::MappedEffort,
    markers: aisix_provider_anthropic::wire::CacheMarkers,
    // Reasoning state a turn carries back in an envelope goes to this
    // attempt only as far as its provider key can read it.
    replay: aisix_provider_anthropic::EnvelopeReplay<'_>,
    model_name: &str,
) -> Result<aisix_gateway::ChatFormat, ProxyError> {
    let mut chat = aisix_provider_anthropic::parse_inbound_request_replaying(body, markers, replay)
        .map_err(|e| ProxyError::InvalidRequest(format!("invalid Anthropic body: {e}")))?;
    // Force the bridge dispatch to use the operator's display name
    // (`model_name`) so the bridge can re-resolve the upstream id
    // through `ctx.model.upstream_model()` exactly like chat.rs does.
    chat.model = model_name.to_string();

    // Rewrite Anthropic-shaped extras into the OpenAI chat shape the
    // non-Anthropic bridges expect: tools/tool_choice (#236),
    // stop_sequences/metadata/thinking are translated; Anthropic-only
    // fields (context_management, top_k, mcp_servers, …) are dropped —
    // flattened onto an OpenAI-compatible upstream they 400 as unknown
    // parameters (AISIX-Cloud#953).
    chat.gateway_strict_schema =
        aisix_provider_anthropic::wire::translate_extras_to_openai_shape_with(
            &mut chat.extra,
            mapped_effort,
            markers,
        );
    // An effort mapping that removed the request's effort removes the
    // budget it would otherwise have carried too.
    if mapped_effort == aisix_core::MappedEffort::Removed {
        chat.thinking_budget_tokens = None;
    }
    Ok(chat)
}

/// Anthropic-protocol input → non-Anthropic upstream output.
///
/// Symmetric to `chat.rs::dispatch` but with Anthropic wire shapes on
/// both ends of the gateway:
///
/// 1. parse_inbound_request(body) → ChatFormat (gateway-internal)
/// 2. hub.get(model.provider) → Bridge for the configured upstream
/// 3. For non-streaming: bridge.chat → ChatResponse →
///    chat_response_into_anthropic_json
/// 4. For streaming: bridge.chat_stream → AnthropicSseEncoder pumps
///    each ChatChunk through the message_start / content_block_* /
///    message_* state machine and writes SSE bytes
#[allow(clippy::too_many_arguments)]
async fn cross_provider_dispatch(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    body: &Value,
    // What the target's `effort_mapping` did to this request's
    // `output_config.effort`, so a removal is not undone by deriving an
    // upstream effort from the `thinking` block beside it.
    mapped_effort: aisix_core::MappedEffort,
    model: &aisix_core::Model,
    model_id: &str,
    timeouts: crate::routing::TimeoutBudget,
    provider_key: &aisix_core::ProviderKey,
    provider_key_id: &str,
    model_name: &str,
    request_id: &str,
    started: Instant,
    // When THIS attempt began — see `dispatch_to_target`.
    attempt_started: Instant,
    api_key_id: &str,
    // The authenticated caller's metric identity, names included —
    // resolved once from the principal rather than looked up again.
    caller: &crate::request_metrics::Owned,
    resolved_chain: std::sync::Arc<aisix_guardrails::GuardrailChain>,
    client: &ClientContext,
    attempt: AttemptInfo,
    reservation: &mut Option<aisix_ratelimit::MultiReservation>,
    // This target's own model-layer reservation (AISIX-Cloud#1087); folded
    // into `reservation` before the streaming take so the end-of-stream
    // guard covers the member's limits.
    member_reservation: &mut Option<aisix_ratelimit::MultiReservation>,
    input_redactions: crate::redact::RedactionCounts,
    input_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
) -> Result<DispatchOutcome, ProxyError> {
    use aisix_gateway::Bridge;
    use aisix_provider_anthropic::{
        chat_response_into_anthropic_json_with, messages_turn_envelope, wire::CacheMarkers,
        AnthropicSseEncoder, EnvelopeReplay,
    };
    use std::sync::Arc;

    let provider = model
        .provider
        .as_deref()
        .ok_or_else(|| {
            ProxyError::InvalidRequest(format!("model `{model_name}` has no provider prefix"))
        })?
        .to_string();
    let bridge: Arc<dyn Bridge> = crate::dispatch::resolve_chat_bridge(&state.hub, provider_key)
        .ok_or(ProxyError::ProviderUnavailable)?;

    let is_stream = body.get("stream").and_then(Value::as_bool) == Some(true);

    // #554: bound the upstream connect with the appropriate deadline —
    // the streaming read budget for stream calls, the E2E request timeout
    // otherwise. The streaming path additionally enforces the per-chunk
    // read timeout below.
    let mut ctx = crate::dispatch::bridge_ctx(
        request_id,
        model_id,
        Arc::new({
            // `auto_prompt_caching` covers chat completions and responses
            // requests. A `/v1/messages` caller writes its own markers, and
            // on the Anthropic API — where this route is forwarded as it is
            // — nothing is injected either; a translated rail must not
            // differ from it.
            let mut model = model.clone();
            model.auto_prompt_caching = None;
            model
        }),
        provider_key_id,
        Arc::new(provider_key.clone()),
        Some(client),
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

    // Parse the Anthropic-shape body into the gateway's normalised
    // ChatFormat. Errors here are 400 — the request is malformed
    // before it even hits the bridge. The caller's prompt-cache markers
    // survive only to an upstream that reads them (Claude or Nova behind a
    // platform adapter); anywhere else the chat form is what it always was.
    let markers = if bridge.reads_cache_markers(&ctx) {
        CacheMarkers::Keep
    } else {
        CacheMarkers::Drop
    };
    let envelope_key = crate::job_ids::envelope_key(state, snapshot);
    let state_provider_key = provider_key_id.to_owned();
    let chat = inbound_chat(
        body,
        mapped_effort,
        markers,
        EnvelopeReplay {
            key: envelope_key.as_ref(),
            provider_key: &state_provider_key,
        },
        model_name,
    )?;
    let provider_label = provider.to_ascii_lowercase();
    let provider_key_id = model.provider_key_id.as_deref().unwrap_or("unknown");
    let upstream_model = model.upstream_model().unwrap_or("unknown").to_string();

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
        // #554: when a streaming budget is configured (`stream_timeout`,
        // falling back to `timeout`), peek the first chunk so a slow/erroring
        // first token fails over (the caller loops to the next target) before
        // the 200 is committed. Without one, commit the stream directly
        // (pre-#554 behavior; a first-chunk error then surfaces in-band). The
        // wrapper keeps enforcing the read timeout on the remaining chunks
        // either way (no-op when unset).
        let stream_budget = timeouts.stream;
        let upstream = crate::stream_timeout::with_read_timeout(upstream, stream_budget);
        let upstream: aisix_gateway::ChatChunkStream = if timeouts.stream_configured {
            let mut upstream = upstream;
            let first_chunk = match upstream.next().await {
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
            // Re-prepend the peeked chunk so the SSE encoder sees the whole
            // stream (and records TTFT on the first chunk).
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
        state.health.record_success(&model.display_name);
        state.runtime_status.mark_healthy(model_id);

        let message_id = format!("msg_{}", Uuid::new_v4().simple());
        let encoder = AnthropicSseEncoder::new(message_id, model_name, 0)
            .with_state_carrier(envelope_key.clone(), &state_provider_key);
        let state_for_telem = state.clone();
        let request_id_for_telem = request_id.to_string();
        let model_id_for_telem = model_id.to_string();
        let api_key_id_for_telem = api_key_id.to_string();
        let provider_for_telem = provider_label.clone();
        let model_for_telem = model_name.to_string();
        let provider_key_id_for_telem = provider_key_id.to_string();
        let upstream_model_for_telem = upstream_model.clone();
        let (metric_model, metric_upstream_model) = crate::usage_attr::metric_model_label_pair(
            snapshot,
            model_name,
            &upstream_model_for_telem,
        );
        let metric_caller = caller.clone();
        let metric_model = metric_model.into_owned();
        let metric_upstream_model = metric_upstream_model.into_owned();
        let attempt_started_for_telem = attempt_started;
        // #492: log the same client IP/UA on streamed responses.
        let client_for_telem = client.clone();
        // Winning-attempt classification (#655) for the stream-end emit.
        let attempt_for_telem = attempt.clone();
        // Applied guardrail set (#379), owned for the move into the
        // end-of-stream telemetry closure.
        let applied_guardrails_for_telem = resolved_chain.applied().to_vec();
        // See the sibling passthrough path.
        let audit_for_telem = resolved_chain.audit_log();
        let stream_guardrail = if resolved_chain.is_empty() {
            None
        } else {
            Some(resolved_chain.clone())
        };
        // Content capture: prompt up front, response assembled in the stream
        // into `comp.response_text`. Both gated on `content_cap`.
        let content_cap = content_capture_cap(
            snapshot
                .observability_exporters
                .rows()
                .iter()
                .map(|e| &e.value),
        );
        let captured_prompt_for_telem =
            crate::usage_attr::CapturedRequest::new(content_cap, || {
                serde_json::to_string(body).unwrap_or_default()
            });
        // #688: carry the rate-limit reservation into the end-of-stream guard —
        // keys drive post-stream TPM/TPD accounting, the hold keeps the
        // concurrency slot(s) until the stream ends. `take()` leaves the
        // handler's `reservation` as `None` so it won't also `commit_tokens`.
        //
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
        let tail = crate::stream_tail::StreamTail::new(
            &state.livez,
            (reservation.take().map(|r| r.into_stream_hold()), in_flight),
        );
        let tail_c = tail.clone();
        let limiter_for_stream = std::sync::Arc::clone(&state.limiter);
        // Token-estimation fallback context (AISIX-Cloud#1074): the inbound
        // Anthropic request body is copied because the stream owns it until
        // an end-of-stream Drop.
        let estimator = crate::token_estimate::Estimator::new(
            &upstream_model,
            crate::headroom::final_prompt(|| {
                crate::token_estimate::PromptInput::anthropic_text(body)
            }),
        );
        let sse_body = build_anthropic_sse_stream(
            upstream,
            encoder,
            started,
            attempt_started,
            stream_guardrail,
            model_name.to_string(),
            content_cap,
            Some(estimator),
            tail,
            move |comp| {
                // #688: apply the terminal token cost to TPM/TPD and release the
                // concurrency hold now the stream has ended (sync analog of the
                // reservation's async `commit_tokens`, which this closure can't
                // await).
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
                    limiter_for_stream.add_tokens_post_stream(key, charge);
                }
                // least_busy: stream over — this target is no longer
                // in-flight.
                tail_c.release();
                if let Some(failure) = &comp.failure {
                    failure.count_against(
                        &state_for_telem,
                        &model_id_for_telem,
                        attempt_started_for_telem,
                    );
                }

                let metrics = AnthropicUsageMetrics {
                    prompt_tokens: comp.prompt_tokens,
                    completion_tokens: comp.completion_tokens,
                    usage_reported: comp.usage_reported,
                    estimated_counts: comp.estimated_counts,
                    cached_prompt_tokens: comp.cached_prompt_tokens,
                    cache_write_tokens: comp.cache_write_tokens,
                    modality: comp.modality,
                    cache_creation_ttl: comp.cache_creation_ttl,
                    cache_creation_tokens: comp.cache_creation_tokens,
                    cache_read_tokens: comp.cache_read_tokens,
                    reasoning_tokens: comp.reasoning_tokens,
                    upstream_total_tokens: comp.upstream_total_tokens.unwrap_or(0),
                    reasoning_folded_into_completion: comp.reasoning_folded_into_completion,
                    usage_estimated: comp.usage_estimated,
                    provider_request_id: comp.provider_request_id,
                    provider_model_version: comp.provider_model_version,
                    service_tier: comp.service_tier,
                    finish_reason: comp.finish_reason,
                    upstream_ttft_ms: comp.upstream_ttft_ms,
                    downstream_latency_ms: comp.downstream_latency_ms,
                };
                let attempt_elapsed = crate::attribution::stream_elapsed(attempt_started_for_telem);
                let terminal_status = crate::attempt::guarded_stream_status(
                    comp.guardrail_blocked,
                    comp.reached_end,
                    comp.failure.as_ref(),
                );
                let snap_telem = state_for_telem.snapshot.load();
                let pk_telem =
                    crate::usage_attr::ResolvedPk::resolve(&snap_telem, &provider_key_id_for_telem)
                        .for_attempt(&model_id_for_telem);
                // Fresh snapshot at stream end — see the passthrough path.
                emit_anthropic_usage_event(
                    &state_for_telem,
                    &snap_telem,
                    &pk_telem,
                    // The bridge dispatched through this key's own wire.
                    pk_telem.labels().protocol(),
                    &request_id_for_telem,
                    &model_id_for_telem,
                    &api_key_id_for_telem,
                    &provider_for_telem,
                    &model_for_telem,
                    &metric_model,
                    &metric_upstream_model,
                    metric_caller.as_caller(),
                    // See the sibling passthrough path.
                    terminal_status,
                    // Attempt-scoped — see the sibling passthrough path.
                    attempt_elapsed,
                    metrics,
                    &client_for_telem,
                    anthropic_stream_attempt(
                        &attempt_for_telem,
                        comp.guardrail_blocked,
                        comp.refusal.as_ref(),
                        comp.failure.as_ref(),
                    ),
                    comp.guardrail_blocked,
                    applied_guardrails_for_telem.clone(),
                    // #932: input-side mask counts captured before dispatch,
                    // merged with the hold-back release's output-side counts.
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
                    // Prompt captured up front, response assembled across the
                    // stream into `comp.response_text`; both gated on the cap.
                    captured_prompt_for_telem.map(|request| request.answered(&comp.response_text)),
                    // Drop-guard emit at stream end = the request's end.
                    /* terminal */
                    true,
                    /* dispatched */ true,
                    &audit_for_telem,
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
        return Ok(DispatchOutcome {
            response: Ok(response),
            provider_label,
            upstream_protocol: bridge.wire_protocol(),
            provider_key_id: provider_key_id.to_string(),
            upstream_model,
            metrics: AnthropicUsageMetrics::default(),
            usage_handled_by_stream: true,
            routing: RoutingTelemetry::default(),
            // Streaming content capture lands in C3b.
            captured_content: None,
            // Streaming: the end-of-stream closure owns the counts.
            output_redactions: crate::redact::RedactionCounts::new(),
            output_monitor_hits: Vec::new(),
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
    state.health.record_success(&model.display_name);
    state.runtime_status.mark_healthy(model_id);

    let mut metrics = AnthropicUsageMetrics {
        prompt_tokens: resp.usage.prompt_tokens,
        completion_tokens: resp.usage.completion_tokens,
        usage_reported: resp.usage.reported,
        estimated_counts: Default::default(),
        cached_prompt_tokens: resp.usage.cached_prompt_tokens,
        cache_write_tokens: resp.usage.cache_write_tokens,
        modality: resp.usage.modality,
        cache_creation_ttl: resp.usage.cache_creation_ttl,
        cache_creation_tokens: resp.usage.cache_creation_tokens,
        cache_read_tokens: resp.usage.cache_read_tokens,
        reasoning_tokens: resp.usage.reasoning_tokens,
        upstream_total_tokens: resp.usage.upstream_total_tokens,
        reasoning_folded_into_completion: resp.usage.reasoning_folded_into_completion,
        usage_estimated: false,
        provider_request_id: crate::usage_attr::sanitize_provider_response_id(&resp.id),
        provider_model_version: resp.model.clone(),
        service_tier: resp.service_tier.as_ref().map(|t| t.as_str().to_owned()),
        finish_reason: finish_reason_label(&resp.finish_reason),
        upstream_ttft_ms: 0,
        // Non-streaming: stamped by the handler, which holds the request clock.
        downstream_latency_ms: 0,
    };
    // Token-estimation fallback (AISIX-Cloud#1074): fill counters the
    // bridged upstream never reported, and carry the SAME numbers into the
    // Anthropic JSON rendered below. The client-visible usage and the usage
    // record are one number: a caller told `output_tokens: 0` for a
    // response it can read the text of has no way to reconcile that with
    // what the dashboard bills. The estimate is reported in the ordinary
    // usage shape — there is no client-facing marker saying it was
    // estimated.
    fill_missing_anthropic_metrics(
        &mut metrics,
        &upstream_model,
        || crate::token_estimate::PromptInput::Anthropic(body.clone()),
        || crate::chat::estimation_output_text(&resp),
        || {
            crate::token_estimate::RateCommit::new(
                &state.limiter,
                [reservation.as_ref(), member_reservation.as_ref()],
                messages_committed_tokens,
            )
        },
        Some(attempt_started),
    )
    .await;
    if metrics.usage_estimated {
        resp.usage.prompt_tokens = metrics.prompt_tokens;
        resp.usage.completion_tokens = metrics.completion_tokens;
    }
    crate::quota::commit_answered_attempt(
        reservation,
        member_reservation,
        messages_metrics_charge(&metrics),
    )
    .await;

    // The provider broke off mid-answer. Not retried or failed over: the
    // upstream answered, and billed it.
    if let Some(failure) = resp.failure() {
        crate::usage_attr::note_failure_request(snapshot, || {
            serde_json::to_string(body).unwrap_or_default()
        });
        return Ok(DispatchOutcome {
            response: Err(ProxyError::Bridge(failure)),
            provider_label,
            upstream_protocol: bridge.wire_protocol(),
            provider_key_id: provider_key_id.to_string(),
            upstream_model,
            metrics,
            usage_handled_by_stream: false,
            routing: RoutingTelemetry::default(),
            captured_content: None,
            output_redactions: crate::redact::RedactionCounts::new(),
            output_monitor_hits: Vec::new(),
        });
    }

    // #448 (#22): run output guardrails on the cross-provider response
    // before rendering it back as Anthropic JSON — the response is
    // client-visible output just like /v1/chat/completions.
    let mut output_redactions = crate::redact::RedactionCounts::new();
    let mut output_monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    if !resolved_chain.is_empty() {
        let verdict = crate::redact::screen_response(
            resolved_chain.as_ref(),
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
                model = %model_name,
                reason = %reason,
                "guardrail blocked /v1/messages response",
            );
            let block = crate::error::guardrail_block_error(
                "response",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            );
            return Ok(DispatchOutcome {
                response: Err(block),
                provider_label,
                upstream_protocol: bridge.wire_protocol(),
                provider_key_id: provider_key_id.to_string(),
                upstream_model,
                metrics,
                usage_handled_by_stream: false,
                routing: RoutingTelemetry::default(),
                // The prompt alone: the refused answer stays out of the
                // exported record.
                captured_content: crate::usage_attr::content_cap(snapshot).map(|cap| {
                    CapturedContent::new(
                        &serde_json::to_string(body).unwrap_or_default(),
                        "",
                        cap as usize,
                    )
                }),
                output_redactions,
                output_monitor_hits,
            });
        }
    }

    // Capture the prompt (the Anthropic request body) + assembled assistant
    // text for content-capturing exporters (gated); threaded to `fan_out` via
    // `DispatchOutcome`, never to the CP sink.
    let envelope =
        messages_turn_envelope(&resp.message, &state_provider_key, envelope_key.as_ref());
    let rendered = chat_response_into_anthropic_json_with(&resp, model_name, envelope.as_deref());
    let mut json = match rendered {
        Ok(json) => json,
        Err(err) => {
            return Ok(DispatchOutcome {
                response: Err(ProxyError::Bridge(err)),
                provider_label,
                upstream_protocol: bridge.wire_protocol(),
                provider_key_id: provider_key_id.to_string(),
                upstream_model,
                metrics,
                usage_handled_by_stream: false,
                routing: RoutingTelemetry::default(),
                // The prompt alone, as for a guardrail's refusal.
                captured_content: crate::usage_attr::content_cap(snapshot).map(|cap| {
                    CapturedContent::new(
                        &serde_json::to_string(body).unwrap_or_default(),
                        "",
                        cap as usize,
                    )
                }),
                output_redactions,
                output_monitor_hits,
            });
        }
    };
    if resp.id.is_empty() {
        json["id"] = format!("msg_{}", Uuid::new_v4().simple()).into();
    }
    let captured_content = content_capture_cap(
        snapshot
            .observability_exporters
            .rows()
            .iter()
            .map(|e| &e.value),
    )
    .map(|cap| {
        CapturedContent::new(
            &serde_json::to_string(body).unwrap_or_default(),
            &resp.message.content_str(),
            cap as usize,
        )
        .with_output(Some(aisix_obs::OutputCollector::from_body(
            aisix_obs::OutputWire::AnthropicMessages,
            cap as usize,
            &json,
        )))
    });
    crate::headroom::add_wire_usage(aisix_gateway::headroom::Wire::Messages, &mut json);
    Ok(DispatchOutcome {
        response: Ok(Json(json).into_response()),
        provider_label,
        upstream_protocol: bridge.wire_protocol(),
        provider_key_id: provider_key_id.to_string(),
        upstream_model,
        metrics,
        usage_handled_by_stream: false,
        routing: RoutingTelemetry::default(),
        captured_content,
        output_redactions,
        output_monitor_hits,
    })
}

/// Pump `ChatChunk`s through an `AnthropicSseEncoder` and emit each
/// resulting `AnthropicSseEvent` as `event: …\ndata: …\n\n` bytes.
/// Errors in the stream surface as a final `event: error` frame so
/// SSE clients see something actionable rather than a half-complete
/// stream.
#[allow(clippy::too_many_arguments)]
fn build_anthropic_sse_stream(
    upstream: aisix_gateway::ChatChunkStream,
    encoder: aisix_provider_anthropic::AnthropicSseEncoder,
    // Request clock — what the CALLER waited for
    // (`downstream_latency_ms`), spanning every earlier attempt.
    started: Instant,
    // Attempt clock — how the UPSTREAM behaved on this call
    // (`upstream_ttft_ms`).
    attempt_started: Instant,
    output_guardrail: Option<std::sync::Arc<aisix_guardrails::GuardrailChain>>,
    model_label: String,
    // Largest content cap any content-capturing exporter wants, or `None` to
    // skip response accumulation (the common, content-free path).
    content_cap: Option<u32>,
    // Token-estimation fallback context (AISIX-Cloud#1074); see
    // `CompleteAnthropicStreamOnDrop::estimator`.
    estimator: Option<crate::token_estimate::Estimator>,
    tail: crate::stream_tail::StreamTail,
    on_complete: impl FnOnce(AnthropicStreamCompletion) + Send + 'static,
) -> axum::body::Body {
    use futures::StreamExt;

    let mut encoder = encoder;
    // Stamp the caller-facing figure on the first SSE bytes that actually
    // leave for the client. Wrapping the encoder output here covers both
    // the live-forward drain and the hold-back release; putting it on the
    // outermost stream instead would misfire on a keep-alive heartbeat.
    macro_rules! downstream_bytes {
        ($guard:expr, $ev:expr) => {{
            if $guard.comp().downstream_latency_ms == 0 {
                $guard.comp().downstream_latency_ms =
                    crate::attempt::measured_ms(started.elapsed());
            }
            bytes::Bytes::from($ev.to_sse_string())
        }};
    }
    // #932 / #466-class: under a hold-back policy chunks are withheld from
    // the encoder until the end-of-stream scan clears (and masks) them: a
    // block keeps matched content off the wire entirely, and a mask can't
    // rewrite bytes that already left. See `anthropic_stream_hold_policy`
    // for which chains hold.
    let hold_policy = anthropic_stream_hold_policy(output_guardrail.as_deref());
    // A chain that holds nothing back only observes what was sent.
    let observes = output_guardrail.is_some() && hold_policy.is_none();
    let stream_policy = output_guardrail
        .as_deref()
        .map(aisix_guardrails::Guardrail::stream_output_policy)
        .unwrap_or_default();
    // Window policies release window by window (`crate::chunk_window`); the
    // others hold the whole response.
    let mut window = output_guardrail.as_ref().and_then(|chain| {
        let chain: std::sync::Arc<dyn aisix_guardrails::Guardrail> = chain.clone();
        crate::chunk_window::ChunkWindow::new(&chain, &stream_policy)
    });
    // Masks the content capture's held text; records nothing on the request.
    let capture_chain = output_guardrail
        .as_ref()
        .filter(|_| content_cap.is_some())
        .map(|chain| chain.without_audit());
    let wrapper = tail.clone();
    let stream = async_stream::stream! {
        let mut guard = CompleteAnthropicStreamOnDrop {
            slot: Some((on_complete, AnthropicStreamCompletion::default())),
            estimate: crate::token_estimate::StreamEstimate::new(estimator),
        };
        let mut upstream = crate::answer_finish::complete_chunks(
            upstream,
            crate::answer_finish::AnswerFinish::single(&model_label),
        );
        let mut first_chunk_seen = false;
        // Accumulate assistant text for the end-of-stream output guardrail
        // (#448). Without a hold-back policy, bytes are forwarded live and
        // a blocked response is signalled with a terminal `error` event.
        // A window hold scans as it goes and keeps none of it.
        let mut answer = StreamedAnswer::default();
        // Under a window, the tool-call text every window scans whole,
        // bounded by the policy's cap: past it the text is no longer
        // collected (fail-open) or the stream is refused.
        let mut tool_text = crate::sse_window::ScanText::default();
        let mut tool_text_cap = window.as_ref().and(stream_policy.hold_cap());
        let mut tool_text_overflowed = false;
        // Chunks withheld from the encoder until the end-of-stream scan
        // clears them (hold-back policies only). Held PRE-encode so the
        // mask rewrite can run on the normalised chunks.
        let mut held_chunks: Vec<aisix_gateway::ChatChunk> = Vec::new();
        let mut held_chunk_bytes = crate::held_content::HeldBytes::default();
        // What is held (#513): content, which `max_buffer_bytes` caps, and
        // the raw bytes it bounds too.
        let mut held_bytes = crate::held_content::HeldBuffer::default();
        // The cap was hit under a fail-closed policy.
        let mut overflowed = false;
        // The cap was hit under `on_buffer_exceeded: fail_open`: the held
        // chunks went out unscanned and the rest of the response streams
        // live, with no output scan.
        let mut released = false;
        // Content capture: the response as it goes out, bounded to the cap,
        // only when an exporter wants full content.
        macro_rules! capture_chunk {
            ($chunk:expr) => {
                if let Some(cap) = content_cap {
                    crate::chunk_window::push_captured(
                        &mut guard.comp().response_text,
                        $chunk,
                        cap as usize,
                    );
                }
            };
        }
        'relay: while let Some(item) = upstream.next().await {
            match item {
                Ok(chunk) => {
                    // First upstream chunk of ANY type stops the TTFT clock —
                    // the industry convention (LiteLLM, caller-side gateways),
                    // so the figure matches external observers
                    // (AISIX-Cloud#1225).
                    if !first_chunk_seen {
                        first_chunk_seen = true;
                        guard.comp().upstream_ttft_ms =
                            crate::attempt::measured_ms(attempt_started.elapsed());
                            crate::attribution::note_upstream_first_frame();
                    }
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
                    if let Some(fr) = chunk.finish_reason.as_ref() {
                        comp.finish_reason = finish_reason_label(fr);
                    }
                    if let Some(u) = chunk.usage.as_ref().or(chunk.accounting_usage.as_ref()) {
                        comp.prompt_tokens = comp.prompt_tokens.max(u.prompt_tokens);
                        comp.completion_tokens = comp.completion_tokens.max(u.completion_tokens);
                        comp.usage_reported = comp.usage_reported.or(u.reported);
                        comp.cache_write_tokens = comp.cache_write_tokens.max(u.cache_write_tokens);
                        comp.modality = comp.modality.max_fieldwise(&u.modality);
                        comp.cache_creation_ttl = comp.cache_creation_ttl.max_fieldwise(&u.cache_creation_ttl);
                        comp.cached_prompt_tokens =
                            comp.cached_prompt_tokens.max(u.cached_prompt_tokens);
                        comp.cache_creation_tokens =
                            comp.cache_creation_tokens.max(u.cache_creation_tokens);
                        comp.cache_read_tokens = comp.cache_read_tokens.max(u.cache_read_tokens);
                        comp.reasoning_tokens = comp.reasoning_tokens.max(u.reasoning_tokens);
                        aisix_gateway::chat::merge_stream_upstream_total(
                            &mut comp.upstream_total_tokens,
                            u.upstream_total_tokens,
                        );
                        comp.reasoning_folded_into_completion = u.reasoning_folded_into_completion;
                    }
                    if output_guardrail.is_some() && !released {
                        if let Some(w) = window.as_mut() {
                            w.push_text(&chunk);
                            if let (Some(tcs), false) = (chunk.delta.tool_calls.as_ref(), tool_text_overflowed) {
                                crate::chunk_window::push_tool_call_text(&mut tool_text, tcs);
                                tool_text_overflowed =
                                    tool_text_cap.is_some_and(|(cap, _)| tool_text.len() > cap);
                            }
                        } else {
                            answer.push(&chunk);
                        }
                    }
                    // Token-estimation accumulator (AISIX-Cloud#1074): all
                    // generated output, always on (whether the fallback is
                    // needed is only known at end-of-stream), bounded.
                    {
                        use crate::token_estimate::push_capped;
                        let comp = guard.comp();
                        if let Some(t) = chunk.delta.content.as_deref() {
                            push_capped(&mut comp.est_output_text, t);
                        }
                        if let Some(t) = chunk.delta.reasoning_content.as_deref() {
                            push_capped(&mut comp.est_output_text, t);
                        }
                        for tc in chunk.delta.tool_calls.iter().flatten() {
                            for text in crate::token_estimate::tool_call_texts(tc) {
                                push_capped(&mut comp.est_output_text, text);
                            }
                        }
                    }
                    // The tool-call text just outgrew the window's cap. This
                    // chunk is not on the wire yet, so fail-closed can still
                    // refuse it.
                    if let (Some((_, fail_open)), true) = (tool_text_cap, tool_text_overflowed) {
                        if !fail_open {
                            overflowed = true;
                            break;
                        }
                        if let Some(chain) = output_guardrail.as_ref() {
                            crate::guardrail_stream::release_output_buffer_unscanned(chain.as_ref());
                        }
                        // Recorded once; the windows go on without it.
                        tool_text_cap = None;
                    }
                    if let (Some((max_hold, fail_open)), false) = (hold_policy, released) {
                        // Hold-back: withhold the chunk until its window (or
                        // the end-of-stream scan) clears it.
                        // This protocol discards generated images, so they
                        // are neither held nor counted against the hold.
                        let mut chunk = chunk;
                        chunk.delta.extra.shift_remove("images");
                        let raw = crate::held_content::chat_chunk_raw(&chunk);
                        let mut over_cap = None;
                        if let Some(w) = window.as_mut() {
                            if w.passes(&held_chunks, &chunk) {
                                // Reasoning (thinking) is never scanned: it
                                // goes out as it arrives.
                                capture_chunk!(&chunk);
                                let mut events = encoder.next_events(&chunk);
                                if encoder.is_finished() {
                                    guard.estimate_into_closing(&mut encoder, &mut events).await;
                                }
                                for ev in events {
                                    yield Ok::<_, std::io::Error>(downstream_bytes!(guard, ev));
                                }
                                if encoder.is_finished() {
                                    break;
                                }
                                continue;
                            }
                            held_chunk_bytes.add(raw);
                            let synth = {
                                let comp = guard.comp();
                                let id = comp.provider_request_id.clone();
                                let model = model_label.clone();
                                move |text: String| aisix_gateway::ChatResponse { provider_fields: Default::default(), logprobs: None, more_choices: Vec::new(),
                                    id: id.clone(),
                                    model: model.clone(),
                                    message: aisix_gateway::ChatMessage::assistant(text),
                                    finish_reason: aisix_gateway::FinishReason::Stop,
                                    usage: aisix_gateway::UsageStats::new(0, 0),
                                    service_tier: None,
                                }
                            };
                            // The chain's audit log records a bypass.
                            let mut bypass = String::new();
                            let mut counts = crate::redact::RedactionCounts::new();
                            let mut hits = Vec::new();
                            let step = w
                                .hold(&mut held_chunks, chunk, |stopped| crate::chunk_window::window_tool_scan(stopped, tool_text.len(), || tool_text.text().into_owned(), || tool_text.window_scan()), tool_text.len(), |stopped| crate::chunk_window::streaming_calls(&tool_text, stopped), crate::chunk_window::ToolTextCut { cap: &mut tool_text_cap, stopped: &mut tool_text_overflowed }, synth, &mut counts, &mut hits, &mut bypass)
                                .await;
                            {
                                let comp = guard.comp();
                                comp.monitor_hits.extend(hits);
                                crate::redact::merge_counts(&mut comp.redacted_entity_counts, counts);
                            }
                            match step {
                                crate::chunk_window::WindowStep::Held => continue,
                                crate::chunk_window::WindowStep::OverCap { max_buffer_bytes, fail_open } => {
                                    over_cap = Some((max_buffer_bytes, fail_open));
                                }
                                crate::chunk_window::WindowStep::Blocked { reason, guardrail_name, unavailable } => {
                                    tracing::warn!(
                                        guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                                        guardrail_hook = "output",
                                        model = %model_label,
                                        reason = %reason,
                                        "guardrail blocked streaming /v1/messages response (window)",
                                    );
                                    guard.comp().record_refusal(guardrail_name.as_deref(), unavailable.as_deref());
                                    guard.count_ahead().await;
                                    yield Ok(bytes::Bytes::from(guardrail_block_frame(
                                        guardrail_name.as_deref(),
                                        unavailable.as_deref(),
                                    )));
                                    return;
                                }
                                crate::chunk_window::WindowStep::Released(chunks) => {
                                    held_chunk_bytes.set(w.held_raw());
                                    for chunk in chunks {
                                        capture_chunk!(&chunk);
                                        let mut events = encoder.next_events(&chunk);
                                        if encoder.is_finished() {
                                            guard.estimate_into_closing(&mut encoder, &mut events).await;
                                        }
                                        for ev in events {
                                            yield Ok::<_, std::io::Error>(downstream_bytes!(guard, ev));
                                        }
                                        if encoder.is_finished() {
                                            break 'relay;
                                        }
                                    }
                                    continue;
                                }
                            }
                        } else {
                            held_bytes.hold(crate::held_content::chat_delta(&chunk.delta), raw);
                            held_chunk_bytes.add(raw);
                            held_chunks.push(chunk);
                            if held_bytes.exceeds(max_hold) {
                                over_cap = Some((max_hold, fail_open));
                            }
                        }
                        let Some((_, fail_open)) = over_cap else {
                            continue;
                        };
                        if !fail_open {
                            overflowed = true;
                            break;
                        }
                        // `on_buffer_exceeded: fail_open`: release what is
                        // held unscanned, with the masks a window member
                        // already decided for it, then stream the rest.
                        released = true;
                        if let Some(w) = window.as_mut() {
                            let counts = w.held_rewrites(&mut held_chunks);
                            crate::redact::merge_counts(&mut guard.comp().redacted_entity_counts, counts);
                        }
                        if let Some(chain) = output_guardrail.as_ref() {
                            crate::guardrail_stream::release_output_buffer_unscanned(chain.as_ref());
                        }
                        for chunk in held_chunks.drain(..) {
                            capture_chunk!(&chunk);
                            let mut events = encoder.next_events(&chunk);
                            if encoder.is_finished() {
                                guard.estimate_into_closing(&mut encoder, &mut events).await;
                            }
                            for ev in events {
                                yield Ok::<_, std::io::Error>(downstream_bytes!(guard, ev));
                            }
                            if encoder.is_finished() {
                                break;
                            }
                        }
                        held_chunk_bytes.clear();
                        if encoder.is_finished() {
                            break;
                        }
                        continue;
                    }
                    capture_chunk!(&chunk);
                    let mut events = encoder.next_events(&chunk);
                    if encoder.is_finished() {
                        guard.estimate_into_closing(&mut encoder, &mut events).await;
                    }
                    let mut events = events.into_iter();
                    while let Some(ev) = events.next() {
                        if observes && events.len() == 0 && encoder.is_finished() {
                            tail.terminal();
                        }
                        yield Ok::<_, std::io::Error>(downstream_bytes!(guard, ev));
                    }
                    if encoder.is_finished() {
                        break;
                    }
                }
                Err(e) => {
                    crate::attempt::StreamFailure::record(&mut guard.comp().failure, &e);
                    // Hold-back: the held (unscanned) chunks are dropped —
                    // fail closed; only the error frame reaches the client.
                    // What an upstream error leaves held ends the content
                    // capture as the mask rules rewrite it (a window
                    // member's rewrites first), before the error frame,
                    // since a client that closes on it drops the stream at
                    // that yield. Held whole, the text has not been to a
                    // remote member that masks it, so it stays out.
                    if let (Some(cap), Some(chain)) = (content_cap, capture_chain.as_ref()) {
                        let vetted = window.is_some() || !chain.masks_output_remotely();
                        if let Some(w) = window.as_mut() {
                            w.held_rewrites(&mut held_chunks);
                        }
                        if vetted && !held_chunks.is_empty() {
                            crate::chunk_window::capture_held(
                                &mut guard.comp().response_text,
                                &held_chunks,
                                chain,
                                cap as usize,
                            );
                        }
                    }
                    guard.count_ahead().await;
                    let frame = format!(
                        "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"{}\",\"message\":{}}}}}\n\n",
                        crate::error::anthropic_kind_from_status(
                            axum::http::StatusCode::from_u16(e.http_status())
                                .unwrap_or(axum::http::StatusCode::BAD_GATEWAY),
                        ),
                        serde_json::to_string(&e.stream_frame_message()).unwrap_or_else(|_| "\"error\"".into()),
                    );
                    yield Ok(bytes::Bytes::from(frame));
                    return;
                }
            }
        }
        crate::attribution::note_upstream_stream_ended();
        // The answer is over; what trails it is read off so the connection
        // goes back to the pool.
        if encoder.is_finished() {
            aisix_gateway::read_out(upstream);
        }
        // Hold-back overflow under a fail-closed policy: content that could
        // not be fully held to scan must not be released.
        if let (true, Some((max_hold, _))) = (overflowed, hold_policy) {
            tracing::warn!(
                guardrail_name = output_guardrail.as_deref().and_then(|c| crate::guardrail_stream::output_buffer_owner(c)),
                guardrail_hook = "output",
                max_buffer_bytes = max_hold,
                "streaming /v1/messages response exceeded hold-back cap; failing closed",
            );
            guard.comp().record_refusal(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED));
            if let Some(chain) = output_guardrail.as_ref() {
                aisix_guardrails::Guardrail::record_output_buffer_exceeded(chain.as_ref());
            }
            guard.count_ahead().await;
            yield Ok(bytes::Bytes::from(guardrail_block_frame(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED))));
            return;
        }
        // Upstream stream over: the answer is delivered unless chunks are
        // still held back. Record it before the scan below, which awaits a
        // remote provider and is a routine drop point for clients that close
        // on the terminal event.
        guard.comp().reached_end = encoder.is_finished() || held_chunks.is_empty();
        let synth = |text: String| {
            let message = aisix_gateway::ChatMessage::assistant(text);
            aisix_gateway::ChatResponse { provider_fields: Default::default(), logprobs: None, more_choices: Vec::new(),
                id: String::new(),
                model: model_label.clone(),
                message,
                finish_reason: aisix_gateway::FinishReason::Stop,
                usage: aisix_gateway::UsageStats::new(0, 0),
                service_tier: None,
            }
        };
        // End-of-stream output guardrail (#448): scan the accumulated
        // assistant text and, on a block, emit a terminal Anthropic
        // `error` event instead of completing the stream cleanly.
        // Skipped here by a chain that holds nothing: it only observes, once
        // the closing events are out.
        if let (Some(chain), false) = (output_guardrail.as_ref(), released || observes) {
            let mut seg_counts = crate::redact::RedactionCounts::new();
            let mut seg_hits = Vec::new();
            // Under a window, what a member rewrote and is still held goes
            // into the end-of-stream pass as rewritten, and each member
            // scans what it has not; otherwise the whole response is
            // screened. Consulted with no text as well: a `custom` row
            // decides for itself.
            let verdict = match window.as_mut() {
                Some(w) => {
                    let counts = w.held_rewrites(&mut held_chunks);
                    crate::redact::merge_counts(&mut guard.comp().redacted_entity_counts, counts);
                    let rest = w.scan_rest(&tool_text.text(), &synth).await;
                    // The segment pass still reads text a window holds even
                    // when no member had anything left to scan.
                    if rest.is_some() || crate::chunk_window::holds_text(&held_chunks) {
                        let (verdict, hits) =
                            rest.unwrap_or((aisix_guardrails::GuardrailVerdict::Allow, Vec::new()));
                        guard.comp().monitor_hits.extend(hits);
                        let verdict = crate::redact::moderate_body(
                            chain.as_ref(),
                            crate::redact::Direction::Output,
                            None,
                            verdict,
                            &mut seg_counts,
                            &mut seg_hits,
                            |g| crate::redact::redact_chat_chunks(g, &mut held_chunks),
                        )
                        .await;
                        Some(verdict)
                    } else {
                        None
                    }
                }
                None => {
                    let whole = std::mem::take(&mut answer).into_response(synth);
                    let screened = crate::redact::screen_response(
                        chain.as_ref(),
                        &mut (&mut held_chunks, whole),
                        &mut seg_counts,
                        &mut seg_hits,
                        |(held, whole), rewritten| {
                            if !rewritten {
                                return crate::redact::chat_response_whole_text(whole, false);
                            }
                            let mut answer = StreamedAnswer::default();
                            held.iter().for_each(|chunk| answer.push(chunk));
                            crate::redact::WholeText::Response(std::borrow::Cow::Owned(
                                answer.into_response(synth),
                            ))
                        },
                        |g, (held, _)| crate::redact::redact_chat_chunks(g, held),
                    )
                    .await;
                    Some(screened.verdict)
                }
            };
            if let Some(verdict) = verdict {
                guard.comp().monitor_hits.extend(seg_hits);
                // A remote mask rewrote the held chunks; the capture reads
                // them as they go out.
                crate::redact::merge_counts(
                    &mut guard.comp().redacted_entity_counts,
                    seg_counts,
                );
                if let aisix_guardrails::GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } = verdict
                {
                    tracing::warn!(
                        guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                        guardrail_hook = "output",
                        model = %model_label,
                        reason = %reason,
                        "guardrail blocked streaming /v1/messages response",
                    );
                    // Hold-back: the held chunks are dropped — the matched
                    // content never reached the wire.
                    guard.comp().record_refusal(guardrail_name.as_deref(), unavailable.as_deref());
                    guard.count_ahead().await;
                    let frame = guardrail_block_frame(guardrail_name.as_deref(), unavailable.as_deref());
                    yield Ok(bytes::Bytes::from(frame));
                    return;
                }
            }
        }
        // Hold-back release (#932): the scan cleared — feed the held chunks
        // through the encoder as if they had streamed live. Those of a window
        // are masked here (channel reassembly across chunk boundaries); held
        // whole, the screening above did it.
        if !held_chunks.is_empty() {
            if let (Some(chain), true) = (output_guardrail.as_ref(), window.is_some()) {
                let counts =
                    crate::redact::redact_chat_chunks(chain.as_ref(), &mut held_chunks);
                crate::redact::merge_counts(
                    &mut guard.comp().redacted_entity_counts,
                    counts,
                );
            }
            for chunk in held_chunks.drain(..) {
                capture_chunk!(&chunk);
                let mut events = encoder.next_events(&chunk);
                if encoder.is_finished() {
                    guard.estimate_into_closing(&mut encoder, &mut events).await;
                    guard.comp().reached_end = true;
                }
                for ev in events {
                    yield Ok::<_, std::io::Error>(downstream_bytes!(guard, ev));
                }
                if encoder.is_finished() {
                    break;
                }
            }
            held_chunk_bytes.clear();
            guard.comp().reached_end = true;
        }
        // The upstream closed a stream that never carried a single piece of a
        // response: an empty answer is a failure, as on `/v1/responses`.
        if !encoder.is_finished() && !encoder.has_output() {
            tracing::warn!(
                model = %model_label,
                "streaming /v1/messages (cross-provider) upstream returned an empty stream",
            );
            guard.comp().failure = Some(crate::attempt::StreamFailure {
                error_message: crate::responses_bridge::EMPTY_STREAM_MESSAGE.to_string(),
                ..crate::attempt::StreamFailure::from_bridge(
                    &aisix_gateway::BridgeError::StreamAborted,
                )
            });
            guard.count_ahead().await;
            yield Ok(bytes::Bytes::from(format!(
                "event: error\ndata: {}\n\n",
                serde_json::json!({"type": "error", "error": {
                    "type": "api_error",
                    "message": crate::responses_bridge::EMPTY_STREAM_MESSAGE,
                }}),
            )));
            return;
        }
        // Token-estimation fallback (AISIX-Cloud#1074), run HERE rather than
        // only from the Drop guard below: the closing `message_delta` this
        // relay is about to force out carries the client-visible usage, and
        // it must be the same number the usage record gets. The guard keeps
        // its own copy of this fill for the stream a consumer abandoned
        // before EOF, where no closing pair is emitted at all.
        //
        // Counted ahead first, so a consumer that leaves during the count
        // still gets its record filled by the guard.
        guard.count_ahead().await;
        if let Some(filled) = guard.fill_estimate().filter(|filled| filled.estimated) {
            let comp = guard.comp();
            comp.prompt_tokens = filled.prompt_tokens;
            comp.completion_tokens = filled.completion_tokens;
            comp.usage_estimated = true;
            comp.estimated_counts = filled.counts;
            encoder.set_estimated_usage(filled.prompt_tokens, filled.completion_tokens);
        }
        if !encoder.is_finished() {
            let mut events = encoder.force_finish().into_iter();
            while let Some(ev) = events.next() {
                if observes && events.len() == 0 {
                    tail.terminal();
                }
                yield Ok(downstream_bytes!(guard, ev));
            }
        }
        if let (Some(chain), true) = (output_guardrail.as_ref(), observes) {
            tail.over();
            // The live relay already sent it: read-only.
            let mut whole = std::mem::take(&mut answer).into_response(synth);
            let screened = crate::redact::screen_response(
                chain.as_ref(),
                &mut whole,
                &mut crate::redact::RedactionCounts::new(),
                &mut guard.comp().monitor_hits,
                crate::redact::chat_response_whole_text,
                crate::redact::redact_chat_response,
            )
            .await;
            if let aisix_guardrails::GuardrailVerdict::Block { reason, guardrail_name, .. } = screened.verdict {
                tracing::warn!(
                    guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                    guardrail_hook = "output",
                    model = %model_label,
                    reason = %reason,
                    "output guardrail returned a block after the response was sent",
                );
            }
        }
    };
    // Re-attach the request span: the body is polled after the request-id
    // middleware returns, so the end-of-stream output-guardrail check
    // would otherwise log without a `request_id` (AISIX-Cloud#1060).
    axum::body::Body::from_stream(crate::sse_keepalive::with_heartbeat(
        wrapper.wrap(crate::request_id::in_request_span(stream)),
        crate::sse_keepalive::interval(),
    ))
}

/// Anthropic-shape SSE error frame for a streaming guardrail block. Built
/// with serde_json so an operator-supplied guardrail name is JSON-escaped
/// correctly; the message carries the firing guardrail's name (#519 B.4b)
/// but never the matched-pattern detail (#153).
///
/// `error.type` is `invalid_request_error`, the same value the HTTP 422
/// path renders for this refusal (`anthropic_kind_from_status`). It has to
/// be: Anthropic's `error.type` is a closed enum in its SDK and carries no
/// `content_filter` member, so emitting one made the streaming half of
/// this endpoint disagree with the buffered half AND fail the SDK's typed
/// parse. What tells a refusal apart is `error.code`, the same value the
/// 422 body carries (`anthropic_guardrail_code`); the caller reads WHICH
/// guardrail fired from the message.
pub(crate) fn guardrail_block_frame(
    guardrail_name: Option<&str>,
    unavailable: Option<&str>,
) -> String {
    let frame = format!(
        "event: error\ndata: {}\n\n",
        serde_json::json!({
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "code": crate::error::anthropic_guardrail_code(unavailable),
                "message": crate::error::guardrail_block_message("response", guardrail_name, unavailable),
            }
        })
    );
    crate::error::note_client_error_frame(&frame);
    frame
}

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

/// The attempt record of a `/v1/messages` stream's usage event, carrying
/// the upstream failure that ended it, if any.
fn anthropic_stream_attempt(
    attempt: &AttemptInfo,
    guardrail_blocked: bool,
    refusal: Option<&crate::attempt::StreamRefusal>,
    failure: Option<&crate::attempt::StreamFailure>,
) -> AttemptInfo {
    let mut attempt = attempt.clone();
    if let Some(r) = refusal {
        r.apply_to(&mut attempt);
    } else if let Some(f) = failure.filter(|_| !guardrail_blocked) {
        f.apply_to(&mut attempt);
    }
    attempt
}

#[derive(Default)]
struct AnthropicStreamCompletion {
    /// `true` once the upstream stream reached its end and nothing of it is
    /// held back any more. Stays `false` when the consumer went away
    /// first — the generator is dropped at a suspension point and the tail
    /// never runs — which the telemetry closure reports as `499`.
    reached_end: bool,
    prompt_tokens: u32,
    completion_tokens: u32,
    usage_reported: aisix_gateway::ReportedCounts,
    estimated_counts: aisix_obs::EstimatedCounts,
    /// See [`AnthropicUsageMetrics::cached_prompt_tokens`].
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    modality: aisix_gateway::ModalityTokens,
    cache_creation_ttl: aisix_gateway::CacheCreationTtl,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
    reasoning_tokens: u32,
    /// See `aisix_gateway::chat::merge_stream_upstream_total`.
    upstream_total_tokens: Option<u32>,
    /// Latest usage frame's value, as in the chat stream.
    reasoning_folded_into_completion: u32,
    /// True when the Drop guard filled any token counter from the local
    /// estimator (AISIX-Cloud#1074).
    usage_estimated: bool,
    provider_request_id: String,
    provider_model_version: String,
    service_tier: Option<String>,
    finish_reason: String,
    /// Attempt-scoped time to the upstream's first generated chunk.
    upstream_ttft_ms: u32,
    /// Request-scoped time until the caller got its first response
    /// bytes. Trails `upstream_ttft_ms` by whatever the gateway did
    /// in between — most visibly a hold-back output guardrail.
    downstream_latency_ms: u32,
    /// Generated output (content + reasoning + tool-call text) accumulated
    /// for the token-estimation fallback (AISIX-Cloud#1074). Always on,
    /// bounded to `token_estimate::OUTPUT_ACCUMULATION_CAP`; never leaves
    /// the process.
    est_output_text: String,
    /// Assembled assistant text for content-capturing exporters, accumulated
    /// across chunks ONLY when an exporter wants full content (bounded to the
    /// capture cap). Empty otherwise. Read by the on_complete closure; never
    /// reaches the CP sink.
    response_text: String,
    /// Per-detector PII mask counts applied to the held stream at release
    /// (#932). Merged with the input-side counts by the on_complete emit.
    redacted_entity_counts: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations made by the end-of-stream output
    /// check (AISIX-Cloud#562). Merged with the input-side hits by the
    /// on_complete emit.
    monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// Set when the end-of-stream output check refused the response and the
    /// held frames were dropped for a terminal `error` frame — or when the
    /// hold-back buffer overflowed and the stream failed closed. The stream
    /// had already committed its upstream tokens, so the event keeps them,
    /// but it must not read as a clean delivery (AISIX-Cloud#1428). Mirrors
    /// `chat::StreamCompletion::guardrail_blocked`.
    guardrail_blocked: bool,
    /// The refusal that `guardrail_blocked` records; see
    /// [`crate::attempt::RecordsStreamRefusal`].
    refusal: Option<crate::attempt::StreamRefusal>,
    /// The upstream error that ended the stream after its `200` went out.
    /// The usage event reports it instead of a `200` or a `499`.
    failure: Option<crate::attempt::StreamFailure>,
}

impl crate::attempt::RecordsStreamRefusal for AnthropicStreamCompletion {
    fn refusal_slots(&mut self) -> (&mut bool, &mut Option<crate::attempt::StreamRefusal>) {
        (&mut self.guardrail_blocked, &mut self.refusal)
    }
}

struct CompleteAnthropicStreamOnDrop<F: FnOnce(AnthropicStreamCompletion)> {
    slot: Option<(F, AnthropicStreamCompletion)>,
    /// Token-estimation fallback (AISIX-Cloud#1074); fills counters the
    /// upstream never reported before `on_complete` runs.
    estimate: crate::token_estimate::StreamEstimate,
}

/// What the bridged stream's estimate counts.
fn bridged_anthropic_estimate_inputs(
    c: &AnthropicStreamCompletion,
) -> crate::token_estimate::EstimateInputs<'_> {
    crate::token_estimate::EstimateInputs {
        upstream_prompt: c.usage_reported.prompt_tokens(c.prompt_tokens),
        upstream_completion: c.usage_reported.completion_tokens(c.completion_tokens),
        output: Some(c.est_output_text.as_str()),
        // The output buffer only grows: its length identifies it.
        output_revision: 0,
    }
}

impl<F: FnOnce(AnthropicStreamCompletion)> CompleteAnthropicStreamOnDrop<F> {
    fn comp(&mut self) -> &mut AnthropicStreamCompletion {
        &mut self
            .slot
            .as_mut()
            .expect("stream completion guard accessed after drop")
            .1
    }

    /// Count the estimate ahead (see
    /// [`crate::token_estimate::StreamEstimate`]) before the closing events
    /// are released, so a client that closes on them leaves Drop a finished
    /// count.
    async fn count_ahead(&mut self) {
        if let Some((_, c)) = &self.slot {
            self.estimate
                .count_ahead(bridged_anthropic_estimate_inputs(c))
                .await;
        }
    }

    /// Count the estimate ahead and write it into the closing pair `events`
    /// holds, built live by the usage frame that released it, before it is
    /// sent: the client reads the counts the record gets.
    async fn estimate_into_closing(
        &mut self,
        encoder: &mut aisix_provider_anthropic::wire::AnthropicSseEncoder,
        events: &mut [aisix_provider_anthropic::wire::AnthropicSseEvent],
    ) {
        let Some((_, c)) = &self.slot else {
            return;
        };
        let filled = self
            .estimate
            .counted_ahead(bridged_anthropic_estimate_inputs(c))
            .await;
        if let Some(filled) = filled.filter(|filled| filled.estimated) {
            encoder.estimate_into_closing(events, filled.prompt_tokens, filled.completion_tokens);
        }
    }

    /// Fill the counters the upstream never reported, once.
    fn fill_estimate(&mut self) -> Option<crate::token_estimate::Filled> {
        let (_, c) = self.slot.as_ref()?;
        self.estimate.fill(bridged_anthropic_estimate_inputs(c))
    }
}

impl<F: FnOnce(AnthropicStreamCompletion)> Drop for CompleteAnthropicStreamOnDrop<F> {
    fn drop(&mut self) {
        if let Some((f, mut c)) = self.slot.take() {
            // The client left before anything reached it: no completion
            // crossed the wire (#419 parity).
            if !c.reached_end
                && c.downstream_latency_ms == 0
                && !c.guardrail_blocked
                && c.failure.is_none()
            {
                c.completion_tokens = 0;
                c.usage_reported.completion = false;
                c.reasoning_tokens = 0;
                c.upstream_total_tokens = None;
                c.est_output_text.clear();
            }
            // Token-estimation fallback (AISIX-Cloud#1074): fill the
            // counters the upstream never reported.
            let filled = self.estimate.fill(bridged_anthropic_estimate_inputs(&c));
            if let Some(filled) = filled.filter(|filled| filled.estimated) {
                c.prompt_tokens = filled.prompt_tokens;
                c.completion_tokens = filled.completion_tokens;
                c.usage_estimated = true;
                c.estimated_counts = filled.counts;
            }
            f(c);
        }
    }
}

/// What `dispatch` produces alongside the wire response: enough
/// metadata for the outer wrapper to emit a UsageEvent with the
/// proper token counts and provider-detail fields.
struct DispatchOutcome {
    /// `Err` when the upstream answered and the gateway then refused to pass
    /// the answer on (an output guardrail's block, tool arguments that are
    /// not JSON). The tokens are spent, so the request still reports them.
    response: Result<Response, ProxyError>,
    provider_label: String,
    /// The wire the winning attempt actually spoke, which is not always
    /// the one the Provider Key defaults to: a key whose adapter is
    /// `openai` still speaks Anthropic when it declares `apis.messages`
    /// and this request took that route verbatim. Deriving the label
    /// from the key would report `openai` for a request that went out on
    /// the Anthropic wire, which is the one thing this label exists to
    /// say (AISIX-Cloud#1403).
    upstream_protocol: &'static str,
    provider_key_id: String,
    upstream_model: String,
    metrics: AnthropicUsageMetrics,
    usage_handled_by_stream: bool,
    /// Per-attempt routing telemetry (#655). Carries every attempt that
    /// preceded the winner plus the winning attempt itself, so the
    /// handler can emit one `UsageEvent` per attempt sharing `request_id`.
    routing: RoutingTelemetry,
    /// Captured request/response content for the observability fan-out, gated
    /// on the snapshot's content-capturing exporters. `None` when none want it
    /// or on the streaming path (filled at stream end). Forwarded only to
    /// `fan_out`, never to the CP telemetry sink.
    captured_content: Option<CapturedContent>,
    /// Per-detector PII mask counts applied to the NON-streaming response
    /// body (#932). Merged with the input-side counts by `messages()`
    /// before the terminal emit. Empty on the streaming paths — their
    /// end-of-stream closures own the output-side counts.
    output_redactions: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations on the response side
    /// (AISIX-Cloud#562), same lifecycle as `output_redactions`.
    output_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
}

/// Dispatch error carrying the per-attempt telemetry accumulated before
/// the request ultimately failed (#655). Mirrors `chat::DispatchFailure`.
struct MessagesDispatchError {
    err: ProxyError,
    routing: RoutingTelemetry,
}

impl MessagesDispatchError {
    /// Pre-dispatch failure (model-not-found, auth, budget, guardrail
    /// block before any upstream attempt): no recorded attempts.
    fn pre_dispatch(err: ProxyError) -> Self {
        Self {
            err,
            routing: RoutingTelemetry::default(),
        }
    }
}

impl From<ProxyError> for MessagesDispatchError {
    /// Every `?` in `dispatch`'s pre-attempt prelude converts here — those
    /// errors fire before any upstream attempt, so they carry no routing.
    fn from(err: ProxyError) -> Self {
        Self::pre_dispatch(err)
    }
}

/// Bundle of optional fields a UsageEvent emit-call wants when the
/// upstream actually returned tokens. All-defaults when called from
/// the error path or before token info is available.
#[derive(Default)]
struct AnthropicUsageMetrics {
    prompt_tokens: u32,
    completion_tokens: u32,
    /// Which of the two counts above the upstream reported.
    usage_reported: aisix_gateway::ReportedCounts,
    estimated_counts: aisix_obs::EstimatedCounts,
    /// OpenAI-shape prompt-cache hit — a SUBSET of `prompt_tokens`,
    /// non-zero only on the bridged path where the upstream speaks
    /// OpenAI (AISIX-Cloud#1405). Kept in the upstream's own shape so a
    /// given upstream call produces the same UsageEvent whichever
    /// inbound protocol addressed it, and so cp-api's pricing split
    /// (`prompt - cached` at the prompt rate, `cached` at the cache-read
    /// rate) stays correct. Never summed into a total — that would
    /// double-count it, unlike the two Anthropic-shape counters below,
    /// which sit ON TOP of `prompt_tokens`.
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    modality: aisix_gateway::ModalityTokens,
    cache_creation_ttl: aisix_gateway::CacheCreationTtl,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
    /// Recorded exactly as `/v1/chat/completions` records them, so one
    /// upstream call produces the same UsageEvent whichever inbound
    /// protocol addressed it. A native Anthropic upstream reports no total.
    reasoning_tokens: u32,
    upstream_total_tokens: u32,
    reasoning_folded_into_completion: u32,
    /// True when any token counter was filled by the local estimator
    /// because the upstream reported no usage (AISIX-Cloud#1074).
    usage_estimated: bool,
    provider_request_id: String,
    provider_model_version: String,
    service_tier: Option<String>,
    finish_reason: String,
    upstream_ttft_ms: u32,
    downstream_latency_ms: u32,
}

/// The token cost a non-streamed `/v1/messages` call commits to its
/// rate-limit layers for `usage`.
fn messages_committed_tokens(usage: &aisix_gateway::UsageStats) -> u64 {
    crate::chat::cache_inclusive_total(
        u64::from(usage.upstream_total_tokens),
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.cache_creation_tokens,
        usage.cache_read_tokens,
    )
}

/// [`messages_committed_tokens`] for an attempt's recorded metrics.
fn messages_metrics_charge(metrics: &AnthropicUsageMetrics) -> aisix_ratelimit::TokenCharge {
    aisix_ratelimit::TokenCharge::new(
        crate::chat::cache_inclusive_total(
            u64::from(metrics.upstream_total_tokens),
            metrics.prompt_tokens,
            metrics.completion_tokens,
            metrics.cache_creation_tokens,
            metrics.cache_read_tokens,
        ),
        metrics.usage_estimated,
    )
}

impl AnthropicUsageMetrics {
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

/// Emit a UsageEvent for a `/v1/messages` request. Mirrors
/// `chat::emit_usage_event` but tagged `inbound_protocol = "anthropic"`
/// so the dashboard's Logs view can disambiguate the inbound SDK
/// from the upstream provider label.
///
/// Called from `messages()` once dispatch has produced a Response and
/// (for non-streaming) we know the token counts. Cross-provider
/// streaming calls invoke it from the stream completion callback after
/// observing the upstream chunks.
#[allow(clippy::too_many_arguments)]
fn emit_anthropic_usage_event(
    state: &ProxyState,
    // The request's snapshot, resolved by the caller (#941). Every event
    // names its OWN attempt's ProviderKey, so the row lookup stays here —
    // but it is now ONE lookup feeding both the wire attribution tags and
    // the `provider_key_name` metric label, which used to look it up twice.
    snap: &aisix_core::AisixSnapshot,
    // Resolved by the caller so the winning attempt's row is read ONCE for
    // both this event and the handler's `record` (#941 audit L2). The
    // failed-attempt and stream-end callers resolve their own.
    pk: &crate::usage_attr::ResolvedPk<'_>,
    // The wire this request actually went out on. Not derivable from the
    // key: one whose adapter is `openai` still speaks Anthropic when it
    // declares `apis.messages` and the request took that route verbatim,
    // and reporting the key's default would name a protocol the request
    // never used (AISIX-Cloud#1403).
    upstream_protocol: &'static str,
    request_id: &str,
    model_id: &str,
    api_key_id: &str,
    provider: &str,
    model: &str,
    metric_model: &str,
    upstream_model: &str,
    // The caller identity of the metric labels, including the readable
    // names (#890 req-3) resolved beside their ids.
    caller: crate::request_metrics::Caller<'_>,
    status_code: u16,
    elapsed: Duration,
    metrics: AnthropicUsageMetrics,
    client: &ClientContext,
    attempt: AttemptInfo,
    // Whether a guardrail refused this request — on the input hook before
    // dispatch, or on the output hook after the upstream answered. The
    // dashboard's "Guardrail blocks" view filters on exactly this bool, so
    // an unset one hides a 422 the caller definitely saw
    // (AISIX-Cloud#1428). Request-scoped like `guardrail_enforced_hits`
    // below, hence terminal-only.
    guardrail_blocked: bool,
    // The `{kind, hook}` set of guardrails that governed this request (#379).
    // Empty for the guardrail-free path and pre-resolution failures.
    applied_guardrails: Vec<AppliedGuardrail>,
    // Per-detector PII mask counts (#932), input + output merged. Detector
    // names only, never matched values. Empty = no redaction.
    redacted_entity_counts: crate::redact::RedactionCounts,
    // Monitor-mode guardrail observations (AISIX-Cloud#562), input +
    // output merged.
    guardrail_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    content: Option<CapturedContent>,
    // Whether this event ends the request (AISIX-Cloud#1279): the terminal
    // event carries the trace's SERVER + logical spans; a failed attempt's
    // event carries its own attempt span alone.
    terminal: bool,
    // Whether the work this event describes actually reached an upstream —
    // false for a pre-dispatch failure, whose `elapsed` is handler time.
    dispatched: bool,
    // The request's enforced-guardrail audit handle (AISIX-Cloud#1330).
    audit: &crate::usage_attr::GuardrailAudit,
) {
    // Per-PK telemetry attribution (#302 M17 / AISIX-Cloud#436).
    // Same shape as chat.rs's emit_usage_event — look up the
    // resolved ProviderKey from the live snapshot and copy its
    // `telemetry_tags` into wire fields. Empty `provider_key_id`
    // (pre-dispatch error path) bypasses the lookup → wire NULL.
    let tags = pk.telemetry_tags();
    let mut event = UsageEvent {
        request_id: request_id.to_string(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        model_id: model_id.to_string(),
        api_key_id: api_key_id.to_string(),
        // `model` is the client-sent alias on every call path
        // (AISIX-Cloud#790) — the group name for routed requests.
        requested_model: model.to_string(),
        prompt_tokens: metrics.prompt_tokens,
        completion_tokens: aisix_gateway::chat::recorded_completion_tokens(
            metrics.prompt_tokens,
            metrics.completion_tokens,
            metrics.reasoning_tokens,
            metrics.reasoning_folded_into_completion,
            metrics.upstream_total_tokens,
        ),
        reasoning_tokens: metrics.reasoning_tokens,
        total_tokens: metrics.upstream_total_tokens,
        cached_prompt_tokens: metrics.cached_prompt_tokens,
        cache_write_tokens: metrics.cache_write_tokens,
        modality_tokens: metrics.modality,
        cache_creation_ttl: metrics.cache_creation_ttl,
        cache_creation_tokens: metrics.cache_creation_tokens,
        cache_read_tokens: metrics.cache_read_tokens,
        usage_estimated: metrics.usage_estimated,
        estimated_counts: metrics.estimated_counts,
        upstream_latency_ms: crate::attempt::measured_ms(elapsed),
        downstream_latency_ms: metrics.downstream_latency_ms,
        status_code,
        provider_request_id: metrics.provider_request_id,
        provider_model_version: metrics.provider_model_version,
        service_tier: metrics.service_tier,
        finish_reason: metrics.finish_reason,
        upstream_ttft_ms: metrics.upstream_ttft_ms,
        inbound_protocol: "anthropic".to_string(),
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
        applied_guardrails,
        redacted_entity_counts,
        guardrail_monitor_hits,
        // Guardrails run once per REQUEST, not once per attempt, so only
        // the terminal event carries them — a superseded attempt would
        // otherwise repeat the same hit once per retry.
        guardrail_enforced_hits: crate::usage_attr::terminal_enforced_hits(terminal, audit),
        guardrail_scores: crate::usage_attr::terminal_guardrail_scores(terminal, audit),
        guardrail_bypassed_reason: crate::usage_attr::bypass_reason(audit),
        // Same rule, same reason.
        guardrail_blocked: terminal && guardrail_blocked,
        ..Default::default()
    };
    event.reasoning_unfolded_from_completion = metrics
        .completion_tokens
        .saturating_sub(event.completion_tokens);
    // Handler label "messages" — Anthropic /v1/messages inbound
    // path. Bucketed prometheus counter (#408).
    crate::usage_attr::apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
    crate::usage_attr::report_findings(&mut event, terminal, audit);
    let usage_model = crate::usage_attr::usage_event_model_label(snap, model);
    crate::usage_attr::emit_usage(
        state,
        snap,
        crate::operation::MESSAGES,
        event,
        crate::usage_attr::usage_attribution(&usage_model, pk),
        content.as_ref(),
        client.trace.as_ref(),
        terminal,
        dispatched,
    );
    // Cache-inclusive canonical total: Anthropic reports cache tokens as
    // counters separate from prompt_tokens, so prompt+completion undercounts
    // cached traffic (#995/#906). Shared by the LLM-usage total metric and the
    // by-client total (#1002) so the two can't drift.
    let total_tokens_all = total_tokens_with_cache(
        metrics.prompt_tokens,
        metrics.completion_tokens,
        metrics.cache_creation_tokens,
        metrics.cache_read_tokens,
    );
    // Covers streaming and non-streaming — every /v1/messages usage event
    // flows through here.
    crate::request_metrics::record_usage(
        state,
        "/v1/messages",
        caller,
        crate::request_metrics::Upstream {
            provider,
            model: metric_model,
            upstream_model,
            pk: pk.labels(),
            ..Default::default()
        },
        crate::request_metrics::Tokens {
            input: metrics.prompt_tokens,
            output: metrics.completion_tokens,
            total: total_tokens_all.min(u64::from(u32::MAX)) as u32,
            cached: metrics.cached_prompt_tokens,
            cache_read: metrics.cache_read_tokens,
            cache_creation: metrics.cache_creation_tokens,
            client_type: client.client_type(),
        },
    );
    if metrics.upstream_ttft_ms > 0 {
        let snap_for_labels = state.snapshot.load();
        let (bounded_model, bounded_upstream) = crate::usage_attr::metric_model_label_pair(
            &snap_for_labels,
            metric_model,
            upstream_model,
        );
        state.metrics.record_ttft(
            LatencyLabels {
                endpoint: "/v1/messages",
                model: bounded_model.as_ref(),
                provider,
                status: status_code,
                streaming: true,
                details: UsageLabels {
                    endpoint: "/v1/messages",
                    inbound_protocol: "anthropic",
                    upstream_protocol,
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
            Duration::from_millis(u64::from(metrics.upstream_ttft_ms)),
            Duration::from_millis(u64::from(metrics.downstream_latency_ms)),
        );
    }
}

// ─── Anthropic streaming usage parser (#245) ───────────────────────
//
// The Anthropic `/v1/messages` passthrough forwards the upstream SSE
// byte stream unchanged apart from the caller-facing `model` name. To
// recover token counts for telemetry without
// altering the bytes the client sees, `build_anthropic_passthrough_stream`
// wraps the byte stream: it appends each chunk to a frame buffer,
// extracts complete SSE events (delimited by a blank line), and parses
// their `data:` JSON to accumulate usage — then yields the *original*
// bytes unchanged. A Drop guard fires `on_complete` exactly once at
// end-of-stream OR on client-disconnect (mirroring chat.rs's
// `CompleteOnDrop`), so a streamed request always ships a UsageEvent.

/// Accumulated usage observed across an Anthropic SSE stream.
/// Sourced from `message_start` (input + cache tokens, id, model) and
/// `message_delta` (running output_tokens, stop_reason). All fields
/// default to zero / empty when the upstream never emits the
/// corresponding frame.
#[derive(Default)]
struct AnthropicStreamUsage {
    /// `true` once the upstream stream reached its end and nothing of it is
    /// held back any more. Not the same as "the response was forwarded in
    /// full": the relay may have dropped an unterminated frame it could not
    /// scan. Stays `false` when the consumer went away first — the generator
    /// is dropped at a suspension point and the tail never runs — which the
    /// telemetry closure reports as `499`.
    reached_end: bool,
    /// The upstream failure that ended the stream after its `200` went out:
    /// a transport error, a read timeout, or an in-band `error` event. The
    /// usage event reports it instead of a `200` or a `499`.
    failure: Option<crate::attempt::StreamFailure>,
    prompt_tokens: u32,
    completion_tokens: u32,
    cache_creation_tokens: u32,
    cache_creation_ttl: aisix_gateway::CacheCreationTtl,
    cache_read_tokens: u32,
    /// The thinking tokens among `completion_tokens`.
    reasoning_tokens: u32,
    /// True once a `message_start` or `message_delta` carried a numeric
    /// `input_tokens`.
    input_tokens_reported: bool,
    estimated_counts: aisix_obs::EstimatedCounts,
    /// True once a `message_delta` carried a numeric `output_tokens`.
    /// Without it, `completion_tokens` holds only the `message_start`
    /// placeholder floor (often 1) — the token-estimation fallback
    /// treats that floor as "missing" so an aborted stream estimates
    /// from the delivered text instead of recording the placeholder.
    output_tokens_from_delta: bool,
    /// True when `AnthropicStreamGuard::drop` filled any token counter
    /// from the local estimator (AISIX-Cloud#1074).
    usage_estimated: bool,
    provider_request_id: String,
    provider_model_version: String,
    service_tier: Option<String>,
    finish_reason: String,
    /// Attempt-scoped time to the upstream's first streamed frame,
    /// whatever its type — see `UsageEvent::upstream_ttft_ms`.
    upstream_ttft_ms: u32,
    /// Request-scoped time until the caller got its first response
    /// bytes. Trails `upstream_ttft_ms` by whatever the gateway did
    /// in between — most visibly a hold-back output guardrail.
    downstream_latency_ms: u32,
    /// Count of upstream byte-chunks actually delivered to the client
    /// (read by the Drop guard for the #419 cost-leak gate).
    chunks_delivered: u32,
    /// Assistant text accumulated from `content_block_start` /
    /// `content_block_delta` frames when an output guardrail or content
    /// capture consumes it; skipped (zero heap capacity) otherwise.
    response_text: String,
    skip_response_text: bool,
    /// The content block `response_text` last appended to. A delta of the
    /// same block continues its text with no separator, so a value split
    /// across deltas is scanned whole; a new block starts on a new line.
    response_text_block: Option<u64>,
    /// What the end-of-stream output guardrail reads, when a relay with no
    /// window scans the whole response: `response_text` with a tool call's
    /// input read by value (`ScanText::push_arguments`), which the content
    /// capture keeps as sent.
    scan_text: Option<crate::sse_window::ScanText>,
    /// Generated output (text + thinking + tool name/arguments)
    /// accumulated for the token-estimation fallback (AISIX-Cloud#1074).
    /// Separate from `response_text`, which belongs to the guardrail
    /// scan: the scan `take`s that buffer (so estimation would read "")
    /// and pads it with newline separators (which inflate per-frame
    /// counts). Bounded to `token_estimate::OUTPUT_ACCUMULATION_CAP`;
    /// never leaves the process.
    est_output_text: String,
    /// Per-detector PII mask counts applied to the held stream at release
    /// (#932). Merged with the input-side counts by the on_complete emit.
    redacted_entity_counts: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations made by the end-of-stream output
    /// check (AISIX-Cloud#562). Merged with the input-side hits by the
    /// on_complete emit.
    monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// Set when the end-of-stream output check refused the response and the
    /// held frames were dropped for a terminal `error` frame — or when the
    /// hold-back buffer overflowed and the stream failed closed. The stream
    /// had already committed its upstream tokens, so the event keeps them,
    /// but it must not read as a clean delivery (AISIX-Cloud#1428). Mirrors
    /// `chat::StreamCompletion::guardrail_blocked`.
    guardrail_blocked: bool,
    /// `response_text` is still withheld from the client, unmasked: a client
    /// that leaves now has received none of it.
    response_text_held: bool,
    /// The refusal that `guardrail_blocked` records; see
    /// [`crate::attempt::RecordsStreamRefusal`].
    refusal: Option<crate::attempt::StreamRefusal>,
}

impl crate::attempt::RecordsStreamRefusal for AnthropicStreamUsage {
    fn refusal_slots(&mut self) -> (&mut bool, &mut Option<crate::attempt::StreamRefusal>) {
        (&mut self.guardrail_blocked, &mut self.refusal)
    }
}

/// Fold one streamed chat tool-call delta into `calls`: a delta of a call
/// already seen (same `index`) appends its argument fragment to that call,
/// whose first delta may carry no `arguments` yet. A delta that cannot be
/// folded is kept as it came.
fn merge_tool_call_delta(calls: &mut Vec<Value>, tc: &Value) {
    let index = tc.get("index").and_then(Value::as_u64);
    let args = tc
        .get("function")
        .and_then(|f| f.get("arguments"))
        .and_then(Value::as_str);
    let function = index.zip(args).and_then(|(i, _)| {
        let call = calls
            .iter_mut()
            .find(|c| c.get("index").and_then(Value::as_u64) == Some(i))?
            .as_object_mut()?;
        call.entry("function")
            .or_insert_with(|| Value::Object(Default::default()))
            .as_object_mut()
    });
    match (function, args) {
        (Some(function), Some(args)) => match function
            .entry("arguments")
            .or_insert_with(|| Value::String(String::new()))
        {
            Value::String(joined) => joined.push_str(args),
            _ => calls.push(tc.clone()),
        },
        _ => calls.push(tc.clone()),
    }
}

/// The failure an Anthropic stream's in-band `error` event reports, if
/// `event` is one.
fn anthropic_stream_error(event: &Value) -> Option<aisix_gateway::BridgeError> {
    if event.get("type").and_then(Value::as_str) != Some("error") {
        return None;
    }
    let body = event.get("error").and_then(|e| {
        serde_json::from_value::<aisix_provider_anthropic::wire::AnthropicStreamErrorBody>(
            e.clone(),
        )
        .ok()
    });
    Some(match body {
        Some(body) => aisix_provider_anthropic::wire::stream_error_into_bridge_error(&body),
        // An error event whose body does not parse is still one.
        None => aisix_gateway::BridgeError::UpstreamInBand {
            status: None,
            message: "upstream reported an in-band stream error".to_string(),
            parsed: None,
            wire: aisix_gateway::UpstreamWire::Anthropic,
        },
    })
}

/// Update the accumulator from one parsed SSE `data:` JSON object.
/// Best-effort: unrecognised `type` values are ignored. The TTFT
/// measurement is driven by `attempt_started` and `first_token_seen`,
/// and is attempt-scoped — see `UsageEvent::upstream_ttft_ms`.
fn update_anthropic_usage(
    acc: &mut AnthropicStreamUsage,
    json: &Value,
    attempt_started: Instant,
    first_token_seen: &mut bool,
) {
    // First parsed frame of ANY type (`message_start` included) stops the
    // TTFT clock — the industry convention (LiteLLM, caller-side gateways),
    // so the figure matches external observers (AISIX-Cloud#1225).
    if !*first_token_seen {
        *first_token_seen = true;
        acc.upstream_ttft_ms = crate::attempt::measured_ms(attempt_started.elapsed());
        crate::attribution::note_upstream_first_frame();
    }
    match json.get("type").and_then(Value::as_str) {
        // Anthropic reports a failure inside a committed stream as an
        // in-band `error` event, forwarded to the caller as-is.
        Some("error") => {
            if let Some(err) = anthropic_stream_error(json) {
                crate::attempt::StreamFailure::record(&mut acc.failure, &err);
            }
        }
        Some("message_start") => {
            let msg = json.get("message");
            if let Some(usage) = msg.and_then(|m| m.get("usage")) {
                let usage = &*aisix_gateway::chat::anthropic_usage_with_iterations(usage);
                if let Some(tier) = aisix_gateway::chat::anthropic_usage_service_tier(usage) {
                    acc.service_tier = Some(tier);
                }
                if let Some(t) = usage.get("input_tokens").and_then(Value::as_u64) {
                    acc.prompt_tokens = acc.prompt_tokens.max(t as u32);
                    acc.input_tokens_reported = true;
                }
                // The split belongs to the count it came with.
                let created = usage
                    .get("cache_creation_input_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32;
                let ttl =
                    aisix_gateway::CacheCreationTtl::from_anthropic(usage.get("cache_creation"));
                if created > acc.cache_creation_tokens
                    || (created == acc.cache_creation_tokens && !ttl.is_empty())
                {
                    acc.cache_creation_tokens = created;
                    acc.cache_creation_ttl = ttl;
                }
                if let Some(t) = usage.get("cache_read_input_tokens").and_then(Value::as_u64) {
                    acc.cache_read_tokens = acc.cache_read_tokens.max(t as u32);
                }
                // message_start carries an initial output_tokens (often
                // 1); take it as a floor — message_delta supersedes with
                // the real total. max-wins guards against a provider that
                // double-emits or re-orders.
                if let Some(t) = usage.get("output_tokens").and_then(Value::as_u64) {
                    acc.completion_tokens = acc.completion_tokens.max(t as u32);
                }
            }
            if let Some(id) = msg.and_then(|m| m.get("id")).and_then(Value::as_str) {
                acc.provider_request_id = crate::usage_attr::sanitize_provider_response_id(id);
            }
            if let Some(m) = msg.and_then(|m| m.get("model")).and_then(Value::as_str) {
                acc.provider_model_version = m.to_string();
            }
        }
        Some("content_block_start") | Some("content_block_delta") => {
            // Accumulate assistant output for the end-of-stream output
            // guardrail (#448). text streams as `delta.text`; tool_use
            // streams its name in `content_block.{name,input}` on
            // content_block_start and its arguments as `delta.partial_json`
            // on input_json_delta — scan all of it.
            let index = json.get("index").and_then(Value::as_u64);
            if let Some(scan) = acc.scan_text.as_mut() {
                push_anthropic_scan_text(scan, json);
            }
            if !acc.skip_response_text {
                if let Some(delta) = json.get("delta") {
                    for key in ["text", "partial_json"] {
                        if let Some(t) = delta.get(key).and_then(Value::as_str) {
                            if !acc.response_text.is_empty()
                                && (index.is_none() || acc.response_text_block != index)
                            {
                                acc.response_text.push('\n');
                            }
                            acc.response_text.push_str(t);
                            acc.response_text_block = index;
                        }
                    }
                }
                if let Some(cb) = json.get("content_block") {
                    acc.response_text_block = None;
                    if let Some(name) = cb.get("name").and_then(Value::as_str) {
                        acc.response_text.push('\n');
                        acc.response_text.push_str(name);
                        acc.response_text_block = index;
                    }
                    if let Some(input) = cb.get("input") {
                        if !input.is_null() {
                            acc.response_text.push('\n');
                            acc.response_text.push_str(&input.to_string());
                            acc.response_text_block = index;
                        }
                    }
                }
            }
            // Token-estimation accumulator (AISIX-Cloud#1074): raw
            // concatenation (no separators — a separator per frame would
            // inflate the count), plus `thinking` deltas, which are
            // billed output but out of guardrail scope.
            push_anthropic_estimate_text(&mut acc.est_output_text, json);
        }
        Some("message_delta") => {
            if let Some(usage) = json.get("usage") {
                let usage = &*aisix_gateway::chat::anthropic_usage_with_iterations(usage);
                if let Some(tier) = aisix_gateway::chat::anthropic_usage_service_tier(usage) {
                    acc.service_tier = Some(tier);
                }
                if let Some(v) = usage.get("output_tokens") {
                    if let Some(t) = v.as_u64() {
                        acc.completion_tokens = acc.completion_tokens.max(t as u32);
                        acc.output_tokens_from_delta = true;
                    } else {
                        // PR #436 audit LOW-1: a `usage` object present but
                        // with a non-numeric `output_tokens` leaves
                        // completion_tokens at the message_start floor
                        // (often 1) — a silent under-count. Surface it so a
                        // wire-shape drift is visible to operators.
                        tracing::debug!(
                            output_tokens = %v,
                            "anthropic stream: message_delta usage.output_tokens \
                             is non-numeric; completion_tokens left at floor"
                        );
                    }
                }
                acc.reasoning_tokens =
                    acc.reasoning_tokens
                        .max(aisix_gateway::chat::anthropic_thinking_tokens(
                            usage.get("output_tokens_details"),
                        ));
                // AISIX-Cloud#952: newer Anthropic wire (and some relays)
                // report cumulative input/cache counts on message_delta —
                // for some backends that is the ONLY place they appear
                // (message_start ships no usable usage), which recorded
                // prompt_tokens=0. Harvest them here too, max-wins with
                // the message_start values (LiteLLM reads both frames).
                if let Some(t) = usage.get("input_tokens").and_then(Value::as_u64) {
                    acc.prompt_tokens = acc.prompt_tokens.max(t as u32);
                    acc.input_tokens_reported = true;
                }
                if let Some(t) = usage
                    .get("cache_creation_input_tokens")
                    .and_then(Value::as_u64)
                {
                    acc.cache_creation_tokens = acc.cache_creation_tokens.max(t as u32);
                }
                acc.cache_creation_ttl = acc.cache_creation_ttl.max_fieldwise(
                    &aisix_gateway::CacheCreationTtl::from_anthropic(usage.get("cache_creation")),
                );
                if let Some(t) = usage.get("cache_read_input_tokens").and_then(Value::as_u64) {
                    acc.cache_read_tokens = acc.cache_read_tokens.max(t as u32);
                }
            }
            if let Some(sr) = json
                .get("delta")
                .and_then(|d| d.get("stop_reason"))
                .and_then(Value::as_str)
            {
                acc.finish_reason = sr.to_string();
            }
        }
        _ => {}
    }
}

/// This endpoint's reading of a buffered Anthropic Messages body's usage
/// ([`anthropic_metrics_from_response_json`]), shared with passthrough routes
/// relaying the same envelope. `None` when the body carries no `usage`.
pub(crate) fn anthropic_usage_stats(body: &Value) -> Option<aisix_gateway::UsageStats> {
    let usage = body.get("usage")?;
    let m = anthropic_metrics_from_response_json(body);
    Some(aisix_gateway::UsageStats {
        reported: aisix_gateway::ReportedCounts {
            prompt: usage["input_tokens"].is_u64(),
            completion: usage["output_tokens"].is_u64(),
        },
        cache_creation_ttl: m.cache_creation_ttl,
        reasoning_tokens: m.reasoning_tokens,
        ..aisix_gateway::UsageStats::with_cache(
            m.prompt_tokens,
            m.completion_tokens,
            m.cache_creation_tokens,
            m.cache_read_tokens,
        )
    })
}

/// Append what one `content_block_*` event generated to the text a missing
/// completion count is estimated from.
fn push_anthropic_estimate_text(out: &mut String, event: &Value) {
    use crate::token_estimate::push_capped;
    if let Some(delta) = event.get("delta") {
        for key in ["text", "thinking", "partial_json"] {
            if let Some(t) = delta.get(key).and_then(Value::as_str) {
                push_capped(out, t);
            }
        }
    }
    if let Some(name) = event
        .get("content_block")
        .and_then(|cb| cb.get("name"))
        .and_then(Value::as_str)
    {
        push_capped(out, name);
    }
}

/// Drain every complete SSE frame from `buf`, updating `acc` and
/// appending the frame to `out` with the client-facing `model` restamped
/// onto `message_start`. A frame ends at the first blank line;
/// incomplete trailing bytes are left in `buf` for the next chunk. The
/// `data:` payload is parsed as JSON for the usage side; non-JSON or
/// non-`data` frames are skipped there and forwarded untouched.
///
/// `out` is what the client receives, so the relay forwards whole frames
/// rather than raw chunks: a value can only be spliced once the frame
/// carrying it has arrived in full. A frame is the SSE protocol's atomic
/// unit — every conforming parser buffers to the blank-line terminator
/// anyway — so holding a partial one back is not observable to a client,
/// and `buf` retains only that partial tail.
#[cfg(test)]
fn drain_anthropic_sse_frames(
    buf: &mut Vec<u8>,
    acc: &mut AnthropicStreamUsage,
    attempt_started: Instant,
    first_token_seen: &mut bool,
    client_facing_model: &str,
    out: &mut Vec<u8>,
) -> bool {
    drain_anthropic_sse_frames_sealed(
        buf,
        acc,
        attempt_started,
        first_token_seen,
        client_facing_model,
        out,
        None,
        &mut crate::answer_finish::AnswerFinish::single(client_facing_model),
    )
    .message_stop
}

/// The key and provider key a non-Claude Messages endpoint's reasoning
/// signatures are sealed for ([`aisix_provider_anthropic::seal_reasoning_blocks`]).
pub(crate) struct ReasoningSealer {
    key: aisix_gateway::reasoning_envelope::EnvelopeKey,
    provider_key: String,
}

impl ReasoningSealer {
    /// `None` for a Claude target and without a key: then the endpoint's
    /// own signatures reach the client as it sent them.
    fn for_target(
        state: &ProxyState,
        snapshot: &aisix_core::AisixSnapshot,
        model: &aisix_core::Model,
        platform: bool,
        provider_key: &str,
    ) -> Option<Self> {
        if crate::dispatch::messages_reach_claude(snapshot, model, platform) {
            return None;
        }
        Some(Self {
            key: crate::job_ids::envelope_key(state, snapshot)?,
            provider_key: provider_key.to_owned(),
        })
    }
}

/// What [`drain_anthropic_sse_frames_sealed`] met beside the frames it
/// forwarded.
struct DrainedFrames {
    message_stop: bool,
    /// An `error` event after the finished answer: it and whatever follows
    /// it are not forwarded.
    late_failure: bool,
}

/// [`drain_anthropic_sse_frames`] that also seals the reasoning signatures
/// and redacted data of the frames it forwards when `sealer` is set.
#[allow(clippy::too_many_arguments)]
fn drain_anthropic_sse_frames_sealed(
    buf: &mut Vec<u8>,
    acc: &mut AnthropicStreamUsage,
    attempt_started: Instant,
    first_token_seen: &mut bool,
    client_facing_model: &str,
    out: &mut Vec<u8>,
    sealer: Option<&ReasoningSealer>,
    finish: &mut crate::answer_finish::AnswerFinish,
) -> DrainedFrames {
    let mut message_stop = false;
    // Frames are read in place and their bytes dropped from `buf` once, at
    // the end: a chunk of many frames would otherwise shift its remainder
    // down once per frame.
    let mut taken = 0;
    while let Some(end) = aisix_gateway::sse::find_frame_end(&buf[taken..]) {
        let frame = buf[taken..taken + end].to_vec();
        taken += end;
        // The frame's WHOLE payload, not just its first `data:` line: this
        // is what feeds `response_text`, the text the end-of-stream output
        // guardrail scans, and a payload split over several `data:` lines
        // parses only once they are joined (#1100).
        if let Some(payload) = crate::redact::frame_payload(&frame) {
            if let Ok(mut json) = serde_json::from_str::<Value>(payload.trim()) {
                message_stop |= json.get("type").and_then(Value::as_str) == Some("message_stop");
                if anthropic_stream_error(&json).is_some_and(|e| finish.completes_despite(&e)) {
                    buf.clear();
                    return DrainedFrames {
                        message_stop,
                        late_failure: true,
                    };
                }
                if let Some(reason) = json
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(Value::as_str)
                {
                    finish.finished_with(0, reason);
                }
                update_anthropic_usage(acc, &json, attempt_started, first_token_seen);
                let sealed = sealer
                    .filter(|s| {
                        aisix_provider_anthropic::seal_reasoning_event(
                            &mut json,
                            &s.key,
                            &s.provider_key,
                        )
                    })
                    .and_then(|_| {
                        let data = serde_json::to_string(&json).ok()?;
                        // A payload the upstream split over several `data:`
                        // lines is rewritten as one frame of its own rather
                        // than relayed unsealed.
                        crate::model_echo::splice_sse_frame(&frame, |_| {
                            Some(data.clone().into_bytes())
                        })
                        .or_else(|| {
                            let event = json.get("type").and_then(Value::as_str)?;
                            Some(format!("event: {event}\ndata: {data}\n\n").into_bytes())
                        })
                    });
                if let Some(sealed) = sealed {
                    out.extend_from_slice(&sealed);
                    continue;
                }
            }
        }
        match crate::model_echo::restamp_sse_frame(
            &frame,
            client_facing_model,
            crate::model_echo::anthropic_message_model,
        ) {
            Some(rewritten) => out.extend_from_slice(&rewritten),
            None => out.extend_from_slice(&frame),
        }
    }
    buf.drain(..taken);
    DrainedFrames {
        message_stop,
        late_failure: false,
    }
}

/// Drop guard that fires `on_complete` exactly once with the
/// accumulated usage — on normal end-of-stream AND on client
/// disconnect (the async-stream generator drops at its suspension
/// point). Applies the #419 cost-leak gate: if no byte-chunk reached
/// the client, the completion-side counters are zeroed (the prompt was
/// processed upstream regardless, so `prompt_tokens` is kept).
struct AnthropicStreamGuard<F: FnOnce(AnthropicStreamUsage)> {
    slot: Option<(F, AnthropicStreamUsage)>,
    delivered: Arc<AtomicU32>,
    /// Fills token counters the upstream never reported: prompt from the
    /// captured request body, completion from the bounded `est_output_text`
    /// accumulator.
    estimate: crate::token_estimate::StreamEstimate,
}

impl<F: FnOnce(AnthropicStreamUsage)> AnthropicStreamGuard<F> {
    fn usage(&mut self) -> &mut AnthropicStreamUsage {
        &mut self
            .slot
            .as_mut()
            .expect("AnthropicStreamGuard accessed after take")
            .1
    }

    /// Count the estimate ahead on the estimation pool (see
    /// [`crate::token_estimate::CountedAhead`]), from the same inputs
    /// [`Self::complete`] will count.
    /// `frame_next` says a frame is about to be released, so it counts as
    /// delivered.
    async fn count_ahead(&mut self, frame_next: bool) {
        let delivered = self.delivered.load(Ordering::Relaxed);
        let delivered = if frame_next {
            delivered.max(1)
        } else {
            delivered
        };
        if let Some((_, usage)) = &self.slot {
            self.estimate
                .count_ahead(estimate_inputs(usage, delivered))
                .await;
        }
    }

    /// Complete the stream once, from the count ahead when it still fits
    /// and otherwise counting inline (Drop cannot wait).
    fn complete(&mut self) {
        if let Some((f, mut usage)) = self.slot.take() {
            if usage.response_text_held {
                usage.response_text.clear();
            }
            let delivered = self.delivered.load(Ordering::Relaxed);
            // A refused answer was generated in full, whether or not the
            // caller stayed for the frame that says so.
            let delivered = delivered.max(u32::from(usage.guardrail_blocked));
            settle_anthropic_usage(&mut usage, &mut self.estimate, delivered);
            f(usage);
        }
    }
}

/// A finished stream's record: the #419 gate, then the estimate of what the
/// upstream never reported.
fn settle_anthropic_usage(
    usage: &mut AnthropicStreamUsage,
    estimate: &mut crate::token_estimate::StreamEstimate,
    delivered: u32,
) {
    usage.chunks_delivered = delivered;
    if delivered == 0 {
        // No bytes crossed the wire (client aborted before the
        // first chunk). Don't bill the completion side; keep
        // prompt_tokens, and the cache counts Anthropic reports
        // beside it, per the "prompts always billed" industry
        // contract (#419 parity).
        usage.completion_tokens = 0;
        usage.reasoning_tokens = 0;
    }
    // Token-estimation fallback (AISIX-Cloud#1074), after the #419
    // gate. A floor-only completion count (message_start placeholder,
    // no message_delta) is treated as missing so an aborted stream
    // estimates from the delivered text; max() keeps the floor when
    // the estimate has nothing to add.
    if let Some(filled) = estimate.fill(estimate_inputs(usage, delivered)) {
        if filled.estimated {
            usage.prompt_tokens = filled.prompt_tokens;
            usage.completion_tokens = filled.completion_tokens.max(usage.completion_tokens);
            usage.usage_estimated = true;
            usage.estimated_counts = filled.counts;
        }
    }
}

/// This endpoint's reading of a stream a passthrough route relays.
pub(crate) struct MessagesStreamReader {
    usage: AnthropicStreamUsage,
    estimate: crate::token_estimate::StreamEstimate,
}

impl MessagesStreamReader {
    pub(crate) fn new(model: &str, request: bytes::Bytes) -> Self {
        let prompt = crate::token_estimate::PromptInput::AnthropicWire(request);
        Self {
            usage: AnthropicStreamUsage {
                skip_response_text: true,
                ..AnthropicStreamUsage::default()
            },
            estimate: crate::token_estimate::StreamEstimate::new(Some(
                crate::token_estimate::Estimator::new(model, prompt),
            )),
        }
    }
}

#[async_trait::async_trait]
impl crate::token_estimate::StreamReader for MessagesStreamReader {
    fn observe(&mut self, event: &Value) -> bool {
        // The route stamps the first frame itself.
        update_anthropic_usage(&mut self.usage, event, Instant::now(), &mut true);
        // Only this endpoint's own scan and capture read it.
        self.usage.response_text.clear();
        is_anthropic_stream_event(event)
    }

    fn reported(&self) -> bool {
        self.usage.input_tokens_reported
            || self.usage.output_tokens_from_delta
            || self.usage.prompt_tokens > 0
            || self.usage.completion_tokens > 0
    }

    async fn count_ahead(&mut self, delivered: bool) {
        self.estimate
            .count_ahead(estimate_inputs(&self.usage, u32::from(delivered)))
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
        settle_anthropic_usage(&mut self.usage, &mut self.estimate, u32::from(delivered));
        let u = self.usage;
        let usage = aisix_gateway::UsageStats {
            cache_creation_ttl: u.cache_creation_ttl,
            cache_creation_tokens: u.cache_creation_tokens,
            cache_read_tokens: u.cache_read_tokens,
            ..aisix_gateway::UsageStats::new(u.prompt_tokens, u.completion_tokens)
        };
        crate::token_estimate::AnswerRecord {
            charged_tokens: messages_committed_tokens(&usage),
            usage,
            usage_estimated: u.usage_estimated,
            estimated_counts: u.estimated_counts,
            provider_request_id: u.provider_request_id,
            provider_model_version: u.provider_model_version,
            finish_reason: u.finish_reason,
            service_tier: u.service_tier,
        }
    }
}

/// Whether `event` is one of a Messages stream's own, an in-band `error`
/// aside: that one names no answer.
pub(crate) fn is_anthropic_stream_event(event: &Value) -> bool {
    matches!(
        event.get("type").and_then(Value::as_str),
        Some(
            "message_start"
                | "message_delta"
                | "message_stop"
                | "content_block_start"
                | "content_block_delta"
                | "content_block_stop"
                | "ping"
        )
    )
}

/// What the passthrough stream's estimate counts, after the #419 gate.
fn estimate_inputs(
    usage: &AnthropicStreamUsage,
    delivered: u32,
) -> crate::token_estimate::EstimateInputs<'_> {
    let upstream_completion =
        (delivered > 0 && usage.output_tokens_from_delta).then_some(usage.completion_tokens);
    crate::token_estimate::EstimateInputs {
        upstream_prompt: (usage.input_tokens_reported || usage.prompt_tokens > 0)
            .then_some(usage.prompt_tokens),
        upstream_completion,
        output: (delivered > 0).then_some(usage.est_output_text.as_str()),
        // The output buffer only grows: its length identifies it.
        output_revision: 0,
    }
}

impl<F: FnOnce(AnthropicStreamUsage)> Drop for AnthropicStreamGuard<F> {
    fn drop(&mut self) {
        self.complete();
    }
}

/// Stream wrapper that counts delivered items (`poll_next ->
/// Ready(Some)`) into a shared atomic, read by the Drop guard for the
/// #419 cost-leak gate. Mirrors chat.rs's `DeliveryCounter`.
struct AnthropicDeliveryCounter<T> {
    inner: Pin<Box<dyn Stream<Item = T> + Send>>,
    delivered: Arc<AtomicU32>,
}

impl<T> Stream for AnthropicDeliveryCounter<T> {
    type Item = T;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(item)) => {
                self.delivered.fetch_add(1, Ordering::Relaxed);
                Poll::Ready(Some(item))
            }
            other => other,
        }
    }
}

/// Append `text` to the stream's content capture, bounded by `cap`.
fn capture_text(usage: &mut AnthropicStreamUsage, cap: Option<u32>, text: &str) {
    if let Some(cap) = cap {
        let room = (cap as usize).saturating_sub(usage.response_text.len());
        let mut cut = room.min(text.len());
        while !text.is_char_boundary(cut) {
            cut -= 1;
        }
        usage.response_text.push_str(&text[..cut]);
    }
}

/// The window channel of the content block frame `v` belongs to.
pub(crate) fn block_channel(v: &Value) -> String {
    v.get("index")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .to_string()
}

/// How a window hold reads an Anthropic-native frame: each content block's
/// text is a channel; thinking is reasoning, never scanned; a tool call's
/// name and arguments are scanned whole with every window.
fn anthropic_frame_class(v: &Value) -> crate::sse_window::FrameClass {
    use crate::sse_window::{FrameClass, ToolPiece};
    let key = block_channel(v);
    let str_at = |v: Option<&Value>, k: &str| {
        v.and_then(|v| v.get(k))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned()
    };
    match v.get("type").and_then(Value::as_str) {
        Some("content_block_delta") => {
            let delta = v.get("delta");
            match delta.and_then(|d| d.get("type")).and_then(Value::as_str) {
                Some("text_delta") => {
                    FrameClass::text(key, str_at(delta, "text"), &["delta", "text"])
                }
                Some("input_json_delta") => FrameClass::Tool(vec![ToolPiece::arguments(
                    key,
                    str_at(delta, "partial_json"),
                )]),
                Some("thinking_delta" | "signature_delta") => {
                    FrameClass::Reasoning(crate::held_content::anthropic_event_parts(v).reasoning)
                }
                _ => FrameClass::Other,
            }
        }
        Some("content_block_start") => {
            let block = v.get("content_block");
            match block.and_then(|b| b.get("type")).and_then(Value::as_str) {
                Some("text") => {
                    FrameClass::text(key, str_at(block, "text"), &["content_block", "text"])
                }
                Some("thinking" | "redacted_thinking") => {
                    FrameClass::Reasoning(crate::held_content::anthropic_event_parts(v).reasoning)
                }
                Some(_) if block.and_then(|b| b.get("name")).is_some() => {
                    let input = block
                        .and_then(|b| b.get("input"))
                        .filter(|i| !i.is_null() && i.as_object().is_none_or(|o| !o.is_empty()))
                        .map(Value::to_string)
                        .unwrap_or_default();
                    // The name, then the input, apart from each other and
                    // from the `input_json_delta`s keyed on the block.
                    FrameClass::Tool(vec![
                        ToolPiece::name(format!("{key}/start"), str_at(block, "name")),
                        ToolPiece::arguments(None, input),
                    ])
                }
                _ => FrameClass::Other,
            }
        }
        _ => FrameClass::Other,
    }
}

/// Wrap an Anthropic upstream byte stream so token usage is parsed
/// in-flight and `on_complete` fires once at end-of-stream (or
/// client-disconnect) with the accumulated counts. Bytes are forwarded
/// unchanged apart from the caller-facing `model` on `message_start`: the
/// client sees the upstream's own SSE wire shape, byte for byte, with that
/// one value spliced (see [`crate::model_echo`]).
///
/// Under a hold-back output policy the relay additionally WITHHOLDS bytes it
/// could not scan — an unterminated frame at EOF, or one that ran past the
/// frame cap. See the two arms below; on the live-forward path neither
/// applies and every byte is delivered.
#[allow(clippy::too_many_arguments)]
fn build_anthropic_passthrough_stream<S, F>(
    upstream: S,
    // Set when `upstream` ended on a read timeout rather than its own end.
    read_timeout: crate::stream_timeout::ReadTimeoutSignal,
    native_failure: Option<NativeFailure>,
    // Request clock — what the CALLER waited for
    // (`downstream_latency_ms`), spanning every earlier attempt.
    started: Instant,
    // Attempt clock — how the UPSTREAM behaved on this call
    // (`upstream_ttft_ms`).
    attempt_started: Instant,
    output_guardrail: Option<std::sync::Arc<aisix_guardrails::GuardrailChain>>,
    model_label: String,
    // When `Some`, the assembled `response_text` is preserved (not taken by the
    // guardrail scan) so the on_complete content capture can read it.
    content_cap: Option<u32>,
    // Token-estimation fallback context (AISIX-Cloud#1074); see
    // `AnthropicStreamGuard::estimator`.
    estimator: Option<crate::token_estimate::Estimator>,
    // Set for a non-Claude endpoint: its thinking signatures and redacted
    // data reach the client sealed for this provider key.
    sealer: Option<ReasoningSealer>,
    stream_tail: crate::stream_tail::StreamTail,
    on_complete: F,
) -> AnthropicDeliveryCounter<Result<Bytes, axum::BoxError>>
where
    S: Stream<Item = reqwest::Result<Bytes>> + Send + 'static,
    F: FnOnce(AnthropicStreamUsage) + Send + 'static,
{
    let delivered = Arc::new(AtomicU32::new(0));
    let delivered_for_drop = Arc::clone(&delivered);
    // #932 / #466-class: under a hold-back policy the passthrough buffers
    // the raw SSE bytes rather than forward them live: a block must keep
    // matched content off the wire entirely, and a mask can't be applied to
    // bytes already sent. See `anthropic_stream_hold_policy` for which
    // chains hold.
    let hold_policy = anthropic_stream_hold_policy(output_guardrail.as_deref());
    // A window policy releases the held frames window by window
    // (`crate::sse_window`); the others hold the whole response.
    let mut window = output_guardrail.as_ref().and_then(|chain| {
        let policy = aisix_guardrails::Guardrail::stream_output_policy(chain.as_ref());
        let chain: Arc<dyn aisix_guardrails::Guardrail> = chain.clone();
        crate::sse_window::FrameWindow::new(&chain, &policy, anthropic_frame_class)
    });
    // Masks the content capture's held text; records nothing on the request.
    let capture_chain = output_guardrail
        .as_ref()
        .filter(|_| content_cap.is_some())
        .map(|chain| chain.without_audit());
    // Recomputes masks already applied, to find the frames that repeat a
    // masked text; records nothing on the request.
    let quiet_chain = output_guardrail
        .as_ref()
        .filter(|_| window.is_some())
        .map(|chain| chain.without_audit());
    let window_synth = {
        let model_label = model_label.clone();
        move |text: String| aisix_gateway::ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: String::new(),
            model: model_label.clone(),
            message: aisix_gateway::ChatMessage::assistant(text),
            finish_reason: aisix_gateway::FinishReason::Stop,
            usage: aisix_gateway::UsageStats::new(0, 0),
            service_tier: None,
        }
    };
    let skip_response_text = output_guardrail.is_none() && content_cap.is_none();
    let wrapper = stream_tail.clone();
    let inner = async_stream::stream! {
        let mut guard = AnthropicStreamGuard {
            slot: Some((
                on_complete,
                AnthropicStreamUsage {
                    skip_response_text,
                    ..AnthropicStreamUsage::default()
                },
            )),
            delivered: delivered_for_drop,
            estimate: crate::token_estimate::StreamEstimate::new(estimator),
        };
        futures::pin_mut!(upstream);
        let mut buf: Vec<u8> = Vec::new();
        let mut first_token_seen = false;
        // A drained frame was `message_stop`; once it is forwarded (live, or
        // released from the hold-back buffer) the count runs ahead of it.
        let mut message_stop_seen = false;
        let mut finish = crate::answer_finish::AnswerFinish::single(&model_label);
        // The upstream failed after its finished answer: the response ends
        // here, on `message_stop`.
        let mut late_failure = false;
        // Whole-response hold-back buffer (BufferFull policies only).
        let mut held: Vec<u8> = Vec::new();
        let mut held_len = crate::held_content::HeldBytes::default();
        // `None` once the stream is live: no policy, or the cap was hit under
        // `on_buffer_exceeded: fail_open`.
        let mut hold = hold_policy;
        // What `held` holds (#513): content, which `max_buffer_bytes` caps
        // (the SSE/JSON envelope is not counted), and the raw bytes it
        // bounds too.
        let mut held_content = crate::held_content::HeldBuffer::default();
        // The cap was hit under a fail-closed policy.
        let mut overflowed = false;
        // The cap was hit under fail-open: `held` went out unscanned and the
        // rest of the response streams live, with no output scan.
        let mut released = false;
        // Live-forward with an output chain (monitor-only): a bounded copy of
        // the forwarded frames, so the end-of-stream check can judge the
        // slots the hold-back mask walk would rewrite (#1027). `None` once
        // it outgrows the cap; the check then falls back to the text.
        let mut live_copy: Option<Vec<u8>> =
            (hold_policy.is_none() && output_guardrail.is_some()).then(Vec::new);
        if output_guardrail.is_some() && window.is_none() {
            guard.usage().scan_text = Some(crate::sse_window::ScanText::default());
        }
        while let Some(item) = if late_failure { None } else { upstream.next().await } {
            if let Ok(bytes) = &item {
                // A native bridge rendered this error frame for the caller.
                // Record its typed cause before the SSE parser sees the bytes.
                if let Some(err) = native_failure.as_ref().and_then(|slot| slot.get()) {
                    if finish.completes_despite(err) {
                        late_failure = true;
                        break;
                    }
                    crate::attempt::StreamFailure::record(&mut guard.usage().failure, err);
                }
                // Accumulate, then drain every COMPLETE frame — restamped
                // with the caller's model name — into `forward`. The client
                // receives whole frames, never a partial one; `buf` keeps the
                // trailing remainder until its terminator arrives.
                buf.extend_from_slice(bytes);
                let mut forward: Vec<u8> = Vec::new();
                // Under a window the content capture is what goes out, not
                // what arrives.
                let arrived_from = guard.usage().response_text.len();
                let drained = drain_anthropic_sse_frames_sealed(
                    &mut buf,
                    guard.usage(),
                    attempt_started,
                    &mut first_token_seen,
                    &model_label,
                    &mut forward,
                    sealer.as_ref(),
                    &mut finish,
                );
                message_stop_seen |= drained.message_stop;
                late_failure = drained.late_failure;
                if window.is_some() && hold.is_some() {
                    guard.usage().response_text.truncate(arrived_from);
                }
                // Bound the frame buffer (PR #436 audit MEDIUM-2). The
                // happy path drains complete frames above, so `buf`
                // only retains a partial trailing frame — normally a
                // few hundred bytes. A malformed / hostile upstream
                // that streams bytes WITHOUT a blank-line terminator
                // would otherwise grow `buf` unboundedly (per-request
                // memory exhaustion).
                //
                // Under a hold-back policy those bytes fail closed, for the
                // same reason the EOF tail below does: an unterminated frame
                // never reached `drain_anthropic_sse_frames`, so it never fed
                // `response_text` and the output guardrail never saw it.
                // Releasing it with `held` after the scan would be a bypass,
                // and its size is not what makes it one.
                //
                // On the live-forward path there is no scan to bypass, so the
                // remainder goes downstream rather than being dropped or held
                // until OOM. Delivery is preserved — only that frame's usage
                // parse and model restamp are lost.
                if buf.len() > aisix_gateway::sse::MAX_SSE_FRAME_BYTES {
                    if hold.is_some() {
                        tracing::warn!(
                            guardrail_hook = "output",
                            buffered = buf.len(),
                            "streaming /v1/messages passthrough buffered an unterminated \
                             SSE frame past the cap; failing closed rather than releasing \
                             it unscanned",
                        );
                        guard.usage().record_refusal(None, Some(crate::error::TAG_UNSCANNABLE_BODY));
                        // `unscannable_body`, not `output_buffer_exceeded`:
                        // the frame is refused because it never reached the
                        // scan, not because of its size. The hold-back cap
                        // below keeps the size-based tag.
                        guard.count_ahead(true).await;
                        yield Ok(Bytes::from(guardrail_block_frame(None, Some(crate::error::TAG_UNSCANNABLE_BODY))));
                        return;
                    }
                    tracing::warn!(
                        buffered = buf.len(),
                        "anthropic stream: SSE frame buffer exceeded cap without a \
                         terminator; releasing it unparsed (usage parsing and model \
                         restamp skipped for the oversized frame)"
                    );
                    forward.append(&mut buf);
                }
                if let (Some(w), true) = (window.as_mut(), hold.is_some()) {
                    // Window: frames go out as each window scans clean.
                    let mut hits = Vec::new();
                    let mut bypass = String::new();
                    let (mut out, end) = w
                        .offer_all(&std::mem::take(&mut forward), &window_synth, &mut hits, &mut bypass)
                        .await;
                    guard.usage().monitor_hits.extend(hits);
                    crate::redact::merge_counts(&mut guard.usage().redacted_entity_counts, w.take_counts());
                    let sent_text = w.take_wire_text();
                    capture_text(guard.usage(), content_cap, &sent_text);
                    let mut refusal: Option<(Option<String>, Option<String>)> = None;
                    match end {
                        None => {}
                        Some(crate::sse_window::FrameEnd::Blocked { reason, guardrail_name, unavailable }) => {
                            tracing::warn!(
                                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                                guardrail_hook = "output",
                                model = %model_label,
                                reason = %reason,
                                "guardrail blocked streaming /v1/messages passthrough response (window)",
                            );
                            refusal = Some((guardrail_name, unavailable));
                        }
                        Some(crate::sse_window::FrameEnd::OverCap { max_buffer_bytes, fail_open: false, .. }) => {
                            tracing::warn!(
                                guardrail_name = output_guardrail.as_deref().and_then(|c| crate::guardrail_stream::output_buffer_owner(c)),
                                guardrail_hook = "output",
                                max_buffer_bytes,
                                "streaming /v1/messages passthrough exceeded hold-back cap; failing closed",
                            );
                            if let Some(chain) = output_guardrail.as_ref() {
                                aisix_guardrails::Guardrail::record_output_buffer_exceeded(chain.as_ref());
                            }
                            refusal = Some((None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned())));
                        }
                        Some(crate::sse_window::FrameEnd::OverCap { fail_open: true, rest, .. }) => {
                            // `on_buffer_exceeded: fail_open`: release what is
                            // held unscanned, with the masks a window member
                            // already decided for it, then stream the rest.
                            if let Some(chain) = output_guardrail.as_ref() {
                                crate::guardrail_stream::release_output_buffer_unscanned(chain.as_ref());
                            }
                            let held_text = w.held_text();
                            capture_text(guard.usage(), content_cap, &held_text);
                            let rest_text = w.text_of(&rest);
                            capture_text(guard.usage(), content_cap, &rest_text);
                            out.extend(w.release_unscanned(&rest));
                            hold = None;
                            released = true;
                        }
                    }
                    if !out.is_empty() {
                        if guard.usage().downstream_latency_ms == 0 {
                            guard.usage().downstream_latency_ms =
                                crate::attempt::measured_ms(started.elapsed());
                        }
                        if message_stop_seen {
                            guard.count_ahead(true).await;
                            // Some clients close the connection right here.
                            guard.usage().reached_end = refusal.is_none()
                                && window.as_ref().is_none_or(|w| !w.holds_frames());
                        }
                        yield Ok(Bytes::from(out));
                    }
                    if let Some((guardrail_name, unavailable)) = refusal {
                        guard.usage().record_refusal(guardrail_name.as_deref(), unavailable.as_deref());
                        guard.count_ahead(true).await;
                        yield Ok(Bytes::from(guardrail_block_frame(guardrail_name.as_deref(), unavailable.as_deref())));
                        return;
                    }
                    continue;
                }
                if let Some((max_hold, fail_open)) = hold {
                    // Hold-back: withhold the bytes until the end-of-stream
                    // scan clears (and masks) them.
                    held_content.hold(
                        crate::held_content::sse_frames(&forward, crate::held_content::anthropic_event),
                        forward.len(),
                    );
                    held.extend_from_slice(&forward);
                    held_len.set(held.len());
                    guard.usage().response_text_held = true;
                    if !held_content.exceeds(max_hold) {
                        continue;
                    }
                    if !fail_open {
                        overflowed = true;
                        break;
                    }
                    // `on_buffer_exceeded: fail_open`: release what is held
                    // unscanned and unmasked, then stream the rest live.
                    hold = None;
                    released = true;
                    if let Some(chain) = output_guardrail.as_ref() {
                        crate::guardrail_stream::release_output_buffer_unscanned(chain.as_ref());
                    }
                    forward = std::mem::take(&mut held);
                    held_len.clear();
                    guard.usage().response_text_held = false;
                }
                // Nothing completed yet — keep reading rather than yielding
                // an empty chunk.
                if forward.is_empty() {
                    continue;
                }
                if guard.usage().downstream_latency_ms == 0 {
                    guard.usage().downstream_latency_ms =
                        crate::attempt::measured_ms(started.elapsed());
                }
                keep_live_copy(&mut live_copy, &forward);
                if message_stop_seen {
                    guard.count_ahead(true).await;
                    // Some clients close the connection right here.
                    guard.usage().reached_end = true;
                    if output_guardrail.is_some() && !released {
                        stream_tail.terminal();
                    }
                }
                yield Ok(Bytes::from(forward));
                continue;
            }
            // An upstream error mid-stream is passed through; the
            // accumulator keeps whatever was captured before it. In
            // hold-back mode an Err lands here too: it is forwarded and
            // the held (unscanned) content is dropped — fail closed.
            if let Err(e) = &item {
                let err = crate::dispatch::reqwest_error_to_bridge(e, attempt_started);
                if finish.completes_despite(&err) {
                    late_failure = true;
                    break;
                }
                crate::attempt::StreamFailure::record(&mut guard.usage().failure, &err);
            }
            if let (Some(w), Some(chain), true) = (window.as_mut(), capture_chain.as_ref(), hold.is_some()) {
                let mut held = w.held_text();
                crate::redact::redact_captured_output(chain, &mut held);
                capture_text(guard.usage(), content_cap, &held);
            }
            // A whole-response hold sent nothing, so what the capture keeps
            // is the held text, masked by the chain's local rules, read off
            // the held frames.
            if let (true, None, Some(c)) = (hold.is_some(), window.as_ref(), capture_chain.as_ref()) {
                guard.usage().response_text.clear();
                guard.usage().response_text_held = false;
                // Text a member outside the gateway masks has not been
                // to it yet, so it stays out of the capture.
                if !c.masks_output_remotely() {
                    let mut text = crate::redact::anthropic_sse_text(&held);
                    crate::redact::redact_captured_output(c, &mut text);
                    capture_text(guard.usage(), content_cap, &text);
                }
            }
            guard.count_ahead(true).await;
            yield item.map_err(Into::into);
            if hold.is_some() {
                return;
            }
        }
        crate::attribution::note_upstream_stream_ended();
        // An answer the upstream stopped part-way through ends as a transport
        // failure does, once what it did send has gone out.
        let mut cut_short: Option<axum::BoxError> = None;
        if let Some(e) = read_timeout.fired() {
            if finish.completes_despite(&e) {
                late_failure = true;
            } else {
                crate::attempt::StreamFailure::record(&mut guard.usage().failure, &e);
                cut_short = Some(e.into());
            }
        }
        // An `error` event the upstream did not terminate is one all the same.
        late_failure |= crate::redact::frame_payload(&buf)
            .and_then(|payload| serde_json::from_str::<Value>(payload.trim()).ok())
            .and_then(|event| anthropic_stream_error(&event))
            .is_some_and(|err| finish.completes_despite(&err));
        if late_failure {
            // Whatever frame the upstream left unfinished gives way to the
            // one the client still waits for.
            buf.clear();
            if !message_stop_seen {
                buf.extend_from_slice(MESSAGE_STOP_FRAME);
            }
            guard.usage().reached_end = hold.is_none();
        }
        if let (Some(mut w), true) = (window.take(), hold.is_some()) {
            // A final frame the upstream never terminated is sealed and
            // offered like the rest; one that does not parse is dropped.
            let mut tail = std::mem::take(&mut buf);
            if !tail.is_empty() {
                if let Some(payload) = crate::redact::frame_payload(&tail) {
                    if let Ok(json) = serde_json::from_str::<Value>(payload.trim()) {
                        // The capture takes what goes out, not what arrives.
                        let arrived_from = guard.usage().response_text.len();
                        update_anthropic_usage(guard.usage(), &json, attempt_started, &mut first_token_seen);
                        guard.usage().response_text.truncate(arrived_from);
                    }
                }
                tail = crate::model_echo::restamp_sse_frame(
                    &tail,
                    &model_label,
                    crate::model_echo::anthropic_message_model,
                )
                .unwrap_or(tail);
                if let crate::redact::SseTailSeal::Dropped { dropped } =
                    crate::redact::seal_buffered_sse(&mut tail).tail
                {
                    tracing::warn!(
                        guardrail_hook = "output",
                        dropped,
                        "streaming /v1/messages passthrough ended on an SSE frame that \
                         could not be scanned; dropping it rather than releasing it past \
                         the output guardrail",
                    );
                }
            }
            let mut hits = Vec::new();
            let mut bypass = String::new();
            let (mut out, end) = w.offer_all(&tail, &window_synth, &mut hits, &mut bypass).await;
            // What the tail released goes out ahead of anything still held.
            let tail_text = w.take_wire_text();
            capture_text(guard.usage(), content_cap, &tail_text);
            guard.usage().monitor_hits.extend(hits);
            // Delivered unless something still has to go out.
            guard.usage().reached_end = out.is_empty() && !w.holds_frames();
            let mut refusal: Option<(Option<String>, Option<String>)> = match end {
                None => None,
                Some(crate::sse_window::FrameEnd::Blocked { reason, guardrail_name, unavailable }) => {
                    tracing::warn!(
                        guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                        guardrail_hook = "output",
                        model = %model_label,
                        reason = %reason,
                        "guardrail blocked streaming /v1/messages passthrough response (window)",
                    );
                    Some((guardrail_name, unavailable))
                }
                Some(crate::sse_window::FrameEnd::OverCap { fail_open: true, rest, .. }) => {
                    if let Some(chain) = output_guardrail.as_ref() {
                        crate::guardrail_stream::release_output_buffer_unscanned(chain.as_ref());
                    }
                    let held_text = w.held_text();
                    capture_text(guard.usage(), content_cap, &held_text);
                    let rest_text = w.text_of(&rest);
                    capture_text(guard.usage(), content_cap, &rest_text);
                    out.extend(w.release_unscanned(&rest));
                    released = true;
                    None
                }
                Some(crate::sse_window::FrameEnd::OverCap { .. }) => {
                    if let Some(chain) = output_guardrail.as_ref() {
                        aisix_guardrails::Guardrail::record_output_buffer_exceeded(chain.as_ref());
                    }
                    Some((None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned())))
                }
            };
            // End of the stream: each member scans what it has not, then the
            // segment pass masks the held frames as the hold-back release does.
            // An upstream failure with no output is the provider's answer,
            // and reaches the client as such.
            let judged = w.saw_output() || guard.usage().failure.is_none();
            if let (None, false, Some(chain), true) = (&refusal, released, output_guardrail.as_ref(), judged) {
                let rest = w.scan_rest(&window_synth).await;
                if rest.is_some() || w.holds_text() {
                    let (verdict, hits) =
                        rest.unwrap_or((aisix_guardrails::GuardrailVerdict::Allow, Vec::new()));
                    guard.usage().monitor_hits.extend(hits);
                    let (mut held, _held_share) = w.take_held_counted();
                    let original = held.clone();
                    let mut seg_counts = crate::redact::RedactionCounts::new();
                    let mut seg_hits = Vec::new();
                    let verdict = crate::redact::moderate_body(
                        chain.as_ref(),
                        crate::redact::Direction::Output,
                        None,
                        verdict,
                        &mut seg_counts,
                        &mut seg_hits,
                        |g| match crate::redact::redact_anthropic_sse(g, &held) {
                            Some((rewritten, counts)) => {
                                held = rewritten;
                                counts
                            }
                            None => crate::redact::RedactionCounts::new(),
                        },
                    )
                    .await;
                    guard.usage().monitor_hits.extend(seg_hits);
                    crate::redact::merge_counts(&mut guard.usage().redacted_entity_counts, seg_counts);
                    if let aisix_guardrails::GuardrailVerdict::Block { reason, guardrail_name, unavailable } = verdict {
                        tracing::warn!(
                            guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                            guardrail_hook = "output",
                            model = %model_label,
                            reason = %reason,
                            "guardrail blocked streaming /v1/messages passthrough response",
                        );
                        refusal = Some((guardrail_name, unavailable));
                    } else {
                        if let Some((rewritten, counts)) = crate::redact::redact_anthropic_sse(chain.as_ref(), &held) {
                            held = rewritten;
                            crate::redact::merge_counts(&mut guard.usage().redacted_entity_counts, counts);
                        }
                        let held = w.keep_frames(&original, held);
                        let mask = |t: &str| {
                            quiet_chain.as_ref().and_then(|c| {
                                aisix_guardrails::Guardrail::redact_output_text(c, t).map(|r| r.text)
                            })
                        };
                        let (bytes, text) = w.finish(&held, &mask);
                        out.extend(bytes);
                        capture_text(guard.usage(), content_cap, &text);
                    }
                } else {
                    let held = w.take_held();
                    let (bytes, _) = w.finish(&held, &|_| None);
                    out.extend(bytes);
                }
            } else if refusal.is_none() && !released {
                let held = w.take_held();
                let (bytes, _) = w.finish(&held, &|_| None);
                out.extend(bytes);
            }
            crate::redact::merge_counts(&mut guard.usage().redacted_entity_counts, w.take_counts());
            let sent_text = w.take_wire_text();
            capture_text(guard.usage(), content_cap, &sent_text);
            if !out.is_empty() {
                if guard.usage().downstream_latency_ms == 0 {
                    guard.usage().downstream_latency_ms =
                        crate::attempt::measured_ms(started.elapsed());
                }
                guard.count_ahead(true).await;
                guard.usage().reached_end = refusal.is_none();
                yield Ok(Bytes::from(out));
            }
            if let Some((guardrail_name, unavailable)) = refusal {
                guard.usage().record_refusal(guardrail_name.as_deref(), unavailable.as_deref());
                guard.count_ahead(true).await;
                yield Ok(Bytes::from(guardrail_block_frame(guardrail_name.as_deref(), unavailable.as_deref())));
                return;
            }
            guard.count_ahead(false).await;
            guard.complete();
            if let Some(err) = cut_short {
                yield Err(crate::passthrough_route::abort_relay(err).await);
            }
            return;
        }
        // A non-conformant upstream can end without terminating its last
        // frame. Those bytes were never forwarded (they are still the
        // partial tail).
        //
        // On the live-forward path, release them: the client is no worse off
        // than it was before this relay became frame-aligned, and truncating
        // a response over a missing terminator would be a regression.
        //
        // Under a hold-back policy, SEAL them: a fragment that parses is
        // completed with the terminator the upstream left off and held with
        // the rest, so both the block scan and the redaction pass read it as
        // an ordinary frame; one that does not parse is dropped, because
        // nothing can extract its text and releasing it after the output
        // check is exactly the bypass hold-back exists to prevent.
        if !overflowed && !buf.is_empty() {
            let tail = std::mem::take(&mut buf);
            // The upstream has ended, so this fragment is a final frame it
            // never terminated — complete, just missing its blank line. Parse
            // it like any other frame BEFORE the scan below runs, so its text
            // reaches `response_text` and the output guardrail actually sees
            // it. Then it is scanned content like everything else and can be
            // released, which is what keeps a provider that omits the last
            // terminator from losing its `message_stop` behind a guardrail.
            //
            // Its counts are as real as any other frame's, so read them
            // whether or not the fragment survives the seal below.
            if let Some(payload) = crate::redact::frame_payload(&tail) {
                if let Ok(json) = serde_json::from_str::<Value>(payload.trim()) {
                    update_anthropic_usage(
                        guard.usage(),
                        &json,
                        attempt_started,
                        &mut first_token_seen,
                    );
                }
            }
            if let Some((max_hold, fail_open)) = hold {
                // Scanned like every other frame — hold it with them, but
                // under the same size policy: this path reaches `held`
                // outside the loop, so without this the last frame could
                // carry the buffer past the cap the loop refuses at.
                let tail = crate::model_echo::restamp_sse_frame(
                    &tail,
                    &model_label,
                    crate::model_echo::anthropic_message_model,
                )
                .unwrap_or(tail);
                held_content.hold(
                    crate::held_content::sse_frames(&tail, crate::held_content::anthropic_event),
                    tail.len(),
                );
                held.extend_from_slice(&tail);
                held_len.set(held.len());
                guard.usage().response_text_held = true;
                if held_content.exceeds(max_hold) {
                    if fail_open {
                        hold = None;
                        released = true;
                        if let Some(chain) = output_guardrail.as_ref() {
                            crate::guardrail_stream::release_output_buffer_unscanned(chain.as_ref());
                        }
                        if guard.usage().downstream_latency_ms == 0 {
                            guard.usage().downstream_latency_ms =
                                crate::attempt::measured_ms(started.elapsed());
                        }
                        guard.usage().response_text_held = false;
                        yield Ok(Bytes::from(std::mem::take(&mut held)));
                        held_len.clear();
                    } else {
                        overflowed = true;
                    }
                }
            } else {
                // Restamp on the way out, for the same reason the `/v1/responses`
                // relay does: the upstream has ended, so this is a final frame it
                // never terminated rather than one still arriving.
                //
                // Note this is NOT the same as Anthropic's terminal frame. That
                // one is `message_stop` and carries no model — but an upstream
                // that dies part-way through leaves whatever frame it was
                // writing, and if that is `message_start` this restamp is the
                // only thing standing between the caller and the upstream id.
                let tail = crate::model_echo::restamp_sse_frame(
                    &tail,
                    &model_label,
                    crate::model_echo::anthropic_message_model,
                )
                .unwrap_or(tail);
                if guard.usage().downstream_latency_ms == 0 {
                    guard.usage().downstream_latency_ms =
                        crate::attempt::measured_ms(started.elapsed());
                }
                // The copy is walked frame by frame, so give the final frame
                // the terminator the upstream left off.
                keep_live_copy(&mut live_copy, &[tail.as_slice(), b"\n\n"].concat());
                if output_guardrail.is_some() && !released && cut_short.is_none() {
                    stream_tail.terminal();
                }
                yield Ok(Bytes::from(tail));
            }
        }
        // #1091/#1100: seal what will actually be released, before either
        // pass reads it. The block scan takes its text from the frames the
        // drain loop parsed, while the redaction pass walks the held bytes
        // as terminator-delimited frames — so anything the drain loop could
        // not parse was in `held` having been read by neither. Sealing
        // `held` whole (rather than the EOF fragment alone) is what makes
        // the two agree: an unterminated final frame that parses gets the
        // terminator its upstream left off, and a frame whose payload is
        // not one JSON document is cut, since nothing can mask it.
        // Hold-back overflow under a fail-closed policy: content that could
        // not be fully held to scan must not be released.
        if let (true, Some((max_hold, _))) = (overflowed, hold) {
            tracing::warn!(
                guardrail_name = output_guardrail.as_deref().and_then(|c| crate::guardrail_stream::output_buffer_owner(c)),
                guardrail_hook = "output",
                max_buffer_bytes = max_hold,
                "streaming /v1/messages passthrough exceeded hold-back cap; failing closed",
            );
            guard.usage().record_refusal(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED));
            if let Some(chain) = output_guardrail.as_ref() {
                aisix_guardrails::Guardrail::record_output_buffer_exceeded(chain.as_ref());
            }
            guard.count_ahead(true).await;
            yield Ok(Bytes::from(guardrail_block_frame(
                None,
                Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED),
            )));
            return;
        }
        let mut unscanned: Vec<String> = Vec::new();
        if hold.is_some() {
            let seal = crate::redact::seal_buffered_sse(&mut held);
            if let crate::redact::SseTailSeal::Dropped { dropped } = seal.tail {
                tracing::warn!(
                    guardrail_hook = "output",
                    dropped,
                    "streaming /v1/messages passthrough ended on an SSE frame that \
                     could not be scanned; dropping it rather than releasing it past \
                     the output guardrail",
                );
            }
            if !seal.excised.is_empty() {
                tracing::warn!(
                    guardrail_hook = "output",
                    frames = seal.excised.len(),
                    dropped = seal.excised_bytes,
                    "streaming /v1/messages passthrough carried SSE frames whose payload \
                     is not one JSON document; dropping them rather than releasing them \
                     past the output guardrail (their text is still scanned)",
                );
            }
            // When the cut took the ENTIRE response, dropping it silently
            // would hand the caller an empty 200 and no signal at all, and
            // nothing ever reached `response_text` for the scan below to read.
            // Refuse explicitly instead, the same shape the frame-cap arm above
            // uses. A `held` that was empty to begin with is an empty upstream
            // response, which only the scan below decides.
            if held.is_empty() && seal.cut_anything() {
                guard.usage().record_refusal(None, Some(crate::error::TAG_UNSCANNABLE_BODY));
                guard.count_ahead(true).await;
                yield Ok(Bytes::from(guardrail_block_frame(
                    None,
                    Some(crate::error::TAG_UNSCANNABLE_BODY),
                )));
                return;
            }
            unscanned = seal.excised;
        }
        // Upstream stream over: the answer is delivered unless it is still
        // held back. Record it before the scan below, which awaits a remote
        // provider and is a routine drop point for clients that close on the
        // terminal event.
        guard.usage().reached_end = hold.is_none() || held.is_empty();
        // End-of-stream output guardrail (#448): scan the accumulated
        // assistant text. On a block, emit a terminal Anthropic `error`
        // event. On the hold-back path (Window / BufferFull) nothing has
        // been forwarded yet, so a block keeps the matched content off the
        // wire entirely; on the live-forward path (EndOfStreamCheck) the
        // bytes were already forwarded verbatim and the error frame is the
        // trailing signal.
        let mut blocked = false;
        if let (Some(chain), false) = (output_guardrail.as_ref(), released) {
            // Live-forward is a chain that only observes: its check keeps no
            // one waiting for the end of the response.
            if hold.is_none() && cut_short.is_none() {
                stream_tail.over();
            }
            // Clone (not take) when content capture is on, so the assembled
            // response survives for the on_complete content capture below;
            // otherwise take it (nothing downstream reads it).
            let scan = guard.usage().scan_text.take();
            let mut text = match &scan {
                Some(scan) => scan.text().into_owned(),
                None if content_cap.is_some() => guard.usage().response_text.clone(),
                None => std::mem::take(&mut guard.usage().response_text),
            };
            // Live-forward (no hold) has no held frames to walk, so the
            // segment passes read what went out: the forwarded frames (#1027),
            // or the accumulated text and arguments once the copy outgrew its
            // bound. Read-only: those bytes are already gone.
            let live_frames = if hold.is_some() { None } else { live_copy.take() };
            // #1100: an excised frame is not released, but a forbidden
            // literal inside it must still block the response — the block
            // pass reads raw text, so it can scan a payload nothing could
            // parse. Appended to the scanned copy only: it never reached
            // the client, so it must not reach the captured content either.
            for payload in &unscanned {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(payload);
            }
            // Consulted with no text as well: a `custom` row decides for itself.
            // An upstream failure with no output is the provider's answer, and
            // reaches the client as such.
            if !text.is_empty() || guard.usage().failure.is_none() {
                let synth = aisix_gateway::ChatResponse { provider_fields: Default::default(), logprobs: None, more_choices: Vec::new(),
                    id: String::new(),
                    model: model_label.clone(),
                    message: aisix_gateway::ChatMessage::assistant(text),
                    finish_reason: aisix_gateway::FinishReason::Stop,
                    usage: aisix_gateway::UsageStats::new(0, 0),
                    service_tier: None,
                };
                // Over the held SSE bytes under a hold-back policy (a mask
                // rewrites them), otherwise over what the live relay
                // forwarded. Every holding chain is held
                // (`anthropic_stream_hold_policy`), so the live copy serves
                // monitor-mode members and the local kinds (#1027).
                let mut seg_counts = crate::redact::RedactionCounts::new();
                let mut seg_hits = Vec::new();
                let unreleased = unscanned
                    .iter()
                    .map(|t| aisix_guardrails::ScanSegment {
                        text: t.clone(),
                        role: aisix_guardrails::SegmentRole::ScanOnly,
                        in_latest_turn: true,
                        message: aisix_guardrails::MessageRef::default(),
                    })
                    .collect();
                let holding = hold.is_some();
                let screened = crate::redact::Screening {
                    chain: chain.as_ref(),
                    dir: crate::redact::Direction::Output,
                    model: None,
                    signed: Vec::new(),
                    unreleased,
                    joined: false,
                    redactions: &mut seg_counts,
                    monitor_hits: &mut seg_hits,
                }
                .run(
                    &mut (&mut held, synth),
                    |(held, synth), rewritten| {
                        if !rewritten {
                            return crate::redact::chat_response_whole_text(synth, false);
                        }
                        let mut lines = vec![anthropic_sse_scan_text(held)];
                        lines.extend(unscanned.iter().cloned());
                        lines.retain(|line| !line.is_empty());
                        crate::redact::WholeText::Response(std::borrow::Cow::Owned(
                            crate::guardrail_stream::synth_chat_response(
                                &synth.model,
                                lines.join("\n"),
                            ),
                        ))
                    },
                    |g, (held, _)| {
                        if holding {
                            return match crate::redact::redact_anthropic_sse(g, held) {
                                Some((rewritten, counts)) => {
                                    **held = rewritten;
                                    counts
                                }
                                None => crate::redact::RedactionCounts::new(),
                            };
                        }
                        if let Some(frames) = live_frames.as_deref() {
                            let _ = crate::redact::redact_anthropic_sse(g, frames);
                        } else if let Some(scan) = &scan {
                            scan.offer(g);
                        }
                        crate::redact::RedactionCounts::new()
                    },
                )
                .await;
                let verdict = screened.verdict;
                guard.usage().monitor_hits.extend(seg_hits);
                if screened.rewritten {
                    // The held bytes were masked — rebuild the content-capture
                    // accumulator from their text channels, or the exported
                    // content would carry what the client never saw (#932 ×
                    // AISIX-Cloud#947).
                    if let Some(cap) = content_cap {
                        let mut rebuilt = crate::redact::anthropic_sse_text(&held);
                        let mut cut = (cap as usize).min(rebuilt.len());
                        while cut < rebuilt.len() && !rebuilt.is_char_boundary(cut) {
                            cut += 1;
                        }
                        rebuilt.truncate(cut);
                        guard.usage().response_text = rebuilt;
                    }
                    crate::redact::merge_counts(
                        &mut guard.usage().redacted_entity_counts,
                        seg_counts,
                    );
                }
                if let aisix_guardrails::GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } = verdict
                {
                    tracing::warn!(
                        guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                        guardrail_hook = "output",
                        model = %model_label,
                        reason = %reason,
                        "guardrail blocked streaming /v1/messages passthrough response",
                    );
                    blocked = true;
                    guard.usage().record_refusal(guardrail_name.as_deref(), unavailable.as_deref());
                    let frame = guardrail_block_frame(guardrail_name.as_deref(), unavailable.as_deref());
                    guard.count_ahead(true).await;
                    yield Ok(Bytes::from(frame));
                }
            }
        }
        // Hold-back release (#932): the scan cleared, and masked the held
        // SSE bytes where a rule says so.
        if hold.is_some() && !blocked && !held.is_empty() {
            guard.count_ahead(true).await;
            if guard.usage().downstream_latency_ms == 0 {
                guard.usage().downstream_latency_ms =
                    crate::attempt::measured_ms(started.elapsed());
            }
            guard.usage().reached_end = true;
            guard.usage().response_text_held = false;
            yield Ok(Bytes::from(std::mem::take(&mut held)));
            held_len.clear();
        }
        // on_complete fires (delivery-gated); an early return or a
        // disconnect leaves it to the guard's Drop.
        guard.count_ahead(false).await;
        guard.complete();
        if let Some(err) = cut_short {
            yield Err(crate::passthrough_route::abort_relay(err).await);
        }
    };
    AnthropicDeliveryCounter {
        // Re-attach the request span: the body is polled after the
        // request-id middleware returns, so the end-of-stream
        // output-guardrail check would otherwise log without a
        // `request_id` (AISIX-Cloud#1060).
        inner: Box::pin(wrapper.wrap(crate::request_id::in_request_span(inner))),
        delivered,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_access_log(
    model: &str,
    provider: &str,
    api_key_id: &str,
    status: u16,
    latency: Duration,
    request_id: &str,
    // Winning attempt's provider response id; empty when unknown at this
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
    // user-perceived `latency` + final status plus a routing summary; the
    // per-attempt detail lives in telemetry.
    let summary = routing.access_log_summary();
    let target = crate::attribution::AccessLogTarget::current();
    crate::attribution::emit_access_log(AccessLog {
        method: "POST",
        path: "/v1/messages",
        status,
        latency,
        duration: latency,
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

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod stream_failure_tests {
    use super::*;

    #[test]
    fn a_repeated_message_start_never_lowers_a_count() {
        let mut usage = AnthropicStreamUsage::default();
        for (input, created, read) in [(100, 20, 30), (1, 2, 3)] {
            let event = serde_json::json!({"type": "message_start", "message": {"usage": {
                "input_tokens": input,
                "cache_creation_input_tokens": created,
                "cache_creation": {"ephemeral_1h_input_tokens": created},
                "cache_read_input_tokens": read,
            }}});
            update_anthropic_usage(&mut usage, &event, Instant::now(), &mut true);
        }
        // The same count without its split keeps the split already read.
        let event = serde_json::json!({"type": "message_start", "message": {"usage": {
            "cache_creation_input_tokens": 20,
        }}});
        update_anthropic_usage(&mut usage, &event, Instant::now(), &mut true);
        assert_eq!(usage.prompt_tokens, 100);
        assert_eq!(usage.cache_creation_tokens, 20);
        assert_eq!(usage.cache_read_tokens, 30);
        let first = serde_json::json!({"ephemeral_1h_input_tokens": 20});
        assert_eq!(
            usage.cache_creation_ttl,
            aisix_gateway::CacheCreationTtl::from_anthropic(Some(&first))
        );
    }

    /// Anthropic's in-band `error` event is the stream's failure, at the
    /// status its error type documents; one whose body does not parse is
    /// still one, just without a status of its own.
    #[test]
    fn an_in_band_error_event_is_recorded_even_when_its_body_does_not_parse() {
        let mut first_token_seen = false;
        let mut typed = AnthropicStreamUsage::default();
        let event = serde_json::json!({
            "type": "error",
            "error": {"type": "rate_limit_error", "message": "slow down"},
        });
        update_anthropic_usage(&mut typed, &event, Instant::now(), &mut first_token_seen);
        let failure = typed.failure.expect("a typed error event is a failure");
        assert_eq!(failure.status, 429);
        assert!(failure.error_message.contains("slow down"));

        let mut malformed = AnthropicStreamUsage::default();
        let event = serde_json::json!({"type": "error", "error": "not an object"});
        update_anthropic_usage(
            &mut malformed,
            &event,
            Instant::now(),
            &mut first_token_seen,
        );
        let failure = malformed
            .failure
            .expect("a malformed error event is still a failure");
        assert_eq!(failure.status, 502);
        assert_eq!(failure.error_class, "upstream_in_band");
    }
}

/// A streamed answer as the end-of-stream output guardrail reads it. Tool
/// calls are scanned too (parity with the non-streaming path), each call's
/// argument fragments joined so a value split across them is scanned whole.
#[derive(Default)]
struct StreamedAnswer {
    content: String,
    /// The client reads a refusal as text.
    refusal: String,
    tool_calls: Vec<Value>,
}

impl StreamedAnswer {
    fn push(&mut self, chunk: &aisix_gateway::ChatChunk) {
        self.content
            .push_str(chunk.delta.content.as_deref().unwrap_or_default());
        let refusal = chunk.delta.extra.get("refusal").and_then(Value::as_str);
        self.refusal.push_str(refusal.unwrap_or_default());
        for tc in chunk.delta.tool_calls.iter().flatten() {
            merge_tool_call_delta(&mut self.tool_calls, tc);
        }
    }

    fn into_response(
        self,
        synth: impl Fn(String) -> aisix_gateway::ChatResponse,
    ) -> aisix_gateway::ChatResponse {
        let mut resp = synth(self.content);
        let extra = &mut resp.message.extra;
        if !self.tool_calls.is_empty() {
            extra.insert("tool_calls".to_owned(), Value::Array(self.tool_calls));
        }
        if !self.refusal.is_empty() {
            extra.insert("refusal".to_owned(), self.refusal.into());
        }
        resp
    }
}

/// Add what an output guardrail reads of a `content_block_start` or
/// `content_block_delta` event to `scan`.
fn push_anthropic_scan_text(scan: &mut crate::sse_window::ScanText, json: &Value) {
    let block = json
        .get("index")
        .and_then(Value::as_u64)
        .map(|i| i.to_string());
    if let Some(delta) = json.get("delta") {
        if let Some(t) = delta.get("text").and_then(Value::as_str) {
            scan.push(block.as_deref(), t);
        }
        if let Some(t) = delta.get("partial_json").and_then(Value::as_str) {
            scan.push_arguments(block.as_deref(), t);
        }
    }
    if let Some(cb) = json.get("content_block") {
        if let Some(name) = cb.get("name").and_then(Value::as_str) {
            scan.push_name(name);
        }
        if let Some(input) = cb.get("input").filter(|i| !i.is_null()) {
            scan.push_arguments(None, &input.to_string());
        }
        if let Some(t) = cb.get("text").and_then(Value::as_str) {
            scan.push(block.as_deref(), t);
        }
    }
}

/// The text an output guardrail reads of the held Messages frames in `raw`.
fn anthropic_sse_scan_text(raw: &[u8]) -> String {
    let mut scan = crate::sse_window::ScanText::default();
    for payload in crate::redact::sse_frame_payloads(raw) {
        if let Ok(json) = serde_json::from_str::<Value>(payload.trim()) {
            if matches!(
                json["type"].as_str(),
                Some("content_block_start" | "content_block_delta")
            ) {
                push_anthropic_scan_text(&mut scan, &json);
            }
        }
    }
    scan.text().into_owned()
}

/// Each content block's text of a Messages response in order (text, tool name
/// and input, any other block's string values), tool-call ids and JSON framing
/// left out. Generated reasoning is out of the output-guardrail scope on every
/// `/v1/messages` path, so the two reasoning block types are not read.
fn anthropic_response_scan_text(body: &Value) -> String {
    let scannable: Vec<&Value> = body
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|b| {
            !matches!(
                b.get("type").and_then(Value::as_str),
                Some("thinking" | "redacted_thinking")
            )
        })
        .collect();
    aisix_gateway::tool_calls::blocks_scan_text(scannable)
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn native_stream_keeps_typed_failure_before_rendering_anthropic_sse() {
        use super::*;

        let diagnostic = "diagnostic marker";
        let frames = futures::stream::iter([Err(aisix_gateway::BridgeError::Transport(
            diagnostic.to_owned(),
        ))]);
        let answer = Upstream::Native(aisix_gateway::NativeMessages::Stream(Box::pin(frames)));
        let (_, frames, failure) = answer.into_sse();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let stream = build_anthropic_passthrough_stream(
            frames,
            Default::default(),
            failure,
            Instant::now(),
            Instant::now(),
            None,
            "model".into(),
            None,
            None,
            None,
            crate::stream_tail::StreamTail::new(&Default::default(), ()),
            move |usage| {
                let _ = tx.send(usage.failure);
            },
        );
        let mut output = stream.collect::<Vec<_>>().await;
        assert_eq!(output.len(), 1);
        let output = output.remove(0).unwrap();
        let output = std::str::from_utf8(&output).unwrap();
        assert!(output.contains("upstream stream failed"));
        assert!(!output.contains(diagnostic));
        let failure = rx.await.unwrap().unwrap();
        assert_eq!(failure.status, 502);
        assert_eq!(failure.error_class, "transport");
        assert_eq!(
            failure.error_message,
            format!("transport error: {diagnostic}")
        );
    }

    #[tokio::test]
    async fn a_platform_stream_failing_after_its_stop_reason_ends_on_message_stop() {
        use super::*;

        let finish = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":7}}\n\n";
        let frames = futures::stream::iter([
            Ok(Bytes::from_static(finish.as_bytes())),
            Err(aisix_gateway::BridgeError::Transport("reset".into())),
        ]);
        let (_, frames, failure) =
            Upstream::Native(aisix_gateway::NativeMessages::Stream(Box::pin(frames))).into_sse();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let stream = build_anthropic_passthrough_stream(
            frames,
            Default::default(),
            failure,
            Instant::now(),
            Instant::now(),
            None,
            "model".into(),
            None,
            None,
            None,
            crate::stream_tail::StreamTail::new(&Default::default(), ()),
            move |usage| {
                let _ = tx.send((usage.failure, usage.reached_end));
            },
        );
        let output: Vec<Bytes> = stream.map(Result::unwrap).collect().await;
        let expected = [finish.as_bytes(), MESSAGE_STOP_FRAME].concat();
        assert_eq!(output.concat(), expected);
        assert!(matches!(rx.await.unwrap(), (None, true)));
    }

    use aisix_core::resource::ResourceEntry;
    use aisix_core::snapshot::SnapshotHandle;
    use aisix_core::{AisixSnapshot, ApiKey, Model, ProxyConfig};
    use aisix_gateway::Hub;
    use aisix_provider_anthropic::AnthropicBridge;
    use axum::body::to_bytes;
    use axum::http::{Request, StatusCode};
    use axum::response::Response;
    use std::sync::Arc;
    use tower::ServiceExt;
    use wiremock::matchers::{header, method, path};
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
            max_connections_per_worker: 2048,
        }
    }

    const ANTHROPIC_PK_ID: &str = "11111111-1111-1111-1111-111111111111";
    const OPENAI_PK_ID: &str = "22222222-2222-2222-2222-222222222222";
    const GOOGLE_PK_ID: &str = "33333333-3333-3333-3333-333333333333";
    const DEEPSEEK_PK_ID: &str = "44444444-4444-4444-4444-444444444444";

    #[test]
    fn finish_reason_label_uses_wire_names() {
        use aisix_gateway::FinishReason;

        assert_eq!(super::finish_reason_label(&FinishReason::Stop), "stop");
        assert_eq!(super::finish_reason_label(&FinishReason::Length), "length");
        assert_eq!(
            super::finish_reason_label(&FinishReason::ContentFilter),
            "content_filter"
        );
        assert_eq!(
            super::finish_reason_label(&FinishReason::ToolCalls),
            "tool_calls"
        );
        assert_eq!(
            super::finish_reason_label(&FinishReason::Other("custom".into())),
            "custom"
        );
    }

    fn anthropic_model(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "anthropic",
                "model_name": "claude-3-5-haiku-20241022",
                "provider_key_id": "{ANTHROPIC_PK_ID}"
            }}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-1", m, 1)
    }

    fn openai_model(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "openai",
                "model_name": "gpt-4o",
                "provider_key_id": "{OPENAI_PK_ID}"
            }}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-2", m, 1)
    }

    fn anthropic_pk(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"anthropic-up","api_key":"sk-ant-test","api_base":"{api_base}","provider":"anthropic","adapter":"anthropic"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(ANTHROPIC_PK_ID, pk, 1)
    }

    fn openai_pk(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-openai-test","api_base":"{api_base}","provider":"openai","adapter":"openai"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(OPENAI_PK_ID, pk, 1)
    }

    fn new_snap_anthropic(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(anthropic_pk(api_base));
        snap
    }

    fn new_snap_openai(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(api_base));
        snap
    }

    fn apikey_entry(allowed: &[&str]) -> ResourceEntry<ApiKey> {
        let json = format!(
            r#"{{"key_hash": "8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891", "allowed_models": {}}}"#,
            serde_json::to_string(&allowed).unwrap()
        );
        let k: ApiKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("k-1", k, 1)
    }

    fn build_app(snap: AisixSnapshot) -> axum::Router {
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let handle = SnapshotHandle::new(snap);
        crate::build_router(crate::ProxyState::new(handle, hub, &cfg()).without_cache())
    }

    fn make_req(body: serde_json::Value) -> Request<axum::body::Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap()
    }

    fn anthropic_response() -> serde_json::Value {
        serde_json::json!({
            "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello!"}],
            "model": "claude-3-5-haiku-20241022",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 3}
        })
    }

    /// A `provider: "byo"` model whose ProviderKey carries
    /// `adapter: anthropic` fronts an Anthropic-protocol upstream, so
    /// `/v1/messages` must forward the caller's body verbatim just like it
    /// does for the catalog vendor. Branching on the vendor id instead sent
    /// it through the cross-provider bridge, which re-encodes the body from
    /// the normalized form and silently drops caller-owned fields — here
    /// `cache_control`, whose loss changes both prompt-cache behavior and
    /// what the upstream bills.
    #[tokio::test]
    async fn byo_model_on_the_anthropic_adapter_passes_the_body_through() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "sk-byo"))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_response()))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        let pk_json = format!(
            r#"{{"display_name":"byo-anthropic","api_key":"sk-byo","api_base":"{}","provider":"byo","adapter":"anthropic"}}"#,
            upstream.uri()
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&pk_json).unwrap();
        snap.provider_keys
            .insert(ResourceEntry::new(ANTHROPIC_PK_ID, pk, 1));
        let model_json = format!(
            r#"{{"display_name":"byo-claude","provider":"byo","model_name":"claude-sonnet-4-5","provider_key_id":"{ANTHROPIC_PK_ID}"}}"#
        );
        let m: Model = serde_json::from_str(&model_json).unwrap();
        snap.models.insert(ResourceEntry::new("m-1", m, 1));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "byo-claude",
                "max_tokens": 100,
                "system": [{
                    "type": "text",
                    "text": "long shared preamble",
                    "cache_control": {"type": "ephemeral", "ttl": "5m"}
                }],
                "messages": [{"role": "user", "content": "Hello"}]
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        assert_eq!(received[0].url.path(), "/v1/messages");
        let sent: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(sent["model"], "claude-sonnet-4-5");
        assert_eq!(
            sent["system"][0]["cache_control"],
            serde_json::json!({"type": "ephemeral", "ttl": "5m"}),
            "the caller's cache_control must reach the upstream unchanged"
        );
    }

    #[tokio::test]
    async fn happy_path_non_streaming_returns_anthropic_response() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "sk-ant-test"))
            .and(header("anthropic-version", "2023-06-01"))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_response()))
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "claude-haiku",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 100
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["type"], "message");
        assert_eq!(v["role"], "assistant");
    }

    #[tokio::test]
    async fn model_field_is_rewritten_to_upstream_name() {
        let upstream = MockServer::builder().start().await;
        // Expect upstream receives "claude-3-5-haiku-20241022" (no prefix).
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_response()))
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("my-claude"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "my-claude",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Verify mock received the request (meaning the model field was
        // rewritten and the call was forwarded).
        upstream.verify().await;
    }

    // ─── /v1/messages × Anthropic passthrough × RequestOverrides ──────
    //
    // The four override primitives the OpenAI bridge applies on every
    // outbound chat request (param_renames / param_constraints /
    // default_body_fields / default_headers) must apply identically on
    // the Anthropic passthrough path too. These tests boot a mock
    // upstream that strict-matches the EXPECTED outbound body shape /
    // header after each override is applied — if the override silently
    // no-ops the matcher rejects the request and wiremock 404s, which
    // surfaces as a non-200 status here.
    //
    // Issue refs: ai-gateway#335 (`apply_param_constraints` not wired
    // on /v1/messages), ai-gateway#337 (same gap for
    // `apply_request_headers`). Same site / same fix covers
    // `param_renames` and `default_body_fields`.

    /// Build an Anthropic ProviderKey JSON with the given request
    /// override block. Mirrors `anthropic_pk` plus a `request: {...}`
    /// field that round-trips through serde.
    fn anthropic_pk_with_request_overrides(
        api_base: &str,
        request_overrides: serde_json::Value,
    ) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = serde_json::json!({
            "display_name": "anthropic-up",
            "api_key": "sk-ant-test",
            "api_base": api_base,
            "request": request_overrides,
        });
        let pk: aisix_core::ProviderKey = serde_json::from_value(json).unwrap();
        ResourceEntry::new(ANTHROPIC_PK_ID, pk, 1)
    }

    fn new_snap_anthropic_with_overrides(
        api_base: &str,
        request_overrides: serde_json::Value,
    ) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(anthropic_pk_with_request_overrides(
                api_base,
                request_overrides,
            ));
        snap
    }

    #[tokio::test]
    async fn anthropic_passthrough_applies_param_renames() {
        // ai-gateway#335 / #337 root cause: messages.rs bypassed the
        // override apply pipeline. This test verifies the rename
        // primitive now fires on outbound. mock-llm matcher is
        // strict on body — the rename MUST be applied or wiremock
        // returns 404.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(wiremock::matchers::body_partial_json(
                serde_json::json!({"max_tokens_to_sample": 100}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_response()))
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic_with_overrides(
            &upstream.uri(),
            serde_json::json!({
                "param_renames": {"max_tokens": "max_tokens_to_sample"}
            }),
        );
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "claude-haiku",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "rename must rewrite max_tokens → max_tokens_to_sample on outbound"
        );
    }

    #[tokio::test]
    async fn anthropic_passthrough_clamps_temperature_via_param_constraints() {
        // ai-gateway#335: caller temperature 0.9 with override max 0.5
        // must arrive upstream as 0.5. The mock body matcher strict-
        // checks temperature == 0.5 — wiremock 404s on mismatch.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(wiremock::matchers::body_partial_json(
                serde_json::json!({"temperature": 0.5}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_response()))
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic_with_overrides(
            &upstream.uri(),
            serde_json::json!({
                "param_constraints": {"temperature_max": 0.5}
            }),
        );
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "claude-haiku",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
            "temperature": 0.9
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "temperature must clamp from 0.9 to 0.5 on outbound"
        );
    }

    #[tokio::test]
    async fn anthropic_passthrough_fills_default_body_fields_when_caller_omits() {
        // ai-gateway#335 sibling: caller omits top_p, override
        // populates it on outbound.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(wiremock::matchers::body_partial_json(
                serde_json::json!({"top_p": 0.9}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_response()))
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic_with_overrides(
            &upstream.uri(),
            serde_json::json!({
                "default_body_fields": {"top_p": 0.9}
            }),
        );
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "claude-haiku",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "missing top_p must be filled with override default 0.9"
        );
    }

    #[tokio::test]
    async fn anthropic_passthrough_injects_default_headers() {
        // ai-gateway#337: operator-injected custom header reaches
        // upstream. Strict header matcher on wiremock surfaces a 404
        // on miss.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-tenant-id", "acme-prod-42"))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_response()))
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic_with_overrides(
            &upstream.uri(),
            serde_json::json!({
                "default_headers": {"x-tenant-id": "acme-prod-42"}
            }),
        );
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "claude-haiku",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "operator-injected x-tenant-id header must reach upstream"
        );
    }

    #[tokio::test]
    async fn anthropic_passthrough_default_headers_cannot_overwrite_x_api_key() {
        // `default_headers` is a fallback, never an override: the
        // bridge fills `x-api-key` before the merge, so an operator
        // entry of the same name is declined and the PK's secret stays
        // the auth value upstream sees. (Putting the CALLER's own
        // credential there is what `forward_client_headers` is for.)
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            // Strict: must match the PK's secret, NOT the override value.
            .and(header("x-api-key", "sk-ant-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_response()))
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic_with_overrides(
            &upstream.uri(),
            serde_json::json!({
                "default_headers": {"x-api-key": "sk-attacker-hijack"}
            }),
        );
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "claude-haiku",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "reserved x-api-key header must NOT be overwritten by default_headers"
        );
    }

    #[tokio::test]
    async fn unauthenticated_request_returns_401() {
        let snap = new_snap_anthropic("http://unused");
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"claude-haiku","messages":[],"max_tokens":10}"#,
            ))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        // Anthropic envelope: 401 → authentication_error (#336).
        assert_anthropic_error_envelope(resp, StatusCode::UNAUTHORIZED, "authentication_error")
            .await;
    }

    #[tokio::test]
    async fn forbidden_model_returns_403() {
        let snap = new_snap_anthropic("http://unused");
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["other-model"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "claude-haiku",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        // Anthropic envelope: 403 → permission_error (#336).
        assert_anthropic_error_envelope(resp, StatusCode::FORBIDDEN, "permission_error").await;
    }

    #[tokio::test]
    async fn unknown_model_returns_404() {
        let snap = new_snap_anthropic("http://unused");
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "nonexistent",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        // Anthropic envelope: 404 → not_found_error (#336).
        assert_anthropic_error_envelope(resp, StatusCode::NOT_FOUND, "not_found_error").await;
    }

    /// Cross-provider path: client speaks Anthropic protocol but the
    /// resolved Model points at an OpenAI upstream. The handler now
    /// translates Anthropic body → ChatFormat, dispatches through the
    /// OpenAi bridge, and re-encodes the OpenAI response as
    /// Anthropic-shape JSON (`{type:"message", role:"assistant",
    /// content:[{type:"text",...}], stop_reason, usage}`).
    #[tokio::test]
    async fn non_anthropic_model_dispatches_through_bridge_and_returns_anthropic_shape() {
        use aisix_provider_openai::OpenAiBridge;

        let upstream = MockServer::builder().start().await;
        // Mock an OpenAI /chat/completions response. The proxy will
        // translate it back to Anthropic shape on the way out.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-XYZ",
                "object": "chat.completion",
                "created": 1_715_000_000_u64,
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello from GPT!"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("my-claude-alias"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let app = crate::build_router(crate::ProxyState::new(handle, hub, &cfg()).without_cache());

        // Anthropic-shape inbound body.
        let body = serde_json::json!({
            "model": "my-claude-alias",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

        // Anthropic-shape envelope.
        assert_eq!(v["type"], "message");
        assert_eq!(v["role"], "assistant");
        assert_eq!(
            v["model"], "my-claude-alias",
            "echoes operator alias, not upstream id"
        );
        assert_eq!(v["content"][0]["type"], "text");
        assert_eq!(v["content"][0]["text"], "Hello from GPT!");
        assert_eq!(
            v["stop_reason"], "end_turn",
            "OpenAI 'stop' → Anthropic 'end_turn'"
        );
        assert_eq!(v["usage"]["input_tokens"], 7);
        assert_eq!(v["usage"]["output_tokens"], 3);
    }

    /// Claude Code system turns retain their role and position on a
    /// custom Chat Completions endpoint by default.
    #[tokio::test]
    async fn non_anthropic_model_preserves_instruction_position_in_messages() {
        use aisix_provider_openai::OpenAiBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_partial_json(serde_json::json!({
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "system", "content": "respond in French"},
                    {"role": "user", "content": "hello again"},
                ]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-XYZ",
                "object": "chat.completion",
                "created": 1_715_000_000_u64,
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Bonjour!"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("my-claude-alias"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let app = crate::build_router(crate::ProxyState::new(handle, hub, &cfg()).without_cache());

        let body = serde_json::json!({
            "model": "my-claude-alias",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "respond in French"},
                {"role": "user", "content": "hello again"},
            ],
            "max_tokens": 100
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["type"], "message");
        assert_eq!(v["content"][0]["text"], "Bonjour!");
    }

    /// Streaming variant: the client asks for SSE; we translate
    /// OpenAI delta chunks to Anthropic message_start /
    /// content_block_delta / message_stop events.
    #[tokio::test]
    async fn non_anthropic_model_streams_anthropic_sse_events() {
        use aisix_provider_openai::OpenAiBridge;

        let upstream = MockServer::builder().start().await;
        // OpenAI-style SSE stream with two content deltas + a done marker.
        let sse = "\
data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1715000000,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1715000000,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hel\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1715000000,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("my-claude-alias"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let app = crate::build_router(crate::ProxyState::new(handle, hub, &cfg()).without_cache());

        let body = serde_json::json!({
            "model": "my-claude-alias",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
            "stream": true,
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(axum::http::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("text/event-stream"),
        );
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let body = String::from_utf8(bytes.to_vec()).unwrap();

        // Anthropic-shape SSE event sequence.
        assert!(
            body.contains("event: message_start"),
            "missing message_start in:\n{body}"
        );
        assert!(body.contains("event: content_block_start"));
        assert!(body.contains("event: content_block_delta"));
        assert!(body.contains("\"text\":\"hel\""));
        assert!(body.contains("\"text\":\"lo\""));
        assert!(body.contains("event: content_block_stop"));
        assert!(body.contains("event: message_delta"));
        assert!(body.contains("\"stop_reason\":\"end_turn\""));
        assert!(body.contains("event: message_stop"));
    }

    #[tokio::test]
    async fn non_anthropic_streaming_records_anthropic_usage_event_with_ttft() {
        use aisix_obs::UsageSink;
        use aisix_provider_openai::OpenAiBridge;

        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"cmpl-359\",\"object\":\"chat.completion.chunk\",\"created\":1715000000,\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-359\",\"object\":\"chat.completion.chunk\",\"created\":1715000000,\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":13,\"completion_tokens\":4,\"total_tokens\":17}}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_delay(std::time::Duration::from_millis(20))
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("my-claude-alias"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "my-claude-alias",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
            "stream": true,
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let streamed = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(streamed.contains("event: message_stop"));

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage event sender dropped");
        assert_eq!(event.inbound_protocol, "anthropic");
        assert_eq!(event.prompt_tokens, 13);
        assert_eq!(event.completion_tokens, 4);
        assert_eq!(event.provider_request_id, "cmpl-359");
        assert_eq!(event.provider_model_version, "gpt-4o-2024-08-06");
        assert_eq!(event.finish_reason, "stop");
        assert!(
            event.upstream_ttft_ms > 0,
            "streaming /v1/messages telemetry must record TTFT"
        );
        assert!(rx.try_recv().is_err(), "usage event should be emitted once");
    }

    /// A native stream that never reports usage estimates its prompt from the
    /// request: 3 per message + "user" + "hi" + 3 reply priming.
    #[tokio::test]
    async fn estimates_prompt_when_native_stream_omits_usage() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let sse = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-haiku\",\"content\":[]}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));

        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 100,
                "stream": true,
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        to_bytes(resp.into_body(), 65536).await.unwrap();

        let event = tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage event sender dropped");
        assert_eq!(event.prompt_tokens, 8);
        assert!(event.usage_estimated);
    }

    #[tokio::test]
    async fn upstream_error_returns_502() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(500).set_body_string("internal error"))
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "claude-haiku",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        // 5xx upstream → 502 BadGateway → api_error per Anthropic
        // SDK ErrorType literal (#336).
        assert_anthropic_error_envelope(resp, StatusCode::BAD_GATEWAY, "api_error").await;
    }

    /// /v1/messages must emit the Anthropic-shape error envelope
    /// `{type:"error", error:{type, message}}` on every error site —
    /// closes #336. The pre-#336 OpenAI-shape envelope on /v1/messages
    /// made the Claude SDK fall through to a generic exception that
    /// dumped the entire body to the message field, losing the
    /// structured error context that drives retry / fallback logic.
    ///
    /// Inner `error.type` follows the Anthropic SDK's `ErrorType`
    /// literal (NOT the OpenAI envelope's DP-stable taxonomy) so
    /// customers branching on `e.body['error']['type']` against
    /// Anthropic-canonical strings stay portable. See
    /// `crate::error::anthropic_kind_from_status` for the
    /// ecosystem-aligned status→type mapping.
    /// Strict envelope-shape helper used across every error-path
    /// test below — keeps regression coverage tight against a flip
    /// back to OpenAI shape (audit HIGH-2).
    async fn assert_anthropic_error_envelope(
        resp: Response,
        expected_status: StatusCode,
        expected_kind: &str,
    ) -> serde_json::Value {
        assert_eq!(resp.status(), expected_status);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let env: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            env["type"], "error",
            "top-level discriminator must be \"error\""
        );
        assert_eq!(
            env["error"]["type"], expected_kind,
            "inner error.type must follow Anthropic SDK ErrorType literal"
        );
        assert!(env["error"]["message"].is_string());
        assert!(
            env["error"].get("code").is_none(),
            "OpenAI-only field `code` must be absent"
        );
        assert!(
            env["error"].get("param").is_none(),
            "OpenAI-only field `param` must be absent"
        );
        env
    }

    #[tokio::test]
    async fn upstream_5xx_emits_anthropic_envelope_api_error() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(500).set_body_string("engine internal panic"))
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "claude-haiku",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        // 5xx upstream → 502 BadGateway via Bridge collapse; status
        // maps to `api_error` per Anthropic SDK ErrorType literal.
        let env = assert_anthropic_error_envelope(resp, StatusCode::BAD_GATEWAY, "api_error").await;
        // The caller receives the upstream's own message.
        assert_eq!(env["error"]["message"], "engine internal panic");
    }

    #[tokio::test]
    async fn unknown_model_emits_anthropic_envelope_not_found_error() {
        let snap = new_snap_anthropic("http://unused");
        snap.apikeys.insert(apikey_entry(&["claude-haiku"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "claude-haiku",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_anthropic_error_envelope(resp, StatusCode::NOT_FOUND, "not_found_error").await;
    }

    #[tokio::test]
    async fn missing_model_field_returns_400() {
        let snap = new_snap_anthropic("http://unused");
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        // 400 Bad Request — `model` field missing. Anthropic
        // envelope: 400 → invalid_request_error (#336).
        assert_anthropic_error_envelope(resp, StatusCode::BAD_REQUEST, "invalid_request_error")
            .await;
    }

    // ─── Cross-protocol matrix (Anthropic inbound × non-Anthropic) ─

    fn gemini_model(name: &str) -> ResourceEntry<Model> {
        let cfg = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "google",
                "model_name": "gemini-2.0-flash",
                "provider_key_id": "{GOOGLE_PK_ID}"
            }}"#
        );
        ResourceEntry::new("m-3", serde_json::from_str(&cfg).unwrap(), 1)
    }

    fn deepseek_model(name: &str) -> ResourceEntry<Model> {
        let cfg = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "deepseek",
                "model_name": "deepseek-chat",
                "provider_key_id": "{DEEPSEEK_PK_ID}"
            }}"#
        );
        ResourceEntry::new("m-4", serde_json::from_str(&cfg).unwrap(), 1)
    }

    fn gemini_pk(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"gemini-up","api_key":"ya29-test","api_base":"{api_base}","provider":"google","adapter":"openai"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(GOOGLE_PK_ID, pk, 1)
    }

    fn deepseek_pk(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"deepseek-up","api_key":"sk-deepseek","api_base":"{api_base}","provider":"deepseek","adapter":"openai"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(DEEPSEEK_PK_ID, pk, 1)
    }

    fn new_snap_gemini(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(gemini_pk(api_base));
        snap
    }

    fn new_snap_deepseek(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(deepseek_pk(api_base));
        snap
    }

    /// (Anthropic inbound) × (Gemini upstream). Anthropic body comes
    /// in, the gateway translates → ChatFormat, dispatches via the
    /// Gemini bridge (OpenAi-compat wire), translates the response
    /// back to Anthropic JSON. Together with the OpenAI-upstream test
    /// above this proves the cross-provider path works for every
    /// non-Anthropic Bridge in the workspace.
    #[tokio::test]
    async fn matrix_anthropic_in_gemini_upstream_non_streaming() {
        use aisix_provider_openai::OpenAiBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-gemini",
                "object": "chat.completion",
                "created": 1_715_000_000_u64,
                "model": "gemini-2.0-flash",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello from Gemini!"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap_gemini(&upstream.uri());
        snap.models.insert(gemini_model("my-claude-via-gemini"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_family(
            aisix_core::Adapter::Anthropic,
            Arc::new(AnthropicBridge::new()),
        );
        hub.register_family(aisix_core::Adapter::Openai, Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let app = crate::build_router(crate::ProxyState::new(handle, hub, &cfg()).without_cache());

        let body = serde_json::json!({
            "model": "my-claude-via-gemini",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(v["type"], "message");
        assert_eq!(v["model"], "my-claude-via-gemini");
        assert_eq!(v["content"][0]["text"], "Hello from Gemini!");
        assert_eq!(v["stop_reason"], "end_turn");
        assert_eq!(v["usage"]["input_tokens"], 8);
        assert_eq!(v["usage"]["output_tokens"], 4);
    }

    /// AISIX-Cloud#1405: `/v1/messages` in front of an OpenAI-compatible
    /// upstream that reports a prompt-cache hit. Pre-fix the hit was
    /// dropped on BOTH exits — the client's Anthropic `usage` and the
    /// UsageEvent that drives Logs/billing — so the whole 68k prompt
    /// billed at the uncached rate and no cache detail existed to
    /// reconcile against the provider's own bill.
    ///
    /// The numbers are the reporter's: MiniMax M3 behind an
    /// OpenAI-compatible provider, addressed by the Claude CLI.
    #[tokio::test]
    async fn messages_openai_upstream_cache_hit_reaches_client_and_usage_event() {
        use aisix_obs::UsageSink;
        use aisix_provider_openai::OpenAiBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "chatcmpl-cache-test",
                "model": "MiniMax-M3",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 68_274,
                    "completion_tokens": 497,
                    "total_tokens": 68_771,
                    "prompt_tokens_details": {"cached_tokens": 60_000}
                }
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("tencent-minimax-m3"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_family(
            aisix_core::Adapter::Anthropic,
            Arc::new(AnthropicBridge::new()),
        );
        hub.register_family(aisix_core::Adapter::Openai, Arc::new(OpenAiBridge::new()));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = crate::build_router(
            crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
                .without_cache()
                .with_usage_sink(UsageSink::new(tx)),
        );

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "tencent-minimax-m3",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 100
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();

        // Client side: Anthropic semantics — input_tokens excludes the
        // cache read, which gets its own counter.
        assert_eq!(v["usage"]["input_tokens"], 8_274);
        assert_eq!(v["usage"]["cache_read_input_tokens"], 60_000);
        assert_eq!(v["usage"]["output_tokens"], 497);
        assert!(
            v["usage"].get("cache_creation_input_tokens").is_none(),
            "an OpenAI upstream reports no cache write — never fabricate one"
        );

        // Telemetry side: the upstream's OWN shape, so this call bills
        // identically whether OpenAI or Anthropic protocol addressed it,
        // and cp-api's `prompt - cached` split stays correct.
        let event = rx.recv().await.expect("usage event was never emitted");
        assert_eq!(event.prompt_tokens, 68_274);
        assert_eq!(event.cached_prompt_tokens, 60_000);
        assert_eq!(event.completion_tokens, 497);
        // The cache hit is a SUBSET of prompt_tokens, so the Anthropic-shape
        // additive counters stay 0 and the total is not double-counted.
        assert_eq!(event.cache_read_tokens, 0);
        assert_eq!(event.cache_creation_tokens, 0);
        assert_eq!(
            crate::usage_attr::total_tokens_with_cache(
                event.prompt_tokens,
                event.completion_tokens,
                event.cache_creation_tokens,
                event.cache_read_tokens,
            ),
            68_771
        );
    }

    /// Streaming half of the above: the cache hit rides the trailing
    /// `include_usage` frame, so the closing `message_delta` is the only
    /// place the client can learn it.
    #[tokio::test]
    async fn messages_openai_upstream_cache_hit_streams_and_reaches_usage_event() {
        use aisix_obs::UsageSink;
        use aisix_provider_openai::OpenAiBridge;
        use futures::StreamExt;

        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"chatcmpl-cache-test\",\"model\":\"MiniMax-M3\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"chatcmpl-cache-test\",\"model\":\"MiniMax-M3\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: {\"id\":\"chatcmpl-cache-test\",\"model\":\"MiniMax-M3\",\"choices\":[],\"usage\":{\"prompt_tokens\":68274,\"completion_tokens\":497,\"total_tokens\":68771,\"prompt_tokens_details\":{\"cached_tokens\":60000}}}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("tencent-minimax-m3"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_family(
            aisix_core::Adapter::Anthropic,
            Arc::new(AnthropicBridge::new()),
        );
        hub.register_family(aisix_core::Adapter::Openai, Arc::new(OpenAiBridge::new()));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = crate::build_router(
            crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
                .without_cache()
                .with_usage_sink(UsageSink::new(tx)),
        );

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "tencent-minimax-m3",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 100,
                "stream": true
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let mut stream = resp.into_body().into_data_stream();
        let mut bytes = Vec::new();
        while let Some(chunk) = stream.next().await {
            bytes.extend_from_slice(&chunk.unwrap());
        }
        let sse_out = String::from_utf8(bytes).unwrap();
        let closing = sse_out
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
            .find(|v| v["type"] == "message_delta")
            .expect("closing message_delta emitted");
        assert_eq!(closing["usage"]["input_tokens"], 8_274);
        assert_eq!(closing["usage"]["cache_read_input_tokens"], 60_000);
        assert_eq!(closing["usage"]["output_tokens"], 497);

        let event = rx.recv().await.expect("usage event was never emitted");
        assert_eq!(event.prompt_tokens, 68_274);
        assert_eq!(event.cached_prompt_tokens, 60_000);
        assert_eq!(event.completion_tokens, 497);
        assert_eq!(event.cache_read_tokens, 0);
    }

    /// (Anthropic inbound) × (DeepSeek upstream).
    #[tokio::test]
    async fn matrix_anthropic_in_deepseek_upstream_non_streaming() {
        use aisix_provider_openai::OpenAiBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-deepseek",
                "model": "deepseek-chat",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello from DeepSeek!"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 6, "completion_tokens": 5, "total_tokens": 11}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap_deepseek(&upstream.uri());
        snap.models.insert(deepseek_model("my-claude-via-ds"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_family(
            aisix_core::Adapter::Anthropic,
            Arc::new(AnthropicBridge::new()),
        );
        hub.register_family(aisix_core::Adapter::Openai, Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let app = crate::build_router(crate::ProxyState::new(handle, hub, &cfg()).without_cache());

        let body = serde_json::json!({
            "model": "my-claude-via-ds",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(v["type"], "message");
        assert_eq!(v["content"][0]["text"], "Hello from DeepSeek!");
    }

    /// (Anthropic inbound) × (Anthropic upstream) × (streaming).
    /// The existing happy-path covers non-streaming passthrough; this
    /// one pins that the SSE byte stream from the Anthropic upstream
    /// is forwarded verbatim — the typed events stay typed, no
    /// translation layer in between.
    #[tokio::test]
    async fn matrix_anthropic_in_anthropic_upstream_streaming() {
        let upstream = MockServer::builder().start().await;
        let sse = "\
event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_01\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-3-5-haiku-20241022\",\"stop_reason\":null,\"usage\":{\"input_tokens\":5,\"output_tokens\":0}}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("my-claude"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "my-claude",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
            "stream": true,
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        // Verbatim Anthropic typed events on the way out (passthrough,
        // not re-encoded by AnthropicSseEncoder).
        assert!(body.contains("event: message_start"));
        assert!(body.contains("event: content_block_delta"));
        assert!(body.contains("\"text\":\"hi\""));
        assert!(body.contains("event: message_stop"));
    }

    /// Issue #245 (dp-blocker): the Anthropic passthrough STREAMING
    /// path must record the upstream-billed token counts on the
    /// UsageEvent — parity with the OpenAI streaming fix (#225/#196).
    /// Pre-fix this path forwarded raw bytes and emitted
    /// `prompt_tokens=0 completion_tokens=0`, so every streaming
    /// /v1/messages request billed as zero. This test drives a
    /// realistic Anthropic SSE response (input_tokens in
    /// `message_start`, running output_tokens in `message_delta`) and
    /// asserts the emitted UsageEvent carries the real counts, plus
    /// the response bytes still pass through unchanged apart from the
    /// caller-facing `model` name.
    #[tokio::test]
    async fn anthropic_passthrough_streaming_records_usage_from_sse_frames() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // Canonical Anthropic streaming wire shape:
        // - message_start carries usage.input_tokens (+ cache fields)
        //   and the message id / model
        // - message_delta carries the running usage.output_tokens and
        //   the terminal stop_reason
        let sse = "\
event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stream_245\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-3-5-haiku-20241022\",\"stop_reason\":null,\"usage\":{\"input_tokens\":37,\"cache_creation_input_tokens\":4,\"cache_read_input_tokens\":9,\"output_tokens\":1}}}\n\n\
event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello there\"}}\n\n\
event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":52}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    // Small delay so TTFT measurement is non-zero.
                    .set_delay(std::time::Duration::from_millis(20))
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("my-claude"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "my-claude",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
            "stream": true,
        });
        // The access-log line goes out with the terminal usage event now
        // (AISIX-Cloud#1571), so it is captured for the same request.
        let capture = crate::test_log::Capture::install();
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Bytes pass through unchanged apart from the caller-facing
        // `model` name — the client still sees the exact
        // Anthropic SSE wire shape.
        let streamed =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        assert!(streamed.contains("event: message_start"));
        assert!(streamed.contains("\"text\":\"hello there\""));
        assert!(streamed.contains("event: message_stop"));

        // The UsageEvent must carry the real upstream counts (#245).
        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("streaming /v1/messages must emit a UsageEvent (#245)")
            .expect("usage event sender dropped");
        assert_eq!(event.inbound_protocol, "anthropic");
        assert_eq!(
            event.prompt_tokens, 37,
            "prompt_tokens must mirror message_start usage.input_tokens",
        );
        assert_eq!(
            event.completion_tokens, 52,
            "completion_tokens must mirror message_delta usage.output_tokens (running total)",
        );
        assert_eq!(
            event.cache_creation_tokens, 4,
            "cache_creation_tokens from message_start",
        );
        assert_eq!(
            event.cache_read_tokens, 9,
            "cache_read_tokens from message_start",
        );
        assert_eq!(event.provider_request_id, "msg_stream_245");
        assert_eq!(event.provider_model_version, "claude-3-5-haiku-20241022");
        assert_eq!(event.finish_reason, "end_turn");
        assert_eq!(event.status_code, 200);
        assert!(
            event.upstream_ttft_ms > 0,
            "streaming /v1/messages telemetry must record TTFT",
        );
        assert!(rx.try_recv().is_err(), "usage event should be emitted once");

        // AISIX-Cloud#1571: the line is written beside that event, so its
        // token columns have to be the total the row bills. On this path
        // `prompt_tokens` EXCLUDES the two cache dimensions, so a line that
        // summed only the two visible columns would report 89 where the row
        // bills 102 — and the two are supposed to be one record.
        let line = capture.only("a streamed /v1/messages call");
        assert_eq!(line.status(), 200);
        assert_eq!(
            line.num("total_tokens"),
            Some(u64::from(
                event.prompt_tokens
                    + event.completion_tokens
                    + event.cache_creation_tokens
                    + event.cache_read_tokens
            )),
            "the line and the row must agree on what the request cost",
        );
        assert_eq!(line.num("total_tokens"), Some(102));
        assert_eq!(
            line.field("provider_request_id").as_deref(),
            Some("msg_stream_245")
        );
    }

    /// AISIX-Cloud#952: relay backends that ship NO usage on
    /// `message_start` (id/model present) and report cumulative
    /// input/cache counts only on the terminal `message_delta`. Pre-fix
    /// the emitted UsageEvent carried prompt_tokens=0 (stored as NULL by
    /// cp-api, shown as 0 in the dashboard).
    #[tokio::test]
    async fn anthropic_passthrough_streaming_harvests_input_tokens_from_message_delta() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let sse = "\
event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"gen_01REPRO952\",\"role\":\"assistant\",\"content\":[],\"model\":\"mco-5\",\"stop_reason\":null}}\n\n\
event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n\
event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":11504,\"cache_creation_input_tokens\":4,\"cache_read_input_tokens\":9,\"output_tokens\":136}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("my-claude"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "my-claude",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 200,
            "stream": true,
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        to_bytes(resp.into_body(), 65536).await.unwrap();

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("streaming /v1/messages must emit a UsageEvent")
            .expect("usage event sender dropped");
        assert_eq!(
            event.prompt_tokens, 11504,
            "input_tokens reported only on message_delta must be harvested (#952)",
        );
        assert_eq!(event.completion_tokens, 136);
        assert_eq!(event.cache_creation_tokens, 4);
        assert_eq!(event.cache_read_tokens, 9);
        assert_eq!(event.provider_request_id, "gen_01REPRO952");
        assert_eq!(event.provider_model_version, "mco-5");
    }

    /// A frame whose data line is not splice-able JSON forwards verbatim
    /// rather than being corrupted or dropped — the restamp is best-effort
    /// by design, and losing one frame's model name beats mangling a stream.
    #[test]
    fn restamp_leaves_unparseable_frames_alone() {
        use crate::model_echo::{anthropic_message_model, restamp_sse_frame};

        for frame in [
            &b"data: not json at all\n\n"[..],
            &b"data: {\"message\":{\"model\":\n\n"[..],
            &b"data:\n\n"[..],
            &b"event: ping\n\n"[..],
        ] {
            assert!(
                restamp_sse_frame(frame, "gw-alias", anthropic_message_model).is_none(),
                "no rewrite for {:?}",
                String::from_utf8_lossy(frame),
            );
        }
    }

    /// A bare `\r` ends a line too. A CR-framed upstream is framed as it
    /// arrives, read for usage, and restamped, and its bytes reach the
    /// client in their own framing.
    #[test]
    fn only_a_message_stop_event_marks_the_end_not_text_naming_it() {
        use super::{drain_anthropic_sse_frames, AnthropicStreamUsage};

        let drain = |frames: &[u8]| {
            let mut buf = frames.to_vec();
            drain_anthropic_sse_frames(
                &mut buf,
                &mut AnthropicStreamUsage::default(),
                std::time::Instant::now(),
                &mut false,
                "gw-alias",
                &mut Vec::new(),
            )
        };
        assert!(!drain(
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"event: message_stop\"}}\n\n"
        ));
        assert!(drain(
            b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        ));
    }

    /// Draining a chunk of many frames is linear in its bytes: shifting the
    /// remainder of `buf` down once per frame would move ~n²/2 bytes here,
    /// terabytes, where reading in place takes about a second unoptimised.
    /// Every complete frame is forwarded and the unfinished one stays.
    #[test]
    fn draining_one_large_chunk_is_linear() {
        use super::{drain_anthropic_sse_frames, AnthropicStreamUsage};

        let frame: &[u8] = b": keep-alive ping from the upstream\n\n";
        let count = 1_000_000;
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut buf = frame.repeat(count);
            buf.extend_from_slice(b"data: {\"type\"");
            let mut out = Vec::new();
            drain_anthropic_sse_frames(
                &mut buf,
                &mut AnthropicStreamUsage::default(),
                std::time::Instant::now(),
                &mut false,
                "gw-alias",
                &mut out,
            );
            let _ = tx.send((buf, out));
        });
        let (buf, out) = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("draining a large chunk did not finish in linear time");
        assert_eq!(buf, b"data: {\"type\"");
        assert_eq!(out, frame.repeat(count));
    }

    #[test]
    fn sse_frame_parser_reads_a_cr_framed_stream() {
        use super::{drain_anthropic_sse_frames, AnthropicStreamUsage};

        let mut acc = AnthropicStreamUsage::default();
        let mut first_token_seen = false;
        let mut buf: Vec<u8> = b"event: message_start\rdata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"claude-x\",\"usage\":{\"input_tokens\":11}}}\r\r\
event: message_delta\rdata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":23}}\r\r".to_vec();
        let mut out: Vec<u8> = Vec::new();
        drain_anthropic_sse_frames(
            &mut buf,
            &mut acc,
            std::time::Instant::now(),
            &mut first_token_seen,
            "gw-alias",
            &mut out,
        );
        assert!(buf.is_empty(), "both frames drained: {buf:?}");
        assert_eq!(acc.prompt_tokens, 11);
        assert_eq!(acc.completion_tokens, 23);
        let emitted = String::from_utf8(out).unwrap();
        assert!(
            emitted.contains("\"model\":\"gw-alias\"") && !emitted.contains("claude-x"),
            "{emitted:?}"
        );
        assert!(!emitted.contains('\n'), "{emitted:?}");
    }

    /// Issue #245: the SSE frame parser must reassemble events that
    /// arrive split across byte-chunk boundaries (reqwest's
    /// `bytes_stream()` makes no frame-alignment guarantees). Drives
    /// `drain_anthropic_sse_frames` directly with a buffer that holds
    /// one complete frame plus a partial second frame, then completes
    /// the second frame on the next call.
    #[test]
    fn sse_frame_parser_reassembles_split_chunks() {
        use super::{drain_anthropic_sse_frames, AnthropicStreamUsage};

        let mut acc = AnthropicStreamUsage::default();
        let mut first_token_seen = false;
        let started = std::time::Instant::now();

        // First "chunk": a complete message_start frame + the start of
        // a message_delta frame (no terminating blank line yet).
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(
            b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"claude-x\",\"usage\":{\"input_tokens\":11}}}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":2",
        );
        let mut out: Vec<u8> = Vec::new();
        drain_anthropic_sse_frames(
            &mut buf,
            &mut acc,
            started,
            &mut first_token_seen,
            "gw-alias",
            &mut out,
        );
        // Only the complete first frame is consumed.
        assert_eq!(acc.prompt_tokens, 11, "input_tokens parsed from frame 1");
        assert_eq!(acc.provider_request_id, "m1");
        assert_eq!(
            acc.completion_tokens, 0,
            "partial frame 2 must NOT be parsed until its terminator arrives",
        );
        // The completed frame is forwarded with the caller's model name
        // restamped; the partial one is withheld, so no half-frame reaches
        // the client and no upstream id leaks on the way past.
        let emitted = String::from_utf8(std::mem::take(&mut out)).unwrap();
        assert!(
            emitted.contains("\"model\":\"gw-alias\"") && !emitted.contains("claude-x"),
            "message_start forwards with the caller's name: {emitted}",
        );
        assert!(
            emitted.ends_with("}}}\n\n") && !emitted.contains("message_delta"),
            "the partial second frame is withheld: {emitted}",
        );

        // Second "chunk": the remainder of the message_delta frame.
        buf.extend_from_slice(b"3}}\n\n");
        drain_anthropic_sse_frames(
            &mut buf,
            &mut acc,
            started,
            &mut first_token_seen,
            "gw-alias",
            &mut out,
        );
        assert_eq!(
            acc.completion_tokens, 23,
            "output_tokens parsed once the split frame is reassembled",
        );
        assert!(buf.is_empty(), "buffer fully drained after both frames");
        let emitted = String::from_utf8(out).unwrap();
        assert!(
            emitted.starts_with("event: message_delta\n")
                && emitted.contains("\"output_tokens\":23"),
            "the reassembled frame forwards whole and unaltered: {emitted}",
        );
    }

    /// Issue #245 (audit angle 8c): a stream that carries NO usage
    /// blocks at all — e.g. an Anthropic error stream — must drain
    /// cleanly leaving the accumulator at zeros, without panicking.
    /// Guards the best-effort parser against a frame shape it doesn't
    /// recognise.
    #[test]
    fn sse_frame_parser_tolerates_streams_without_usage() {
        use super::{drain_anthropic_sse_frames, AnthropicStreamUsage};

        let mut acc = AnthropicStreamUsage::default();
        let mut first_token_seen = false;
        let started = std::time::Instant::now();

        let mut buf: Vec<u8> = Vec::new();
        // An error-style stream: a `ping` frame, an `error` frame, no
        // message_start / message_delta and so no usage anywhere.
        buf.extend_from_slice(
            b"event: ping\ndata: {\"type\":\"ping\"}\n\n\
event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"overloaded\"}}\n\n",
        );
        let mut out: Vec<u8> = Vec::new();
        let expected = buf.clone();
        drain_anthropic_sse_frames(
            &mut buf,
            &mut acc,
            started,
            &mut first_token_seen,
            "gw-alias",
            &mut out,
        );
        assert_eq!(
            out, expected,
            "frames with no model reach the client byte-for-byte",
        );

        assert_eq!(acc.prompt_tokens, 0, "no usage → prompt_tokens stays zero");
        assert_eq!(acc.completion_tokens, 0, "no usage → completion stays zero");
        assert!(
            acc.provider_request_id.is_empty(),
            "no message_start → no provider_request_id",
        );
        assert!(buf.is_empty(), "both frames drained even without usage");
    }

    /// Issue #245 / #419 parity: the stream Drop guard must zero the
    /// completion-side counters when no byte-chunk reached the client
    /// (mid-stream disconnect), while preserving prompt_tokens. Drives
    /// `AnthropicStreamGuard::drop` directly with the delivered atomic
    /// pre-set, mirroring chat.rs's CompleteOnDrop test discipline.
    #[test]
    fn stream_guard_zeroes_completion_when_nothing_delivered() {
        use super::{AnthropicStreamGuard, AnthropicStreamUsage, AtomicU32};
        use std::sync::{Arc, Mutex};

        fn drop_and_capture(
            usage: AnthropicStreamUsage,
            delivered_count: u32,
        ) -> AnthropicStreamUsage {
            let captured: Arc<Mutex<Option<AnthropicStreamUsage>>> = Arc::new(Mutex::new(None));
            let cap = captured.clone();
            let delivered = Arc::new(AtomicU32::new(delivered_count));
            {
                let guard = AnthropicStreamGuard {
                    slot: Some((
                        move |u: AnthropicStreamUsage| {
                            *cap.lock().unwrap() = Some(u);
                        },
                        usage,
                    )),
                    delivered,
                    estimate: Default::default(),
                };
                drop(guard);
            }
            let out = captured.lock().unwrap().take().expect("on_complete fired");
            out
        }

        // delivered==0: completion side zeroed, prompt kept.
        let usage = AnthropicStreamUsage {
            prompt_tokens: 30,
            completion_tokens: 17,
            cache_creation_tokens: 3,
            cache_read_tokens: 2,
            ..Default::default()
        };
        let out = drop_and_capture(usage, 0);
        assert_eq!(out.prompt_tokens, 30, "prompt_tokens preserved (#419)");
        assert_eq!(
            out.completion_tokens, 0,
            "completion zeroed when delivered==0"
        );
        assert_eq!((out.cache_creation_tokens, out.cache_read_tokens), (3, 2));
        assert_eq!(out.chunks_delivered, 0);

        // A refused answer's counts do not depend on whether the caller
        // stayed for the refusal.
        let usage = AnthropicStreamUsage {
            completion_tokens: 17,
            guardrail_blocked: true,
            ..Default::default()
        };
        assert_eq!(drop_and_capture(usage, 0).completion_tokens, 17);

        // delivered>0: counts preserved.
        let usage = AnthropicStreamUsage {
            prompt_tokens: 30,
            completion_tokens: 17,
            ..Default::default()
        };
        let out = drop_and_capture(usage, 5);
        assert_eq!(
            out.completion_tokens, 17,
            "completion kept when delivered>0"
        );
        assert_eq!(out.chunks_delivered, 5);
    }

    /// AISIX-Cloud#1074: the passthrough guard's estimation fallback and
    /// its `message_start` floor normalization. The floor (a placeholder
    /// `output_tokens`, often 1, with no `message_delta` ever arriving)
    /// must count as "missing" so an aborted stream estimates from the
    /// delivered text — but a real `message_delta` count must win
    /// untouched, and an empty estimate must not clobber the floor.
    #[test]
    fn stream_guard_estimates_missing_usage_with_floor_normalization() {
        use super::{AnthropicStreamGuard, AnthropicStreamUsage, AtomicU32};
        use std::sync::{Arc, Mutex};

        fn drop_with_estimator(
            usage: AnthropicStreamUsage,
            delivered_count: u32,
        ) -> AnthropicStreamUsage {
            let captured: Arc<Mutex<Option<AnthropicStreamUsage>>> = Arc::new(Mutex::new(None));
            let cap = captured.clone();
            let delivered = Arc::new(AtomicU32::new(delivered_count));
            let body = serde_json::json!({
                "model": "relay-claude",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Hello"}]
            });
            {
                let guard = AnthropicStreamGuard {
                    slot: Some((
                        move |u: AnthropicStreamUsage| {
                            *cap.lock().unwrap() = Some(u);
                        },
                        usage,
                    )),
                    delivered,
                    estimate: crate::token_estimate::StreamEstimate::new(Some(
                        crate::token_estimate::Estimator::new(
                            "relay-claude",
                            crate::token_estimate::PromptInput::Anthropic(body),
                        ),
                    )),
                };
                drop(guard);
            }
            let out = captured.lock().unwrap().take().expect("on_complete fired");
            out
        }

        // Expected prompt for one user message "Hello" (o200k fallback):
        // 3 per-message + "user" (1) + "Hello" (1) + 3 reply priming = 8.
        // Floor-only (message_start placeholder, no message_delta) with
        // delivered text: the floor counts as missing, the estimate wins.
        let out = drop_with_estimator(
            AnthropicStreamUsage {
                completion_tokens: 1,
                output_tokens_from_delta: false,
                est_output_text: "Hello world".into(),
                ..Default::default()
            },
            3,
        );
        assert_eq!(out.prompt_tokens, 8);
        assert_eq!(out.completion_tokens, 2, "estimate supersedes the floor");
        assert!(out.usage_estimated);

        // Floor-only with NO delivered text: nothing to estimate on the
        // completion side — the floor is retained, prompt still fills.
        let out = drop_with_estimator(
            AnthropicStreamUsage {
                completion_tokens: 1,
                output_tokens_from_delta: false,
                ..Default::default()
            },
            3,
        );
        assert_eq!(out.prompt_tokens, 8);
        assert_eq!(out.completion_tokens, 1, "empty estimate keeps the floor");
        assert!(out.usage_estimated, "prompt side was estimated");

        // Real message_delta count: upstream wins untouched, unflagged.
        let out = drop_with_estimator(
            AnthropicStreamUsage {
                prompt_tokens: 37,
                completion_tokens: 52,
                output_tokens_from_delta: true,
                est_output_text: "Hello world".into(),
                ..Default::default()
            },
            3,
        );
        assert_eq!(out.prompt_tokens, 37);
        assert_eq!(out.completion_tokens, 52);
        assert!(!out.usage_estimated);
    }

    /// AISIX-Cloud#1074: the non-streaming fill helper and its output
    /// extraction — zero counters fill from the estimator and flag the
    /// metrics; upstream-reported counters stay untouched. The output
    /// extractor covers text + thinking + tool_use name/input.
    #[tokio::test]
    async fn fill_missing_anthropic_metrics_fills_zeros_only() {
        use super::{
            anthropic_estimation_output_text, fill_missing_anthropic_metrics, AnthropicUsageMetrics,
        };

        let body = serde_json::json!({
            "model": "relay-claude",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Hello"}]
        });
        let resp = serde_json::json!({
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "thinking", "thinking": " world"},
                {"type": "tool_use", "id": "tu_1", "name": "f", "input": {}}
            ]
        });
        // Output extraction: text + thinking + tool name + input JSON.
        let text = anthropic_estimation_output_text(&resp);
        assert_eq!(text, "Hello worldf{}");

        // Both sides missing → both fill, flagged. Prompt = 8 (see the
        // floor test above for the arithmetic).
        let mut m = AnthropicUsageMetrics::default();
        fill_missing_anthropic_metrics(
            &mut m,
            "relay-claude",
            || crate::token_estimate::PromptInput::Anthropic(body.clone()),
            || anthropic_estimation_output_text(&resp),
            || None,
            None,
        )
        .await;
        assert_eq!(m.prompt_tokens, 8);
        assert!(m.completion_tokens > 0);
        assert!(m.usage_estimated);

        // Upstream-reported → untouched, unflagged, extractor never runs.
        let mut m = AnthropicUsageMetrics {
            prompt_tokens: 11,
            completion_tokens: 7,
            ..Default::default()
        };
        fill_missing_anthropic_metrics(
            &mut m,
            "relay-claude",
            || crate::token_estimate::PromptInput::Anthropic(body.clone()),
            || panic!("output extractor must not run when usage is complete"),
            || None,
            None,
        )
        .await;
        assert_eq!((m.prompt_tokens, m.completion_tokens), (11, 7));
        assert!(!m.usage_estimated);
    }

    /// Helper for the streaming variants of (Anthropic inbound) ×
    /// (Gemini | DeepSeek upstream). Both upstreams expose the
    /// OpenAi-compat `/chat/completions` endpoint with OpenAi-shape
    /// SSE deltas, so the assertion shape is identical. The PK is
    /// stamped with `adapter: "openai"` so the family bridge handles
    /// dispatch.
    async fn assert_anthropic_streams_through_openai_compat_upstream(
        bridge_provider: &str,
        model_entry: ResourceEntry<Model>,
        model_name: &str,
    ) {
        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1715000000,\"model\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1715000000,\"model\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"yo\"},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        // Build a fresh ProviderKey pointing at the wiremock URI; the
        // model_entry passed in carries the right `provider_key_id` to
        // bind it to that PK.
        let pk_id = model_entry
            .value
            .provider_key_id
            .clone()
            .expect("matrix fixtures must reference a provider_key_id");
        // The PK's vendor identity must match `bridge_provider` so
        // `dispatch_two_tier` hits the specialized bridge this test
        // registered. `adapter: "openai"` is right for both gemini
        // and deepseek (OpenAI-compat wire shapes).
        let pk_json = format!(
            r#"{{"display_name":"matrix-up","api_key":"k","api_base":"{}","provider":"{bridge_provider}","adapter":"openai"}}"#,
            upstream.uri()
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&pk_json).unwrap();

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(ResourceEntry::new(pk_id, pk, 1));
        snap.models.insert(model_entry);
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_family(
            aisix_core::Adapter::Anthropic,
            Arc::new(AnthropicBridge::new()),
        );
        hub.register_family(
            aisix_core::Adapter::Openai,
            Arc::new(aisix_provider_openai::OpenAiBridge::new()),
        );
        let handle = SnapshotHandle::new(snap);
        let app = crate::build_router(crate::ProxyState::new(handle, hub, &cfg()).without_cache());

        let body = serde_json::json!({
            "model": model_name,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
            "stream": true,
        });
        let resp = app.oneshot(make_req(body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(axum::http::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("text/event-stream"),
        );
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        // Anthropic-typed SSE events on the way out, regardless of
        // upstream wire shape.
        assert!(
            body.contains("event: message_start"),
            "missing message_start"
        );
        assert!(body.contains("event: content_block_delta"));
        assert!(body.contains("\"text\":\"yo\""));
        assert!(body.contains("event: message_stop"));
    }

    #[tokio::test]
    async fn matrix_anthropic_in_gemini_upstream_streaming() {
        assert_anthropic_streams_through_openai_compat_upstream(
            "google",
            // Placeholder; helper rebuilds with the wiremock uri.
            gemini_model("my-claude-via-gemini"),
            "my-claude-via-gemini",
        )
        .await;
    }

    #[tokio::test]
    async fn matrix_anthropic_in_deepseek_upstream_streaming() {
        assert_anthropic_streams_through_openai_compat_upstream(
            "deepseek",
            deepseek_model("my-claude-via-ds"),
            "my-claude-via-ds",
        )
        .await;
    }

    // ─────────────────────────────────────────────────────────────────
    // AISIX-Cloud#1330 / #1024 — `/v1/messages` is one of the two
    // families the handler-family rule names by hand: it carries
    // Claude-Code traffic, and before the drain an enforcing mask here
    // showed up in Prometheus while the /logs row for the same request
    // looked exactly like "no guardrail acted".
    // ─────────────────────────────────────────────────────────────────

    /// The same in-process masking row the chat tests use.
    fn seed_masking_guardrail(snap: &AisixSnapshot) {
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
        crate::seed_env_scoped_guardrail(snap, ResourceEntry::new("g-mask", row, 1));
    }

    #[track_caller]
    fn assert_masked_by_eda(event: &aisix_obs::UsageEvent) {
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
        assert_eq!(hit.counts.get("eda_version").copied(), Some(1));
        let wire = serde_json::to_string(event).expect("event serialises");
        assert!(
            !wire.contains("9.9.9"),
            "masked value reached the event: {wire}"
        );
    }

    /// Non-streaming `/v1/messages`.
    #[tokio::test]
    async fn messages_usage_event_carries_the_enforced_mask() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_mask_1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "the version: 9.9.9 build"}],
                "model": "claude-3-5-haiku-20241022",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 3}
            })))
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("my-claude"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        seed_masking_guardrail(&snap);

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "my-claude",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 100,
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        assert!(body.contains("***"), "the response was not masked: {body}");

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage event sender dropped");
        assert_masked_by_eda(&event);
    }

    /// Streaming `/v1/messages` — pitfall (1) of #1024. The terminal event
    /// is emitted from the stream's Drop guard, where the chain is long
    /// gone; only a cloned audit handle can carry the mask that the
    /// hold-back release just applied.
    #[tokio::test]
    async fn streaming_messages_usage_event_carries_the_enforced_mask() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let sse = "\
event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_mask_2\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-3-5-haiku-20241022\",\"stop_reason\":null,\"usage\":{\"input_tokens\":37,\"output_tokens\":1}}}\n\n\
event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"the version: 9.9.9 build\"}}\n\n\
event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":52}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("my-claude"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        seed_masking_guardrail(&snap);

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "my-claude",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 100,
                "stream": true,
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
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

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage event sender dropped");
        assert_masked_by_eda(&event);
    }

    /// AISIX-Cloud#1428: a STREAMING `/v1/messages` response the output hook
    /// refuses must be recorded as a guardrail block.
    ///
    /// The refusal happens after the response head is out, so the caller
    /// gets a 200 followed by a terminal `error` frame; the usage row records
    /// the refusal as a `422` marked `guardrail_blocked`, with the upstream's
    /// tokens, as a refused non-streamed response is recorded.
    ///
    /// Both streaming relays are driven, because each accumulates into its
    /// own struct and so needed the flag wired separately: the Anthropic
    /// passthrough (raw upstream SSE bytes, held and released) and the
    /// cross-provider bridge (`ChatChunk`s re-encoded into Anthropic SSE).
    #[tokio::test]
    async fn streaming_output_block_marks_guardrail_blocked_usage_event() {
        use aisix_obs::UsageSink;
        use aisix_provider_openai::OpenAiBridge;

        // (relay, upstream path, upstream SSE, model entry, snapshot,
        //  billed prompt/completion tokens)
        let anthropic_sse = "\
event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_block\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-3-5-haiku-20241022\",\"stop_reason\":null,\"usage\":{\"input_tokens\":11,\"output_tokens\":1}}}\n\n\
event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"here it is: BLOCKME\"}}\n\n\
event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":9}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        let openai_sse = "\
data: {\"id\":\"cmpl-block\",\"object\":\"chat.completion.chunk\",\"created\":1715000000,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-block\",\"object\":\"chat.completion.chunk\",\"created\":1715000000,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"here it is: BLOCKME\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":9,\"total_tokens\":20}}\n\n\
data: [DONE]\n\n";

        for (relay, upstream_path, sse) in [
            ("anthropic passthrough", "/v1/messages", anthropic_sse),
            ("cross-provider bridge", "/chat/completions", openai_sse),
        ] {
            let upstream = MockServer::builder().start().await;
            Mock::given(method("POST"))
                .and(path(upstream_path))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("content-type", "text/event-stream")
                        .set_body_string(sse),
                )
                .mount(&upstream)
                .await;

            let anthropic_upstream = upstream_path == "/v1/messages";
            let snap = if anthropic_upstream {
                let snap = new_snap_anthropic(&upstream.uri());
                snap.models.insert(anthropic_model("my-claude"));
                snap
            } else {
                let snap = new_snap_openai(&upstream.uri());
                snap.models.insert(openai_model("my-claude"));
                snap
            };
            snap.apikeys.insert(apikey_entry(&["*"]));
            let row: aisix_core::models::Guardrail = serde_json::from_str(
                r#"{"name":"out-block","enabled":true,"kind":"keyword","hook_point":"output","fail_open":false,"patterns":[{"kind":"literal","value":"BLOCKME"}]}"#,
            )
            .unwrap();
            crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-out", row, 1));

            let (tx, mut rx) = tokio::sync::mpsc::channel(4);
            let hub = Arc::new(Hub::new());
            hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
            hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
            let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
                .without_cache()
                .with_usage_sink(UsageSink::new(tx));

            let resp = crate::build_router(state)
                .oneshot(make_req(serde_json::json!({
                    "model": "my-claude",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 100,
                    "stream": true,
                })))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{relay}");
            let streamed =
                String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec())
                    .unwrap();
            // Hold-back: the matched content never reached the wire.
            assert!(
                !streamed.contains("BLOCKME"),
                "{relay}: the blocked content was released: {streamed}"
            );

            let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
                .await
                .expect("usage event was never emitted")
                .expect("usage event sender dropped");
            assert!(
                event.guardrail_blocked,
                "{relay}: a refused stream must be findable under guardrail_blocked=true"
            );
            // The upstream generated (and billed) before the hook refused,
            // so the tokens stay on the row — under-reporting spend the
            // customer was charged for would be the wrong repair.
            assert_eq!(event.prompt_tokens, 11, "{relay}");
            assert_eq!(event.completion_tokens, 9, "{relay}");
            // A refusal is recorded as the 422 a refused non-streamed
            // response gets, not the 200 head the caller already received.
            assert_eq!(event.status_code, 422, "{relay}");
        }
    }

    /// AISIX-Cloud#1428: the hold-back OVERFLOW arm — a response too large to
    /// buffer for scanning, which fails closed — is a guardrail refusal too,
    /// and must not be filed as a client abandonment.
    ///
    /// This arm returns mid-stream, before the upstream-EOF marker, so
    /// `reached_end` stays false and the row used to report `499`: "the
    /// caller went away". Nobody went away — the gateway refused, and the
    /// row says so off the flag, which leaves `reached_end` meaning what its
    /// doc says.
    #[tokio::test]
    async fn streaming_holdback_overflow_is_a_block_not_an_abandonment() {
        use aisix_obs::UsageSink;

        // Past DEFAULT_STREAM_OUTPUT_BUFFER_BYTES (256 KiB) of held text,
        // and deliberately clean: the cap, not the content, is what refuses.
        let big = "x".repeat(300_000);
        let upstream = MockServer::builder().start().await;
        let sse = format!(
            "\
event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_big\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-3-5-haiku-20241022\",\"stop_reason\":null,\"usage\":{{\"input_tokens\":11,\"output_tokens\":1}}}}}}\n\n\
event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n\
event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{big}\"}}}}\n\n\
event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n\
event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\"}},\"usage\":{{\"output_tokens\":9}}}}\n\n\
event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("my-claude"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        // A row whose streamed-output policy is the whole-response hold-back;
        // the literal never appears, so only the cap can refuse.
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"out-block","enabled":true,"kind":"keyword","hook_point":"output","fail_open":false,"patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-out", row, 1));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));

        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "my-claude",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 100,
                "stream": true,
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let streamed =
            String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
        assert!(
            streamed.contains(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED),
            "the oversized stream must fail closed: {}",
            &streamed[..streamed.len().min(400)]
        );
        assert!(
            !streamed.contains(&big),
            "unscannable content must not be released"
        );

        let event = tokio::time::timeout(std::time::Duration::from_millis(1000), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage event sender dropped");
        assert_refused_not_abandoned(&event);
    }

    /// The input-side refusal of a body the Anthropic parser rejects is a
    /// GUARDRAIL decision, so it needs a guardrail that would have read the
    /// body. An output-hook-only row is in the resolved chain but never sees
    /// the request; refusing on its strength turns an output policy into a
    /// request-shape validator. Fails on `a456ab71` with 422.
    #[tokio::test]
    async fn unparseable_body_with_an_output_only_guardrail_is_forwarded() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-3",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("my-claude"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"out-only","enabled":true,"kind":"keyword","hook_point":"output","fail_open":false,"patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-out", row, 1));

        // The premise, asserted rather than assumed: the seeded row IS in
        // the chain this request resolves, and it is not an input-side
        // one. Without this the forwarding assertion below is the same
        // observation as the no-guardrail case, and would pass just as
        // well if the row had never been indexed at all.
        let probe =
            aisix_guardrails::LiveGuardrailIndex::new(SnapshotHandle::new(snap.clone()), None)
                .resolve(&aisix_guardrails::RequestContext {
                    passthrough_route_id: "",
                    model_id: "",
                    model_tags: None,
                    mcp_server_id: "",
                    api_key_id: "",
                    team_id: None,
                });
        assert!(!probe.is_empty(), "the seeded row must reach the chain");
        assert!(
            !aisix_guardrails::Guardrail::runs_on_input(&probe),
            "and it must be output-side only"
        );

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg()).without_cache();

        // No `messages` key: the scan parser rejects it, the provider is the
        // one entitled to judge the shape.
        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "my-claude",
                "max_tokens": 100,
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        // The request id tells a retry by the gateway (the same id twice)
        // from traffic that is not this request's at all.
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(
            received.len(),
            1,
            "the upstream saw: {:?}",
            received
                .iter()
                .map(|r| (
                    r.method.as_str(),
                    r.url.path(),
                    r.headers.get("x-aisix-request-id")
                ))
                .collect::<Vec<_>>(),
        );
    }

    /// `fail_open: true` opts an input-hook row out of the refusal, on the
    /// same grounds: it reports itself as `guardrail_unavailable`, which is
    /// the condition that setting governs. Fails on `8955d6ab` with 422.
    #[tokio::test]
    async fn unparseable_body_with_a_fail_open_guardrail_is_forwarded() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-3",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("my-claude"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"in-open","enabled":true,"kind":"keyword","hook_point":"input","fail_open":true,"patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-open", row, 1));

        // Premise: the row IS in the chain and DOES read the request; it
        // simply must not refuse. Without this, a row that never arrived
        // would forward for an entirely different reason.
        let probe =
            aisix_guardrails::LiveGuardrailIndex::new(SnapshotHandle::new(snap.clone()), None)
                .resolve(&aisix_guardrails::RequestContext {
                    passthrough_route_id: "",
                    model_id: "",
                    model_tags: None,
                    mcp_server_id: "",
                    api_key_id: "",
                    team_id: None,
                });
        assert!(aisix_guardrails::Guardrail::runs_on_input(&probe));
        assert!(!aisix_guardrails::Guardrail::refuses_unevaluable_input(
            &probe
        ));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg()).without_cache();

        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "my-claude",
                "max_tokens": 100,
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(upstream.received_requests().await.unwrap().len(), 1);
    }

    /// The forwarding above is a fail-open BYPASS, and it has to be
    /// findable: the prompt reached the provider with nothing screening
    /// it, and the usage row otherwise reads exactly like a screened one.
    /// The tag matches what the fail-CLOSED direction puts in its refusal
    /// envelope.
    #[tokio::test]
    async fn a_forwarded_unparseable_body_records_the_bypass_on_its_usage_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-3",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("my-claude"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"in-open","enabled":true,"kind":"keyword","hook_point":"input","fail_open":true,"patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-open", row, 1));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));

        // No `messages` — the scan parser rejects it, which is what makes
        // the body unscannable.
        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "my-claude",
                "max_tokens": 100,
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("/v1/messages must emit a usage event")
            .expect("channel open");
        assert_eq!(
            event.guardrail_bypassed_reason,
            crate::error::TAG_UNSCANNABLE_BODY,
            "{event:?}",
        );
    }

    /// The same unparseable body with an INPUT-hook row attached keeps the
    /// fail-closed refusal #1022 introduced.
    #[tokio::test]
    async fn unparseable_body_with_an_input_guardrail_is_refused() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({})))
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("my-claude"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"in-only","enabled":true,"kind":"keyword","hook_point":"input","fail_open":false,"patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-in", row, 1));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg()).without_cache();

        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "my-claude",
                "max_tokens": 100,
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body = to_bytes(resp.into_body(), 1 << 16).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains(crate::error::TAG_UNSCANNABLE_BODY),
            "{v}"
        );
    }

    /// Drive one streamed `/v1/messages` request through a block-capable
    /// output guardrail (so the hold-back path is in force). `sse` is the
    /// upstream's raw SSE response; the pair returned is the body the CALLER
    /// received and the UsageEvent the request emitted — both halves matter,
    /// since a refusal has to look right on the wire AND in telemetry.
    ///
    /// The guardrail's literal never appears in any case below, so a refusal
    /// can only come from bytes the scan could not see — which is what these
    /// tests are about.
    async fn holdback_case(sse: String) -> (String, aisix_obs::UsageEvent) {
        use aisix_obs::UsageSink;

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

        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("my-claude"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        // Block-capable, so the stream is held back; the literal never
        // appears, so only the unscannable-bytes arms can refuse.
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"out-block","enabled":true,"kind":"keyword","hook_point":"output","fail_open":false,"patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-out", row, 1));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));

        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "my-claude",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 100,
                "stream": true,
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 1 << 21).await.unwrap().to_vec()).unwrap();
        let event = tokio::time::timeout(std::time::Duration::from_millis(1000), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage event sender dropped");
        (body, event)
    }

    /// Every fail-closed arm reports the same way: the gateway ended this, so
    /// it is a 422 carrying `guardrail_blocked`, not the 499 a client
    /// abandonment would produce (AISIX-Cloud#1428). Asserted per arm because
    /// each sets the flag itself — drop `guardrail_blocked = true` from any one
    /// of them and only its own test can notice.
    fn assert_refused_not_abandoned(event: &aisix_obs::UsageEvent) {
        assert!(event.guardrail_blocked, "a refusal is a guardrail block");
        assert_eq!(
            event.status_code, 422,
            "a fail-closed refusal is a guardrail block, not a client abandonment"
        );
    }

    /// A stream that dies mid-JSON: the scanned frames are delivered, the
    /// unparseable remainder is not. Nothing can extract that fragment's text,
    /// so it cannot reach the output scan, and releasing it afterwards would
    /// be a way around the check. Contrast the test below, where the tail is
    /// complete JSON and merely lacks its blank line — that one IS delivered.
    #[tokio::test]
    async fn holdback_withholds_an_unparseable_tail_but_delivers_what_was_scanned() {
        let sse = r#"event: message_start
data: {"type":"message_start","message":{"id":"msg_t","role":"assistant","content":[],"model":"claude-3-5-haiku-20241022","stop_reason":null,"usage":{"input_tokens":4,"output_tokens":1}}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"SCANNEDTEXT"}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"UNSCANNEDTAIL""#;
        let (streamed, event) = holdback_case(sse.to_string()).await;
        // Frames WERE delivered, so this is not a refusal — the tail is simply
        // withheld and the stream reports normally.
        assert!(
            !event.guardrail_blocked,
            "withholding a tail is not a block"
        );
        assert!(
            streamed.contains("SCANNEDTEXT"),
            "frames that were scanned still reach the caller: {streamed}"
        );
        assert!(
            !streamed.contains("UNSCANNEDTAIL"),
            "the unterminated tail must not be released: {streamed}"
        );
        // The caller's alias, not the upstream id, on the way past.
        assert!(streamed.contains(r#""model":"my-claude""#));
        assert!(!streamed.contains("claude-3-5-haiku-20241022"));
    }

    /// A single frame that never terminates and runs past the frame
    /// cap. Same bypass as the tail, reached by size instead of by EOF, so it
    /// takes the same refusal — and `unscannable_body` rather than a
    /// size-shaped tag, because the scan is what it missed.
    #[tokio::test]
    async fn holdback_refuses_a_frame_that_overruns_the_cap_without_terminating() {
        let huge = "y".repeat(aisix_gateway::sse::MAX_SSE_FRAME_BYTES + 1024);
        let sse = format!(
            concat!(
                "event: content_block_delta\n",
                r#"data: {{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"{huge}""#,
            ),
            huge = huge
        );
        let (streamed, event) = holdback_case(sse).await;
        assert!(
            streamed.contains(crate::error::TAG_UNSCANNABLE_BODY),
            "an unterminated oversized frame is refused, not released: {}",
            &streamed[..streamed.len().min(400)]
        );
        assert!(
            !streamed.contains(&huge),
            "unscannable content must not be released"
        );
        assert_refused_not_abandoned(&event);
    }

    /// A provider that omits only the FINAL blank line. The frame is complete
    /// JSON, so at EOF it can be parsed like any other, which puts its text in
    /// front of the output guardrail — and once scanned there is no reason to
    /// withhold it. Dropping it here was a regression: `message_stop` carries
    /// no text, so withholding it protected nothing while breaking every
    /// Anthropic SDK client that waits for it (`get_final_message`).
    #[tokio::test]
    async fn holdback_delivers_a_complete_tail_that_merely_lacks_its_terminator() {
        let sse = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_ok\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-3-5-haiku-20241022\",\"stop_reason\":null,\"usage\":{\"input_tokens\":4,\"output_tokens\":1}}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}";
        let (streamed, event) = holdback_case(sse.to_string()).await;
        assert!(
            streamed.contains("message_stop"),
            "a complete final frame is delivered even without its blank line: {streamed}"
        );
        assert!(streamed.contains("hello"));
        assert!(
            !event.guardrail_blocked,
            "a scannable tail is not a refusal: {streamed}"
        );
        assert!(!streamed.contains(crate::error::TAG_UNSCANNABLE_BODY));
    }

    /// The third arm: the unparseable frame is the WHOLE response, and small
    /// enough that the frame cap never fires. Nothing was ever drained, so
    /// nothing was scanned and there is nothing to deliver — dropping it
    /// silently would hand the caller an empty 200 with no signal at all, so
    /// it is refused explicitly instead.
    #[tokio::test]
    async fn holdback_refuses_when_the_unterminated_frame_is_the_whole_response() {
        let sse = r#"event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ONLYEVERFRAGMENT""#;
        let (streamed, event) = holdback_case(sse.to_string()).await;
        assert!(
            streamed.contains(crate::error::TAG_UNSCANNABLE_BODY),
            "an all-fragment response is refused, not silently emptied: {streamed}"
        );
        assert!(
            !streamed.contains("ONLYEVERFRAGMENT"),
            "unscanned content must not be released: {streamed}"
        );
        assert_refused_not_abandoned(&event);
    }

    /// The two halves of `/v1/messages` must render the same refusal the
    /// same way. The HTTP 422 path maps that status to
    /// `invalid_request_error` (`anthropic_kind_from_status`), because
    /// Anthropic's `error.type` is a closed enum with no `content_filter`
    /// member — so the streaming terminal frame emitting `content_filter`
    /// both disagreed with its own sibling and failed the SDK's typed
    /// parse. The refusal signal rides on `error.code` instead, on both
    /// halves (AISIX-Cloud#726).
    #[test]
    fn streaming_block_frame_uses_a_legal_anthropic_error_type() {
        let parse = |frame: String| -> serde_json::Value {
            let payload = frame
                .strip_prefix("event: error\ndata: ")
                .and_then(|r| r.strip_suffix("\n\n"))
                .expect("an SSE error frame labelled `error`")
                .to_owned();
            serde_json::from_str(&payload).unwrap()
        };
        let v = parse(super::guardrail_block_frame(Some("gr-block"), None));
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v["error"]["message"].as_str().unwrap().contains("gr-block"));
        assert_eq!(v["error"]["code"], "content_filter");
        assert_eq!(v["error"].as_object().unwrap().len(), 3);

        let v = parse(super::guardrail_block_frame(
            None,
            Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED),
        ));
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["code"], "guardrail_unavailable");

        // The same value the buffered half renders for this refusal.
        assert_eq!(
            v["error"]["type"].as_str().unwrap(),
            crate::error::anthropic_kind_from_status(axum::http::StatusCode::UNPROCESSABLE_ENTITY),
        );
    }

    /// A streamed `/v1/messages` response writes ONE access-log line, at the
    /// stream's end rather than when the head went out — so each of the
    /// three endings a stream has reports its own outcome
    /// (AISIX-Cloud#1571). Written at the handler tail, all three said
    /// `200`, including the two where the caller was already gone and the
    /// request's own usage event said `499`.
    #[tokio::test]
    async fn a_streamed_request_writes_one_line_per_stream_ending() {
        use aisix_provider_openai::OpenAiBridge;

        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1715000000,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1715000000,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hel\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1715000000,\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_openai(&upstream.uri());
        snap.models.insert(openai_model("my-claude-alias"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg()).without_cache();
        let metrics = state.metrics.clone();
        let app = crate::build_router(state);

        let endings = crate::test_log::three_stream_endings(app, || {
            make_req(serde_json::json!({
                "model": "my-claude-alias",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 100,
                "stream": true,
            }))
        })
        .await;
        crate::test_log::assert_one_line_per_ending(&endings, "/v1/messages", "k-1");
        crate::test_log::assert_latency_is_time_to_first_token(&endings);
        crate::test_log::assert_request_families_follow_the_endings(&metrics, "/v1/messages", true);
        assert_eq!(
            endings.delivered.field("requested_model").as_deref(),
            Some("my-claude-alias"),
        );
        assert_eq!(
            endings.abandoned.field("upstream_model").as_deref(),
            Some("gpt-4o"),
            "an abandoned stream must still name the target it was dispatched to",
        );
    }

    /// A native Anthropic stream under a `pii` row in `window` mode: what the
    /// caller reads and the usage event it leaves.
    async fn native_window_case(
        parts: &[&str],
        tool: &[String],
        row: serde_json::Value,
    ) -> (StatusCode, String, aisix_obs::UsageEvent) {
        use aisix_obs::UsageSink;
        use serde_json::json;
        let ev =
            |v: serde_json::Value| format!("event: {}\ndata: {v}\n\n", v["type"].as_str().unwrap());
        let upstream = MockServer::builder().start().await;
        let mut sse = ev(
            json!({"type": "message_start", "message": {"id": "msg_w", "type": "message", "role": "assistant", "content": [], "model": "claude-3-5-haiku-20241022", "stop_reason": null, "usage": {"input_tokens": 5, "output_tokens": 1}}}),
        );
        sse.push_str(&ev(json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}})));
        sse.push_str(&ev(json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "pondering"}})));
        sse.push_str(&ev(json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIGxyz"}})));
        sse.push_str(&ev(json!({"type": "content_block_stop", "index": 0})));
        sse.push_str(&ev(json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}})));
        for t in parts {
            sse.push_str(&ev(json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": t}})));
        }
        sse.push_str(&ev(json!({"type": "content_block_stop", "index": 1})));
        if !tool.is_empty() {
            sse.push_str(&ev(json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}})));
            for p in tool {
                sse.push_str(&ev(json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": p}})));
            }
            sse.push_str(&ev(json!({"type": "content_block_stop", "index": 2})));
        }
        sse.push_str(&ev(json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}})));
        sse.push_str(&ev(json!({"type": "message_stop"})));
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let snap = new_snap_anthropic(&upstream.uri());
        snap.models.insert(anthropic_model("my-claude"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let mut row = row;
        row["name"] = "window-row".into();
        row["enabled"] = true.into();
        row["kind"] = "pii".into();
        row["hook_point"] = "output".into();
        row["stream_processing_mode"] = "window".into();
        row["window_size"] = 24.into();
        row["window_overlap_size"] = 4.into();
        let row: aisix_core::models::Guardrail = serde_json::from_value(row).unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-window", row, 1));
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let resp = crate::build_router(state)
            .oneshot(make_req(serde_json::json!({
                "model": "my-claude",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 100,
                "stream": true,
            })))
            .await
            .unwrap();
        let status = resp.status();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
        let event = tokio::time::timeout(std::time::Duration::from_millis(2000), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage event sender dropped");
        (status, body, event)
    }

    const NATIVE_WINDOW_TEXT: [&str; 8] = [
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
    async fn native_window_masks_a_split_value_and_keeps_the_signature() {
        let (status, body, event) = native_window_case(
            &NATIVE_WINDOW_TEXT,
            &[],
            serde_json::json!({"detectors": [{"type": "email", "action": "mask"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains("example.com"), "{body}");
        assert!(body.contains("[EMAIL_REDACTED]"), "{body}");
        assert!(body.contains("\"signature\":\"SIGxyz\""), "{body}");
        assert!(body.contains("message_stop"), "{body}");
        assert!(!event.guardrail_blocked);
    }

    #[tokio::test]
    async fn native_window_block_ends_on_the_error_event() {
        const JWT: &str = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
        let mut parts = NATIVE_WINDOW_TEXT.to_vec();
        parts.insert(6, JWT);
        parts.insert(7, " after. ");
        let (status, body, event) = native_window_case(
            &parts,
            &[],
            serde_json::json!({"detectors": [{"type": "email", "action": "mask"}, {"type": "jwt", "action": "block"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains(JWT), "{body}");
        assert!(body.contains("The quick brown fox "), "{body}");
        assert!(body.contains("event: error"), "{body}");
        assert!(!body.contains("message_stop"), "{body}");
        assert!(event.guardrail_blocked);
    }

    #[tokio::test]
    async fn native_window_tool_cap_fail_open_is_a_recorded_bypass() {
        let tool: Vec<String> = (0..12)
            .map(|i| format!("{{\"n{i}\":\"{}\"}}", "a".repeat(30)))
            .collect();
        let (status, body, event) = native_window_case(
            &NATIVE_WINDOW_TEXT,
            &tool,
            serde_json::json!({"detectors": [{"type": "email", "action": "mask"}], "max_buffer_bytes": 200, "on_buffer_exceeded": "fail_open"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains("message_stop"), "{body}");
        assert_eq!(
            event.guardrail_bypassed_reason,
            crate::error::TAG_OUTPUT_BUFFER_EXCEEDED
        );
    }

    #[tokio::test]
    async fn native_window_fail_closed_cap_refuses_the_held_token() {
        let long = "t".repeat(600);
        let mut parts = NATIVE_WINDOW_TEXT.to_vec();
        parts.push(&long);
        let (status, body, event) = native_window_case(
            &parts,
            &[],
            serde_json::json!({"detectors": [{"type": "email", "action": "mask"}], "max_buffer_bytes": 300, "on_buffer_exceeded": "fail_closed"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains(&long), "the held token went out");
        assert!(
            body.contains(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED),
            "{body}"
        );
        assert!(event.guardrail_blocked);
    }

    #[tokio::test]
    async fn passthrough_stream_skips_response_text_when_unneeded_and_preserves_json_capture() {
        use futures::StreamExt;

        let chunk_text = "你好🚀alpha-beta-gamma-delta-".repeat(64);
        let mut sse = Vec::new();
        sse.extend_from_slice(
            b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-3-5-sonnet\"}}\n\n",
        );
        for _ in 0..80 {
            let line = format!(
                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{chunk_text:?}}}}}\n\n"
            );
            sse.extend_from_slice(line.as_bytes());
        }
        sse.extend_from_slice(
            b"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"lookup\",\"input\":{}}}\n\n",
        );
        sse.extend_from_slice(
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"q\\\":\\\"ok\\\"}\"}}\n\n",
        );
        sse.extend_from_slice(b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");

        let req_bytes = bytes::Bytes::from_static(
            br#"{"model":"claude-3-5-sonnet","messages":[{"role":"user","content":"hello"}]}"#,
        );
        let estimator = crate::token_estimate::Estimator::new(
            "claude-3-5-sonnet",
            crate::token_estimate::PromptInput::AnthropicWire(req_bytes.clone()),
        );
        let captured_none = std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_none_out = std::sync::Arc::clone(&captured_none);
        let now = std::time::Instant::now();
        let mut relay = super::build_anthropic_passthrough_stream(
            futures::stream::iter(vec![Ok(bytes::Bytes::from(sse))]),
            crate::stream_timeout::ReadTimeoutSignal::default(),
            None,
            now,
            now,
            None,
            "claude-alias".to_string(),
            None,
            Some(estimator),
            None,
            crate::stream_tail::StreamTail::new(&Default::default(), ()),
            move |u| {
                *captured_none_out.lock().unwrap() = Some(u);
            },
        );
        while let Some(item) = relay.next().await {
            item.expect("stream chunk");
        }
        drop(relay);
        let usage = captured_none
            .lock()
            .unwrap()
            .take()
            .expect("on_complete fired");
        assert_eq!(
            usage.response_text.capacity(),
            0,
            "response_text must not allocate when neither output_guardrail nor content_cap is active"
        );
        assert!(
            usage.usage_estimated && usage.completion_tokens > 0,
            "token estimation must continue to read est_output_text independently"
        );

        // Passthrough route reader skips response_text allocation as well.
        use crate::token_estimate::StreamReader;
        let mut reader = super::MessagesStreamReader::new("claude-3-5-sonnet", req_bytes);
        reader.observe(&serde_json::json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "passthrough text"}
        }));
        assert_eq!(reader.usage.response_text.capacity(), 0);

        // When content_cap is enabled, full assembled JSON reaches CapturedContent::new
        // so structured JSON compaction is preserved rather than broken by mid-stream byte slicing.
        let large_json = serde_json::json!({
            "summary": "x".repeat(240),
            "ok": true
        })
        .to_string();
        let first_half = &large_json[..120];
        let second_half = &large_json[120..];
        let json_sse = format!(
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_2\",\"model\":\"claude-3-5-sonnet\",\"usage\":{{\"input_tokens\":5}}}}}}\n\n\
             event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{first_half:?}}}}}\n\n\
             event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{second_half:?}}}}}\n\n\
             event: message_delta\ndata: {{\"type\":\"message_delta\",\"usage\":{{\"output_tokens\":40}}}}\n\n\
             event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
        );
        let captured_cap = std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_cap_out = std::sync::Arc::clone(&captured_cap);
        let mut cap_relay = super::build_anthropic_passthrough_stream(
            futures::stream::iter(vec![Ok(bytes::Bytes::from(json_sse))]),
            crate::stream_timeout::ReadTimeoutSignal::default(),
            None,
            now,
            now,
            None,
            "claude-alias".to_string(),
            Some(96),
            None,
            None,
            crate::stream_tail::StreamTail::new(&Default::default(), ()),
            move |u| {
                *captured_cap_out.lock().unwrap() = Some(u);
            },
        );
        while let Some(item) = cap_relay.next().await {
            item.expect("cap stream chunk");
        }
        drop(cap_relay);
        let cap_usage = captured_cap
            .lock()
            .unwrap()
            .take()
            .expect("on_complete fired with content_cap");
        assert_eq!(cap_usage.response_text, large_json);
        let actual = aisix_obs::CapturedContent::new("prompt", &cap_usage.response_text, 96);
        let expected = aisix_obs::CapturedContent::new("prompt", &large_json, 96);
        assert_eq!(actual.response, expected.response);
        assert_eq!(actual.response_truncated, expected.response_truncated);
        assert!(
            serde_json::from_str::<serde_json::Value>(&actual.response).is_ok(),
            "compacted JSON capture must stay valid JSON: {}",
            actual.response
        );
    }
}
