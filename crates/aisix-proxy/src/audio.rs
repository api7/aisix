//! `POST /v1/audio/{transcriptions,translations,speech}` — audio API
//! pass-through.
//!
//! Three sub-endpoints with different request shapes:
//!
//! * **transcriptions** & **translations** — `multipart/form-data` with an
//!   audio `file`, a `model` field, and optional metadata fields.
//!   The gateway resolves the model name, swaps in the upstream model id,
//!   and re-assembles the multipart form before forwarding.
//!
//! * **speech** — JSON body `{model, input, voice, …}`.
//!   Standard JSON passthrough, identical to `/v1/completions`.
//!
//! In all cases the upstream response is returned verbatim: JSON for
//! transcription/translation results, binary audio bytes for speech.
//!
//! Auth and model authorisation follow the same rules as every other
//! proxy endpoint.

use aisix_core::AppliedGuardrail;
use aisix_gateway::{ChatMessage, ChatResponse, FinishReason, UsageStats};
use aisix_obs::{content_capture_cap, AccessLog, CapturedContent, UsageEvent};
use axum::body::Bytes;
use axum::extract::{Multipart, State};
use axum::http::{header, HeaderMap};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::Value;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::answer_finish::AnswerFinish;
use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::state::ProxyState;

/// Per-request payload from a successful multipart dispatch
/// (transcriptions/translations) — adds `model_id` + parsed `usage` to
/// the response/model/provider triplet so the handler can emit a
/// UsageEvent (#406).
struct AudioDispatchSuccess {
    response: Response,
    model_name: String,
    provider: String,
    model_id: String,
    /// Resolved ProviderKey UUID — feeds the per-PK telemetry attribution
    /// tags on the emitted UsageEvent (AISIX-Cloud#867 parity).
    provider_key_id: String,
    /// Provider-side model name, for the `upstream_model` metric label
    /// (AISIX-Cloud#1234 parity with chat / messages / responses).
    upstream_model: String,
    /// The upstream `usage` token block when the model returns one
    /// (gpt-4o-transcribe). `None` for whisper-1 (no usage block) — those
    /// still emit a zero-token event so the request is visible +
    /// attributed.
    usage: Option<UsageStats>,
    /// Set on the streamed-transcription relay (#998): the SSE frames are
    /// consumed by the caller after this handler returns, so the terminal
    /// event's counts are only known inside the stream — its Drop guard
    /// owns the UsageEvent and `usage` stays `None` here. Guards the
    /// handler against a second, zero-token emit.
    usage_handled_by_stream: bool,
    /// Audio length in seconds — the cost basis for the duration-billed
    /// models (whisper-1), which report no tokens at all (#457).
    duration_seconds: f64,
    /// The `{kind, hook}` set of guardrails that governed this request
    /// (#379 parity, wired with #696) — surfaced on the emitted UsageEvent.
    applied_guardrails: Vec<AppliedGuardrail>,
    /// Per-detector PII mask counts (#932/#696): the multipart `prompt`
    /// field (input side) + the transcript (output side), merged. Attached
    /// to the emitted UsageEvent. Empty = no redaction.
    redactions: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations (AISIX-Cloud#562), input +
    /// output merged.
    monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// #696: set when an OUTPUT guardrail blocked the transcript AFTER the
    /// upstream billed for it. The response body is the redacted 422, but
    /// `usage` keeps the billed counts so the UsageEvent (marked
    /// `guardrail_blocked`) doesn't under-report spend — same convention as
    /// completions #911 [23] / responses #543.
    guardrail_blocked: bool,
    failure: Option<crate::attempt::StreamFailure>,
    /// Captured request/response content for content-capturing exporters
    /// (#700, LiteLLM parity: the audio bytes are represented by their
    /// sha256, text form fields verbatim; the response is the post-redaction
    /// transcript). `Some` only when an exporter opted into
    /// `content_mode = full`.
    captured_content: Option<CapturedContent>,
}

impl AudioDispatchSuccess {
    fn terminal_status(&self) -> u16 {
        self.failure
            .as_ref()
            .map_or_else(|| self.response.status().as_u16(), |failure| failure.status)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// /v1/audio/transcriptions
// ─────────────────────────────────────────────────────────────────────────────

pub async fn transcriptions(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    multipart: Result<Multipart, axum::extract::multipart::MultipartRejection>,
) -> Response {
    let started = crate::attribution::request_started();
    let request_id = client.request_id.clone();
    let api_key_id = auth.entry.id.clone();

    // Same silent class as the body-extractor rejections #863 collected: a
    // non-multipart content-type answered axum's bare 400 with no access
    // log, metrics, or envelope.
    let multipart = match multipart {
        Ok(multipart) => multipart,
        Err(_) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/audio/transcriptions",
                &request_id,
                Some(&api_key_id),
                started,
                crate::reject::Envelope::OpenAi,
                ProxyError::InvalidRequest("invalid multipart form data".into()),
            );
        }
    };

    // Loaded by `multipart_dispatch` AFTER the upload is drained, then
    // reused by the emits below (#941) — see the note on its signature.
    let mut snapshot = None;

    // See `embeddings`: filled inside `multipart_dispatch` so the failure
    // branch — where a guardrail block lands — stamps the enforced hits
    // too (AISIX-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();

    match multipart_dispatch(
        &state,
        &mut snapshot,
        &auth,
        multipart,
        // Version-independent path — multipart_dispatch's URL builder
        // appends it to the configured api_base.
        "/audio/transcriptions",
        &request_id,
        &client,
        &mut audit,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            // `multipart_dispatch` loaded it once the upload was drained.
            let snapshot = snapshot.unwrap_or_else(|| state.snapshot.load());
            let elapsed = started.elapsed();
            // ONE ProviderKey lookup for both terminal emits (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            let deferred_metrics = record_audio_metrics(
                &state,
                &pk,
                "/v1/audio/transcriptions",
                &auth,
                &success,
                &routing,
                elapsed,
                success.usage_handled_by_stream.then_some(started),
            );
            // On this family the flag IS "the response is a live relay" — it
            // is set only inside the `is_event_stream` branch and is what
            // labels the metric as streaming — so there is no second
            // predicate to conjoin, unlike `/v1/messages` and
            // `/v1/responses`. If it ever comes to mean "already emitted"
            // too, park on the relay itself instead: a parked line with no
            // later emitter is a line silently lost.
            if let Some(deferred_metrics) = deferred_metrics {
                // A relayed transcription stream has no outcome yet — the caller may
                // read it to the terminal event or walk away. Park the line and
                // let the relay's own Drop emitter write it beside the usage
                // event it already owns (AISIX-Cloud#1571).
                crate::attribution::defer_access_log(
                    crate::attribution::PendingAccessLog::new(
                        "POST",
                        "/v1/audio/transcriptions",
                        &request_id,
                        &api_key_id,
                        started,
                    )
                    .with_model(&success.provider, &success.model_name)
                    .with_routing(&routing),
                    deferred_metrics,
                );
            } else {
                emit_access_log(
                    "POST",
                    "/v1/audio/transcriptions",
                    &success.model_name,
                    &success.provider,
                    &api_key_id,
                    success.terminal_status(),
                    elapsed,
                    &request_id,
                    &routing,
                    None,
                );
            }
            // One zero-token event per attempt that failed before the
            // winner (#655); a live relay's own event is the winner's.
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::TRANSCRIPTION,
                &request_id,
                &success.model_name,
                &api_key_id,
                &client,
                &success.applied_guardrails,
                &routing.attempts,
                /* terminal_last */ false,
                false,
                &audit,
            );
            // #998: the streamed relay's Drop guard emits the event once
            // the terminal `transcript.text.done` has been parsed off the
            // wire; emitting here too would double-count the request with
            // zero tokens.
            if !success.usage_handled_by_stream {
                emit_audio_usage(
                    &state,
                    &snapshot,
                    &pk,
                    &request_id,
                    "/v1/audio/transcriptions",
                    crate::operation::TRANSCRIPTION,
                    &success,
                    &api_key_id,
                    elapsed,
                    &client,
                    &audit,
                    routing.winner(),
                );
            }
            success.response
        }
        Err(err) => {
            // The dispatch can fail before it ever loaded one (a malformed
            // form), so fall back rather than assume.
            let snapshot = snapshot.unwrap_or_else(|| state.snapshot.load());
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            emit_access_log(
                "POST",
                "/v1/audio/transcriptions",
                Some(attributed.requested_model.as_str())
                    .filter(|m| !m.is_empty())
                    .unwrap_or("unknown"),
                last_target.provider(),
                &api_key_id,
                status,
                elapsed,
                &request_id,
                &routing,
                Some(&err),
            );
            // AISIX-Cloud#1325: the multipart form is parsed inside the
            // dispatch that failed, so this branch never sees the model —
            // but the request's attribution cell recorded it along with the
            // target it selected, so an upstream failure here is attributed
            // exactly like on the JSON endpoints instead of landing wholly
            // on `unknown`.
            let metric_model =
                crate::request_metrics::LastTarget::requested_model(&snapshot, &attributed);
            crate::request_metrics::record(
                &state,
                "/v1/audio/transcriptions",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(
                    metric_model.as_ref(),
                    attributed.stream_requested,
                    routing.fallback_count() > 0,
                ),
                status,
                crate::attempt::error_source(&err),
                elapsed,
            );
            // Per #655 parity: surface the failed request in Logs. The model
            // isn't extracted from the multipart form on this error path, so
            // requested_model is empty; status + error class still identify it.
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            crate::usage_attr::note_client_error(&snapshot, &err);
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::TRANSCRIPTION,
                &request_id,
                &attributed.requested_model,
                &api_key_id,
                &client,
                &crate::usage_attr::applied_guardrails(&audit),
                &routing.attempts,
                failed_terminal,
                err.is_guardrail_block(),
                &audit,
            );
            // A failure no attempt answers for — pre-dispatch, or after the
            // winner — is one zero-token terminal event.
            if !failed_terminal {
                crate::usage_attr::emit_error_usage_event(
                    &state,
                    &snapshot,
                    crate::operation::TRANSCRIPTION,
                    "openai",
                    &request_id,
                    "",
                    &api_key_id,
                    status,
                    crate::usage_attr::EventError::of(&err),
                    err.is_guardrail_block(),
                    &client,
                    crate::usage_attr::applied_guardrails(&audit),
                    crate::usage_attr::enforced_hits(&audit),
                    crate::usage_attr::monitor_hits(&audit),
                    crate::usage_attr::guardrail_scores(&audit),
                    crate::usage_attr::bypass_reason(&audit),
                );
            }
            err.into_response()
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// /v1/audio/translations
// ─────────────────────────────────────────────────────────────────────────────

pub async fn translations(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    multipart: Result<Multipart, axum::extract::multipart::MultipartRejection>,
) -> Response {
    let started = crate::attribution::request_started();
    let request_id = client.request_id.clone();
    let api_key_id = auth.entry.id.clone();

    // See `transcriptions`: the rejection is recorded, not silently bare.
    let multipart = match multipart {
        Ok(multipart) => multipart,
        Err(_) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/audio/translations",
                &request_id,
                Some(&api_key_id),
                started,
                crate::reject::Envelope::OpenAi,
                ProxyError::InvalidRequest("invalid multipart form data".into()),
            );
        }
    };

    // Loaded by `multipart_dispatch` AFTER the upload is drained, then
    // reused by the emits below (#941) — see the note on its signature.
    let mut snapshot = None;

    // See `embeddings`: filled inside `multipart_dispatch` so the failure
    // branch — where a guardrail block lands — stamps the enforced hits
    // too (AISIX-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();

    match multipart_dispatch(
        &state,
        &mut snapshot,
        &auth,
        multipart,
        // Version-independent path — multipart_dispatch's URL builder
        // appends it to the configured api_base.
        "/audio/translations",
        &request_id,
        &client,
        &mut audit,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            // `multipart_dispatch` loaded it once the upload was drained.
            let snapshot = snapshot.unwrap_or_else(|| state.snapshot.load());
            let elapsed = started.elapsed();
            // ONE ProviderKey lookup for both terminal emits (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            let deferred_metrics = record_audio_metrics(
                &state,
                &pk,
                "/v1/audio/translations",
                &auth,
                &success,
                &routing,
                elapsed,
                success.usage_handled_by_stream.then_some(started),
            );
            if let Some(deferred_metrics) = deferred_metrics {
                // A relayed transcription stream has no outcome yet — the caller may
                // read it to the terminal event or walk away. Park the line and
                // let the relay's own Drop emitter write it beside the usage
                // event it already owns (AISIX-Cloud#1571).
                crate::attribution::defer_access_log(
                    crate::attribution::PendingAccessLog::new(
                        "POST",
                        "/v1/audio/translations",
                        &request_id,
                        &api_key_id,
                        started,
                    )
                    .with_model(&success.provider, &success.model_name)
                    .with_routing(&routing),
                    deferred_metrics,
                );
            } else {
                emit_access_log(
                    "POST",
                    "/v1/audio/translations",
                    &success.model_name,
                    &success.provider,
                    &api_key_id,
                    success.terminal_status(),
                    elapsed,
                    &request_id,
                    &routing,
                    None,
                );
            }
            // One zero-token event per attempt that failed before the
            // winner (#655); a live relay's own event is the winner's.
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::TRANSLATION,
                &request_id,
                &success.model_name,
                &api_key_id,
                &client,
                &success.applied_guardrails,
                &routing.attempts,
                /* terminal_last */ false,
                false,
                &audit,
            );
            // #998: the streamed relay's Drop guard emits the event once
            // the terminal `transcript.text.done` has been parsed off the
            // wire; emitting here too would double-count the request with
            // zero tokens.
            if !success.usage_handled_by_stream {
                emit_audio_usage(
                    &state,
                    &snapshot,
                    &pk,
                    &request_id,
                    "/v1/audio/translations",
                    crate::operation::TRANSLATION,
                    &success,
                    &api_key_id,
                    elapsed,
                    &client,
                    &audit,
                    routing.winner(),
                );
            }
            success.response
        }
        Err(err) => {
            // The dispatch can fail before it ever loaded one (a malformed
            // form), so fall back rather than assume.
            let snapshot = snapshot.unwrap_or_else(|| state.snapshot.load());
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            emit_access_log(
                "POST",
                "/v1/audio/translations",
                Some(attributed.requested_model.as_str())
                    .filter(|m| !m.is_empty())
                    .unwrap_or("unknown"),
                last_target.provider(),
                &api_key_id,
                status,
                elapsed,
                &request_id,
                &routing,
                Some(&err),
            );
            // AISIX-Cloud#1325: the multipart form is parsed inside the
            // dispatch that failed, so this branch never sees the model —
            // but the request's attribution cell recorded it along with the
            // target it selected, so an upstream failure here is attributed
            // exactly like on the JSON endpoints instead of landing wholly
            // on `unknown`.
            let metric_model =
                crate::request_metrics::LastTarget::requested_model(&snapshot, &attributed);
            crate::request_metrics::record(
                &state,
                "/v1/audio/translations",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(
                    metric_model.as_ref(),
                    attributed.stream_requested,
                    routing.fallback_count() > 0,
                ),
                status,
                crate::attempt::error_source(&err),
                elapsed,
            );
            // Per #655 parity: surface the failed request in Logs (model not
            // extracted on the multipart error path → empty requested_model).
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            crate::usage_attr::note_client_error(&snapshot, &err);
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::TRANSLATION,
                &request_id,
                &attributed.requested_model,
                &api_key_id,
                &client,
                &crate::usage_attr::applied_guardrails(&audit),
                &routing.attempts,
                failed_terminal,
                err.is_guardrail_block(),
                &audit,
            );
            // A failure no attempt answers for — pre-dispatch, or after the
            // winner — is one zero-token terminal event.
            if !failed_terminal {
                crate::usage_attr::emit_error_usage_event(
                    &state,
                    &snapshot,
                    crate::operation::TRANSLATION,
                    "openai",
                    &request_id,
                    "",
                    &api_key_id,
                    status,
                    crate::usage_attr::EventError::of(&err),
                    err.is_guardrail_block(),
                    &client,
                    crate::usage_attr::applied_guardrails(&audit),
                    crate::usage_attr::enforced_hits(&audit),
                    crate::usage_attr::monitor_hits(&audit),
                    crate::usage_attr::guardrail_scores(&audit),
                    crate::usage_attr::bypass_reason(&audit),
                );
            }
            err.into_response()
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// /v1/audio/speech
// ─────────────────────────────────────────────────────────────────────────────

pub async fn speech(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    // Result-wrapped so an extractor-layer 413 maps to the OpenAI
    // envelope — see completions.rs.
    body: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let started = crate::attribution::request_started();
    let Json(body) = match body {
        Ok(json) => json,
        // Answer through `reject` — see completions.rs.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/audio/speech",
                &client.request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::OpenAi,
                crate::error::proxy_error_from_json_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };
    let request_id = client.request_id.clone();
    let api_key_id = auth.entry.id.clone();
    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();

    // See `embeddings`: filled inside `speech_dispatch` so the failure
    // branch — where a guardrail block lands — stamps the enforced hits
    // too (AISIX-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();
    match speech_dispatch(
        &state,
        &snapshot,
        &auth,
        body,
        &request_id,
        &client,
        &mut audit,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            // One ProviderKey lookup for the metric emit + the usage event
            // below (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            // The audio has not streamed yet — the caller may read it to the
            // end or walk away, and the upstream may fail part-way. Park the
            // line for the relay's own emitter to write beside the usage
            // event (AISIX-Cloud#1571), as the transcription stream does.
            crate::attribution::defer_access_log(
                crate::attribution::PendingAccessLog::new(
                    "POST",
                    "/v1/audio/speech",
                    &request_id,
                    &api_key_id,
                    started,
                )
                .with_model(&success.provider, &model_name)
                .with_routing(&routing),
                crate::request_metrics::PendingRequestMetrics::at_stream_end(
                    &state,
                    "/v1/audio/speech",
                    crate::request_metrics::Caller::new(&auth),
                    crate::request_metrics::Upstream {
                        provider: &success.provider,
                        model: &model_name,
                        upstream_model: &success.upstream_model,
                        pk: pk.labels(),
                        is_fallback: routing.fallback_count() > 0,
                        ..Default::default()
                    },
                    started,
                ),
            );
            // One zero-token event per attempt that failed before the
            // winner (#655); the relay's own event is the winner's.
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::SPEECH,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &success.applied_guardrails,
                &routing.attempts,
                /* terminal_last */ false,
                false,
                &audit,
            );
            // Issue #406: /v1/audio/speech (TTS) returns binary audio
            // with no usage block — emit a zero-token UsageEvent so the
            // request is visible in /logs and attributed to the api_key.
            // (TTS is billed per input character; that cost basis is the
            // same cross-repo follow-up as audio duration.) Emitted when
            // the audio ends, so it records how it ended: a caller that
            // left is a 499, an upstream failure its own status.
            let SpeechDispatchSuccess {
                mut response,
                body,
                is_event_stream,
                read_timeout,
                provider,
                model_id,
                provider_key_id,
                upstream_model,
                applied_guardrails,
                redactions,
                monitor_hits,
                captured_content,
                attempt_started,
            } = success;
            // The winner's event measures its own attempt, to the end of
            // the audio — not the attempts that failed before it.
            let winner = routing.winner().cloned();
            let state_c = state.clone();
            let client_c = client.clone();
            let request_id_c = request_id.clone();
            let api_key_id_c = api_key_id.clone();
            let model_name_c = model_name.clone();
            let expected_len = response
                .headers()
                .get(header::CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse::<u64>().ok());
            let mid_event = is_event_stream.then(Arc::<std::sync::atomic::AtomicBool>::default);
            let relayed = relay_bytes_inner(
                body,
                read_timeout,
                expected_len,
                mid_event.clone(),
                is_event_stream,
                move |outcome| {
                    if let Some(failure) = &outcome.failure {
                        failure.count_against(&state_c, &model_id, attempt_started);
                    }
                    // A stream can outlive several config generations, so the
                    // emit reads a FRESH snapshot (#941).
                    let snap = state_c.snapshot.load();
                    let pk = crate::usage_attr::ResolvedPk::resolve(&snap, &provider_key_id);
                    let winner = winner.map(|mut w| {
                        w.latency_ms = crate::attempt::ms_since(attempt_started);
                        w
                    });
                    emit_usage_event(
                        &state_c,
                        &snap,
                        &pk,
                        &request_id_c,
                        &model_id,
                        &model_name_c,
                        &api_key_id_c,
                        "/v1/audio/speech",
                        crate::operation::SPEECH,
                        &provider,
                        &upstream_model,
                        &applied_guardrails,
                        crate::attempt::stream_status(
                            outcome.reached_end,
                            outcome.failure.as_ref(),
                        ),
                        started.elapsed(),
                        &outcome.usage.unwrap_or_default(),
                        // TTS is billed per input character, not by the length
                        // of the audio it produced — no duration cost basis here.
                        0.0,
                        &client_c,
                        redactions,
                        monitor_hits,
                        /* guardrail_blocked */ false,
                        captured_content.as_ref(),
                        &audit,
                        crate::attempt::stream_error_fields(None, outcome.failure.as_ref()),
                        winner.as_ref(),
                    );
                },
            );
            *response.body_mut() = match mid_event {
                Some(mid_event) => axum::body::Body::from_stream(
                    crate::sse_keepalive::with_heartbeat_between_events(
                        Box::pin(relayed),
                        crate::sse_keepalive::interval(),
                        mid_event,
                    ),
                ),
                None => axum::body::Body::from_stream(relayed),
            };
            response
        }
        Err(err) => {
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            emit_access_log(
                "POST",
                "/v1/audio/speech",
                &model_name,
                last_target.provider(),
                &api_key_id,
                status,
                elapsed,
                &request_id,
                &routing,
                Some(&err),
            );
            let metric_model = crate::usage_attr::metric_model_label(&snapshot, &model_name);
            // AISIX-Cloud#1325: name the target the request died on. This
            // branch used to emit `Upstream::default()`, so a 502 from a
            // real provider landed on `provider="unknown"` while the same
            // key's successes landed on the real one.
            crate::request_metrics::record(
                &state,
                "/v1/audio/speech",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                crate::attempt::error_source(&err),
                elapsed,
            );
            // Per #655 parity: surface the failed request in Logs with a
            // zero-token event (status + error class).
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            crate::usage_attr::note_client_error(&snapshot, &err);
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::SPEECH,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &crate::usage_attr::applied_guardrails(&audit),
                &routing.attempts,
                failed_terminal,
                err.is_guardrail_block(),
                &audit,
            );
            // A failure no attempt answers for — pre-dispatch, or after the
            // winner — is one zero-token terminal event.
            if !failed_terminal {
                crate::usage_attr::emit_error_usage_event(
                    &state,
                    &snapshot,
                    crate::operation::SPEECH,
                    "openai",
                    &request_id,
                    &model_name,
                    &api_key_id,
                    status,
                    crate::usage_attr::EventError::of(&err),
                    err.is_guardrail_block(),
                    &client,
                    crate::usage_attr::applied_guardrails(&audit),
                    crate::usage_attr::enforced_hits(&audit),
                    crate::usage_attr::monitor_hits(&audit),
                    crate::usage_attr::guardrail_scores(&audit),
                    crate::usage_attr::bypass_reason(&audit),
                );
            }
            err.into_response()
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Shared dispatch functions
// ─────────────────────────────────────────────────────────────────────────────

/// What one upstream audio call handed back.
///
/// A transcription is normally read whole — the usage block, the duration,
/// the output-guardrail scan and the PII mask all need the body in hand.
/// A `stream=true` request answered with `text/event-stream` is the
/// exception (#998): its frames are relayed to the caller as they arrive,
/// so the response is carried live instead of as bytes.
enum AudioUpstreamBody {
    Buffered(Bytes),
    /// Relayed as it arrives. `released_unscanned` marks a held stream that
    /// outgrew the chain's `max_buffer_bytes` under `fail_open`: what was
    /// held goes out ahead of the rest, with no output scan.
    Live {
        body: UpstreamBytes,
        released_unscanned: bool,
    },
    /// A held stream that outgrew the chain's `max_buffer_bytes` under
    /// `fail_closed`: refused, with what was read so far.
    OverCap(Bytes),
}

type UpstreamBytes = std::pin::Pin<Box<dyn futures::Stream<Item = reqwest::Result<Bytes>> + Send>>;

/// Reads the finish off an audio event stream: OpenAI's
/// `transcript.text.done` and `speech.audio.done`, Mistral's
/// `transcription.done`, or the `finish_reason` of the chat-style chunks an
/// OpenAI-compatible server streams instead.
struct AudioFinish {
    finish: AnswerFinish,
    /// Chat-style chunks went by, and the `[DONE]` that ends them has not.
    owes_done: bool,
}

impl AudioFinish {
    fn new(model: &str) -> Self {
        Self {
            finish: AnswerFinish::single(model),
            owes_done: false,
        }
    }

    /// Whether `frame` is an error reported after the finished answer.
    fn is_late_failure(&mut self, frame: &[u8]) -> bool {
        let Some(payload) = crate::redact::frame_payload(frame) else {
            return false;
        };
        let payload = payload.trim();
        if payload == "[DONE]" {
            self.owes_done = false;
            return false;
        }
        let Ok(event) = serde_json::from_str::<Value>(payload) else {
            return false;
        };
        if let Some(err) =
            aisix_gateway::capture_in_band_error_value(&event, aisix_gateway::UpstreamWire::OpenAI)
        {
            return self.finish.completes_despite(&err);
        }
        if let Some("transcript.text.done" | "transcription.done" | "speech.audio.done") =
            event.get("type").and_then(Value::as_str)
        {
            self.finish.finished_with(0, "stop");
        }
        if let Some(choices) = event.get("choices").and_then(Value::as_array) {
            self.owes_done = true;
            for choice in choices {
                if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                    let index = choice.get("index").and_then(Value::as_u64).unwrap_or(0);
                    self.finish.finished_with(index as u32, reason);
                }
            }
        }
        false
    }

    /// Read `frames`, whole SSE frames; `Some` is where a late failure's own
    /// frame begins.
    fn observe(&mut self, frames: &[u8]) -> Option<usize> {
        let mut at = 0;
        while let Some(len) = aisix_gateway::sse::find_frame_end(&frames[at..]) {
            if self.is_late_failure(&frames[at..at + len]) {
                return Some(at);
            }
            at += len;
        }
        None
    }

    /// What a response ended by a late failure still owes its client.
    fn closing(&self) -> &'static [u8] {
        if self.owes_done {
            b"data: [DONE]\n\n"
        } else {
            b""
        }
    }
}

/// `upstream`, an audio event stream, ending where a failure follows its
/// finished answer. Bytes pass as they arrive until the finish; after it,
/// whole frames do.
fn complete_audio_events<S>(
    upstream: S,
    read_timeout: crate::stream_timeout::ReadTimeoutSignal,
    mut finish: AudioFinish,
) -> impl futures::Stream<Item = reqwest::Result<Bytes>> + Send
where
    S: futures::Stream<Item = reqwest::Result<Bytes>> + Send + 'static,
{
    use futures::StreamExt as _;
    let started = Instant::now();
    async_stream::stream! {
        futures::pin_mut!(upstream);
        // The frame still arriving, and how much of it went out.
        let mut buf: Vec<u8> = Vec::new();
        let mut sent = 0;
        let mut late_failure = false;
        while let Some(item) = if late_failure { None } else { upstream.next().await } {
            let bytes = match item {
                Ok(bytes) => bytes,
                Err(e) => {
                    let err = crate::dispatch::reqwest_error_to_bridge(&e, started);
                    late_failure = finish.finish.completes_despite(&err);
                    if !late_failure {
                        yield Err(e);
                    }
                    continue;
                }
            };
            buf.extend_from_slice(&bytes);
            let end = crate::redact::last_frame_end(&buf);
            let late_at = finish.observe(&buf[..end]);
            late_failure = late_at.is_some();
            let whole_frames = finish.finish.is_complete()
                && buf.len() - end <= aisix_gateway::sse::MAX_SSE_FRAME_BYTES;
            let upto = late_at.unwrap_or(if whole_frames { end } else { buf.len() });
            if upto > sent {
                yield Ok(Bytes::copy_from_slice(&buf[sent..upto]));
                sent = upto;
            }
            if buf.len() - end > aisix_gateway::sse::MAX_SSE_FRAME_BYTES {
                // No frame to read: what is left of it passes as it came.
                buf.clear();
                sent = 0;
            } else {
                buf.drain(..end);
                sent = sent.saturating_sub(end);
            }
        }
        if let Some(err) = read_timeout.fired() {
            if finish.finish.completes_despite(&err) {
                read_timeout.clear();
                late_failure = true;
            }
        }
        // An error event the upstream did not terminate is one all the same.
        if late_failure || finish.is_late_failure(&buf) {
            if !finish.closing().is_empty() {
                yield Ok(Bytes::from_static(finish.closing()));
            }
        } else if sent < buf.len() {
            yield Ok(Bytes::from(buf.split_off(sent)));
        }
    }
}

/// Read a transcription stream held back for an output scan, bounded by
/// the chain's `max_buffer_bytes` the way every hold-back is: the
/// transcript text held, and the raw bytes kept to hold it.
async fn read_held_transcript(
    resp: reqwest::Response,
    (max_buffer_bytes, fail_open): (usize, bool),
    read_budget: Option<Duration>,
    mut finish: AudioFinish,
    started: Instant,
) -> Result<AudioUpstreamBody, aisix_gateway::BridgeError> {
    use futures::StreamExt as _;
    let mut transcript = crate::held_content::TranscriptHeld::default();
    let mut stream: UpstreamBytes = Box::pin(aisix_gateway::upstream_body_stream(resp));
    let mut buf = Vec::new();
    let mut buf_held = crate::held_content::HeldBytes::default();
    let mut held = crate::held_content::HeldBuffer::default();
    let mut counted_upto = 0usize;
    let mut ended = true;
    let mut late_failure = false;
    loop {
        let read = match read_budget {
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
        let chunk = match next {
            Ok(Some(chunk)) => chunk,
            Ok(None) => {
                late_failure = finish.is_late_failure(&buf[counted_upto..]);
                break;
            }
            // The held answer is whole: it is released like any other, not
            // retried.
            Err(err) if finish.finish.completes_despite(&err) => {
                late_failure = true;
                break;
            }
            Err(err) => return Err(err),
        };
        buf.extend_from_slice(&chunk);
        buf_held.set(buf.len());
        let end = counted_upto + crate::redact::last_frame_end(&buf[counted_upto..]);
        held.hold(
            transcript.observe_frames(&buf[counted_upto..end]),
            chunk.len(),
        );
        let arrived_from = std::mem::replace(&mut counted_upto, end);
        if held.exceeds(max_buffer_bytes) {
            ended = false;
            break;
        }
        if let Some(at) = finish.observe(&buf[arrived_from..end]) {
            counted_upto = arrived_from + at;
            late_failure = true;
            break;
        }
    }
    if late_failure {
        buf.truncate(counted_upto);
        buf.extend_from_slice(finish.closing());
        counted_upto = buf.len();
    }
    // A final frame the upstream never terminated is held content too.
    if ended && counted_upto < buf.len() {
        held.hold(transcript.observe_frames(&buf[counted_upto..]), 0);
    }
    if !held.exceeds(max_buffer_bytes) {
        return Ok(AudioUpstreamBody::Buffered(buf.into()));
    }
    if !fail_open {
        return Ok(AudioUpstreamBody::OverCap(buf.into()));
    }
    let prefix = futures::stream::once(std::future::ready(Ok(Bytes::from(buf))));
    let body: UpstreamBytes = if ended {
        Box::pin(prefix)
    } else {
        Box::pin(prefix.chain(stream))
    };
    Ok(AudioUpstreamBody::Live {
        body,
        released_unscanned: true,
    })
}

/// Whether an upstream response is an SSE stream.
///
/// Matches the exact media type `text/event-stream` case-insensitively before
/// any parameters, rejecting prefix collisions such as `text/event-streaming`.
fn is_event_stream(headers: &HeaderMap) -> bool {
    let mut values = headers.get_all(header::CONTENT_TYPE).iter();
    let Some(value) = values.next() else {
        return false;
    };
    values.next().is_none()
        && value.to_str().ok().is_some_and(|value| {
            value.split(';').next().is_some_and(|media_type| {
                media_type.trim().eq_ignore_ascii_case("text/event-stream")
            })
        })
}

/// What the relayed transcription stream observed by the time it ended.
#[derive(Default)]
pub(crate) struct StreamedTranscript {
    /// The terminal event's `usage` block — `None` when the stream ended
    /// before one arrived (a client that disconnected, an upstream that
    /// reports no tokens).
    usage: Option<UsageStats>,
    /// Audio length a `usage: {type: "duration"}` block reported — the
    /// duration-billed counterpart of `usage`.
    duration_seconds: Option<f64>,
    /// The transcript assembled from the `transcript.text.delta` events.
    deltas: String,
    /// The transcript assembled from diarized `transcript.text.segment`
    /// events, which repeat the deltas: read only when there are none.
    segments: String,
    /// The deltas of each diarized segment, by `segment_id`.
    segment_deltas: std::collections::BTreeMap<String, String>,
    /// The text of each segment its deltas did not carry, read after them.
    unmatched_segments: String,
    /// The whole transcript as the terminal `transcript.text.done` event
    /// reports it. Preferred over the assembled deltas — same precedence
    /// the `/v1/responses` capture uses — so a provider that answers with
    /// the terminal event alone still yields a scannable transcript.
    terminal: Option<String>,
    /// False when the caller disconnected before the upstream ended.
    pub(crate) reached_end: bool,
    /// When the first upstream frame arrived — relayed to the caller at the
    /// same moment, the frames being forwarded verbatim.
    first_frame: Option<std::time::Instant>,
    /// The upstream failure that ended the stream after its `200` went out:
    /// a transport error, a read timeout, or an in-band error envelope.
    pub(crate) failure: Option<crate::attempt::StreamFailure>,
    /// End-of-stream monitor observations (AISIX-Cloud#1010), or a window
    /// hold's.
    output_hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// Under a window hold: the transcript as it went out (plus the held text,
    /// masked, when an upstream failure stopped it), bounded by the
    /// content cap.
    wire: Option<String>,
    /// Set when a window refused the stream.
    refusal: Option<crate::attempt::StreamRefusal>,
    /// Masks a window applied to what went out.
    output_redactions: crate::redact::RedactionCounts,
}

impl StreamedTranscript {
    /// The transcript the caller received, for the end-of-stream scan and
    /// the content capture. The capture is capped at its own limit on top
    /// of this one.
    fn text(&self) -> std::borrow::Cow<'_, str> {
        if let Some(wire) = &self.wire {
            return wire.into();
        }
        match &self.terminal {
            Some(terminal) => terminal.into(),
            None if self.deltas.is_empty() => (&self.segments).into(),
            None if self.unmatched_segments.is_empty() => (&self.deltas).into(),
            None => format!("{}\n{}", self.deltas, self.unmatched_segments).into(),
        }
    }

    /// Append to the transcript a window hold let out, within `cap`.
    fn push_wire(&mut self, text: &str, cap: usize) {
        let wire = self.wire.get_or_insert_with(String::new);
        if wire.len() < cap {
            let room = cap - wire.len();
            wire.push_str(truncate_on_char_boundary(text, room));
        }
    }

    fn record_in_band_failure(&mut self, value: &Value) -> bool {
        if let Some(err) =
            aisix_gateway::capture_in_band_error_value(value, aisix_gateway::UpstreamWire::OpenAI)
        {
            crate::attempt::StreamFailure::record(&mut self.failure, &err);
            true
        } else {
            false
        }
    }

    fn observe_cost(&mut self, value: &Value) {
        if let Some(usage) = extract_token_usage(value) {
            self.usage = Some(usage);
        }
        if let Some(seconds) = duration_from_response(value) {
            self.duration_seconds = Some(seconds);
        }
    }
}

/// The longest prefix of `text` that fits in `cap` bytes without splitting
/// a codepoint.
fn truncate_on_char_boundary(text: &str, cap: usize) -> &str {
    let mut end = text.len().min(cap);
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Fires `on_complete` exactly once with what the relay saw — at
/// end-of-stream AND on client-disconnect, where the generator is simply
/// dropped at its suspension point. Same shape as the `/v1/responses`
/// and chat.rs stream guards: without it a caller that closes the
/// connection on the terminal frame takes the whole UsageEvent with it.
struct TranscriptGuard<F: FnOnce(StreamedTranscript)> {
    slot: Option<(F, StreamedTranscript)>,
}

impl<F: FnOnce(StreamedTranscript)> TranscriptGuard<F> {
    fn observed(&mut self) -> &mut StreamedTranscript {
        &mut self
            .slot
            .as_mut()
            .expect("TranscriptGuard accessed after take")
            .1
    }
}

impl<F: FnOnce(StreamedTranscript)> Drop for TranscriptGuard<F> {
    fn drop(&mut self) {
        if let Some((f, observed)) = self.slot.take() {
            f(observed);
        }
    }
}

/// Relay a binary body verbatim, firing `on_complete` once when it ends or
/// the caller leaves, with how it ended: the upstream's
/// failure, if one cut it short, and whether it ran to its end.
pub(crate) fn relay_bytes<S, F>(
    upstream: S,
    read_timeout: crate::stream_timeout::ReadTimeoutSignal,
    expected_len: Option<u64>,
    // Set for an event stream, whose error events are read off a copy: says
    // whether what went out so far ends inside an event.
    mid_event: Option<Arc<std::sync::atomic::AtomicBool>>,
    on_complete: F,
) -> impl futures::Stream<Item = Result<Bytes, axum::BoxError>> + Send
where
    S: futures::Stream<Item = reqwest::Result<Bytes>> + Send + 'static,
    F: FnOnce(StreamedTranscript) + Send + 'static,
{
    relay_bytes_inner(
        upstream,
        read_timeout,
        expected_len,
        mid_event,
        false,
        on_complete,
    )
}

/// Preserve the dedicated speech decoder's usage while retaining the
/// event-stream relay's error and duration observations.
fn observe_relay_transcript_events(
    observed: &mut StreamedTranscript,
    events: &[aisix_gateway::SseEvent],
    observe_speech_sse: bool,
) {
    if observe_speech_sse {
        let speech_usage = observed.usage.take();
        observe_transcript_events(observed, events, 0);
        observed.usage = speech_usage;
    } else {
        observe_transcript_events(observed, events, 0);
    }
}

fn observe_speech_events(observed: &mut StreamedTranscript, events: &[aisix_gateway::SseEvent]) {
    for value in events.iter().filter_map(transcript_event_value) {
        if let Some(usage) = speech_done_usage(&value) {
            observed.usage = Some(match &observed.usage {
                Some(previous) => previous.max_fieldwise(&usage),
                None => usage,
            });
        }
    }
}

/// Bounded SSE frame decoder for `/v1/audio/speech` relays.
///
/// Unlike [`aisix_gateway::SseDecoder`], an oversized frame (such as a large
/// base64 `speech.audio.delta`) is skipped without permanently disabling the
/// decoder, so a subsequent small `speech.audio.done` frame still records
/// token usage while keeping buffered bytes bounded to `max_frame_bytes`.
struct SpeechSseDecoder {
    max_frame_bytes: usize,
    buf: Vec<u8>,
    skipping_oversized: bool,
    line_start: bool,
    // The previous chunk ended in CR within a frame: a following LF belongs to that line ending.
    trailing_cr: bool,
    // A completed frame ended in CR at a chunk boundary; discard an optional following LF.
    frame_ended_in_cr: bool,
}

impl SpeechSseDecoder {
    fn new(max_frame_bytes: usize) -> Self {
        Self {
            max_frame_bytes,
            buf: Vec::new(),
            skipping_oversized: false,
            line_start: true,
            trailing_cr: false,
            frame_ended_in_cr: false,
        }
    }

    fn next_frame_end(&mut self, bytes: &[u8]) -> Option<usize> {
        let mut from = 0;
        if std::mem::take(&mut self.trailing_cr) {
            from = usize::from(bytes.first() == Some(&b'\n'));
        }
        while let Some(at) = bytes[from..].iter().position(|&b| b == b'\r' || b == b'\n') {
            let blank = self.line_start && at == 0;
            self.line_start = true;
            from += at + 1;
            if bytes[from - 1] == b'\r' {
                // A CR already ends the blank line. Complete the frame before
                // any optional trailing LF so split and unsplit CRLF frames
                // share identical cap accounting and record immediately.
                if blank {
                    self.frame_ended_in_cr = true;
                    return Some(from);
                }
                if from == bytes.len() {
                    self.trailing_cr = true;
                    return None;
                }
                from += usize::from(bytes[from] == b'\n');
            }
            if blank {
                return Some(from);
            }
        }
        if from < bytes.len() {
            self.line_start = false;
        }
        None
    }

    fn feed(&mut self, mut bytes: &[u8]) -> Vec<aisix_gateway::SseEvent> {
        let mut events = Vec::new();
        while !bytes.is_empty() {
            if std::mem::take(&mut self.frame_ended_in_cr) && bytes[0] == b'\n' {
                bytes = &bytes[1..];
                continue;
            }
            match self.next_frame_end(bytes) {
                Some(end) => {
                    let part = &bytes[..end];
                    bytes = &bytes[end..];
                    self.line_start = true;
                    if self.skipping_oversized {
                        self.skipping_oversized = false;
                        continue;
                    }
                    if self.buf.len() + part.len() > self.max_frame_bytes {
                        tracing::warn!(
                            limit = self.max_frame_bytes,
                            "speech stream: skipping oversized SSE frame"
                        );
                        self.buf.clear();
                        continue;
                    }
                    let decoded = if self.buf.is_empty() {
                        aisix_gateway::sse::decode_event(part)
                    } else {
                        self.buf.extend_from_slice(part);
                        let ev = aisix_gateway::sse::decode_event(&self.buf);
                        self.buf.clear();
                        ev
                    };
                    if let Some(ev) = decoded {
                        events.push(ev);
                    }
                }
                None => {
                    if !self.skipping_oversized {
                        if self.buf.len() + bytes.len() > self.max_frame_bytes {
                            tracing::warn!(
                                limit = self.max_frame_bytes,
                                "speech stream: skipping oversized SSE frame"
                            );
                            self.buf.clear();
                            self.skipping_oversized = true;
                        } else {
                            self.buf.extend_from_slice(bytes);
                        }
                    }
                    break;
                }
            }
        }
        events
    }

    fn finish(&mut self) -> Option<aisix_gateway::SseEvent> {
        if self.skipping_oversized || self.buf.is_empty() {
            self.buf.clear();
            return None;
        }
        let buf = std::mem::take(&mut self.buf);
        aisix_gateway::sse::decode_event(&buf)
    }
}
fn relay_bytes_inner<S, F>(
    upstream: S,
    read_timeout: crate::stream_timeout::ReadTimeoutSignal,
    // The `Content-Length` relayed to the caller, if any. The server stops
    // polling a sized body once that many bytes are written, so the relay
    // never sees its own end: reaching the length IS the end.
    expected_len: Option<u64>,
    // Set for an event stream, whose error events are read off a copy: says
    // whether what went out so far ends inside an event.
    mid_event: Option<Arc<std::sync::atomic::AtomicBool>>,
    // Whether to read token usage from speech SSE events.
    observe_speech_sse: bool,
    on_complete: F,
) -> impl futures::Stream<Item = Result<Bytes, axum::BoxError>> + Send
where
    S: futures::Stream<Item = reqwest::Result<Bytes>> + Send + 'static,
    F: FnOnce(StreamedTranscript) + Send + 'static,
{
    use futures::StreamExt as _;
    // Anchors a timed-out read's reported elapsed time.
    let started = std::time::Instant::now();
    crate::request_id::in_request_span(async_stream::stream! {
        // Built on the first poll, like every streaming family's guard: a
        // body dropped before that is filed by the request's cancel guard
        // (`crate::cancel`), and arming this one earlier would file it twice.
        let mut guard = TranscriptGuard {
            slot: Some((on_complete, StreamedTranscript::default())),
        };
        let mut speech_decoder = observe_speech_sse
            .then(|| SpeechSseDecoder::new(aisix_gateway::sse::MAX_SSE_FRAME_BYTES));
        let mut decoder = mid_event.as_ref().map(|_| {
            aisix_gateway::SseDecoder::new()
        });
        futures::pin_mut!(upstream);
        let mut relayed: u64 = 0;
        while let Some(item) = upstream.next().await {
            match &item {
                Ok(bytes) => {
                    if let Some(d) = speech_decoder.as_mut() {
                        let events = d.feed(bytes.as_ref());
                        observe_speech_events(guard.observed(), &events);
                    }
                    relayed += bytes.len() as u64;
                    if expected_len.is_some_and(|len| relayed >= len) {
                        guard.observed().reached_end = true;
                    }
                    if let (Some(d), Some(mid_event)) = (&mut decoder, &mid_event) {
                        if let Ok(events) = d.feed(bytes.as_ref()) {
                            observe_relay_transcript_events(guard.observed(), &events, observe_speech_sse);
                        }
                        mid_event.store(!d.at_frame_boundary(), std::sync::atomic::Ordering::Relaxed);
                    }
                }
                Err(e) => crate::attempt::StreamFailure::record(
                    &mut guard.observed().failure,
                    &crate::dispatch::reqwest_error_to_bridge(e, started),
                ),
            }
            yield item.map_err(Into::into);
        }
        if let Some(mut d) = speech_decoder.take() {
            if let Some(event) = d.finish() {
                observe_speech_events(guard.observed(), std::slice::from_ref(&event));
            }
        }
        if let Some(Ok(Some(event))) = decoder.map(|mut d| d.finish()) {
            observe_relay_transcript_events(guard.observed(), &[event], observe_speech_sse);
        }
        let stalled = read_timeout.fired();
        if let Some(e) = &stalled {
            crate::attempt::StreamFailure::record(&mut guard.observed().failure, e);
        }
        guard.observed().reached_end = true;
        if let Some((f, observed)) = guard.slot.take() {
            f(observed);
        }
        // Without this a stall ends the body as if it were complete.
        if let Some(e) = stalled {
            yield Err(crate::passthrough_route::abort_relay(e.into()).await);
        }
    })
}

/// Relay a streamed transcription verbatim while reading its telemetry off
/// the same bytes (#998).
///
/// The caller gets the upstream's exact SSE wire shape — every frame
/// forwarded unchanged, as it arrives — and a side-channel decoder pulls
/// the `transcript.text.delta` text and the terminal
/// `transcript.text.done` usage block out of the copy. `on_complete` fires
/// once the upstream ends or the caller disconnects, whichever comes
/// first; it owns the UsageEvent for this request.
///
/// `content_cap` bounds the assembled transcript, unless an output chain
/// needs the end-of-stream scan, which reads all of it.
fn transcription_relay<S, F>(
    upstream: S,
    // Set when `upstream` ended on a read timeout rather than its own end.
    read_timeout: crate::stream_timeout::ReadTimeoutSignal,
    content_cap: Option<u32>,
    eos_scan: Option<crate::guardrail_stream::EosOutputScan>,
    // Set under a window output policy: frames go out as each window scans
    // clean.
    mut window: Option<TranscriptWindow>,
    stream_tail: crate::stream_tail::StreamTail,
    on_complete: F,
) -> impl futures::Stream<Item = Result<Bytes, axum::BoxError>> + Send
where
    S: futures::Stream<Item = reqwest::Result<Bytes>> + Send + 'static,
    F: FnOnce(StreamedTranscript) + Send + 'static,
{
    use futures::StreamExt as _;

    // Anchors a timed-out read's reported elapsed time.
    let started = std::time::Instant::now();
    // The end-of-stream scan reads the whole transcript; the capture
    // re-truncates to its own cap.
    let text_cap = if eos_scan.is_some() {
        usize::MAX
    } else {
        content_cap.map_or(0, |cap| cap as usize)
    };
    // Re-attach the request span: the body is polled after the request-id
    // middleware returns, so anything logged from here would otherwise lose
    // its `request_id` correlation (AISIX-Cloud#1060).
    let wrapper = stream_tail.clone();
    wrapper.wrap(crate::request_id::in_request_span(async_stream::stream! {
        let mut guard = TranscriptGuard { slot: Some((on_complete, StreamedTranscript::default())) };
        // `None` once the side-channel parse has been abandoned; the
        // relay itself carries on either way.
        // An upstream that streams without ever ending a frame would grow
        // the decoder without bound; drop the parse at the cap (losing
        // telemetry for that pathological case) rather than OOM. Same
        // bound and same trade as the `/v1/responses` passthrough.
        let mut decoder = Some(aisix_gateway::SseDecoder::with_max_frame_bytes(
            aisix_gateway::sse::MAX_SSE_FRAME_BYTES,
        ));
        futures::pin_mut!(upstream);
        if window.is_some() {
            guard.observed().wire = Some(String::new());
        }
        // Under a window: the bytes of a frame still arriving.
        let mut partial: Vec<u8> = Vec::new();
        // The window a fail-open cap released: it no longer holds or scans,
        // only rewrites the frames that repeat a whole text.
        let mut released: Option<TranscriptWindow> = None;
        while let Some(item) = upstream.next().await {
            if matches!(&item, Ok(bytes) if !bytes.is_empty()) {
                guard
                    .observed()
                    .first_frame
                    .get_or_insert_with(std::time::Instant::now);
            }
            if let (Ok(bytes), Some(d)) = (&item, decoder.as_mut()) {
                // Side-channel parse over a copy of the frames; `item` is
                // yielded below untouched.
                match d.feed(bytes.as_ref()) {
                    Ok(events) => observe_transcript_events(guard.observed(), &events, text_cap),
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            "transcription stream: no SSE frame terminator within the buffer cap; \
                             dropping the parse (usage and capture skipped)"
                        );
                        decoder = None;
                    }
                }
            }
            if let Err(e) = &item {
                crate::attempt::StreamFailure::record(
                    &mut guard.observed().failure,
                    &crate::dispatch::reqwest_error_to_bridge(e, started),
                );
            }
            if let Some(win) = window.as_mut() {
                let bytes = match &item {
                    Ok(bytes) => bytes,
                    Err(_) => {
                        win.capture_held(guard.observed());
                        yield item.map_err(Into::into);
                        return;
                    }
                };
                partial.extend_from_slice(bytes);
                let complete: Vec<u8> = partial.drain(..crate::redact::last_frame_end(&partial)).collect();
                let (out, mut refusal, live) = win.offer(guard.observed(), &complete).await;
                if !out.is_empty() {
                    yield Ok(Bytes::from(out));
                }
                if refusal.is_none() && !live && partial.len() > aisix_gateway::sse::MAX_SSE_FRAME_BYTES {
                    // Held text cannot be released past a frame no scan
                    // can read.
                    tracing::warn!(
                        guardrail_hook = "output",
                        buffered = partial.len(),
                        "streaming transcription buffered an unterminated SSE frame past the cap; \
                         failing closed rather than releasing it unscanned",
                    );
                    refusal = Some((None, Some(crate::error::TAG_UNSCANNABLE_BODY.to_owned())));
                }
                if let Some((name, unavailable)) = refusal {
                    yield Ok(win.refuse(guard.observed(), name.as_deref(), unavailable.as_deref()));
                    return;
                }
                if live {
                    // A fail-open cap let out what was held: the rest goes
                    // out as it arrives, a frame repeating the whole text
                    // read as the client received it.
                    released = window.take();
                }
                continue;
            }
            if let (Some(win), Ok(bytes)) = (released.as_mut(), &item) {
                partial.extend_from_slice(bytes);
                let complete: Vec<u8> = partial.drain(..crate::redact::last_frame_end(&partial)).collect();
                if !complete.is_empty() {
                    yield Ok(Bytes::from(win.release(guard.observed(), &complete)));
                }
                if partial.len() > aisix_gateway::sse::MAX_SSE_FRAME_BYTES {
                    // No frame to read: it goes out as it came.
                    yield Ok(Bytes::from(std::mem::take(&mut partial)));
                }
                continue;
            }
            if let Some(win) = released.as_mut() {
                if !partial.is_empty() {
                    yield Ok(Bytes::from(win.release_tail(guard.observed(), std::mem::take(&mut partial))));
                }
            }
            if eos_scan.is_some() && guard.observed().terminal.is_some() {
                stream_tail.terminal();
            }
            yield item.map_err(Into::into);
        }
        // A transcript the upstream stopped part-way through ends as a
        // transport failure does, once what it did send has gone out.
        let mut cut_short: Option<axum::BoxError> = None;
        if let Some(e) = read_timeout.fired() {
            crate::attempt::StreamFailure::record(&mut guard.observed().failure, &e);
            if guard.observed().terminal.is_none() && guard.observed().usage.is_none() {
                cut_short = Some(e.into());
            }
        }
        if let Some(win) = released.as_mut() {
            if !partial.is_empty() {
                yield Ok(Bytes::from(win.release_tail(guard.observed(), std::mem::take(&mut partial))));
            }
        }
        if let Some(mut win) = window.take() {
            if let Some(mut d) = decoder.take() {
                observe_transcript_events(
                    guard.observed(),
                    &d.finish().ok().flatten().into_iter().collect::<Vec<_>>(),
                    text_cap,
                );
            }
            // A final frame the upstream never terminated is completed and
            // offered like the rest.
            if !partial.is_empty() {
                partial.extend_from_slice(if partial.ends_with(b"\n") { b"\n" } else { b"\n\n" });
            }
            let (mut out, refusal, _) = win.offer(guard.observed(), &partial).await;
            // Delivered unless something still has to go out.
            guard.observed().reached_end = out.is_empty() && !win.hold.holds_frames();
            let refusal = match refusal {
                Some(r) => Some(r),
                None => win.finish(guard.observed(), &mut out).await,
            };
            if !out.is_empty() {
                guard.observed().reached_end = refusal.is_none();
                yield Ok(Bytes::from(out));
            }
            if let Some((name, unavailable)) = refusal {
                yield Ok(win.refuse(guard.observed(), name.as_deref(), unavailable.as_deref()));
                return;
            }
            if let Some((f, observed)) = guard.slot.take() {
                f(observed);
            }
            if let Some(err) = cut_short {
                yield Err(crate::passthrough_route::abort_relay(err).await);
            }
            return;
        }
        if let Some(mut d) = decoder.take() {
            observe_transcript_events(
                guard.observed(),
                &d.finish().ok().flatten().into_iter().collect::<Vec<_>>(),
                text_cap,
            );
        }
        // Upstream EOF — the response was delivered in full. Recorded
        // before the scan below, which may outlive the connection.
        guard.observed().reached_end = true;
        if let Some(scan) = eos_scan {
            if cut_short.is_none() {
                stream_tail.over();
            }
            let text = guard.observed().text().to_string();
            // A failed stream with no text is not a response to judge.
            if !text.is_empty() || guard.observed().failure.is_none() {
                let hits = scan.observe(&text, None).await;
                guard.observed().output_hits = hits;
            }
        }
        if let Some((f, observed)) = guard.slot.take() {
            f(observed);
        }
        if let Some(err) = cut_short {
            yield Err(crate::passthrough_route::abort_relay(err).await);
        }
    }))
}

/// How a held transcription stream reads a frame. The deltas are the text,
/// each tagged with the diarized segment it belongs to (`segment_id`); a
/// `transcript.text.segment` repeats its segment's deltas whole, and
/// `transcript.text.done` the whole text. A segment whose deltas did not
/// carry its text (an upstream that streams the segments alone) is text of
/// its own, on a channel of the segments; a `done` that repeats no text the
/// stream carried is text of its own too.
///
/// An OpenAI-compatible server may stream the transcript as chat-style
/// chunks instead (`transcription.chunk` / `translation.chunk`, each
/// choice's text in `delta.content`): each choice is a channel of its own.
///
/// Mistral names its events `transcription.*`: a delta's piece is its `text`,
/// a segment has no id to match it to its deltas, and `transcription.done`
/// repeats the segments beside the whole text.
/// <https://docs.mistral.ai/api/endpoint/audio/transcriptions>
fn transcript_frame_class(v: &Value) -> crate::sse_window::FrameClass {
    use crate::json_splice::PathSeg;
    use crate::sse_window::{FrameClass, Logprobs, TextSlot};
    let str_at = |key: &str| v.get(key).and_then(Value::as_str);
    if let Some(choices) = v.get("choices").and_then(Value::as_array) {
        let slots: Vec<TextSlot> = choices
            .iter()
            .enumerate()
            .filter_map(|(i, choice)| {
                let text = choice.get("delta")?.get("content")?.as_str()?;
                let index = choice
                    .get("index")
                    .and_then(Value::as_u64)
                    .unwrap_or(i as u64);
                let at = vec![PathSeg::Key("choices".into()), PathSeg::Index(i)];
                let mut path = at.clone();
                path.extend([PathSeg::Key("delta".into()), PathSeg::Key("content".into())]);
                Some(TextSlot {
                    key: format!("choice/{index}"),
                    text: text.to_owned(),
                    path,
                    logprobs: Logprobs::Members {
                        at,
                        keys: &["logprobs"],
                    },
                    part: None,
                })
            })
            .collect();
        return if slots.is_empty() {
            FrameClass::Other
        } else {
            FrameClass::Text {
                slots,
                tool: Vec::new(),
                reasoning: 0,
                echo: false,
            }
        };
    }
    match (str_at("type"), str_at("delta"), str_at("text")) {
        (Some("transcript.text.delta"), Some(delta), _) => {
            FrameClass::text("transcript".to_owned(), delta.to_owned(), &["delta"])
                .in_part(str_at("segment_id").map(str::to_owned))
        }
        (Some("transcript.text.segment"), _, Some(text)) => match str_at("id") {
            Some(id) => FrameClass::repeat(
                ("transcript".to_owned(), id.to_owned()),
                "segments".to_owned(),
                text.to_owned(),
                &["text"],
            ),
            None => FrameClass::text("segments".to_owned(), text.to_owned(), &["text"]),
        },
        (Some("transcript.text.done"), _, Some(text)) => {
            FrameClass::summary("done".to_owned(), text.to_owned(), &["text"])
        }
        (Some("transcription.text.delta"), _, Some(text)) => {
            FrameClass::text("transcript".to_owned(), text.to_owned(), &["text"])
        }
        (Some("transcription.segment"), _, Some(text)) => {
            FrameClass::summary(mistral_segment_key(v), text.to_owned(), &["text"])
        }
        (Some("transcription.done"), _, Some(text)) => {
            let text_key = || PathSeg::Key("text".into());
            let mut slots = vec![("done".to_owned(), text.to_owned(), vec![text_key()])];
            let segments = v.get("segments").and_then(Value::as_array);
            for (i, segment) in segments.into_iter().flatten().enumerate() {
                if let Some(text) = segment.get("text").and_then(Value::as_str) {
                    slots.push((
                        mistral_segment_key(segment),
                        text.to_owned(),
                        vec![
                            PathSeg::Key("segments".into()),
                            PathSeg::Index(i),
                            text_key(),
                        ],
                    ));
                }
            }
            FrameClass::summaries(slots)
        }
        _ => FrameClass::Other,
    }
}

/// A Mistral segment, told from the others by when it was said.
fn mistral_segment_key(segment: &Value) -> String {
    format!("segment/{}/{}", segment["start"], segment["end"])
}

type Refusal = (Option<String>, Option<String>);

/// The window hold of a streamed transcription.
struct TranscriptWindow {
    hold: crate::sse_window::FrameWindow,
    chain: std::sync::Arc<aisix_guardrails::GuardrailChain>,
    /// Masks the content capture's held text; records nothing on the request.
    capture_chain: Option<aisix_guardrails::GuardrailChain>,
    /// Recomputes masks already applied, to find the frames that repeat a
    /// masked text; records nothing on the request.
    quiet_chain: aisix_guardrails::GuardrailChain,
    model: String,
    content_cap: usize,
}

impl TranscriptWindow {
    /// Frames past a fail-open cap: out unscanned, their text joining the
    /// transcript the capture records.
    fn release(&mut self, obs: &mut StreamedTranscript, raw: &[u8]) -> Vec<u8> {
        // Read after the release, which decides which segments repeat
        // deltas and so carry no text of their own.
        let out = self.hold.release_unscanned(raw);
        obs.push_wire(&self.hold.text_of(raw), self.content_cap);
        out
    }

    /// A final frame the upstream never terminated, past a fail-open cap:
    /// read as a frame so a repeat of the whole text is rewritten, then
    /// handed back without the terminator it lacked.
    fn release_tail(&mut self, obs: &mut StreamedTranscript, mut tail: Vec<u8>) -> Vec<u8> {
        let pad: &[u8] = if tail.ends_with(b"\n") {
            b"\n"
        } else {
            b"\n\n"
        };
        tail.extend_from_slice(pad);
        let mut out = self.release(obs, &tail);
        if out.ends_with(pad) {
            out.truncate(out.len() - pad.len());
        }
        out
    }

    fn new(
        chain: &std::sync::Arc<aisix_guardrails::GuardrailChain>,
        content_cap: Option<u32>,
        model: &str,
    ) -> Option<Self> {
        let policy = aisix_guardrails::Guardrail::stream_output_policy(chain.as_ref());
        let dyn_chain: std::sync::Arc<dyn aisix_guardrails::Guardrail> = chain.clone();
        let hold =
            crate::sse_window::FrameWindow::new(&dyn_chain, &policy, transcript_frame_class)?;
        Some(Self {
            hold,
            chain: std::sync::Arc::clone(chain),
            capture_chain: content_cap.map(|_| chain.without_audit()),
            quiet_chain: chain.without_audit(),
            model: model.to_owned(),
            content_cap: content_cap.map_or(0, |cap| cap as usize),
        })
    }

    /// Offer complete frames. Returns what goes out, the refusal that ends
    /// the stream, if any, and whether the rest goes out live (a fail-open
    /// cap released what was held).
    async fn offer(
        &mut self,
        obs: &mut StreamedTranscript,
        raw: &[u8],
    ) -> (Vec<u8>, Option<Refusal>, bool) {
        let mut hits = Vec::new();
        let mut bypass = String::new();
        let model = self.model.clone();
        let synth = move |text: String| ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: String::new(),
            model: model.clone(),
            message: ChatMessage::assistant(text),
            finish_reason: FinishReason::Stop,
            usage: UsageStats::default(),
            service_tier: None,
        };
        let (mut out, end) = self
            .hold
            .offer_all(raw, synth, &mut hits, &mut bypass)
            .await;
        obs.output_hits.extend(hits);
        crate::redact::merge_counts(&mut obs.output_redactions, self.hold.take_counts());
        obs.push_wire(&self.hold.take_wire_text(), self.content_cap);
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
                    model = %self.model,
                    reason = %reason,
                    "guardrail blocked streaming audio transcript (window)",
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
                    model = %self.model,
                    max_buffer_bytes,
                    "streaming audio transcript exceeded buffer cap; failing closed",
                );
                aisix_guardrails::Guardrail::record_output_buffer_exceeded(self.chain.as_ref());
                Some((
                    None,
                    Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned()),
                ))
            }
            Some(crate::sse_window::FrameEnd::OverCap { rest, .. }) => {
                crate::guardrail_stream::release_output_buffer_unscanned(self.chain.as_ref());
                obs.push_wire(&self.hold.held_text(), self.content_cap);
                out.extend(self.hold.release_unscanned(&rest));
                obs.push_wire(&self.hold.text_of(&rest), self.content_cap);
                live = true;
                None
            }
        };
        (out, refusal, live)
    }

    /// End of stream: each member scans what it has not, then the segment
    /// pass masks the held frames; what passes is appended to `out`.
    async fn finish(&mut self, obs: &mut StreamedTranscript, out: &mut Vec<u8>) -> Option<Refusal> {
        // An upstream failure with no output is the provider's answer, and
        // reaches the client as such.
        if obs.failure.is_some() && !self.hold.saw_output() {
            out.extend(self.hold.take_held());
            return None;
        }
        let rest = {
            let model = self.model.clone();
            let synth = move |text: String| ChatResponse {
                provider_fields: Default::default(),
                logprobs: None,
                more_choices: Vec::new(),
                id: String::new(),
                model: model.clone(),
                message: ChatMessage::assistant(text),
                finish_reason: FinishReason::Stop,
                usage: UsageStats::default(),
                service_tier: None,
            };
            self.hold.scan_rest(&synth).await
        };
        let (mut held, _held_share) = self.hold.take_held_counted();
        if rest.is_some() || !held.is_empty() {
            let (verdict, hits) =
                rest.unwrap_or((aisix_guardrails::GuardrailVerdict::Allow, Vec::new()));
            obs.output_hits.extend(hits);
            let mut seg_counts = crate::redact::RedactionCounts::new();
            let mut seg_hits = Vec::new();
            let verdict = crate::redact::moderate_body(
                self.chain.as_ref(),
                crate::redact::Direction::Output,
                None,
                verdict,
                &mut seg_counts,
                &mut seg_hits,
                |g| match self.hold.redact_frames(&held, g) {
                    Some((rewritten, counts)) => {
                        held = rewritten;
                        counts
                    }
                    None => crate::redact::RedactionCounts::new(),
                },
            )
            .await;
            obs.output_hits.extend(seg_hits);
            crate::redact::merge_counts(&mut obs.output_redactions, seg_counts);
            if let aisix_guardrails::GuardrailVerdict::Block {
                reason,
                guardrail_name,
                unavailable,
            } = verdict
            {
                tracing::warn!(
                    guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                    guardrail_hook = "output",
                    model = %self.model,
                    reason = %reason,
                    "guardrail blocked streaming audio transcript",
                );
                return Some((guardrail_name, unavailable));
            }
            if let Some((rewritten, counts)) = self.hold.redact_frames(&held, self.chain.as_ref()) {
                held = rewritten;
                crate::redact::merge_counts(&mut obs.output_redactions, counts);
            }
        }
        let quiet = &self.quiet_chain;
        let mask =
            |t: &str| aisix_guardrails::Guardrail::redact_output_text(quiet, t).map(|r| r.text);
        let (bytes, text) = self.hold.finish(&held, &mask);
        crate::redact::merge_counts(&mut obs.output_redactions, self.hold.take_counts());
        obs.push_wire(&self.hold.take_wire_text(), self.content_cap);
        obs.push_wire(&text, self.content_cap);
        out.extend(bytes);
        None
    }

    /// The held text, masked by the chain's local rules, into the content
    /// capture of a stream an upstream error stops. Not at all where a
    /// member masks by script or by a remote call, which did not answer for
    /// it.
    fn capture_held(&mut self, obs: &mut StreamedTranscript) {
        let Some(chain) = self
            .capture_chain
            .as_ref()
            .filter(|chain| !aisix_guardrails::Guardrail::rewrites_stream_window(*chain))
        else {
            return;
        };
        let mut text = self.hold.held_text();
        crate::redact::redact_captured_output(chain, &mut text);
        obs.push_wire(&text, self.content_cap);
    }

    /// Record the refusal and render the error event that ends the stream.
    fn refuse(
        &mut self,
        obs: &mut StreamedTranscript,
        guardrail_name: Option<&str>,
        unavailable: Option<&str>,
    ) -> Bytes {
        obs.refusal
            .get_or_insert_with(|| crate::attempt::StreamRefusal::new(guardrail_name, unavailable));
        let frame = format!(
            "event: error\ndata: {}\n\n",
            crate::error::guardrail_block_frame_payload(guardrail_name, unavailable)
        );
        crate::error::note_client_error_frame(&frame);
        Bytes::from(frame)
    }
}

/// Append `text` to `out` on a line of its own, within `cap`.
fn push_line_capped(out: &mut String, text: &str, cap: usize) {
    if text.is_empty() {
        return;
    }
    if !out.is_empty() && out.len() < cap {
        out.push('\n');
    }
    let room = cap.saturating_sub(out.len());
    out.push_str(truncate_on_char_boundary(text, room));
}

/// Fold one batch of decoded SSE events into the running observation, all
/// of it bounded by `cap`.
///
/// Read by field rather than by event type, so a provider that names its
/// events differently is still observed: a `usage` block updates the
/// counts (last one wins, so usage reported after
/// `transcript.text.done` is read the same way), a whole-transcript
/// `text` becomes the terminal text, and a `delta` appends to the
/// assembled one, as does a chat-style chunk's `choices[].delta.content`.
/// A diarized segment's `text` is one segment, not the whole transcript.
fn observe_transcript_events(
    observed: &mut StreamedTranscript,
    events: &[aisix_gateway::SseEvent],
    cap: usize,
) {
    for event in events {
        let Some(value) = transcript_event_value(event) else {
            continue;
        };
        if observed.record_in_band_failure(&value) {
            continue;
        }
        observed.observe_cost(&value);
        let kind = value.get("type").and_then(Value::as_str);
        if matches!(
            kind,
            Some("transcript.text.segment" | "transcription.segment")
        ) {
            if let Some(text) = value.get("text").and_then(Value::as_str) {
                let room = cap.saturating_sub(observed.segments.len());
                observed
                    .segments
                    .push_str(truncate_on_char_boundary(text, room));
                let carried = value
                    .get("id")
                    .and_then(Value::as_str)
                    .and_then(|id| observed.segment_deltas.get(id))
                    .is_some_and(|d| d == text || d.trim() == text);
                // Segments the deltas did not carry need not be adjacent:
                // each is a text of its own.
                if !carried {
                    push_line_capped(&mut observed.unmatched_segments, text, cap);
                }
            }
            continue;
        }
        let mistral_delta = kind == Some("transcription.text.delta");
        let whole = value.get("text").filter(|_| !mistral_delta);
        if let Some(full) = whole.and_then(Value::as_str) {
            observed.terminal = Some(truncate_on_char_boundary(full, cap).to_string());
            continue;
        }
        if observed.deltas.len() >= cap {
            continue;
        }
        // A chat-style chunk (`transcription.chunk`) carries its piece in
        // each choice's `delta.content`.
        for choice in value
            .get("choices")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(content) = choice
                .get("delta")
                .and_then(|d| d.get("content"))
                .and_then(Value::as_str)
            {
                let room = cap.saturating_sub(observed.deltas.len());
                observed
                    .deltas
                    .push_str(truncate_on_char_boundary(content, room));
            }
        }
        let delta = value.get(if mistral_delta { "text" } else { "delta" });
        if let Some(delta) = delta.and_then(Value::as_str) {
            let room = cap - observed.deltas.len();
            let delta = truncate_on_char_boundary(delta, room);
            observed.deltas.push_str(delta);
            if let Some(id) = value.get("segment_id").and_then(Value::as_str) {
                observed
                    .segment_deltas
                    .entry(id.to_owned())
                    .or_default()
                    .push_str(delta);
            }
        }
    }
}

fn transcript_event_value(event: &aisix_gateway::SseEvent) -> Option<Value> {
    match event {
        aisix_gateway::SseEvent::Data(payload) => serde_json::from_str(payload).ok(),
        aisix_gateway::SseEvent::Done => None,
    }
}

/// A multipart request as content capture represents it. See the capture site.
fn captured_transcription_fields(
    fields: &[(String, Option<String>, Option<String>, Bytes)],
) -> String {
    use sha2::Digest;
    let mut obj = serde_json::Map::new();
    // Appends on a repeated name (multipart allows repeats and all are
    // forwarded) so no field disappears from the export. The filename is
    // deliberately NOT captured — it is user-controlled text that skips
    // the redaction path; the checksum alone represents the file,
    // matching LiteLLM.
    let mut push = |key: String, value: String| match obj.get_mut(&key) {
        Some(Value::String(existing)) => {
            existing.push('\n');
            existing.push_str(&value);
        }
        _ => {
            obj.insert(key, Value::String(value));
        }
    };
    for (name, _, _, data) in fields {
        match std::str::from_utf8(data) {
            Ok(text) if name != "file" => {
                push(name.clone(), text.to_string());
            }
            _ => {
                push(
                    format!("{name}_sha256"),
                    format!("{:x}", sha2::Sha256::digest(data)),
                );
            }
        }
    }
    serde_json::to_string(&Value::Object(obj)).unwrap_or_default()
}

/// Collect all multipart fields, resolve the model, swap in the upstream
/// model id, then rebuild and forward the multipart form.
#[allow(clippy::too_many_arguments)]
async fn multipart_dispatch(
    state: &ProxyState,
    // Out-param, not an input: the snapshot is loaded HERE, once the
    // upload has been drained, and handed back so the handler's terminal
    // emits read the same one. Loading it at handler entry instead would
    // resolve the model, the client-IP allowlist, the upstream credential
    // and the rate-limit policies against config captured before a
    // multi-minute upload began (#941 audit M2).
    snapshot_out: &mut Option<std::sync::Arc<aisix_core::AisixSnapshot>>,
    auth: &AuthenticatedKey,
    mut multipart: Multipart,
    upstream_path: &str,
    request_id: &str,
    client_ctx: &ClientContext,
    audit_out: &mut crate::usage_attr::GuardrailAudit,
    routing_out: &mut crate::attempt::RoutingTelemetry,
) -> Result<AudioDispatchSuccess, ProxyError> {
    // The request clock for the streamed relay's end-of-stream emit
    // (#998): the handler has long returned by the time it fires, so it
    // can't read `started` there.
    let dispatch_started = crate::attribution::request_started();

    // Collect all fields first so we can find `model` before building the
    // outgoing reqwest multipart.
    let mut fields: Vec<(String, Option<String>, Option<String>, Bytes)> = Vec::new();

    while let Some(field) = multipart.next_field().await.map_err(|e| {
        crate::error::proxy_error_from_multipart(
            e,
            state.request_body_limit_bytes,
            "multipart read error",
        )
    })? {
        let name = field.name().unwrap_or("").to_string();
        let file_name = field.file_name().map(|s| s.to_string());
        let content_type = field.content_type().map(|s| s.to_string());
        let data = field.bytes().await.map_err(|e| {
            crate::error::proxy_error_from_multipart(
                e,
                state.request_body_limit_bytes,
                "multipart field read error",
            )
        })?;
        fields.push((name, file_name, content_type, data));
    }

    // Extract the `model` field value.
    let model_name = fields
        .iter()
        .find(|(name, ..)| name == "model")
        .and_then(|(.., data)| std::str::from_utf8(data).ok())
        .map(|s| s.trim().to_string())
        .ok_or_else(|| ProxyError::InvalidRequest("`model` field missing from form".into()))?;

    // `stream=true` asks for the transcript incrementally: the transcribe
    // models answer with `text/event-stream` instead of a JSON object.
    // Known before the request is built because it decides the timeout
    // shape — reqwest's request-level timeout bounds the body read too, so
    // it would cut a relayed stream off mid-transcript (#998).
    let stream_requested = fields.iter().any(|(name, _, _, data)| {
        name == "stream"
            && std::str::from_utf8(data)
                .is_ok_and(|v| v.trim().eq_ignore_ascii_case("true") || v.trim() == "1")
    });
    if stream_requested {
        crate::attribution::note_stream_requested();
    }

    let snapshot = &**snapshot_out.insert(state.load_dispatch_snapshot());
    crate::usage_attr::note_failure_request(snapshot, || captured_transcription_fields(&fields));
    let model_entry = crate::model_resolve::resolve_model(snapshot, &model_name)
        .ok_or_else(|| ProxyError::ModelNotFound(model_name.clone()))?;

    if !auth.key().can_access(snapshot, &model_name) {
        return Err(ProxyError::ModelForbidden(model_name.clone()));
    }

    // Client-IP allowlist gate (#557): reject before quota / upstream.
    crate::dispatch::check_ip_access(&model_entry.value, &client_ctx.source_ip)?;

    // #1016: a `prompt` part that is not valid UTF-8 would be skipped by
    // the guardrail scan below yet forwarded verbatim — reject it before
    // the guardrail pass instead of leaving that asymmetry.
    crate::dispatch::require_utf8_prompt_fields(&fields)?;

    // #696: transcriptions/translations run the guardrail chain too. The
    // audio bytes aren't scannable text, but the optional `prompt` form
    // field IS caller text forwarded verbatim to the provider — scan it
    // (input hook, before the reservation per #542) and mask it (#932).
    // The transcript RESPONSE is scanned/masked after the upstream call.
    let guardrail_ctx = aisix_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_entry.id,
        model_tags: Some(&model_entry.value.tags),
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let resolved_chain = state.resolve_output_guardrails(&guardrail_ctx);
    let applied_guardrails = resolved_chain.applied().to_vec();
    *audit_out = resolved_chain.audit_log();

    // #998: relay the upstream SSE live, or hold it back to scan it?
    // An output guardrail that can block or mask has to see the whole
    // transcript before any of it reaches the caller — otherwise
    // `stream=true` is a bypass for the check the non-streaming request
    // gets — so a hold-back chain keeps the buffered relay, the same
    // secure default the chat / responses surfaces use (#719). A
    // monitor-only chain resolves to `EndOfStreamCheck`: it can never
    // block, so it must NOT change delivery (AISIX-Cloud#1010) and takes
    // the live path, scanning once at end-of-stream.
    // A window chain also takes the live relay: it holds each window there
    // until it scans clean, after the status and headers went out.
    let output_policy = aisix_guardrails::Guardrail::stream_output_policy(&resolved_chain);
    let windowed = aisix_guardrails::Guardrail::runs_on_output(&resolved_chain)
        && matches!(
            output_policy,
            aisix_guardrails::StreamOutputPolicy::Window { .. }
        );
    let live_relay = stream_requested
        && (windowed
            || !(aisix_guardrails::Guardrail::runs_on_output(&resolved_chain)
                && output_policy.holds_back()));
    let hold_cap = output_policy
        .hold_cap()
        .unwrap_or((aisix_guardrails::DEFAULT_STREAM_OUTPUT_BUFFER_BYTES, false));
    let mut redactions = crate::redact::RedactionCounts::new();
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    if !resolved_chain.is_empty() {
        // EVERY `prompt` field: multipart allows repeated names and the form
        // is rebuilt with all of them, so all are scanned — an empty first
        // field must not skip a later one.
        // The chain runs whether or not a `prompt` part was supplied.
        // Gating on "we found text" made the check a text matcher's
        // privilege: a guardrail that decides about the CALL — a policy
        // script, an unconditional block scoped to this model — never
        // fired on the ordinary shape of this endpoint (an upload with no `prompt`),
        // so an operator's rule silently allowed exactly the requests
        // that carry nothing to match.
        {
            let verdict = crate::redact::screen_request_body(
                &resolved_chain,
                &model_name,
                &mut fields,
                &mut redactions,
                &mut monitor_hits,
                |fields| crate::dispatch::prompt_fields_to_chat(&model_name, fields),
                |g, fields| crate::dispatch::mask_prompt_fields(g, fields),
            )
            .await;
            if let aisix_guardrails::GuardrailVerdict::Block {
                reason,
                guardrail_name,
                unavailable,
            } = verdict
            {
                // Per #153 the matched-pattern detail stays in ops logs only.
                tracing::warn!(
                    guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                    guardrail_hook = "input",
                    model = %model_name,
                    reason = %reason,
                    "guardrail blocked audio request (prompt field)",
                );
                // A blocked request exports what the success path would have sent.
                if crate::usage_attr::content_cap(snapshot).is_some() {
                    crate::dispatch::mask_prompt_fields(
                        &resolved_chain.without_audit(),
                        &mut fields,
                    );
                    crate::usage_attr::note_failure_request(snapshot, || {
                        captured_transcription_fields(&fields)
                    });
                }
                return Err(crate::error::guardrail_block_error(
                    "request",
                    guardrail_name.as_deref(),
                    unavailable.as_deref(),
                ));
            }
        }
    }

    // Content capture (#700, LiteLLM parity): the audio bytes are NOT
    // captured — the file is represented by its sha256 (exactly what LiteLLM
    // logs for transcription input); the text form fields (model, prompt,
    // language, …) are captured verbatim, POST-redaction so a masked
    // `prompt` field stays masked in the exported content.
    let content_cap = content_capture_cap(
        snapshot
            .observability_exporters
            .entries()
            .iter()
            .map(|e| &e.value),
    );
    let captured_prompt = crate::usage_attr::CapturedRequest::new(content_cap, || {
        captured_transcription_fields(&fields)
    });
    if let Some(prompt) = &captured_prompt {
        prompt.note_for_failure();
    }

    let model_rl =
        crate::quota::ModelRateLimit::from_model(&model_name, &model_entry.id, &model_entry.value);
    let mut reservation = crate::quota::enforce(state, snapshot, auth, Some(&model_rl)).await?;

    // Static labels for telemetry — this dispatch serves
    // both audio sub-routes, and logging translations under the
    // transcription label would mislead an operator.
    // Chosen in ONE branch so the endpoint series and the usage event's
    // operation cannot name different routes on the streaming path, which
    // is the only emit inside this function.
    let (retry_endpoint_label, retry_surface): (&'static str, crate::operation::Surface) =
        if upstream_path == "/audio/translations" {
            ("/v1/audio/translations", crate::operation::TRANSLATION)
        } else {
            ("/v1/audio/transcriptions", crate::operation::TRANSCRIPTION)
        };

    // A Model Group walks its targets (AISIX-Cloud#1111); every per-target
    // input — provider, key, URL, upstream id, deadlines — comes from the
    // target.
    *routing_out = crate::attempt::RoutingTelemetry::for_request(&model_entry.value.display_name)
        .with_trace(client_ctx.trace.clone());
    let dispatched = crate::routing::dispatch_with_failover(
        state,
        snapshot,
        auth,
        &mut reservation,
        client_ctx,
        crate::dispatch::CredentialSurface::OpenAiOperation,
        &model_name,
        &model_entry,
        routing_out,
        |_| true,
        |_| None,
        |target, timeouts| {
            let fields = &fields;
            async move {
                let model = &target.model;
                let provider = crate::dispatch::require_provider(model)?;
                let upstream_model = crate::dispatch::require_upstream_model(model)?.to_string();
                let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;
                crate::dispatch::refuse_cloud_platform_key(
                    &pk_entry.value,
                    model,
                    &format!("/v1{upstream_path}"),
                )?;
                let api_key = crate::dispatch::require_api_key(&pk_entry.value, model)?;

                let azure = crate::dispatch::is_azure_key(&pk_entry.value);
                let (url, auth, token_wait) = if azure {
                    let operation = if upstream_path == "/audio/translations" {
                        aisix_provider_azure_openai::AzureOperation::AudioTranslations
                    } else {
                        aisix_provider_azure_openai::AzureOperation::AudioTranscriptions
                    };
                    let deadline = if stream_requested {
                        timeouts.stream
                    } else {
                        timeouts.request
                    };
                    crate::dispatch::azure_upstream(&pk_entry, &upstream_model, operation, deadline)
                        .await
                        .map_err(|e| {
                            ProxyError::Bridge(crate::cooldown::note_failure(
                                &state.runtime_status,
                                &target.id,
                                model.cooldown.as_ref(),
                                e,
                            ))
                        })?
                } else {
                    // Cache key must be `'static`; both callers pass fixed literals.
                    let url_cache_key: &'static str = if upstream_path == "/audio/translations" {
                        "proxy/audio/translations"
                    } else {
                        "proxy/audio/transcriptions"
                    };
                    let url = aisix_gateway::url_cache::cached_endpoint_url(
                        &pk_entry.id,
                        url_cache_key,
                        // Every resolve_base_url input, via the shared constructor
                        // (#1017: the resolved URL depends on the vendor too), plus the
                        // per-call path.
                        &{
                            let [base, vendor, adapter] =
                                crate::dispatch::pk_url_fingerprint(&pk_entry.value);
                            [base, vendor, adapter, upstream_path]
                        },
                        || {
                            let base = crate::dispatch::resolve_base_url(&pk_entry.value)?;
                            Ok::<_, crate::error::ProxyError>(crate::dispatch::build_openai_url(
                                &base,
                                upstream_path,
                            ))
                        },
                    )?;
                    let auth_hv = header::HeaderValue::from_str(&format!("Bearer {api_key}"))
                        .map_err(|e| {
                            ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
                                "api key contains invalid header chars: {e}"
                            )))
                        })?;
                    (url, (header::AUTHORIZATION, auth_hv), Duration::ZERO)
                };
                let provider_label = provider.to_ascii_lowercase();

                // The upload's form with `model` rewritten.
                let mut form = crate::form_body::FormBody::new();
                for (name, file_name, content_type, data) in fields {
                    let data = if name == "model" {
                        Bytes::copy_from_slice(upstream_model.as_bytes())
                    } else {
                        data.clone()
                    };
                    form.part(
                        name,
                        file_name.as_deref(),
                        content_type
                            .as_deref()
                            .filter(|ct| crate::form_body::check_media_type(ct).is_ok()),
                        data,
                    );
                }

                // Build headers explicitly so the PK's `request.default_headers` and
                // `request.forward_client_headers` can inject operator/client headers
                // (AISIX-Cloud#867 follow-up). The body is a multipart form, so the JSON
                // body-field overrides don't apply here — only headers do. Content-Type
                // is the form's own. Reserved auth
                // headers are protected by `apply_request_headers`.
                let mut headers = axum::http::HeaderMap::new();
                form.insert_headers(&mut headers);
                headers.insert(auth.0.clone(), auth.1);
                let rid_hv = header::HeaderValue::from_str(request_id).map_err(|e| {
                    ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
                        "request_id contains invalid header chars: {e}"
                    )))
                })?;
                headers.insert(
                    header::HeaderName::from_static("x-aisix-request-id"),
                    rid_hv,
                );
                aisix_gateway::apply_request_headers(
                    &mut headers,
                    &crate::dispatch::upstream_header_ctx(
                        &pk_entry.value,
                        &pk_entry.id,
                        model,
                        &target.id,
                        client_ctx,
                    ),
                    auth.0.as_str(),
                );

                let client =
                    crate::http_client::client_for(pk_entry.value.upstream_connection().as_ref());
                let tracker = &state.runtime_status;
                let display_name: &str = &model.display_name;
                let model_id: &str = &target.id;
                let cooldown_cfg = model.cooldown.as_ref();
                // Send, check the status, and — unless the answer is a stream being
                // relayed — read the body as one retryable unit. See the same shape in
                // rerank.rs for why `note_failure` stays per attempt. A relayed stream
                // leaves the retryable unit at the status check: once its first frame
                // is on the wire there is no failing over left to do.
                let request_budget = timeouts.request;
                let stream_budget = timeouts.stream;
                let (upstream_headers, upstream_body) = match {
                    let mut req = url
                        .clone()
                        .post_on(&client)
                        .headers(headers.clone())
                        .body(form.into_body());
                    // #554/#911: a buffered audio call takes the per-model E2E
                    // request timeout like the other direct-upstream paths
                    // (count_tokens/rerank/responses), so a slow/blackholed audio
                    // provider fails over and the model's timeout cooldown can
                    // engage. A relayed stream must NOT carry it: reqwest's
                    // request-level timeout bounds the body read too, so it would
                    // cut the transcript off mid-stream (#998). That path bounds the
                    // connect phase and each chunk by the stream budget instead —
                    // the same split `/v1/responses` uses. A stream held back for
                    // an output scan takes the same split: past a fail-open
                    // buffer cap it is relayed from mid-stream.
                    if !stream_requested {
                        if let Some(d) = request_budget {
                            req = req.timeout(d.saturating_sub(token_wait));
                        }
                    }
                    let connect_deadline = if stream_requested {
                        stream_budget.map(|d| d.saturating_sub(token_wait))
                    } else {
                        None
                    };
                    async move {
                        // `reqwest_error_to_bridge`, not a bare `Transport`: an
                        // elapsed `timeout` has to surface as `BridgeError::Timeout`
                        // or it is indistinguishable from a connection fault. That
                        // distinction now decides whether the default retry budget
                        // is spent on it (`RetryBudget::covers`) — classifying a
                        // timeout as transport made the model's own timeout get
                        // retried, turning a 400ms budget into ~2s.
                        let send_started = Instant::now();
                        let resp = crate::stream_timeout::send_with_deadline(
                            req,
                            connect_deadline,
                            send_started,
                        )
                        .await
                        .map_err(|be| {
                            crate::cooldown::note_failure(tracker, model_id, cooldown_cfg, be)
                        })?;

                        let status = resp.status();
                        if !status.is_success() {
                            return Err(crate::cooldown::note_failure(
                                tracker,
                                model_id,
                                cooldown_cfg,
                                aisix_gateway::upstream_error_within(
                                    connect_deadline,
                                    resp,
                                    |resp| crate::dispatch::held_route_http_error(azure, resp),
                                )
                                .await,
                            ));
                        }

                        // Relay response headers that matter for the client.
                        let upstream_headers = resp.headers().clone();
                        // The caller asked to stream and the upstream answered one:
                        // hand the live response on so its frames reach the caller
                        // as they arrive (#998). Everything else — including a
                        // provider that ignored `stream=true` and replied with a
                        // JSON transcript — is read whole, so the usage, duration
                        // and output-guardrail passes below still see a body.
                        if live_relay && is_event_stream(&upstream_headers) {
                            let body = AudioUpstreamBody::Live {
                                body: Box::pin(aisix_gateway::upstream_body_stream(resp)),
                                released_unscanned: false,
                            };
                            return Ok((upstream_headers, body));
                        }
                        // A stream held back for an output scan is bounded by
                        // the chain's buffer cap, like every other hold-back.
                        if stream_requested && is_event_stream(&upstream_headers) {
                            let body = read_held_transcript(
                                resp,
                                hold_cap,
                                stream_budget,
                                AudioFinish::new(display_name),
                                send_started,
                            )
                            .await
                            .map_err(|be| {
                                crate::attempt::count_held_stream_cut(
                                    &be,
                                    state,
                                    model_id,
                                    send_started,
                                );
                                crate::cooldown::note_failure(tracker, model_id, cooldown_cfg, be)
                            })?;
                            return Ok((upstream_headers, body));
                        }
                        let read = async {
                            match stream_budget.filter(|_| stream_requested) {
                                // No request-level timeout was set on the live path,
                                // so bound this read rather than leaving it open.
                                Some(d) => {
                                    tokio::time::timeout(d, aisix_gateway::upstream_body(resp))
                                        .await
                                        .map_err(|_| aisix_gateway::BridgeError::Timeout {
                                            elapsed_ms: d.as_millis() as u64,
                                            cause: String::new(),
                                        })?
                                        .map_err(|e| {
                                            aisix_gateway::upstream_body_read_error(
                                                &e,
                                                send_started,
                                            )
                                        })
                                }
                                None => aisix_gateway::upstream_body(resp).await.map_err(|e| {
                                    aisix_gateway::upstream_body_read_error(&e, send_started)
                                }),
                            }
                        };
                        let body_bytes = read.await.map_err(|be| {
                            crate::cooldown::note_failure(tracker, model_id, cooldown_cfg, be)
                        })?;
                        Ok((upstream_headers, AudioUpstreamBody::Buffered(body_bytes)))
                    }
                }
                .await
                {
                    Ok(v) => v,
                    Err(err) => return Err(ProxyError::Bridge(err)),
                };
                Ok((
                    upstream_headers,
                    upstream_body,
                    provider_label,
                    pk_entry.id.to_string(),
                    upstream_model,
                    stream_budget,
                ))
            }
        },
    )
    .await;
    let crate::routing::Dispatched {
        value:
            (upstream_headers, upstream_body, provider_label, pk_id, upstream_model, stream_budget),
        target,
        attempt_started,
        member_reservation,
        in_flight,
    } = match dispatched {
        Ok(d) => d,
        Err(e) => {
            reservation
                .commit_tokens(aisix_ratelimit::TokenCharge::NONE)
                .await;
            return Err(e);
        }
    };
    // Fold the target's model-layer reservation in (AISIX-Cloud#1087) so
    // one commit — or the stream guard — bills the member's TPM/TPD too.
    let mut reservation = reservation;
    if let Some(member) = member_reservation {
        reservation.merge(member);
    }

    state.health.record_success(&target.model.display_name);
    state.runtime_status.mark_healthy(&target.id);

    let mut over_cap = false;
    let body_bytes = match upstream_body {
        AudioUpstreamBody::Buffered(bytes) => bytes,
        AudioUpstreamBody::OverCap(held) => {
            over_cap = true;
            held
        }
        // #998: forward the upstream's SSE frames as they arrive. The
        // caller sees the same wire bytes it would get straight from the
        // provider, at the same pace; a side-channel decoder reads the
        // terminal `transcript.text.done` off the same stream so the
        // request is still billed and attributed.
        AudioUpstreamBody::Live {
            body,
            released_unscanned,
        } => {
            if released_unscanned {
                crate::guardrail_stream::release_output_buffer_unscanned(&resolved_chain);
            }
            // Duration cost basis (#457): what the terminal event's usage
            // reports, else what the uploaded file says — the buffered
            // path's precedence. Probed here, while `fields` is still in
            // scope; the event is read at end-of-stream.
            let probed_seconds = fields
                .iter()
                .find(|(name, ..)| name == "file")
                .and_then(|(.., data)| probe_audio_duration_seconds(data));

            // #450/#688: the reservation outlives the handler. The
            // concurrency slot stays held until the stream ends, and the
            // terminal token cost is applied to TPM/TPD from the guard —
            // the sync analog of the buffered path's `commit_tokens`.
            let post_stream_keys = reservation.keys();
            let stream_hold = reservation.into_stream_hold();
            let limiter = std::sync::Arc::clone(&state.limiter);
            // least_busy: the target stays busy until the relay ends.
            let stream_tail =
                crate::stream_tail::StreamTail::new(&state.livez, (stream_hold, in_flight));
            let tail = stream_tail.clone();

            // A window chain holds each window until it scans clean;
            // monitor-only output chains still get their end-of-stream
            // observation (AISIX-Cloud#1010). Any other block-capable chain
            // never reaches here — `live_relay` sent it down the buffered
            // path.
            let chain = std::sync::Arc::new(resolved_chain);
            let window = windowed
                .then(|| TranscriptWindow::new(&chain, content_cap, &upstream_model))
                .flatten();
            let eos_scan = (aisix_guardrails::Guardrail::runs_on_output(chain.as_ref())
                && window.is_none()
                && !released_unscanned)
                .then(|| {
                    crate::guardrail_stream::EosOutputScan::new(
                        std::sync::Arc::clone(&chain),
                        upstream_model.clone(),
                    )
                });

            let state_c = state.clone();
            let request_id_c = request_id.to_string();
            let model_id_c = target.id.clone();
            let model_name_c = model_name.clone();
            let provider_c = provider_label.clone();
            let upstream_model_c = upstream_model.clone();
            let pk_id_c = pk_id.clone();
            let api_key_id_c = auth.entry.id.clone();
            let applied_c = applied_guardrails.clone();
            // The chain itself does not survive into the relay closure, so
            // clone the audit handle here — the same line `applied` is
            // snapshotted — and read it at end-of-stream. It carries the
            // input-side hits and a window hold's enforced ones; without a
            // window the end-of-stream scan is monitor-only by construction
            // and writes no enforced hit of its own (AISIX-Cloud#1330 /
            // #1024).
            let audit_c = audit_out.clone();
            let redactions_c = redactions.clone();
            let input_monitor_hits = monitor_hits.clone();
            let client_c = client_ctx.clone();
            // The winner's event measures its own attempt, to the end of the
            // stream — not the attempts that failed before it (#655).
            let winner_c = routing_out.winner().cloned();

            let read_timeout = crate::stream_timeout::ReadTimeoutSignal::default();
            let relayed = transcription_relay(
                complete_audio_events(
                    crate::stream_timeout::with_read_timeout_bytes(
                        body,
                        stream_budget,
                        read_timeout.clone(),
                    ),
                    read_timeout.clone(),
                    AudioFinish::new(&model_name),
                ),
                read_timeout,
                content_cap,
                eos_scan,
                window,
                stream_tail,
                move |outcome| {
                    let usage = outcome.usage.clone().unwrap_or_default();
                    let duration_seconds =
                        duration_cost_basis(outcome.duration_seconds, || probed_seconds);
                    let total = u64::from(usage.prompt_tokens) + u64::from(usage.completion_tokens);
                    for key in &post_stream_keys {
                        limiter.add_tokens_post_stream(
                            key,
                            aisix_ratelimit::TokenCharge::reported(total),
                        );
                    }
                    tail.release();
                    if let Some(failure) = &outcome.failure {
                        failure.count_against(&state_c, &model_id_c, attempt_started);
                    }
                    // A stream can outlive several config generations, so
                    // the end-of-stream emit reads a FRESH snapshot rather
                    // than the one the request started on (#941).
                    let snap = state_c.snapshot.load();
                    let pk = crate::usage_attr::ResolvedPk::resolve(&snap, &pk_id_c);
                    let captured_content =
                        captured_prompt.map(|request| request.answered(&outcome.text()));
                    let mut monitor_hits = input_monitor_hits;
                    monitor_hits.extend(outcome.output_hits.iter().cloned());
                    let mut redactions = redactions_c;
                    crate::redact::merge_counts(&mut redactions, outcome.output_redactions.clone());
                    let guardrail_blocked = outcome.refusal.is_some();
                    let winner = winner_c.map(|mut w| {
                        w.latency_ms = crate::attempt::ms_since(attempt_started);
                        w
                    });
                    let status = crate::attempt::guarded_stream_status(
                        guardrail_blocked,
                        outcome.reached_end,
                        outcome.failure.as_ref(),
                    );
                    if let Some(first_frame) = outcome.first_frame {
                        let caller =
                            crate::request_metrics::Caller::from_api_key_id(&snap, &api_key_id_c);
                        crate::request_metrics::record_stream_ttft(
                            &state_c,
                            retry_endpoint_label,
                            caller.as_caller(),
                            crate::request_metrics::Upstream {
                                provider: &provider_c,
                                model: &model_name_c,
                                upstream_model: &upstream_model_c,
                                pk: pk.labels(),
                                stream: true,
                                ..Default::default()
                            },
                            status,
                            first_frame.saturating_duration_since(attempt_started),
                            first_frame.saturating_duration_since(dispatch_started),
                        );
                    }
                    emit_usage_event(
                        &state_c,
                        &snap,
                        &pk,
                        &request_id_c,
                        &model_id_c,
                        &model_name_c,
                        &api_key_id_c,
                        retry_endpoint_label,
                        retry_surface,
                        &provider_c,
                        &upstream_model_c,
                        &applied_c,
                        // A caller that walked away mid-transcript is
                        // reported as 499, an upstream failure as that
                        // failure's status, matching the other streaming
                        // surfaces — the upstream work still happened, so
                        // the event is emitted either way.
                        status,
                        crate::attribution::response_elapsed(dispatch_started),
                        &usage,
                        duration_seconds,
                        &client_c,
                        redactions,
                        monitor_hits,
                        guardrail_blocked,
                        captured_content.as_ref(),
                        &audit_c,
                        crate::attempt::stream_error_fields(
                            outcome.refusal.as_ref(),
                            outcome.failure.as_ref(),
                        ),
                        winner.as_ref(),
                    );
                },
            );
            let mut out = axum::response::Response::new(axum::body::Body::from_stream(
                crate::sse_keepalive::with_heartbeat(
                    Box::pin(relayed),
                    crate::sse_keepalive::interval(),
                ),
            ));
            copy_response_header(&upstream_headers, &mut out, header::CONTENT_TYPE);
            return Ok(AudioDispatchSuccess {
                usage_handled_by_stream: true,
                response: out,
                model_name,
                provider: provider_label,
                model_id: target.id.clone(),
                provider_key_id: pk_id.clone(),
                upstream_model,
                // The Drop guard owns the emit; the handler must not
                // double-emit with the counts it cannot see yet.
                usage: None,
                // Not known until the stream ends; the guard's emit owns it.
                duration_seconds: 0.0,
                applied_guardrails,
                redactions,
                monitor_hits,
                guardrail_blocked: false,
                failure: None,
                // The guard's emit carries the captured content too.
                captured_content: None,
            });
        }
    };

    // Parse the response body best-effort for a `usage` token block
    // (gpt-4o-transcribe returns one; whisper-1 returns none, and the
    // `text`/`srt`/`vtt` response_formats aren't JSON at all). Parse
    // failure or absence → None → zero-token emit. Done before the
    // bytes move into the Body.
    //
    // A `stream=true` transcription answers with SSE instead of a JSON
    // object, so the parse above finds nothing — the counts ride the
    // terminal `transcript.text.done` event. Without the second read the
    // whole streaming surface bills zero and never moves TPM/TPD.
    let observed = observe_buffered_transcript(&upstream_headers, &body_bytes).unwrap_or_default();
    if let Some(failure) = &observed.failure {
        failure.count_against(state, &target.id, attempt_started);
    }
    let usage = serde_json::from_slice::<Value>(&body_bytes)
        .ok()
        .as_ref()
        .and_then(extract_token_usage)
        .or(observed.usage);

    // Duration cost basis (#457): what the upstream reported, else what
    // the uploaded file says. The probe runs only when the response
    // carried nothing, so the common `json` path never pays for it. A
    // buffered stream reports it on its terminal event, like the tokens.
    let duration_seconds = duration_cost_basis(
        upstream_duration_seconds(&body_bytes).or(observed.duration_seconds),
        || {
            fields
                .iter()
                .find(|(name, ..)| name == "file")
                .and_then(|(.., data)| probe_audio_duration_seconds(data))
        },
    );

    // #911 [21]: commit the actual token cost so TPM/TPD is enforced for the
    // audio transcription/translation endpoints like chat + embeddings.
    // Pre-fix the reservation dropped uncommitted and the counter never moved.
    let total_tokens = usage.as_ref().map_or(0, |u| {
        u64::from(u.prompt_tokens) + u64::from(u.completion_tokens)
    });
    reservation
        .commit_tokens(aisix_ratelimit::TokenCharge::reported(total_tokens))
        .await;

    // #696: run the output guardrail chain on the transcript — it is
    // caller-visible model output, scanned like chat's replies. Pre-fix an
    // output block/mask enforced on /v1/chat/completions was bypassable by
    // transcribing audio. The upstream already billed (tokens committed
    // above), so a block returns the redacted 422 while keeping the billed
    // usage marked `guardrail_blocked` — same as completions #911 [23].
    // A held stream is scanned and masked by the transcript its frames
    // carry, never by its SSE framing: a value split across deltas is seen
    // whole, and a keyword that only appears in the framing is not.
    // A stream of no shape the frames are read by is still scanned and
    // masked as raw text.
    let mut body_bytes = body_bytes;
    let mut held = (is_event_stream(&upstream_headers) && !over_cap)
        .then(|| crate::sse_window::read_held(&body_bytes, transcript_frame_class))
        .filter(crate::sse_window::HeldFrames::recognised);
    if aisix_guardrails::Guardrail::runs_on_output(&resolved_chain) {
        let scan = match &held {
            Some(held) => TranscriptScan {
                text: held.scan_text(),
                undecodable: std::str::from_utf8(&body_bytes).is_err(),
            },
            None => transcription_output_text(&body_bytes),
        };
        // `(guardrail_name, unavailable)` for the refusal to answer with,
        // set by either arm below so the two share one exit.
        let mut refusal: Option<(Option<String>, Option<String>)> = None;
        if over_cap {
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::output_buffer_owner(&resolved_chain),
                guardrail_hook = "output",
                model = %model_name,
                max_buffer_bytes = hold_cap.0,
                "streaming audio transcript exceeded buffer cap; failing closed",
            );
            aisix_guardrails::Guardrail::record_output_buffer_exceeded(&resolved_chain);
            refusal = Some((
                None,
                Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED.to_owned()),
            ));
        }
        // A response the gateway cannot decode is scanned as a lossy copy,
        // so the bytes `from_utf8_lossy` replaced reach the caller having
        // been read by nothing. Refuse when a member of the chain both
        // reads the response AND fails closed on it — the predicate and
        // tag `/mcp`'s tool-result arm uses, and the response-side mirror
        // of the one `/v1/messages` and `/v1/messages/count_tokens` apply
        // to a request body they cannot parse. Otherwise the transcript is
        // released unscreened in part, which is a bypass and is recorded
        // as one; the decodable text is still scanned below, so only the
        // undecodable bytes go unread.
        if refusal.is_none() && scan.undecodable {
            if aisix_guardrails::Guardrail::refuses_unevaluable_output(&resolved_chain) {
                tracing::warn!(
                    guardrail_hook = "output",
                    model = %model_name,
                    "cannot decode audio transcript response for guardrails; blocking",
                );
                refusal = Some((None, Some(crate::error::TAG_UNSCANNABLE_BODY.to_owned())));
            } else {
                resolved_chain.record_unevaluable_output_bypass(crate::error::TAG_UNSCANNABLE_BODY);
            }
        }
        if refusal.is_none() {
            let synth = ChatResponse {
                provider_fields: Default::default(),
                logprobs: None,
                more_choices: Vec::new(),
                id: String::new(),
                model: model_name.clone(),
                message: ChatMessage::assistant(scan.text),
                finish_reason: FinishReason::Stop,
                usage: UsageStats::default(),
                service_tier: None,
            };
            // A mask rewrites the transcript before it reaches the caller. A
            // held stream is masked by the text the check read, so a value
            // split across deltas is masked, in every frame repeating it.
            let verdict = crate::redact::Screening {
                chain: &resolved_chain,
                dir: crate::redact::Direction::Output,
                model: None,
                signed: Vec::new(),
                unreleased: Vec::new(),
                joined: true,
                redactions: &mut redactions,
                monitor_hits: &mut monitor_hits,
            }
            .run(
                &mut (&mut held, &mut body_bytes, synth),
                |(held, body_bytes, synth), rewritten| {
                    if !rewritten {
                        return crate::redact::chat_response_whole_text(synth, rewritten);
                    }
                    let text = match held.as_ref() {
                        Some(held) => held.scan_text(),
                        None => transcription_output_text(body_bytes).text,
                    };
                    crate::redact::WholeText::Response(std::borrow::Cow::Owned(
                        crate::guardrail_stream::synth_chat_response(&synth.model, text),
                    ))
                },
                |g, (held, body_bytes, _)| {
                    if let Some(held) = held.as_mut() {
                        return held.mask(g);
                    }
                    let masked = crate::redact::redact_transcription_response(g, body_bytes);
                    masked.map_or_else(Default::default, |(rewritten, counts)| {
                        **body_bytes = Bytes::from(rewritten);
                        counts
                    })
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
                    model = %model_name,
                    reason = %reason,
                    "guardrail blocked audio transcript response",
                );
                refusal = Some((guardrail_name, unavailable));
            }
        }
        if let Some((guardrail_name, unavailable)) = refusal {
            let block = crate::error::guardrail_block_error(
                "response",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            );
            let failure = crate::attempt::StreamFailure {
                status: block.status().as_u16(),
                error_class: crate::attempt::GUARDRAIL_BLOCK_CLASS,
                error_message: crate::attempt::gateway_error_message(&block),
                cause: None,
            };
            return Ok(AudioDispatchSuccess {
                usage_handled_by_stream: false,
                response: block.into_response(),
                model_name,
                provider: provider_label,
                model_id: target.id.clone(),
                provider_key_id: pk_id.clone(),
                upstream_model: upstream_model.clone(),
                usage,
                duration_seconds,
                applied_guardrails,
                redactions,
                monitor_hits: monitor_hits.clone(),
                guardrail_blocked: true,
                failure: Some(failure),
                // The blocked transcript never reached the client — no
                // content capture, matching the chat surface. A transcript
                // refused at the buffer cap records the prompt alone, as
                // every other route's cap refusal does.
                captured_content: captured_prompt
                    .filter(|_| over_cap)
                    .map(|request| request.answered("")),
            });
        }
    }

    let mut transcript = None;
    if let Some(held) = held {
        let held = held.finish();
        body_bytes = Bytes::from(held.bytes);
        transcript = Some(held.text);
    }

    // Content capture (#700): the transcript the caller sees — read from
    // the POST-redaction body so masked PII stays masked in the exported
    // content.
    let captured_content = captured_prompt.map(|request| {
        request.answered(
            &transcript.unwrap_or_else(|| String::from_utf8_lossy(&body_bytes).into_owned()),
        )
    });

    let mut out = axum::response::Response::new(axum::body::Body::from(body_bytes));
    copy_response_header(&upstream_headers, &mut out, header::CONTENT_TYPE);
    Ok(AudioDispatchSuccess {
        usage_handled_by_stream: false,
        response: out,
        model_name,
        provider: provider_label,
        model_id: target.id.clone(),
        provider_key_id: pk_id.clone(),
        upstream_model,
        usage,
        duration_seconds,
        applied_guardrails,
        redactions,
        monitor_hits,
        guardrail_blocked: false,
        failure: observed.failure,
        captured_content,
    })
}

/// What the output guardrail chain gets to read, and whether the
/// plain-text fallback had to decode lossily to produce it.
struct TranscriptScan {
    /// The caller-visible transcript text.
    text: String,
    /// The response is not valid UTF-8, so `text` is a lossy rendering:
    /// the bytes it replaced are relayed to the caller without any scan
    /// having seen them. The caller of this function decides what that
    /// costs — see the `refuses_unevaluable_output` gate above.
    ///
    /// This is narrower than "the scan covered every byte", and must not
    /// be read as that invariant. A JSON body carrying neither `text` nor
    /// `segments[].text` yields an empty transcript and reports `false`,
    /// because nothing failed to decode — and here that is indistinguishable
    /// from the empty transcript a silent recording legitimately returns.
    undecodable: bool,
}

/// The caller-visible transcript text for output-guardrail scanning (#696):
/// the JSON `text` field plus `segments[].text` (`json` / `verbose_json`
/// response formats — segments are scanned too so a response carrying text
/// only in segments can't bypass the check), or the raw body for the
/// plain-text formats (`text` / `srt` / `vtt`). A held SSE stream is read
/// by its frames instead ([`crate::sse_window::read_held`]).
///
/// A JSON body is decodable by construction — `serde_json` produced the
/// strings — so only the plain-text fallback can report otherwise.
fn transcription_output_text(body: &[u8]) -> TranscriptScan {
    // A plain-text transcript of digits alone is JSON too, a number.
    let json = serde_json::from_slice::<Value>(body).ok();
    if let Some(json) = json.filter(Value::is_object) {
        let mut parts: Vec<&str> = Vec::new();
        if let Some(t) = json.get("text").and_then(|t| t.as_str()) {
            parts.push(t);
        }
        if let Some(segments) = json.get("segments").and_then(|s| s.as_array()) {
            parts.extend(
                segments
                    .iter()
                    .filter_map(|s| s.get("text").and_then(|t| t.as_str())),
            );
        }
        return TranscriptScan {
            text: parts.join("\n"),
            undecodable: false,
        };
    }
    match std::str::from_utf8(body) {
        Ok(text) => TranscriptScan {
            text: text.to_owned(),
            undecodable: false,
        },
        Err(_) => TranscriptScan {
            text: String::from_utf8_lossy(body).into_owned(),
            undecodable: true,
        },
    }
}

/// JSON passthrough for `/v1/audio/speech` — returns binary audio bytes.
/// Returns `(response, provider_label, model_id)`; `model_id` lets the
/// handler attribute a (zero-token) UsageEvent (#406).
/// Build a [`ChatFormat`](aisix_gateway::ChatFormat) from the speech `input`
/// text so the input guardrail chain can scan it (#545). Never sent upstream.
fn speech_input_to_chat(model: &str, body: &Value) -> aisix_gateway::ChatFormat {
    let messages = ["input", "instructions"]
        .iter()
        .filter_map(|key| body.get(key).and_then(|v| v.as_str()))
        .filter(|s| !s.is_empty())
        .map(|s| aisix_gateway::ChatMessage::user(s.to_string()))
        .collect();
    aisix_gateway::ChatFormat::new(model, messages)
}

#[allow(clippy::type_complexity)]
/// `/v1/audio/speech`'s dispatch result: what the terminal emit needs — a struct rather than
/// the tuple it used to be, matching `AudioDispatchSuccess` above.
struct SpeechDispatchSuccess {
    /// Headers only: the handler attaches the body through
    /// [`relay_bytes`], which owns the request's usage event.
    response: Response,
    /// The upstream audio, bounded by the per-chunk read timeout and
    /// holding the key's concurrency slot until it ends.
    body: std::pin::Pin<Box<dyn futures::Stream<Item = reqwest::Result<Bytes>> + Send>>,
    /// Whether the upstream response is `text/event-stream` (`stream_format: "sse"`).
    is_event_stream: bool,
    /// Set when `body` ended on a read timeout rather than its own end.
    read_timeout: crate::stream_timeout::ReadTimeoutSignal,
    provider: String,
    model_id: String,
    provider_key_id: String,
    /// Provider-side model name, for the `upstream_model` metric label
    /// (AISIX-Cloud#1234).
    upstream_model: String,
    applied_guardrails: Vec<AppliedGuardrail>,
    redactions: crate::redact::RedactionCounts,
    monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    captured_content: Option<CapturedContent>,
    /// When the attempt that answered began (#655).
    attempt_started: Instant,
}

#[allow(clippy::too_many_arguments)]
async fn speech_dispatch(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    mut body: Value,
    request_id: &str,
    client_ctx: &ClientContext,
    audit_out: &mut crate::usage_attr::GuardrailAudit,
    routing_out: &mut crate::attempt::RoutingTelemetry,
) -> Result<SpeechDispatchSuccess, ProxyError> {
    crate::usage_attr::note_failure_request(snapshot, || body.to_string());
    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ProxyError::InvalidRequest("missing `model` field".into()))?
        .to_string();

    let model_entry = crate::model_resolve::resolve_model(snapshot, &model_name)
        .ok_or_else(|| ProxyError::ModelNotFound(model_name.clone()))?;

    if !auth.key().can_access(snapshot, &model_name) {
        return Err(ProxyError::ModelForbidden(model_name.clone()));
    }

    // Client-IP allowlist gate (#557): reject before guardrails / upstream.
    crate::dispatch::check_ip_access(&model_entry.value, &client_ctx.source_ip)?;

    // #545: /v1/audio/speech must run input guardrails. Before this it
    // forwarded the user `input` text (synthesized to audio) with no
    // configured content/DLP check, so a block enforced on
    // /v1/chat/completions was bypassable by switching surface. Run before
    // the rate-limit reservation so a content-policy refusal doesn't burn an
    // RPM slot. (Output is binary audio, not scannable text — no output hook.)
    let guardrail_ctx = aisix_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_entry.id,
        model_tags: Some(&model_entry.value.tags),
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let resolved_chain = state.resolve_guardrails(&guardrail_ctx);
    // Record which guardrails govern this request (#379 parity) for the emitted
    // UsageEvent. Empty when none attached.
    let applied_guardrails = resolved_chain.applied().to_vec();
    *audit_out = resolved_chain.audit_log();
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    let mut redactions = crate::redact::RedactionCounts::new();
    if !resolved_chain.is_empty() {
        // A mask rewrites the body in place, before it is forwarded (#932).
        let verdict = crate::redact::screen_request_body(
            &resolved_chain,
            &model_name,
            &mut body,
            &mut redactions,
            &mut monitor_hits,
            |body| speech_input_to_chat(&model_name, body),
            crate::redact::redact_speech_request,
        )
        .await;
        if let aisix_guardrails::GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } = verdict
        {
            // Per #153 the matched-pattern detail stays in ops logs only.
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "input",
                model = %model_name,
                reason = %reason,
                "guardrail blocked /v1/audio/speech request",
            );
            // A blocked request exports what the success path would have sent.
            if crate::usage_attr::content_cap(snapshot).is_some() {
                crate::redact::redact_speech_request(&resolved_chain.without_audit(), &mut body);
                crate::usage_attr::note_failure_request(snapshot, || body.to_string());
            }
            return Err(crate::error::guardrail_block_error(
                "request",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            ));
        }
    }

    crate::usage_attr::note_failure_request(snapshot, || body.to_string());

    let model_rl =
        crate::quota::ModelRateLimit::from_model(&model_name, &model_entry.id, &model_entry.value);
    let mut reservation = crate::quota::enforce(state, snapshot, auth, Some(&model_rl)).await?;

    // A Model Group walks its targets (AISIX-Cloud#1111). Each attempt builds
    // its own wire body — the `model` field and the PK's `request.*` overrides
    // belong to the target it is sent to.
    let base_body = &body;
    *routing_out = crate::attempt::RoutingTelemetry::for_request(&model_entry.value.display_name)
        .with_trace(client_ctx.trace.clone());
    let dispatched = crate::routing::dispatch_with_failover(
        state,
        snapshot,
        auth,
        &mut reservation,
        client_ctx,
        crate::dispatch::CredentialSurface::OpenAiOperation,
        &model_name,
        &model_entry,
        routing_out,
        |_| true,
        |_| None,
        |target, timeouts| async move {
            let model = &target.model;
            let provider = crate::dispatch::require_provider(model)?;
            let upstream_model = crate::dispatch::require_upstream_model(model)?.to_string();
            let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;
            crate::dispatch::refuse_cloud_platform_key(&pk_entry.value, model, "/v1/audio/speech")?;
            let api_key = crate::dispatch::require_api_key(&pk_entry.value, model)?;

            let provider_label = provider.to_ascii_lowercase();

            // This attempt's body exists only as its wire bytes past this block
            // (see `crate::util::outbound_json`).
            let body = if let Some(fields) =
                crate::util::model_only_fields(base_body, &pk_entry.value, None)
            {
                crate::util::outbound_json(&crate::util::ModelRenamed {
                    fields,
                    model: &upstream_model,
                })?
            } else {
                let mut attempt_body = base_body.clone();
                let body = &mut attempt_body;
                // Rewrite model field.
                if let Some(m) = body.get_mut("model") {
                    *m = Value::String(upstream_model.clone());
                }

                // Apply the PK's `request.*` overrides (body + headers) like the OpenAI
                // bridge's chat() path — /v1/audio/speech is a JSON passthrough that builds
                // the request directly (AISIX-Cloud#867 follow-up). No-op when none set.
                if let Some(r) = pk_entry.value.request.as_ref() {
                    aisix_provider_openai::overrides::apply_request_body_overrides(body, r);
                }
                crate::util::outbound_json(body)?
            };

            let azure = crate::dispatch::is_azure_key(&pk_entry.value);
            let (speech_url, auth, token_wait) = if azure {
                crate::dispatch::azure_upstream(
                    &pk_entry,
                    &upstream_model,
                    aisix_provider_azure_openai::AzureOperation::AudioSpeech,
                    timeouts.stream,
                )
                .await
                .map_err(|e| {
                    ProxyError::Bridge(crate::cooldown::note_failure(
                        &state.runtime_status,
                        &target.id,
                        model.cooldown.as_ref(),
                        e,
                    ))
                })?
            } else {
                let speech_url = aisix_gateway::url_cache::cached_endpoint_url(
                    &pk_entry.id,
                    "proxy/audio/speech",
                    // Every resolve_base_url input (#1017) via the shared constructor.
                    &crate::dispatch::pk_url_fingerprint(&pk_entry.value),
                    || {
                        let base = crate::dispatch::resolve_base_url(&pk_entry.value)?;
                        Ok::<_, crate::error::ProxyError>(crate::dispatch::build_openai_url(
                            &base,
                            "/audio/speech",
                        ))
                    },
                )?;
                let auth_hv =
                    header::HeaderValue::from_str(&format!("Bearer {api_key}")).map_err(|e| {
                        ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
                            "api key contains invalid header chars: {e}"
                        )))
                    })?;
                (speech_url, (header::AUTHORIZATION, auth_hv), Duration::ZERO)
            };
            let mut headers = axum::http::HeaderMap::new();
            headers.insert(auth.0.clone(), auth.1);
            headers.insert(
                header::CONTENT_TYPE,
                header::HeaderValue::from_static("application/json"),
            );
            let rid_hv = header::HeaderValue::from_str(request_id).map_err(|e| {
                ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
                    "request_id contains invalid header chars: {e}"
                )))
            })?;
            headers.insert(
                header::HeaderName::from_static("x-aisix-request-id"),
                rid_hv,
            );
            aisix_gateway::apply_request_headers(
                &mut headers,
                &crate::dispatch::upstream_header_ctx(
                    &pk_entry.value,
                    &pk_entry.id,
                    model,
                    &target.id,
                    client_ctx,
                ),
                auth.0.as_str(),
            );

            let client =
                crate::http_client::client_for(pk_entry.value.upstream_connection().as_ref());
            let tracker = &state.runtime_status;
            let model_id: &str = &target.id;
            let cooldown_cfg = model.cooldown.as_ref();
            // Send and check the status as one retryable unit; the audio bytes are
            // relayed, not read here. See the same shape in rerank.rs for why
            // `note_failure` stays per attempt.
            //
            // #998: the synthesized audio is forwarded chunk by chunk (LiteLLM's
            // `/v1/audio/speech` does the same, explicitly for latency) — a player
            // can start on the first bytes instead of waiting for the whole file.
            // That moves the read out of the retryable unit: once the 200 is on the
            // wire a failed read truncates the download rather than failing over,
            // the same trade `/v1/videos`' content proxy makes.
            let stream_budget = timeouts.stream;
            let upstream_resp = match {
                let req = speech_url
                    .clone()
                    .post_on(&client)
                    .headers(headers.clone())
                    .body(body.clone());
                // #554/#911: reqwest's request-level timeout would bound the
                // body read too and cut a long synthesis off mid-file, so the
                // stream budget bounds the connect phase and each chunk
                // instead — the split every relayed path uses.
                async move {
                    // `reqwest_error_to_bridge`, not a bare `Transport`: an
                    // elapsed `timeout` has to surface as `BridgeError::Timeout`
                    // or it is indistinguishable from a connection fault. That
                    // distinction now decides whether the default retry budget
                    // is spent on it (`RetryBudget::covers`) — classifying a
                    // timeout as transport made the model's own timeout get
                    // retried, turning a 400ms budget into ~2s.
                    let send_started = Instant::now();
                    let resp = crate::stream_timeout::send_with_deadline(
                        req,
                        stream_budget.map(|d| d.saturating_sub(token_wait)),
                        send_started,
                    )
                    .await
                    .map_err(|be| {
                        crate::cooldown::note_failure(tracker, model_id, cooldown_cfg, be)
                    })?;

                    let status = resp.status();
                    if !status.is_success() {
                        return Err(crate::cooldown::note_failure(
                            tracker,
                            model_id,
                            cooldown_cfg,
                            aisix_gateway::upstream_error_within(stream_budget, resp, |resp| {
                                crate::dispatch::held_route_http_error(azure, resp)
                            })
                            .await,
                        ));
                    }
                    Ok(resp)
                }
            }
            .await
            {
                Ok(v) => v,
                Err(err) => return Err(ProxyError::Bridge(err)),
            };
            Ok((
                upstream_resp,
                provider_label,
                pk_entry.id.to_string(),
                upstream_model,
                stream_budget,
            ))
        },
    )
    .await;
    let crate::routing::Dispatched {
        value: (upstream_resp, provider_label, pk_id, upstream_model, stream_budget),
        target,
        attempt_started,
        member_reservation,
        in_flight,
    } = match dispatched {
        Ok(d) => d,
        Err(e) => {
            reservation
                .commit_tokens(aisix_ratelimit::TokenCharge::NONE)
                .await;
            return Err(e);
        }
    };
    // Fold the target's model-layer reservation into the hold below
    // (AISIX-Cloud#1087), so the member's concurrency slot spans the relay too.
    let mut reservation = reservation;
    if let Some(member) = member_reservation {
        reservation.merge(member);
    }

    // Content capture (#700, LiteLLM parity): the post-redaction request
    // body (the `input` text to synthesize) is the prompt; the binary audio
    // response is NOT captured — LiteLLM logs no TTS response either. Built once
    // the upstream has answered: a copy made before would be held for the whole
    // wait.
    let captured_content = content_capture_cap(
        snapshot
            .observability_exporters
            .entries()
            .iter()
            .map(|e| &e.value),
    )
    .map(|cap| {
        CapturedContent::new(
            &serde_json::to_string(&body).unwrap_or_default(),
            "",
            cap as usize,
        )
    });

    state.health.record_success(&target.model.display_name);
    state.runtime_status.mark_healthy(&target.id);

    // #911 [21]: speech synthesis (TTS) reports no token usage — it is billed
    // per input character — so there are no tokens to add to TPM/TPD. The
    // reservation instead becomes a hold that spans the relayed body: the
    // handler returns once the headers are out, so releasing the concurrency
    // slot at handler return would let a key run more simultaneous
    // syntheses than its cap allows (#450).
    let stream_hold = reservation.into_stream_hold();

    let upstream_headers = upstream_resp.headers().clone();
    let read_timeout = crate::stream_timeout::ReadTimeoutSignal::default();
    let signal = read_timeout.clone();
    let body = Box::pin(async_stream::stream! {
        // least_busy: the target stays busy until the relay ends, with
        // the concurrency slot.
        let _hold = (stream_hold, in_flight);
        let inner = crate::stream_timeout::with_read_timeout_bytes(
            aisix_gateway::upstream_body_stream(upstream_resp),
            stream_budget,
            signal,
        );
        futures::pin_mut!(inner);
        while let Some(item) = futures::StreamExt::next(&mut inner).await {
            yield item;
        }
    });
    // `stream_format: "sse"` streams events that say when the audio is done.
    let events = is_event_stream(&upstream_headers);
    let body: UpstreamBytes = if events {
        Box::pin(complete_audio_events(
            body,
            read_timeout.clone(),
            AudioFinish::new(&model_name),
        ))
    } else {
        body
    };
    let mut out = axum::response::Response::new(axum::body::Body::empty());
    copy_response_header(&upstream_headers, &mut out, header::CONTENT_TYPE);
    // Relayed verbatim when the upstream sent one, like `/v1/videos`'
    // content proxy: reqwest strips it only when it decompresses, which it
    // never does for audio. A mid-stream read timeout then shows up as a
    // short read — the intended signal that the download failed rather than
    // a silently truncated file.
    // An event stream may end before a late error the upstream counted in.
    if !events {
        copy_response_header(&upstream_headers, &mut out, header::CONTENT_LENGTH);
    }
    Ok(SpeechDispatchSuccess {
        response: out,
        body,
        is_event_stream: events,
        read_timeout,
        provider: provider_label,
        model_id: target.id.clone(),
        provider_key_id: pk_id.clone(),
        upstream_model,
        applied_guardrails,
        redactions,
        monitor_hits,
        captured_content,
        attempt_started,
    })
}

/// A buffered SSE transcript's last reported cost and first upstream failure.
fn observe_buffered_transcript(headers: &HeaderMap, body: &[u8]) -> Option<StreamedTranscript> {
    if !is_event_stream(headers) {
        return None;
    }
    // The body is already buffered whole, so no frame is still arriving and
    // no bound applies to it here.
    let mut decoder = aisix_gateway::SseDecoder::with_max_frame_bytes(usize::MAX);
    let mut events = decoder.feed(body).ok()?;
    events.extend(decoder.finish().ok()?);
    let mut observed = StreamedTranscript::default();
    for value in events.iter().filter_map(transcript_event_value) {
        // The buffered path accounts for usage on any frame.
        observed.observe_cost(&value);
        observed.record_in_band_failure(&value);
    }
    Some(observed)
}

/// Pull `(prompt_tokens, completion_tokens)` from an audio response
/// `usage` block. gpt-4o-transcribe returns
/// `usage: {type:"tokens", input_tokens, output_tokens, ...}`;
/// whisper-1 (and the `text`/`srt`/`vtt` response formats) return no
/// token block → `None`. An OpenAI-compatible upstream may report the
/// counts in chat's `prompt_tokens` / `completion_tokens` instead. Spec:
/// <https://platform.openai.com/docs/api-reference/audio/json-object>
fn extract_token_usage(body: &Value) -> Option<UsageStats> {
    let usage = body.get("usage")?;
    let count = |audio: &str, chat: &str| {
        usage
            .get(audio)
            .and_then(Value::as_u64)
            .or_else(|| usage.get(chat).and_then(Value::as_u64))
    };
    let field = |audio: &str, chat: &str| usage.get(audio).or_else(|| usage.get(chat));
    let input = count("input_tokens", "prompt_tokens")? as u32;
    let output = count("output_tokens", "completion_tokens").unwrap_or(0) as u32;
    // The token-billed transcription usage splits its input side as
    // `input_token_details: {text_tokens, audio_tokens}`.
    let modality = aisix_gateway::ModalityTokens::from_openai_details(
        field("input_token_details", "prompt_tokens_details"),
        field("output_token_details", "completion_tokens_details"),
    );
    Some(UsageStats {
        modality,
        upstream_total_tokens: crate::usage_attr::reported_total_tokens(Some(usage)).unwrap_or(0),
        ..UsageStats::new(input, output)
    })
}

/// Extract token usage from a `/v1/audio/speech` SSE `speech.audio.done` event.
///
/// Maps `input_tokens` to prompt tokens, `output_tokens` to completion tokens
/// and `completion_audio_tokens`, and `total_tokens` to `upstream_total_tokens`.
pub(crate) fn speech_done_usage(event: &Value) -> Option<UsageStats> {
    if event.get("type").and_then(Value::as_str) != Some("speech.audio.done") {
        return None;
    }
    let mut usage = extract_token_usage(event)?;
    if usage.modality.completion_audio_tokens.is_none() {
        usage.modality.completion_audio_tokens = Some(usage.completion_tokens);
    }
    Some(usage)
}

/// Stream reader for relayed `/v1/audio/speech` SSE responses on passthrough
/// routes. Speech tokens are recorded for billing and observability, and do
/// not count toward TPM.
#[derive(Default)]
pub(crate) struct SpeechStreamReader {
    usage: Option<UsageStats>,
}

impl SpeechStreamReader {
    pub(crate) fn new() -> Self {
        Self::default()
    }
}

#[async_trait::async_trait]
impl crate::token_estimate::StreamReader for SpeechStreamReader {
    fn observe(&mut self, event: &Value) -> bool {
        if let Some(usage) = speech_done_usage(event) {
            self.usage = Some(match &self.usage {
                Some(previous) => previous.max_fieldwise(&usage),
                None => usage,
            });
            return true;
        }
        event
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|t| t.starts_with("speech.audio."))
    }

    fn reported(&self) -> bool {
        self.usage.is_some()
    }

    async fn count_ahead(&mut self, _delivered: bool) {}

    fn settle(
        self: Box<Self>,
        _delivered: bool,
        _estimate: bool,
    ) -> crate::token_estimate::AnswerRecord {
        crate::token_estimate::AnswerRecord {
            usage: self.usage.unwrap_or_default(),
            charged_tokens: 0,
            ..Default::default()
        }
    }
}

/// Audio length in seconds as the upstream reported it.
///
/// OpenAI's transcription object has two shapes: the default `json` format
/// carries `usage: {type: "duration", seconds: N}`, and `verbose_json`
/// carries a top-level `duration`. Mistral reports
/// `usage.prompt_audio_seconds`. None is present on the `text` / `srt` /
/// `vtt` formats — those response bodies are not JSON at all — which is what
/// `probe_audio_duration_seconds` covers.
/// <https://platform.openai.com/docs/api-reference/audio/json-object>
/// <https://docs.mistral.ai/api/endpoint/audio/transcriptions>
fn upstream_duration_seconds(body: &[u8]) -> Option<f64> {
    duration_from_response(&serde_json::from_slice::<Value>(body).ok()?)
}

/// [`upstream_duration_seconds`] over an already-parsed object — a JSON
/// body, one SSE event of a streamed transcription, or a Realtime
/// transcription event.
pub(crate) fn duration_from_response(json: &Value) -> Option<f64> {
    let from_usage = json
        .get("usage")
        .and_then(|u| u.get("seconds").or_else(|| u.get("prompt_audio_seconds")))
        .and_then(Value::as_f64);
    let seconds = from_usage.or_else(|| json.get("duration").and_then(Value::as_f64))?;
    (seconds.is_finite() && seconds > 0.0).then_some(seconds)
}

/// The largest audio length the control plane can store: its column is
/// `numeric(12,3)`.
const MAX_AUDIO_DURATION_SECONDS: f64 = 999_999_999.999;

/// The duration a transcription is priced on: what the upstream reported,
/// else what the uploaded file says, else 0.
///
/// Both sources are untrusted — a caller writes the file header, and an
/// upstream can report anything — so a length the control plane cannot
/// store is treated as not measured (0) rather than emitted, where it
/// would fail the whole usage batch on ingest.
fn duration_cost_basis(reported: Option<f64>, probe: impl FnOnce() -> Option<f64>) -> f64 {
    let (seconds, source) = match reported {
        Some(seconds) => (seconds, "upstream"),
        None => match probe() {
            Some(seconds) => (seconds, "uploaded file"),
            None => return 0.0,
        },
    };
    storable_duration(seconds, source)
}

/// `seconds`, or 0 when it exceeds [`MAX_AUDIO_DURATION_SECONDS`].
pub(crate) fn storable_duration(seconds: f64, source: &str) -> f64 {
    if seconds <= MAX_AUDIO_DURATION_SECONDS {
        return seconds;
    }
    tracing::warn!(
        source,
        seconds,
        "audio duration exceeds what usage can record; treating it as not measured"
    );
    0.0
}

/// Audio length in seconds read off the uploaded file.
///
/// The fallback for every response format that carries no duration. Cost
/// basis must not depend on which `response_format` the caller picked —
/// otherwise `response_format=text` is an unmetered channel, the same
/// shape of bypass as an unbilled stream.
///
/// Header/metadata parse only: `lofty` reads container and codec
/// properties without decoding audio, so an arbitrary caller upload
/// costs microseconds and cannot pull in a decode path. Anything it
/// cannot identify yields `None` → a zero cost basis, never an error:
/// the transcript already succeeded and the upstream already billed.
pub(crate) fn probe_audio_duration_seconds(audio: &[u8]) -> Option<f64> {
    use lofty::config::ParseOptions;
    use lofty::file::{AudioFile, FileType};
    use lofty::probe::Probe;

    // WebM/Matroska first: `lofty` does not read EBML, and WebM is what
    // a browser's MediaRecorder uploads by default — leaving it out
    // would keep the most common web-app upload unbilled.
    if audio.starts_with(&crate::ebml::EBML_MAGIC) {
        return crate::ebml::duration_seconds(audio);
    }

    let options = ParseOptions::new().read_tags(false).read_cover_art(false);
    let probed = Probe::new(MeteredReader::new(audio))
        .options(options)
        .guess_file_type()
        .ok()
        .and_then(|p| match p.file_type() {
            // With tags off, `lofty` looks for AAC frames inside the ID3v2
            // tag instead of stepping over it.
            Some(FileType::Aac) => {
                Probe::with_file_type(MeteredReader::new(skip_id3v2(audio)), FileType::Aac)
                    .options(options)
                    .read()
                    .ok()
            }
            _ => p.read().ok(),
        })
        .map(|f| f.properties().duration().as_secs_f64())
        .filter(|seconds| *seconds > 0.0);
    // A streamed WAV / FLAC leaves its length unset, which `lofty` reads
    // as no file or as 0 s — OpenAI's own `/v1/audio/speech` output among
    // them.
    probed
        .or_else(|| crate::unsized_audio::wav_duration_seconds(audio))
        .or_else(|| crate::unsized_audio::flac_duration_seconds(audio))
}

/// `audio` after the ID3v2 tags it starts with.
/// <https://id3.org/id3v2.4.0-structure>
fn skip_id3v2(mut audio: &[u8]) -> &[u8] {
    while let Some(header) = audio.get(..10).filter(|h| h.starts_with(b"ID3")) {
        let size = header[6..]
            .iter()
            .fold(0, |size, b| (size << 7) | usize::from(b & 0x7F));
        let footer = if header[5] & 0x10 != 0 { 10 } else { 0 };
        audio = audio.get(10 + size + footer..).unwrap_or_default();
    }
    audio
}

/// The upload as `lofty` reads it, failing once the parser has spent more
/// reads and seeks than four passes over the file take. `lofty` walks an AAC
/// file frame by frame and never gets past a frame that declares a length of
/// 0; a well-formed one, down to the smallest frames silence encodes to,
/// stays below two passes.
struct MeteredReader<'a> {
    inner: std::io::Cursor<&'a [u8]>,
    budget: usize,
}

impl<'a> MeteredReader<'a> {
    fn new(audio: &'a [u8]) -> Self {
        Self {
            inner: std::io::Cursor::new(audio),
            budget: audio.len().saturating_mul(4).saturating_add(64 * 1024),
        }
    }

    fn spend(&mut self, cost: usize) -> std::io::Result<()> {
        self.budget = self
            .budget
            .checked_sub(cost)
            .ok_or_else(|| std::io::Error::other("audio header needs too many reads"))?;
        Ok(())
    }
}

impl std::io::Read for MeteredReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let read = self.inner.read(buf)?;
        self.spend(read.max(1))?;
        Ok(read)
    }
}

impl std::io::Seek for MeteredReader<'_> {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.spend(1)?;
        self.inner.seek(pos)
    }
}

/// Terminal request-metric emit for the two transcription-shaped routes,
/// which share `AudioDispatchSuccess` and would otherwise repeat the same
/// label set twice.
#[allow(clippy::too_many_arguments)]
fn record_audio_metrics(
    state: &ProxyState,
    pk: &crate::usage_attr::ResolvedPk<'_>,
    endpoint: &'static str,
    auth: &AuthenticatedKey,
    success: &AudioDispatchSuccess,
    routing: &crate::attempt::RoutingTelemetry,
    elapsed: Duration,
    // `Some(request start)` on the live relay, whose samples are returned
    // to be parked beside its access-log line rather than recorded now.
    stream_started: Option<std::time::Instant>,
) -> Option<crate::request_metrics::PendingRequestMetrics> {
    let caller = crate::request_metrics::Caller::new(auth);
    let upstream = crate::request_metrics::Upstream {
        provider: &success.provider,
        model: &success.model_name,
        upstream_model: &success.upstream_model,
        pk: pk.labels(),
        stream: crate::attribution::current().is_some_and(|r| r.stream_requested),
        is_fallback: routing.fallback_count() > 0,
    };
    match stream_started {
        Some(started) => Some(
            crate::request_metrics::PendingRequestMetrics::at_stream_end(
                state, endpoint, caller, upstream, started,
            ),
        ),
        None => {
            let error_source = success.failure.as_ref().map_or_else(
                || crate::attempt::answered_error_source(success.guardrail_blocked, routing),
                |failure| crate::attempt::error_source_of_class(failure.error_class),
            );
            crate::request_metrics::record(
                state,
                endpoint,
                caller,
                upstream,
                success.terminal_status(),
                error_source,
                elapsed,
            );
            None
        }
    }
}

/// Emit a UsageEvent for a successful transcription/translation. Tokens
/// come from the upstream `usage` block when present (gpt-4o-transcribe);
/// zero otherwise (whisper-1) — the request is still visible/attributed.
#[allow(clippy::too_many_arguments)]
fn emit_audio_usage(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    pk: &crate::usage_attr::ResolvedPk<'_>,
    request_id: &str,
    endpoint: &'static str,
    surface: crate::operation::Surface,
    success: &AudioDispatchSuccess,
    api_key_id: &str,
    elapsed: Duration,
    client: &ClientContext,
    audit: &crate::usage_attr::GuardrailAudit,
    winner: Option<&crate::attempt::AttemptRecord>,
) {
    emit_usage_event(
        state,
        snapshot,
        pk,
        request_id,
        &success.model_id,
        &success.model_name,
        api_key_id,
        endpoint,
        surface,
        &success.provider,
        &success.upstream_model,
        &success.applied_guardrails,
        success.terminal_status(),
        elapsed,
        success.usage.as_ref().unwrap_or(&Default::default()),
        success.duration_seconds,
        client,
        success.redactions.clone(),
        success.monitor_hits.clone(),
        success.guardrail_blocked,
        success.captured_content.as_ref(),
        audit,
        crate::attempt::stream_error_fields(None, success.failure.as_ref()),
        winner,
    );
}

/// Issue #406: push one `UsageEvent` onto cp-api's telemetry sink and
/// fan it out to per-env OTLP exporters. Mirrors
/// `embeddings::emit_usage_event` (#402). `inbound_protocol = "openai"`.
/// Tokens are populated when the upstream returned a `usage` block
/// (gpt-4o-transcribe); zero otherwise — duration-based cost (whisper-1)
/// is a documented cross-repo follow-up (needs duration on the wire +
/// cp-api pricing).
#[allow(clippy::too_many_arguments)]
fn emit_usage_event(
    state: &ProxyState,
    // The request's snapshot + its one ProviderKey observation, resolved
    // by the handler (#941).
    snap: &aisix_core::AisixSnapshot,
    pk: &crate::usage_attr::ResolvedPk<'_>,
    request_id: &str,
    model_id: &str,
    requested_model: &str,
    api_key_id: &str,
    // Metric labels the UsageEvent has no field for (AISIX-Cloud#1234
    // follow-up). `endpoint` too: the three audio routes share this emitter
    // but are three distinct series — and, since they consume and produce
    // different things, three distinct operations (AISIX-Cloud#1461).
    endpoint: &'static str,
    surface: crate::operation::Surface,
    provider: &str,
    upstream_model: &str,
    applied_guardrails: &[AppliedGuardrail],
    status_code: u16,
    elapsed: Duration,
    usage: &UsageStats,
    // Cost basis for the duration-billed models (#457); 0 when neither
    // the upstream nor the uploaded file yielded a length.
    audio_duration_seconds: f64,
    client: &ClientContext,
    // Per-detector PII mask counts (#932/#696). Empty = no redaction.
    redacted_entity_counts: crate::redact::RedactionCounts,
    // Monitor-mode guardrail observations (AISIX-Cloud#562).
    guardrail_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    // #696: transcript blocked by an output guardrail after upstream billing.
    guardrail_blocked: bool,
    // Captured request/response content (#700). Forwarded only to `fan_out`,
    // never to the CP sink.
    content: Option<&CapturedContent>,
    // The request's enforced-guardrail audit handle (AISIX-Cloud#1330).
    // Cloned into the streaming closure at the same point `applied` is,
    // so the held-back relay's end-of-stream emit reports the output-hook
    // mask that ran after the handler frame was already gone.
    audit: &crate::usage_attr::GuardrailAudit,
    // The class and message of what ended a streamed answer after its `200`.
    (error_class, error_message): (String, String),
    // The attempt that answered (#655).
    winner: Option<&crate::attempt::AttemptRecord>,
) {
    let mut event = UsageEvent {
        request_id: request_id.to_string(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        model_id: model_id.to_string(),
        api_key_id: api_key_id.to_string(),
        requested_model: requested_model.to_string(),
        prompt_tokens: usage.prompt_tokens,
        completion_tokens: usage.completion_tokens,
        total_tokens: usage.upstream_total_tokens,
        modality_tokens: usage.modality,
        audio_duration_seconds,
        // Narrowed to the winning attempt's own latency below
        // (`apply_winning_attempt`) once a failover put earlier attempts
        // in front of it; they emitted their own events.
        upstream_latency_ms: crate::attempt::measured_ms(elapsed),
        downstream_latency_ms: crate::attempt::measured_ms(elapsed),
        status_code,
        inbound_protocol: "openai".to_string(),
        applied_guardrails: applied_guardrails.to_vec(),
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        request_headers: client.request_headers.clone(),
        redacted_entity_counts,
        guardrail_monitor_hits,
        guardrail_blocked,
        guardrail_enforced_hits: crate::usage_attr::enforced_hits(audit),
        guardrail_scores: crate::usage_attr::guardrail_scores(audit),
        guardrail_bypassed_reason: crate::usage_attr::bypass_reason(audit),
        error_class,
        error_message,
        ..Default::default()
    };
    // Per-PK telemetry attribution, same lookup as chat / messages /
    // responses (AISIX-Cloud#867 parity).
    crate::usage_attr::apply_pk_telemetry(&mut event, pk);
    crate::usage_attr::apply_winning_attempt(&mut event, winner);
    // Handler label "audio" — bucketed prometheus counter (#408).
    crate::usage_attr::apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
    crate::usage_attr::report_findings(&mut event, true, audit);
    let usage_model =
        crate::usage_attr::usage_event_model_label(snap, &event.requested_model).into_owned();
    crate::usage_attr::emit_usage(
        state,
        snap,
        surface,
        event,
        crate::usage_attr::usage_attribution(&usage_model, pk),
        content,
        client.trace.as_ref(),
        /* terminal */ true,
        /* dispatched */ true,
    );
    // Speech (TTS) reports no tokens at all, so this is a no-op there; the
    // transcription routes report them when the model supplies a usage block.
    let owned_caller = crate::request_metrics::Caller::from_api_key_id(snap, api_key_id);
    crate::request_metrics::record_usage(
        state,
        endpoint,
        owned_caller.as_caller(),
        crate::request_metrics::Upstream {
            provider,
            model: requested_model,
            upstream_model,
            pk: pk.labels(),
            ..Default::default()
        },
        crate::request_metrics::Tokens {
            input: usage.prompt_tokens,
            output: usage.completion_tokens,
            total: usage.prompt_tokens.saturating_add(usage.completion_tokens),
            // No upstream on this surface reports prompt-cache detail.
            cached: 0,
            cache_read: 0,
            cache_creation: 0,
            client_type: client.client_type(),
        },
    );
}

fn copy_response_header(src: &HeaderMap, dst: &mut Response, name: header::HeaderName) {
    if let Some(val) = src.get(&name) {
        dst.headers_mut().insert(name, val.clone());
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_access_log(
    method: &'static str,
    path: &'static str,
    model: &str,
    provider: &str,
    api_key_id: &str,
    status: u16,
    latency: Duration,
    request_id: &str,
    routing: &crate::attempt::RoutingTelemetry,
    error: Option<&ProxyError>,
) {
    let (error_kind, error) = match error {
        Some(e) => {
            let (kind, msg) = crate::attempt::access_log_error(e);
            (Some(kind), Some(msg))
        }
        None => (None, None),
    };
    let target = crate::attribution::AccessLogTarget::current();
    let summary = routing.access_log_summary();
    crate::attribution::emit_access_log(AccessLog {
        method,
        path,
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
        // No provider response id: transcription/translation return
        // `{text, usage}` and speech returns audio bytes — neither carries
        // one (AISIX-Cloud#1289).
        provider_request_id: None,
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

// The audio handler reuses the same client as messages.rs. It's exported
// from there to avoid creating multiple global Clients.
#[cfg(test)]
mod tests {
    /// A `text` transcript of digits alone is a JSON document too.
    #[test]
    fn a_transcript_of_digits_alone_is_read() {
        assert_eq!(
            super::transcription_output_text(b"13812345678").text,
            "13812345678"
        );
        let json = super::transcription_output_text(br#"{"text":"13812345678"}"#);
        assert_eq!(json.text, "13812345678");
    }

    #[tokio::test]
    async fn audio_events_survive_every_chunking() {
        use futures::StreamExt as _;
        let delta = "data: {\"type\":\"transcript.text.delta\",\"delta\":\"h\u{e9}\"}\r\n\r\n";
        let done = "data: {\"type\":\"transcript.text.done\",\"text\":\"h\u{e9}\"}\r\n\r\n";
        let error = "event: error\r\ndata: {\"error\":{\"message\":\"late\"}}\r\n\r\n";
        let tail = "data: {\"type\":\"x\"}";
        for (wire, want) in [
            (format!("{delta}{done}{error}"), format!("{delta}{done}")),
            // Not terminated, and nothing an error either: passed on.
            (
                format!("{delta}{done}{tail}"),
                format!("{delta}{done}{tail}"),
            ),
            (format!("{delta}{error}"), format!("{delta}{error}")),
        ] {
            let bytes = wire.as_bytes();
            for i in 0..=bytes.len() {
                for j in [i, (i + 1).min(bytes.len()), (i + 40).min(bytes.len())] {
                    let chunks = [&bytes[..i], &bytes[i..j], &bytes[j..]]
                        .map(|c| Ok(super::Bytes::copy_from_slice(c)));
                    let out: Vec<_> = super::complete_audio_events(
                        futures::stream::iter(chunks),
                        Default::default(),
                        super::AudioFinish::new("m"),
                    )
                    .map(|c| c.unwrap())
                    .collect()
                    .await;
                    assert_eq!(out.concat(), want.as_bytes(), "split at {i} and {j}");
                }
            }
        }
    }

    use aisix_core::resource::ResourceEntry;
    use aisix_core::snapshot::SnapshotHandle;
    use aisix_core::{AisixSnapshot, ApiKey, Model, ProxyConfig};
    use aisix_gateway::Hub;
    use aisix_provider_openai::OpenAiBridge;
    use axum::body::to_bytes;
    use axum::http::{Request, StatusCode};
    use std::sync::Arc;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn cfg() -> ProxyConfig {
        ProxyConfig {
            addr: "127.0.0.1:0".into(),
            request_body_limit_bytes: 10_485_760, // 10 MB for audio
            real_ip: Default::default(),
            request_id: Default::default(),
            url_rewrites: Vec::new(),
            expose_debug_headers: false,
            tls: None,
            listeners: Vec::new(),
            workers: None,
        }
    }

    const PK_ID: &str = "11111111-1111-1111-1111-111111111111";

    fn whisper_model(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "openai",
                "model_name": "whisper-1",
                "provider_key_id": "{PK_ID}"
            }}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-1", m, 1)
    }

    fn tts_model(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "openai",
                "model_name": "tts-1",
                "provider_key_id": "{PK_ID}"
            }}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-2", m, 1)
    }

    fn provider_key_entry(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-up","api_base":"{api_base}","provider":"openai","adapter":"openai"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    fn new_snap(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(provider_key_entry(api_base));
        snap
    }

    /// A PK carrying per-PK telemetry attribution tags (AISIX-Cloud#867
    /// parity) for asserting they land on the emitted UsageEvent.
    fn provider_key_entry_tagged(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-up","api_base":"{api_base}","provider":"openai","adapter":"openai","telemetry_tags":{{"kind":"catalog","featured":true,"branded_provider":"openai","pk_label":"prod-audio-key"}}}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    fn new_snap_tagged(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry_tagged(api_base));
        snap
    }

    /// A PK carrying `request.*` operator overrides (AISIX-Cloud#867):
    /// a default body field + a default header that the audio handlers
    /// must apply to the upstream request.
    fn provider_key_entry_overrides(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-up","api_base":"{api_base}","provider":"openai","adapter":"openai","request":{{"default_body_fields":{{"safe_flag":true}},"default_headers":{{"x-custom":"trace-on"}}}}}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    fn new_snap_overrides(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry_overrides(api_base));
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
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        crate::build_router(crate::ProxyState::new(handle, hub, &cfg()).without_cache())
    }

    fn keyword_input_guardrail(literal: &str) -> ResourceEntry<aisix_core::Guardrail> {
        let json = format!(
            r#"{{"name":"t","enabled":true,"hook_point":"input","fail_open":false,"kind":"keyword","patterns":[{{"kind":"literal","value":"{literal}"}}]}}"#
        );
        let g: aisix_core::Guardrail = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("g-1", g, 1)
    }

    fn speech_req(body: &str) -> Request<axum::body::Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap()
    }

    /// #379 parity: a successful /v1/audio/speech whose input passes an attached
    /// input guardrail records that guardrail's `{kind, hook}` in the emitted
    /// UsageEvent's `applied_guardrails`.
    #[tokio::test]
    async fn a_cloud_platform_key_is_refused_before_its_secret_leaves() {
        let upstream = MockServer::builder().start().await;
        let snap = AisixSnapshot::new();
        let key: aisix_core::ProviderKey = serde_json::from_value(serde_json::json!({
            "display_name": "vertex", "api_key": "{\"private_key\":\"secret\"}",
            "api_base": upstream.uri(), "provider": "google-vertex", "adapter": "vertex"
        }))
        .unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, key, 1));
        snap.models.insert(tts_model("tts"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"tts","input":"hi","voice":"alloy"}"#,
            ))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(build_app(snap), req)
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert!(upstream.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn speech_applied_guardrails_recorded_on_usage_event() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/speech"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"AUDIO".to_vec()))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(tts_model("my-tts"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        // Benign input (no "BLOCKME") → passes the guardrail.
        let req = speech_req(r#"{"model":"my-tts","input":"hello","voice":"alloy"}"#);
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        // The event is emitted when the audio has streamed.
        to_bytes(resp.into_body(), 65536).await.unwrap();

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert!(
            !ev.applied_guardrails.is_empty(),
            "the attached input guardrail must be recorded"
        );
        assert_eq!(ev.applied_guardrails[0].kind, "keyword");
        assert_eq!(ev.applied_guardrails[0].hook, "input");
    }

    /// #545: a configured input guardrail must fire on /v1/audio/speech — a
    /// blocked `input` returns 422 content_filter, upstream never contacted.
    #[tokio::test]
    async fn input_guardrail_blocks_speech_input_returns_422() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/speech"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "audio/mpeg")
                    .set_body_bytes(b"ID3".to_vec()),
            )
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(tts_model("my-tts"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let app = build_app(snap);
        let resp = tower::ServiceExt::oneshot(
            app,
            speech_req(r#"{"model":"my-tts","input":"say BLOCKME aloud","voice":"alloy"}"#),
        )
        .await
        .unwrap();

        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
        assert!(!v["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("BLOCKME"));
    }

    /// #545 companion: benign input with a guardrail configured still forwards
    /// (`expect(1)`) and returns the audio bytes.
    #[tokio::test]
    async fn input_guardrail_allows_benign_speech_input() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/speech"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "audio/mpeg")
                    .set_body_bytes(b"ID3\x03\x00".to_vec()),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(tts_model("my-tts"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let app = build_app(snap);
        let resp = tower::ServiceExt::oneshot(
            app,
            speech_req(r#"{"model":"my-tts","input":"Hello there","voice":"alloy"}"#),
        )
        .await
        .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn speech_unauthenticated_returns_401() {
        let snap = new_snap("http://unused");
        snap.models.insert(tts_model("my-tts"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"my-tts","input":"Hello","voice":"alloy"}"#,
            ))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn speech_unknown_model_returns_404() {
        let snap = new_snap("http://unused");
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"nonexistent","input":"Hello","voice":"alloy"}"#,
            ))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn speech_happy_path_returns_audio_bytes() {
        let upstream = MockServer::builder().start().await;
        // TTS endpoint returns raw MP3 bytes.
        let fake_mp3 = b"ID3\x03\x00\x00\x00";
        Mock::given(method("POST"))
            .and(path("/v1/audio/speech"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "audio/mpeg")
                    .set_body_bytes(fake_mp3.to_vec()),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(tts_model("my-tts"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"my-tts","input":"Hello","voice":"alloy"}"#,
            ))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            ct.contains("audio"),
            "expected audio content-type, got {ct}"
        );
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(&bytes[..3], b"ID3");
    }

    #[tokio::test]
    async fn transcriptions_unauthenticated_returns_401() {
        let snap = new_snap("http://unused");
        snap.models.insert(whisper_model("my-whisper"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        // A minimal multipart body.
        let body = "--boundary\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nmy-whisper\r\n--boundary--\r\n";
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("content-type", "multipart/form-data; boundary=boundary")
            .body(axum::body::Body::from(body))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    /// #1016: a `prompt` part that is not valid UTF-8 is rejected 400
    /// BEFORE the guardrail pass — pre-fix the scan silently skipped it
    /// while the rebuilt form forwarded the bytes verbatim, so an
    /// invalid-byte prefix smuggled blocked text past a keyword
    /// guardrail. The upstream must never be contacted.
    #[tokio::test]
    async fn non_utf8_prompt_rejected_400_before_guardrail_and_upstream() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"text":"x"})))
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-whisper"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let mut body: Vec<u8> = Vec::new();
        body.extend_from_slice(
            b"--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nmy-whisper\r\n",
        );
        body.extend_from_slice(b"--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n");
        // 0xFF makes the field invalid UTF-8; the blocked keyword rides
        // behind it, unseen by the scan pre-fix.
        body.extend_from_slice(&[0xFF]);
        body.extend_from_slice(b"BLOCKME\r\n");
        body.extend_from_slice(
            b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\n\
             Content-Type: audio/mpeg\r\n\r\nID3fakeaudio\r\n--b--\r\n",
        );

        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "multipart/form-data; boundary=b")
            .body(axum::body::Body::from(body))
            .unwrap();

        let app = build_app(snap);
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v["error"]["message"].as_str().unwrap().contains("UTF-8"));
    }

    /// #1016 companion on the second wired route: translations shares
    /// the dispatch, and the reject is UNCONDITIONAL — no guardrail
    /// configured here, the invalid prompt still 400s (validity must
    /// not flip when a guardrail is attached later).
    #[tokio::test]
    async fn translations_non_utf8_prompt_rejected_without_guardrail() {
        let snap = new_snap("http://unused");
        snap.models.insert(whisper_model("my-whisper"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let mut body: Vec<u8> = Vec::new();
        body.extend_from_slice(
            b"--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nmy-whisper\r\n",
        );
        body.extend_from_slice(b"--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n");
        body.extend_from_slice(&[0xC3, 0x28]);
        body.extend_from_slice(b"\r\n");
        body.extend_from_slice(
            b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\n\
             Content-Type: audio/mpeg\r\n\r\nID3fakeaudio\r\n--b--\r\n",
        );

        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/translations")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "multipart/form-data; boundary=b")
            .body(axum::body::Body::from(body))
            .unwrap();

        let app = build_app(snap);
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    /// #1016 audit LOW-2: the gate sits AFTER model resolution on the
    /// audio dispatch too — an unknown model with an invalid prompt
    /// still answers 404, pinning the placement like the edits test.
    #[tokio::test]
    async fn non_utf8_prompt_unknown_model_still_404() {
        let snap = new_snap("http://unused");
        snap.apikeys.insert(apikey_entry(&["*"]));

        let mut body: Vec<u8> = Vec::new();
        body.extend_from_slice(
            b"--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nnope\r\n",
        );
        body.extend_from_slice(b"--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n");
        body.extend_from_slice(&[0xFF]);
        body.extend_from_slice(
            b"x\r\n--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\n\
             Content-Type: audio/mpeg\r\n\r\nID3fakeaudio\r\n--b--\r\n",
        );

        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "multipart/form-data; boundary=b")
            .body(axum::body::Body::from(body))
            .unwrap();

        let app = build_app(snap);
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    fn build_app_with_sink(
        snap: AisixSnapshot,
        tx: tokio::sync::mpsc::Sender<aisix_obs::UsageEvent>,
    ) -> axum::Router {
        use aisix_obs::UsageSink;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        crate::build_router(state)
    }

    /// A minimal multipart body carrying `model` + a tiny fake audio
    /// `file` field — enough for the gateway to extract the model and
    /// forward the form.
    /// `transcription_multipart` plus the `stream=true` field, i.e. what a
    /// caller that wants the transcript incrementally sends.
    fn streaming_transcription_multipart(model: &str) -> (String, axum::body::Body) {
        let body = format!(
            "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n\
             --b\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n\
             --b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\n\
             Content-Type: audio/mpeg\r\n\r\nID3fakeaudio\r\n--b--\r\n"
        );
        (
            "multipart/form-data; boundary=b".to_string(),
            axum::body::Body::from(body),
        )
    }

    fn transcription_multipart(model: &str) -> (String, axum::body::Body) {
        let body = format!(
            "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n\
             --b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\n\
             Content-Type: audio/mpeg\r\n\r\nID3fakeaudio\r\n--b--\r\n"
        );
        (
            "multipart/form-data; boundary=b".to_string(),
            axum::body::Body::from(body),
        )
    }

    /// Issue #406: gpt-4o-transcribe returns a `usage` token block —
    /// a successful transcription must emit a UsageEvent with those
    /// tokens, attributed to the api_key + model, inbound_protocol
    /// "openai".
    #[tokio::test]
    async fn transcriptions_emit_usage_event_with_tokens() {
        let upstream = MockServer::builder().start().await;
        let body = serde_json::json!({
            "text": "hello world",
            "usage": {
                "type": "tokens",
                "input_tokens": 14,
                "output_tokens": 4,
                "total_tokens": 18
            }
        });
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-transcribe"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) = transcription_multipart("my-transcribe");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for /v1/audio/transcriptions 200")
            .expect("usage_sink sender dropped");
        assert_eq!(event.prompt_tokens, 14);
        assert_eq!(event.completion_tokens, 4);
        assert_eq!(event.status_code, 200);
        assert_eq!(event.api_key_id, "k-1");
        assert_eq!(event.model_id, "m-1");
        assert_eq!(event.inbound_protocol, "openai");
    }

    /// A minimal RIFF/WAVE container holding `seconds` of 8 kHz 16-bit
    /// mono PCM — a real audio file for the probe path, small enough to
    /// build inline.
    fn wav_bytes(seconds: u32) -> Vec<u8> {
        let samples = 8000usize * 2 * seconds as usize;
        let mut wav = Vec::with_capacity(44 + samples);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((36 + samples) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&8000u32.to_le_bytes());
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(samples as u32).to_le_bytes());
        wav.resize(44 + samples, 0);
        wav
    }

    /// A multipart body whose `file` part is a real WAV, so the handler's
    /// fallback probe has something to read.
    fn transcription_multipart_wav(model: &str, seconds: u32) -> (String, axum::body::Body) {
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n\
                 --b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\
                 Content-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&wav_bytes(seconds));
        body.extend_from_slice(b"\r\n--b--\r\n");
        (
            "multipart/form-data; boundary=b".to_string(),
            axum::body::Body::from(body),
        )
    }

    /// AISIX-Cloud#1138: whisper-1 bills by audio length and reports no
    /// tokens, so the emitted event must carry the duration or cp-api has
    /// nothing to price the request with.
    #[tokio::test]
    async fn whisper_response_emits_the_duration_cost_basis() {
        let upstream = MockServer::builder().start().await;
        let body = serde_json::json!({
            "text": "hello world",
            "usage": {"type": "duration", "seconds": 11.0}
        });
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-transcribe"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) = transcription_multipart("my-transcribe");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert_eq!(event.audio_duration_seconds, 11.0);
        assert_eq!(
            (event.prompt_tokens, event.completion_tokens),
            (0, 0),
            "whisper-1 reports no tokens — duration is the whole cost basis"
        );
    }

    /// AISIX-Cloud#1138: `response_format=text` answers with a body that
    /// carries no usage at all. The cost basis must not depend on which
    /// response format the caller asked for, so the handler falls back to
    /// the uploaded file's own length.
    #[tokio::test]
    async fn text_format_falls_back_to_the_uploaded_file_duration() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_raw("hello world", "text/plain"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-transcribe"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) = transcription_multipart_wav("my-transcribe", 3);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert!(
            (event.audio_duration_seconds - 3.0).abs() < 0.05,
            "3s of uploaded audio must be the cost basis, got {}",
            event.audio_duration_seconds
        );
    }

    /// AISIX-Cloud#1138: `MediaRecorder` uploads `audio/webm`, which
    /// `lofty` cannot read — so a WebM transcription asked for as `text`
    /// would have reported no length and billed nothing, which is the
    /// exact bypass the file probe exists to close. Uses the header of a
    /// file ffmpeg produced (see `ebml::tests`), whose declared length is
    /// 7.008s.
    #[test]
    fn probing_reads_a_webm_upload() {
        let webm = crate::ebml::tests::REAL_FFMPEG_WEBM_HEADER;
        let probed =
            super::probe_audio_duration_seconds(webm).expect("a webm upload must be measurable");
        assert!(
            (probed - 7.008).abs() < 0.01,
            "webm should probe as ~7.008s, got {probed}"
        );
    }

    /// A length the control plane cannot store is not measured, whichever
    /// source reported it — and the report wins over the file even then,
    /// rather than the file standing in for a figure the upstream did give.
    #[test]
    fn an_unstorable_duration_is_not_measured() {
        assert_eq!(super::duration_cost_basis(Some(11.0), || Some(3.0)), 11.0);
        assert_eq!(super::duration_cost_basis(None, || Some(3.0)), 3.0);
        assert_eq!(super::duration_cost_basis(Some(4.0e9), || Some(3.0)), 0.0);
        assert_eq!(super::duration_cost_basis(None, || Some(4.0e9)), 0.0);
        assert_eq!(super::duration_cost_basis(None, || None), 0.0);
    }

    /// A FLAC header can declare a 36-bit sample count; at 1 Hz that is
    /// ~2,000 years of audio, which `lofty` reports as read.
    #[test]
    fn a_header_declaring_an_absurd_length_is_not_measured() {
        let flac = absurd_flac_header();
        let probed = super::probe_audio_duration_seconds(&flac).expect("lofty reads the header");
        assert!(probed > super::MAX_AUDIO_DURATION_SECONDS, "got {probed}");
        assert_eq!(super::duration_cost_basis(None, || Some(probed)), 0.0);
    }

    /// `fLaC` + a lone STREAMINFO declaring 2^36-1 samples at 1 Hz.
    fn absurd_flac_header() -> Vec<u8> {
        let mut flac = b"fLaC".to_vec();
        flac.extend_from_slice(&[0x80, 0, 0, 34]); // last block, STREAMINFO
        flac.extend_from_slice(&[0x10, 0x00, 0x10, 0x00]); // block 4096..4096
        flac.extend_from_slice(&[0; 6]); // frame sizes unknown
                                         // 1 Hz, mono, 16 bits, total samples 0xF_FFFF_FFFF.
        flac.extend_from_slice(&[0x00, 0x00, 0x10, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
        flac.extend_from_slice(&[0; 16]); // MD5
        flac.extend_from_slice(&[0xFF, 0xF8, 0x69, 0x08, 0x00, 0x00, 0x00, 0x00]);
        flac
    }

    /// The default `json` transcription reports its length under
    /// `usage.seconds` (the duration variant of OpenAI's usage oneOf),
    /// which is the cost basis for whisper-1 — a model that reports no
    /// tokens at all.
    #[test]
    fn duration_reads_the_usage_seconds_variant() {
        let body = br#"{"text":"hi","usage":{"type":"duration","seconds":11.0}}"#;
        assert_eq!(super::upstream_duration_seconds(body), Some(11.0));
    }

    /// `verbose_json` puts the same figure at the top level instead.
    #[test]
    fn duration_reads_the_verbose_json_field() {
        let body = br#"{"task":"transcribe","duration":2.66,"text":"hi"}"#;
        assert_eq!(super::upstream_duration_seconds(body), Some(2.66));
    }

    /// A token-usage response carries no duration — the caller must fall
    /// back to the file probe rather than read a zero off `usage`.
    #[test]
    fn duration_absent_from_a_token_usage_response() {
        let body =
            br#"{"text":"hi","usage":{"type":"tokens","input_tokens":26,"output_tokens":12}}"#;
        assert_eq!(super::upstream_duration_seconds(body), None);
    }

    /// AISIX-Cloud#1138: `response_format=text` (and `srt`/`vtt`) answers
    /// with a body that is not JSON at all, so the cost basis has to come
    /// off the uploaded audio — otherwise the caller picks whether the
    /// request is metered by picking a response format.
    #[test]
    fn duration_falls_back_to_probing_the_uploaded_file() {
        // 1 second of 8 kHz 16-bit mono PCM in a minimal RIFF/WAVE container.
        let samples = 8000usize * 2;
        let mut wav = Vec::with_capacity(44 + samples);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((36 + samples) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&8000u32.to_le_bytes()); // sample rate
        wav.extend_from_slice(&16000u32.to_le_bytes()); // byte rate
        wav.extend_from_slice(&2u16.to_le_bytes()); // block align
        wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(samples as u32).to_le_bytes());
        wav.resize(44 + samples, 0);

        let probed = super::probe_audio_duration_seconds(&wav)
            .expect("a well-formed WAV must yield a duration");
        assert!(
            (probed - 1.0).abs() < 0.05,
            "1s of 8kHz mono PCM should probe as ~1s, got {probed}"
        );
    }

    /// `frames` ADTS frames (AAC-LC, 16 kHz, mono) of `len` bytes each, the
    /// header included, declaring a length of `declared`.
    fn adts(frames: usize, len: usize, declared: usize) -> Vec<u8> {
        let mut frame = vec![0u8; len];
        frame[..7].copy_from_slice(&[
            0xFF,
            0xF1,
            0x60,
            0x40 | (declared >> 11) as u8,
            (declared >> 3) as u8,
            ((declared & 7) << 5) as u8 | 0x1F,
            0xFC,
        ]);
        frame.repeat(frames)
    }

    /// The length does not change with the ID3v2 tag in front of the audio,
    /// whose cover art is full of bytes that look like the start of a frame.
    #[test]
    fn an_id3v2_tag_does_not_change_the_length_of_an_aac_file() {
        let audio = adts(1000, 256, 256);
        let untagged = super::probe_audio_duration_seconds(&audio).unwrap();
        assert!((untagged - 64.0).abs() < 3.0, "got {untagged}");

        let cover = [0xFF, 0xF1, 0x50, 0x80].repeat(1000);
        let size = cover.len();
        let mut tagged = b"ID3\x04\0\0".to_vec();
        tagged.extend([0, 0, (size >> 7) as u8, (size & 0x7F) as u8]);
        tagged.extend_from_slice(&cover);
        tagged.extend_from_slice(&audio);
        assert_eq!(super::probe_audio_duration_seconds(&tagged), Some(untagged));
    }

    /// Reading a file whose frames declare a length of 0 ends, with no
    /// length to report.
    #[test]
    fn an_aac_file_of_zero_length_frames_is_not_measured() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || tx.send(super::probe_audio_duration_seconds(&adts(100, 7, 0))));
        assert_eq!(
            rx.recv_timeout(std::time::Duration::from_secs(10)),
            Ok(None),
        );
    }

    /// Caller uploads are arbitrary bytes. An unrecognised file must
    /// degrade to "no cost basis", never to an error — the transcript
    /// already succeeded and the upstream already billed for it.
    #[test]
    fn probing_unrecognised_bytes_yields_no_duration() {
        assert_eq!(super::probe_audio_duration_seconds(b"ID3fakeaudio"), None);
        assert_eq!(super::probe_audio_duration_seconds(&[]), None);
    }

    /// AISIX-Cloud#1138: a `stream=true` transcription answers
    /// `text/event-stream`, so the usage block rides the terminal
    /// `transcript.text.done` event instead of a JSON body. Pre-fix the
    /// JSON parse found nothing and the whole streaming surface emitted
    /// zero tokens — unbilled spend that also never moved TPM/TPD, while
    /// the identical non-streaming request billed normally.
    /// <https://platform.openai.com/docs/api-reference/audio/create-transcription>
    #[tokio::test]
    async fn streamed_transcription_bills_the_terminal_event_usage() {
        let upstream = MockServer::builder().start().await;
        let sse = concat!(
            "data: {\"type\":\"transcript.text.delta\",\"delta\":\"hello\"}\n\n",
            "data: {\"type\":\"transcript.text.delta\",\"delta\":\" world\"}\n\n",
            "data: {\"type\":\"transcript.text.done\",\"text\":\"hello world\",",
            "\"usage\":{\"type\":\"tokens\",\"total_tokens\":38,\"input_tokens\":26,",
            "\"input_token_details\":{\"text_tokens\":0,\"audio_tokens\":26},",
            "\"output_tokens\":12}}\n\n",
            "data: [DONE]\n\n",
        );
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-transcribe"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) = transcription_multipart("my-transcribe");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for a streamed transcription")
            .expect("usage_sink sender dropped");
        assert_eq!(
            (event.prompt_tokens, event.completion_tokens),
            (26, 12),
            "the terminal transcript.text.done usage must be billed"
        );
    }

    /// An SSE answer read whole (the caller did not ask to stream, or an
    /// output chain holds it back) reports a duration-billed model's length
    /// on its terminal event, and that figure is the cost basis — not the
    /// uploaded file, which here would probe as nothing at all.
    #[tokio::test]
    async fn buffered_stream_takes_the_terminal_event_duration() {
        let upstream = MockServer::builder().start().await;
        let sse = concat!(
            "data: {\"type\":\"transcript.text.delta\",\"delta\":\"hello\"}\n\n",
            "data: {\"type\":\"transcript.text.done\",\"text\":\"hello\",",
            "\"usage\":{\"type\":\"duration\",\"seconds\":11.5}}\n\n",
        );
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-transcribe"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) = transcription_multipart("my-transcribe");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert_eq!(event.audio_duration_seconds, 11.5);
    }

    /// #998: with `stream=true` and an SSE answer the relay is live —
    /// the frames reach the caller as they arrive rather than being
    /// buffered — and the UsageEvent comes from the stream's own guard.
    /// The wire bytes must still be the upstream's, event for event, and
    /// the request must be billed exactly once.
    #[tokio::test]
    async fn streamed_transcription_relays_verbatim_and_bills_once() {
        let upstream = MockServer::builder().start().await;
        let sse = concat!(
            "data: {\"type\":\"transcript.text.delta\",\"delta\":\"hello\"}\n\n",
            "data: {\"type\":\"transcript.text.delta\",\"delta\":\" world\"}\n\n",
            "data: {\"type\":\"transcript.text.done\",\"text\":\"hello world\",",
            "\"usage\":{\"type\":\"tokens\",\"total_tokens\":38,\"input_tokens\":26,",
            "\"input_token_details\":{\"text_tokens\":0,\"audio_tokens\":26},",
            "\"output_tokens\":12}}\n\n",
            "data: [DONE]\n\n",
        );
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-transcribe"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) = streaming_transcription_multipart("my-transcribe");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(axum::http::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("text/event-stream"),
            "the caller must keep the upstream's streaming content type"
        );
        let relayed = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("the relayed stream must read cleanly");
        assert_eq!(
            String::from_utf8_lossy(&relayed),
            sse,
            "the relay must forward the upstream SSE verbatim"
        );

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("the stream guard must emit a UsageEvent")
            .expect("usage_sink sender dropped");
        assert_eq!(
            (event.prompt_tokens, event.completion_tokens),
            (26, 12),
            "the terminal transcript.text.done usage must be billed"
        );
        assert_eq!(event.status_code, 200);
        assert!(
            rx.try_recv().is_err(),
            "the handler must not emit a second, zero-token event for the same request"
        );
    }

    /// A provider that ignores `stream=true` and answers with a JSON
    /// transcript falls back to the buffered path, so its `usage` block
    /// is still read — a streamed request must not become an unbilled
    /// channel just because the upstream declined to stream (#998).
    #[tokio::test]
    async fn stream_requested_but_json_answered_is_still_billed() {
        let upstream = MockServer::builder().start().await;
        let body = serde_json::json!({
            "text": "hello world",
            "usage": {"type": "tokens", "input_tokens": 14, "output_tokens": 4},
        });
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-transcribe"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, form) = streaming_transcription_multipart("my-transcribe");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(form)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert_eq!((event.prompt_tokens, event.completion_tokens), (14, 4));
    }

    /// The relay's side-channel observation reads by FIELD, not by event
    /// name: a provider that answers with the terminal event alone —
    /// whole transcript in `text`, no incremental deltas — must still
    /// leave a scannable, capturable transcript behind, or the
    /// end-of-stream guardrail scan and the content capture both see
    /// nothing (#998).
    #[test]
    fn terminal_text_stands_in_for_missing_deltas() {
        let decode = |payloads: &[&str]| {
            let mut observed = super::StreamedTranscript::default();
            let events: Vec<aisix_gateway::SseEvent> = payloads
                .iter()
                .map(|p| aisix_gateway::SseEvent::Data((*p).to_string()))
                .collect();
            super::observe_transcript_events(&mut observed, &events, 1024);
            observed
        };

        let terminal_only = decode(&[r#"{"type":"transcript.text.done","text":"hello world",
                "usage":{"type":"tokens","input_tokens":26,"output_tokens":12}}"#]);
        assert_eq!(terminal_only.text(), "hello world");
        assert_eq!(
            terminal_only.usage,
            Some(aisix_gateway::UsageStats::new(26, 12))
        );

        let deltas_only = decode(&[
            r#"{"type":"transcript.text.delta","delta":"hello"}"#,
            r#"{"type":"transcript.text.delta","delta":" world"}"#,
        ]);
        assert_eq!(
            deltas_only.text(),
            "hello world",
            "without a terminal event the assembled deltas are the transcript"
        );

        // The terminal event wins over the deltas — the two say the same
        // thing, and counting both would double the captured transcript.
        let both = decode(&[
            r#"{"type":"transcript.text.delta","delta":"hello"}"#,
            r#"{"type":"transcript.text.delta","delta":" world"}"#,
            r#"{"type":"transcript.text.done","text":"hello world"}"#,
        ]);
        assert_eq!(both.text(), "hello world");

        // A diarized segment repeats a part of the deltas: a stream cut off
        // before its terminal event is still the whole transcript so far,
        // not the last segment.
        let diarized = decode(&[
            r#"{"type":"transcript.text.delta","delta":"hello","segment_id":"s0"}"#,
            r#"{"type":"transcript.text.segment","id":"s0","speaker":"A","start":0,"end":1,"text":"hello"}"#,
            r#"{"type":"transcript.text.delta","delta":" world","segment_id":"s1"}"#,
            r#"{"type":"transcript.text.segment","id":"s1","speaker":"B","start":1,"end":2,"text":" world"}"#,
        ]);
        assert_eq!(diarized.text(), "hello world");
        let segments_only = decode(&[
            r#"{"type":"transcript.text.segment","id":"s0","speaker":"A","start":0,"end":1,"text":"hello"}"#,
            r#"{"type":"transcript.text.segment","id":"s1","speaker":"B","start":1,"end":2,"text":" world"}"#,
        ]);
        assert_eq!(segments_only.text(), "hello world");

        // A segment whose deltas did not carry its text is read after them.
        let unmatched = decode(&[
            r#"{"type":"transcript.text.delta","delta":"Please write to ","segment_id":"s0"}"#,
            r#"{"type":"transcript.text.segment","id":"s0","speaker":"A","start":0,"end":1,"text":"Please write to a@x.com."}"#,
            r#"{"type":"transcript.text.delta","delta":" Bye ","segment_id":"s1"}"#,
            r#"{"type":"transcript.text.segment","id":"s1","speaker":"B","start":1,"end":2,"text":"Bye"}"#,
        ]);
        assert_eq!(
            unmatched.text(),
            "Please write to  Bye \nPlease write to a@x.com."
        );

        // Segments the deltas did not carry need not be adjacent: each is a
        // text of its own.
        let apart = decode(&[
            r#"{"type":"transcript.text.delta","delta":"one","segment_id":"s0"}"#,
            r#"{"type":"transcript.text.segment","id":"s0","speaker":"A","start":0,"end":1,"text":"do_foo"}"#,
            r#"{"type":"transcript.text.delta","delta":"two","segment_id":"s1"}"#,
            r#"{"type":"transcript.text.segment","id":"s1","speaker":"B","start":1,"end":2,"text":"bar_x"}"#,
        ]);
        assert_eq!(apart.text(), "onetwo\ndo_foo\nbar_x");
    }

    /// Past a fail-open cap a diarized transcript goes out unscanned, and
    /// the capture records its text once: a segment repeating its deltas
    /// adds nothing.
    #[test]
    fn a_released_diarized_segment_is_captured_once() {
        use aisix_core::models::GuardrailHookPoint;
        use aisix_guardrails::{builtin_rule, GuardrailChain, PiiAction, PiiGuardrail};
        let pii: std::sync::Arc<dyn aisix_guardrails::Guardrail> = std::sync::Arc::new(
            PiiGuardrail::new(
                vec![builtin_rule("email", PiiAction::Mask).unwrap()],
                GuardrailHookPoint::Output,
                1 << 20,
                false,
            )
            .with_stream_window(16, 4),
        );
        let chain = std::sync::Arc::new(GuardrailChain::new(vec![pii]));
        let mut win = super::TranscriptWindow::new(&chain, Some(1 << 20), "m").unwrap();
        let mut obs = super::StreamedTranscript::default();
        let frame = |v: serde_json::Value| format!("data: {v}\n\n");
        let raw = [
            frame(serde_json::json!({"type": "transcript.text.delta", "delta": "hi there ", "segment_id": "s0"})),
            frame(serde_json::json!({"type": "transcript.text.segment", "id": "s0", "speaker": "A", "start": 0.0, "end": 1.0, "text": "hi there "})),
            frame(serde_json::json!({"type": "transcript.text.delta", "delta": "bye", "segment_id": "s1"})),
            frame(serde_json::json!({"type": "transcript.text.segment", "id": "s1", "speaker": "B", "start": 1.0, "end": 2.0, "text": "bye"})),
        ]
        .concat();
        let out = win.release(&mut obs, raw.as_bytes());
        assert_eq!(out, raw.as_bytes(), "released as the upstream sent it");
        assert_eq!(obs.text(), "hi there bye");
    }

    /// The observation is bounded, and the bound never splits a codepoint
    /// — the captured text is handed to `CapturedContent` as a `&str`.
    #[test]
    fn observation_is_capped_on_a_char_boundary() {
        let mut observed = super::StreamedTranscript::default();
        let events: Vec<aisix_gateway::SseEvent> = (0..4)
            .map(|_| aisix_gateway::SseEvent::Data(r#"{"delta":"日本語"}"#.to_string()))
            .collect();
        // 3 bytes per char: a 7-byte cap must stop after two chars.
        super::observe_transcript_events(&mut observed, &events, 7);
        assert_eq!(observed.text(), "日本");
    }

    /// An error envelope inside a transcription stream is the upstream's
    /// failure, recorded with the status its own code maps to; the
    /// ordinary transcript events never are one.
    #[test]
    fn an_in_band_error_envelope_is_recorded_as_the_stream_s_failure() {
        let mut observed = super::StreamedTranscript::default();
        let events = [
            r#"{"type":"transcript.text.delta","delta":"hel"}"#,
            r#"{"type":"error","error":{"message":"slow down","type":"rate_limit_error","code":429}}"#,
        ]
        .map(|p| aisix_gateway::SseEvent::Data(p.to_string()));
        super::observe_transcript_events(&mut observed, &events, 1024);
        let failure = observed
            .failure
            .clone()
            .expect("the error envelope is a failure");
        assert_eq!(failure.status, 429);
        assert_eq!(failure.error_class, "upstream_in_band");
        assert!(failure.error_message.contains("slow down"));
        assert_eq!(observed.text(), "hel");

        let mut clean = super::StreamedTranscript::default();
        let events = [
            r#"{"type":"transcript.text.delta","delta":"hi"}"#,
            r#"{"type":"transcript.text.done","text":"hi","error":null}"#,
        ]
        .map(|p| aisix_gateway::SseEvent::Data(p.to_string()));
        super::observe_transcript_events(&mut clean, &events, 1024);
        assert!(clean.failure.is_none());
    }

    /// The SSE read is content-type gated: a `srt`/`vtt` transcript is
    /// `text/plain` and may legitimately contain a line starting with
    /// `data:`, which must never be decoded as a usage-bearing event.
    #[test]
    fn plain_text_transcript_is_not_read_as_a_stream() {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static("text/plain; charset=utf-8"),
        );
        let body = concat!(
            "1\n00:00:00,000 --> 00:00:02,000\n",
            "data: {\"usage\":{\"input_tokens\":999,\"output_tokens\":999}}\n\n",
        );
        assert_eq!(
            super::observe_buffered_transcript(&headers, body.as_bytes()).and_then(|o| o.usage),
            None
        );
    }

    /// AISIX-Cloud#867 parity: a successful audio request must carry the
    /// resolved ProviderKey's telemetry attribution tags (provider_kind /
    /// provider_featured / branded_provider / pk_label) — same lookup as
    /// chat / messages / responses. Fails before the fix (empty tags).
    #[tokio::test]
    async fn emits_provider_telemetry_tags_issue_867() {
        let upstream = MockServer::builder().start().await;
        let body = serde_json::json!({
            "text": "hello world",
            "usage": {"type": "tokens", "input_tokens": 9, "output_tokens": 2, "total_tokens": 11}
        });
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&upstream)
            .await;

        let snap = new_snap_tagged(&upstream.uri());
        snap.models.insert(whisper_model("my-transcribe"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) = transcription_multipart("my-transcribe");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for /v1/audio/transcriptions 200")
            .expect("usage_sink sender dropped");
        assert_eq!(event.provider_kind, "catalog");
        assert!(event.provider_featured);
        assert_eq!(event.branded_provider, "openai");
        assert_eq!(event.pk_label, "prod-audio-key");
    }

    /// Issue #406: whisper-1 `{"text":"..."}` has no `usage` block —
    /// the request still emits a zero-token UsageEvent so it's visible
    /// in /logs and attributed (duration-based cost is a cross-repo
    /// follow-up).
    #[tokio::test]
    async fn transcriptions_emit_zero_token_event_without_usage() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"text": "hi"})),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-whisper"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) = transcription_multipart("my-whisper");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("zero-token UsageEvent must still be emitted (visibility)")
            .expect("usage_sink sender dropped");
        assert_eq!(event.prompt_tokens, 0);
        assert_eq!(event.completion_tokens, 0);
        assert_eq!(event.model_id, "m-1");
        assert_eq!(event.inbound_protocol, "openai");
    }

    /// Issue #406: TTS speech returns binary audio (no usage). It still
    /// emits a zero-token UsageEvent so the request is visible +
    /// attributed.
    #[tokio::test]
    async fn speech_emits_zero_token_usage_event() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/speech"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "audio/mpeg")
                    .set_body_bytes(b"ID3\x03\x00\x00\x00".to_vec()),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(tts_model("my-tts"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"my-tts","input":"Hello","voice":"alloy"}"#,
            ))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        // The event is emitted when the audio has streamed.
        to_bytes(resp.into_body(), 65536).await.unwrap();

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("speech must emit a zero-token UsageEvent (visibility)")
            .expect("usage_sink sender dropped");
        assert_eq!(event.prompt_tokens, 0);
        assert_eq!(event.completion_tokens, 0);
        assert_eq!(event.model_id, "m-2");
        assert_eq!(event.inbound_protocol, "openai");
    }

    #[tokio::test]
    async fn speech_sse_emits_token_usage_from_audio_done_event() {
        let upstream = MockServer::builder().start().await;
        let sse_body = concat!(
            "event: speech.audio.delta\n",
            "data: {\"type\":\"speech.audio.delta\",\"audio\":\"AAAA\"}\n\n",
            "event: speech.audio.done\n",
            "data: {\"type\":\"speech.audio.done\",\"usage\":{\"input_tokens\":3,\"output_tokens\":38,\"total_tokens\":41}}\n\n",
        );
        Mock::given(method("POST"))
            .and(path("/v1/audio/speech"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(tts_model("my-tts"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"my-tts","input":"Hello","voice":"alloy","stream_format":"sse"}"#,
            ))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        to_bytes(resp.into_body(), 65536).await.unwrap();

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("speech SSE must emit a UsageEvent")
            .expect("usage_sink sender dropped");
        assert_eq!(event.prompt_tokens, 3);
        assert_eq!(event.completion_tokens, 38);
        assert_eq!(event.total_tokens, 41);
        assert_eq!(event.modality_tokens.completion_audio_tokens, Some(38));
    }

    #[test]
    fn is_event_stream_matches_case_insensitively_and_rejects_prefixes() {
        let mut h = axum::http::HeaderMap::new();
        h.insert(
            axum::http::header::CONTENT_TYPE,
            "TEXT/EVENT-STREAM; charset=utf-8".parse().unwrap(),
        );
        assert!(super::is_event_stream(&h));

        h.insert(
            axum::http::header::CONTENT_TYPE,
            "text/event-streaming".parse().unwrap(),
        );
        assert!(!super::is_event_stream(&h));
    }

    #[test]
    fn speech_sse_decoder_resumes_after_oversized_delta_frame() {
        let mut decoder = super::SpeechSseDecoder::new(256);
        let big_audio = "A".repeat(1024);
        let stream = format!(
            "event: speech.audio.delta\ndata: {{\"type\":\"speech.audio.delta\",\"audio\":\"{big_audio}\"}}\n\n\
event: speech.audio.done\ndata: {{\"type\":\"speech.audio.done\",\"usage\":{{\"input_tokens\":3,\"output_tokens\":38,\"total_tokens\":41}}}}\n\n"
        );
        let mut observed = super::StreamedTranscript::default();
        for chunk in stream.as_bytes().chunks(64) {
            let events = decoder.feed(chunk);
            super::observe_speech_events(&mut observed, &events);
        }
        if let Some(ev) = decoder.finish() {
            super::observe_speech_events(&mut observed, std::slice::from_ref(&ev));
        }
        let usage = observed
            .usage
            .expect("terminal speech.audio.done usage must survive an oversized delta frame");
        assert_eq!(usage.prompt_tokens, 3);
        assert_eq!(usage.completion_tokens, 38);
        assert_eq!(usage.upstream_total_tokens, 41);
        assert_eq!(usage.modality.completion_audio_tokens, Some(38));
    }

    #[tokio::test]
    async fn speech_sse_records_terminal_usage_when_relay_drops_after_cr_or_crlf() {
        use futures::StreamExt as _;

        let event = "event: speech.audio.done\rdata: {\"type\":\"speech.audio.done\",\"usage\":{\"input_tokens\":3,\"output_tokens\":38,\"total_tokens\":41}}";
        let data = "data: {\"type\":\"speech.audio.done\",\"usage\":{\"input_tokens\":3,\"output_tokens\":38,\"total_tokens\":41}}";
        let cases: Vec<Vec<String>> = vec![
            vec![format!("{event}\r\r")],
            vec![format!("{data}\r\n\r\n")],
            vec![format!("{data}\r"), "\n".into(), "\r".into(), "\n".into()],
            vec![format!("{data}\n"), "\r".into(), "\n".into()],
        ];
        for chunks in cases {
            let recorded = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let sink = recorded.clone();
            let upstream = futures::stream::iter(
                chunks
                    .clone()
                    .into_iter()
                    .map(|chunk| Ok(super::Bytes::from(chunk))),
            )
            // Keep the upstream open: dropping the client must not depend on
            // end-of-stream finalization to record usage.
            .chain(futures::stream::pending());
            let mut relay = Box::pin(super::relay_bytes_inner(
                upstream,
                Default::default(),
                None,
                None,
                true,
                move |observed| sink.lock().unwrap().push(observed),
            ));
            for chunk in &chunks {
                let received = relay.next().await.expect("relayed chunk").unwrap();
                assert_eq!(received.as_ref(), chunk.as_bytes());
            }
            assert!(recorded.lock().unwrap().is_empty());
            drop(relay);
            let recorded = recorded.lock().unwrap();
            assert_eq!(recorded.len(), 1);
            assert!(!recorded[0].reached_end);
            let usage = recorded[0]
                .usage
                .as_ref()
                .expect("terminal usage must be recorded before dropping the relay");
            assert_eq!(usage.prompt_tokens, 3);
            assert_eq!(usage.completion_tokens, 38);
            assert_eq!(usage.upstream_total_tokens, 41);
        }
    }

    #[test]
    fn speech_sse_decoder_consumes_split_crlf_without_extra_frames() {
        use aisix_gateway::SseEvent;

        for first in ["\n", "\r", "\r\n"] {
            for second in ["\n", "\r", "\r\n"] {
                if first == "\r" && second == "\n" {
                    // Together these form a single CRLF, not a blank line.
                    continue;
                }
                let stream = format!("data: one{first}{second}data: two{first}{second}");
                let terminator_end = "data: one".len() + first.len() + second.len();
                for split in 0..=stream.len() {
                    let mut decoder = super::SpeechSseDecoder::new(1024);
                    let mut events = decoder.feed(&stream.as_bytes()[..split]);
                    if split >= terminator_end {
                        assert_eq!(
                            events.first(),
                            Some(&SseEvent::Data("one".into())),
                            "stream {stream:?}, split {split}"
                        );
                    }
                    assert!(decoder.feed(b"").is_empty());
                    events.extend(decoder.feed(&stream.as_bytes()[split..]));
                    assert_eq!(
                        events,
                        vec![SseEvent::Data("one".into()), SseEvent::Data("two".into()),],
                        "stream {stream:?}, split {split}"
                    );
                    assert!(decoder.finish().is_none());
                }
            }
        }

        let mut decoder = super::SpeechSseDecoder::new(1024);
        assert_eq!(
            decoder.feed(b"data: one\r\r"),
            vec![SseEvent::Data("one".into())]
        );
        assert!(decoder.feed(b"").is_empty());
        assert!(decoder.feed(b"\n").is_empty());
        assert!(
            decoder.buf.is_empty(),
            "the LF of a split CRLF belongs to the previous frame"
        );
        assert!(decoder.feed(b"data: two\r").is_empty());
        assert!(decoder.feed(b"\n").is_empty());
        assert_eq!(decoder.feed(b"\n"), vec![SseEvent::Data("two".into())]);
    }

    #[test]
    fn speech_sse_decoder_frame_cap_consistent_across_crlf_and_cr_boundaries() {
        use aisix_gateway::SseEvent;

        let crlf_frame = b"data: one\r\n\r\n";
        let crlf_cap = crlf_frame.len() - 1; // bytes through terminating CR

        // Unsplit CRLF at cap
        let mut decoder = super::SpeechSseDecoder::new(crlf_cap);
        assert_eq!(decoder.feed(crlf_frame), vec![SseEvent::Data("one".into())]);
        assert!(decoder.buf.is_empty());

        // Split CRLF at cap (LF in next chunk)
        let mut decoder = super::SpeechSseDecoder::new(crlf_cap);
        assert_eq!(
            decoder.feed(&crlf_frame[..crlf_cap]),
            vec![SseEvent::Data("one".into())]
        );
        assert!(decoder.feed(&crlf_frame[crlf_cap..]).is_empty());
        assert!(decoder.buf.is_empty());

        // Unsplit & split CRLF over cap by 1 byte
        let mut decoder = super::SpeechSseDecoder::new(crlf_cap - 1);
        assert!(decoder.feed(crlf_frame).is_empty());
        let mut decoder = super::SpeechSseDecoder::new(crlf_cap - 1);
        assert!(decoder.feed(&crlf_frame[..crlf_cap]).is_empty());
        assert!(decoder.feed(&crlf_frame[crlf_cap..]).is_empty());

        // Bare-CR frame at exact cap and over cap by 1 byte
        let bare_cr_frame = b"data: one\r\r";
        let mut decoder = super::SpeechSseDecoder::new(bare_cr_frame.len());
        assert_eq!(
            decoder.feed(bare_cr_frame),
            vec![SseEvent::Data("one".into())]
        );
        let mut decoder = super::SpeechSseDecoder::new(bare_cr_frame.len() - 1);
        assert!(decoder.feed(bare_cr_frame).is_empty());
    }

    #[tokio::test]
    async fn speech_sse_uppercase_content_type_emits_token_usage() {
        let upstream = MockServer::builder().start().await;
        let sse_body = concat!(
            "event: speech.audio.done\n",
            "data: {\"type\":\"speech.audio.done\",\"usage\":{\"input_tokens\":5,\"output_tokens\":20,\"total_tokens\":25}}\n\n",
        );
        Mock::given(method("POST"))
            .and(path("/v1/audio/speech"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw(sse_body, "TEXT/EVENT-STREAM; charset=utf-8"),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(tts_model("my-tts"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"my-tts","input":"Hello","voice":"alloy","stream_format":"sse"}"#,
            ))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        to_bytes(resp.into_body(), 65536).await.unwrap();

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("speech SSE must emit a UsageEvent")
            .expect("usage_sink sender dropped");
        assert_eq!(event.prompt_tokens, 5);
        assert_eq!(event.completion_tokens, 20);
        assert_eq!(event.total_tokens, 25);
        assert_eq!(event.modality_tokens.completion_audio_tokens, Some(20));
    }
    #[test]
    fn speech_done_usage_maps_fields_and_ignores_other_events() {
        let done = serde_json::json!({
            "type": "speech.audio.done",
            "usage": {"input_tokens": 3, "output_tokens": 38, "total_tokens": 41}
        });
        let usage = super::speech_done_usage(&done).unwrap();
        assert_eq!(usage.prompt_tokens, 3);
        assert_eq!(usage.completion_tokens, 38);
        assert_eq!(usage.upstream_total_tokens, 41);
        assert_eq!(usage.modality.completion_audio_tokens, Some(38));

        let delta = serde_json::json!({
            "type": "speech.audio.delta",
            "audio": "AAAA"
        });
        assert_eq!(super::speech_done_usage(&delta), None);
    }

    #[test]
    fn speech_stream_reader_accumulates_fieldwise_max_without_charging_tokens() {
        use crate::token_estimate::StreamReader;

        let done = |input: u32, output: u32, total: u32| {
            serde_json::json!({
                "type": "speech.audio.done",
                "usage": {"input_tokens": input, "output_tokens": output, "total_tokens": total}
            })
        };
        let frames = [done(3, 38, 41), done(3, 10, 13), done(5, 12, 17)];

        let mut reader = super::SpeechStreamReader::new();
        assert!(!reader.reported());
        for frame in &frames[..2] {
            assert!(reader.observe(frame));
        }
        assert!(reader.reported());

        let mut observed = super::StreamedTranscript::default();
        let events: Vec<_> = frames[..2]
            .iter()
            .map(|f| aisix_gateway::SseEvent::Data(f.to_string()))
            .collect();
        super::observe_speech_events(&mut observed, &events);
        let native = observed.usage.unwrap();
        assert_eq!(native.prompt_tokens, 3);
        assert_eq!(native.completion_tokens, 38);
        assert_eq!(native.upstream_total_tokens, 41);
        assert_eq!(native.modality.completion_audio_tokens, Some(38));

        assert!(reader.observe(&frames[2]));
        assert!(reader.observe(&serde_json::json!({"type": "speech.audio.delta", "audio": "AAAA"})));
        reader.observe(&serde_json::json!({"type": "speech.audio.done"}));

        let settled = Box::new(reader).settle(true, true);
        assert_eq!(settled.usage.prompt_tokens, 5);
        assert_eq!(settled.usage.completion_tokens, 38);
        assert_eq!(settled.usage.upstream_total_tokens, 41);
        assert_eq!(settled.usage.modality.completion_audio_tokens, Some(38));
        assert_eq!(settled.charged_tokens, 0);
    }

    /// gpt-4o-transcribe with a non-default `response_format` can return
    /// the *duration* usage variant — `{"type":"duration","seconds":N}` —
    /// which carries no `input_tokens`. `extract_token_usage` must degrade
    /// that to `None` (→ a zero-token emit, never a panic or mis-parse),
    /// consistent with the duration-cost being a cross-repo follow-up.
    /// Per OpenAI's `usage` oneOf (TranscriptTextUsageTokens |
    /// TranscriptTextUsageDuration):
    /// <https://platform.openai.com/docs/api-reference/audio/json-object>
    #[test]
    fn extract_token_usage_ignores_duration_variant() {
        let v = serde_json::json!({
            "text": "hello world",
            "usage": {"type": "duration", "seconds": 42.7}
        });
        assert_eq!(super::extract_token_usage(&v), None);
    }

    #[test]
    fn extract_token_usage_reads_chat_style_details() {
        let v = serde_json::json!({
            "usage": {
                "prompt_tokens": 31,
                "completion_tokens": 9,
                "prompt_tokens_details": {"audio_tokens": 20}
            }
        });
        let usage = super::extract_token_usage(&v).unwrap();
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (31, 9));
        assert_eq!(usage.modality.prompt_audio_tokens, Some(20));
    }

    #[test]
    fn extract_token_usage_skips_a_null_transcription_count() {
        let v = serde_json::json!({
            "usage": {
                "input_tokens": null,
                "output_tokens": null,
                "prompt_tokens": 31,
                "completion_tokens": 9
            }
        });
        let usage = super::extract_token_usage(&v).unwrap();
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (31, 9));
    }

    /// #655 parity: an upstream 5xx on /v1/audio/speech now emits ONE zero-token
    /// UsageEvent so the failed request is visible in Logs (status + error
    /// class) and attributed to the api_key — instead of being dropped. Mirrors
    /// `completions.rs::upstream_5xx_emits_zero_token_error_event`.
    #[tokio::test]
    async fn speech_5xx_emits_zero_token_error_event() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/speech"))
            .respond_with(ResponseTemplate::new(500).set_body_string("Internal"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(tts_model("my-tts"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let req = speech_req(r#"{"model":"my-tts","input":"hi","voice":"alloy"}"#);
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("a failed /v1/audio/speech must emit a zero-token UsageEvent")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.status_code, 502, "upstream 5xx maps to 502");
        assert_eq!(ev.prompt_tokens, 0);
        assert_eq!(ev.api_key_id, "k-1");
        assert_eq!(ev.requested_model, "my-tts");
        assert!(
            !ev.error_class.is_empty(),
            "error_class must classify the failure"
        );
        // One event per upstream attempt (#655): each of the direct
        // model's own retries fails the same way and leaves its own row,
        // none of them billed.
        let mut events = vec![ev];
        while let Ok(more) = rx.try_recv() {
            events.push(more);
        }
        let hits = upstream.received_requests().await.unwrap_or_default().len();
        assert!(
            hits > 1,
            "the direct model's retry budget should replay a 5xx"
        );
        assert_eq!(events.len(), hits, "exactly one event per upstream attempt");
        for (i, ev) in events.iter().enumerate() {
            assert_eq!(ev.attempt_index, i as u32);
            assert_eq!(ev.attempt_kind, if i == 0 { "initial" } else { "retry" });
            assert_eq!(ev.status_code, events[0].status_code);
            assert_eq!((ev.prompt_tokens, ev.completion_tokens), (0, 0));
        }
    }

    /// AISIX-Cloud#867: `/v1/audio/speech` (JSON body) must apply the PK's
    /// `request.*` overrides to BOTH the request body
    /// (`default_body_fields`) and the request headers (`default_headers`).
    /// The Mock matches only when the upstream request carries the injected
    /// body field AND header, so a 200 proves both were applied.
    #[tokio::test]
    async fn speech_applies_pk_request_overrides_issue_867() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/speech"))
            .and(body_partial_json(serde_json::json!({"safe_flag": true})))
            .and(header("x-custom", "trace-on"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"AUDIO".to_vec()))
            .mount(&upstream)
            .await;

        let snap = new_snap_overrides(&upstream.uri());
        snap.models.insert(tts_model("my-tts"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"my-tts","input":"hi","voice":"alloy"}"#,
            ))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    /// AISIX-Cloud#867: `/v1/audio/transcriptions` (multipart body) must
    /// apply the PK's `request.default_headers` to the upstream request.
    /// Body `request.*` overrides do NOT apply (the body is a multipart
    /// form, not JSON). The Mock matches only on the injected header, so a
    /// 200 proves the operator header was applied.
    #[tokio::test]
    async fn transcriptions_applies_default_headers_issue_867() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .and(header("x-custom", "trace-on"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"text": "hi"})),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap_overrides(&upstream.uri());
        snap.models.insert(whisper_model("my-transcribe"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let (ct, body) = transcription_multipart("my-transcribe");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    fn pii_guardrail(hook: &str) -> ResourceEntry<aisix_core::Guardrail> {
        let json = format!(
            r#"{{"name":"pii","enabled":true,"hook_point":"{hook}","kind":"pii","detectors":[{{"type":"email","action":"mask"}}]}}"#
        );
        let g: aisix_core::Guardrail = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("g-pii", g, 1)
    }

    fn keyword_output_guardrail(literal: &str) -> ResourceEntry<aisix_core::Guardrail> {
        let json = format!(
            r#"{{"name":"t-out","enabled":true,"hook_point":"output","fail_open":false,"kind":"keyword","patterns":[{{"kind":"literal","value":"{literal}"}}]}}"#
        );
        let g: aisix_core::Guardrail = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("g-out", g, 1)
    }

    /// Multipart body carrying `model` + an optional text `prompt` field +
    /// a tiny fake audio `file` — for the #696 prompt-field guardrail tests.
    fn transcription_multipart_with_prompt(
        model: &str,
        prompt: &str,
    ) -> (String, axum::body::Body) {
        let body = format!(
            "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n\
             --b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n{prompt}\r\n\
             --b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\n\
             Content-Type: audio/mpeg\r\n\r\nID3fakeaudio\r\n--b--\r\n"
        );
        (
            "multipart/form-data; boundary=b".to_string(),
            axum::body::Body::from(body),
        )
    }

    /// #696: a mask-action PII detector must rewrite the TTS `input` text
    /// before the body reaches the upstream. Pre-#696 the mask action was a
    /// silent no-op on /v1/audio/speech.
    #[tokio::test]
    async fn speech_pii_mask_rewrites_input_before_upstream_issue_696() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/speech"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"fakeaudio".to_vec()))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(tts_model("my-tts"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, pii_guardrail("input"));

        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "my-tts",
            "input": "read out a@x.com please",
            "voice": "alloy"
        });
        let resp = tower::ServiceExt::oneshot(app, speech_req(&body.to_string()))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let reqs = upstream.received_requests().await.unwrap();
        let sent = String::from_utf8_lossy(&reqs[0].body).into_owned();
        assert!(sent.contains("[EMAIL_REDACTED]"), "sent: {sent}");
        assert!(
            !sent.contains("a@x.com"),
            "raw PII forwarded upstream: {sent}"
        );
    }

    /// #696: the transcription `prompt` form field is caller text forwarded
    /// verbatim — an input guardrail must scan it. A blocked literal returns
    /// 422 and the upstream is never contacted.
    #[tokio::test]
    async fn transcription_prompt_field_input_guardrail_blocks_issue_696() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"text":"x"})))
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-whisper"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let app = build_app(snap);
        let (ct, body) = transcription_multipart_with_prompt("my-whisper", "please BLOCKME now");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    /// #696: a mask-action PII detector must rewrite the transcription
    /// `prompt` form field before the form is forwarded upstream.
    #[tokio::test]
    async fn transcription_prompt_field_pii_masked_before_upstream_issue_696() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"text":"x"})))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-whisper"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, pii_guardrail("input"));

        let app = build_app(snap);
        let (ct, body) =
            transcription_multipart_with_prompt("my-whisper", "the speaker is a@x.com");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let reqs = upstream.received_requests().await.unwrap();
        let sent = String::from_utf8_lossy(&reqs[0].body).into_owned();
        assert!(sent.contains("[EMAIL_REDACTED]"), "sent: {sent}");
        assert!(
            !sent.contains("a@x.com"),
            "raw PII forwarded upstream: {sent}"
        );
    }

    /// #696: a mask-action PII detector on the OUTPUT hook must rewrite the
    /// transcript text before it reaches the caller. Pre-#696 the transcript
    /// was returned raw. Counts must land on the emitted UsageEvent.
    #[tokio::test]
    async fn transcription_output_pii_masked_issue_696() {
        let upstream = MockServer::builder().start().await;
        let body = serde_json::json!({
            "text": "my address is a@x.com thanks",
            "usage": {"type": "tokens", "input_tokens": 9, "output_tokens": 6, "total_tokens": 15}
        });
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-whisper"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, pii_guardrail("output"));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) = transcription_multipart("my-whisper");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let text = v["text"].as_str().unwrap();
        assert!(text.contains("[EMAIL_REDACTED]"), "client got: {text}");
        assert!(
            !text.contains("a@x.com"),
            "raw PII reached the caller: {text}"
        );

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert_eq!(event.redacted_entity_counts.get("email"), Some(&1));
    }

    /// #696: an OUTPUT keyword guardrail must block a transcript carrying a
    /// blocked literal — the caller gets the 422 content_filter envelope,
    /// but the UsageEvent keeps the billed tokens marked guardrail_blocked
    /// (the upstream already charged for the transcription) — same
    /// convention as completions #911 [23].
    #[tokio::test]
    async fn transcription_output_guardrail_blocks_with_billed_usage_issue_696() {
        let upstream = MockServer::builder().start().await;
        let body = serde_json::json!({
            "text": "the secret word is BLOCKME",
            "usage": {"type": "tokens", "input_tokens": 21, "output_tokens": 7, "total_tokens": 28}
        });
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-whisper"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) = transcription_multipart("my-whisper");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
        assert!(!v["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("BLOCKME"));

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for the billed-then-blocked transcript")
            .expect("usage_sink sender dropped");
        assert_eq!(event.status_code, 422);
        assert!(event.guardrail_blocked, "event must be marked blocked");
        assert_eq!(event.prompt_tokens, 21, "billed tokens must be kept");
        assert_eq!(event.completion_tokens, 7);
    }

    fn keyword_output_guardrail_fail_open(literal: &str) -> ResourceEntry<aisix_core::Guardrail> {
        let json = format!(
            r#"{{"name":"t-out-open","enabled":true,"hook_point":"output","fail_open":true,"kind":"keyword","patterns":[{{"kind":"literal","value":"{literal}"}}]}}"#
        );
        let g: aisix_core::Guardrail = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("g-out-open", g, 1)
    }

    /// `response_format=text`, i.e. the transcription shape whose response
    /// is a bare transcript rather than JSON.
    fn transcription_multipart_text_format(model: &str) -> (String, axum::body::Body) {
        let body = format!(
            "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n\
             --b\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\ntext\r\n\
             --b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\n\
             Content-Type: audio/mpeg\r\n\r\nID3fakeaudio\r\n--b--\r\n"
        );
        (
            "multipart/form-data; boundary=b".to_string(),
            axum::body::Body::from(body),
        )
    }

    /// Drive one `response_format=text` transcription whose upstream answers
    /// with `body`, under `guardrail`. Returns the response status, the
    /// relayed bytes and the UsageEvent.
    async fn plain_text_transcript_case(
        body: Vec<u8>,
        guardrail: ResourceEntry<aisix_core::Guardrail>,
    ) -> (StatusCode, axum::body::Bytes, aisix_obs::UsageEvent) {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/plain")
                    .set_body_bytes(body),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-whisper"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, guardrail);

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, form) = transcription_multipart_text_format("my-whisper");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(form)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("a transcription always emits a UsageEvent")
            .expect("usage_sink sender dropped");
        (status, bytes, event)
    }

    /// A transcript the gateway cannot decode is scanned as a lossy copy,
    /// so the bytes `from_utf8_lossy` replaced would reach the caller read
    /// by nothing. With a guardrail on the response side that fails closed,
    /// that is a refusal, under `/mcp`'s predicate and the same
    /// `unscannable_body` tag.
    #[tokio::test]
    async fn undecodable_transcript_is_refused_under_a_fail_closed_output_row() {
        let mut body = b"the transcript ends here: ".to_vec();
        body.extend_from_slice(&[0xff, 0xfe, 0xfd]);
        let (status, bytes, event) =
            plain_text_transcript_case(body.clone(), keyword_output_guardrail("NOMATCH")).await;

        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
        assert_eq!(v["error"]["code"], "guardrail_unavailable");
        assert_eq!(
            v["error"]["message"],
            format!(
                "response rejected: a guardrail could not evaluate it ({})",
                crate::error::TAG_UNSCANNABLE_BODY
            )
        );
        assert!(
            !bytes.starts_with(b"the transcript ends here"),
            "the unscanned transcript must not be relayed"
        );
        assert!(event.guardrail_blocked, "the refusal is a guardrail block");
        assert_eq!(
            event.guardrail_bypassed_reason, "",
            "a refusal is not a bypass"
        );
    }

    /// The same body under a row that fails OPEN on the response side: the
    /// operator asked to be served rather than screened, so the transcript
    /// is relayed byte-for-byte — and the fact that part of it went unread
    /// is recorded, under the tag the fail-closed direction refuses with.
    #[tokio::test]
    async fn undecodable_transcript_under_a_fail_open_output_row_records_the_bypass() {
        let mut body = b"the transcript ends here: ".to_vec();
        body.extend_from_slice(&[0xff, 0xfe, 0xfd]);
        let (status, bytes, event) =
            plain_text_transcript_case(body.clone(), keyword_output_guardrail_fail_open("NOMATCH"))
                .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            bytes.as_ref(),
            body.as_slice(),
            "a fail-open row relays the upstream bytes unchanged"
        );
        assert!(!event.guardrail_blocked);
        assert_eq!(
            event.guardrail_bypassed_reason,
            crate::error::TAG_UNSCANNABLE_BODY,
            "releasing a partly unread transcript is a bypass and must say so"
        );
    }

    /// A `response_format=text` transcript that IS valid UTF-8 is fully
    /// scannable, so the gate must not fire on it: it is scanned, allowed
    /// and relayed with nothing recorded as bypassed, even under the
    /// fail-closed row that refuses the undecodable one.
    #[tokio::test]
    async fn decodable_plain_text_transcript_is_scanned_and_relayed() {
        let body = b"the transcript ends here, in full".to_vec();
        let (status, bytes, event) =
            plain_text_transcript_case(body.clone(), keyword_output_guardrail("NOMATCH")).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(bytes.as_ref(), body.as_slice());
        assert!(!event.guardrail_blocked);
        assert_eq!(
            event.guardrail_bypassed_reason, "",
            "a body the guardrail could read is not a bypass"
        );
    }

    /// Failing open on what could not be read is not failing open on what
    /// could: the lossy text is still scanned, so a fail-open row blocks on
    /// a literal in the decodable part rather than releasing it. The bypass
    /// is recorded alongside the block, because the undecodable tail went
    /// unread either way.
    #[tokio::test]
    async fn fail_open_row_still_blocks_on_the_decodable_part() {
        let mut body = b"the secret word is BLOCKME".to_vec();
        body.extend_from_slice(&[0xff, 0xfe, 0xfd]);
        let (status, bytes, event) =
            plain_text_transcript_case(body, keyword_output_guardrail_fail_open("BLOCKME")).await;

        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
        assert!(event.guardrail_blocked);
        assert_eq!(
            event.guardrail_bypassed_reason,
            crate::error::TAG_UNSCANNABLE_BODY,
            "the undecodable tail went unread even though the rest blocked"
        );
    }

    /// #998: `stream=true` must not become a way around the output
    /// guardrail the same transcript gets when it is not streamed. A
    /// block-capable chain keeps the buffered relay — the whole
    /// transcript is scanned before any of it reaches the caller — so the
    /// streamed request is blocked exactly like the non-streamed one.
    #[tokio::test]
    async fn streamed_transcription_is_not_an_output_guardrail_bypass() {
        let upstream = MockServer::builder().start().await;
        let sse = concat!(
            "data: {\"type\":\"transcript.text.delta\",\"delta\":\"the secret word is \"}\n\n",
            "data: {\"type\":\"transcript.text.delta\",\"delta\":\"BLOCKME\"}\n\n",
            "data: {\"type\":\"transcript.text.done\",\"text\":\"the secret word is BLOCKME\",",
            "\"usage\":{\"type\":\"tokens\",\"input_tokens\":21,\"output_tokens\":7}}\n\n",
            "data: [DONE]\n\n",
        );
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-whisper"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_output_guardrail("BLOCKME"));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) = streaming_transcription_multipart("my-whisper");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "a blocked transcript must not be released just because it streamed"
        );
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert!(
            !String::from_utf8_lossy(&bytes).contains("BLOCKME"),
            "the blocked transcript must not reach the caller"
        );

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for the billed-then-blocked transcript")
            .expect("usage_sink sender dropped");
        assert_eq!(event.status_code, 422);
        assert!(event.guardrail_blocked, "event must be marked blocked");
        assert_eq!((event.prompt_tokens, event.completion_tokens), (21, 7));
    }

    /// AISIX-Cloud#1330 / #1024: a guardrail BLOCK leaves this handler
    /// through `Err`, so the terminal usage event is the shared
    /// zero-token error event. That branch is the one an auditor reads —
    /// "which policy refused this request" — and a drain wired only into
    /// the success path misses it silently.
    #[tokio::test]
    async fn blocked_request_names_the_policy_on_the_usage_event() {
        let upstream = MockServer::builder().start().await;
        let snap = new_snap(&upstream.uri());
        snap.models.insert(tts_model("my-tts"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let resp = tower::ServiceExt::oneshot(
            app,
            speech_req(r#"{"model":"my-tts","input":"say BLOCKME aloud","voice":"alloy"}"#),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for the refusal")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.guardrail_enforced_hits.len(), 1, "{ev:?}");
        assert_eq!(ev.guardrail_enforced_hits[0].guardrail_name, "t");
        assert_eq!(ev.guardrail_enforced_hits[0].hook, "input");
        assert_eq!(ev.guardrail_enforced_hits[0].action, "blocked");
        let wire = serde_json::to_string(&ev).unwrap();
        assert!(!wire.contains("BLOCKME"), "{wire}");
    }

    /// [`transcription_multipart_with_prompt`] plus `stream=true`, i.e.
    /// what a caller that wants the transcript incrementally AND supplies
    /// prompt text sends — the shape that reaches the relay closure.
    fn streaming_transcription_multipart_with_prompt(
        model: &str,
        prompt: &str,
    ) -> (String, axum::body::Body) {
        let body = format!(
            "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n\
             --b\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n\
             --b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n{prompt}\r\n\
             --b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\n\
             Content-Type: audio/mpeg\r\n\r\nID3fakeaudio\r\n--b--\r\n"
        );
        (
            "multipart/form-data; boundary=b".to_string(),
            axum::body::Body::from(body),
        )
    }

    /// A `kind: "pii"` row masking a version string on the INPUT hook —
    /// what an audio `prompt` actually gets, as opposed to the keyword
    /// BLOCK the sibling tests drive.
    fn masking_input_guardrail() -> ResourceEntry<aisix_core::Guardrail> {
        let g: aisix_core::Guardrail = serde_json::from_str(
            r#"{"name":"eda-mask","enabled":true,"hook_point":"input","kind":"pii","detectors":[],"custom_patterns":[{"name":"eda_version","regex":"version\\s*:\\s*(\\d+(?:\\.\\d+)+)","action":"mask","replacement":"***"}]}"#,
        )
        .unwrap();
        ResourceEntry::new("g-mask", g, 1)
    }

    /// AISIX-Cloud#1330 / #1024: the NON-streaming transcription's own
    /// emitter (`emit_audio_usage`) drains too. The sibling refusal test
    /// drives `/v1/audio/speech`, which is a different dispatch entirely,
    /// so without this the whole multipart surface's success path is
    /// unasserted.
    #[tokio::test]
    async fn transcription_mask_names_the_policy_on_the_usage_event() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "text": "hello world",
                "usage": {"type": "tokens", "input_tokens": 4, "output_tokens": 2, "total_tokens": 6}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-transcribe"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, masking_input_guardrail());

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) =
            transcription_multipart_with_prompt("my-transcribe", "build version: 9.9.9 ok");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // The masked prompt is what actually reached the provider.
        let seen = upstream.received_requests().await.unwrap();
        let forwarded = String::from_utf8_lossy(&seen[0].body).into_owned();
        assert!(forwarded.contains("***"), "{forwarded}");
        assert!(!forwarded.contains("9.9.9"), "{forwarded}");

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.guardrail_enforced_hits.len(), 1, "{ev:?}");
        assert_eq!(ev.guardrail_enforced_hits[0].guardrail_name, "eda-mask");
        assert_eq!(ev.guardrail_enforced_hits[0].hook, "input");
        assert_eq!(ev.guardrail_enforced_hits[0].action, "masked");
        let wire = serde_json::to_string(&ev).unwrap();
        assert!(!wire.contains("9.9.9"), "{wire}");
    }

    /// The STREAMED transcription relay's end-of-stream emit — the one
    /// emitter on this surface that runs from a `move` closure after the
    /// handler frame is gone, and the reason the audit handle is cloned
    /// beside `applied_guardrails` rather than read from the chain.
    /// Nothing else in the suite reaches it.
    #[tokio::test]
    async fn streamed_transcription_mask_names_the_policy_on_the_usage_event() {
        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"type\":\"transcript.text.delta\",\"delta\":\"hello\"}\n\n\
data: {\"type\":\"transcript.text.done\",\"text\":\"hello world\"}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-transcribe"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, masking_input_guardrail());

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) = streaming_transcription_multipart_with_prompt(
            "my-transcribe",
            "build version: 9.9.9 ok",
        );
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        // Drain the body so the relay's end-of-stream emit runs.
        let _ = to_bytes(resp.into_body(), usize::MAX).await.unwrap();

        let ev = tokio::time::timeout(std::time::Duration::from_millis(1000), rx.recv())
            .await
            .expect("the streamed relay must emit a UsageEvent")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.guardrail_enforced_hits.len(), 1, "{ev:?}");
        assert_eq!(ev.guardrail_enforced_hits[0].guardrail_name, "eda-mask");
        assert_eq!(ev.guardrail_enforced_hits[0].hook, "input");
        assert_eq!(ev.guardrail_enforced_hits[0].action, "masked");
        let wire = serde_json::to_string(&ev).unwrap();
        assert!(!wire.contains("9.9.9"), "{wire}");
    }

    /// A streamed transcription relay writes ONE access-log line, at the
    /// relay's end rather than when the head went out, so each of the three
    /// endings reports its own outcome (AISIX-Cloud#1571).
    ///
    /// `downstream_latency_ms` is deliberately NOT asserted to be a time-to-first-frame
    /// here: this relay's usage event reports the WHOLE relay as what the
    /// caller waited for, and the line reports the same figure the event
    /// does. Changing that would be a change to the usage event's meaning,
    /// not to this line.
    #[tokio::test]
    async fn a_streamed_transcription_writes_one_line_per_stream_ending() {
        let upstream = crate::test_log::spawn_sse_upstream(vec![
            "data: {\"type\":\"transcript.text.delta\",\"delta\":\"hello\"}\n\n".to_string(),
            "data: {\"type\":\"transcript.text.delta\",\"delta\":\" world\"}\n\n".to_string(),
            "data: {\"type\":\"transcript.text.done\",\"text\":\"hello world\",\
             \"usage\":{\"type\":\"tokens\",\"total_tokens\":38,\"input_tokens\":26,\
             \"output_tokens\":12}}\n\n"
                .to_string(),
            "data: [DONE]\n\n".to_string(),
        ])
        .await;

        let snap = new_snap(&upstream);
        snap.models.insert(whisper_model("my-transcribe"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg()).without_cache();
        let metrics = state.metrics.clone();
        let app = crate::build_router(state);

        let endings = crate::test_log::three_stream_endings(app, || {
            let (ct, body) = streaming_transcription_multipart("my-transcribe");
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", ct)
                .body(body)
                .unwrap()
        })
        .await;
        crate::test_log::assert_one_line_per_ending(&endings, "/v1/audio/transcriptions", "k-1");
        crate::test_log::assert_request_families_follow_the_endings(
            &metrics,
            "/v1/audio/transcriptions",
            true,
        );
        assert_eq!(
            endings.delivered.num("total_tokens"),
            Some(38),
            "the terminal frame's counts belong on the line that reports the relay's end",
        );
    }

    /// A streamed transcription under a `pii` row in `window` mode: what
    /// the caller reads and the usage event it leaves.
    async fn transcript_window_case(
        parts: &[&str],
        row: serde_json::Value,
    ) -> (StatusCode, String, aisix_obs::UsageEvent) {
        let upstream = MockServer::builder().start().await;
        let mut sse = String::new();
        for d in parts {
            sse.push_str(&format!(
                "data: {}\n\n",
                serde_json::json!({"type": "transcript.text.delta", "delta": d})
            ));
        }
        sse.push_str(&format!(
            "data: {}\n\ndata: [DONE]\n\n",
            serde_json::json!({"type": "transcript.text.done", "text": parts.concat(),
                "usage": {"type": "tokens", "input_tokens": 21, "output_tokens": 7}})
        ));
        Mock::given(method("POST"))
            .and(path("/v1/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .mount(&upstream)
            .await;
        let snap = new_snap(&upstream.uri());
        snap.models.insert(whisper_model("my-whisper"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let mut row = row;
        row["name"] = "window-row".into();
        row["enabled"] = true.into();
        row["kind"] = "pii".into();
        row["hook_point"] = "output".into();
        row["stream_processing_mode"] = "window".into();
        row["window_size"] = 24.into();
        row["window_overlap_size"] = 4.into();
        let row: aisix_core::Guardrail = serde_json::from_value(row).unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-window", row, 1));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_app_with_sink(snap, tx);
        let (ct, body) = streaming_transcription_multipart("my-whisper");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", ct)
            .body(body)
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        let status = resp.status();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
        let event = tokio::time::timeout(std::time::Duration::from_millis(2000), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage_sink sender dropped");
        (status, body, event)
    }

    const WINDOW_TRANSCRIPT: [&str; 8] = [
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
    async fn streamed_transcript_window_masks_a_split_value() {
        let (status, body, event) = transcript_window_case(
            &WINDOW_TRANSCRIPT,
            serde_json::json!({"detectors": [{"type": "email", "action": "mask"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains("example.com"), "{body}");
        assert!(body.contains("[EMAIL_REDACTED]"), "{body}");
        assert!(body.contains("transcript.text.done"), "{body}");
        assert!(!event.guardrail_blocked);
        assert_eq!((event.prompt_tokens, event.completion_tokens), (21, 7));
    }

    #[tokio::test]
    async fn streamed_transcript_window_block_ends_on_an_error_event() {
        const JWT: &str = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
        let mut parts = WINDOW_TRANSCRIPT.to_vec();
        parts.insert(6, JWT);
        parts.insert(7, " after. ");
        let (status, body, event) = transcript_window_case(
            &parts,
            serde_json::json!({"detectors": [{"type": "email", "action": "mask"}, {"type": "jwt", "action": "block"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains(JWT), "{body}");
        assert!(body.contains("The quick brown fox "), "{body}");
        assert!(body.contains("event: error"), "{body}");
        assert!(!body.contains("transcript.text.done"), "{body}");
        assert!(event.guardrail_blocked);
        assert_eq!(event.status_code, 422);
    }

    #[tokio::test]
    async fn streamed_transcript_window_fail_closed_cap_refuses_the_held_token() {
        let long = "t".repeat(600);
        let mut parts = WINDOW_TRANSCRIPT.to_vec();
        parts.push(&long);
        let (status, body, event) = transcript_window_case(
            &parts,
            serde_json::json!({"detectors": [{"type": "email", "action": "mask"}], "max_buffer_bytes": 300, "on_buffer_exceeded": "fail_closed"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(!body.contains(&long), "the held token went out");
        assert!(body.contains("event: error"), "{body}");
        assert!(event.guardrail_blocked);
    }

    #[tokio::test]
    async fn streamed_transcript_window_fail_open_cap_releases_and_records_the_bypass() {
        let long = "t".repeat(600);
        let mut parts = WINDOW_TRANSCRIPT.to_vec();
        parts.push(&long);
        let (status, body, event) = transcript_window_case(
            &parts,
            serde_json::json!({"detectors": [{"type": "email", "action": "mask"}], "max_buffer_bytes": 300, "on_buffer_exceeded": "fail_open"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains("transcript.text.done"), "{body}");
        assert!(!event.guardrail_blocked);
        assert_eq!(
            event.guardrail_bypassed_reason,
            crate::error::TAG_OUTPUT_BUFFER_EXCEEDED
        );
    }
}
