//! Per-attempt routing telemetry shared by the Model-Group dispatch
//! endpoints (#655).
//!
//! Each upstream attempt — the initial try, a same-target retry, or a
//! fallback to a different target — becomes its own `UsageEvent`. A failed
//! attempt carries its error info and the usage its upstream had reported
//! by then, usually none; the winning attempt carries the answer's
//! tokens/cost. All attempts of one request share `request_id`
//! (the trace/group key) and are ordered by `index` — each attempt
//! is its own per-call log event.
//!
//! The type lives in its own module so `/v1/chat/completions`,
//! `/v1/messages`, and `/v1/responses` cannot drift apart on how they
//! classify and emit attempts.
//!
//! [`RoutingTelemetry::record`] is the single place an attempt is
//! recorded, and therefore the single place the per-attempt METRICS are
//! emitted — the `aisix_deployment_*` and `aisix_routing_*_fallbacks_total`
//! families. Read them together with the request families rather than
//! against them: `aisix_proxy_requests_total` samples once per client
//! request with the status the caller saw, so a request whose first
//! target 502'd and whose fallback succeeded is one `status="200"` sample
//! there, one failure here, and two rows in the usage log.

use std::time::Instant;

use aisix_gateway::BridgeError;
use aisix_obs::{ErrorSource, RequestOutcome};

use crate::error::ProxyError;

/// One recorded upstream attempt. See module docs.
#[derive(Clone)]
pub(crate) struct AttemptRecord {
    /// 0-based attempt index within the request.
    pub index: u32,
    /// `"initial"` (first try of the first target), `"retry"` (same
    /// target after a retryable failure), or `"fallback"` (a different
    /// target than the previous attempt).
    pub kind: &'static str,
    /// Routing target display name. Empty for direct (non-routing)
    /// models, where `model_id` already identifies the single model.
    pub target_model: String,
    /// UUID of the concrete Model row this attempt dispatched to. For a
    /// direct (non-routing) request this equals the requested entry's
    /// id. Feeds the emitted event's `model_id` so pricing resolves
    /// against the TARGET, not the group (AISIX-Cloud#790) — group ids
    /// have no pricing rows.
    pub target_model_id: String,
    /// Resolved ProviderKey UUID for this attempt's target — feeds the
    /// per-PK attribution tags on the emitted event. Empty when unknown.
    pub provider_key_id: String,
    /// This attempt's status (mapped upstream status / timeout on
    /// failure, 200 on success).
    pub status: u16,
    /// Whether this attempt supplied the terminal response. Its body can
    /// still report an upstream failure, recorded by status and class.
    pub success: bool,
    /// Bounded error class (`routing_error_class`) for a classified failure.
    pub error_class: String,
    /// Short, length-capped error message for a classified failure.
    pub error_message: String,
    /// This attempt's own wall-clock duration in ms.
    pub latency_ms: u32,
    /// Whether this attempt actually reached the upstream.
    ///
    /// False for an attempt the target's own rate-limit layers refused
    /// before dispatch, and equally for one the bridge rejected while still
    /// assembling the request — an unusable `api_key`, a missing
    /// `model_name`/`api_base`, a body that would not serialize (see
    /// [`BridgeError::reached_upstream`] and `attempt_reached_upstream`,
    /// which decide this per error variant). Neither produced an upstream
    /// response, so both stay out of the `aisix_deployment_*_responses_total`
    /// families an operator reads as upstream health; counting them there
    /// reports our own misconfiguration as provider degradation. Such an
    /// attempt is still real everywhere else — the per-attempt usage event,
    /// and the initial/retry/fallback classification the next attempt is
    /// measured against.
    pub dispatched: bool,
    /// The upstream's error names something wrong with the request, so it
    /// says nothing about the target ([`is_request_error`]).
    pub request_error: bool,
}

/// Per-attempt telemetry accumulated while serving one request. Direct
/// (non-routing) models record a single attempt with `target_model`
/// empty; routing groups record one entry per try.
#[derive(Clone, Default)]
pub(crate) struct RoutingTelemetry {
    pub attempts: Vec<AttemptRecord>,
    /// Display name of the most recently attempted target — drives the
    /// initial/retry/fallback classification in [`Self::begin_attempt`].
    last_target: Option<String>,
    /// What the CALLER asked for — the Model-Group name for a routed
    /// request. Labels the fallback counters, which answer "how often did
    /// THIS group have to fall back", so the group is the useful key and
    /// the target it moved to is the second label.
    requested_model: String,
    /// The request's trace bundle (AISIX-Cloud#1279). [`Self::begin_attempt`]
    /// and [`Self::record`] stamp each attempt's span start/end into it —
    /// the same chokepoints the per-attempt metrics use, so a dispatch
    /// path cannot record an attempt without its span boundaries.
    trace: Option<std::sync::Arc<aisix_obs::RequestTraceBundle>>,
    /// See [`Self::for_token_count`].
    token_count: bool,
}

/// The target of an attempt about to be dispatched, as
/// [`RoutingTelemetry::begin_attempt`] needs to describe it.
#[derive(Clone, Copy)]
pub(crate) struct AttemptTarget<'a> {
    /// The target Model's configured name. Drives the
    /// initial/retry/fallback classification, so it is the real name even
    /// for a direct model — unlike `target_model` below.
    pub display_name: &'a str,
    /// What [`AttemptRecord::target_model`] will carry: the routing target
    /// display name, or empty for a direct model, where `model_id` already
    /// identifies the single model.
    pub target_model: &'a str,
    /// What [`AttemptRecord::target_model_id`] will carry.
    pub model_id: &'a str,
}

impl RoutingTelemetry {
    /// Start a request's telemetry knowing what the caller asked for.
    /// Use in place of `default()` on the dispatch loops so the fallback
    /// counters have a group to file under.
    pub fn for_request(requested_model: &str) -> Self {
        Self {
            requested_model: requested_model.to_string(),
            ..Self::default()
        }
    }

    /// Telemetry of a token-counting request. Its attempts leave the
    /// `least_latency` ranking alone: an upstream without a counting endpoint
    /// answers 404 there and still serves completions.
    pub fn for_token_count(requested_model: &str) -> Self {
        Self {
            token_count: true,
            ..Self::for_request(requested_model)
        }
    }

    /// Attach the request's trace bundle so attempt boundaries land on it.
    pub fn with_trace(
        mut self,
        trace: Option<std::sync::Arc<aisix_obs::RequestTraceBundle>>,
    ) -> Self {
        self.trace = trace;
        self
    }

    /// Record one resolved attempt: emit its per-attempt metrics, then
    /// keep the record for the per-attempt usage events.
    ///
    /// THE chokepoint for everything counted per attempt. Handlers call
    /// this instead of pushing onto `attempts` directly, so a new dispatch
    /// path cannot land recording usage events but no metrics — which is
    /// exactly how `aisix_deployment_*` and `aisix_routing_*_fallbacks_total`
    /// shipped as never-emitted series (AISIX-Cloud#1299): the emit
    /// functions existed on `Metrics` from the start and simply had no
    /// caller.
    pub fn record(&mut self, state: &crate::state::ProxyState, rec: AttemptRecord) {
        // An output guardrail's refusal of the answer (`content_filter`, or a
        // success with no class of its own) says nothing against the upstream
        // that gave it.
        let upstream_ok = if rec.error_class == GUARDRAIL_BLOCK_CLASS {
            rec.dispatched
        } else {
            rec.success && rec.error_class.is_empty()
        };
        if rec.dispatched {
            let status = if upstream_ok { 200 } else { rec.status };
            Self::record_deployment(state, &rec.target_model_id, status);
        }
        // A failure inside an answer that was served counts through
        // `StreamFailure::count_against`.
        if !self.token_count
            && !rec.success
            && !rec.request_error
            && is_target_failure(&rec.error_class, rec.status)
        {
            state
                .runtime_status
                .record_target_failure(&rec.target_model_id, rec.latency_ms);
        }
        if rec.kind == "fallback" {
            state.metrics.record_routing_fallback(
                upstream_ok,
                &self.requested_model,
                &rec.target_model,
            );
        }
        // The attempt settled — stamp its span end (AISIX-Cloud#1279). For
        // a streaming winner this is commit time; the terminal emission
        // extends it to the measured stream end.
        if let Some(trace) = &self.trace {
            trace.end_attempt(rec.index, rec.dispatched);
        }
        // …and hand the settled record to the attribution cell, so a cancel
        // arriving later still emits the attempts that already failed
        // (AISIX-Cloud#1571). The handler's own `emit_failed_attempts` runs
        // only when the handler runs; exactly one of the two ever fires.
        crate::attribution::note_attempt_settled(&rec);
        self.attempts.push(rec);
    }

    pub fn record_admission_refusal(
        &mut self,
        state: &crate::state::ProxyState,
        (index, kind): (u32, &'static str),
        target: AttemptTarget<'_>,
        provider_key_id: &str,
        error: &ProxyError,
    ) {
        let (error_class, error_message) = attempt_error_from_proxy(error);
        let provider_key_id = match error {
            ProxyError::BudgetExceeded(_) | ProxyError::BudgetUnverified => String::new(),
            _ => provider_key_id.to_owned(),
        };
        self.record(
            state,
            AttemptRecord {
                index,
                kind,
                target_model: target.target_model.to_owned(),
                target_model_id: target.model_id.to_owned(),
                provider_key_id,
                status: error.status().as_u16(),
                success: false,
                error_class,
                error_message,
                latency_ms: 0,
                dispatched: false,
                request_error: false,
            },
        );
    }

    /// The `aisix_deployment_*` half of [`Self::record`], for the surfaces
    /// that call one direct model outside a routing loop and so keep no
    /// attempt list (`/v1/realtime`, the jobs routes, the video follow-up
    /// routes). Call it once per upstream call that was dispatched, with the
    /// status the upstream answered or the error's status.
    pub fn record_deployment(state: &crate::state::ProxyState, model_id: &str, status: u16) {
        state
            .runtime_status
            .record_deployment_attempt(model_id, RequestOutcome::from_status(status));
    }

    /// Classify the next attempt against `target.display_name` and advance
    /// the last-target tracker. Returns `(index, kind)` to stamp onto the
    /// `AttemptRecord` the caller pushes once the attempt resolves. Call
    /// once per attempt, before dispatch.
    ///
    /// Takes the whole target rather than just its name because this is
    /// also where the attempt is published to the request's attribution
    /// cell (AISIX-Cloud#1571): a caller that hangs up mid-attempt is
    /// served entirely from `Drop`, and the guard can only name the target
    /// it was waiting on if the target was recorded BEFORE the dispatch it
    /// may never come back from.
    pub fn begin_attempt(
        &mut self,
        runtime_status: &crate::ModelRuntimeStatusTracker,
        target: AttemptTarget<'_>,
    ) -> (u32, &'static str) {
        if !self.token_count {
            runtime_status.claim_retry(target.model_id);
        }
        let index = self.attempts.len() as u32;
        let kind = if self.attempts.is_empty() {
            "initial"
        } else if self.last_target.as_deref() != Some(target.display_name) {
            "fallback"
        } else {
            "retry"
        };
        self.last_target = Some(target.display_name.to_string());
        // Mint the attempt's span id and stamp its start at the real
        // dispatch boundary (AISIX-Cloud#1279).
        if let Some(trace) = &self.trace {
            trace.start_attempt(index);
        }
        crate::attribution::note_attempt_started(crate::attribution::InFlightAttempt {
            index,
            kind,
            target_model: target.target_model.to_string(),
            model_id: target.model_id.to_string(),
        });
        (index, kind)
    }

    pub fn attempt_count(&self) -> u32 {
        self.attempts.len() as u32
    }

    /// Number of attempts that moved to a different target than the
    /// previous one. Drives the access log's `routing_fallback_count`.
    pub fn fallback_count(&self) -> u32 {
        self.attempts
            .iter()
            .filter(|a| a.kind == "fallback")
            .count() as u32
    }

    /// The winning (successful) attempt, if any. None for all-failed and
    /// pre-dispatch-error requests.
    pub fn winner(&self) -> Option<&AttemptRecord> {
        self.attempts.iter().rfind(|a| a.success)
    }

    /// The routing summary every family's access-log line carries (#655):
    /// the winning routing target, and the attempt and fallback counts,
    /// each absent when empty or zero.
    pub fn access_log_summary(&self) -> AccessLogRouting<'_> {
        AccessLogRouting {
            served_by_model: self
                .winner()
                .map(|w| w.target_model.as_str())
                .filter(|s| !s.is_empty()),
            attempt_count: Some(self.attempt_count()).filter(|&n| n > 0),
            fallback_count: Some(self.fallback_count()).filter(|&n| n > 0),
        }
    }
}

/// See [`RoutingTelemetry::access_log_summary`].
#[derive(Clone, Copy, Default)]
pub(crate) struct AccessLogRouting<'a> {
    pub served_by_model: Option<&'a str>,
    pub attempt_count: Option<u32>,
    pub fallback_count: Option<u32>,
}

/// Winning-attempt / failed-attempt classification stamped onto an
/// emitted `UsageEvent` (#655). Used by the `/v1/messages` and
/// `/v1/responses` emit helpers, which (unlike chat's `UsageExtras`)
/// carry the attempt fields as a small standalone bundle.
#[derive(Default, Clone)]
pub(crate) struct AttemptInfo {
    pub index: u32,
    /// `"initial"` / `"retry"` / `"fallback"`. Empty → wire default
    /// `"initial"`.
    pub kind: String,
    /// Routing target display name; empty for direct models.
    pub model: String,
    /// Bounded error class for a failed attempt; empty on success.
    pub error_class: String,
    /// Short error message for a failed attempt; empty on success.
    pub error_message: String,
}

impl AttemptInfo {
    pub fn from_record(rec: &AttemptRecord) -> Self {
        Self {
            index: rec.index,
            kind: rec.kind.to_string(),
            model: rec.target_model.clone(),
            error_class: rec.error_class.clone(),
            error_message: rec.error_message.clone(),
        }
    }
}

/// The failure class a request's records carry: the access log's and the
/// usage event's `error_class`, on every path —
/// non-streamed, streamed, per attempt, and terminal.
///
/// Both read it from here so the two cannot drift into two vocabularies
/// again. An upstream failure reports its [`routing_error_class`], a
/// semantic router's failed decision `semantic_decision_failed`, and every
/// other failure its [`ProxyError::kind`].
///
/// NOT the client-facing envelope's `error.type`, which stays
/// [`ProxyError::kind`]: that one is public API, and for a bridge error it
/// keeps its own spelling (`upstream_error`, `transport_error`, …).
pub(crate) fn error_class(err: &ProxyError) -> &'static str {
    match err {
        ProxyError::Bridge(be) => routing_error_class(be),
        // Its `error.type` is the generic `api_error`, which would hide
        // the failure among every other gateway-side fault.
        ProxyError::SemanticDecisionFailed { .. } => "semantic_decision_failed",
        // Same reason: a missing deployment secret, not a generic fault.
        ProxyError::IdSigningKeyUnavailable => "id_signing_key_unavailable",
        other => other.kind(),
    }
}

/// Bounded, low-sensitivity error class of an upstream failure — see
/// [`error_class`], which every record of a failed request goes through.
pub(crate) fn routing_error_class(err: &BridgeError) -> &'static str {
    match err {
        BridgeError::Timeout { .. } => "timeout",
        BridgeError::Headroom { .. } => "headroom_error",
        BridgeError::RedriveRateLimited { .. } => "rate_limit_exceeded",
        BridgeError::UpstreamStatus { .. }
        | BridgeError::TokenExchangeStatus {
            status: 429 | 500..=599,
            ..
        } => "upstream_status",
        BridgeError::UpstreamDecode(_)
        | BridgeError::UpstreamDecodeWithPublicMessage(_)
        | BridgeError::UpstreamBodyUnread { .. }
        | BridgeError::TokenExchangeDecode(_) => "upstream_decode",
        BridgeError::UpstreamInBand { .. } => "upstream_in_band",
        // Deliberately the same class `Config` reports: this variant was
        // spelled as a `Config` until #1093, and giving it a class of its
        // own would retire one series and create another for a failure that
        // did not change.
        BridgeError::Config(_)
        | BridgeError::UnsupportedCapability(_)
        | BridgeError::TokenExchangeStatus { .. } => "config",
        BridgeError::InvalidUpstreamConfig(_) | BridgeError::InvalidUpstreamEndpoint { .. } => {
            "invalid_config"
        }
        // A refusal of the caller's request, not of the target's
        // configuration: the class the gateway's own refusals of a request
        // (`ProxyError::InvalidRequest` / `RequestTooLarge`) record, and the
        // `error.type` the caller is sent, so one refusal reads the same
        // whichever layer raised it.
        BridgeError::InvalidRequest(_)
        | BridgeError::InvalidRequestWithDiagnostic { .. }
        | BridgeError::RequestTooLarge { .. } => "invalid_request_error",
        BridgeError::InvalidUpstreamCredentials(_) => "invalid_credentials",
        BridgeError::Transport(_) | BridgeError::TransportWithDiagnostic { .. } => "transport",
        BridgeError::StreamAborted => "stream_aborted",
    }
}

/// Whether an attempt's [`routing_error_class`] and status say the target
/// itself failed, rather than the caller's request or a limit of the
/// gateway's own.
fn is_target_failure(error_class: &str, status: u16) -> bool {
    match error_class {
        "timeout" | "transport" | "stream_aborted" | "invalid_config" | "invalid_credentials" => {
            true
        }
        "upstream_status" | "upstream_in_band" => {
            matches!(status, 401 | 403 | 404 | 408 | 429 | 500..)
        }
        // 501 is a capability the target's adapter lacks.
        "config" => status == 500,
        _ => false,
    }
}

/// Upper bound on the per-attempt `error_message` telemetry field.
///
/// Sized as a backstop, not as the real limit: an `UpstreamStatus`
/// message is already bounded to [`aisix_gateway::MAX_UPSTREAM_ERROR_MESSAGE_BYTES`]
/// (1 KiB) by the bridge, so a cap above that byte budget leaves the
/// bridge's bound as the only one that ever fires and the operator sees
/// the whole message the bridge kept. A tighter cap silently clipped it
/// a second time (AISIX-Cloud#1065).
const MAX_ATTEMPT_ERROR_MESSAGE_CHARS: usize = 2048;

/// Control-char-stripped, capped rendering of an error's `Display`.
///
/// Anything that a log reader would treat as a line break is dropped, so a
/// multi-line upstream body can't split the one-line-per-record shape of
/// the telemetry field and the access log. U+2028/U+2029 are listed
/// explicitly: they are `Zl`/`Zp`, not `Cc`, so `is_control()` lets them
/// through even though plenty of viewers break lines on them.
pub(crate) fn sanitize_error_message(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_control() && !matches!(c, '\u{2028}' | '\u{2029}'))
        .take(MAX_ATTEMPT_ERROR_MESSAGE_CHARS)
        .collect()
}

/// Control-char-stripped error string for the per-attempt
/// `error_message` telemetry field (#655), capped at
/// [`MAX_ATTEMPT_ERROR_MESSAGE_CHARS`].
pub(crate) fn attempt_error_message(err: &BridgeError) -> String {
    sanitize_error_message(&err.to_string())
}

/// An upstream-side failure that ended a stream after its `200` headers
/// had gone out: a mid-stream upstream, transport, decode or timeout error,
/// an in-band upstream error, or a stream that carried no response.
///
/// The terminal usage event records the status the same error would have
/// produced had it arrived before the headers ([`BridgeError::http_status`]),
/// and the error itself as its `error_class` / `error_message` — not the
/// `200` the client's response line says.
#[derive(Debug, Clone)]
pub(crate) struct StreamFailure {
    pub status: u16,
    pub error_class: &'static str,
    pub error_message: String,
    /// The upstream's error; `None` when the gateway or the caller ended the
    /// stream.
    pub cause: Option<Box<BridgeError>>,
}

impl StreamFailure {
    pub fn from_bridge(err: &BridgeError) -> Self {
        Self {
            status: err.http_status(),
            error_class: routing_error_class(err),
            error_message: attempt_error_message(err),
            cause: Some(Box::new(err.clone())),
        }
    }

    /// Count this failure against the target that answered, as the same error
    /// counts before the response head: it starts a cooldown where the
    /// target's settings say so, and ranks the target last under
    /// `least_latency`. Call it once, when the answer ends. Not counted: an
    /// error that names something wrong with the request. A failure after the
    /// complete answer is never recorded as one ([`crate::answer_finish`]),
    /// so it does not get here.
    pub fn count_against(
        &self,
        state: &crate::state::ProxyState,
        model_id: &str,
        attempt_started: Instant,
    ) {
        let Some(cause) = self
            .cause
            .as_deref()
            .filter(|cause| !names_a_request_error(cause))
        else {
            return;
        };
        // The stream can outlive the configuration it started on.
        let cooldown = state
            .snapshot
            .load()
            .models
            .get_by_id(model_id)
            .and_then(|m| crate::cooldown::decide_cooldown(cause, m.value.cooldown.as_ref()));
        if let Some((ttl, reason)) = cooldown {
            state.runtime_status.mark_cooldown(model_id, ttl, reason);
        }
        if is_target_failure(self.error_class, self.status) {
            state
                .runtime_status
                .record_target_failure(model_id, ms_since(attempt_started));
        }
    }

    /// Record `err` unless an earlier failure already ended the stream: the
    /// first one is the cause, whatever the relay reported after it.
    pub fn record(slot: &mut Option<Self>, err: &BridgeError) {
        if slot.is_none() {
            *slot = Some(Self::from_bridge(err));
        }
    }

    /// Stamp this failure onto an attempt record bound for a usage event.
    pub fn apply_to(&self, attempt: &mut AttemptInfo) {
        attempt.error_class = self.error_class.to_string();
        attempt.error_message = self.error_message.clone();
    }
}

/// Count a stream that broke off while the gateway held it back, as the live
/// relay counts the same break. The error itself is that of any answer read
/// whole that could not be read, which counts against no target.
pub(crate) fn count_held_stream_cut(
    err: &BridgeError,
    state: &crate::state::ProxyState,
    model_id: &str,
    attempt_started: Instant,
) {
    if matches!(err, BridgeError::UpstreamBodyUnread { .. }) {
        StreamFailure::from_bridge(&BridgeError::StreamAborted).count_against(
            state,
            model_id,
            attempt_started,
        );
    }
}

/// Whether an in-band error without a status names, in OpenAI's vocabulary,
/// something wrong with the request, which any target would answer the same
/// way: the Responses API accepts a request first and reports these inside the
/// stream.
/// <https://platform.openai.com/docs/api-reference/responses/object>
pub(crate) fn names_a_request_error(err: &BridgeError) -> bool {
    let BridgeError::UpstreamInBand {
        status: None,
        parsed: Some(view),
        ..
    } = err
    else {
        return false;
    };
    view.kind.as_deref() == Some("invalid_request_error")
        || matches!(
            view.code.as_deref(),
            Some(
                "context_length_exceeded"
                    | "invalid_prompt"
                    | "cyber_policy"
                    | "invalid_image"
                    | "invalid_image_format"
                    | "invalid_base64_image"
                    | "invalid_image_url"
                    | "invalid_image_mode"
                    | "image_too_large"
                    | "image_too_small"
                    | "image_parse_error"
                    | "image_content_policy_violation"
                    | "image_file_too_large"
                    | "image_file_not_found"
                    | "unsupported_image_media_type"
                    | "empty_image_file"
                    | "failed_to_download_image"
            )
        )
}

/// [`names_a_request_error`] for a dispatch loop's error.
pub(crate) fn is_request_error(err: &ProxyError) -> bool {
    matches!(err, ProxyError::Bridge(err) if names_a_request_error(err))
}

/// A guardrail refusal that ended a stream after its `200` head. The
/// stream keeps that status; its terminal usage event names the refusal
/// with the class and text a buffered refusal carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StreamRefusal {
    pub error_message: String,
}

impl StreamRefusal {
    /// The refusal whose error frame carries `guardrail_name` / `unavailable`.
    pub fn new(guardrail_name: Option<&str>, unavailable: Option<&str>) -> Self {
        let err = crate::error::guardrail_block_error("response", guardrail_name, unavailable);
        Self {
            error_message: gateway_error_message(&err),
        }
    }

    /// Stamp this refusal onto an attempt record bound for a usage event.
    pub fn apply_to(&self, attempt: &mut AttemptInfo) {
        attempt.error_class = GUARDRAIL_BLOCK_CLASS.to_string();
        attempt.error_message = self.error_message.clone();
    }
}

/// A stream's completion record, which a guardrail refusal can end.
pub(crate) trait RecordsStreamRefusal {
    fn refusal_slots(&mut self) -> (&mut bool, &mut Option<StreamRefusal>);

    /// Mark the stream refused, with the text of the error frame it ends
    /// on. The first refusal is the one recorded.
    fn record_refusal(&mut self, guardrail_name: Option<&str>, unavailable: Option<&str>) {
        let (blocked, refusal) = self.refusal_slots();
        *blocked = true;
        refusal.get_or_insert_with(|| StreamRefusal::new(guardrail_name, unavailable));
    }
}

/// The class and message a stream's terminal event carries: its refusal's
/// if a guardrail ended it, otherwise its upstream failure's.
pub(crate) fn stream_error_fields(
    refusal: Option<&StreamRefusal>,
    failure: Option<&StreamFailure>,
) -> (String, String) {
    match (refusal, failure) {
        (Some(r), _) => (GUARDRAIL_BLOCK_CLASS.to_string(), r.error_message.clone()),
        (None, Some(f)) => (f.error_class.to_string(), f.error_message.clone()),
        (None, None) => (String::new(), String::new()),
    }
}

/// The usage-event status of a stream no guardrail refused: its upstream
/// failure's status if it had one, `499` if the caller went away first,
/// otherwise `200`. `reached_end` is whether the answer was delivered: a relay
/// sets it at the upstream's end when it holds nothing back, and otherwise
/// only as it hands over the last of what it held, so a caller that leaves
/// during the output checks of a held answer is a `499`. A failure outranks
/// the disconnect: a relay that passes a transport error on aborts the
/// connection, which reads as the caller leaving, and the failure is what
/// ended the stream.
pub(crate) fn stream_status(reached_end: bool, failure: Option<&StreamFailure>) -> u16 {
    match failure {
        Some(f) => f.status,
        None if reached_end => 200,
        None => crate::CLIENT_CLOSED_REQUEST,
    }
}

/// The terminal usage-event status of a streamed relay that runs output
/// guardrails. A refusal (a block verdict or a fail-closed refusal) records
/// `422`, as the same refusal of a non-streamed response does, whatever the
/// client received after the `200` head and whether or not it stayed to the
/// end; otherwise see [`stream_status`].
pub(crate) fn guarded_stream_status(
    guardrail_blocked: bool,
    reached_end: bool,
    failure: Option<&StreamFailure>,
) -> u16 {
    if guardrail_blocked {
        axum::http::StatusCode::UNPROCESSABLE_ENTITY.as_u16()
    } else {
        stream_status(reached_end, failure)
    }
}

/// Failure class and reason for the access log and usage event.
pub(crate) fn access_log_error(err: &ProxyError) -> (&'static str, String) {
    let message = match err {
        ProxyError::AllCandidatesUnavailable {
            cooling_candidates: cooling @ 1..,
            unhealthy_candidates,
            ..
        } => format!(
            "{err}: {cooling} cooling down, {unhealthy_candidates} marked unhealthy by background health checks"
        ),
        ProxyError::AllCandidatesUnavailable {
            unhealthy_candidates,
            ..
        } => format!(
            "{err}: background health checks marked every candidate unhealthy ({unhealthy_candidates} checked)"
        ),
        _ => err.to_string(),
    };
    (error_class(err), sanitize_error_message(&message))
}

/// Bounded error class + short message for a per-attempt record, derived
/// from a `ProxyError`: its [`error_class`] and [`gateway_error_message`].
/// Shared by the `/v1/messages` and `/v1/responses` dispatch loops.
pub(crate) fn attempt_error_from_proxy(err: &ProxyError) -> (String, String) {
    (error_class(err).to_string(), gateway_error_message(err))
}

/// The class of a guardrail refusal ([`ProxyError::ContentFiltered`]), for
/// the paths that answer an output refusal without carrying the error
/// itself to the usage event.
pub(crate) const GUARDRAIL_BLOCK_CLASS: &str = "content_filter";

/// The `error_message` a failure's usage event carries: the access log's
/// text, for every variant. The event travels further than the access log
/// (the control plane's store, OTLP, SLS), and this text can echo what the
/// caller sent or an upstream answered; a guardrail refusal alone is held to
/// policy wording and the guardrail's name (`guardrail_block_message`), so a
/// matched value never gets here through one.
pub(crate) fn gateway_error_message(err: &ProxyError) -> String {
    access_log_error(err).1
}

/// The classes an upstream's own failure reports, from
/// [`routing_error_class`]. Every other class is the gateway's.
const UPSTREAM_ERROR_CLASSES: &[&str] = &[
    "timeout",
    "upstream_status",
    "upstream_decode",
    "upstream_in_band",
    "transport",
    "stream_aborted",
    "tool_error",
];

/// What ended a request whose record names `class` ([`error_class`], or the
/// class a stream's terminal event was given). The one mapping behind every
/// `error_source` label, so a failed request cannot read as the gateway's on
/// one path and the upstream's on another.
pub(crate) fn error_source_of_class(class: &str) -> ErrorSource {
    if class.is_empty() || class == crate::CLIENT_DISCONNECTED_KIND {
        ErrorSource::None
    } else if UPSTREAM_ERROR_CLASSES.contains(&class) {
        ErrorSource::Upstream
    } else {
        ErrorSource::Aisix
    }
}

/// See [`error_source_of_class`].
pub(crate) fn error_source(err: &ProxyError) -> ErrorSource {
    error_source_of_class(error_class(err))
}

/// What ended a request a handler answered with a response rather than an
/// error: a guardrail's refusal of the upstream's answer, or the route's own
/// 501 for a provider lacking the capability (the last attempt, failed and
/// never dispatched), and otherwise nothing.
pub(crate) fn answered_error_source(
    guardrail_blocked: bool,
    routing: &RoutingTelemetry,
) -> ErrorSource {
    if guardrail_blocked || crate::usage_attr::failed_attempts_are_terminal(routing) {
        ErrorSource::Aisix
    } else {
        ErrorSource::None
    }
}

/// What ended a request answered by relaying an upstream's response as sent:
/// the upstream when it answered with a failure, otherwise nothing.
pub(crate) fn relayed_error_source(status: u16) -> ErrorSource {
    if relayed_response_failed(status) {
        ErrorSource::Upstream
    } else {
        ErrorSource::None
    }
}

/// Whether a relayed upstream response is a failure: a redirect is a success
/// on every request family.
pub(crate) fn relayed_response_failed(status: u16) -> bool {
    !(200..400).contains(&status)
}

/// The longest prefix of a relayed error body a route keeps for its failure
/// row whatever the request's exporters are: the cap of `error_message`.
pub(crate) const MAX_RELAYED_ERROR_DETAIL_BYTES: usize = MAX_ATTEMPT_ERROR_MESSAGE_CHARS;

/// The class and message of an upstream's failure a route relays as sent, in
/// the wording `BridgeError::UpstreamStatus` gives every other route. `body`
/// is at most the [`MAX_RELAYED_ERROR_DETAIL_BYTES`] prefix.
pub(crate) fn relayed_failure(status: u16, body: &[u8]) -> (&'static str, String) {
    let err = BridgeError::upstream_status(status, aisix_gateway::upstream_error_message(body));
    (routing_error_class(&err), attempt_error_message(&err))
}

/// Whether a failed attempt used up a request of the limits it was admitted
/// under: it reached the upstream. A redrive refused by a limit did so in an
/// earlier turn.
pub(crate) fn spent_a_request(err: &BridgeError) -> bool {
    err.reached_upstream() || matches!(err, BridgeError::RedriveRateLimited { .. })
}

/// [`spent_a_request`] for a failure the handler already wrapped.
pub(crate) fn spent_a_request_from_proxy(err: &ProxyError) -> bool {
    match err {
        ProxyError::Bridge(err) => spent_a_request(err),
        other => attempt_reached_upstream(other),
    }
}

/// Whether a failed attempt actually reached its upstream — the
/// `AttemptRecord::dispatched` value for the `ProxyError`-typed dispatch
/// loops (`/v1/messages`, `/v1/responses`), mirroring
/// [`BridgeError::reached_upstream`] for the `BridgeError`-typed one.
///
/// `ContentFiltered` is `true` because only the **output** hook can fire
/// inside a dispatch call — the input hook runs once, before the loop — so
/// the provider had already answered when we blocked it. Every remaining
/// variant is a gateway-side decision — auth, ACL, budget, rate limit,
/// unknown model — taken without contacting any provider. Exhaustive so a
/// new variant has to declare its side of the network boundary.
pub(crate) fn attempt_reached_upstream(err: &ProxyError) -> bool {
    match err {
        ProxyError::Bridge(be) => be.reached_upstream(),
        ProxyError::ContentFiltered { .. } => true,
        ProxyError::MissingAuth(_)
        | ProxyError::MissingRouteAuthHeader(_)
        | ProxyError::InvalidApiKey
        | ProxyError::ApiKeyExpired
        | ProxyError::ApiKeyDisabled
        | ProxyError::JwtInvalid
        | ProxyError::JwtExpired
        | ProxyError::JwtClaimsRejected
        | ProxyError::JwtInsufficientScope { .. }
        | ProxyError::JwtIdentityUnmapped
        | ProxyError::JwksUnavailable
        | ProxyError::McpTokenExchange(_)
        | ProxyError::McpUserOAuth { .. }
        | ProxyError::ModelNotFound(_)
        | ProxyError::VideoNotFound(_)
        | ProxyError::JobObjectNotFound(_)
        | ProxyError::PreviousResponseNotFound(_)
        | ProxyError::BatchLineModelForbidden { .. }
        | ProxyError::BatchLineModelIpRestricted { .. }
        | ProxyError::BatchLineUnreadable { .. }
        | ProxyError::BatchLineRefused { .. }
        | ProxyError::JobListForbidden(_)
        | ProxyError::IdSigningKeyUnavailable
        | ProxyError::ModelForbidden(_)
        | ProxyError::ModelIpRestricted(_)
        | ProxyError::RouteIpRestricted(_)
        | ProxyError::RouteForbidden(_)
        | ProxyError::InvalidRequest(_)
        | ProxyError::WebSocketUpgradeRequired { .. }
        | ProxyError::ProviderUnavailable
        | ProxyError::SemanticDecisionFailed { .. }
        | ProxyError::AllCandidatesUnavailable { .. }
        | ProxyError::BudgetExceeded(_)
        | ProxyError::BudgetUnverified
        | ProxyError::RequestTooLarge { .. }
        | ProxyError::RequestBodyStalled { .. }
        | ProxyError::ConnectionLimitReached
        | ProxyError::RateLimit(_)
        | ProxyError::PolicyRateLimit { .. } => false,
    }
}

/// Milliseconds elapsed since `started`; see [`measured_ms`].
pub(crate) fn ms_since(started: Instant) -> u32 {
    measured_ms(started.elapsed())
}

/// A latency in whole milliseconds, for the telemetry fields where 0 means
/// "not measured": a measured duration reads as at least 1, so a
/// sub-millisecond wait (a cache hit's caller latency) is not reported as
/// missing.
/// `Duration::ZERO` is what callers pass for nothing measured (an attempt
/// refused before dispatch), and stays 0. Saturates at `u32::MAX`.
pub(crate) fn measured_ms(elapsed: std::time::Duration) -> u32 {
    if elapsed.is_zero() {
        return 0;
    }
    elapsed.as_millis().clamp(1, u128::from(u32::MAX)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_gateway::{BridgeCapability, UpstreamWire, MAX_UPSTREAM_ERROR_MESSAGE_BYTES};

    /// 0 is the "not measured" sentinel on every latency field, so a
    /// measured wait under a millisecond must not collapse into it — and
    /// an unmeasured one must not leave it.
    #[test]
    fn a_measured_latency_is_at_least_one_millisecond() {
        use std::time::Duration;
        assert_eq!(measured_ms(Duration::ZERO), 0, "nothing measured");
        assert_eq!(measured_ms(Duration::from_nanos(1)), 1);
        assert_eq!(measured_ms(Duration::from_micros(400)), 1);
        assert_eq!(measured_ms(Duration::from_micros(2_700)), 2);
        assert_eq!(measured_ms(Duration::from_secs(u64::MAX)), u32::MAX);
    }

    /// One sample of every `BridgeError` variant.
    ///
    /// Hand-written, because the enum carries no reflection — but the
    /// classification below is an EXHAUSTIVE match, so a variant added to
    /// `BridgeError` stops this file compiling until someone decides which
    /// side of the network boundary it sits on and which telemetry class it
    /// reports. That is the decision this test exists to force. It does not
    /// force the sample to be added here as well; the compile error is what
    /// brings a reader to this function.
    fn bridge_error_samples() -> Vec<BridgeError> {
        vec![
            BridgeError::Timeout {
                elapsed_ms: 7167,
                cause: String::new(),
            },
            BridgeError::upstream_status(502, "bad gateway"),
            BridgeError::UpstreamDecode("unparseable body".into()),
            BridgeError::UpstreamDecodeWithPublicMessage("missing response field".into()),
            BridgeError::UpstreamBodyUnread {
                status: None,
                decode_error: "error decoding response body".into(),
                reason: "upstream closed the response body early".into(),
            },
            BridgeError::Headroom {
                phase: "compression",
                diagnostic: "Headroom call timed out".into(),
            },
            BridgeError::Headroom {
                phase: "response relay",
                diagnostic: "Headroom retrieval did not finish".into(),
            },
            BridgeError::RedriveRateLimited {
                message: "request limit exceeded for selected model".into(),
                dimension: "rpm",
                limit: 1,
                remaining: 0,
                reset_secs: 10,
                policy: None,
            },
            BridgeError::TokenExchangeDecode("unparseable token".into()),
            BridgeError::TokenExchangeStatus {
                status: 503,
                retry_after: None,
                diagnostic: "token issuer unavailable".into(),
            },
            BridgeError::TokenExchangeStatus {
                status: 401,
                retry_after: None,
                diagnostic: "token issuer refused the credentials".into(),
            },
            BridgeError::UpstreamInBand {
                status: Some(500),
                message: "overloaded".into(),
                parsed: None,
                wire: UpstreamWire::Unknown,
            },
            BridgeError::Transport("connection refused".into()),
            BridgeError::TransportWithDiagnostic {
                message: "TLS certificate verification failed",
                diagnostic: "diagnostic marker".into(),
            },
            BridgeError::StreamAborted,
            BridgeError::Config("serialize request body: eof".into()),
            BridgeError::UnsupportedCapability(BridgeCapability::Embeddings),
            BridgeError::InvalidUpstreamConfig("model.model_name missing".into()),
            BridgeError::InvalidUpstreamEndpoint {
                message: "invalid endpoint".into(),
                diagnostic: "invalid endpoint: diagnostic marker".into(),
            },
            BridgeError::InvalidRequest("`functions` is not supported for this model".into()),
            BridgeError::InvalidRequestWithDiagnostic {
                message: "media fetch failed".into(),
                diagnostic: "media fetch failed: diagnostic marker".into(),
            },
            BridgeError::RequestTooLarge {
                limit_bytes: 1024,
                inbound_bytes: 1000,
                downloaded_bytes: 100,
            },
            BridgeError::InvalidUpstreamCredentials("provider_key.api_key is empty".into()),
        ]
    }

    /// One vocabulary for a failure's records: the access log's and the
    /// usage event's `error_class` both name an upstream failure by
    /// its routing class, while the client's envelope keeps its own public
    /// `error.type`. The two used to differ for the same failure — the
    /// non-streamed line said `upstream_error` where the row said
    /// `upstream_status`.
    #[test]
    fn every_record_of_a_failure_names_it_with_one_class() {
        let expected = [
            ("timeout", "timeout"),
            ("upstream_status", "upstream_error"),
            ("upstream_decode", "upstream_decode_error"),
            ("upstream_decode", "upstream_decode_error"),
            ("upstream_decode", "upstream_decode_error"),
            ("headroom_error", "headroom_error"),
            ("headroom_error", "headroom_error"),
            ("rate_limit_exceeded", "rate_limit_exceeded"),
            ("upstream_decode", "upstream_decode_error"),
            ("upstream_status", "upstream_error"),
            ("config", "config_error"),
            ("upstream_in_band", "upstream_in_band_error"),
            ("transport", "transport_error"),
            ("transport", "transport_error"),
            ("stream_aborted", "stream_aborted"),
            ("config", "config_error"),
            ("config", "config_error"),
            ("invalid_config", "invalid_request_error"),
            ("invalid_config", "invalid_request_error"),
            ("invalid_request_error", "invalid_request_error"),
            ("invalid_request_error", "invalid_request_error"),
            ("invalid_request_error", "invalid_request_error"),
            ("invalid_credentials", "authentication_error"),
        ];
        let samples = bridge_error_samples();
        assert_eq!(samples.len(), expected.len());
        for (be, (class, envelope)) in samples.into_iter().zip(expected) {
            let routing = routing_error_class(&be);
            let err = ProxyError::Bridge(be);
            assert_eq!(error_class(&err), class, "{err:?}");
            assert_eq!(routing, class, "the attempt record: {err:?}");
            assert_eq!(access_log_error(&err).0, class, "the access log: {err:?}");
            assert_eq!(attempt_error_from_proxy(&err).0, class, "{err:?}");
            assert_eq!(
                err.kind(),
                envelope,
                "the client envelope is public API: {err:?}"
            );
        }
        // A failure only one vocabulary ever named keeps its name.
        let not_found = ProxyError::ModelNotFound("m".into());
        assert_eq!(error_class(&not_found), "model_not_found");
        assert_eq!(access_log_error(&not_found).0, "model_not_found");
    }

    /// The `aisix_deployment_*` families read as upstream health, so an
    /// error raised while the request was still being assembled has to stay
    /// out of them — and `error_class` is a telemetry label, so a variant
    /// silently minting a new series retires the one dashboards read.
    #[test]
    fn every_bridge_error_declares_its_side_of_the_network_and_its_class() {
        for err in bridge_error_samples() {
            let (reached, class) = match &err {
                // A timeout or a refused connection IS upstream health: we
                // tried to reach the provider and could not. Excluding these
                // would hide the outage the family exists to show.
                BridgeError::Timeout { .. } => (true, "timeout"),
                BridgeError::UpstreamStatus { .. }
                | BridgeError::TokenExchangeStatus {
                    status: 429 | 500..=599,
                    ..
                } => (true, "upstream_status"),
                BridgeError::UpstreamDecode(_)
                | BridgeError::UpstreamDecodeWithPublicMessage(_)
                | BridgeError::UpstreamBodyUnread { .. }
                | BridgeError::TokenExchangeDecode(_) => (true, "upstream_decode"),
                BridgeError::UpstreamInBand { .. } => (true, "upstream_in_band"),
                BridgeError::Headroom { .. } => (false, "headroom_error"),
                BridgeError::RedriveRateLimited { .. } => (false, "rate_limit_exceeded"),
                BridgeError::Transport(_) | BridgeError::TransportWithDiagnostic { .. } => {
                    (true, "transport")
                }
                BridgeError::StreamAborted => (true, "stream_aborted"),
                BridgeError::Config(_) | BridgeError::TokenExchangeStatus { .. } => {
                    (false, "config")
                }
                // Raised by the `Bridge` default impl itself, so no request
                // was ever assembled — and it keeps the class `Config`
                // reports, because until #1093 it WAS a `Config`. A class of
                // its own would retire a series nothing else feeds.
                BridgeError::UnsupportedCapability(_) => (false, "config"),
                BridgeError::InvalidUpstreamConfig(_)
                | BridgeError::InvalidUpstreamEndpoint { .. } => (false, "invalid_config"),
                BridgeError::InvalidRequest(_)
                | BridgeError::InvalidRequestWithDiagnostic { .. } => {
                    (false, "invalid_request_error")
                }
                BridgeError::RequestTooLarge { .. } => (false, "invalid_request_error"),
                BridgeError::InvalidUpstreamCredentials(_) => (false, "invalid_credentials"),
            };
            assert_eq!(
                routing_error_class(&err),
                class,
                "{err} reports the wrong attempt error_class"
            );
            assert_eq!(
                err.reached_upstream(),
                reached,
                "{err} is on the wrong side of the network boundary"
            );
            assert_eq!(attempt_reached_upstream(&ProxyError::Bridge(err)), reached);
        }
    }

    #[test]
    fn only_errors_that_reached_the_provider_count_as_upstream_attempts() {
        // Only the output hook can fire inside a dispatch call, so the
        // provider had already answered — the attempt did reach it.
        assert!(attempt_reached_upstream(&ProxyError::ContentFiltered {
            message: "blocked by response guardrail".into(),
            unavailable: None,
        }));
        // Gateway-side refusals never contacted anyone.
        assert!(!attempt_reached_upstream(&ProxyError::ModelNotFound(
            "nope".into()
        )));
    }

    /// Every failure names itself on its usage event, whoever wrote the text,
    /// and a guardrail refusal stays policy wording and the guardrail's name.
    #[test]
    fn gateway_error_message_carries_every_failures_text() {
        let semantic = ProxyError::SemanticDecisionFailed {
            router: "router-a".into(),
            reason: crate::semantic::DecisionFailure::ClassifierTimeout,
        };
        assert_eq!(
            gateway_error_message(&semantic),
            "semantic router 'router-a' could not pick a route (classifier_timeout)"
        );
        assert_eq!(
            gateway_error_message(&ProxyError::ModelNotFound("ghost".into())),
            "model \"ghost\" not found"
        );
        for (quoting, text) in [
            (
                ProxyError::InvalidRequest("invalid type: string \"my prompt\"".into()),
                "my prompt",
            ),
            (ProxyError::VideoNotFound("caller-id".into()), "caller-id"),
            (
                ProxyError::Bridge(BridgeError::upstream_status(502, "upstream said x")),
                "upstream said x",
            ),
        ] {
            assert!(
                gateway_error_message(&quoting).contains(text),
                "{quoting:?}"
            );
            assert_eq!(
                attempt_error_from_proxy(&quoting).1,
                gateway_error_message(&quoting),
                "an attempt row and a terminal row read the same"
            );
        }
        let refusal = crate::error::guardrail_block_error("response", Some("g"), None);
        assert_eq!(error_class(&refusal), GUARDRAIL_BLOCK_CLASS);
        assert_eq!(
            gateway_error_message(&refusal),
            "response blocked by content policy (guardrail 'g')"
        );
    }

    /// One mapping behind every `error_source` label: an upstream failure is
    /// exactly a bridge error that reached the upstream, and no gateway
    /// refusal shares a class with one. A status decides none of it.
    #[test]
    fn error_source_follows_the_failure_and_never_its_status() {
        for err in bridge_error_samples() {
            let expected = if err.reached_upstream() {
                ErrorSource::Upstream
            } else {
                ErrorSource::Aisix
            };
            assert_eq!(error_source(&ProxyError::Bridge(err)), expected);
        }
        let upstream_429 = ProxyError::Bridge(BridgeError::upstream_status(429, "slow down"));
        let budget = ProxyError::BudgetUnverified;
        let refusal = crate::error::guardrail_block_error("response", None, None);
        assert_eq!(error_source(&upstream_429), ErrorSource::Upstream);
        for gateway in [
            budget,
            refusal,
            ProxyError::InvalidApiKey,
            ProxyError::ModelForbidden("m".into()),
            ProxyError::ModelNotFound("m".into()),
            ProxyError::InvalidRequest("bad".into()),
            ProxyError::RequestTooLarge { limit_bytes: 1 },
            ProxyError::ProviderUnavailable,
            ProxyError::JwksUnavailable,
        ] {
            assert_eq!(error_source(&gateway), ErrorSource::Aisix, "{gateway:?}");
        }
        assert_eq!(
            error_source_of_class(crate::CLIENT_DISCONNECTED_KIND),
            ErrorSource::None
        );
        assert_eq!(error_source_of_class(""), ErrorSource::None);
        assert_eq!(error_source_of_class("tool_error"), ErrorSource::Upstream);
        for gateway_own in ["credential_error", "permission_denied", "tool_not_found"] {
            assert_eq!(error_source_of_class(gateway_own), ErrorSource::Aisix);
        }
        assert_eq!(
            error_source_of_class("rate_limit_lease_lost"),
            ErrorSource::Aisix
        );
    }

    /// A relayed failure reads like any route's upstream failure, in the three
    /// forms an upstream's answer can take.
    #[test]
    fn a_relayed_failure_reports_what_the_upstream_said() {
        assert_eq!(
            relayed_failure(500, br#"{"error":{"message":"boom"}}"#),
            ("upstream_status", "upstream returned HTTP 500: boom".into())
        );
        assert_eq!(
            relayed_failure(503, b"plain text").1,
            "upstream returned HTTP 503: plain text"
        );
        assert_eq!(
            relayed_failure(404, b"").1,
            "upstream returned HTTP 404 with no error detail in the response"
        );
        assert!(!relayed_response_failed(204));
        assert!(!relayed_response_failed(302));
        assert!(relayed_response_failed(499));
    }

    /// AISIX-Cloud#1093: the access log is the one line an operator gets
    /// per request, so EVERY failure has to name itself there.
    #[test]
    fn access_log_error_names_every_variant_not_just_bridge_ones() {
        // The cause added for #1093 has to survive into the access log —
        // it is what separates "the upstream is slow" from "we never
        // reached it", which render identically without it.
        let (kind, msg) = access_log_error(&ProxyError::Bridge(BridgeError::Timeout {
            elapsed_ms: 7167,
            cause: "tcp connect error: Connection timed out (os error 110)".into(),
        }));
        assert_eq!(kind, "timeout");
        assert_eq!(
            msg,
            "upstream request timed out after 7167ms: \
             tcp connect error: Connection timed out (os error 110)"
        );

        let not_found = ProxyError::ModelNotFound("ghost".into());
        let (kind, msg) = access_log_error(&not_found);
        assert_eq!(kind, "model_not_found");
        assert!(msg.contains("ghost"), "{msg}");
    }

    /// Control chars would break the one-line-per-request shape that makes
    /// the access log greppable.
    #[test]
    fn access_log_error_strips_control_chars_and_caps_length() {
        // U+2028/U+2029 are Zl/Zp rather than Cc, so `is_control()` alone
        // would forward them and a log viewer would break the record.
        let (_, msg) = access_log_error(&ProxyError::InvalidRequest(
            "bad\nrequest\tbody\u{2028}split\u{2029}again\r\n".into(),
        ));
        assert!(
            !msg.contains(['\n', '\r', '\t', '\u{2028}', '\u{2029}']),
            "{msg:?}"
        );
        assert!(msg.ends_with("badrequestbodysplitagain"), "{msg}");

        let long = ProxyError::InvalidRequest("x".repeat(MAX_ATTEMPT_ERROR_MESSAGE_CHARS * 2));
        let (_, msg) = access_log_error(&long);
        assert_eq!(msg.chars().count(), MAX_ATTEMPT_ERROR_MESSAGE_CHARS);
    }

    fn upstream_status(message: &str) -> BridgeError {
        BridgeError::UpstreamStatus {
            status: 400,
            message: message.to_string(),
            parsed: None,
            wire: UpstreamWire::OpenAI,
            retry_after: None,
            diagnostic: None,
        }
    }

    /// AISIX-Cloud#1065: an upstream error long enough to matter must
    /// survive into telemetry whole. A content-filter refusal — the
    /// shape that provoked the issue — runs past 256 chars, and the old
    /// cap clipped its tail, which is exactly where the actionable part
    /// (the link explaining the policy) sits. Hence a fixture that is
    /// prose ending in a URL, not a run of filler: what has to survive
    /// is the END of a realistically long message.
    #[test]
    fn long_upstream_message_is_not_clipped() {
        let upstream = "The response was filtered because the prompt triggered \
             the provider's content management policy. Please modify your prompt \
             and retry. To learn more about the content filtering policies that \
             apply here, read the documentation at \
             https://upstream.example/docs/content-filtering";
        assert!(
            upstream.len() > 256,
            "fixture must exceed the old cap to be a regression test"
        );

        let got = attempt_error_message(&upstream_status(upstream));

        assert!(
            got.ends_with("https://upstream.example/docs/content-filtering"),
            "message tail was clipped: {got}"
        );
        assert!(got.contains(upstream), "message body was altered: {got}");
    }

    /// The cap sits above the bridge's own byte bound, so anything the
    /// bridge already truncated passes through untouched — the bridge
    /// stays the single limit that fires.
    #[test]
    fn cap_clears_the_bridge_message_bound() {
        let bridge_capped = "x".repeat(MAX_UPSTREAM_ERROR_MESSAGE_BYTES);
        let got = attempt_error_message(&upstream_status(&bridge_capped));
        assert!(
            got.contains(&bridge_capped),
            "a bridge-bounded message must reach telemetry whole"
        );
    }

    /// The cap is still a backstop: a bridge variant carrying an
    /// unbounded string (`Config`, here) can't write unbounded telemetry.
    #[test]
    fn pathological_message_still_hits_the_backstop() {
        let got = attempt_error_message(&BridgeError::Config("y".repeat(9000)));
        assert_eq!(got.chars().count(), MAX_ATTEMPT_ERROR_MESSAGE_CHARS);
    }

    /// Control characters stay stripped — a multi-line upstream body
    /// must not break the single-string telemetry field.
    #[test]
    fn control_chars_are_stripped() {
        let got = attempt_error_message(&upstream_status("line one\nline\ttwo"));
        assert!(got.ends_with("line onelinetwo"), "got: {got}");
    }

    /// An upstream failure outranks a lost caller: a relay that passes a
    /// transport error on aborts the connection, which is indistinguishable
    /// from the caller leaving. Without one, a stream that did not reach its
    /// end is the caller's `499`.
    #[test]
    fn stream_status_prefers_the_upstream_failure_to_the_disconnect() {
        let failure = StreamFailure::from_bridge(&BridgeError::Timeout {
            elapsed_ms: 10,
            cause: String::new(),
        });
        assert_eq!(stream_status(false, Some(&failure)), 504);
        assert_eq!(stream_status(true, Some(&failure)), 504);
        assert_eq!(stream_status(false, None), crate::CLIENT_CLOSED_REQUEST);
        assert_eq!(stream_status(true, None), 200);
        assert_eq!(failure.error_class, "timeout");
    }

    /// The first failure is the cause; what the relay reports after it does
    /// not replace it.
    #[test]
    fn the_first_stream_failure_is_kept() {
        let mut slot = None;
        StreamFailure::record(&mut slot, &upstream_status("first"));
        StreamFailure::record(&mut slot, &BridgeError::Transport("second".into()));
        let kept = slot.unwrap();
        assert_eq!(kept.error_class, "upstream_status");
        assert!(kept.error_message.contains("first"), "{kept:?}");
    }
}
