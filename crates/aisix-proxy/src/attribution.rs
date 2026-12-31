//! What the request has committed to upstream, for the terminal emitters
//! that cannot see it.
//!
//! Two of them run without the values the rest of the request already
//! resolved:
//!
//! - the client-cancel guard in `record_request_telemetry` is armed in
//!   middleware — before auth, body parsing and model resolution — and
//!   fires from `Drop` once the handler future has been dropped, so it
//!   could only ever label `endpoint` (AISIX-Cloud#1317);
//! - every handler's failure branch holds a `ProxyError`, which carries
//!   no upstream identity. A request that reached a real provider and
//!   came back 502 therefore reported `provider="unknown"` on the same
//!   series its successes report the real provider, which puts successes
//!   and failures of one ProviderKey in different time series and makes
//!   a per-provider failure rate meaningless (AISIX-Cloud#1325).
//!
//! Both read the cell the telemetry middleware installs for the request.
//! Writes ride the two resolution chokepoints every endpoint already goes
//! through — [`crate::model_resolve::resolve_model`] for the model the
//! caller addressed and [`crate::dispatch::resolve_provider_key`] for the
//! target about to be dispatched to — so a new endpoint is attributed
//! without opting in, and a retry / fallback loop leaves the LAST target
//! it selected behind, which is the attempt the client's error came from.
//!
//! It is a task-local rather than a threaded parameter because the cancel
//! guard reads it from outside the handler entirely. A write with no
//! scope installed (background health checks, unit tests) is dropped.
//!
//! [`CancelContext`] is the same idea carried one step further. The cancel
//! guard does not only LABEL a cancelled request any more — it emits the
//! request's usage events, because the handler code that would have done so
//! is continuation code that a dropped future never runs (AISIX-Cloud#1571).
//! That needs more than labels: the caller's identity, the attempt that was
//! in flight, and the attempts that already failed. All of it is written at
//! chokepoints the handlers already pass through — the [`ClientContext`]
//! extractor, [`crate::model_resolve::resolve_model`], and
//! [`crate::attempt::RoutingTelemetry`] — so no endpoint has to opt in and
//! none of them can drift out.
//!
//! The cell carries one more thing for the same reason: a streamed
//! response's access-log LINE ([`PendingAccessLog`]). Its handler returns
//! when the head goes out, minutes before the request ends, so the line is
//! parked here and completed by whichever terminal emitter ends the request.
//!
//! And every request's line, streamed or not, is WRITTEN from here: the
//! telemetry middleware counts the request and response body bytes where
//! they cross its outermost layer, and those counts are only final once
//! the response body is finished with. So [`emit_access_log`] holds the
//! completed line on the cell, and the middleware's guard writes it with
//! both sizes when it finishes the request ([`RequestAttribution::finish`]).
//!
//! It is kept BESIDE [`Resolved`] rather than inside it because every
//! failed request reads `Resolved` back by value for its metric labels
//! ([`current`]); folding a `Vec<AttemptRecord>` and a `ClientContext` into
//! that clone would put the cancel path's cost on every error path.

use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use aisix_core::Model;

use crate::attempt::AttemptRecord;
use crate::client_ip::ClientContext;

/// What the request resolved, as it resolved it. An empty field means
/// "never got there", which readers render as the `unknown` label value
/// the request families already use for the same condition.
#[derive(Clone, Default)]
pub(crate) struct Resolved {
    /// The model name the CALLER addressed — raw, so it must be bounded
    /// through `usage_attr::metric_model_label` before it becomes a
    /// label (#451). Kept raw here because the bounding needs a snapshot
    /// and only the readers have one.
    pub requested_model: String,
    /// Id of the entry `requested_model` resolved to — for a routing group,
    /// semantic router or ensemble the group's own id, never a target's.
    pub requested_model_id: String,
    /// For a semantic router, the id of the target it selected — a direct
    /// model or a model group. See [`note_route_target`].
    pub route_target_model_id: String,
    /// Vendor id of the last target the request selected.
    pub provider: String,
    /// That target's upstream model id.
    pub upstream_model: String,
    /// That target's ProviderKey id. The readable name is resolved from
    /// it at read time, so the pair is byte-identical to the one the
    /// success path emits.
    pub provider_key_id: String,
    pub upstream_protocol: Option<&'static str>,
    /// Which cache layer answered this request, once one has — `Some`
    /// exactly when the response came out of the cache.
    ///
    /// It sits beside the target fields because it is the same fact from
    /// the other side: nothing was dispatched to BECAUSE the cache
    /// answered. Both exits from a hit need it and only one of them can
    /// see the cache — the output guardrail can still refuse a stored
    /// body, and that request leaves through the handler's error branch,
    /// which holds a `ProxyError` and no cache verdict at all
    /// (AISIX-Cloud#1571).
    pub cache_hit_layer: Option<&'static str>,
    /// The caller asked for a streamed response, on a surface that reads the
    /// request only inside its dispatch.
    pub stream_requested: bool,
}

/// One upstream attempt that has begun and not yet settled.
///
/// The winning-or-failing outcome is what turns this into an
/// [`AttemptRecord`]; until then it is all a cancelled request can say about
/// the target it was waiting on.
#[derive(Clone)]
pub(crate) struct InFlightAttempt {
    /// 0-based attempt index within the request.
    pub index: u32,
    /// `"initial"` / `"retry"` / `"fallback"` — see
    /// [`crate::attempt::RoutingTelemetry::begin_attempt`].
    pub kind: &'static str,
    /// Routing target display name; empty for a direct model, exactly as
    /// [`AttemptRecord::target_model`] spells it.
    pub target_model: String,
    /// UUID of the concrete Model row this attempt dispatched to.
    pub model_id: String,
}

/// The attempt that WON, once it has settled.
///
/// Its own event is written by the handler after the response is processed
/// — so on the cancel path it was never written at all, and unlike a failed
/// attempt there is no row of this request already carrying its index. That
/// is what lets the terminal event name it in full.
#[derive(Clone)]
pub(crate) struct SettledWinner {
    pub index: u32,
    pub kind: &'static str,
    pub target_model: String,
    pub model_id: String,
    pub provider_key_id: String,
    /// The attempt's own measured duration, as recorded. Taken from the
    /// record rather than measured here, so it does not absorb the
    /// post-dispatch work (the output scan, the cache write) the cancel
    /// actually landed in.
    pub latency_ms: u32,
}

/// See [`RouteIdentity::answered_call`].
#[derive(Debug, Clone)]
pub(crate) struct AnsweredCall {
    pub started: Instant,
    /// How long the call took, once its body has been read.
    pub took: Option<Duration>,
}

/// What a route that never names a model reports in place of one.
///
/// `/mcp`, `/a2a/:agent` and the passthrough namespace tunnel to an upstream
/// the caller addressed by route rather than by model, and their own usage
/// events are attributed by those names instead. A cancelled request on one
/// of them has to carry the same ones, or its row is the only one of that
/// family an operator cannot tell apart from any other (AISIX-Cloud#1571).
/// Every field is empty on the model-named families.
#[derive(Clone, Default)]
pub(crate) struct RouteIdentity {
    pub passthrough_route: String,
    /// What the route's `identity_header` carried.
    pub client_identity: String,
    /// The call a passthrough route's upstream answered.
    pub answered_call: Option<AnsweredCall>,
    pub mcp_server: String,
    /// The tool the JSON-RPC body named, once it has been parsed — a cancel
    /// landing before that leaves it empty rather than guessing.
    pub mcp_tool: String,
    pub a2a_agent: String,
    /// The caller's raw JSON-RPC method, unbounded by nature.
    pub a2a_method: String,
    /// The canonical operation that method names, from a fixed set — what a
    /// per-operation figure groups by, and what the completed row carries.
    pub a2a_operation: String,
}

/// What a cancelled request needs to emit its own usage events. See the
/// module docs for why it does not live in [`Resolved`].
#[derive(Default)]
pub(crate) struct CancelContext {
    /// The caller, as the [`ClientContext`] extractor resolved it. `None`
    /// on the routes that resolve their principal themselves — `/mcp` and
    /// `/a2a` never run that extractor — where [`auth`](Self::auth) carries
    /// the identity and [`origin`](Self::origin) where it came from.
    pub client: Option<ClientContext>,
    /// What [`note_client_origin`] noted.
    pub origin: crate::client_ip::ClientOrigin,
    /// The authenticated principal, from the one extractor every
    /// authenticated route passes through. Carries the caller identity and
    /// the anonymous flag for the families that build no [`ClientContext`].
    pub auth: Option<crate::auth::AuthenticatedKey>,
    /// See [`RouteIdentity`].
    pub route: RouteIdentity,
    /// Provider Key confirmed by an upstream call outside the attempt loop.
    pub confirmed_provider_key_id: String,
    /// `UsageEvent::request_headers`, from [`note_client`] or, on `/mcp`
    /// and `/a2a`, from [`note_client_origin`].
    pub request_headers: std::collections::BTreeMap<String, String>,
    /// The surface the request RESOLVED, when the path cannot say.
    ///
    /// The cancel guard otherwise reads the surface off the normalized
    /// endpoint label, which is right for every typed route and wrong for a
    /// passthrough route that is not mounted under `/passthrough/`: a
    /// custom `path_prefix` normalizes to `other`, and a HOST-matched route
    /// keeps whatever path the caller sent — `/v1/chat/completions` on a
    /// forward-proxied upstream normalizes to the CHAT surface. The row
    /// would then be filed as an abandoned chat call with no model.
    pub surface: Option<crate::operation::Surface>,
    /// Set by a route that files no usage row at ANY outcome but shares a
    /// normalized endpoint label with a metering sibling — the A2A agent
    /// card, which normalizes to `/a2a` like the calls do. The guard has
    /// only the label, so the route has to say so itself or a cancelled
    /// discovery fetch is filed as an agent call.
    pub unmetered: bool,
    /// The authenticated `api_key` row's id. Empty on an unauthenticated
    /// path, which the cancel emitter treats as "nothing to attribute".
    pub api_key_id: String,
    /// The Model uuid of the entry the caller addressed — but only when
    /// that entry is itself dispatchable. A routing / ensemble / semantic
    /// entry leaves this empty: its id prices nothing, and writing a group
    /// into `model_id` is the AISIX-Cloud#790 bug in reverse.
    pub entry_model_id: String,
    /// The attempt begun and not yet settled, if the cancel landed inside
    /// one.
    pub in_flight: Option<InFlightAttempt>,
    /// The winning attempt, once it settled. See [`SettledWinner`].
    pub won: Option<SettledWinner>,
    /// The Model uuid of the last target that SETTLED, win or lose.
    ///
    /// Covers the gap `won` does not: a cancel during the retry backoff
    /// between two FAILED attempts. A target had been selected — the
    /// access-log line names it — so the event must too, or a routing
    /// request reports a row naming no target at all, which is the thing
    /// this whole path exists to remove. Only the identity is carried:
    /// repeating that attempt's index would put two rows of one request
    /// under the same `attempt_index`, since the guard emits its event.
    pub last_settled_model_id: String,
    /// Attempts that settled as failures. On the cancel path these never
    /// reach the handler's own `emit_failed_attempts`, so the guard emits
    /// them. A SUCCESSFUL attempt is not kept: its event is built from the
    /// response the handler was still processing, of which the attempt
    /// record holds nothing, so there would be nothing to bill it with —
    /// and skipping it also keeps the happy path allocation-free here.
    pub failed_attempts: Vec<AttemptRecord>,
    /// Whether a usage event has already been emitted for this request, and
    /// whether one of them was the terminal one.
    ///
    /// Two windows write it. On the head phase it is microseconds wide —
    /// between an emission and the middleware advancing the guard past it.
    /// On the body phase it is the whole interlock: the body is dropped
    /// inside this cell's scope ([`sync_scope`]), so a family whose stream
    /// emitter fires there says so here. Either way a second, contradicting
    /// set of rows for one request is worse than the row the cancel path
    /// would have added, so the guard defers to whatever was written.
    pub emitted_any: bool,
    pub emitted_terminal: bool,
    /// One past the highest `attempt_index` this request has emitted, `0`
    /// before its first event. See [`next_attempt_index`].
    pub next_attempt_index: u32,
    /// An ensemble's returned sub-calls, while no exit of the request's own
    /// has settled them. See [`crate::chat::PendingEnsemble`].
    pub ensemble: Option<crate::chat::PendingEnsemble>,
    /// The usage of a call whose upstream answered while its local estimate
    /// is still being counted off the worker. The guard runs it inline, so
    /// the terminal row bills what the handler would have. See
    /// [`crate::token_estimate::run_recorded_on_cancel`].
    pub cancelled_usage: Option<crate::token_estimate::CancelledUsageFn>,
    /// The audit log of each guardrail chain the request resolved. One, but
    /// for the jobs surface, which resolves a second to scan the answer.
    pub guardrail_audits: Vec<Arc<aisix_guardrails::GuardrailAuditLog>>,
    /// The request body as every failure row of this request reports it; only
    /// ever set under a full-content export. See
    /// [`crate::usage_attr::note_failure_request`].
    pub failure_request: Option<aisix_obs::CapturedContent>,
    /// What the caller is being sent for this failure. See
    /// [`crate::usage_attr::note_client_error`].
    pub client_error_body: Option<String>,
}

/// A streamed response's access-log line, parked by its handler until the
/// request has an outcome to report.
///
/// A streaming handler returns the moment the response HEAD exists — before
/// a single frame has been polled, and often minutes before the request
/// ends. Writing the line there is what made a stream the caller abandoned
/// log `200` beside its own `499` usage event, and left every streamed line
/// without the token counts and `provider_request_id` that arrive with the
/// response (AISIX-Cloud#1571).
///
/// So the handler parks here the fields only it can resolve, and the line
/// is completed beside the request's TERMINAL usage event — from
/// [`crate::usage_attr::emit_usage`], the one point every terminal event of
/// every family passes through — then written with the body sizes once the
/// response body is done with, like every other line ([`emit_access_log`]). That is what makes the two agree on
/// `status_code`, `error_class` and `error` by construction rather than by each
/// family remembering to.
///
/// Taking it out of the cell is also the interlock: whichever completion
/// point gets there first emits, and the rest find nothing. A request can
/// therefore never write two lines, however many of its terminal emitters
/// race (see `crate::GuardPhase`).
pub(crate) struct PendingAccessLog {
    method: String,
    /// Bounded route template, never the caller's raw path (#451).
    path: String,
    provider: String,
    /// The model name the CALLER addressed. The dispatched target is read
    /// off [`Resolved`] at emit time instead, exactly as the handler's own
    /// line reads it through [`AccessLogTarget`].
    model: String,
    api_key_id: String,
    request_id: String,
    served_by_model: String,
    routing_attempt_count: Option<u32>,
    routing_fallback_count: Option<u32>,
    /// The request clock, so the line can report how long the whole request
    /// occupied the gateway — which on a stream is not what the caller
    /// waited for (see `AccessLog::duration`).
    started: Instant,
}

impl PendingAccessLog {
    /// What every family can say: who called, where, and when the request
    /// started. `started` is the REQUEST clock, not the attempt's.
    pub(crate) fn new(
        method: &str,
        path: &str,
        request_id: &str,
        api_key_id: &str,
        started: Instant,
    ) -> Self {
        Self {
            method: method.to_string(),
            path: path.to_string(),
            provider: String::new(),
            model: String::new(),
            api_key_id: api_key_id.to_string(),
            request_id: request_id.to_string(),
            served_by_model: String::new(),
            routing_attempt_count: None,
            routing_fallback_count: None,
            started,
        }
    }

    /// The vendor and the model name the CALLER addressed.
    pub(crate) fn with_model(mut self, provider: &str, model: &str) -> Self {
        self.provider = provider.to_string();
        self.model = model.to_string();
        self
    }

    /// The routing summary, for the families that dispatch through a group.
    /// Same shape their own inline line carries: the winner's display name,
    /// and the two counts, each absent when zero.
    pub(crate) fn with_routing(mut self, routing: &crate::attempt::RoutingTelemetry) -> Self {
        let summary = routing.access_log_summary();
        self.served_by_model = summary.served_by_model.unwrap_or_default().to_string();
        self.routing_attempt_count = summary.attempt_count;
        self.routing_fallback_count = summary.fallback_count;
        self
    }

    /// Complete the line, taking its outcome from the terminal usage event,
    /// and hand it to `cell` to be written once the body sizes are known.
    fn emit(self, cell: &RequestAttribution, target: &Resolved, event: &aisix_obs::UsageEvent) {
        let duration = response_elapsed(self.started);
        // What the CALLER waited for, taken VERBATIM off the event: the
        // first token forwarded downstream on a stream that delivered one.
        // Not re-derived, and no sentinel handling — the line and the row
        // are one record of one request, so they must not be able to report
        // two different waits, and a sub-millisecond first frame is a real
        // `0` rather than a missing stamp. It reads `0` exactly where the
        // event says the caller received nothing, which the `499` beside it
        // explains. Deliberately NOT the length of the stream, which
        // `duration` is (AISIX-Cloud#1394).
        let latency = Duration::from_millis(u64::from(event.downstream_latency_ms));
        let tokens = LineTokens::of(event);
        let line = aisix_obs::AccessLog {
            method: &self.method,
            path: &self.path,
            status: event.status_code,
            latency,
            duration,
            provider: (!self.provider.is_empty()).then_some(self.provider.as_str()),
            model: (!self.model.is_empty()).then_some(self.model.as_str()),
            upstream_model: (!target.upstream_model.is_empty())
                .then_some(target.upstream_model.as_str()),
            provider_key_id: (!target.provider_key_id.is_empty())
                .then_some(target.provider_key_id.as_str()),
            api_key_id: (!self.api_key_id.is_empty()).then_some(self.api_key_id.as_str()),
            prompt_tokens: tokens.map(|t| t.prompt),
            completion_tokens: tokens.map(|t| t.completion),
            total_tokens: tokens.map(|t| t.total),
            request_id: &self.request_id,
            provider_request_id: (!event.provider_request_id.is_empty())
                .then_some(event.provider_request_id.as_str()),
            served_by_model: (!self.served_by_model.is_empty())
                .then_some(self.served_by_model.as_str()),
            routing_attempt_count: self.routing_attempt_count,
            routing_fallback_count: self.routing_fallback_count,
            error_kind: (!event.error_class.is_empty()).then_some(event.error_class.as_str()),
            error: (!event.error_message.is_empty()).then_some(event.error_message.as_str()),
            mcp: None,
            // Off the EVENT, not the cell: this emitter writes the line
            // beside the row cp-api stores, and the two must not be able to
            // disagree about the same request. Empty means the surface had
            // no cache decision (`/v1/realtime`, a cancel before the gate).
            cache: (!event.cache_status.is_empty()).then(|| aisix_obs::CacheAccessLog {
                status: event.cache_status.as_str(),
                hit_layer: (!event.cache_hit_layer.is_empty())
                    .then_some(event.cache_hit_layer.as_str()),
            }),
            request_body_bytes: None,
            response_body_bytes: None,
        };
        cell.park_access_log(&line, None);
    }
}

/// The token columns of a request's line, read off its terminal usage
/// event. `None` for a token-less outcome, which keeps the columns off the
/// line entirely rather than logging, say, an abandoned stream as a
/// zero-token success — the same rule the line follows for `error_class`
/// and `provider_request_id`.
#[derive(Clone, Copy)]
struct LineTokens {
    prompt: u64,
    completion: u64,
    total: u64,
}

impl LineTokens {
    fn of(event: &aisix_obs::UsageEvent) -> Option<Self> {
        // The gateway's own completion count, as the chat family's inline
        // line and Prometheus report it — not the record's raw one, which
        // may keep an upstream's separately-counted reasoning apart.
        let completion = event.folded_completion_tokens();
        // Cache-inclusive, the way every emitter in this crate computes a
        // request's total: `prompt_tokens` excludes the cache dimensions on
        // the Anthropic-shaped paths, so summing the two visible columns
        // would put a cached request's line an order of magnitude under the
        // row it was emitted beside. Never the event's own `total_tokens`,
        // which is the upstream's raw figure.
        let total = crate::usage_attr::total_tokens_with_cache(
            event.prompt_tokens,
            completion,
            event.cache_creation_tokens,
            event.cache_read_tokens,
        );
        (total > 0).then(|| Self {
            prompt: u64::from(event.prompt_tokens),
            completion: u64::from(completion),
            total,
        })
    }
}

#[derive(Default)]
struct Cell {
    resource_tags: Option<Arc<crate::usage_attr::ResourceTagSnapshot>>,
    resolved: Resolved,
    /// Overrides recorded by dispatch, keyed by both the target model and key.
    egress_protocols: Vec<(String, String, &'static str)>,
    headroom_usage: Option<aisix_gateway::UsageStats>,
    headroom_prompt: Option<crate::token_estimate::PromptInput>,
    headroom_compression_started: bool,
    headroom_compression_failed: bool,
    cancel: CancelContext,
    /// See [`PendingAccessLog`]. `Some` only between a streaming handler
    /// returning and the request's terminal usage event going out.
    pending_log: Option<PendingAccessLog>,
    /// Parked and completed with `pending_log`; see
    /// [`crate::request_metrics::PendingRequestMetrics`].
    pending_metrics: Option<crate::request_metrics::PendingRequestMetrics>,
    /// See [`note_stream_owns_access_log`].
    stream_owns_log: bool,
    /// See [`RequestAttribution::track`]. `None` on a cell no telemetry
    /// middleware installed — a throwaway [`detached`] one, a unit test —
    /// where a line is written at once because nothing would ever flush it.
    request_span: Option<tracing::Span>,
    /// The response head has been handed to the server.
    head_written: bool,
    /// [`RequestAttribution::finish`] has run: the body sizes are final and
    /// nothing will flush a line parked after this, so it is written at
    /// once.
    finished: bool,
    /// The request's completed access-log line, waiting for the body sizes.
    ready_line: Option<ReadyLine>,
    /// See [`note_e2e_downstream`].
    e2e_labels: Option<(
        Arc<aisix_obs::Metrics>,
        crate::request_metrics::OwnedLatencyLabels,
        Duration,
    )>,
    /// See [`note_terminal_upstream`].
    terminal_upstream: Option<Duration>,
    /// See [`note_e2e_at_body_end`].
    body_end_e2e: Option<(
        Arc<aisix_obs::Metrics>,
        crate::request_metrics::OwnedLatencyLabels,
        Instant,
    )>,
    /// See [`note_semantic_decision`].
    semantic: Option<aisix_obs::SemanticAccessLog>,
    /// See [`note_target_refusal`].
    target_refusal: Option<TargetRefusal>,
    /// See [`hold_latency_probe`].
    latency_probe: Option<Arc<()>>,
    /// See [`note_error_source`].
    noted_error_source: Option<aisix_obs::ErrorSource>,
    /// See [`note_relayed_error_body`].
    relayed_error_body: Option<bytes::Bytes>,
    /// See [`note_terminal_event`]: `(status, error_class, error_message)`
    /// of the terminal event, `None` when it named no failure.
    terminal_error: Option<(u16, String, String)>,
    /// The terminal event's `provider_request_id`; see [`note_terminal_event`].
    terminal_provider_request_id: String,
    /// The terminal event's status and token columns; see
    /// [`note_terminal_event`].
    terminal_tokens: Option<(u16, LineTokens)>,
    /// The `upstream` end-to-end observation has been recorded.
    e2e_upstream_recorded: bool,
    /// See [`UpstreamClock`].
    upstream_clock: UpstreamClock,
    /// See [`note_response_over`].
    response_over: Option<Instant>,
    /// See [`RequestAttribution::capture_stream_output`].
    stream_output: Option<aisix_obs::OutputCollector>,
    /// A `/v1/responses` result's finish reason, read off what the caller
    /// received: the streamed frames (armed by the telemetry middleware)
    /// or a buffered body ([`note_responses_result`]).
    responses_finish: Option<aisix_obs::ResponsesFinishObserver>,
    responses_finish_value: Option<Option<&'static str>>,
    /// See [`note_image_tool_request`].
    requested_image_model: Option<String>,
    /// See [`note_image_tool_usage`].
    image_tool_usage: Vec<crate::hosted_tools::ToolUsage>,
    /// Upstreams were called outside attempt windows (an ensemble's
    /// concurrent members), so neither the wait nor the "latest response"
    /// can be attributed: no overhead is reported, and an attempt without
    /// headers of its own takes none.
    upstream_unmeasured: bool,
    /// An attempt has settled through the routing telemetry, which stores
    /// its headers under its index; from then on the "latest response"
    /// fallback belongs to nobody.
    attempts_settled: bool,
    /// What each settled attempt's upstream response left, by attempt
    /// index, until that attempt's usage event takes it.
    attempt_responses: std::collections::BTreeMap<u32, aisix_gateway::UpstreamResponseCapture>,
}

/// A target or ensemble member the request was refused under that target's
/// own rate limit; see [`note_target_refusal`].
struct TargetRefusal {
    reset_secs: u64,
    scope: String,
    layer: &'static str,
    policy: Option<(String, String)>,
}

/// How long this request has spent waiting on an upstream, measured from
/// monotonic timestamps — the subtrahend of `UsageEvent::gateway_overhead_ms`.
///
/// An attempt's wait opens when it is dispatched and closes when it settles.
/// A WINNING attempt that streams is settled at its response head, before
/// the frame the caller's first token rides in, so its contribution is
/// replaced by the wait to its first streamed frame once that arrives; a
/// buffered winner keeps its whole duration. Nothing between attempts —
/// the retry backoff, guardrail calls, hold-back — is ever inside a window.
#[derive(Default)]
struct UpstreamClock {
    settled: Duration,
    open: Option<Instant>,
    /// The winner's dispatch instant and what its settle added, until the
    /// first streamed frame replaces it.
    winner: Option<(Instant, Duration)>,
    /// When the streamed answer's upstream was read to its end.
    stream_ended: Option<Instant>,
}

impl UpstreamClock {
    fn begin(&mut self, now: Instant) {
        self.settle(now, false);
        self.open = Some(now);
        self.stream_ended = None;
    }

    fn settle(&mut self, now: Instant, success: bool) {
        if let Some(started) = self.open.take() {
            let waited = now.saturating_duration_since(started);
            self.settled += waited;
            if success {
                self.winner = Some((started, waited));
            }
        }
    }

    fn first_frame(&mut self, now: Instant) {
        if let Some(started) = self.open.take() {
            self.settled += now.saturating_duration_since(started);
        } else if let Some((started, added)) = self.winner.take() {
            self.settled =
                self.settled.saturating_sub(added) + now.saturating_duration_since(started);
        }
    }

    fn total(&self, now: Instant) -> Duration {
        self.settled
            + self.open.map_or(Duration::ZERO, |started| {
                now.saturating_duration_since(started)
            })
    }
}

impl Cell {
    /// Complete the request's line from the terminal usage event with what
    /// its writer did not have in hand: the failure, for the families that
    /// hand back an already-rendered response (`/a2a`, `/mcp`) or report a
    /// refusal as a success (a buffered output guardrail block); and the
    /// token counts, for every inline writer that never reads them itself
    /// (`/v1/messages`, `/v1/embeddings`, `/v1/responses`, …). The line is
    /// completed when the request ends, after the terminal event, so the
    /// event is known by then even where the line was built first.
    fn complete_from_terminal_event(&self, record: &mut aisix_obs::AccessLogRecord) {
        if let Some((status, t)) = self.terminal_tokens {
            record.fill_tokens_if_absent(status, t.prompt, t.completion, t.total);
        }
        if let Some((status, class, message)) = &self.terminal_error {
            record.fill_failure_if_absent(
                *status,
                class,
                message,
                &self.terminal_provider_request_id,
            );
        } else {
            record.fill_provider_request_id_if_absent(&self.terminal_provider_request_id);
        }
    }

    /// The `upstream` end-to-end observation, once both of its halves are
    /// known and it has not been recorded yet.
    fn take_e2e_upstream(
        &mut self,
    ) -> Option<(
        Arc<aisix_obs::Metrics>,
        crate::request_metrics::OwnedLatencyLabels,
        Duration,
    )> {
        if self.e2e_upstream_recorded {
            return None;
        }
        let upstream = self.terminal_upstream?;
        let (metrics, labels, downstream) = self.e2e_labels.take()?;
        self.e2e_upstream_recorded = true;
        // The attempt ran inside the request, but the two durations are read
        // off the clock a moment apart — the downstream one first on some
        // stream ends — so the later read can come out a millisecond longer.
        Some((metrics, labels, upstream.min(downstream)))
    }
}

/// A completed access-log line held until the response body is finished
/// with, because both body sizes are only known then.
struct ReadyLine {
    record: aisix_obs::AccessLogRecord,
    /// Set for a line whose `duration` must span the body relay rather than
    /// end where the line was built — see [`emit_access_log_spanning_body`].
    duration_from: Option<Instant>,
}

/// What is left of a request body nobody read to its end.
pub(crate) struct UnreadRequestBody {
    pub(crate) body: axum::body::Body,
    /// Reading had begun, which is also what invites a client that sent
    /// `Expect: 100-continue` to start sending.
    pub(crate) begun: bool,
}

/// Body sizes, counted where the bytes cross the gateway's outermost
/// layer. Atomics rather than the cell's lock because the request body is
/// read on whatever task consumes it, possibly a client's connection task.
#[derive(Default)]
struct BodyCounters {
    request_bytes: AtomicU64,
    /// The request body was read to its end.
    request_complete: AtomicBool,
    /// The request body was read only to be thrown away, by a refusal that
    /// decided before the body was read.
    request_discarded: AtomicBool,
    /// The handler has returned.
    handled: AtomicBool,
    /// The request body the handler let go of before its end.
    unread_request: Mutex<Option<UnreadRequestBody>>,
    response_bytes: AtomicU64,
    /// A streamed output capture is armed, so body frames are worth the
    /// cell's lock ([`RequestAttribution::observe_response_output`]).
    capturing_output: AtomicBool,
}

/// One model call the gateway made on a request's behalf, recorded as a
/// child usage event and emitted beside the request's terminal event
/// ([`crate::usage_attr::emit_usage`]), which supplies the request id and
/// the caller's identity.
#[derive(Default)]
pub(crate) struct InternalCall {
    pub(crate) purpose: Option<aisix_obs::InternalCallPurpose>,
    /// `UsageEvent::operation` of the call: `embeddings`, `systemone`, or `decisions`.
    pub(crate) operation: &'static str,
    /// The Model the call went to, empty for an inline classifier.
    pub(crate) model_id: String,
    pub(crate) model_name: String,
    pub(crate) model_tags: aisix_core::Tags,
    pub(crate) provider_key_tags: aisix_core::Tags,
    /// The Provider Key the call went out on.
    pub(crate) provider_key_id: String,
    pub(crate) dispatched: bool,
    pub(crate) caller_credential: bool,
    pub(crate) completed_at: String,
    pub(crate) status_code: u16,
    pub(crate) error_class: String,
    pub(crate) error_message: String,
    pub(crate) latency_ms: u32,
    pub(crate) prompt_tokens: u32,
    pub(crate) completion_tokens: u32,
    /// The upstream's own total, `0` when it reported none.
    pub(crate) total_tokens: u32,
    pub(crate) modality: aisix_gateway::ModalityTokens,
    /// The token counts were estimated locally: the upstream reported none.
    pub(crate) usage_estimated: bool,
    /// When the call returned (or was abandoned), for its trace span.
    pub(crate) settled_at: Option<Instant>,
    /// The call's future was dropped before it returned. Whether the
    /// caller left or the gateway stopped waiting is told apart by the
    /// request's own outcome, when the child is emitted.
    pub(crate) abandoned: bool,
    pub(crate) provider_request_id: String,
    pub(crate) provider_model_version: String,
    pub(crate) headroom: Option<HeadroomCallUsage>,
}

pub(crate) struct HeadroomCallUsage {
    pub(crate) accounting: crate::token_estimate::CancelledUsage,
    pub(crate) requested_model_id: String,
    pub(crate) route_target_model_id: String,
    pub(crate) service_tier: Option<String>,
}

/// The internal calls a request caused while it was being served.
///
/// This sits outside [`Cell`]: [`detached`] must isolate target attribution,
/// but semantic routing, the semantic cache, and semantic guardrails make
/// their calls inside a detached scope and still belong to the real parent.
/// A detached child therefore receives a fresh `Cell` and shares only this
/// ledger with its parent.
#[derive(Default)]
struct InternalCallLedger {
    calls: Mutex<Vec<InternalCall>>,
    /// See [`semantic_decision_called`].
    decision_called: AtomicBool,
}

impl InternalCallLedger {
    fn record(&self, call: InternalCall) {
        self.calls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(call);
    }
}

/// Records an in-flight internal call as an abandoned child if its future is
/// dropped before the call returns.
///
/// The guard owns the ledger rather than consulting [`CURRENT`] from
/// [`Drop`]. A handler cancellation drops the detached child scope before the
/// parent cancel guard emits its terminal event, but task-local state is not a
/// safe dependency for that cleanup path. The shared ledger is still alive at
/// that point, so the terminal 499 event still carries the child.
#[must_use = "an in-flight internal call must stay guarded until it settles"]
pub(crate) struct InternalCallGuard {
    ledger: Option<Arc<InternalCallLedger>>,
    response_tap: Option<Arc<aisix_gateway::ResponseHeaderTap>>,
    /// The child as far as it is known before the call returns.
    pending: Option<InternalCall>,
    started: Instant,
    /// When the upstream answered, if work remains before the child
    /// settles (a local token estimate); the call's own time ends here.
    returned: Option<Instant>,
}

impl InternalCallGuard {
    /// The upstream has answered: the call's latency and span end here,
    /// even if counting its tokens still takes a while. The guard stays
    /// armed until [`Self::settle`].
    pub(crate) fn mark_returned(&mut self, dispatched: bool) {
        self.returned = Some(Instant::now());
        if let Some(call) = &mut self.pending {
            call.dispatched = dispatched;
        }
    }

    /// The child as built before the call, timed, for the settled outcome
    /// to fill in. Disarms the cancellation record.
    pub(crate) fn settle(&mut self) -> InternalCall {
        let mut call = self.pending.take().expect("an internal call settles once");
        call.caller_credential = self
            .response_tap
            .as_ref()
            .is_some_and(|tap| tap.has_caller_credential());
        let returned = self.returned.unwrap_or_else(Instant::now);
        call.completed_at = aisix_obs::UsageEvent::occurred_at_now();
        call.settled_at = Some(returned);
        call.latency_ms =
            crate::attempt::measured_ms(returned.saturating_duration_since(self.started));
        call
    }

    /// Record the settled child on the request it was made for.
    pub(crate) fn record(&self, call: InternalCall) {
        if let Some(ledger) = &self.ledger {
            ledger.record(call);
        }
    }
}

impl Drop for InternalCallGuard {
    fn drop(&mut self) {
        let (Some(ledger), Some(mut call)) = (&self.ledger, self.pending.take()) else {
            return;
        };
        call.completed_at = aisix_obs::UsageEvent::occurred_at_now();
        call.settled_at = Some(Instant::now());
        call.latency_ms = crate::attempt::measured_ms(self.started.elapsed());
        call.abandoned = true;
        call.dispatched |= self
            .response_tap
            .as_ref()
            .is_some_and(|tap| tap.has_response());
        call.caller_credential = self
            .response_tap
            .as_ref()
            .is_some_and(|tap| tap.has_caller_credential());
        ledger.record(call);
    }
}

/// The per-request cell. Attempts within a request are sequential, so the
/// lock is uncontended; it exists because the cancel guard may read the
/// cell from a different point in the stack than the writer.
#[derive(Default)]
pub(crate) struct RequestAttribution {
    cell: Mutex<Cell>,
    bodies: BodyCounters,
    usage_request: std::sync::OnceLock<Arc<aisix_obs::UsageRequest>>,
    internal_calls: Arc<InternalCallLedger>,
    user_agent: Option<Arc<crate::client_ip::InboundUserAgent>>,
    downstream_tls: Option<aisix_obs::DownstreamTlsInfo>,
    arrived: Option<Instant>,
    /// The upstream response data the exporters asked for.
    /// See [`aisix_gateway::response_tap`].
    response_tap: Arc<aisix_gateway::ResponseHeaderTap>,
    pub(crate) sse: Option<Arc<crate::sse_diagnostics::SseRequest>>,
    /// Which exporters record the request.
    pub(crate) sampling: Option<Arc<aisix_obs::RequestSampling>>,
}

impl RequestAttribution {
    pub(crate) fn started_at(mut self, started: Instant) -> Self {
        self.arrived = Some(started);
        self
    }

    pub(crate) fn record_headroom_call(&self, mut call: InternalCall, detail: HeadroomCallUsage) {
        let mut cell = self.lock();
        cell.headroom_usage = Some(match cell.headroom_usage.take() {
            Some(previous) => previous.saturating_add(&detail.accounting.usage),
            None => detail.accounting.usage.clone(),
        });
        drop(cell);
        call.headroom = Some(detail);
        self.internal_calls.record(call);
    }

    pub(crate) fn used_caller_credential(&self) -> bool {
        self.response_tap.has_caller_credential()
    }

    pub(crate) fn note_headroom_compression(&self) {
        self.lock().headroom_compression_started = true;
    }

    pub(crate) fn set_headroom_prompt(&self, prompt: Option<crate::token_estimate::PromptInput>) {
        self.lock().headroom_prompt = prompt;
    }

    pub(crate) fn headroom_compression_failed(&self) {
        self.lock().headroom_compression_failed = true;
    }

    /// A sub-call scope that cannot change the parent request's target
    /// attribution but still records its internal calls on the parent.
    fn detached_child(&self) -> Self {
        Self {
            cell: Mutex::new(Cell::default()),
            bodies: BodyCounters::default(),
            usage_request: std::sync::OnceLock::new(),
            internal_calls: Arc::clone(&self.internal_calls),
            user_agent: self.user_agent.clone(),
            downstream_tls: self.downstream_tls,
            arrived: self.arrived,
            response_tap: Arc::default(),
            sse: None,
            sampling: self.sampling.clone(),
        }
    }

    pub(crate) fn new(
        user_agent: Arc<crate::client_ip::InboundUserAgent>,
        names: Vec<String>,
        content_cap: Option<u32>,
        request_id: String,
    ) -> Self {
        Self {
            user_agent: Some(user_agent),
            response_tap: Arc::new(aisix_gateway::ResponseHeaderTap::new(
                names,
                content_cap,
                request_id,
            )),
            ..Self::default()
        }
    }

    pub(crate) fn with_sampling(
        mut self,
        sampling: Option<Arc<aisix_obs::RequestSampling>>,
    ) -> Self {
        self.sampling = sampling;
        self
    }

    pub(crate) fn with_sse(mut self, sse: Option<Arc<crate::sse_diagnostics::SseRequest>>) -> Self {
        if let Some(request) = sse.as_ref() {
            let request = Arc::clone(request);
            let tap =
                Arc::get_mut(&mut self.response_tap).expect("unshared request attribution tap");
            let credentials = request.observes_credentials().then(|| {
                let request = Arc::clone(&request);
                Arc::new(
                    move |credential: aisix_gateway::response_tap::SseCredential<'_>| {
                        request.note_credential(credential);
                    },
                ) as aisix_gateway::response_tap::SseCredentialObserver
            });
            tap.set_sse_observer(
                Arc::new(move |status, encoded, protected, scope| {
                    request.start(status, encoded, protected, scope)
                }),
                credentials,
            );
        }
        self.sse = sse;
        self
    }

    pub(crate) fn with_downstream_tls(
        mut self,
        downstream_tls: Option<aisix_obs::DownstreamTlsInfo>,
    ) -> Self {
        self.downstream_tls = downstream_tls;
        self
    }

    pub(crate) fn sse_response_head(&self, response: &axum::response::Response) {
        if let Some(sse) = &self.sse {
            let mut scope = self.response_tap.sse_model_scope();
            let cell = self.lock();
            if scope.api_key.is_none() && !cell.cancel.api_key_id.is_empty() {
                scope.api_key = Some(cell.cancel.api_key_id.clone());
            }
            if scope.model.is_none() && !cell.resolved.requested_model_id.is_empty() {
                scope.model = Some(cell.resolved.requested_model_id.clone());
                scope.model_name = Some(cell.resolved.requested_model.clone());
            }
            drop(cell);
            sse.response_head(response, &scope);
        }
    }

    /// Move the recorded internal calls out for the one terminal parent
    /// event. Taking rather than cloning makes a duplicate terminal emitter
    /// unable to emit the same call twice.
    fn take_internal_calls(&self) -> Vec<InternalCall> {
        std::mem::take(
            &mut *self
                .internal_calls
                .calls
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }

    /// Mark this cell as installed by the telemetry middleware, which will
    /// call [`Self::finish`] once the response body is done with. From here
    /// an access-log line is held until then. `span` is the request span
    /// the line is written in, since it is written from `Drop`.
    pub(crate) fn track(&self, span: tracing::Span) {
        self.lock().request_span = Some(span);
    }

    /// Read the streamed response's output parts off the bytes handed to
    /// the caller, for the request's terminal usage event to take
    /// ([`take_stream_output`]).
    pub(crate) fn capture_stream_output(&self, collector: aisix_obs::OutputCollector) {
        self.lock().stream_output = Some(collector);
        self.bodies.capturing_output.store(true, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn captures_stream_output(&self) -> bool {
        self.lock().stream_output.is_some()
    }

    pub(crate) fn observe_response_output(&self, data: &[u8]) {
        if !self.bodies.capturing_output.load(Ordering::Relaxed) {
            return;
        }
        let mut cell = self.lock();
        if let Some(collector) = cell.stream_output.as_mut() {
            collector.feed_sse(data);
        }
        if let Some(observer) = cell.responses_finish.as_mut() {
            observer.feed_sse(data);
        }
    }

    /// Read a streamed `/v1/responses` result's finish reason off the
    /// frames handed to the caller ([`take_responses_finish`]).
    pub(crate) fn observe_responses_finish(&self) {
        self.lock().responses_finish = Some(aisix_obs::ResponsesFinishObserver::default());
        self.bodies.capturing_output.store(true, Ordering::Relaxed);
    }

    /// Count the refusal [`note_target_refusal`] holds, once the request has
    /// ended as a 429.
    pub(crate) fn count_target_refusal(&self, metrics: &aisix_obs::Metrics) {
        let refused = self.lock().target_refusal.take();
        if let Some(refused) = refused {
            metrics.record_ratelimit_rejection(
                &refused.scope,
                refused.layer,
                refused
                    .policy
                    .as_ref()
                    .map(|(id, name)| (id.as_str(), name.as_str())),
            );
        }
    }

    /// Let another request sample the target this one was chosen to: its own
    /// attempt is over or counted in flight.
    pub(crate) fn release_latency_probe(&self) {
        self.lock().latency_probe = None;
    }

    pub(crate) fn note_head_written(&self) {
        self.lock().head_written = true;
    }

    pub(crate) fn add_request_bytes(&self, n: u64) {
        self.bodies.request_bytes.fetch_add(n, Ordering::Relaxed);
    }

    /// Keep a request body that was let go of before its end, for
    /// [`Self::handler_returned`] to deal with. One dropped later than that
    /// is just dropped.
    pub(crate) fn leave_unread(&self, unread: UnreadRequestBody) {
        if self.bodies.request_complete.load(Ordering::Relaxed)
            || self.bodies.handled.load(Ordering::Relaxed)
        {
            return;
        }
        *self.bodies.unread_request.lock().unwrap() = Some(unread);
    }

    /// The request body the handler left unread, if any.
    pub(crate) fn handler_returned(&self) -> Option<UnreadRequestBody> {
        self.bodies.handled.store(true, Ordering::Relaxed);
        self.bodies.unread_request.lock().unwrap().take()
    }

    pub(crate) fn request_body_discarded(&self) -> bool {
        self.bodies.request_discarded.load(Ordering::Relaxed)
    }

    pub(crate) fn note_request_complete(&self) {
        self.bodies.request_complete.store(true, Ordering::Relaxed);
    }

    pub(crate) fn add_response_bytes(&self, n: u64) {
        self.bodies.response_bytes.fetch_add(n, Ordering::Relaxed);
    }

    /// `(request_body_bytes, response_body_bytes)` as the line reports them.
    fn body_sizes(&self, head_written: bool) -> (Option<u64>, Option<u64>) {
        let b = &self.bodies;
        let request = (b.request_complete.load(Ordering::Relaxed)
            && !b.request_discarded.load(Ordering::Relaxed))
        .then(|| b.request_bytes.load(Ordering::Relaxed));
        let response = head_written.then(|| b.response_bytes.load(Ordering::Relaxed));
        (request, response)
    }

    /// Hold `line` until the body sizes are known, or write it now when
    /// nothing will ever flush it (see [`Cell::request_span`] and
    /// [`Cell::finished`]).
    pub(crate) fn park_access_log(
        &self,
        line: &aisix_obs::AccessLog<'_>,
        duration_from: Option<Instant>,
    ) {
        let mut cell = self.lock();
        let mut record = line.to_record();
        record.semantic = cell.semantic.clone();
        if let Some(tls) = self.downstream_tls {
            record.tls_protocol = Some(tls.protocol);
            record.tls_group = tls.group;
        }
        cell.complete_from_terminal_event(&mut record);
        let ready = ReadyLine {
            record,
            duration_from,
        };
        if cell.request_span.is_none() {
            drop(cell);
            ready.record.emit();
            return;
        }
        if cell.finished {
            let sizes = self.body_sizes(cell.head_written);
            let span = cell.request_span.clone();
            drop(cell);
            write_line(ready, sizes, span);
            return;
        }
        // One line per request is the invariant; should a path ever build
        // two, the first is written now rather than lost.
        if let Some(earlier) = cell.ready_line.replace(ready) {
            let sizes = self.body_sizes(false);
            let span = cell.request_span.clone();
            drop(cell);
            write_line(earlier, sizes, span);
        }
    }

    /// The request is over: its response body was fully handed to the
    /// server or dropped, or no response head was ever produced. Writes the
    /// held line with its final body sizes. Called once, by the telemetry
    /// middleware's guard.
    pub(crate) fn finish(&self) {
        if let Some(sse) = &self.sse {
            sse.end(aisix_gateway::sse_observe::SseEnd::Dropped);
        }
        let mut cell = self.lock();
        cell.finished = true;
        let mut line = cell.ready_line.take();
        if let Some(line) = line.as_mut() {
            cell.complete_from_terminal_event(&mut line.record);
        }
        let sizes = self.body_sizes(cell.head_written);
        let span = cell.request_span.clone();
        let body_end_e2e = cell.body_end_e2e.take();
        drop(cell);
        if let Some(line) = line {
            write_line(line, sizes, span);
        }
        if let Some((metrics, labels, started)) = body_end_e2e {
            metrics.record_request_e2e_latency(
                labels.as_labels(),
                aisix_obs::LatencySide::Downstream,
                started.elapsed(),
            );
        }
    }

    pub(crate) fn get(&self) -> Resolved {
        self.lock().resolved.clone()
    }

    /// Move the cancel context out of the cell. Only the cancel guard calls
    /// this, once, from `Drop` — taking rather than cloning keeps the
    /// `Vec<AttemptRecord>` off every other read of this cell.
    pub(crate) fn take_cancel_context(&self) -> CancelContext {
        let mut cell = self.lock();
        let cancel = std::mem::take(&mut cell.cancel);
        // The row the guard writes reads that attempt's response by its index.
        cell.cancel.in_flight.clone_from(&cancel.in_flight);
        cancel
    }

    /// Whether this request still has a parked line — i.e. whether a
    /// terminal emitter is still owed one. Read by the cancel guard before
    /// it builds a line of its own.
    pub(crate) fn has_pending_access_log(&self) -> bool {
        self.lock().pending_log.is_some()
    }

    /// Emit the request's deferred line, if it still has one, against the
    /// outcome `event` reports. Returns whether a line went out.
    ///
    /// Read through the cell handle rather than the task-local because the
    /// cancel guard holds the handle and runs from `Drop`, outside every
    /// scope.
    ///
    /// The stream's request-metric samples go out here too, under the same
    /// status — unless the response head was never written: a cancel that
    /// lands between the handler parking them and returning is a head-phase
    /// cancel, which the request families do not count.
    pub(crate) fn emit_deferred_access_log(&self, event: &aisix_obs::UsageEvent) -> bool {
        let mut cell = self.lock();
        let metrics = cell.pending_metrics.take();
        // A cell no telemetry middleware tracks never learns about its head;
        // its line is written at once too (`park_access_log`).
        let had_head = cell.head_written || cell.request_span.is_none();
        let pending = cell.pending_log.take();
        let target = cell.resolved.clone();
        drop(cell);
        if let Some(metrics) = metrics.filter(|_| had_head) {
            metrics.record_terminal(
                event.status_code,
                crate::attempt::error_source_of_class(&event.error_class),
            );
        }
        let Some(pending) = pending else {
            return false;
        };
        pending.emit(self, &target, event);
        true
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Cell> {
        self.cell
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

fn write_line(line: ReadyLine, sizes: (Option<u64>, Option<u64>), span: Option<tracing::Span>) {
    let mut record = line.record;
    if let Some(from) = line.duration_from {
        record.duration = from.elapsed();
    }
    (record.request_body_bytes, record.response_body_bytes) = sizes;
    match span {
        Some(span) => span.in_scope(|| record.emit()),
        None => record.emit(),
    }
}

aisix_hooks::request_local! {
    static CURRENT: Arc<RequestAttribution>;
}

pub(crate) fn pin_resource_tags(state: &crate::ProxyState, snap: &aisix_core::AisixSnapshot) {
    let _ = CURRENT.try_with(|req| {
        req.lock().resource_tags = Some(state.resource_tags.for_snapshot(snap));
    });
}

pub(crate) fn resource_tags() -> Option<Arc<crate::usage_attr::ResourceTagSnapshot>> {
    CURRENT
        .try_with(|req| req.lock().resource_tags.clone())
        .ok()
        .flatten()
}

pub(crate) fn user_agent() -> Option<Arc<crate::client_ip::InboundUserAgent>> {
    CURRENT.try_with(|a| a.user_agent.clone()).ok().flatten()
}

pub(crate) fn downstream_tls() -> Option<aisix_obs::DownstreamTlsInfo> {
    CURRENT.try_with(|a| a.downstream_tls).ok().flatten()
}

pub(crate) fn client_type() -> String {
    CURRENT
        .try_with(|a| a.user_agent.as_ref().map(|ua| ua.client_type.clone()))
        .ok()
        .flatten()
        .unwrap_or_else(|| "unknown".to_owned())
}

/// Install `attribution` as the cell for everything `fut` does.
pub(crate) fn scope<F: Future>(
    attribution: Arc<RequestAttribution>,
    fut: F,
) -> impl Future<Output = F::Output> {
    let tap = attribution.response_tap.clone();
    CURRENT.scope(attribution, aisix_gateway::response_tap::scope(tap, fut))
}

/// Install `cell` for the duration of one synchronous call.
///
/// Used to drop the response body inside the request's own cell
/// (`TelemetryBody`): two families build their stream's terminal emitter
/// OUTSIDE the generator, so it fires even on a body that was never polled
/// — and the cancel guard must be able to see that it did, or it writes a
/// second, contradicting row for the same request.
pub(crate) fn sync_scope<T>(cell: &Arc<RequestAttribution>, f: impl FnOnce() -> T) -> T {
    CURRENT.sync_scope(cell.clone(), || {
        aisix_gateway::response_tap::sync_scope(&cell.response_tap, f)
    })
}

/// Run `fut` against a throwaway cell, so a sub-call the request makes ON
/// ITS OWN BEHALF cannot be mistaken for the target the CALLER addressed.
///
/// The cell records the last target `resolve_provider_key` committed to,
/// which is right for every dispatch the caller asked for and wrong for
/// every one the gateway decided to make: a semantic guardrail and the
/// semantic cache both call an embedding model, and the guardrail's output
/// hook and the cache write both run AFTER the winning attempt. Without
/// this, the request's own access-log line would name the embedding model
/// as the upstream it dispatched to — a field that is wrong rather than
/// merely absent, on exactly the line an operator reads to find out which
/// member of a routing group served them (AISIX-Cloud#1571).
pub(crate) fn detached<F: Future>(fut: F) -> impl Future<Output = F::Output> {
    let child = CURRENT
        .try_with(|parent| Arc::new(parent.detached_child()))
        .unwrap_or_else(|_| Arc::new(RequestAttribution::default()));
    scope(child, fut)
}

/// Note the model name the caller addressed and the id of the entry it
/// resolved to. Called from the resolution chokepoint, and only when the
/// name resolved — an unresolvable name never reaches a target and its
/// request fails before anything can read the cell. The first resolution
/// wins, so the sub-dispatches a group makes to its members never replace
/// the entry the caller addressed.
pub(crate) fn note_requested_model(requested: &str, entry_id: &str) {
    with(|r| {
        if r.requested_model.is_empty() {
            r.requested_model = requested.to_string();
            r.requested_model_id = entry_id.to_string();
        }
    });
}

/// The id of the entry the current request resolved `requested` to, when
/// `requested` is the name it resolved. `None` outside a request scope, or
/// when the request never resolved that name through `resolve_model`.
pub(crate) fn requested_model_id(requested: &str) -> Option<String> {
    CURRENT
        .try_with(|a| {
            let cell = a.lock();
            (!cell.resolved.requested_model_id.is_empty()
                && cell.resolved.requested_model == requested)
                .then(|| cell.resolved.requested_model_id.clone())
        })
        .ok()
        .flatten()
}

/// `model_id` for an event no attempt of its own answers for — a failure
/// before any target was selected, or one after the winning attempt
/// settled. `model_id` only ever names a dispatchable model: the last
/// target that settled when there was one, else the entry `requested`
/// resolved to when that entry dispatches itself (see
/// [`note_resolved_entry`]), else empty — so a routing group, semantic
/// router or ensemble that failed before selecting a target reports none,
/// as the cancel path does. Empty outside a request scope.
pub(crate) fn unattempted_model_id(requested: &str) -> String {
    CURRENT
        .try_with(|a| {
            let cell = a.lock();
            if !cell.cancel.last_settled_model_id.is_empty() {
                cell.cancel.last_settled_model_id.clone()
            } else if cell.resolved.requested_model == requested {
                cell.cancel.entry_model_id.clone()
            } else {
                String::new()
            }
        })
        .unwrap_or_default()
}

/// Note the target this request is about to dispatch to. Called for every
/// attempt, so the cell holds the last one — the target whose failure the
/// caller was ultimately served.
pub(crate) fn note_target(model: &Model, provider_key_id: &str) {
    with(|r| {
        r.provider = model.provider.clone().unwrap_or_default();
        r.upstream_model = model.upstream_model().unwrap_or_default().to_string();
        r.provider_key_id = provider_key_id.to_string();
        r.upstream_protocol = None;
    });
}

/// Record the wire chosen by an attempt that overrides the key's adapter default.
pub(crate) fn note_egress_protocol(model_id: &str, key_id: &str, protocol: &'static str) {
    let _ = CURRENT.try_with(|attribution| {
        let mut cell = attribution.lock();
        if cell.resolved.provider_key_id == key_id {
            cell.resolved.upstream_protocol = Some(protocol);
        }
        let protocols = &mut cell.egress_protocols;
        if !protocols
            .iter()
            .any(|(model, key, wire)| model == model_id && key == key_id && *wire == protocol)
        {
            protocols.push((model_id.to_owned(), key_id.to_owned(), protocol));
        }
    });
}

pub(crate) fn egress_protocol(model_id: &str, key_id: &str) -> Option<&'static str> {
    CURRENT
        .try_with(|attribution| {
            attribution
                .lock()
                .egress_protocols
                .iter()
                .rev()
                .find_map(|(model, key, protocol)| {
                    (model == model_id && key == key_id).then_some(*protocol)
                })
        })
        .ok()
        .flatten()
}

/// Overwrite the target half with what a CACHE HIT may honestly claim.
///
/// A hit contacts no upstream, so nothing was dispatched to and the line
/// must not report one. What survives is the entry's own static mapping: a
/// DIRECT model's `model_name` and `provider_key_id` are properties of the
/// row the caller addressed, true whether or not a request ever left the
/// gateway. A Model Group has neither of its own, and which of its targets
/// produced the stored entry is recorded nowhere, so its line names no
/// target at all rather than the candidate this request happened to rank
/// first (AISIX-Cloud#1571).
///
/// It OVERWRITES rather than fills, and that is the whole point: the
/// pre-flight in [`crate::dispatch::resolve_provider_key`] runs before the
/// cache is consulted and has already written a target for every entry
/// that resolved to a SINGLE candidate — including a one-target routing
/// group, whose candidate is no more the producer than any other.
pub(crate) fn note_cache_hit_entry(entry: &Model, hit_layer: &'static str) {
    note_target(entry, entry.provider_key_id.as_deref().unwrap_or_default());
    with(|r| r.cache_hit_layer = Some(hit_layer));
}

/// What the current request has resolved, or `None` outside a request.
pub(crate) fn current() -> Option<Resolved> {
    CURRENT.try_with(|a| a.get()).ok()
}

pub(crate) fn sse_request() -> Option<Arc<crate::sse_diagnostics::SseRequest>> {
    CURRENT.try_with(|a| a.sse.clone()).ok().flatten()
}

pub(crate) fn sampling() -> Option<Arc<aisix_obs::RequestSampling>> {
    CURRENT.try_with(|a| a.sampling.clone()).ok().flatten()
}

pub(crate) fn handle() -> Option<Arc<RequestAttribution>> {
    CURRENT.try_with(Arc::clone).ok()
}

pub(crate) fn usage_request() -> Arc<aisix_obs::UsageRequest> {
    CURRENT
        .try_with(|attribution| {
            attribution
                .usage_request
                .get_or_init(Default::default)
                .clone()
        })
        .unwrap_or_default()
}

pub(crate) fn headroom_usage() -> Option<aisix_gateway::UsageStats> {
    CURRENT
        .try_with(|a| a.lock().headroom_usage.clone())
        .ok()
        .flatten()
}

pub(crate) fn take_headroom_prompt() -> Option<crate::token_estimate::PromptInput> {
    CURRENT
        .try_with(|a| a.lock().headroom_prompt.take())
        .ok()
        .flatten()
}

pub(crate) fn headroom_compression_failed() -> bool {
    CURRENT
        .try_with(|a| a.lock().headroom_compression_failed)
        .unwrap_or(false)
}

pub(crate) fn headroom_compression_started() -> bool {
    CURRENT
        .try_with(|a| a.lock().headroom_compression_started)
        .unwrap_or(false)
}

/// Start one internal call: `call` is its child as known before the call
/// goes out. Call this immediately before awaiting the upstream, keep
/// the guard alive across the await, then [`InternalCallGuard::settle`] and
/// [`InternalCallGuard::record`] it. If the enclosing request future is
/// dropped while awaiting, [`Drop`] records the child as cancelled before
/// the cancel emitter takes the ledger. Outside a request scope nothing is
/// recorded.
pub(crate) fn begin_internal_call(call: InternalCall) -> InternalCallGuard {
    if matches!(
        call.purpose,
        Some(
            aisix_obs::InternalCallPurpose::SemanticRouteEmbedding
                | aisix_obs::InternalCallPurpose::SemanticRouteDecision
        )
    ) {
        let _ = CURRENT.try_with(|a| {
            a.internal_calls
                .decision_called
                .store(true, Ordering::Relaxed)
        });
    }
    InternalCallGuard {
        ledger: CURRENT
            .try_with(|attribution| Arc::clone(&attribution.internal_calls))
            .ok(),
        response_tap: CURRENT.try_with(|a| Arc::clone(&a.response_tap)).ok(),
        pending: Some(call),
        started: Instant::now(),
        returned: None,
    }
}

/// Whether [`take_internal_calls`] has anything to move.
pub(crate) fn has_internal_calls() -> bool {
    CURRENT
        .try_with(|a| {
            let calls = a.internal_calls.calls.lock();
            !calls
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_empty()
        })
        .unwrap_or_default()
}

/// Move this request's internal calls out, for its terminal usage event to
/// emit. Empty outside a request scope; cancellation installs the original
/// cell with [`sync_scope`] before it emits, so it follows the same path as
/// ordinary and streaming terminal emitters.
pub(crate) fn take_internal_calls() -> Vec<InternalCall> {
    CURRENT
        .try_with(|a| a.take_internal_calls())
        .unwrap_or_default()
}

/// Note the id of the model a semantic router selected for this request,
/// for every parent event of it to carry as `route_target_model_id`.
pub(crate) fn note_route_target(model_id: &str) {
    with(|r| r.route_target_model_id = model_id.to_string());
}

/// The id [`note_route_target`] recorded, when `requested` is the name the
/// request resolved — so only the request's own events carry it, never a
/// child naming the model the gateway called.
pub(crate) fn route_target_model_id(requested: &str) -> Option<String> {
    CURRENT
        .try_with(|a| {
            let cell = a.lock();
            (!cell.resolved.route_target_model_id.is_empty()
                && cell.resolved.requested_model == requested)
                .then(|| cell.resolved.route_target_model_id.clone())
        })
        .ok()
        .flatten()
}

/// The dispatched-target half of an access-log line (AISIX-Cloud#1571).
///
/// The line's `model=` is the entry the CALLER addressed — for a routing
/// group, the group. That leaves the target that was actually selected
/// unnamed anywhere an operator can reach by request id, which is exactly
/// what a 499 line needs to say. Both fields are `None` until a target was
/// selected, so a line written before dispatch carries no target-derived
/// field at all.
///
/// Read off the request's attribution cell, so it is empty on the emitters
/// that run detached from the request task (`/v1/realtime`'s session
/// close) — there the same values ride the session's own usage event.
pub(crate) struct AccessLogTarget(Resolved);

impl AccessLogTarget {
    /// The target this request last selected.
    pub(crate) fn current() -> Self {
        Self(current().unwrap_or_default())
    }

    /// For a caller that already has the cell's contents in hand.
    pub(crate) fn from_resolved(resolved: Resolved) -> Self {
        Self(resolved)
    }

    pub(crate) fn upstream_model(&self) -> Option<&str> {
        (!self.0.upstream_model.is_empty()).then_some(self.0.upstream_model.as_str())
    }

    pub(crate) fn provider_key_id(&self) -> Option<&str> {
        (!self.0.provider_key_id.is_empty()).then_some(self.0.provider_key_id.as_str())
    }

    /// The cache verdict for an emitter that has none of its own. Only a
    /// HIT is ever recorded on the cell, so this is `None` on every other
    /// outcome — including a miss, which the buffered success exit reports
    /// from the verdict it holds directly.
    pub(crate) fn cache(&self) -> Option<aisix_obs::CacheAccessLog<'_>> {
        self.0
            .cache_hit_layer
            .map(|layer| aisix_obs::CacheAccessLog {
                status: "hit",
                hit_layer: Some(layer),
            })
    }
}

fn with(f: impl FnOnce(&mut Resolved)) {
    let _ = CURRENT.try_with(|a| f(&mut a.lock().resolved));
}

/// Same, for the cancel half of the cell.
fn with_cancel(f: impl FnOnce(&mut CancelContext)) {
    let _ = CURRENT.try_with(|a| f(&mut a.lock().cancel));
}

/// Publish how the cancel guard counts the usage of a call whose estimate
/// is pending. See [`crate::token_estimate::run_recorded_on_cancel`].
pub(crate) fn publish_cancelled_usage(usage: crate::token_estimate::CancelledUsageFn) {
    with_cancel(|c| c.cancelled_usage = Some(usage));
}

/// The pending estimate came back; the handler records the usage itself.
pub(crate) fn settle_cancelled_usage() {
    with_cancel(|c| c.cancelled_usage = None);
}

/// Note the audit log of a guardrail chain this request resolved, for the
/// row a cancelled request files. `None` (an empty chain) notes nothing.
pub(crate) fn note_guardrail_audit(audit: crate::usage_attr::GuardrailAudit) {
    if let Some(audit) = audit {
        with_cancel(|c| c.guardrail_audits.push(audit));
    }
}

/// Publish an ensemble's pending sub-calls for the cancel guard to report.
/// See [`crate::chat::PendingEnsemble`].
pub(crate) fn publish_ensemble(pending: crate::chat::PendingEnsemble) {
    with_cancel(|c| c.ensemble = Some(pending));
}

/// The ensemble has charged its tokens to its entry layers, so a cancel from
/// here on reports its rows without charging them again.
pub(crate) fn note_ensemble_tokens_charged() {
    with_cancel(|c| {
        if let Some(pending) = c.ensemble.as_mut() {
            pending.tokens_owed = false;
        }
    });
}

/// One of the request's own exits is settling the ensemble's sub-calls, so
/// the cancel guard no longer speaks for them.
pub(crate) fn settle_ensemble() {
    with_cancel(|c| c.ensemble = None);
}

/// Note the caller behind this request. Called once, from the
/// [`ClientContext`] extractor — the one place every client-facing handler
/// resolves its caller, and which by construction runs after the `auth`
/// extractor that publishes the api_key row.
pub(crate) fn note_client(client: &ClientContext, api_key_id: &str) {
    with_cancel(|c| {
        // Never blank an id the auth chokepoint already resolved: this
        // extractor reads the api_key EXTENSION, which a route that
        // authenticates inside its own handler (passthrough, `/mcp`) has
        // not set yet, and an empty write here would undo it.
        if !api_key_id.is_empty() {
            c.api_key_id = api_key_id.to_string();
        }
        c.request_headers = client.request_headers.clone();
        c.client = Some(client.clone());
    });
}

/// Replace the noted request headers, for a passthrough route whose own
/// credential slot must not be among them.
pub(crate) fn note_request_headers(headers: &std::collections::BTreeMap<String, String>) {
    with_cancel(|c| c.request_headers = headers.clone());
}

/// Note where the request came from, for the routes that build no
/// [`ClientContext`] (`/mcp`, `/a2a`).
pub(crate) fn note_client_origin(origin: &crate::client_ip::ClientOrigin) {
    with_cancel(|c| {
        c.request_headers = origin.request_headers.clone();
        c.origin = origin.clone();
    });
}

/// Note the authenticated principal. Called from the `AuthenticatedKey`
/// extractor — the one place every authenticated route resolves who is
/// calling, including the two that build no [`ClientContext`] and would
/// otherwise reach the cancel emitter with nothing to attribute the row to.
///
/// `api_key_id` is written here as well as by [`note_client`]. Both assign
/// unconditionally, so the later writer wins — which changes nothing,
/// because both read the id off the same `api_key` row extension.
pub(crate) fn note_authenticated(auth: &crate::auth::AuthenticatedKey) {
    aisix_gateway::response_tap::note_sse_model_scope(|| {
        aisix_gateway::response_tap::SseModelScope {
            api_key: Some(auth.entry.id.clone()),
            ..Default::default()
        }
    });
    with_cancel(|c| {
        c.api_key_id = auth.entry.id.clone();
        c.auth = Some(auth.clone());
    });
}

/// See [`Resolved::stream_requested`].
pub(crate) fn note_stream_requested() {
    with(|r| r.stream_requested = true);
}

/// Note that this route files no usage row whatever the outcome. See
/// [`CancelContext::unmetered`]; the census in [`crate::operation`] is where
/// the routes that need it are named.
pub(crate) fn note_unmetered_route() {
    with_cancel(|c| c.unmetered = true);
}

/// Note the passthrough route this request matched, for the row a cancelled
/// one files. Called once, after `match_route`.
pub(crate) fn note_passthrough_route(route: &str) {
    with_cancel(|c| {
        c.route.passthrough_route = route.to_string();
        // The one point that KNOWS this is passthrough traffic. See
        // [`CancelContext::surface`] for the two route shapes whose path
        // says something else entirely.
        c.surface = Some(crate::operation::PASSTHROUGH);
    });
}

/// Note that a passthrough route's upstream answered the call begun `started`.
pub(crate) fn note_passthrough_answered(started: Instant) {
    with_cancel(|c| {
        c.route.answered_call = Some(AnsweredCall {
            started,
            took: None,
        })
    });
}

/// Note that the answered call's body ended, `took` after the call began.
pub(crate) fn note_passthrough_read(took: Duration) {
    with_cancel(|c| {
        if let Some(call) = &mut c.route.answered_call {
            call.took = Some(took);
        }
    });
}

/// Note who a passthrough route's `identity_header` names.
pub(crate) fn note_client_identity(identity: &str) {
    with_cancel(|c| c.route.client_identity = identity.to_string());
}

/// [`note_target`] for a passthrough route, which names no model.
pub(crate) fn note_passthrough_target(provider: &str, provider_key_id: &str) {
    with(|r| {
        r.provider = provider.to_string();
        r.provider_key_id = provider_key_id.to_string();
    });
}

/// Note the MCP server the request addressed, and the tool its JSON-RPC body
/// named. Called twice: once with an empty `tool` before the body is read,
/// so a cancel during the upload still reports the server a scoped entry
/// named in its path, and again once the body has been parsed. Empty
/// arguments never overwrite what is already there.
pub(crate) fn note_mcp_call(server: &str, tool: &str) {
    with_cancel(|c| {
        if !server.is_empty() {
            c.route.mcp_server = server.to_string();
        }
        if !tool.is_empty() {
            c.route.mcp_tool = tool.to_string();
        }
    });
}

/// Note the A2A agent the request addressed and the JSON-RPC method it
/// called.
pub(crate) fn note_a2a_call(agent: &str, method: &str, operation: &str) {
    with_cancel(|c| {
        c.route.a2a_agent = agent.to_string();
        if !method.is_empty() {
            c.route.a2a_method = method.to_string();
        }
        if !operation.is_empty() {
            c.route.a2a_operation = operation.to_string();
        }
    });
}

/// Note the Model row the caller's name resolved to, when that row is a
/// dispatch target in its own right. Called from the resolution chokepoint
/// beside [`note_requested_model`]; a composite entry passes an empty id,
/// because its own uuid must never be reported as the model that served.
pub(crate) fn note_resolved_entry(entry_model_id: &str) {
    with_cancel(|c| {
        if c.entry_model_id.is_empty() {
            c.entry_model_id = entry_model_id.to_string();
        }
    });
}

/// Note that an attempt has begun. Paired with [`note_attempt_settled`],
/// both driven from [`crate::attempt::RoutingTelemetry`] so the three
/// Model-Group dispatch endpoints cannot record an attempt the cancel path
/// cannot see.
pub(crate) fn note_attempt_started(attempt: InFlightAttempt) {
    let _ = CURRENT.try_with(|a| {
        a.response_tap.begin_attempt();
        let mut cell = a.lock();
        cell.cancel.in_flight = Some(attempt);
        cell.upstream_clock.begin(Instant::now());
    });
}

/// Note that the attempt in flight resolved, one way or the other.
///
/// A settled attempt is kept, not discarded — a cancel lands in the gaps too
/// (the retry backoff; the output scan and cache write after the winner), and
/// a target HAD been selected there. How much of it is kept depends on
/// whether its own event exists yet: a FAILED attempt's does, so only its
/// model id survives (`last_settled_model_id`) and repeating its index would
/// put two rows under one `attempt_index`; a WINNING attempt's does not,
/// because the handler writes that one after processing the response, so it
/// is kept whole (`won`).
pub(crate) fn note_attempt_settled(rec: &AttemptRecord) {
    let _ = CURRENT.try_with(|a| {
        let response = if rec.success {
            a.response_tap.take()
        } else {
            a.response_tap.take_failed()
        };
        let mut cell = a.lock();
        cell.attempts_settled = true;
        cell.upstream_clock.settle(Instant::now(), rec.success);
        if !response.is_empty() {
            cell.attempt_responses.insert(rec.index, response);
        }
    });
    with_cancel(|c| {
        c.in_flight = None;
        c.last_settled_model_id = rec.target_model_id.clone();
        if rec.success {
            c.won = Some(SettledWinner {
                index: rec.index,
                kind: rec.kind,
                target_model: rec.target_model.clone(),
                model_id: rec.target_model_id.clone(),
                provider_key_id: rec.provider_key_id.clone(),
                latency_ms: rec.latency_ms,
            });
        } else {
            c.failed_attempts.push(rec.clone());
        }
    });
}

/// Park this request's access-log line and its request-metric samples until
/// its outcome is known. Called by a streaming handler in place of writing
/// either itself — see [`PendingAccessLog`] and
/// [`crate::request_metrics::PendingRequestMetrics`]. Taken together so a
/// streaming family cannot defer one and record the other at its head.
pub(crate) fn defer_access_log(
    pending: PendingAccessLog,
    metrics: crate::request_metrics::PendingRequestMetrics,
) {
    let _ = CURRENT.try_with(|a| {
        let mut cell = a.lock();
        cell.pending_log = Some(pending);
        cell.pending_metrics = Some(metrics);
    });
}

/// Note that this request answered with a stream whose own terminal
/// emitter will write the access-log line.
///
/// For the handlers that wrap their whole dispatch and log the wrapper's
/// status (`/a2a`): the streaming branch is several frames below the tail
/// that owns the line's fields, so it raises a flag there and the tail
/// parks the line instead of writing it.
pub(crate) fn note_stream_owns_access_log() {
    let _ = CURRENT.try_with(|a| a.lock().stream_owns_log = true);
}

/// Whether [`note_stream_owns_access_log`] was raised on this request.
pub(crate) fn stream_owns_access_log() -> bool {
    CURRENT
        .try_with(|a| a.lock().stream_owns_log)
        .unwrap_or(false)
}

/// Write a request's access-log line. Every emitter in this crate goes
/// through here rather than `AccessLog::emit`: inside a request the line is
/// held until the response body is done with, so it can carry both body
/// sizes; outside one it is written at once.
pub(crate) fn emit_access_log(line: aisix_obs::AccessLog<'_>) {
    park(line, None, None);
}

/// [`emit_access_log`] for detached tasks (such as `/v1/realtime` after upgrade)
/// that run outside [`CURRENT`] and carry their own captured [`DownstreamTlsInfo`].
pub(crate) fn emit_access_log_with_tls(
    line: aisix_obs::AccessLog<'_>,
    downstream_tls: Option<aisix_obs::DownstreamTlsInfo>,
) {
    park(line, None, downstream_tls);
}

/// [`emit_access_log`] for a line built at the response head of a route
/// that then relays an open-ended body (`/v1/videos/{id}/content`): its
/// `duration` is measured from `started` to the end of that relay, as it is
/// on every surface whose line is completed at the request's end.
pub(crate) fn emit_access_log_spanning_body(line: aisix_obs::AccessLog<'_>, started: Instant) {
    park(line, Some(started), None);
}

fn park(
    line: aisix_obs::AccessLog<'_>,
    duration_from: Option<Instant>,
    fallback_tls: Option<aisix_obs::DownstreamTlsInfo>,
) {
    if CURRENT
        .try_with(|a| a.park_access_log(&line, duration_from))
        .is_err()
    {
        line.emit_with_tls(fallback_tls);
    }
}

/// Note how the semantic router this request addressed decided, for its
/// access-log line.
///
/// Published here rather than threaded to the line, because the line has
/// several writers — the handler's buffered exit, a stream's terminal
/// emitter, the cancel guard — and the decision is made before any of them
/// exists. Every one of them parks its line on this cell, which is where
/// it is attached ([`RequestAttribution::park_access_log`]).
pub(crate) fn note_semantic_decision(decision: aisix_obs::SemanticAccessLog) {
    let _ = CURRENT.try_with(|a| a.lock().semantic = Some(decision));
}

/// Whether a semantic router called the model that decides for this request.
pub(crate) fn semantic_decision_called() -> bool {
    CURRENT
        .try_with(|a| a.internal_calls.decision_called.load(Ordering::Relaxed))
        .unwrap_or(false)
}

/// Note that the request body was read only to be discarded by a refusal
/// decided before it was read, so the line reports no request size.
pub(crate) fn note_request_body_discarded() {
    let _ = CURRENT.try_with(|a| a.bodies.request_discarded.store(true, Ordering::Relaxed));
}

/// Note the labels of the request's `downstream` end-to-end latency
/// observation, so its `upstream` sibling is recorded under the same ones.
///
/// The two halves of that sibling — these labels, and the terminal
/// attempt's duration ([`note_terminal_upstream`]) — arrive in either
/// order depending on the family, so whichever comes second records it.
pub(crate) fn note_e2e_downstream(
    metrics: Arc<aisix_obs::Metrics>,
    labels: crate::request_metrics::OwnedLatencyLabels,
    downstream: Duration,
) {
    record_e2e_upstream(|cell| cell.e2e_labels = Some((metrics, labels, downstream)));
}

/// Hold the request's `downstream` end-to-end observation until its response
/// body relay ends ([`RequestAttribution::finish`]), timed from `started`.
/// For a route that relays an open-ended body after its handler returned
/// and files no terminal usage event to park on. Recorded at once outside a
/// request scope, where nothing would ever finish it.
pub(crate) fn note_e2e_at_body_end(
    metrics: Arc<aisix_obs::Metrics>,
    labels: crate::request_metrics::OwnedLatencyLabels,
    started: Instant,
) {
    let mut pending = Some((metrics, labels));
    let _ = CURRENT.try_with(|a| {
        let mut cell = a.lock();
        if !cell.finished && cell.request_span.is_some() {
            if let Some((metrics, labels)) = pending.take() {
                cell.body_end_e2e = Some((metrics, labels, started));
            }
        }
    });
    if let Some((metrics, labels)) = pending {
        metrics.record_request_e2e_latency(
            labels.as_labels(),
            aisix_obs::LatencySide::Downstream,
            started.elapsed(),
        );
    }
}

/// Note the failure, the provider's id and the token counts the request's
/// terminal usage event names, so the access-log line carries them too
/// ([`Cell::complete_from_terminal_event`]). Called from the emission
/// chokepoint, so every family records it the same way.
pub(crate) fn note_terminal_event(event: &aisix_obs::UsageEvent, provider_request_id: &str) {
    let failure = (!event.error_class.is_empty()).then(|| {
        (
            event.status_code,
            event.error_class.clone(),
            event.error_message.clone(),
        )
    });
    let tokens = LineTokens::of(event).map(|t| (event.status_code, t));
    let _ = CURRENT.try_with(|a| {
        let mut cell = a.lock();
        cell.terminal_error = failure;
        cell.terminal_provider_request_id = provider_request_id.to_string();
        cell.terminal_tokens = tokens;
    });
}

/// Hold a target's rate-limit refusal until the request's status is known
/// ([`RequestAttribution::count_target_refusal`]): another target may still
/// serve the request. Of several, the limit that resets first is kept, the one
/// `quota::sooner_refusal` answers with. `false` when no request will settle
/// it.
pub(crate) fn note_target_refusal(
    err: &aisix_ratelimit::RateLimitError,
    layer: &'static str,
    policy: Option<(&str, &str)>,
) -> bool {
    CURRENT
        .try_with(|a| {
            let mut cell = a.lock();
            if cell.request_span.is_none() || cell.head_written {
                return false;
            }
            let reset_secs = err.detail().reset_secs;
            if cell
                .target_refusal
                .as_ref()
                .is_none_or(|kept| reset_secs < kept.reset_secs)
            {
                cell.target_refusal = Some(TargetRefusal {
                    reset_secs,
                    scope: err.scope().to_string(),
                    layer,
                    policy: policy.map(|(id, name)| (id.to_owned(), name.to_owned())),
                });
            }
            true
        })
        .unwrap_or(false)
}

/// Keep what `ModelRuntimeStatusTracker::claim_latency_probe` granted this
/// request until its handler has answered.
pub(crate) fn hold_latency_probe(request: Arc<()>) {
    let _ = CURRENT.try_with(|a| a.lock().latency_probe = Some(request));
}

/// Name what ended a request whose handler answers with a rendered response
/// and files no usage event for this failure (see [`rendered_error_source`]).
pub(crate) fn note_error_source(source: aisix_obs::ErrorSource) {
    let _ = CURRENT.try_with(|a| a.lock().noted_error_source = Some(source));
}

/// What ended a request whose emit holds only the status of a rendered
/// response (`/a2a`, `/mcp`, the discovery documents): what was noted, else
/// what its terminal usage event names, else a response the gateway wrote
/// itself.
pub(crate) fn rendered_error_source(status: u16) -> aisix_obs::ErrorSource {
    let known = CURRENT
        .try_with(|a| {
            let cell = a.lock();
            cell.noted_error_source.or_else(|| {
                cell.terminal_error
                    .as_ref()
                    .map(|(_, class, _)| crate::attempt::error_source_of_class(class))
            })
        })
        .ok()
        .flatten();
    known.unwrap_or(if (200..400).contains(&status) {
        aisix_obs::ErrorSource::None
    } else {
        aisix_obs::ErrorSource::Aisix
    })
}

/// Keep the start of a non-2xx body a route relays to its caller, for the
/// failure row of a route with no typed error to carry it. Shares the body
/// the route holds anyway, so nothing is copied.
pub(crate) fn note_relayed_error_body(body: &bytes::Bytes) {
    let kept = body.slice(
        ..body
            .len()
            .min(crate::attempt::MAX_RELAYED_ERROR_DETAIL_BYTES),
    );
    let _ = CURRENT.try_with(|a| a.lock().relayed_error_body = Some(kept));
}

/// See [`note_relayed_error_body`].
pub(crate) fn relayed_error_body() -> Option<bytes::Bytes> {
    CURRENT
        .try_with(|a| a.lock().relayed_error_body.clone())
        .ok()
        .flatten()
}

/// The `provider_request_id` of the request's terminal usage event, for a
/// line written after it on a success that has no response object of its own
/// to read one from (a token count).
pub(crate) fn terminal_provider_request_id() -> String {
    CURRENT
        .try_with(|a| a.lock().terminal_provider_request_id.clone())
        .unwrap_or_default()
}

/// Note the upstream duration of the attempt behind the request's terminal
/// usage event, when that attempt was dispatched. Called from the emission
/// chokepoint, so it is the same figure as the event's
/// `upstream_latency_ms`.
pub(crate) fn note_terminal_upstream(upstream: Duration) {
    record_e2e_upstream(|cell| cell.terminal_upstream = Some(upstream));
}

fn record_e2e_upstream(note: impl FnOnce(&mut Cell)) {
    let ready = CURRENT
        .try_with(|a| {
            let mut cell = a.lock();
            note(&mut cell);
            cell.take_e2e_upstream()
        })
        .ok()
        .flatten();
    if let Some((metrics, labels, upstream)) = ready {
        metrics.record_request_e2e_latency(
            labels.as_labels(),
            aisix_obs::LatencySide::Upstream,
            upstream,
        );
    }
}

/// Emit the deferred line of the request running on this task, if it has
/// one. Called from the terminal-usage-event chokepoint.
pub(crate) fn emit_deferred_access_log(event: &aisix_obs::UsageEvent) {
    let _ = CURRENT.try_with(|a| a.emit_deferred_access_log(event));
}

/// Note that a usage event has just left the emission chokepoint on this
/// request's own task. See [`CancelContext::emitted_any`].
pub(crate) fn note_usage_emitted(terminal: bool, attempt_index: u32) {
    with_cancel(|c| {
        c.emitted_any = true;
        c.emitted_terminal |= terminal;
        c.next_attempt_index = c.next_attempt_index.max(attempt_index.saturating_add(1));
    });
}

/// Open an upstream wait for a surface that dispatches without
/// [`crate::attempt::RoutingTelemetry`]; close it with
/// [`note_upstream_wait_end`] or [`note_upstream_first_frame`]. See
/// [`UpstreamClock`].
pub(crate) fn note_upstream_wait_begin() {
    let _ = CURRENT.try_with(|a| {
        a.response_tap.begin_attempt();
        a.lock().upstream_clock.begin(Instant::now());
    });
}

/// The response tap is cleared at each attempt start, so an in-flight
/// attempt can only observe its own upstream response.
pub(crate) fn observed_upstream_response() -> bool {
    CURRENT
        .try_with(|a| a.response_tap.has_response())
        .unwrap_or(false)
}

/// The `request-id` header the last attempt's upstream answered with.
pub(crate) fn upstream_request_id_header() -> Option<axum::http::HeaderValue> {
    CURRENT
        .try_with(|a| a.response_tap.request_id_header().clone())
        .ok()
        .flatten()
}

pub(crate) fn note_confirmed_provider_key(id: &str) {
    with_cancel(|c| c.confirmed_provider_key_id = id.to_owned());
}

pub(crate) fn confirmed_provider_key_id() -> String {
    CURRENT
        .try_with(|a| a.lock().cancel.confirmed_provider_key_id.clone())
        .unwrap_or_default()
}

pub(crate) fn attempt_used_provider_key(index: u32) -> bool {
    CURRENT
        .try_with(|a| {
            a.lock()
                .attempt_responses
                .get(&index)
                .is_some_and(|response| response.received && !response.caller_credential)
        })
        .unwrap_or(false)
}

/// The attempt in flight is answered by the gateway itself: the wait
/// [`note_attempt_started`] opened is no upstream's.
pub(crate) fn note_attempt_answered_locally() {
    let _ = CURRENT.try_with(|a| a.lock().upstream_clock.open = None);
}

/// Close the upstream wait [`note_upstream_wait_begin`] opened: the
/// upstream answered (`success`) or failed.
pub(crate) fn note_upstream_wait_end(success: bool) {
    let _ = CURRENT.try_with(|a| a.lock().upstream_clock.settle(Instant::now(), success));
}

/// The winning attempt's first streamed frame arrived. Every stream that
/// stamps `upstream_ttft_ms` calls this at the same point.
pub(crate) fn note_upstream_first_frame() {
    let _ = CURRENT.try_with(|a| a.lock().upstream_clock.first_frame(Instant::now()));
}

/// When the request arrived: the clock of every duration the gateway reports
/// for it. A handler's own first line is too late, since it runs after its
/// extractors have received the whole body.
pub(crate) fn request_started() -> Instant {
    CURRENT
        .try_with(|a| a.arrived)
        .ok()
        .flatten()
        .unwrap_or_else(Instant::now)
}

/// The duration of the attempt that began at `started` and has just been
/// answered: up to [`note_upstream_wait_end`], or [`note_upstream_stream_ended`]
/// for a stream held whole, when its handler marked it, so
/// the output guardrails it ran after the answer stay out.
pub(crate) fn answered_attempt_ms(started: Instant) -> u32 {
    let waited = CURRENT
        .try_with(|a| {
            let clock = &a.lock().upstream_clock;
            let read = clock.stream_ended;
            read.map(|ended| ended.saturating_duration_since(started))
                .or_else(|| {
                    let (_, waited) = clock.winner.filter(|_| clock.open.is_none())?;
                    Some(waited)
                })
        })
        .ok()
        .flatten();
    crate::attempt::measured_ms(waited.unwrap_or_else(|| started.elapsed()))
}

/// The winning attempt's stream was read to its end; what the gateway still
/// does with it (an output guardrail, a held release) is not the upstream's
/// time.
pub(crate) fn note_upstream_stream_ended() {
    let _ = CURRENT.try_with(|a| a.lock().upstream_clock.stream_ended = Some(Instant::now()));
}

/// The duration of the streaming attempt that began at `started`: up to
/// [`note_upstream_stream_ended`] or the end of the response, whichever came
/// first, or until now for a stream cut before both.
pub(crate) fn stream_elapsed(started: Instant) -> Duration {
    CURRENT
        .try_with(|a| {
            let cell = a.lock();
            [cell.upstream_clock.stream_ended, cell.response_over]
                .into_iter()
                .flatten()
                .min()
        })
        .ok()
        .flatten()
        .map_or_else(
            || started.elapsed(),
            |ended| ended.saturating_duration_since(started),
        )
}

/// The response ended here: what the request still runs is off the
/// connection and is not time its caller waited.
pub(crate) fn note_response_over() {
    let _ = CURRENT.try_with(|a| {
        a.lock().response_over.get_or_insert_with(Instant::now);
    });
}

/// When the response ended, for a request that goes on without it.
pub(crate) fn response_over() -> Option<Instant> {
    CURRENT.try_with(|a| a.lock().response_over).ok().flatten()
}

/// The caller's time from `started`: up to [`note_response_over`], or until
/// now for a response that is still open.
pub(crate) fn response_elapsed(started: Instant) -> Duration {
    response_over().map_or_else(
        || started.elapsed(),
        |over| over.saturating_duration_since(started),
    )
}

/// How long the request in scope has been with the gateway.
pub(crate) fn request_elapsed() -> Option<Duration> {
    CURRENT.try_with(|a| a.arrived).ok()?.map(|at| at.elapsed())
}

/// The time this request has spent waiting on upstreams so far, or `None`
/// outside a request.
pub(crate) fn upstream_wait() -> Option<Duration> {
    CURRENT
        .try_with(|a| {
            let cell = a.lock();
            (!cell.upstream_unmeasured).then(|| cell.upstream_clock.total(Instant::now()))
        })
        .ok()
        .flatten()
}

/// See [`Cell::upstream_unmeasured`].
pub(crate) fn note_upstream_wait_unmeasured() {
    let _ = CURRENT.try_with(|a| a.lock().upstream_unmeasured = true);
}

/// Capture behind a separate task-local tap for each concurrent ensemble
/// member. A streaming judge keeps the handle until its terminal emission.
pub(crate) async fn capture_subcall_response<T, E>(
    attempt_index: u32,
    streaming: bool,
    call: impl Future<Output = Result<T, E>>,
) -> Result<T, E> {
    let tap = CURRENT.try_with(|a| a.response_tap.for_subcall()).ok();
    let Some(tap) = tap else {
        return call.await;
    };
    let result = aisix_gateway::response_tap::scope(tap.clone(), call).await;
    let mut response = tap.take();
    response.headers.clear();
    response.request_id.clear();
    if !streaming && result.is_ok() {
        response.discard_success_body();
    }
    if !response.is_empty() {
        let _ = CURRENT.try_with(|a| a.lock().attempt_responses.insert(attempt_index, response));
    }
    result
}

/// What the upstream response of the attempt `attempt_index` names left —
/// the exporters' headers and the provider's request id — moved out so each
/// attempt's are reported once. An attempt the routing telemetry never
/// settled (a surface without it) takes the latest response the tap saw.
pub(crate) fn take_attempt_upstream_response(
    attempt_index: u32,
) -> aisix_gateway::UpstreamResponseCapture {
    CURRENT
        .try_with(|a| {
            let mut cell = a.lock();
            let mut response = match cell.attempt_responses.remove(&attempt_index) {
                Some(stored) => stored,
                None if cell.upstream_unmeasured
                    || (cell.attempts_settled
                        && cell.cancel.in_flight.as_ref().map(|a| a.index)
                            != Some(attempt_index)) =>
                {
                    return Default::default()
                }
                None => {
                    drop(cell);
                    a.response_tap.take()
                }
            };
            if a.response_tap.protects_output() {
                response.discard_success_body();
            }
            response
        })
        .unwrap_or_default()
}

pub(crate) fn take_in_flight_sse(
    attempt_index: u32,
) -> Option<Arc<aisix_gateway::response_tap::SseHttpTap>> {
    CURRENT
        .try_with(|a| {
            let matches = a
                .lock()
                .cancel
                .in_flight
                .as_ref()
                .is_some_and(|active| active.index == attempt_index);
            matches.then(|| a.response_tap.take().sse).flatten()
        })
        .ok()
        .flatten()
}

/// See [`CancelContext::failure_request`].
pub(crate) fn note_failure_request(content: aisix_obs::CapturedContent) {
    with_cancel(|c| c.failure_request = Some(content));
}

/// See [`CancelContext::client_error_body`].
pub(crate) fn note_client_error_body(body: String) {
    with_cancel(|c| c.client_error_body = Some(body));
}

/// The noted request body and client error body, for a failure row.
pub(crate) fn failure_notes() -> (Option<aisix_obs::CapturedContent>, Option<String>) {
    let mut notes = (None, None);
    with_cancel(|c| notes = (c.failure_request.clone(), c.client_error_body.clone()));
    notes
}

/// The streamed output captured so far, moved out (see
/// [`RequestAttribution::capture_stream_output`]); `None` when the response
/// was not a captured stream.
pub(crate) fn take_stream_output() -> Option<aisix_obs::OutputCapture> {
    CURRENT
        .try_with(|a| {
            a.lock()
                .stream_output
                .take()
                .map(aisix_obs::OutputCollector::finish)
        })
        .ok()
        .flatten()
}

/// Note the model a Responses request asks its image tool for.
pub(crate) fn note_image_tool_request(body: &serde_json::Value) {
    let model = crate::hosted_tools::image_tool_model(body).map(str::to_owned);
    let _ = CURRENT.try_with(|a| a.lock().requested_image_model = model);
}

/// Note what the image tool spent on `answer`, a Response object, for the
/// request's terminal usage event to record beside itself.
pub(crate) fn note_image_tool_usage(answer: &serde_json::Value) {
    let _ = CURRENT.try_with(|a| {
        let mut cell = a.lock();
        cell.image_tool_usage =
            crate::hosted_tools::image_tool_usage(answer, cell.requested_image_model.as_deref());
    });
}

/// Record what the image tool spent on `answer` as child events now, on the
/// key that made this one upstream call: an ensemble makes several.
pub(crate) fn record_call_image_tool_usage(
    answer: &serde_json::Value,
    requested: Option<&str>,
    provider_key_id: &str,
    caller_credential: bool,
    provider_key_tags: &aisix_core::Tags,
) {
    let _ = CURRENT.try_with(|a| {
        for usage in crate::hosted_tools::image_tool_usage(answer, requested) {
            a.internal_calls.record(usage.into_call(
                provider_key_id,
                caller_credential,
                provider_key_tags.clone(),
            ));
        }
    });
}

/// Turn what [`note_image_tool_usage`] noted into child events of the
/// request, on the provider key that answered it.
pub(crate) fn record_image_tool_usage(
    provider_key_id: &str,
    caller_credential: bool,
    provider_key_tags: &aisix_core::Tags,
) {
    let _ = CURRENT.try_with(|a| {
        for usage in std::mem::take(&mut a.lock().image_tool_usage) {
            a.internal_calls.record(usage.into_call(
                provider_key_id,
                caller_credential,
                provider_key_tags.clone(),
            ));
        }
    });
}

/// Note a buffered `/v1/responses` result as the caller receives it, for
/// the request's terminal usage event's `finish_reason`.
pub(crate) fn note_responses_result(response: &serde_json::Value) {
    note_responses_finish(aisix_obs::responses_finish_reason(response));
}

/// [`note_responses_result`] for a result already read.
pub(crate) fn note_responses_finish(finish: Option<&'static str>) {
    let _ = CURRENT.try_with(|a| {
        a.lock().responses_finish_value = Some(finish);
    });
}

/// The finish reason of this request's `/v1/responses` result, buffered or
/// streamed; `None` when the result named none (or there was none).
pub(crate) fn take_responses_finish() -> Option<&'static str> {
    CURRENT
        .try_with(|a| {
            let mut cell = a.lock();
            if let Some(buffered) = cell.responses_finish_value.take() {
                return buffered;
            }
            cell.responses_finish.as_ref().and_then(|o| o.finish())
        })
        .ok()
        .flatten()
}

/// The `attempt_index` for a row that speaks for no attempt of its own — a
/// request's synthesized terminal event, such as a failure after the winner,
/// or an ensemble's terminal event after its panel rows: the index following
/// the last one this request has already emitted, `0` when it has emitted
/// none.
///
/// The control plane counts a request by its `attempt_index = 0` row, so
/// every request must have exactly one; a synthesized row left at the
/// default `0` after attempt rows is a second one.
pub(crate) fn next_attempt_index() -> u32 {
    CURRENT
        .try_with(|a| a.lock().cancel.next_attempt_index)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(provider: &str, upstream: &str) -> Model {
        serde_json::from_value(serde_json::json!({
            "display_name": "m",
            "provider": provider,
            "model_name": upstream,
            "provider_key_id": "pk-1",
        }))
        .unwrap()
    }

    fn internal_call(model_id: &str) -> InternalCall {
        InternalCall {
            purpose: Some(aisix_obs::InternalCallPurpose::GuardrailEmbedding),
            model_id: model_id.to_string(),
            provider_key_id: "pk-embed".into(),
            ..Default::default()
        }
    }

    /// A caller that left with its answer waits for neither the rest of the
    /// upstream's stream nor the check after it.
    #[tokio::test]
    async fn a_stream_is_timed_to_its_end_or_the_response_s_whichever_came_first() {
        let pause = || tokio::time::sleep(Duration::from_millis(50));
        for response_first in [true, false] {
            scope(Arc::new(RequestAttribution::default()), async {
                let started = Instant::now();
                pause().await;
                if response_first {
                    note_response_over();
                } else {
                    note_upstream_stream_ended();
                }
                let first = started.elapsed();
                pause().await;
                if response_first {
                    note_upstream_stream_ended();
                } else {
                    note_response_over();
                }
                assert!(stream_elapsed(started) <= first);
            })
            .await;
        }
    }

    /// The two sides are read off the clock a moment apart, downstream
    /// first on some stream ends; the recorded upstream side must still
    /// never exceed the request it ran inside.
    #[tokio::test]
    async fn the_upstream_side_never_exceeds_the_downstream_side() {
        let metrics = Arc::new(aisix_obs::Metrics::new(false));
        let labels = aisix_obs::LatencyLabels {
            endpoint: "/v1/messages",
            model: "m",
            provider: "anthropic",
            status: 200,
            streaming: true,
            ..Default::default()
        };
        scope(Arc::new(RequestAttribution::default()), async {
            crate::request_metrics::record_e2e_downstream(
                &metrics,
                labels,
                Duration::from_millis(306),
            );
            note_terminal_upstream(Duration::from_millis(307));
        })
        .await;
        let text = metrics.render();
        let sum = |side: &str| -> f64 {
            text.lines()
                .find(|l| {
                    l.starts_with("aisix_request_e2e_latency_seconds_sum")
                        && l.contains(&format!("side=\"{side}\""))
                })
                .and_then(|l| l.rsplit(' ').next())
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| panic!("no {side} sum in:\n{text}"))
        };
        assert!(
            sum("upstream") <= sum("downstream"),
            "upstream {} > downstream {}",
            sum("upstream"),
            sum("downstream")
        );
    }

    /// Failed attempts count whole, the backoff between them not at all,
    /// and a streamed winner only up to its first frame.
    #[test]
    fn the_upstream_clock_counts_attempts_not_the_gaps_between_them() {
        let t0 = Instant::now();
        let ms = |n| t0 + Duration::from_millis(n);
        let mut clock = UpstreamClock::default();
        clock.begin(ms(10));
        clock.settle(ms(110), false); // failed attempt: 100ms
        clock.begin(ms(300)); // 190ms backoff in between
        clock.settle(ms(320), true); // streamed winner's head
        assert_eq!(clock.total(ms(320)), Duration::from_millis(120));
        clock.first_frame(ms(350)); // first frame 50ms after dispatch
        assert_eq!(clock.total(ms(900)), Duration::from_millis(150));
        clock.first_frame(ms(950)); // later frames change nothing
        assert_eq!(clock.total(ms(990)), Duration::from_millis(150));

        // A buffered winner keeps its whole duration; an open wait counts
        // up to now.
        let mut buffered = UpstreamClock::default();
        buffered.begin(ms(0));
        buffered.settle(ms(80), true);
        assert_eq!(buffered.total(ms(500)), Duration::from_millis(80));
        let mut open = UpstreamClock::default();
        open.begin(ms(0));
        assert_eq!(open.total(ms(40)), Duration::from_millis(40));
    }

    /// A write with no request scope must not panic — `resolve_provider_key`
    /// also runs from the background health checker.
    #[test]
    fn writes_outside_a_request_are_dropped() {
        note_requested_model("gpt-4o", "m-1");
        note_target(&model("openai", "gpt-4o"), "pk-1");
        assert!(current().is_none());
    }

    /// A gateway-owned call must retain the caller's actual target while
    /// still reaching that caller's one terminal usage event. This is the
    /// reason the detached cell shares only the internal-call ledger, not its
    /// resolved target state.
    #[tokio::test]
    async fn detached_internal_call_reaches_the_parent_ledger_once() {
        let parent = Arc::new(RequestAttribution::default());
        scope(parent.clone(), async {
            note_target(&model("anthropic", "claude-sonnet"), "pk-chat");
            detached(async {
                note_target(&model("openai", "text-embedding-3-small"), "pk-embed");
                let mut guard = begin_internal_call(internal_call("embed-model-id"));
                let call = guard.settle();
                guard.record(call);
            })
            .await;

            let target = current().expect("parent request remains in scope");
            assert_eq!(target.upstream_model, "claude-sonnet");
            assert_eq!(target.provider_key_id, "pk-chat");

            let calls = take_internal_calls();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].model_id, "embed-model-id");
            assert_eq!(calls[0].status_code, 0, "a settled call is not a cancel");
            assert!(take_internal_calls().is_empty());
        })
        .await;
    }

    /// The guard is created immediately before the upstream await. Poll this
    /// child through that point, then drop it as a cancelled handler would;
    /// the parent terminal emitter must still see the in-flight call, as a
    /// cancelled one.
    #[tokio::test]
    async fn cancelled_internal_call_reaches_the_parent_ledger() {
        let parent = Arc::new(RequestAttribution::default());
        scope(parent, async {
            let mut upstream_await = Box::pin(detached(async {
                let _call = begin_internal_call(internal_call("embed-model-id"));
                std::future::pending::<()>().await;
            }));
            std::future::poll_fn(|cx| {
                assert!(std::future::Future::poll(upstream_await.as_mut(), cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            drop(upstream_await);

            let calls = take_internal_calls();
            assert_eq!(calls.len(), 1);
            let call = &calls[0];
            assert_eq!(call.model_id, "embed-model-id");
            assert!(call.abandoned);
            assert!(call.settled_at.is_some());
            assert_eq!(call.prompt_tokens, 0);
        })
        .await;
    }

    /// Outside a request there is no parent to attach a child to.
    #[test]
    fn an_internal_call_outside_a_request_records_nothing() {
        let mut guard = begin_internal_call(internal_call("embed-model-id"));
        let call = guard.settle();
        guard.record(call);
        assert!(take_internal_calls().is_empty());
    }

    #[tokio::test]
    async fn the_last_attempted_target_is_what_a_failure_reads() {
        scope(Arc::new(RequestAttribution::default()), async {
            note_requested_model("my-group", "g-1");
            note_target(&model("openai", "gpt-4o"), "pk-openai");
            // The group fell back; the caller's error came from the second
            // target, so that is the one the terminal emit must name.
            note_target(&model("anthropic", "claude-3-5-sonnet"), "pk-anthropic");
            let r = current().expect("in scope");
            // Nothing but a cache hit writes this, so a dispatched request
            // must not look like one.
            assert_eq!(r.cache_hit_layer, None);
            assert!(AccessLogTarget::from_resolved(r.clone()).cache().is_none());
            assert_eq!(r.requested_model, "my-group");
            assert_eq!(r.provider, "anthropic");
            assert_eq!(r.upstream_model, "claude-3-5-sonnet");
            assert_eq!(r.provider_key_id, "pk-anthropic");
        })
        .await;
    }

    fn group_model() -> Model {
        serde_json::from_value(serde_json::json!({
            "display_name": "my-group",
            "routing": {
                "targets": [{"model": "a"}, {"model": "b"}],
            },
        }))
        .unwrap()
    }

    /// A cache hit on a GROUP must leave no target behind, even though the
    /// pre-flight already wrote one: a routing group with a single eligible
    /// candidate reaches `resolve_provider_key` before the cache is
    /// consulted, and that candidate did not serve the stored answer
    /// (AISIX-Cloud#1571).
    #[tokio::test]
    async fn a_group_cache_hit_erases_the_preflight_target() {
        scope(Arc::new(RequestAttribution::default()), async {
            note_requested_model("my-group", "g-1");
            note_target(&model("openai", "gpt-4o"), "pk-openai");
            note_cache_hit_entry(&group_model(), "exact");
            let r = current().expect("in scope");
            assert_eq!(r.requested_model, "my-group");
            assert_eq!(r.provider, "");
            assert_eq!(r.upstream_model, "");
            assert_eq!(r.provider_key_id, "");
            let target = AccessLogTarget::from_resolved(r);
            assert_eq!(target.upstream_model(), None);
            assert_eq!(target.provider_key_id(), None);
            // ...and the same call says WHY there is no target, for the
            // emitters that hold a `ProxyError` and never saw the cache.
            let cache = target.cache().expect("a hit was recorded");
            assert_eq!(cache.status, "hit");
            assert_eq!(cache.hit_layer, Some("exact"));
        })
        .await;
    }

    /// A direct entry keeps its own mapping across the same call: those
    /// fields are properties of the row the caller addressed, not evidence
    /// that anything was dispatched.
    #[tokio::test]
    async fn a_direct_cache_hit_keeps_the_entrys_own_mapping() {
        scope(Arc::new(RequestAttribution::default()), async {
            let direct = model("openai", "gpt-4o");
            note_requested_model("m", "m-1");
            note_cache_hit_entry(&direct, "semantic");
            let r = current().expect("in scope");
            assert_eq!(r.provider, "openai");
            assert_eq!(r.upstream_model, "gpt-4o");
            assert_eq!(r.provider_key_id, "pk-1");
            assert_eq!(r.cache_hit_layer, Some("semantic"));
        })
        .await;
    }

    struct EmitOnDrop;
    impl Drop for EmitOnDrop {
        fn drop(&mut self) {
            note_usage_emitted(true, 0);
        }
    }

    /// The double-emission interlock rests on the cell being writable for as
    /// long as the handler's own code can still run — which includes the
    /// scoped future being DROPPED, since a `Drop` emitter inside the
    /// handler runs there. tokio installs the value during that drop, so
    /// `note_usage_emitted` reaches the cell and the guard stays quiet.
    ///
    /// What the interlock covers on this side is the handler emitting on
    /// its own task and then awaiting again (a cache write, a content
    /// capture) before returning. The streaming families reach the same
    /// cell from the body phase instead — see [`sync_scope`].
    /// This test pins the drop half anyway, because it is the half nothing
    /// else would notice losing: were tokio to stop installing the value, a
    /// future `Drop` emitter would silently write nowhere and one cancelled
    /// request would report two contradicting terminal rows.
    #[tokio::test]
    async fn the_cell_is_writable_while_the_scoped_future_is_dropped() {
        let cell = Arc::new(RequestAttribution::default());
        let mut fut = Box::pin(scope(cell.clone(), async {
            let _emitter = EmitOnDrop;
            std::future::pending::<()>().await;
        }));
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        assert!(
            std::future::Future::poll(fut.as_mut(), &mut cx).is_pending(),
            "premise: the future must be parked mid-flight, not finished",
        );
        // Cancellation, exactly as axum performs it.
        drop(fut);
        assert!(
            cell.take_cancel_context().emitted_terminal,
            "a Drop-time emitter inside the handler could not reach the cell — \
             the cancel guard would now emit a second terminal event for the \
             same request",
        );
    }

    /// The caller-addressed name is the FIRST one noted: a routed request
    /// resolves its group, then each target, and the `model` label belongs
    /// to what the client asked for.
    #[tokio::test]
    async fn the_requested_model_is_not_overwritten_by_a_target() {
        scope(Arc::new(RequestAttribution::default()), async {
            note_requested_model("my-group", "g-1");
            note_requested_model("gpt-4o", "m-1");
            assert_eq!(current().unwrap().requested_model, "my-group");
            assert_eq!(current().unwrap().requested_model_id, "g-1");
            assert_eq!(requested_model_id("my-group").as_deref(), Some("g-1"));
            // A name the request never resolved borrows nothing.
            assert_eq!(requested_model_id("gpt-4o"), None);
        })
        .await;
    }

    /// An event no attempt answers for names only a dispatchable model:
    /// the addressed direct model, nothing for a group that selected no
    /// target, and the selected target once one settled.
    #[tokio::test]
    async fn an_unattempted_event_names_only_a_dispatchable_model() {
        scope(Arc::new(RequestAttribution::default()), async {
            note_requested_model("m", "m-1");
            note_resolved_entry("m-1");
            assert_eq!(unattempted_model_id("m"), "m-1");
            // A name the request never resolved borrows nothing.
            assert_eq!(unattempted_model_id("other"), "");
        })
        .await;

        scope(Arc::new(RequestAttribution::default()), async {
            // A group: `resolve_model` notes no dispatchable entry.
            note_requested_model("my-group", "g-1");
            assert_eq!(unattempted_model_id("my-group"), "");
            note_attempt_settled(&AttemptRecord {
                index: 0,
                kind: "initial",
                target_model: "gpt-4o".into(),
                target_model_id: "m-target".into(),
                provider_key_id: "pk-1".into(),
                status: 200,
                success: true,
                error_class: String::new(),
                error_message: String::new(),
                latency_ms: 5,
                dispatched: true,
                request_error: false,
            });
            // A failure after the winner settled names the winner.
            assert_eq!(unattempted_model_id("my-group"), "m-target");
        })
        .await;
    }
}
