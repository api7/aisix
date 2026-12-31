//! `/a2a/:agent` — the downstream-facing A2A gateway endpoint.
//!
//! AISIX fronts each registered A2A agent: a caller reaches an agent through
//! `/a2a/<agent>`, and its card is served (with the service URL rewritten to
//! point back at the gateway) at `/a2a/<agent>/.well-known/agent-card.json`.
//! The caller authenticates with an AISIX API key — the [`AuthenticatedKey`]
//! extractor rejects a missing or invalid key with `401` before the request
//! reaches the agent. The endpoint is rebuilt from the current configuration
//! snapshot on each request, so it always reflects the live `a2a_agents` set.
//!
//! A `message/send` (and every other JSON-RPC call) is governed by the SAME
//! pipeline as an LLM request, keyed on the caller's API key: per-agent access
//! control (the key's `allowed_agents`), rate-limit + budget (`quota::enforce`),
//! and a usage event into the shared sink. The upstream credential is held
//! gateway-side and never reaches the caller. Guardrails over A2A message
//! content run on both hooks, on the same env / api-key / team scopes an LLM
//! request resolves: the caller's message before the agent is contacted, and
//! the agent's answer to a send, a stream or a task operation before it
//! reaches the caller ([`crate::a2a_output`]). `/a2a` carries no model or
//! MCP-server id, so a guardrail attached to one of those scopes does not
//! apply here (the attachment schema says as much) — an env-wide DLP rule
//! does.
//!
//! The request body is forwarded to the upstream agent as sent unless a
//! guardrail masked it, so the caller speaks whichever A2A wire version the
//! agent is pinned to; the gateway does not translate between the 0.3 and 1.0
//! formats here.
//!
//! `message/stream` and `tasks/resubscribe` are relayed as a live SSE stream —
//! each event reaches the caller as the agent pushes it, which is the whole
//! point of those methods: an A2A task runs for minutes or hours and reports
//! progress as it goes. Those calls carry no upstream deadline for the same
//! reason (the unary `timeout_ms` would cut every long task off), so downstream
//! liveness rests on the SSE keep-alive. Their usage event and quota
//! reservation are tied to the stream's real lifetime via a drop guard, so a
//! caller that walks away mid-task is still accounted for.

use std::time::{Duration, Instant};

use aisix_a2a::{
    canonical_operation, is_stream_end, is_streaming_operation, request_text,
    upstream_from_a2a_agent, A2aBridge, A2aCallFacts, A2aError, HttpBridge, ResultText,
};
use aisix_obs::{AccessLog, CapturedContent, UsageEvent};
use axum::body::to_bytes;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;

use aisix_guardrails::Guardrail;

use crate::a2a_output::{Findings, OutputRelay, Step};
use crate::auth::AuthenticatedKey;
use crate::reject::AisixPath;
use crate::request_id::new_request_id;
use crate::state::ProxyState;

/// Bounded `model` metric label for /a2a requests — A2A has no resolved model,
/// and the agent name is a path segment (bounded by the registered set, but
/// kept as a fixed label to match the /mcp convention and #451).
const A2A_MODEL_LABEL: &str = "a2a";

/// One A2A call's protocol-level identity, read off its JSON-RPC envelopes and
/// carried to the usage emit.
///
/// [`A2aCallFacts`] keeps accumulating as responses (or stream events) arrive,
/// so the emit records the task the call ended on rather than the one it
/// started with.
struct A2aCall {
    /// The enabled agent resolved when this request began.
    metric_agent: Option<String>,
    /// The wire method exactly as the caller wrote it — unbounded, kept for
    /// forensics.
    method: String,
    /// The bounded operation that method names, for aggregation.
    operation: &'static str,
    /// The wire version the agent is pinned to (`0.3` / `1.0`).
    protocol_version: &'static str,
    facts: A2aCallFacts,
    /// How the stream behaved, for a streaming call. Left at its default for
    /// a unary one, which observes none of the stream series.
    stream: A2aStreamProgress,
    /// What was said, for token metering and opt-in content capture.
    text: A2aCallText,
    /// Guardrails that governed this call, plus the decisions they recorded.
    /// Kept on the call because a streamed emit may happen from `Drop`, long
    /// after the handler frame that resolved the chain has returned.
    applied_guardrails: Vec<aisix_core::AppliedGuardrail>,
    guardrail_audit: crate::usage_attr::GuardrailAudit,
    /// Per-detector mask counts, both hooks.
    redactions: crate::redact::RedactionCounts,
    client: crate::client_ip::ClientOrigin,
    /// When the gateway received the request — the origin of the
    /// caller-side time to first event.
    request_started: Instant,
    /// The normalised inbound client, for the by-client token series.
    client_type: String,
}

impl A2aCall {
    fn received(
        client: crate::client_ip::ClientOrigin,
        started: Instant,
        agent: Option<&str>,
    ) -> Self {
        crate::attribution::note_client_origin(&client);
        Self {
            metric_agent: agent.map(str::to_owned),
            method: String::new(),
            operation: "",
            protocol_version: "",
            facts: A2aCallFacts::default(),
            stream: A2aStreamProgress::default(),
            text: A2aCallText {
                request: String::new(),
                response: ResultText::default(),
            },
            applied_guardrails: Vec::new(),
            guardrail_audit: None,
            redactions: Default::default(),
            client,
            request_started: started,
            client_type: crate::attribution::client_type(),
        }
    }

    /// The monitor hits are left to the audit log, which holds them all.
    fn record(&mut self, found: Findings) {
        crate::redact::merge_counts(&mut self.redactions, found.redactions);
    }

    /// Read the agent's words off what the caller is handed.
    fn observe_words(&mut self, response: &serde_json::Value) {
        if meters_content(self.operation) {
            self.text
                .response
                .observe(response, crate::token_estimate::push_capped);
        }
    }
}

/// The words exchanged on one A2A call.
///
/// An agent reports no token usage — there is no `usage` block in the
/// protocol — so the only way a call can be metered at all is to count what
/// passed through. Both buffers are bounded by
/// [`crate::token_estimate::push_capped`]: a request body has no size limit by
/// default and an A2A task may stream for hours, and both are retained for the
/// life of the call. Past the bound the text becomes a prefix and the estimate
/// a lower bound, rather than the buffer growing without limit.
struct A2aCallText {
    /// The caller's message text.
    request: String,
    /// The agent's, under the protocol's own per-artifact append/replace rule.
    response: ResultText,
}

/// What a streamed A2A call did on the wire, accumulated as events pass.
///
/// A stream is the only place these can be observed: once the response head is
/// out, nothing downstream of it can say how long the first event took, how
/// many followed, or whether the caller was still there at the end.
#[derive(Default)]
struct A2aStreamProgress {
    /// Time from the call starting to the upstream's first event. `None` until
    /// one arrives — a stream that opens and produces nothing never sets it,
    /// and no figure is invented for it.
    ttfb: Option<Duration>,
    /// Time from the gateway receiving the request to that first event being
    /// handed to the caller.
    downstream_ttfb: Option<Duration>,
    /// Events relayed downstream.
    event_count: u32,
    /// Set when the upstream stream ends — exhausted with nothing held back,
    /// or faulted. Still false
    /// when the guard drops means the generator was cancelled underneath us,
    /// which is a caller that hung up mid-task.
    reached_end: bool,
}

/// Whether an operation's words are the agent GENERATING something, and so
/// worth metering and capturing.
///
/// `message/send` and `message/stream` are the two that make an agent produce.
/// Everything else reads back a task the gateway has already accounted for:
/// `tasks/get` returns the whole task on every poll and `tasks/resubscribe`
/// replays its stream from the start, so counting those would report one
/// answer as many times as a client cared to look at it.
fn meters_content(operation: &str) -> bool {
    matches!(operation, "message/send" | "message/stream")
}

/// Whether an operation answers with what an agent said: its reply, or a task
/// carrying it. A method this gateway does not know may: its answer is judged
/// by what it carries.
fn answers_with_content(operation: &str) -> bool {
    matches!(
        operation,
        "message/send"
            | "message/stream"
            | "tasks/get"
            | "tasks/list"
            | "tasks/cancel"
            | "tasks/resubscribe"
            | aisix_a2a::telemetry::UNKNOWN_OPERATION
    )
}

/// Serve a JSON-RPC request to `/a2a/:agent`. Authentication (`401`), per-agent
/// ACL (`403`), and rate-limit + budget (`429` / budget error) gate the call
/// before the request is forwarded to the upstream agent; a usage event is
/// emitted either way.
pub async fn a2a_endpoint(
    auth: AuthenticatedKey,
    AisixPath(agent): AisixPath<String>,
    State(state): State<ProxyState>,
    request: Request,
) -> Response {
    let started = crate::attribution::request_started();
    let request_id = request
        .extensions()
        .get::<crate::request_id::RequestId>()
        .map(|r| r.0.clone())
        .unwrap_or_else(new_request_id);
    // The request's trace bundle (AISIX-Cloud#1279), minted beside the id.
    let trace = request
        .extensions()
        .get::<std::sync::Arc<aisix_obs::RequestTraceBundle>>()
        .cloned();
    let api_key_id = auth.entry.id.clone();
    let http_method = request.method().clone();
    // `dispatch` takes the key by value; the terminal emit below still needs
    // the caller's team / user labels (the handle is an `Arc` clone).
    let caller_auth = auth.clone();

    let response = dispatch(auth, &agent, &state, request, &request_id, trace, started).await;

    let elapsed = started.elapsed();
    let status = response.status().as_u16();
    let streamed = crate::attribution::stream_owns_access_log();
    let a2a_upstream = crate::request_metrics::Upstream {
        provider: "a2a",
        model: A2A_MODEL_LABEL,
        stream: crate::attribution::current().is_some_and(|r| r.stream_requested),
        ..Default::default()
    };
    if streamed {
        // A streamed call ends when the agent's last event is relayed or
        // the caller walks away, both of which are below this frame and
        // minutes away. Park the line; `StreamUsageOnDrop` writes it beside
        // the usage event that already reports that ending
        // (AISIX-Cloud#1571).
        crate::attribution::defer_access_log(
            crate::attribution::PendingAccessLog::new(
                http_method.as_str(),
                "/a2a",
                &request_id,
                &api_key_id,
                started,
            )
            .with_model("a2a", ""),
            crate::request_metrics::PendingRequestMetrics::at_stream_end(
                &state,
                "/a2a",
                crate::request_metrics::Caller::new(&caller_auth),
                a2a_upstream,
                started,
            ),
        );
    } else {
        let target = crate::attribution::AccessLogTarget::current();
        crate::attribution::emit_access_log(AccessLog {
            method: http_method.as_str(),
            path: "/a2a",
            status,
            latency: elapsed,
            duration: elapsed,
            provider: Some("a2a"),
            model: None,
            upstream_model: target.upstream_model(),
            provider_key_id: target.provider_key_id(),
            api_key_id: Some(&api_key_id),
            // Counted inside `dispatch`, which hands back only a rendered
            // `Response`; filled from the request's terminal usage event
            // (`attribution::note_terminal_event`).
            prompt_tokens: None,
            completion_tokens: None,
            total_tokens: None,
            request_id: &request_id,
            // Same as `/mcp`: `dispatch` returns an already-rendered
            // `Response`, so no typed error reaches this point; the
            // request's terminal usage event names the failure on this line
            // when it is completed (`attribution::note_terminal_event`).
            error_kind: None,
            error: None,
            provider_request_id: None,
            served_by_model: None,
            routing_attempt_count: None,
            routing_fallback_count: None,
            mcp: None,
            cache: None,
            request_body_bytes: None,
            response_body_bytes: None,
        });
        crate::request_metrics::record(
            &state,
            "/a2a",
            crate::request_metrics::Caller::new(&caller_auth),
            a2a_upstream,
            status,
            crate::attribution::rendered_error_source(status),
            elapsed,
        );
    }
    response
}

async fn dispatch(
    auth: AuthenticatedKey,
    agent: &str,
    state: &ProxyState,
    request: Request,
    request_id: &str,
    trace: Option<std::sync::Arc<aisix_obs::RequestTraceBundle>>,
    request_started: Instant,
) -> Response {
    // Resolve the agent from the live snapshot. A disabled agent is treated as
    // absent — not served, same as a missing one.
    let snapshot = state.snapshot.load();
    let (parts, body) = request.into_parts();
    let active_agent = snapshot
        .a2a_agents
        .get_by_name(agent)
        .filter(|entry| entry.value.enabled);
    let mut call = A2aCall::received(
        crate::client_ip::ClientOrigin::of(&parts, state, &snapshot),
        request_started,
        active_agent.as_ref().map(|entry| entry.value.name.as_str()),
    );
    let entry = match active_agent {
        Some(entry) if auth.key().can_access_agent(agent) => Ok(entry),
        Some(_) => Err((
            StatusCode::FORBIDDEN,
            "permission_denied",
            "this key may not reach A2A agent",
        )),
        _ => Err((
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "unknown A2A agent",
        )),
    };
    let entry = match entry {
        Ok(entry) => entry,
        Err((status, class, reason)) => {
            crate::usage_attr::note_rejected_request_body(
                &snapshot,
                body,
                state.request_body_limit_bytes,
            )
            .await;
            let reply = format!("{reason}: {agent}");
            crate::usage_attr::note_client_error_body(&snapshot, || reply.clone());
            emit_a2a_usage(
                state,
                &snapshot,
                &auth,
                request_id,
                agent,
                &call,
                status.as_u16(),
                Duration::ZERO,
                trace.as_ref(),
                /* dispatched */ false,
                /* refusal */ None,
                Some(&A2aFailure {
                    class,
                    message: crate::attempt::sanitize_error_message(reason),
                    unsent: false,
                }),
            )
            .await;
            return (status, reply).into_response();
        }
    };

    let upstream = upstream_from_a2a_agent(&entry.value);

    // Resolved here rather than inside the bridge: the inbound headers exist
    // only on this side, and the same resolved set serves the buffered and the
    // streaming dispatch below.
    let forwarded = aisix_a2a::forwarded_client_headers(&entry.value, Some(&parts.headers));
    let bytes = match to_bytes(
        body,
        crate::error::body_read_cap(state.request_body_limit_bytes),
    )
    .await
    {
        Ok(bytes) => bytes,
        // Cap hit → 413 in the standard envelope, matching the
        // Content-Length middleware's answer on this route.
        Err(err) if crate::error::is_length_limit_error(&err) => {
            return crate::error::ProxyError::RequestTooLarge {
                limit_bytes: state.request_body_limit_bytes,
            }
            .into_response();
        }
        Err(_) => return (StatusCode::BAD_REQUEST, "invalid request body").into_response(),
    };
    let mut value = match serde_json::from_slice(&bytes) {
        Ok(value @ serde_json::Value::Object(_)) => value,
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                axum::Json(rpc_error(None, INVALID_REQUEST, "invalid JSON-RPC request")),
            )
                .into_response()
        }
    };
    let method = value
        .get("method")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string();
    let rpc_id = value.get("id").cloned();
    let operation = canonical_operation(&method);
    // A call with no words to capture (a task read, a cancel) reports its
    // JSON-RPC body on a failure row.
    crate::usage_attr::note_failure_request(&snapshot, || value.to_string());
    // To the request's attribution cell, so a caller that hangs up while the
    // agent is still thinking files a row naming the agent and the call
    // rather than an anonymous 499 (AISIX-Cloud#1571). Both spellings: the
    // raw method, and the canonical operation a per-operation figure groups
    // by — the completed row carries both, so this one must too.
    crate::attribution::note_a2a_call(agent, &method, operation);
    call.operation = operation;
    if is_streaming_operation(operation) {
        crate::attribution::note_stream_requested();
    }
    call.method = method;
    call.protocol_version = upstream.protocol_version.as_wire_str();
    if meters_content(operation) {
        call.text.request = request_text(&value, crate::token_estimate::push_capped);
    }
    // Read before the upstream is contacted, so a call that never lands still
    // records which task the caller was asking about.
    call.facts.observe_request(&value);

    // Input guardrails. Before the reservation, like every other surface
    // (#542): a content-policy refusal must not burn an RPM slot. This
    // endpoint used to run no chain at all, so an operator's env-wide
    // policy was a no-op the moment a caller switched from `/v1/*` to
    // `/a2a/*` with the same key.
    let context = aisix_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: "",
        model_tags: None,
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let guardrail_chain = std::sync::Arc::new(if answers_with_content(operation) {
        state.resolve_output_guardrails(&context)
    } else {
        state.resolve_guardrails(&context)
    });
    // An output row joins once the answer has been screened.
    call.applied_guardrails = guardrail_chain
        .applied()
        .iter()
        .filter(|g| g.hook != "output")
        .cloned()
        .collect();
    call.guardrail_audit = guardrail_chain.audit_log();
    if let Some(response) = guardrail_block_response(
        state,
        &snapshot,
        &auth,
        request_id,
        agent,
        &guardrail_chain,
        &mut call,
        &mut value,
        rpc_id.clone(),
        trace.as_ref(),
    )
    .await
    {
        return response;
    }

    // Reuse the LLM path's rate-limit + budget gate. The reservation is held
    // for the call and released without committing tokens: the counts this
    // endpoint reports are the gateway's own reading of the words, not an
    // agent's billed usage, so they are REPORTED but never CHARGED. Token
    // windows and token budgets therefore do not move on A2A traffic, which
    // is deliberate — inferring a spend limit from an estimate would throttle
    // callers on a number no provider ever confirmed. On 429 /
    // budget-exceeded this returns before the upstream is contacted.
    let reservation = match crate::quota::enforce(state, &snapshot, &auth, None).await {
        Ok(reservation) => reservation,
        Err(err) => {
            crate::usage_attr::note_client_error(&snapshot, &err);
            emit_a2a_usage(
                state,
                &snapshot,
                &auth,
                request_id,
                agent,
                &call,
                err.status().as_u16(),
                Duration::ZERO,
                trace.as_ref(),
                /* dispatched */ false,
                Some(&err),
                None,
            )
            .await;
            let response = err.into_response();
            return response;
        }
    };

    let request = value.to_string();
    drop(value);
    if is_streaming_operation(call.operation) {
        return dispatch_stream(
            auth,
            agent,
            state,
            &snapshot,
            request_id,
            trace.clone(),
            upstream,
            forwarded,
            request,
            call,
            rpc_id,
            reservation,
            &guardrail_chain,
        )
        .await;
    }
    let _reservation = reservation;

    let bridge = HttpBridge::new(upstream).with_forwarded_client_headers(forwarded);
    let started = Instant::now();
    crate::attribution::note_upstream_wait_begin();
    let result = bridge.send(request).await;
    crate::attribution::note_upstream_wait_end(result.is_ok());
    let latency = started.elapsed();

    match result {
        Ok(mut response_value) => {
            call.facts.observe_result(&response_value);
            let in_band = A2aFailure::in_band(&response_value);
            let mut refusal = None;
            // An error is no answer to judge, unless content comes with it.
            let judged = answers_with_content(call.operation)
                && (crate::a2a_output::has_content(&response_value)
                    || (in_band.is_none()
                        && call.operation != aisix_a2a::telemetry::UNKNOWN_OPERATION));
            if judged && guardrail_chain.runs_on_output() {
                let mut found = Findings::default();
                refusal = crate::a2a_output::screen_response(
                    &guardrail_chain,
                    &mut response_value,
                    agent,
                    &mut found,
                )
                .await
                .err();
                call.record(found);
                call.applied_guardrails = guardrail_chain.applied().to_vec();
            }
            if call.operation == "agent/getAuthenticatedExtendedCard" {
                if let Some(card) = response_value
                    .get_mut("result")
                    .and_then(serde_json::Value::as_object_mut)
                {
                    let base = gateway_base(&parts.uri, &parts.headers).unwrap_or_default();
                    rewrite_card_fields(card, &format!("{base}/a2a/{agent}"));
                }
            }
            if in_band.is_some() {
                crate::usage_attr::note_client_error_body(&snapshot, || response_value.to_string());
            }
            call.observe_words(&response_value);
            if let Some(refusal) = refusal {
                let message = refusal.to_string();
                crate::usage_attr::note_client_error_body(&snapshot, || {
                    a2a_error_envelope(rpc_id.clone(), &message).to_string()
                });
                emit_a2a_usage(
                    state,
                    &snapshot,
                    &auth,
                    request_id,
                    agent,
                    &call,
                    StatusCode::UNPROCESSABLE_ENTITY.as_u16(),
                    latency,
                    trace.as_ref(),
                    /* dispatched */ true,
                    Some(&refusal),
                    None,
                )
                .await;
                return a2a_error_response(rpc_id, StatusCode::UNPROCESSABLE_ENTITY, &message);
            }
            emit_a2a_usage(
                state,
                &snapshot,
                &auth,
                request_id,
                agent,
                &call,
                StatusCode::OK.as_u16(),
                latency,
                trace.as_ref(),
                /* dispatched */ true,
                /* refusal */ None,
                in_band.as_ref(),
            )
            .await;
            axum::Json(response_value).into_response()
        }
        Err(err) => {
            let status = a2a_error_status(&err);
            let message = err.client_message();
            tracing::warn!(agent = %agent, error = %err.diagnostic_message(), "A2A upstream call failed");
            crate::usage_attr::note_client_error_body(&snapshot, || {
                a2a_error_envelope(rpc_id.clone(), &message).to_string()
            });
            emit_a2a_usage(
                state,
                &snapshot,
                &auth,
                request_id,
                agent,
                &call,
                status.as_u16(),
                latency,
                trace.as_ref(),
                /* dispatched */ true,
                /* refusal */ None,
                Some(&A2aFailure::of(&err)),
            )
            .await;
            a2a_error_response(rpc_id, status, &message)
        }
    }
}

/// Fires the A2A usage event once a streamed call is over, and owns the
/// concurrency hold for that whole span.
///
/// Both jobs have to happen on drop rather than at the end of a loop: a caller
/// walking away mid-task drops the stream without it ever completing, and that
/// is the ordinary case for a long-running A2A task, not an edge one. Emitting
/// from `Drop` means such a call still lands in usage.
///
/// The hold is a [`StreamConcurrencyGuard`], the same type the LLM streaming
/// path uses. Releasing the reservation at handler return instead would free
/// the caller's slot the moment the response headers went out, letting a key
/// capped at N run many more than N concurrent streams — #450, on a second
/// endpoint.
struct StreamUsageOnDrop {
    state: ProxyState,
    auth: AuthenticatedKey,
    request_id: String,
    agent: String,
    /// The call's protocol identity. Its [`A2aCallFacts`] keep accumulating as
    /// events arrive, so a caller that walks away mid-task is recorded against
    /// the last state the upstream actually reported rather than an invented
    /// terminal one.
    call: A2aCall,
    started: Instant,
    /// What to record for the call. Starts at the status already sent to the
    /// caller and is downgraded if the stream later faults — once the headers
    /// are out, the usage event is the only place that can say so.
    status: u16,
    /// What faulted the stream, for that same event.
    failure: Option<A2aFailure>,
    /// The guardrail refusal that ended the stream.
    refusal: Option<crate::error::ProxyError>,
    /// The output guardrails, `None` when none reads the answer.
    output: Option<OutputRelay>,
    /// The agent's words as they arrived, kept beside `output` for the count
    /// alone.
    arrived: Option<ResultText>,
    /// The request's trace bundle (AISIX-Cloud#1279) — the Drop emit is
    /// the request's terminal emission, so it carries the terminal spans.
    trace: Option<std::sync::Arc<aisix_obs::RequestTraceBundle>>,
    _concurrency: aisix_ratelimit::StreamConcurrencyGuard,
    counted: crate::token_estimate::CountedAhead<WordsKey, A2aCounted>,
    /// Set once the call's usage is emitted, by the stream's normal end or
    /// by Drop.
    emitted: bool,
}

impl StreamUsageOnDrop {
    /// Count the call's words ahead, before the terminal event is released:
    /// an A2A client stops reading there, and the Drop that follows then
    /// emits this count instead of counting on the request worker. It
    /// answers only while the words are unchanged: the request only grows,
    /// so its length identifies it, and the response's revision changes
    /// with every update to it.
    async fn count_ahead(&mut self) {
        let text = &self.call.text;
        let withheld = self.arrived.as_ref().filter(|_| self.refusal.is_some());
        let said = withheld.unwrap_or(&text.response);
        self.counted
            .count(words_key(text, withheld), || {
                count_a2a_text(text.request.clone(), said.joined())
            })
            .await;
    }

    /// Emit the call's usage once, from the count ahead while it still
    /// fits and otherwise counting here (Drop cannot wait).
    fn emit(&mut self) {
        if std::mem::replace(&mut self.emitted, true) {
            return;
        }
        // A stream the caller abandoned mid-task is recorded as 499, the same
        // outcome the LLM streaming paths record for the same event. Only a
        // still-successful call is downgraded: a stream that already faulted
        // has a truer status than the hang-up that followed it.
        let status = if self.call.stream.reached_end || self.status != StatusCode::OK.as_u16() {
            self.status
        } else {
            crate::CLIENT_CLOSED_REQUEST
        };
        // What a refusal or a caller that hung up kept from going out, the
        // agent still said.
        let text = &self.call.text;
        let withheld = self
            .arrived
            .as_ref()
            .filter(|_| self.refusal.is_some() || !self.call.stream.reached_end);
        let said = withheld.unwrap_or(&text.response);
        let counted = self.counted.take_or(&words_key(text, withheld), || {
            count_a2a_words(&text.request, said.joined())
        });
        // It is counted, and not captured: no guardrail has passed it.
        let counted = A2aCounted {
            response_text: text.response.joined(),
            ..counted
        };
        // A stream can outlive several config generations, so the
        // end-of-stream emit reads a FRESH snapshot rather than the one the
        // request started on (#941).
        emit_a2a_usage_counted(
            &self.state,
            &self.state.snapshot.load(),
            &self.auth,
            &self.request_id,
            &self.agent,
            &self.call,
            status,
            self.started.elapsed(),
            self.trace.as_ref(),
            /* dispatched */ true,
            self.refusal.as_ref(),
            self.failure.as_ref(),
            counted,
        );
    }
}

/// What identifies the words a count was taken from: the request's length,
/// the response's revision, and whether that is the answer as it arrived.
type WordsKey = (usize, u32, bool);

fn words_key(text: &A2aCallText, withheld: Option<&ResultText>) -> WordsKey {
    (
        text.request.len(),
        withheld.unwrap_or(&text.response).revision(),
        withheld.is_some(),
    )
}

impl Drop for StreamUsageOnDrop {
    fn drop(&mut self) {
        // A panic is already unwinding; emitting here would at best double-report
        // and at worst panic again while panicking.
        if std::thread::panicking() {
            return;
        }
        self.emit();
    }
}

/// Forward a streaming JSON-RPC call as SSE, event by event.
///
/// The gateway does not buffer the task: each event the upstream pushes is
/// relayed as it arrives, which is the entire point of `message/stream` — a
/// caller watches a long-running task progress instead of waiting for it. An
/// output guardrail holds an event back only until the text it carries has
/// been judged ([`OutputRelay`]).
#[allow(clippy::too_many_arguments)]
async fn dispatch_stream(
    auth: AuthenticatedKey,
    agent: &str,
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    request_id: &str,
    trace: Option<std::sync::Arc<aisix_obs::RequestTraceBundle>>,
    upstream: aisix_a2a::A2aUpstream,
    forwarded: Vec<(HeaderName, HeaderValue)>,
    request: String,
    call: A2aCall,
    rpc_id: Option<serde_json::Value>,
    reservation: aisix_ratelimit::MultiReservation,
    guardrail_chain: &std::sync::Arc<aisix_guardrails::GuardrailChain>,
) -> Response {
    let started = Instant::now();
    let bridge = HttpBridge::new(upstream).with_forwarded_client_headers(forwarded);
    // Left open for the whole stream: `/a2a` reports the whole stream as the
    // caller's wait, and the agent is working for all of it.
    crate::attribution::note_upstream_wait_begin();
    let events = match bridge.send_stream(request).await {
        Ok(events) => events,
        // The upstream refused before any event: the headers have not gone out,
        // so this is still an ordinary error response rather than a stream.
        Err(err) => {
            let status = a2a_error_status(&err);
            let message = err.client_message();
            tracing::warn!(agent = %agent, error = %err.diagnostic_message(), "A2A upstream stream failed to open");
            crate::usage_attr::note_client_error_body(snapshot, || {
                a2a_error_envelope(rpc_id.clone(), &message).to_string()
            });
            drop(reservation);
            emit_a2a_usage(
                state,
                snapshot,
                &auth,
                request_id,
                agent,
                &call,
                status.as_u16(),
                started.elapsed(),
                trace.as_ref(),
                /* dispatched */ true,
                /* refusal */ None,
                Some(&A2aFailure::of(&err)),
            )
            .await;
            return a2a_error_response(rpc_id, status, &message);
        }
    };

    let output = OutputRelay::new(guardrail_chain, agent);
    let operation = call.operation;
    let mut guard = StreamUsageOnDrop {
        state: state.clone(),
        auth,
        request_id: request_id.to_string(),
        agent: agent.to_string(),
        call,
        started,
        status: StatusCode::OK.as_u16(),
        failure: None,
        refusal: None,
        arrived: output
            .is_some()
            .then(ResultText::default)
            .filter(|_| meters_content(operation)),
        output,
        trace,
        _concurrency: reservation.into_stream_hold(),
        counted: Default::default(),
        emitted: false,
    };
    let agent_label = agent.to_string();
    let applied = guardrail_chain.applied().to_vec();

    // Re-attach the request span: the body is polled after the request-id
    // middleware has returned, so a mid-stream failure would otherwise be
    // logged without its `request_id` and could not be joined to the rest of
    // the request (AISIX-Cloud#1060).
    let sse = crate::request_id::in_request_span(async_stream::stream! {
        let mut events = events;
        loop {
            // `ends`: a caller reads no further than what this turn hands it.
            let (mut arrived, mut broken, mut ends) = (None, None, true);
            let mut error_event = false;
            let open = match events.next().await {
                Some(Ok(value)) => {
                    // An agent goes on with a task once it is authorized.
                    if guard.call.facts.task_state == "auth-required" {
                        guard.call.stream.reached_end = false;
                    }
                    // Read the task's progress off the event on its way past.
                    guard.call.facts.observe_result(&value);
                    // An agent may refuse a streaming call with a JSON-RPC
                    // error at HTTP 200, which arrives here as a lone
                    // envelope carrying `error` instead of `result`. It is
                    // relayed, but it is not a task stream: counting it would
                    // inflate the event counter and put a near-zero
                    // observation into the time-to-first-event histogram,
                    // dragging the percentile of real streams down with it.
                    //
                    // A caller stops reading at an in-band error, as at a
                    // terminal event, and that is not abandoning the stream.
                    ends = is_stream_end(&value);
                    if let Some(failure) = A2aFailure::in_band(&value) {
                        guard.failure.get_or_insert(failure);
                        ends = true;
                        error_event = true;
                    }
                    if let Some(words) = &mut guard.arrived {
                        words.observe(&value, crate::token_estimate::push_capped);
                    }
                    if value.get("result").is_some() {
                        // The agent's own time to first byte. Stamped on the
                        // first event of any kind, matching how the LLM paths
                        // stamp TTFT, so the two figures answer the same
                        // question.
                        guard.call.stream.ttfb.get_or_insert_with(|| started.elapsed());
                    }
                    arrived = Some(value);
                    true
                }
                // The caller has the whole answer, so how the agent then
                // closed the connection changes nothing.
                Some(Err(err))
                    if guard.call.stream.reached_end
                        && guard.call.facts.task_state != "auth-required" =>
                {
                    tracing::debug!(agent = %agent_label, error = %err.diagnostic_message(), "A2A stream broke off after its last event");
                    false
                }
                Some(Err(err)) => {
                    // Mid-stream the status line is long gone, so the failure
                    // can only be told to the caller in-band. Relay it as a
                    // JSON-RPC error event and stop, rather than cutting the
                    // connection and leaving a truncated task looking complete.
                    tracing::warn!(agent = %agent_label, error = %err.diagnostic_message(), "A2A stream failed mid-flight");
                    guard.status = a2a_error_status(&err).as_u16();
                    guard.failure = Some(A2aFailure::of(&err));
                    broken = Some(a2a_error_envelope(rpc_id.clone(), &err.client_message()));
                    false
                }
                None => {
                    // Everything relayed live is with the caller already: one
                    // that leaves during the check below abandoned nothing.
                    guard.call.stream.reached_end |=
                        guard.output.as_ref().is_none_or(|relay| !relay.holds_back());
                    false
                }
            };
            let failed = guard.failure.is_some();
            let mut step = match (guard.output.as_mut(), arrived) {
                (Some(relay), Some(event)) => relay.offer(event, ends, failed).await,
                (Some(relay), None) => relay.finish(failed).await,
                (None, event) => Step { events: event.into_iter().collect(), refusal: None },
            };
            if let Some(relay) = guard.output.as_mut() {
                guard.call.record(relay.take_findings());
                if relay.ran() {
                    guard.call.applied_guardrails.clone_from(&applied);
                }
            }
            // As the caller is handed it.
            if let Some(event) = step.events.last().filter(|_| error_event) {
                crate::usage_attr::note_client_error_body(
                    &guard.state.snapshot.load(),
                    || event.to_string(),
                );
            }
            let mut last = broken;
            if let Some(refused) = step.refusal.take() {
                // The status line is out, so the event stands in for the
                // unary 422.
                let envelope = a2a_error_envelope(rpc_id.clone(), &refused.to_string());
                crate::usage_attr::note_client_error_body(
                    &guard.state.snapshot.load(),
                    || envelope.to_string(),
                );
                guard.status = StatusCode::UNPROCESSABLE_ENTITY.as_u16();
                guard.failure = None;
                guard.refusal = Some(refused);
                last = Some(envelope);
            }
            let refused = guard.refusal.is_some();
            let mut going = step.events.into_iter().peekable();
            while let Some(value) = going.next() {
                guard.call.observe_words(&value);
                if value.get("result").is_some() {
                    guard.call.stream.event_count += 1;
                    let request_started = guard.call.request_started;
                    guard
                        .call
                        .stream
                        .downstream_ttfb
                        .get_or_insert_with(|| request_started.elapsed());
                }
                // Forwarding the terminal event IS the end of the
                // response, and it has to be recorded BEFORE the yield:
                // an A2A client stops reading here, and the loop only
                // resumes when the consumer pulls again — which, for an
                // agent that leaves the connection open after finishing,
                // never happens. Marking the end at the loop exit instead
                // reported every such completed task as abandoned. The
                // words are counted ahead first, so a caller gone during
                // that count is still recorded as abandoned: the event
                // never reached it.
                if ends && last.is_none() && going.peek().is_none() {
                    guard.count_ahead().await;
                    guard.call.stream.reached_end = true;
                }
                // The parsed event is not kept while a slow caller takes it.
                let event = axum::response::sse::Event::default().data(value.to_string());
                drop(value);
                yield Ok::<_, std::convert::Infallible>(event);
            }
            if let Some(envelope) = last {
                guard.count_ahead().await;
                guard.call.stream.reached_end = true;
                yield Ok(axum::response::sse::Event::default().data(envelope.to_string()));
            }
            if refused || !open {
                break;
            }
        }
        // The upstream ran out or faulted without ever marking the stream
        // finished. Either way the caller was handed everything there was.
        guard.call.stream.reached_end = true;
        guard.count_ahead().await;
        guard.emit();
    });

    // The endpoint tail below owns this request's access-log line, and from
    // there the response is opaque — it cannot tell this stream from a
    // rendered error. Say so here, so the tail parks the line for the guard
    // above to write at the call's real end (AISIX-Cloud#1571).
    crate::attribution::note_stream_owns_access_log();

    let mut response = axum::response::Sse::new(sse);
    if let Some(interval) = crate::sse_keepalive::interval() {
        response = response.keep_alive(axum::response::sse::KeepAlive::new().interval(interval));
    }
    response.into_response()
}

/// Serve the upstream agent's card at `/a2a/:agent/.well-known/agent-card.json`,
/// rewriting its advertised service `url` to point back at this gateway so
/// callers discover the agent through `/a2a/<agent>`.
pub async fn a2a_agent_card(
    auth: AuthenticatedKey,
    AisixPath(agent): AisixPath<String>,
    State(state): State<ProxyState>,
    uri: axum::http::Uri,
    headers: HeaderMap,
    method: axum::http::Method,
    request_id: Option<axum::Extension<crate::request_id::RequestId>>,
) -> Response {
    let started = crate::attribution::request_started();
    let response = agent_card(&auth, &agent, &state, &uri, &headers).await;
    crate::reject::emit_unrouted_access_log(
        method.as_str(),
        uri.path(),
        request_id
            .as_ref()
            .map(|r| r.0 .0.as_str())
            .unwrap_or_default(),
        Some(&auth.entry.id),
        response.status().as_u16(),
        started,
    );
    crate::reject::record_undispatched(
        &state,
        uri.path(),
        crate::request_metrics::Caller::new(&auth),
        response.status().as_u16(),
        crate::attribution::rendered_error_source(response.status().as_u16()),
        started,
    );
    response
}

async fn agent_card(
    auth: &AuthenticatedKey,
    agent: &str,
    state: &ProxyState,
    uri: &axum::http::Uri,
    headers: &HeaderMap,
) -> Response {
    // Discovery files no usage row on any outcome, and it normalizes to the
    // same `/a2a` label the calls do — so it has to say so, or a caller that
    // hangs up during the card fetch below (a real upstream round trip) is
    // filed as an abandoned agent call (AISIX-Cloud#1571).
    crate::attribution::note_unmetered_route();
    let snapshot = state.snapshot.load();
    let entry = match snapshot.a2a_agents.get_by_name(agent) {
        Some(entry) if entry.value.enabled => entry,
        _ => return (StatusCode::NOT_FOUND, format!("unknown A2A agent: {agent}")).into_response(),
    };
    if !auth.key().can_access_agent(agent) {
        return (
            StatusCode::FORBIDDEN,
            format!("this key may not reach A2A agent: {agent}"),
        )
            .into_response();
    }
    // Resolved BEFORE the upstream is contacted: without a public base there is
    // no card this gateway can serve, and finding that out after the fetch only
    // wastes an upstream round trip.
    let Some(base) = gateway_base(uri, headers) else {
        tracing::warn!(
            agent = %agent,
            "cannot derive the gateway's public base for an A2A agent card; refusing to serve one"
        );
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            "cannot determine the gateway's public address for this agent card",
        )
            .into_response();
    };

    let upstream = upstream_from_a2a_agent(&entry.value);

    let bridge = HttpBridge::new(upstream).with_forwarded_client_headers(
        aisix_a2a::forwarded_client_headers(&entry.value, Some(headers)),
    );
    let mut card = match bridge.fetch_agent_card().await {
        Ok(card) => card,
        Err(err) => {
            tracing::warn!(agent = %agent, error = %err.diagnostic_message(), "A2A agent card fetch failed");
            crate::attribution::note_error_source(aisix_obs::ErrorSource::Upstream);
            return (StatusCode::BAD_GATEWAY, err.client_message().into_owned()).into_response();
        }
    };
    // Rewrite the advertised service endpoints to the gateway so downstream
    // callers route subsequent requests through `/a2a/<agent>`.
    rewrite_card_urls(&mut card, &format!("{base}/a2a/{agent}"));
    axum::Json(card).into_response()
}

/// Point every service URL the card advertises at the gateway.
///
/// The top-level `url` is what a 0.3 caller reads. A 1.0 caller instead picks
/// its endpoint out of `supportedInterfaces` (`additionalInterfaces` on a 0.3
/// card), so rewriting only the top level leaves it reading the upstream
/// address off the card and calling the agent directly — no auth, no quota, no
/// usage, and the internal address handed to the caller on the way past.
///
/// Entries are rewritten in place rather than filtered out: this gateway serves
/// JSON-RPC over HTTP only, so an entry naming a transport it does not proxy
/// now points somewhere that will reject the caller. That is the intended
/// trade — failing loudly beats silently bypassing governance.
///
/// `signatures` cover the addresses, so none of them still holds: the card is
/// served unsigned rather than with a signature that reads as tampering.
fn rewrite_card_urls(card: &mut aisix_a2a::AgentCard, gateway_url: &str) {
    card.url = gateway_url.to_string();
    rewrite_card_fields(&mut card.rest, gateway_url);
}

/// [`rewrite_card_urls`] over a card's JSON object, for the extended card an
/// agent answers a call with. A 1.0 one has no top-level `url`.
fn rewrite_card_fields(card: &mut serde_json::Map<String, serde_json::Value>, gateway_url: &str) {
    card.shift_remove("signatures");
    if let Some(url) = card.get_mut("url") {
        *url = serde_json::Value::String(gateway_url.to_string());
    }
    for key in ["supportedInterfaces", "additionalInterfaces"] {
        let Some(serde_json::Value::Array(interfaces)) = card.get_mut(key) else {
            continue;
        };
        for interface in interfaces {
            if let Some(url) = interface.get_mut("url") {
                *url = serde_json::Value::String(gateway_url.to_string());
            }
        }
    }
}

/// Reconstruct the gateway's public base (`scheme://host`) for a request: the
/// authority, and `X-Forwarded-Proto` when a proxy set it (defaulting to
/// `https`).
///
/// The authority comes from the `Host` header, falling back to the request
/// URI's own authority. HTTP/2 carries it there as the `:authority`
/// pseudo-header and sends no `Host` at all — and this listener negotiates h2
/// whenever `proxy.tls` is set, so header-only lookup finds nothing on exactly
/// the deployments most likely to be in production.
///
/// `None` means no card can be served: the caller must fail rather than hand
/// back a card still advertising the upstream's own address.
fn gateway_base(uri: &axum::http::Uri, headers: &HeaderMap) -> Option<String> {
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty())
        .or_else(|| uri.authority().map(|a| a.as_str()))?;
    let scheme = headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        // A chain of proxies lists its hops; the first is what the client used.
        .and_then(|v| v.split(',').next())
        .map(str::trim)
        .and_then(|v| {
            ["http", "https"]
                .into_iter()
                .find(|scheme| v.eq_ignore_ascii_case(scheme))
        })
        .unwrap_or("https");
    Some(format!("{scheme}://{host}"))
}

/// Map a bridge error to the client-visible HTTP status: whether the upstream
/// could not be reached or the call itself failed, the gateway surfaces it as
/// a bad gateway.
fn a2a_error_status(err: &A2aError) -> StatusCode {
    match err {
        A2aError::Connect(_)
        | A2aError::UnresolvedSecret(_)
        | A2aError::UpstreamStatus(_)
        | A2aError::Request(_) => StatusCode::BAD_GATEWAY,
    }
}

/// The class and operator-safe diagnostic for the call's usage event.
struct A2aFailure {
    class: &'static str,
    message: String,
    /// No connection was made, so the agent received none of the call.
    unsent: bool,
}

impl A2aFailure {
    /// A JSON-RPC error the agent answered inside a 200. The caller gets it as
    /// sent; the message here is fixed text, since the agent's own is not
    /// governed by the exporter's content mode.
    fn in_band(envelope: &serde_json::Value) -> Option<Self> {
        let code = envelope.get("error")?.get("code")?.as_i64()?;
        Some(Self {
            class: "upstream_in_band",
            message: format!("upstream agent returned JSON-RPC error {code}"),
            unsent: false,
        })
    }

    fn of(err: &A2aError) -> Self {
        Self {
            class: match err {
                A2aError::Connect(_) => "transport",
                A2aError::UnresolvedSecret(_) => "credential_error",
                A2aError::UpstreamStatus(_) => "upstream_status",
                A2aError::Request(_) => "upstream_decode",
            },
            message: crate::attempt::sanitize_error_message(&err.diagnostic_message()),
            unsent: err.never_connected(),
        }
    }
}

/// Screen the caller's A2A message on the input hook, masking it in place.
/// `Some(response)` = blocked, and the blocked call is recorded as an
/// undispatched usage event the way a quota refusal is.
///
/// What is read is `params.message` — the only caller-authored content the
/// protocol carries. Operations that carry no message (`tasks/get`,
/// `tasks/cancel`) still run the chain on empty text. That is the point: a
/// guardrail that decides about the CALL rather than about its words must get
/// to decide.
#[allow(clippy::too_many_arguments)]
async fn guardrail_block_response(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    request_id: &str,
    agent: &str,
    chain: &aisix_guardrails::GuardrailChain,
    call: &mut A2aCall,
    value: &mut serde_json::Value,
    rpc_id: Option<serde_json::Value>,
    trace: Option<&std::sync::Arc<aisix_obs::RequestTraceBundle>>,
) -> Option<Response> {
    if chain.is_empty() {
        return None;
    }
    let mut found = Findings::default();
    let screened = crate::a2a_output::screen_request(chain, value, agent, &mut found).await;
    // What is captured and counted is what is sent.
    crate::usage_attr::note_failure_request(snapshot, || value.to_string());
    if meters_content(call.operation) {
        call.text.request = request_text(value, crate::token_estimate::push_capped);
    }
    call.record(found);
    let refusal = screened.err()?;
    crate::usage_attr::note_client_error_body(snapshot, || {
        a2a_error_envelope(rpc_id.clone(), &refusal.to_string()).to_string()
    });
    let response = a2a_error_response(
        rpc_id,
        StatusCode::UNPROCESSABLE_ENTITY,
        &refusal.to_string(),
    );
    emit_a2a_usage(
        state,
        snapshot,
        auth,
        request_id,
        agent,
        call,
        response.status().as_u16(),
        Duration::ZERO,
        trace,
        /* dispatched */ false,
        // This IS the guardrail refusal.
        Some(&refusal),
        None,
    )
    .await;
    Some(response)
}

/// Build a JSON-RPC error envelope for a gateway-side failure, echoing the
/// request id. A2A clients expect a JSON-RPC body, so the failure surfaces as
/// an error object they can handle rather than a bare HTTP error.
fn a2a_error_response(
    id: Option<serde_json::Value>,
    status: StatusCode,
    message: &str,
) -> Response {
    (status, axum::Json(a2a_error_envelope(id, message))).into_response()
}

/// The JSON-RPC error object itself, for the streaming path — mid-stream there
/// is no status line left to carry the failure, so the same envelope has to
/// travel as an event.
fn a2a_error_envelope(id: Option<serde_json::Value>, message: &str) -> serde_json::Value {
    rpc_error(id, -32000, message)
}

/// JSON-RPC's "Invalid Request": the body is not a request object.
const INVALID_REQUEST: i32 = -32600;

fn rpc_error(id: Option<serde_json::Value>, code: i32, message: &str) -> serde_json::Value {
    serde_json::json!({
        "jsonrpc": "2.0",
        "id": id.unwrap_or(serde_json::Value::Null),
        "error": { "code": code, "message": message },
    })
}

/// Emit a usage event for a single A2A call into the same sink as LLM usage.
///
/// The event records who called which agent with which operation, which task
/// it touched, the outcome, and latency. Token counts are the gateway's own
/// reading of the words that passed through — an agent reports none of its
/// own — and are flagged `usage_estimated`.
///
/// This is the chokepoint every A2A path emits through, so the metric
/// families ride here too: a path that accounts for a call cannot skip
/// metering it.
#[allow(clippy::too_many_arguments)]
async fn emit_a2a_usage(
    state: &ProxyState,
    snap: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    request_id: &str,
    agent: &str,
    call: &A2aCall,
    status_code: u16,
    latency: Duration,
    trace: Option<&std::sync::Arc<aisix_obs::RequestTraceBundle>>,
    dispatched: bool,
    refusal: Option<&crate::error::ProxyError>,
    failure: Option<&A2aFailure>,
) {
    let counted = if failure.is_some_and(|f| f.unsent) {
        A2aCounted::default()
    } else {
        count_a2a_call(call).await
    };
    emit_a2a_usage_counted(
        state,
        snap,
        auth,
        request_id,
        agent,
        call,
        status_code,
        latency,
        trace,
        dispatched,
        refusal,
        failure,
        counted,
    );
}

/// The gateway's count of the words on one A2A call, with the agent's
/// joined text it was taken from (content capture reads it too).
#[derive(Default)]
struct A2aCounted {
    response_text: String,
    prompt_tokens: u32,
    completion_tokens: u32,
}

/// Count `call`'s words, off the request worker unless they are few. A
/// caller that hangs up while they are counted off the worker still gets
/// them on its row (see [`crate::token_estimate::run_recorded_on_cancel`]).
async fn count_a2a_call(call: &A2aCall) -> A2aCounted {
    let request = call.text.request.clone();
    let response_text = std::sync::Arc::new(call.text.response.joined());
    let counting = std::sync::Arc::clone(&response_text);
    let (prompt_tokens, completion_tokens) = crate::token_estimate::run_recorded_on_cancel(
        request.len() + response_text.len(),
        move || a2a_word_counts(&request, &counting),
        |(prompt_tokens, completion_tokens)| crate::token_estimate::CancelledUsage {
            usage: aisix_gateway::UsageStats::new(prompt_tokens, completion_tokens),
            usage_estimated: true,
            estimated_counts: aisix_obs::EstimatedCounts {
                prompt: true,
                completion: true,
            },
            answered_after_ms: None,
        },
        // A2A commits no tokens to a rate-limit window.
        || None,
    )
    .await;
    A2aCounted {
        // The count's own handle is normally gone by now; copying is only
        // the fallback for a pool thread that has not dropped it yet.
        response_text: std::sync::Arc::try_unwrap(response_text)
            .unwrap_or_else(|shared| shared.as_ref().clone()),
        prompt_tokens,
        completion_tokens,
    }
}

async fn count_a2a_text(request: String, response_text: String) -> A2aCounted {
    crate::estimate_pool::run(request.len() + response_text.len(), move || {
        count_a2a_words(&request, response_text)
    })
    .await
}

fn count_a2a_words(request: &str, response_text: String) -> A2aCounted {
    let (prompt_tokens, completion_tokens) = a2a_word_counts(request, &response_text);
    A2aCounted {
        response_text,
        prompt_tokens,
        completion_tokens,
    }
}

/// `(prompt, completion)` tokens of one call's words.
fn a2a_word_counts(request: &str, response_text: &str) -> (u32, u32) {
    // No model resolves on this endpoint, so the estimator falls back to its
    // default encoding — the same thing it does for any non-OpenAI model.
    (
        crate::token_estimate::count_text("", request),
        crate::token_estimate::count_text("", response_text),
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_a2a_usage_counted(
    state: &ProxyState,
    // The request's snapshot, loaded once by the caller (#941).
    snap: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    request_id: &str,
    agent: &str,
    call: &A2aCall,
    status_code: u16,
    latency: Duration,
    trace: Option<&std::sync::Arc<aisix_obs::RequestTraceBundle>>,
    // Whether the call reached the upstream agent — false for a quota
    // rejection, which refuses before any upstream contact.
    dispatched: bool,
    // The gateway's own refusal of the call — a guardrail block or a quota
    // rejection — named on the event like every other surface names it.
    // `/a2a` emits exactly one event per call, so this row is the only
    // place a refusal can appear to the dashboard's "Guardrail blocks"
    // view (AISIX-Cloud#1428).
    refusal: Option<&crate::error::ProxyError>,
    // The upstream agent's failure, for a call that reached it.
    failure: Option<&A2aFailure>,
    counted: A2aCounted,
) {
    let guardrail_blocked = refusal.is_some_and(crate::error::ProxyError::is_guardrail_block);
    let A2aCounted {
        response_text,
        prompt_tokens,
        completion_tokens,
    } = counted;
    let mut event = UsageEvent {
        request_id: request_id.to_string(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        api_key_id: auth.entry.id.clone(),
        status_code,
        // Single-attempt endpoint: the attempt spans the whole request, so
        // the upstream figure and what the caller waited for coincide.
        upstream_latency_ms: crate::attempt::measured_ms(latency),
        downstream_latency_ms: crate::attempt::measured_ms(latency),
        inbound_protocol: "a2a".to_string(),
        a2a_agent_name: call
            .metric_agent
            .clone()
            .unwrap_or_else(|| crate::attempt::sanitize_error_message(agent)),
        a2a_method: call.method.clone(),
        a2a_operation: call.operation.to_string(),
        a2a_protocol_version: call.protocol_version.to_string(),
        a2a_task_id: call.facts.task_id.clone(),
        a2a_context_id: call.facts.context_id.clone(),
        a2a_task_state: call.facts.task_state.to_string(),
        a2a_stream_event_count: call.stream.event_count,
        client_source_ip: call.client.source_ip.clone(),
        client_user_agent: call.client.user_agent.clone(),
        request_headers: call.client.request_headers.clone(),
        // An A2A agent reports no usage of its own, so these are the
        // gateway's own count of the words that passed through — flagged as
        // estimated, which is exactly what `usage_estimated` is for. Cost
        // stays zero: what an agent charges is not something the gateway can
        // know, and inventing a number would be worse than reporting none.
        prompt_tokens,
        completion_tokens,
        // Set on every A2A row, not only the counted ones: a zero here is
        // the gateway's own count too, so a consumer filtering for
        // provider-billed exactness must not pick these up as exact.
        usage_estimated: true,
        upstream_ttft_ms: call
            .stream
            .ttfb
            .map(crate::attempt::measured_ms)
            .unwrap_or_default(),
        guardrail_blocked,
        error_class: refusal
            .map(crate::attempt::error_class)
            .or(failure.map(|f| f.class))
            .unwrap_or_default()
            .to_string(),
        error_message: refusal
            .map(crate::attempt::gateway_error_message)
            .or(failure.map(|f| f.message.clone()))
            .unwrap_or_default(),
        applied_guardrails: call.applied_guardrails.clone(),
        redacted_entity_counts: call.redactions.clone(),
        guardrail_monitor_hits: crate::usage_attr::monitor_hits(&call.guardrail_audit),
        guardrail_enforced_hits: crate::usage_attr::enforced_hits(&call.guardrail_audit),
        guardrail_scores: crate::usage_attr::guardrail_scores(&call.guardrail_audit),
        guardrail_bypassed_reason: crate::usage_attr::bypass_reason(&call.guardrail_audit),
        ..Default::default()
    };
    crate::usage_attr::apply_caller_identity(&mut event, auth.jwt.as_ref(), &auth.caller());
    crate::usage_attr::report_findings(&mut event, true, &call.guardrail_audit);
    if let Some(agent) = call.metric_agent.as_deref() {
        state.metrics.record_a2a_call(
            aisix_obs::A2aLabels {
                agent,
                operation: call.operation,
                status: status_code,
            },
            aisix_obs::A2aCallOutcome {
                ttfb: call.stream.ttfb,
                stream_events: call.stream.event_count,
                task_state: call.facts.task_state,
            },
        );
    }
    let caller = crate::request_metrics::Caller::new(auth);
    let upstream = crate::request_metrics::Upstream {
        provider: "a2a",
        model: A2A_MODEL_LABEL,
        stream: call.stream.ttfb.is_some(),
        ..Default::default()
    };
    if let (Some(upstream_ttfb), Some(downstream_ttfb)) =
        (call.stream.ttfb, call.stream.downstream_ttfb)
    {
        crate::request_metrics::record_stream_ttft(
            state,
            "/a2a",
            caller,
            upstream,
            status_code,
            upstream_ttfb,
            downstream_ttfb,
        );
    }
    // The gateway's own count of the words, flagged `usage_estimated` on the
    // event — recorded like any estimated count chat records, and only for a
    // call the agent actually received.
    if dispatched {
        crate::request_metrics::record_usage(
            state,
            "/a2a",
            caller,
            upstream,
            crate::request_metrics::Tokens {
                input: prompt_tokens,
                output: completion_tokens,
                total: prompt_tokens.saturating_add(completion_tokens),
                client_type: &call.client_type,
                ..Default::default()
            },
        );
    }
    // As with MCP: an agent call has no model and no ProviderKey, so the
    // attribution labels are the placeholder (AISIX-Cloud#1317).
    let captured = capture_text(
        &state.snapshot.load(),
        trace.map(|trace| &**trace),
        &call.text.request,
        &response_text,
    );
    crate::usage_attr::emit_usage(
        state,
        snap,
        crate::operation::A2A,
        event,
        Default::default(),
        captured.as_ref(),
        trace,
        /* terminal */ true,
        dispatched,
    );
}

/// Opt-in content capture, on the same terms as every other endpoint: only
/// an exporter configured for full content sees the words, and they never
/// travel to the control plane — the usage event carries counts only. The
/// captured text is the message parts, not the JSON-RPC envelopes, so it
/// reads as a prompt and a completion rather than as protocol scaffolding.
fn capture_text(
    snap: &aisix_core::AisixSnapshot,
    trace: Option<&aisix_obs::RequestTraceBundle>,
    request: &str,
    response: &str,
) -> Option<CapturedContent> {
    let sampling = trace.and_then(|trace| trace.sampling());
    crate::usage_attr::content_cap_for(snap, sampling.map(std::sync::Arc::as_ref))
        .map(|cap| CapturedContent::new(request, response, cap as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_is_captured_only_for_a_request_an_exporter_records() {
        for (rate, captured) in [(0, false), (1, true)] {
            let snap = aisix_core::AisixSnapshot::new();
            let row = serde_json::json!({
                "name": "e", "kind": "otlp_http", "endpoint": "http://127.0.0.1:9",
                "content_mode": "full", "sample_rate": rate,
            });
            snap.observability_exporters
                .insert(aisix_core::ResourceEntry::new(
                    "e",
                    serde_json::from_value(row).unwrap(),
                    1,
                ));
            let trace = aisix_obs::RequestTraceBundle::new(None);
            crate::usage_attr::decide_sampling(&snap, "req", Some(&trace));
            let text = capture_text(&snap, Some(&trace), "asked", "answered");
            assert_eq!(text.is_some(), captured, "rate {rate}");
        }
    }

    #[test]
    fn error_status_maps_transport_errors_to_502() {
        assert_eq!(
            a2a_error_status(&A2aError::Connect("dns".into())),
            StatusCode::BAD_GATEWAY
        );
        assert_eq!(
            a2a_error_status(&A2aError::Request("500".into())),
            StatusCode::BAD_GATEWAY
        );
    }

    #[test]
    fn gateway_base_uses_forwarded_proto_then_defaults_https() {
        let uri = axum::http::Uri::from_static("/a2a/x/.well-known/agent-card.json");
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, "gw.example.com".parse().unwrap());
        assert_eq!(
            gateway_base(&uri, &headers).as_deref(),
            Some("https://gw.example.com")
        );
        headers.insert("x-forwarded-proto", "http".parse().unwrap());
        assert_eq!(
            gateway_base(&uri, &headers).as_deref(),
            Some("http://gw.example.com")
        );
    }

    #[test]
    fn gateway_base_falls_back_to_the_uri_authority() {
        // HTTP/2 sends no `Host` — the authority arrives as the `:authority`
        // pseudo-header, which lands on the URI. This listener negotiates h2
        // whenever `proxy.tls` is set, so a header-only lookup finds nothing
        // there and the card would otherwise be served still advertising the
        // upstream's address.
        let h2_uri = axum::http::Uri::from_static("https://gw.example.com/a2a/x");
        assert_eq!(
            gateway_base(&h2_uri, &HeaderMap::new()).as_deref(),
            Some("https://gw.example.com")
        );
        // An empty Host does not shadow a usable authority either.
        let mut empty_host = HeaderMap::new();
        empty_host.insert(header::HOST, "".parse().unwrap());
        assert_eq!(
            gateway_base(&h2_uri, &empty_host).as_deref(),
            Some("https://gw.example.com")
        );
    }

    #[test]
    fn gateway_base_is_none_without_any_authority() {
        let origin_form = axum::http::Uri::from_static("/a2a/x/.well-known/agent-card.json");
        assert_eq!(gateway_base(&origin_form, &HeaderMap::new()), None);
    }

    /// A local agent that answers `message/stream` with SSE and then keeps the
    /// connection open, so a test can drop the response mid-stream the way a
    /// caller walking away does.
    async fn spawn_open_ended_stream_agent() -> String {
        use axum::response::IntoResponse;
        let app = axum::Router::new().route(
            "/a2a",
            axum::routing::post(|| async {
                let chunks: Vec<Result<String, std::convert::Infallible>> = vec![Ok(
                    "data: {\"jsonrpc\":\"2.0\",\"result\":{\"seq\":1}}\n\n".to_string(),
                )];
                (
                    [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                    axum::body::Body::from_stream(futures::stream::iter(chunks)),
                )
                    .into_response()
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service())
                .await
                .unwrap();
        });
        format!("http://{addr}/a2a")
    }

    #[tokio::test]
    async fn a_stream_dropped_mid_flight_still_emits_usage() {
        use aisix_obs::{UsageEvent, UsageSink};

        // The drop guard is the whole reason a streamed call is accounted for:
        // a caller walking away mid-task drops the body without the stream ever
        // completing, and for a long-running A2A task that is the ordinary
        // ending, not an edge case. Without the guard the call would simply
        // never appear in usage.
        let agent_url = spawn_open_ended_stream_agent().await;
        let (tx, mut rx) = tokio::sync::mpsc::channel::<UsageEvent>(8);
        let handle = SnapshotHandle::new(snapshot_with(&agent_url, true, serde_json::json!(["*"])));
        let hub = Arc::new(aisix_gateway::Hub::new());
        let state = ProxyState::new(handle, hub, &proxy_cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let router = build_router(state);

        let response = router
            .oneshot(
                HttpRequest::post("/a2a/invoice")
                    .header("host", "gw.example.com")
                    .header("content-type", "application/json")
                    .header("authorization", format!("Bearer {TOKEN}"))
                    .body(Body::from(
                        r#"{"jsonrpc":"2.0","id":"s","method":"message/stream"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .expect("router responds");
        assert_eq!(response.status(), StatusCode::OK);

        // Never read the body — this is the client disconnecting.
        drop(response);
        // Let the dropped stream's guard run.
        tokio::task::yield_now().await;

        let event = rx
            .try_recv()
            .expect("a usage event must be emitted even when the caller never reads the stream");
        assert_eq!(event.inbound_protocol, "a2a");
        assert_eq!(event.a2a_agent_name, "invoice");
        assert_eq!(event.a2a_method, "message/stream");
        // Dropped before the body was ever polled: nothing was delivered, so
        // this is the client hanging up, not a completed call.
        assert_eq!(event.status_code, crate::CLIENT_CLOSED_REQUEST);
        // And exactly once. This guard is built OUTSIDE the stream's
        // generator, so it fires even on a body nobody polled — which is
        // the same window the request-level cancel guard covers for the
        // families whose guard is built inside one. The two must not both
        // speak: the interlock is `TelemetryBody` dropping the body inside
        // the request's attribution cell, so this emission is visible to
        // the guard that runs a moment later (AISIX-Cloud#1571).
        assert!(
            rx.try_recv().is_err(),
            "the stream's own guard already filed this call — a second row would contradict it",
        );
    }

    /// An agent that accepts the call and never answers, so a test can
    /// abandon the request while it is still in flight.
    async fn spawn_unresponsive_agent() -> String {
        let app = axum::Router::new().route(
            "/a2a",
            axum::routing::post(|| async {
                std::future::pending::<()>().await;
                axum::Json(serde_json::json!({}))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service())
                .await
                .unwrap();
        });
        format!("http://{addr}/a2a")
    }

    /// A caller that hangs up while the agent is still thinking.
    ///
    /// `/a2a` names no model, so the cancel guard used to skip it entirely:
    /// the call left a `499` access-log line and no usage row, on exactly
    /// the surface whose calls are long-running by nature. The row it files
    /// now is attributed the way this family's completed rows are — by
    /// agent and method (AISIX-Cloud#1571).
    #[tokio::test]
    async fn a_call_abandoned_while_the_agent_is_thinking_is_still_metered() {
        use aisix_obs::{UsageEvent, UsageSink};

        let agent_url = spawn_unresponsive_agent().await;
        let (tx, mut rx) = tokio::sync::mpsc::channel::<UsageEvent>(8);
        let handle = SnapshotHandle::new(snapshot_with(&agent_url, true, serde_json::json!(["*"])));
        let hub = Arc::new(aisix_gateway::Hub::new());
        let state = ProxyState::new(handle, hub, &proxy_cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let router = build_router(state);

        let outcome = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            router.oneshot(
                HttpRequest::post("/a2a/invoice")
                    .header("host", "gw.example.com")
                    .header("content-type", "application/json")
                    .header("authorization", format!("Bearer {TOKEN}"))
                    .body(Body::from(
                        r#"{"jsonrpc":"2.0","id":"s","method":"message/send"}"#,
                    ))
                    .unwrap(),
            ),
        )
        .await;
        assert!(
            outcome.is_err(),
            "the agent answered — this is not modelling a cancel",
        );

        let event = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("an abandoned A2A call emitted no usage event")
            .expect("sender dropped without sending");
        assert_eq!(event.status_code, crate::CLIENT_CLOSED_REQUEST, "{event:?}");
        assert_eq!(event.error_class, "client_disconnected", "{event:?}");
        assert_eq!(
            event.error_message,
            "client closed the request before the response head was written",
        );
        assert_eq!(event.operation, "a2a");
        assert_eq!(event.inbound_protocol, "a2a");
        assert_eq!(event.a2a_agent_name, "invoice");
        assert_eq!(event.a2a_method, "message/send");
        // The raw method is unbounded caller text; the canonical operation
        // is what a per-operation figure groups by, so a row carrying only
        // the first one falls out of every A2A breakdown.
        assert_eq!(event.a2a_operation, "message/send");
        assert_eq!(event.requested_model, "", "this surface names no model");
        assert_eq!(event.model_id, "");
        assert!(rx.try_recv().is_err(), "one call, one row");
    }

    /// An agent whose CARD fetch never answers, so a test can abandon the
    /// discovery request while it is in flight.
    async fn spawn_unresponsive_card_agent() -> String {
        let app = axum::Router::new().fallback(|| async {
            std::future::pending::<()>().await;
            axum::Json(serde_json::json!({}))
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service())
                .await
                .unwrap();
        });
        format!("http://{addr}/a2a")
    }

    /// Discovery is not a call. A caller that hangs up while the gateway is
    /// fetching the agent's card files NO usage row — the route meters
    /// nothing at any outcome, and it only reaches the cancel guard's `/a2a`
    /// surface because it normalizes to the same label the calls do.
    #[tokio::test]
    async fn an_abandoned_agent_card_fetch_is_not_metered_as_a_call() {
        use aisix_obs::{UsageEvent, UsageSink};

        let agent_url = spawn_unresponsive_card_agent().await;
        let (tx, mut rx) = tokio::sync::mpsc::channel::<UsageEvent>(8);
        let handle = SnapshotHandle::new(snapshot_with(&agent_url, true, serde_json::json!(["*"])));
        let hub = Arc::new(aisix_gateway::Hub::new());
        let state = ProxyState::new(handle, hub, &proxy_cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let router = build_router(state);

        let outcome = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            router.oneshot(
                HttpRequest::get("/a2a/invoice/.well-known/agent-card.json")
                    .header("host", "gw.example.com")
                    .header("authorization", format!("Bearer {TOKEN}"))
                    .body(Body::empty())
                    .unwrap(),
            ),
        )
        .await;
        assert!(
            outcome.is_err(),
            "the card fetch answered — this is not modelling a cancel",
        );

        assert!(
            rx.try_recv().is_err(),
            "an abandoned card fetch was filed as an abandoned agent call",
        );
    }

    /// An agent that answers `message/send` with a Task in the state the
    /// caller asked for, echoing the task and context ids it was given.
    async fn spawn_task_agent() -> String {
        let app = axum::Router::new().route(
            "/a2a",
            axum::routing::post(|body: axum::Json<serde_json::Value>| async move {
                let message = &body.0["params"]["message"];
                axum::Json(serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": body.0["id"],
                    "result": {
                        "kind": "task",
                        "id": "task-42",
                        "contextId": message["contextId"],
                        "status": {"state": "completed"},
                    }
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service())
                .await
                .unwrap();
        });
        format!("http://{addr}/a2a")
    }

    /// Drive one A2A request through the real router and return the usage
    /// event it emitted.
    async fn usage_event_for(agent_url: &str, body: serde_json::Value) -> aisix_obs::UsageEvent {
        use aisix_obs::UsageSink;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let handle = SnapshotHandle::new(snapshot_with(agent_url, true, serde_json::json!(["*"])));
        let hub = Arc::new(aisix_gateway::Hub::new());
        let state = ProxyState::new(handle, hub, &proxy_cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let response = build_router(state)
            .oneshot(
                HttpRequest::post("/a2a/invoice")
                    .header("host", "gw.example.com")
                    .header("content-type", "application/json")
                    .header("authorization", format!("Bearer {TOKEN}"))
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .expect("router responds");
        // Drain the body so a streamed response reaches its end and its
        // drop guard fires.
        let _ = axum::body::to_bytes(response.into_body(), 1_048_576).await;
        tokio::task::yield_now().await;
        rx.try_recv().expect("a usage event is emitted")
    }

    #[tokio::test]
    async fn a2a_event_carries_all_guardrail_attribution() {
        use aisix_obs::UsageSink;

        let agent_url = spawn_task_agent().await;
        let snap = snapshot_with(&agent_url, true, serde_json::json!(["*"]));
        let guardrail: aisix_core::Guardrail = serde_json::from_value(serde_json::json!({
            "name": "observe-secret",
            "enabled": true,
            "hook_point": "input",
            "enforcement_mode": "monitor",
            "kind": "keyword",
            "patterns": [{"kind": "literal", "value": "SECRET"}]
        }))
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-1-monitor", guardrail, 1));
        let enforcing: aisix_core::Guardrail = serde_json::from_value(serde_json::json!({
            "name": "enforce-secret",
            "enabled": true,
            "hook_point": "input",
            "kind": "keyword",
            "patterns": [{"kind": "literal", "value": "SECRET"}]
        }))
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-2-enforce", enforcing, 1));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = ProxyState::new(
            SnapshotHandle::new(snap),
            Arc::new(aisix_gateway::Hub::new()),
            &proxy_cfg(),
        )
        .without_cache()
        .with_usage_sink(UsageSink::new(tx));
        let response = build_router(state)
            .oneshot(
                HttpRequest::post("/a2a/invoice")
                    .header("host", "gw.example.com")
                    .header("content-type", "application/json")
                    .header("authorization", format!("Bearer {TOKEN}"))
                    .body(Body::from(
                        serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "message/send",
                            "params": {"message": {"role": "user", "parts": [
                                {"kind": "text", "text": "SECRET"}
                            ]}}
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .expect("router responds");
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let event = rx.recv().await.expect("A2A emits one terminal event");
        assert_eq!(event.applied_guardrails.len(), 2, "{event:?}");
        assert_eq!(event.applied_guardrails[0].kind, "keyword");
        assert_eq!(event.guardrail_monitor_hits.len(), 1, "{event:?}");
        assert_eq!(
            event.guardrail_monitor_hits[0].guardrail_name,
            "observe-secret"
        );
        assert_eq!(event.guardrail_enforced_hits.len(), 1, "{event:?}");
        assert_eq!(
            event.guardrail_enforced_hits[0].guardrail_name,
            "enforce-secret"
        );
        assert_eq!(event.guardrail_enforced_hits[0].action, "blocked");
        assert!(event.guardrail_blocked);
    }

    /// An agent that reports a task's progress and then keeps the stream open
    /// without ever finishing it — a long-running task the caller may leave
    /// before it settles. It emits exactly the two states below and nothing
    /// more, so what a partial reader saw is not a matter of timing.
    async fn spawn_unfinished_stream_agent() -> String {
        use axum::response::IntoResponse;
        let app = axum::Router::new().route(
            "/a2a",
            axum::routing::post(|| async {
                let chunks: Vec<Result<String, std::convert::Infallible>> =
                    ["submitted", "working"]
                        .iter()
                        .map(|state| {
                            let event = serde_json::json!({
                                "jsonrpc": "2.0",
                                "result": {
                                    "kind": "status-update",
                                    "taskId": "task-88",
                                    "status": {"state": state},
                                    "final": false,
                                },
                            });
                            Ok(format!("data: {event}\n\n"))
                        })
                        .collect();
                let body = async_stream::stream! {
                    for chunk in chunks {
                        yield chunk;
                    }
                    // Never completes: the task is still running when the
                    // caller gives up on it.
                    std::future::pending::<()>().await;
                };
                (
                    [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                    axum::body::Body::from_stream(body),
                )
                    .into_response()
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service())
                .await
                .unwrap();
        });
        format!("http://{addr}/a2a")
    }

    #[tokio::test]
    async fn a_stream_abandoned_mid_task_records_the_last_state_seen() {
        use aisix_obs::UsageSink;
        use futures::StreamExt;

        // The claim is that no terminal state is invented for a task the
        // caller stopped watching. The agent reports `submitted` then
        // `working` and never finishes, so `working` is the only honest
        // answer — and the one an operator hunting stuck tasks needs.
        let agent_url = spawn_unfinished_stream_agent().await;
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let handle = SnapshotHandle::new(snapshot_with(&agent_url, true, serde_json::json!(["*"])));
        let hub = Arc::new(aisix_gateway::Hub::new());
        let state = ProxyState::new(handle, hub, &proxy_cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let response = build_router(state)
            .oneshot(
                HttpRequest::post("/a2a/invoice")
                    .header("host", "gw.example.com")
                    .header("content-type", "application/json")
                    .header("authorization", format!("Bearer {TOKEN}"))
                    .body(Body::from(
                        r#"{"jsonrpc":"2.0","id":1,"method":"message/stream"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .expect("router responds");
        assert_eq!(response.status(), StatusCode::OK);

        // Read what the agent has sent so far, then walk away mid-task.
        let mut body = response.into_body().into_data_stream();
        let mut seen = String::new();
        while !seen.contains("working") {
            let chunk = body.next().await.expect("the relayed events arrive");
            seen.push_str(std::str::from_utf8(&chunk.expect("a readable chunk")).unwrap());
        }
        drop(body);
        tokio::task::yield_now().await;

        let event = rx
            .try_recv()
            .expect("an abandoned stream still emits usage");
        assert_eq!(event.a2a_task_id, "task-88");
        assert_eq!(event.a2a_task_state, "working");
        // A caller that hung up mid-task is not a success. Recording 200 here
        // put abandoned streams in the same bucket as completed ones, so an
        // agent nobody waits for looked perfectly healthy.
        assert_eq!(event.status_code, crate::CLIENT_CLOSED_REQUEST);
        // Only what the caller actually received is counted.
        assert_eq!(event.a2a_stream_event_count, 2);
    }

    /// An agent that finishes the task and then leaves the SSE connection
    /// open — the shape that exposes the difference between "the caller got
    /// everything" and "the upstream closed".
    async fn spawn_completed_but_open_stream_agent() -> String {
        use axum::response::IntoResponse;
        let app = axum::Router::new().route(
            "/a2a",
            axum::routing::post(|| async {
                let event = serde_json::json!({
                    "jsonrpc": "2.0",
                    "result": {
                        "kind": "status-update",
                        "taskId": "task-55",
                        "final": true,
                        "status": {"state": "completed"},
                    },
                });
                let body = async_stream::stream! {
                    yield Ok::<_, std::convert::Infallible>(format!("data: {event}\n\n"));
                    std::future::pending::<()>().await;
                };
                (
                    [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                    axum::body::Body::from_stream(body),
                )
                    .into_response()
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service())
                .await
                .unwrap();
        });
        format!("http://{addr}/a2a")
    }

    #[tokio::test]
    async fn a_completed_task_is_not_recorded_as_abandoned() {
        use aisix_obs::UsageSink;
        use futures::StreamExt;

        // An A2A client stops reading at the terminal event; the agent may
        // hold the connection open long after. Waiting for the upstream to
        // close before calling the response delivered therefore reports every
        // such COMPLETED task as a client hang-up — the exact inversion this
        // PR's 499 is supposed to prevent.
        let agent_url = spawn_completed_but_open_stream_agent().await;
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let handle = SnapshotHandle::new(snapshot_with(&agent_url, true, serde_json::json!(["*"])));
        let hub = Arc::new(aisix_gateway::Hub::new());
        let state = ProxyState::new(handle, hub, &proxy_cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let response = build_router(state)
            .oneshot(
                HttpRequest::post("/a2a/invoice")
                    .header("host", "gw.example.com")
                    .header("content-type", "application/json")
                    .header("authorization", format!("Bearer {TOKEN}"))
                    .body(Body::from(
                        r#"{"jsonrpc":"2.0","id":1,"method":"message/stream"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .expect("router responds");

        // Read exactly the terminal event, then stop — what a conforming
        // client does.
        let mut body = response.into_body().into_data_stream();
        let chunk = body.next().await.expect("the terminal event arrives");
        assert!(String::from_utf8_lossy(&chunk.unwrap()).contains("completed"));
        drop(body);
        tokio::task::yield_now().await;

        let event = rx.try_recv().expect("a usage event is emitted");
        assert_eq!(event.a2a_task_state, "completed");
        assert_eq!(
            event.status_code,
            StatusCode::OK.as_u16(),
            "a fully delivered stream is a success, not an abandoned one"
        );
    }

    #[tokio::test]
    async fn a_failed_call_still_records_the_task_it_asked_about() {
        // The upstream is unreachable, so no response ever names the task.
        // Reading the request up front is what keeps a failed `tasks/get`
        // attributable — the whole point of observing before dispatch.
        let event = usage_event_for(
            "http://127.0.0.1:1/a2a",
            serde_json::json!({
                "jsonrpc": "2.0", "id": 1, "method": "tasks/get",
                "params": {"id": "task-99"}
            }),
        )
        .await;

        assert_eq!(event.status_code, StatusCode::BAD_GATEWAY.as_u16());
        assert_eq!(event.a2a_operation, "tasks/get");
        assert_eq!(event.a2a_task_id, "task-99");
        assert_eq!(event.a2a_task_state, "", "no state may be invented");
    }

    /// An agent whose stream walks a task through several states and then
    /// ends, the way a real long-running task reports progress.
    async fn spawn_progressing_stream_agent() -> String {
        use axum::response::IntoResponse;
        let app = axum::Router::new().route(
            "/a2a",
            axum::routing::post(|| async {
                // A pause before the first event, so a time-to-first-event
                // of 0 cannot pass for one that was never stamped.
                tokio::time::sleep(Duration::from_millis(20)).await;
                let chunks: Vec<Result<String, std::convert::Infallible>> =
                    ["submitted", "working", "completed"]
                        .iter()
                        .map(|state| {
                            let event = serde_json::json!({
                                "jsonrpc": "2.0",
                                "result": {
                                    "kind": "status-update",
                                    "taskId": "task-77",
                                    "contextId": "ctx-77",
                                    "status": {"state": state},
                                },
                            });
                            Ok(format!("data: {event}\n\n"))
                        })
                        .collect();
                (
                    [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                    axum::body::Body::from_stream(futures::stream::iter(chunks)),
                )
                    .into_response()
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service())
                .await
                .unwrap();
        });
        format!("http://{addr}/a2a")
    }

    #[tokio::test]
    async fn a_stream_records_the_state_its_task_ended_in() {
        // A streamed task's outcome is only ever stated in-band, so a call
        // whose task stalled on `input-required` is indistinguishable from one
        // that completed unless the events are read on their way past.
        let event = usage_event_for(
            &spawn_progressing_stream_agent().await,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 1, "method": "SendStreamingMessage",
                "params": {"message": {"role": "user"}}
            }),
        )
        .await;

        assert_eq!(event.a2a_operation, "message/stream");
        assert_eq!(event.a2a_task_id, "task-77");
        assert_eq!(event.a2a_context_id, "ctx-77");
        assert_eq!(event.a2a_task_state, "completed");
        // A stream read to the end is a success, and every event it relayed
        // is counted.
        assert_eq!(event.status_code, StatusCode::OK.as_u16());
        assert_eq!(event.a2a_stream_event_count, 3);
        // The agent paused before speaking, so a stamped time-to-first-event
        // is non-zero — an unstamped one would also read as 0.
        assert!(
            event.upstream_ttft_ms > 0,
            "the first event's arrival must be stamped"
        );
    }

    #[tokio::test]
    async fn a_unary_call_observes_none_of_the_stream_figures() {
        // Nothing was streamed, so an event count or a time-to-first-event
        // would be a number with no referent.
        let event = usage_event_for(
            &spawn_task_agent().await,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 1, "method": "message/send",
                "params": {"message": {"role": "user", "contextId": "ctx-u"}}
            }),
        )
        .await;

        assert_eq!(event.a2a_stream_event_count, 0);
        assert_eq!(event.upstream_ttft_ms, 0);
    }

    #[tokio::test]
    async fn a_call_records_the_task_and_context_it_touched() {
        // Without these the log answers "someone called the invoice agent" and
        // nothing else — not which task it produced, nor how that task ended
        // (AISIX-Cloud#1215).
        let event = usage_event_for(
            &spawn_task_agent().await,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 1, "method": "message/send",
                "params": {"message": {"role": "user", "contextId": "ctx-7"}}
            }),
        )
        .await;

        assert_eq!(event.a2a_method, "message/send");
        assert_eq!(event.a2a_operation, "message/send");
        assert_eq!(event.a2a_task_id, "task-42");
        assert_eq!(event.a2a_context_id, "ctx-7");
        assert_eq!(event.a2a_task_state, "completed");
        // The agent fixture pins no version, so the resource default applies —
        // and it is the version the gateway announced upstream.
        assert_eq!(event.a2a_protocol_version, "1.0");
    }

    #[tokio::test]
    async fn a_call_is_metered_from_the_words_that_passed_through() {
        // An A2A agent reports no usage of its own, so a call that is not
        // counted here is not counted anywhere: every agent's spend looks
        // identical and zero.
        let event = usage_event_for(
            &spawn_task_agent().await,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 1, "method": "message/send",
                "params": {"message": {"role": "user", "parts": [{"kind": "text",
                          "text": "summarise invoice 42"}]}}
            }),
        )
        .await;

        assert!(event.prompt_tokens > 0, "the caller's words are counted");
        assert!(
            event.usage_estimated,
            "the gateway counted these, not the agent — the flag says so"
        );
    }

    /// An agent that answers at once with more text than an estimate counts
    /// inline, so the call's count goes to the estimation pool.
    async fn spawn_verbose_agent(text: String) -> String {
        let app = axum::Router::new().route(
            "/a2a",
            axum::routing::post(move |body: axum::Json<serde_json::Value>| {
                let text = text.clone();
                async move {
                    axum::Json(serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": body.0["id"],
                        "result": {
                            "kind": "message",
                            "messageId": "m-1",
                            "role": "agent",
                            "parts": [{"kind": "text", "text": text}],
                        }
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service())
                .await
                .unwrap();
        });
        format!("http://{addr}/a2a")
    }

    /// The agent answered, and the caller hung up while the gateway was
    /// still counting the answer's words on the estimation pool. The row the
    /// cancel guard files must bill those words, not read zero tokens.
    #[tokio::test]
    async fn a_call_abandoned_while_its_words_are_counted_still_bills_them() {
        use aisix_obs::{UsageEvent, UsageSink};

        let text = "word ".repeat(5_000);
        let agent_url = spawn_verbose_agent(text.clone()).await;
        let (tx, mut rx) = tokio::sync::mpsc::channel::<UsageEvent>(8);
        let handle = SnapshotHandle::new(snapshot_with(&agent_url, true, serde_json::json!(["*"])));
        let hub = Arc::new(aisix_gateway::Hub::new());
        let state = ProxyState::new(handle, hub, &proxy_cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let router = build_router(state);

        let held = crate::estimate_pool::hold_every_slot().await;
        let outcome = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            router.oneshot(
                HttpRequest::post("/a2a/invoice")
                    .header("host", "gw.example.com")
                    .header("content-type", "application/json")
                    .header("authorization", format!("Bearer {TOKEN}"))
                    .body(Body::from(
                        r#"{"jsonrpc":"2.0","id":"s","method":"message/send"}"#,
                    ))
                    .unwrap(),
            ),
        )
        .await;
        // The pool is shared with every other test in this binary: free it
        // as soon as the request is gone.
        drop(held);
        assert!(
            outcome.is_err(),
            "the call finished — its count never waited for the pool",
        );

        let event = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("an abandoned A2A call emitted no usage event")
            .expect("sender dropped without sending");
        assert_eq!(event.status_code, crate::CLIENT_CLOSED_REQUEST, "{event:?}");
        assert_eq!(event.error_class, "client_disconnected", "{event:?}");
        // 5000 words, about one token each.
        assert!(event.completion_tokens >= 4_900, "{event:?}");
        assert!(event.usage_estimated, "{event:?}");
        assert!(rx.try_recv().is_err(), "one call, one row");
    }

    /// An agent that answers with words rather than a bare task record.
    async fn spawn_talking_agent() -> String {
        let app = axum::Router::new().route(
            "/a2a",
            axum::routing::post(|body: axum::Json<serde_json::Value>| async move {
                axum::Json(serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": body.0["id"],
                    "result": {
                        "kind": "message",
                        "messageId": "m-1",
                        "role": "agent",
                        "parts": [{"kind": "text", "text": "The invoice totals four hundred."}],
                    }
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service())
                .await
                .unwrap();
        });
        format!("http://{addr}/a2a")
    }

    #[tokio::test]
    async fn the_agents_own_words_are_counted_too() {
        // Prompt-side only would report every agent as producing nothing.
        let event = usage_event_for(
            &spawn_talking_agent().await,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 1, "method": "message/send",
                "params": {"message": {"role": "user", "parts": [{"text": "how much?"}]}}
            }),
        )
        .await;

        assert!(event.prompt_tokens > 0);
        assert!(event.completion_tokens > 0, "the agent's reply is counted");
        assert!(event.usage_estimated);
    }

    #[tokio::test]
    async fn a_call_with_nothing_to_count_reports_no_tokens() {
        // A task lookup carries no words at all. Reporting a token count for
        // it would be inventing one.
        let event = usage_event_for(
            &spawn_task_agent().await,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"id": "t-1"}
            }),
        )
        .await;

        assert_eq!(event.prompt_tokens, 0);
        assert_eq!(event.completion_tokens, 0);
        // The flag rides every A2A row, zero included: the zero is the
        // gateway's own count too, and a consumer filtering for
        // provider-billed exactness must not mistake it for one.
        assert!(event.usage_estimated);
    }

    #[tokio::test]
    async fn reading_a_task_back_does_not_re_meter_its_answer() {
        // `tasks/get` returns the whole task on every poll. Counting it would
        // let a client polling a long task report one answer as many times as
        // it cared to look, swamping the per-agent figures this exists for.
        let event = usage_event_for(
            &spawn_talking_agent().await,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"id": "t-1"}
            }),
        )
        .await;

        assert_eq!(event.a2a_operation, "tasks/get");
        assert_eq!(
            event.completion_tokens, 0,
            "a read re-states an answer already counted"
        );
    }

    #[tokio::test]
    async fn a_1_0_caller_aggregates_with_its_0_3_twin() {
        // `SendMessage` and `message/send` are one operation. A gateway may
        // front agents on both versions at once, so without canonicalisation
        // every per-operation figure is silently split in two.
        let event = usage_event_for(
            &spawn_task_agent().await,
            serde_json::json!({
                "jsonrpc": "2.0", "id": 1, "method": "SendMessage",
                "params": {"message": {"role": "user", "contextId": "ctx-8"}}
            }),
        )
        .await;

        assert_eq!(event.a2a_method, "SendMessage", "the raw value is kept");
        assert_eq!(event.a2a_operation, "message/send");
    }

    #[tokio::test]
    async fn an_unrecognised_method_is_bounded_in_the_event() {
        // The method is caller-chosen, so it must never reach an aggregated
        // position unbounded.
        let event = usage_event_for(
            &spawn_task_agent().await,
            serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "vendor/doWhatever"}),
        )
        .await;

        assert_eq!(event.a2a_method, "vendor/doWhatever");
        assert_eq!(event.a2a_operation, "unknown");
    }

    #[test]
    fn streaming_methods_are_recognised_in_both_spellings() {
        // The body is forwarded verbatim, so the caller uses whichever spelling
        // its wire version defines. Missing one spelling would silently route a
        // 1.0 caller's stream through the buffering path.
        for method in [
            "message/stream",
            "SendStreamingMessage",
            "tasks/resubscribe",
            "SubscribeToTask",
        ] {
            assert!(
                is_streaming_operation(canonical_operation(method)),
                "{method} must stream"
            );
        }
        for method in [
            "message/send",
            "SendMessage",
            "tasks/get",
            "GetTask",
            "tasks/cancel",
            "agent/getAuthenticatedExtendedCard",
            "",
        ] {
            assert!(
                !is_streaming_operation(canonical_operation(method)),
                "{method} must not stream"
            );
        }
    }

    #[test]
    fn card_rewrite_leaves_no_upstream_url_for_a_caller_to_follow() {
        // Only the top-level `url` used to be rewritten. A 1.0 caller reads its
        // endpoint out of `supportedInterfaces` instead, so it went straight to
        // the upstream — past auth, quota and usage — and read the internal
        // address off the card on the way (#911).
        let mut card: aisix_a2a::AgentCard = serde_json::from_str(
            r#"{
                "name": "Agent",
                "url": "https://internal.upstream/a2a",
                "supportedInterfaces": [
                    {"url": "https://internal.upstream/a2a", "protocolBinding": "JSONRPC"},
                    {"url": "https://internal.upstream/grpc", "protocolBinding": "GRPC"}
                ],
                "additionalInterfaces": [
                    {"url": "https://internal.upstream/rest", "transport": "HTTP+JSON"}
                ],
                "skills": [{"id": "s1"}]
            }"#,
        )
        .unwrap();

        rewrite_card_urls(&mut card, "https://gw.example.com/a2a/billing");

        let served = serde_json::to_string(&card).unwrap();
        assert!(
            !served.contains("internal.upstream"),
            "no upstream address may survive anywhere in the served card:\n{served}"
        );
        assert_eq!(card.url, "https://gw.example.com/a2a/billing");
        for key in ["supportedInterfaces", "additionalInterfaces"] {
            for interface in card.rest[key].as_array().unwrap() {
                assert_eq!(interface["url"], "https://gw.example.com/a2a/billing");
            }
        }
        // Everything the gateway does not own is passed through untouched.
        assert_eq!(card.rest["skills"][0]["id"], "s1");
        assert_eq!(
            card.rest["supportedInterfaces"][1]["protocolBinding"],
            "GRPC"
        );
    }

    // ---- endpoint integration tests: drive the real router via oneshot ----
    use crate::build_router;
    use aisix_core::{A2aAgent, AisixSnapshot, ApiKey, ProxyConfig, ResourceEntry, SnapshotHandle};
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use std::sync::Arc;
    use tower::ServiceExt;

    const TOKEN: &str = "sk-a2a-endpoint-test";

    fn proxy_cfg() -> ProxyConfig {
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

    /// Snapshot with one API key (granting `allowed_agents`, or none when
    /// `allowed_agents` is `null`) and one `invoice` agent at `agent_url`.
    fn snapshot_with(
        agent_url: &str,
        enabled: bool,
        allowed_agents: serde_json::Value,
    ) -> AisixSnapshot {
        let mut key = serde_json::json!({
            "key_hash": ApiKey::hash_bearer(TOKEN),
            "allowed_models": ["*"],
        });
        if !allowed_agents.is_null() {
            key["allowed_agents"] = allowed_agents;
        }
        let apikey: ApiKey = serde_json::from_value(key).expect("valid apikey");
        let agent: A2aAgent = serde_json::from_value(serde_json::json!({
            "name": "invoice",
            "url": agent_url,
            "enabled": enabled,
        }))
        .expect("valid a2a agent");

        let snap = AisixSnapshot::new();
        snap.apikeys.insert(ResourceEntry::new("ak-1", apikey, 1));
        snap.a2a_agents.insert(ResourceEntry::new("ag-1", agent, 1));
        snap
    }

    fn router_with(snap: AisixSnapshot) -> axum::Router {
        let handle = SnapshotHandle::new(snap);
        let hub = Arc::new(aisix_gateway::Hub::new());
        build_router(ProxyState::new(handle, hub, &proxy_cfg()).without_cache())
    }

    fn a2a_post(agent: &str, auth: bool) -> HttpRequest<Body> {
        let body = serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "message/send"});
        let mut b = HttpRequest::post(format!("/a2a/{agent}"))
            .header("host", "a2a.aisix.example.com")
            .header("content-type", "application/json");
        if auth {
            b = b.header("authorization", format!("Bearer {TOKEN}"));
        }
        b.body(Body::from(body.to_string())).unwrap()
    }

    #[tokio::test]
    async fn chunked_oversized_body_returns_enveloped_413() {
        // Same contract as /mcp: a chunked body over the cap surfaces as
        // the enveloped 413 from the handler's capped read, not the old
        // bare 400.
        let app = router_with(snapshot_with(
            "http://127.0.0.1:1/a2a",
            true,
            serde_json::json!(["invoice"]),
        ));
        let chunk = vec![b'a'; 200 * 1024];
        let stream =
            futures::stream::iter((0..10).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let req = HttpRequest::post("/a2a/invoice")
            .header("host", "a2a.aisix.example.com")
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {TOKEN}"))
            .body(Body::from_stream(stream))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body = axum::body::to_bytes(resp.into_body(), 64 * 1024)
            .await
            .expect("read body");
        let v: serde_json::Value =
            serde_json::from_slice(&body).expect("413 must carry the JSON envelope");
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    async fn endpoint_denies_key_without_allowed_agents_403() {
        // Unreachable upstream on purpose: the ACL must reject BEFORE any
        // upstream call is made.
        let app = router_with(snapshot_with(
            "http://127.0.0.1:1/a2a",
            true,
            serde_json::Value::Null,
        ));
        let resp = app.oneshot(a2a_post("invoice", true)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn endpoint_disabled_agent_is_404() {
        let app = router_with(snapshot_with(
            "http://127.0.0.1:1/a2a",
            false,
            serde_json::json!(["*"]),
        ));
        let resp = app.oneshot(a2a_post("invoice", true)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn endpoint_unknown_agent_is_404() {
        let app = router_with(snapshot_with(
            "http://127.0.0.1:1/a2a",
            true,
            serde_json::json!(["*"]),
        ));
        let resp = app.oneshot(a2a_post("does-not-exist", true)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn endpoint_missing_key_is_401() {
        let app = router_with(snapshot_with(
            "http://127.0.0.1:1/a2a",
            true,
            serde_json::json!(["*"]),
        ));
        let resp = app.oneshot(a2a_post("invoice", false)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    /// A stub upstream that serves an agent card advertising an internal URL.
    async fn spawn_card_stub() -> std::net::SocketAddr {
        let app = axum::Router::new().route(
            "/.well-known/agent-card.json",
            axum::routing::get(|| async {
                axum::Json(serde_json::json!({
                    "name": "Invoice Agent",
                    "url": "https://upstream.internal/a2a",
                    "version": "2.1.0",
                    "skills": [{"id": "extract"}]
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app.into_make_service())
                .await
                .unwrap();
        });
        addr
    }

    #[tokio::test]
    async fn endpoint_rewrites_agent_card_url_to_gateway() {
        let addr = spawn_card_stub().await;
        let app = router_with(snapshot_with(
            &format!("http://{addr}/a2a"),
            true,
            serde_json::json!(["*"]),
        ));
        let req = HttpRequest::get("/a2a/invoice/.well-known/agent-card.json")
            .header("host", "a2a.aisix.example.com")
            .header("authorization", format!("Bearer {TOKEN}"))
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1_048_576)
            .await
            .unwrap();
        let card: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        // The advertised service URL is rewritten to the gateway; the caller's
        // Host is reflected and every other card field is preserved.
        assert_eq!(card["url"], "https://a2a.aisix.example.com/a2a/invoice");
        assert_eq!(card["name"], "Invoice Agent");
        assert_eq!(card["version"], "2.1.0");
        assert_eq!(card["skills"][0]["id"], "extract");
    }

    /// A streamed `/a2a` call writes ONE access-log line, at the task's end
    /// rather than when the head went out, so each of the three endings
    /// reports its own outcome (AISIX-Cloud#1571). The tail that writes this
    /// family's line sees only an opaque `Response`, so the streaming branch
    /// tells it to park the line instead.
    ///
    /// `downstream_latency_ms` is deliberately NOT asserted to be a time-to-first-event
    /// here: an agent's stream of task updates is the call's product rather
    /// than a delivery mechanism, so `/a2a` records the WHOLE stream as what
    /// the caller waited for — and the line reports the same figure its
    /// usage event does.
    #[tokio::test]
    async fn a_streamed_call_writes_one_line_per_stream_ending() {
        let agent_url = spawn_progressing_stream_agent().await;
        let handle = SnapshotHandle::new(snapshot_with(&agent_url, true, serde_json::json!(["*"])));
        let hub = Arc::new(aisix_gateway::Hub::new());
        let state = ProxyState::new(handle, hub, &proxy_cfg()).without_cache();
        let metrics = state.metrics.clone();
        let router = build_router(state);

        let endings = crate::test_log::three_stream_endings(router, || {
            HttpRequest::post("/a2a/invoice")
                .header("host", "gw.example.com")
                .header("content-type", "application/json")
                .header("authorization", format!("Bearer {TOKEN}"))
                .body(Body::from(
                    r#"{"jsonrpc":"2.0","id":"s","method":"message/stream"}"#,
                ))
                .unwrap()
        })
        .await;
        crate::test_log::assert_one_line_per_ending(&endings, "/a2a", "ak-1");
        crate::test_log::assert_request_families_follow_the_endings(&metrics, "/a2a", false);
        assert_eq!(
            endings.delivered.field("provider").as_deref(),
            Some("a2a"),
            "the line must keep naming the family it belongs to",
        );
    }
}
