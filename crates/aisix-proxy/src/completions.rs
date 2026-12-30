//! `POST /v1/completions` — OpenAI-compatible legacy text completions.
//!
//! This endpoint is a thin passthrough to the provider's `/completions`
//! surface. The upstream `model` field is rewritten to the provider's own
//! model id, `stream: true` is refused, and everything else in the request
//! body is forwarded verbatim.
//!
//! Flow:
//! 1. [`AuthenticatedKey`] extractor — 401 if auth fails.
//! 2. Parse the body as a JSON object.
//! 3. Validate `model` is present.
//! 4. Resolve model name → `Model` in snapshot → 404 if absent.
//! 5. Check `allowed_models` → 403 if denied.
//! 6. Refuse `stream: true` → 400, before any upstream call (#1093).
//! 7. Look up Bridge on Hub → 503 if not registered.
//! 8. Call `bridge.complete(body, ctx)` → JSON response.
//! 9. Providers that don't support completions return 501.

use aisix_core::AppliedGuardrail;
use aisix_gateway::{BridgeCapability, BridgeError, ChatResponse, FinishReason, UsageStats};
use aisix_obs::{content_capture_cap, AccessLog, CapturedContent, UsageEvent};
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::Value;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::{not_implemented_response, ProxyError};
use crate::state::ProxyState;

/// Per-request payload from a successful dispatch — carries the
/// response + provider + the bits the handler needs to emit a
/// UsageEvent on the success path (#403).
struct CompletionDispatchSuccess {
    response: Response,
    provider: String,
    /// UUID of the resolved Model row — required for UsageEvent
    /// `model_id`. Always populated on every success arm (including
    /// the 501 NotImplemented branch where no upstream call
    /// happened); every arm emits a usage event.
    model_id: String,
    /// Resolved ProviderKey UUID — feeds per-PK telemetry attribution
    /// (AISIX-Cloud#867 parity).
    provider_key_id: String,
    /// Provider-side model name, for the `upstream_model` metric label
    /// (AISIX-Cloud#1234 parity with chat / messages / responses).
    upstream_model: String,
    /// The guardrails attached to this request, including a request that
    /// ends on the provider-unsupported branch after screening ran.
    applied_guardrails: Vec<AppliedGuardrail>,
    /// What the answer says of itself. Empty on the 501 NotImplemented path
    /// (no upstream call).
    answer: AnswerIdentity,
    /// Upstream-reported token counts. `None` on the 501
    /// NotImplemented path (provider doesn't support completions)
    /// or on a 200 with no `usage` block (rare edge). Those paths emit a
    /// zero-token event.
    usage: Option<CompletionUsage>,
    /// Whether the request reached the provider. False only for the 501
    /// provider-unsupported branch.
    upstream_called: bool,
    /// Per-detector PII mask counts (#932), input + output merged.
    /// Attached to the emitted UsageEvent. Empty = no redaction.
    redactions: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations (AISIX-Cloud#562), input +
    /// output merged. Attached to the emitted UsageEvent.
    monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// True when the response leg was blocked by an OUTPUT guardrail
    /// AFTER the upstream billed for it (#911 [23]). The response body is
    /// the redacted 422, but `usage` still carries the billed counts so
    /// the UsageEvent (marked `guardrail_blocked`) keeps cp-api's budget
    /// ledger + /logs from under-reporting spend the provider charged for
    /// — the output analog of chat.rs's UpstreamCharge / responses.rs #543.
    guardrail_blocked: bool,
    /// The refusal's own text, from [`crate::attempt::gateway_error_message`],
    /// so the usage event names the block the way an input refusal does.
    /// Empty when nothing was blocked.
    guardrail_block_message: String,
    /// What the provider reported when it broke off mid-answer; `usage` is
    /// what it billed for the part it generated.
    failure: Option<BridgeError>,
    /// Captured request/response content for content-capturing exporters
    /// (AISIX-Cloud#947). `Some` only when an enabled exporter opted into
    /// `content_mode = full`; threaded to `fan_out` via the handler's emit,
    /// never to the CP sink.
    captured_content: Option<CapturedContent>,
}

/// Subset of the OpenAI legacy /v1/completions response `usage`
/// block surfaced for telemetry. Field naming mirrors the wire:
/// `prompt_tokens` + `completion_tokens` are both present (unlike
/// embeddings which has only prompt_tokens). Source:
/// <https://platform.openai.com/docs/api-reference/completions/object>
#[derive(Default)]
struct CompletionUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
    /// Which of the two counts above the upstream reported.
    usage_reported: aisix_gateway::ReportedCounts,
    estimated_counts: aisix_obs::EstimatedCounts,
    /// `prompt_tokens_details.cached_tokens` — the upstream prompt-cache
    /// hits, already counted INSIDE `prompt_tokens` (AISIX-Cloud#1404).
    /// Reported by this endpoint for the same providers that report it
    /// on `/v1/chat/completions`; 0 when the upstream omits it, never
    /// inferred.
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    /// `cache_write_tokens` split by cache retention, when reported.
    cache_write_ttl: aisix_gateway::CacheCreationTtl,
    modality: aisix_gateway::ModalityTokens,
    /// `completion_tokens_details.reasoning_tokens` and `total_tokens`,
    /// recorded exactly as `/v1/chat/completions` records them; 0 when the
    /// upstream omits them.
    reasoning_tokens: u32,
    upstream_total_tokens: u32,
    /// True when any counter was filled by the local estimator because
    /// the upstream reported no usage (AISIX-Cloud#1074).
    usage_estimated: bool,
}

pub async fn completions(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    // Result-wrapped so an extractor-layer 413 (chunked body over the
    // cap) maps to the OpenAI envelope instead of axum's stock
    // text/plain rejection — same discriminate-then-map pattern as
    // chat.rs / messages.rs.
    body: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let started = crate::attribution::request_started();
    let Json(body) = match body {
        Ok(json) => json,
        // Answer through `reject` so the refusal still produces the access
        // log line + request metrics the handler tail emits for a served
        // request — the tail it never reaches.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/completions",
                &client.request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::OpenAi,
                crate::error::proxy_error_from_json_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };
    let request_id = client.request_id.clone();
    crate::span_facts::note_request(
        &client,
        body.as_object()
            .map(aisix_obs::GenAiRequestParams::from_openai_completions),
    );
    let api_key_id = auth.entry.id.clone();
    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();
    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();

    // See `embeddings`: the handle is filled inside `dispatch` so the
    // failure branch — where a guardrail block lands — stamps the enforced
    // hits too (AISIX-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();
    match dispatch(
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
            let elapsed = started.elapsed();
            // Audit MEDIUM-2 on PR #426: use the actual response
            // status, not a hardcoded 200. The 501 NotImplemented
            // branch returns `Ok(success)` with a 501 response —
            // logging status=200 there made it impossible for
            // operators to distinguish real successes from "provider
            // does not support completions". Matches the convention
            // PR #404 (responses) and PR #405 (rerank) adopted.
            let status = success.response.status().as_u16();
            let failure = success.failure.clone().map(ProxyError::Bridge);
            emit_access_log(
                &model_name,
                &success.provider,
                &api_key_id,
                status,
                elapsed,
                &request_id,
                Some(success.answer.provider_request_id.as_str()),
                &routing,
                failure.as_ref(),
            );
            // One ProviderKey lookup for the metric emit + the usage event
            // below (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            crate::request_metrics::record(
                &state,
                "/v1/completions",
                crate::request_metrics::Caller::new(&auth),
                crate::request_metrics::Upstream {
                    provider: &success.provider,
                    model: &model_name,
                    upstream_model: &success.upstream_model,
                    pk: pk.labels(),
                    is_fallback: routing.fallback_count() > 0,
                    ..Default::default()
                },
                status,
                match &failure {
                    Some(error) => crate::attempt::error_source(error),
                    None => {
                        crate::attempt::answered_error_source(success.guardrail_blocked, &routing)
                    }
                },
                elapsed,
            );
            // Issue #403: emit UsageEvent so cp-api's budget ledger
            // and customer-facing /logs see /v1/completions traffic. The
            // route's own 501 records zero tokens.
            // One zero-token event per attempt that failed first (#655).
            // The route's own 501 is the terminal event below.
            let superseded = crate::usage_attr::split_route_refusal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::COMPLETIONS,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &success.applied_guardrails,
                superseded,
                false,
                success.guardrail_blocked,
                &audit,
            );
            {
                let no_usage = CompletionUsage::default();
                let usage = success.usage.as_ref().unwrap_or(&no_usage);
                emit_usage_event(
                    &state,
                    &snapshot,
                    &pk,
                    &request_id,
                    &success.model_id,
                    &model_name,
                    &api_key_id,
                    &success.provider,
                    &success.upstream_model,
                    &success.applied_guardrails,
                    status,
                    elapsed,
                    usage,
                    &success.answer,
                    &client,
                    success.guardrail_blocked,
                    &success.guardrail_block_message,
                    success.failure.as_ref(),
                    success.redactions.clone(),
                    success.monitor_hits.clone(),
                    success.captured_content.as_ref(),
                    &audit,
                    success.upstream_called,
                    routing.attempts.last(),
                );
            }
            success.response
        }
        Err(err) => {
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
            // AISIX-Cloud#1325: name the target the request died on. This
            // branch used to emit `Upstream::default()`, so a 502 from a
            // real provider landed on `provider="unknown"` while the same
            // key's successes landed on the real one.
            crate::request_metrics::record(
                &state,
                "/v1/completions",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                crate::attempt::error_source(&err),
                elapsed,
            );
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            crate::usage_attr::note_client_error(&snapshot, &err);
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::COMPLETIONS,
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
            // winner — is surfaced as one zero-token terminal event.
            if !failed_terminal {
                crate::usage_attr::emit_error_usage_event(
                    &state,
                    &snapshot,
                    crate::operation::COMPLETIONS,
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

/// Build a [`ChatFormat`](aisix_gateway::ChatFormat) of user messages from
/// the legacy completions `prompt` and `suffix` so the input guardrail chain
/// can scan them (#545). `prompt` is a string, an array of strings, or an array of token
/// ids / token-id arrays; only the string forms carry scannable text (token
/// ids are integers — skipped). Never sent upstream.
fn completions_input_to_chat(model: &str, body: &Value) -> aisix_gateway::ChatFormat {
    let mut messages = match body.get("prompt") {
        Some(Value::String(s)) if !s.is_empty() => {
            vec![aisix_gateway::ChatMessage::user(s.clone())]
        }
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|it| it.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| aisix_gateway::ChatMessage::user(s.to_string()))
            .collect(),
        _ => Vec::new(),
    };
    if let Some(suffix) = body.get("suffix").and_then(Value::as_str) {
        if !suffix.is_empty() {
            messages.push(aisix_gateway::ChatMessage::user(suffix.to_owned()));
        }
    }
    aisix_gateway::ChatFormat::new(model, messages)
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    mut body: Value,
    request_id: &str,
    client_ctx: &ClientContext,
    audit_out: &mut crate::usage_attr::GuardrailAudit,
    routing_out: &mut crate::attempt::RoutingTelemetry,
) -> Result<CompletionDispatchSuccess, ProxyError> {
    crate::usage_attr::note_failure_request(snapshot, || body.to_string());
    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ProxyError::InvalidRequest("missing `model` field".into()))?
        .to_string();
    let model_name = model_name.as_str();

    let model_entry = crate::model_resolve::resolve_model(snapshot, model_name)
        .ok_or_else(|| ProxyError::ModelNotFound(model_name.to_string()))?;

    if !auth.key().can_access(snapshot, model_name) {
        return Err(ProxyError::ModelForbidden(model_name.to_string()));
    }

    // Client-IP allowlist gate (#557): reject before guardrails / upstream.
    crate::dispatch::check_ip_access(&model_entry.value, &client_ctx.source_ip)?;

    // #1093: this route has no streaming relay, and the dispatch below reads
    // the upstream answer as a single JSON document. Forwarding `stream` had
    // the provider generate — and charge for — a response the gateway then
    // failed to decode, so the caller got a 502 and no usage was recorded.
    // Refuse it here, before the provider is contacted.
    //
    // Rejected AFTER model resolution so an unknown model still answers 404
    // (matching the other JSON endpoints' precedence), and BEFORE the
    // guardrail chain and the rate-limit reservation so a request that
    // cannot be served burns neither — the same placement /v1/images/edits
    // uses for its own `stream` refusal.
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        return Err(ProxyError::InvalidRequest(
            "`stream` is not supported on /v1/completions; \
             use /v1/chat/completions for streaming"
                .into(),
        ));
    }

    // #545: /v1/completions must run input guardrails. Before this it
    // forwarded the user `prompt` to the upstream with no configured
    // content/DLP check, so a block enforced on /v1/chat/completions was
    // bypassable by switching surface. Run the check BEFORE the rate-limit
    // reservation so a content-policy refusal doesn't burn an RPM slot
    // (matching /v1/chat/completions).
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
    let mut input_seg_counts = crate::redact::RedactionCounts::new();
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    if aisix_guardrails::Guardrail::runs_on_input(&resolved_chain) {
        let chat = completions_input_to_chat(model_name, &body);
        let (verdict, hits) =
            aisix_guardrails::Guardrail::check_input_non_segment_observed(&resolved_chain, &chat)
                .await;
        monitor_hits.extend(hits);
        // Segment pass: one Bedrock call over the prompt slots; an
        // ANONYMIZE disposition writes the masked text back into the body
        // (#932 bedrock follow-up).
        let verdict = crate::redact::moderate_body(
            &resolved_chain,
            crate::redact::Direction::Input,
            Some(model_name),
            verdict,
            &mut input_seg_counts,
            &mut monitor_hits,
            |g| crate::redact::redact_completions_request(g, &mut body),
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
                "guardrail blocked /v1/completions request",
            );
            // A blocked request exports what the success path would have sent.
            if crate::usage_attr::content_cap(snapshot).is_some() {
                crate::redact::redact_completions_request(
                    &resolved_chain.without_audit(),
                    &mut body,
                );
                crate::usage_attr::note_failure_request(snapshot, || body.to_string());
            }
            return Err(crate::error::guardrail_block_error(
                "request",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            ));
        }
    }

    // #932: mask-action PII rules rewrite the prompt in place AFTER the
    // block check passes, BEFORE the body is forwarded upstream.
    let mut redactions = crate::redact::redact_completions_request(&resolved_chain, &mut body);
    crate::redact::merge_counts(&mut redactions, input_seg_counts);
    crate::usage_attr::note_failure_request(snapshot, || body.to_string());

    // Content capture (AISIX-Cloud#947): the client-facing request body
    // (post-redaction, so masked PII stays masked in the exported content),
    // gated on an exporter actually wanting content.
    let content_cap = content_capture_cap(
        snapshot
            .observability_exporters
            .entries()
            .iter()
            .map(|e| &e.value),
    );

    let model_rl =
        crate::quota::ModelRateLimit::from_model(model_name, &model_entry.id, &model_entry.value);
    let mut reservation = crate::quota::enforce(state, snapshot, auth, Some(&model_rl)).await?;

    // A Model Group walks its targets (AISIX-Cloud#1111); every per-target
    // input — provider, key, bridge, deadline — comes from the target.
    *routing_out = crate::attempt::RoutingTelemetry::for_request(&model_entry.value.display_name)
        .with_trace(client_ctx.trace.clone());
    let dispatched = crate::routing::dispatch_with_failover(
        state,
        snapshot,
        auth,
        &mut reservation,
        client_ctx,
        crate::dispatch::CredentialSurface::Bridge,
        model_name,
        &model_entry,
        routing_out,
        |_| true,
        |(answered, ..): &(Result<Value, BridgeError>, String, String)| {
            answered.as_ref().err().map(ToString::to_string)
        },
        |target, timeouts| {
            let body = &body;
            async move {
                let provider =
                    crate::dispatch::require_provider(&target.model)?.to_ascii_lowercase();
                let pk_entry = crate::dispatch::resolve_provider_key(snapshot, &target.model)?;
                let bridge = crate::dispatch::resolve_bridge(&state.hub, &pk_entry.value)
                    .ok_or(ProxyError::ProviderUnavailable)?;
                // #554: apply the configured request `timeout` as the upstream deadline.
                let mut ctx = crate::dispatch::bridge_ctx(
                    request_id,
                    &target.id,
                    Arc::new(target.model.clone()),
                    &pk_entry.id,
                    Arc::new(pk_entry.value.clone()),
                    Some(client_ctx),
                );
                if let Some(d) = timeouts.request {
                    ctx = ctx.with_deadline(d);
                }
                // #701: mark each failed attempt on the runtime status, so the
                // cooldown / circuit-breaker sees flapping upstreams even when
                // a later retry recovers the request. `note_failure` is a
                // no-op for non-triggering categories.
                let answered = match bridge.complete(body, &ctx).await {
                    Ok(v) => Ok(v),
                    Err(
                        e @ BridgeError::UnsupportedCapability(BridgeCapability::TextCompletions),
                    ) => Err(e),
                    Err(e) => {
                        return Err(ProxyError::Bridge(crate::cooldown::note_failure(
                            &state.runtime_status,
                            &target.id,
                            target.model.cooldown.as_ref(),
                            e,
                        )))
                    }
                };
                Ok((answered, provider, pk_entry.id.to_string()))
            }
        },
    )
    .await;
    // Serialized once the upstream has answered, not before: a copy made
    // up front would be alive for the whole upstream wait.
    let captured_prompt = crate::usage_attr::CapturedRequest::new(content_cap, || {
        serde_json::to_string(&body).unwrap_or_default()
    });
    let crate::routing::Dispatched {
        value: (answered, provider_label, pk_id),
        target,
        member_reservation,
        ..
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
    // one commit bills the member's TPM/TPD too.
    let mut reservation = reservation;
    if let Some(member) = member_reservation {
        reservation.merge(member);
    }
    let model = &target.model;

    match answered {
        Ok(resp_json) => {
            // #701: clear any cooldown/unhealthy mark now the upstream
            // answered — same recovery signal as rerank/audio/chat.
            state.health.record_success(&model.display_name);
            state.runtime_status.mark_healthy(&target.id);
            // Extract usage BEFORE moving resp_json into the Response
            // so the success struct carries typed counters rather
            // than re-parsing JSON downstream.
            //
            // Token-estimation fallback (AISIX-Cloud#1074): a count the
            // usage block left out fills locally — legacy completions is
            // plain text on both sides, so the plain-text counting rule
            // applies to each; a reported count stands, `0` included. The
            // 200-without-usage edge previously skipped the event entirely;
            // it now emits an estimated record instead. The client reads
            // the same counts as the record.
            // AISIX-Cloud#1289: read the response object id BEFORE the
            // redaction pass below rewrites the body.
            let answer = AnswerIdentity::of(&resp_json);
            let usage = {
                let mut u = extract_completion_usage(&resp_json).unwrap_or_default();
                fill_missing_completion_usage(
                    &mut u,
                    model.upstream_model().unwrap_or("unknown"),
                    || crate::token_estimate::PromptInput::Completions(body.get("prompt").cloned()),
                    &resp_json,
                    || {
                        crate::token_estimate::RateCommit::new(
                            &state.limiter,
                            [Some(&reservation)],
                            completion_committed_tokens,
                        )
                    },
                    None,
                )
                .await;
                Some(u)
            };
            // #911 [21]: commit the actual token cost so TPM/TPD is enforced
            // for /v1/completions the same way chat + embeddings enforce it.
            // Pre-fix the reservation dropped uncommitted, so the token
            // counter never moved and a caller could bypass token limits by
            // routing traffic through this endpoint.
            let charge = usage
                .as_ref()
                .map_or(aisix_ratelimit::TokenCharge::NONE, |u| {
                    aisix_ratelimit::TokenCharge::new(
                        completion_committed_tokens(&u.usage_stats()),
                        u.usage_estimated,
                    )
                });
            reservation.commit_tokens(charge).await;

            // Not retried or failed over: the upstream answered, and billed it.
            if let Some(failure) = completion_failure(&resp_json) {
                if let Some(request) = &captured_prompt {
                    request.note_for_failure();
                }
                let error = ProxyError::Bridge(failure.clone());
                crate::usage_attr::note_client_error(snapshot, &error);
                return Ok(CompletionDispatchSuccess {
                    response: error.into_response(),
                    provider: provider_label,
                    model_id: target.id.clone(),
                    provider_key_id: pk_id.clone(),
                    upstream_model: model.upstream_model().unwrap_or("unknown").to_string(),
                    applied_guardrails: applied_guardrails.clone(),
                    usage,
                    upstream_called: true,
                    answer,
                    redactions,
                    monitor_hits,
                    guardrail_blocked: false,
                    guardrail_block_message: String::new(),
                    failure: Some(failure),
                    captured_content: None,
                });
            }

            // #911 [23]: /v1/completions must run OUTPUT guardrails too. The
            // input hook above scans the prompt, but pre-fix the model's reply
            // was returned unscanned — a content/DLP block enforced on
            // /v1/chat/completions was bypassable by switching to this surface
            // for the response leg. Mirror chat's output check: buffer the reply
            // text into a synthetic ChatResponse and run the chain. The upstream
            // already billed (tokens committed above), so a block surfaces a
            // redacted 422 rather than the response.
            let mut resp_json = resp_json;
            if let Some(u) = usage.as_ref().filter(|u| u.usage_estimated) {
                estimated_usage_into_body(&mut resp_json, u);
            }
            if !resolved_chain.is_empty() {
                let (message, more_choices) = crate::guardrail_stream::choice_messages(
                    completion_choice_texts(&resp_json)
                        .map(str::to_owned)
                        .collect(),
                );
                let synth = ChatResponse {
                    provider_fields: Default::default(),
                    logprobs: None,
                    more_choices,
                    id: String::new(),
                    model: model_name.to_string(),
                    message,
                    finish_reason: FinishReason::Stop,
                    usage: UsageStats::default(),
                    service_tier: None,
                };
                let (verdict, hits) =
                    aisix_guardrails::Guardrail::check_output_non_segment_observed(
                        &resolved_chain,
                        &synth,
                    )
                    .await;
                monitor_hits.extend(hits);
                let verdict = crate::redact::moderate_body(
                    &resolved_chain,
                    crate::redact::Direction::Output,
                    None,
                    verdict,
                    &mut redactions,
                    &mut monitor_hits,
                    |g| crate::redact::redact_completions_response(g, &mut resp_json),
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
                        guardrail_hook = "output",
                        model = %model_name,
                        reason = %reason,
                        "guardrail blocked /v1/completions response",
                    );
                    // The upstream already billed for this response (tokens
                    // committed above), so return the redacted 422 body BUT
                    // carry the billed `usage` marked `guardrail_blocked` —
                    // recording zero tokens here would let cp-api's ledger
                    // under-report spend the customer was charged for. Same
                    // output analog as responses.rs #543 / chat.rs UpstreamCharge.
                    let block = crate::error::guardrail_block_error(
                        "response",
                        guardrail_name.as_deref(),
                        unavailable.as_deref(),
                    );
                    let guardrail_block_message = crate::attempt::gateway_error_message(&block);
                    return Ok(CompletionDispatchSuccess {
                        response: block.into_response(),
                        provider: provider_label,
                        model_id: target.id.clone(),
                        provider_key_id: pk_id.clone(),
                        upstream_model: model.upstream_model().unwrap_or("unknown").to_string(),
                        applied_guardrails: applied_guardrails.clone(),
                        usage,
                        upstream_called: true,
                        // The caller never got the answer that finished.
                        answer: AnswerIdentity {
                            finish_reason: String::new(),
                            ..answer
                        },
                        redactions,
                        monitor_hits,
                        guardrail_blocked: true,
                        guardrail_block_message,
                        failure: None,
                        // Blocked responses never reached the client — no
                        // content capture, matching the chat surface.
                        captured_content: None,
                    });
                }
            }

            // Echo the model name the caller addressed. The request half
            // already translates the alias to the upstream id
            // (`aisix-provider-openai::bridge::completions`), so without this
            // the response half handed the upstream's own id straight back.
            crate::model_echo::restamp_body(&mut resp_json, model_name);

            // #932: mask-action PII rules rewrite the reply text AFTER the
            // block check passes.
            crate::redact::merge_counts(
                &mut redactions,
                crate::redact::redact_completions_response(&resolved_chain, &mut resp_json),
            );

            // Content capture (AISIX-Cloud#947): the completion text from the
            // POST-redaction body, so the exported content matches what the
            // caller received.
            let captured_content = captured_prompt
                .map(|request| request.answered(&completion_output_text(&resp_json)));

            Ok(CompletionDispatchSuccess {
                response: Json(resp_json).into_response(),
                provider: provider_label,
                model_id: target.id.clone(),
                provider_key_id: pk_id.clone(),
                upstream_model: model.upstream_model().unwrap_or("unknown").to_string(),
                applied_guardrails: applied_guardrails.clone(),
                usage,
                upstream_called: true,
                answer,
                redactions,
                monitor_hits,
                guardrail_blocked: false,
                guardrail_block_message: String::new(),
                failure: None,
                captured_content,
            })
        }
        // The provider does not implement completions (`Err` carries only
        // that refusal — every other failure left through the dispatch).
        Err(e) => {
            // No upstream call → no tokens to count; release the reservation.
            reservation
                .commit_tokens(aisix_ratelimit::TokenCharge::NONE)
                .await;
            Ok(CompletionDispatchSuccess {
                response: not_implemented_response(e.to_string()),
                provider: provider_label,
                model_id: target.id.clone(),
                provider_key_id: pk_id.clone(),
                upstream_model: model.upstream_model().unwrap_or("unknown").to_string(),
                applied_guardrails,
                // No upstream call → no token usage; the event records zero.
                usage: None,
                upstream_called: false,
                answer: AnswerIdentity::default(),
                redactions,
                monitor_hits,
                guardrail_blocked: false,
                guardrail_block_message: String::new(),
                failure: None,
                captured_content: None,
            })
        }
    }
}

/// The first choice the provider broke off, as the error it reported.
fn completion_failure(answer: &Value) -> Option<BridgeError> {
    answer
        .get("choices")?
        .as_array()?
        .iter()
        .find_map(|choice| {
            aisix_gateway::choice_failure(
                choice.get("finish_reason").and_then(Value::as_str),
                choice.get("error"),
            )
            .map(|error| aisix_gateway::broken_off_error(&error))
        })
}

/// What a completion says of itself, read before the gateway rewrites it.
#[derive(Default)]
struct AnswerIdentity {
    /// The response object `id` (`cmpl-…`), empty when the upstream omitted
    /// it (AISIX-Cloud#1289).
    provider_request_id: String,
    /// The model the upstream says answered.
    provider_model_version: String,
    /// The first choice's, as `/v1/chat/completions` records.
    finish_reason: String,
}

impl AnswerIdentity {
    fn of(answer: &Value) -> Self {
        let text = |v: Option<&Value>| {
            crate::chat::sanitize_tag(v.and_then(Value::as_str).unwrap_or_default().to_owned())
        };
        let choices = answer.get("choices").and_then(Value::as_array);
        let first = choices
            .into_iter()
            .flatten()
            .enumerate()
            .find(|(i, c)| c.get("index").and_then(Value::as_u64).unwrap_or(*i as u64) == 0);
        Self {
            provider_request_id: crate::usage_attr::provider_response_id(answer),
            provider_model_version: text(answer.get("model")),
            finish_reason: text(first.and_then(|(_, c)| c.get("finish_reason"))),
        }
    }

    /// Take what a later chunk of the same answer names.
    fn update(&mut self, next: Self) {
        for (seen, next) in [
            (&mut self.provider_request_id, next.provider_request_id),
            (
                &mut self.provider_model_version,
                next.provider_model_version,
            ),
            (&mut self.finish_reason, next.finish_reason),
        ] {
            if !next.is_empty() {
                *seen = next;
            }
        }
    }
}

/// Write the estimated counts into the body the client reads, so it reports
/// the counts its usage record carries: the counts the upstream reported
/// stand, the ones it left out are filled, and `total_tokens` is recomputed
/// as prompt + completion, since one reported beside a missing count does not
/// add up once that count is filled.
fn estimated_usage_into_body(body: &mut Value, usage: &CompletionUsage) {
    let Some(body) = body.as_object_mut() else {
        return;
    };
    let slot = body
        .entry("usage")
        .or_insert_with(|| Value::Object(Default::default()));
    if !slot.is_object() {
        *slot = Value::Object(Default::default());
    }
    let Some(slot) = slot.as_object_mut() else {
        return;
    };
    slot.insert("prompt_tokens".into(), usage.prompt_tokens.into());
    slot.insert("completion_tokens".into(), usage.completion_tokens.into());
    slot.insert(
        "total_tokens".into(),
        (u64::from(usage.prompt_tokens) + u64::from(usage.completion_tokens)).into(),
    );
}

/// Pull the usage counters out of a legacy /v1/completions response body.
/// `None` when the body carries no `usage` object; otherwise each count is
/// taken as reported, and `usage_reported` says which ones the upstream left
/// out, for the caller to estimate (AISIX-Cloud#1074). Wire shape:
/// <https://platform.openai.com/docs/api-reference/completions/object>
fn extract_completion_usage(body: &Value) -> Option<CompletionUsage> {
    let usage = body.get("usage").filter(|u| u.is_object())?;
    let count = |key: &str| usage.get(key).and_then(Value::as_u64).map(|n| n as u32);
    let (prompt_tokens, completion_tokens) = (count("prompt_tokens"), count("completion_tokens"));
    let cached_prompt_tokens = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    let cache_write_tokens = usage
        .pointer("/prompt_tokens_details/cache_write_tokens")
        .and_then(Value::as_u64)
        .map(|n| n.min(u32::MAX as u64) as u32);
    let counter = |pointer: &str| {
        usage
            .pointer(pointer)
            .and_then(Value::as_u64)
            .map_or(0, |n| n.min(u32::MAX as u64) as u32)
    };
    Some(CompletionUsage {
        prompt_tokens: prompt_tokens.unwrap_or(0),
        completion_tokens: completion_tokens.unwrap_or(0),
        usage_reported: aisix_gateway::ReportedCounts {
            prompt: prompt_tokens.is_some(),
            completion: completion_tokens.is_some(),
        },
        estimated_counts: Default::default(),
        cached_prompt_tokens,
        cache_write_tokens,
        cache_write_ttl: aisix_gateway::CacheCreationTtl::from_openai_cache_write_details(
            usage.pointer("/prompt_tokens_details/cache_write_tokens_details"),
        ),
        modality: aisix_gateway::ModalityTokens::from_openai_details(
            usage.get("prompt_tokens_details"),
            usage.get("completion_tokens_details"),
        ),
        reasoning_tokens: counter("/completion_tokens_details/reasoning_tokens"),
        upstream_total_tokens: counter("/total_tokens"),
        usage_estimated: false,
    })
}

impl CompletionUsage {
    fn usage_stats(&self) -> UsageStats {
        UsageStats {
            cached_prompt_tokens: self.cached_prompt_tokens,
            cache_write_tokens: self.cache_write_tokens,
            cache_creation_ttl: self.cache_write_ttl,
            modality: self.modality,
            reasoning_tokens: self.reasoning_tokens,
            upstream_total_tokens: self.upstream_total_tokens,
            reported: self.usage_reported,
            ..UsageStats::new(self.prompt_tokens, self.completion_tokens)
        }
    }
}

/// The token cost a `/v1/completions` call commits to its rate-limit layers.
fn completion_committed_tokens(usage: &UsageStats) -> u64 {
    u64::from(usage.prompt_tokens) + u64::from(usage.completion_tokens)
}

/// Token-estimation fallback (AISIX-Cloud#1074): fill the counts the
/// upstream left out of `answer`'s usage. Counted off the request worker
/// unless the text is small.
async fn fill_missing_completion_usage(
    u: &mut CompletionUsage,
    upstream_model: &str,
    prompt: impl FnOnce() -> crate::token_estimate::PromptInput,
    answer: &Value,
    rate: impl FnOnce() -> Option<crate::token_estimate::RateCommit>,
    attempt_started: Option<Instant>,
) {
    let stats = u.usage_stats();
    if stats.reported_prompt_tokens().is_some() && stats.reported_completion_tokens().is_some() {
        return;
    }
    let filled = crate::token_estimate::fill_missing_recorded(
        crate::token_estimate::Estimator::new(upstream_model, prompt()),
        stats,
        Some(completion_output_text(answer)),
        rate,
        attempt_started,
    )
    .await;
    if filled.estimated {
        u.prompt_tokens = filled.prompt_tokens;
        u.completion_tokens = filled.completion_tokens;
        u.usage_estimated = true;
        u.estimated_counts = filled.counts;
    }
}

/// This endpoint's record of a buffered answer a passthrough route relays.
/// `call` is `None` where a missing count must stay missing.
pub(crate) async fn read_relayed_answer(
    answer: &Value,
    call: Option<crate::token_estimate::RelayedCall<'_>>,
) -> crate::token_estimate::AnswerRecord {
    let mut u = extract_completion_usage(answer).unwrap_or_default();
    if let Some(call) = call {
        fill_missing_completion_usage(
            &mut u,
            call.model,
            || crate::token_estimate::PromptInput::CompletionsWire(call.request.clone()),
            answer,
            || call.rate(completion_committed_tokens),
            Some(call.attempt_started),
        )
        .await;
    }
    let usage = u.usage_stats();
    let identity = AnswerIdentity::of(answer);
    crate::token_estimate::AnswerRecord {
        charged_tokens: completion_committed_tokens(&usage),
        usage,
        usage_estimated: u.usage_estimated,
        estimated_counts: u.estimated_counts,
        provider_request_id: identity.provider_request_id,
        provider_model_version: identity.provider_model_version,
        finish_reason: identity.finish_reason,
        ..Default::default()
    }
}

/// This endpoint's reading of a streamed answer a passthrough route relays.
/// `/v1/completions` serves no stream itself: each chunk is read as the
/// buffered answer it is a part of.
pub(crate) struct CompletionStreamReader {
    usage: Option<UsageStats>,
    output: String,
    identity: AnswerIdentity,
    estimate: crate::token_estimate::StreamEstimate,
}

impl CompletionStreamReader {
    pub(crate) fn new(model: &str, request: bytes::Bytes) -> Self {
        let prompt = crate::token_estimate::PromptInput::CompletionsWire(request);
        Self {
            usage: None,
            output: String::new(),
            identity: AnswerIdentity::default(),
            estimate: crate::token_estimate::StreamEstimate::new(Some(
                crate::token_estimate::Estimator::new(model, prompt),
            )),
        }
    }

    fn estimate_inputs<'a>(
        usage: Option<&UsageStats>,
        output: &'a str,
        delivered: bool,
    ) -> crate::token_estimate::EstimateInputs<'a> {
        crate::token_estimate::EstimateInputs {
            upstream_prompt: usage.and_then(UsageStats::reported_prompt_tokens),
            upstream_completion: usage.and_then(UsageStats::reported_completion_tokens),
            output: delivered.then_some(output),
            // The output buffer only grows: its length identifies it.
            output_revision: 0,
        }
    }
}

#[async_trait::async_trait]
impl crate::token_estimate::StreamReader for CompletionStreamReader {
    fn observe(&mut self, event: &Value) -> bool {
        if let Some(u) = extract_completion_usage(event).map(|u| u.usage_stats()) {
            self.usage = Some(match &self.usage {
                Some(seen) => seen.max_fieldwise(&u),
                None => u,
            });
        }
        if event.get("choices").and_then(Value::as_array).is_none() {
            return false;
        }
        self.identity.update(AnswerIdentity::of(event));
        crate::token_estimate::push_capped(&mut self.output, &completion_output_text(event));
        true
    }

    fn reported(&self) -> bool {
        self.usage.as_ref().is_some_and(|u| {
            u.reported_prompt_tokens().is_some() || u.reported_completion_tokens().is_some()
        })
    }

    async fn count_ahead(&mut self, delivered: bool) {
        let inputs = Self::estimate_inputs(self.usage.as_ref(), &self.output, delivered);
        self.estimate.count_ahead(inputs).await;
    }

    fn settle(
        mut self: Box<Self>,
        delivered: bool,
        estimate: bool,
    ) -> crate::token_estimate::AnswerRecord {
        if !estimate {
            self.estimate.disable();
        }
        // A client that received nothing is billed the prompt alone, as on
        // the other streams.
        if let Some(usage) = self.usage.as_mut().filter(|_| !delivered) {
            usage.completion_tokens = 0;
            usage.reasoning_tokens = 0;
            usage.upstream_total_tokens = 0;
            usage.total_tokens = usage.prompt_tokens;
        }
        let inputs = Self::estimate_inputs(self.usage.as_ref(), &self.output, delivered);
        let filled = self.estimate.fill(inputs);
        let usage = self.usage.unwrap_or_default();
        let filled = filled.unwrap_or_else(|| {
            crate::token_estimate::Filled::reported(
                Some(usage.prompt_tokens),
                Some(usage.completion_tokens),
            )
        });
        crate::token_estimate::AnswerRecord {
            provider_request_id: self.identity.provider_request_id,
            provider_model_version: self.identity.provider_model_version,
            finish_reason: self.identity.finish_reason,
            ..crate::token_estimate::AnswerRecord::filled(
                usage,
                &filled,
                completion_committed_tokens,
            )
        }
    }
}

/// Count the legacy /v1/completions `prompt` for the token-estimation
/// fallback (AISIX-Cloud#1074): a plain string, an array of strings, an
/// array of token ids (exact count), or an array of token-id arrays.
/// Plain-text counting — the legacy surface has no message overhead.
pub(crate) fn count_completion_prompt(model: &str, prompt: Option<&Value>) -> u32 {
    match prompt {
        Some(Value::String(s)) => crate::token_estimate::count_text(model, s),
        Some(Value::Array(items)) => items.iter().fold(0u32, |acc, item| {
            acc.saturating_add(match item {
                Value::String(s) => crate::token_estimate::count_text(model, s),
                Value::Number(_) => 1,
                Value::Array(tokens) => tokens.len().min(u32::MAX as usize) as u32,
                _ => 0,
            })
        }),
        _ => 0,
    }
}

/// Concatenate the `text` of every choice in a /v1/completions response for
/// output-guardrail scanning (#911 [23]). Missing/non-string `text` fields are
/// skipped; the result is the client-visible completion text the content/DLP
/// output hook must inspect.
fn completion_output_text(body: &Value) -> String {
    completion_choice_texts(body).collect::<Vec<_>>().join("\n")
}

fn completion_choice_texts(body: &Value) -> impl Iterator<Item = &str> {
    body.get("choices")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|c| c.get("text")?.as_str())
}

/// Issue #403: push one `UsageEvent` onto cp-api's telemetry sink
/// and fan it out to per-env OTLP exporters. Mirrors the shape of
/// `embeddings::emit_usage_event` (#402) and `responses::emit_usage_event`
/// (#404); the legacy /v1/completions endpoint has both prompt and
/// completion sides but no streaming / reasoning tokens.
///
/// `inbound_protocol = "openai"` per chat.rs convention. The per-PK
/// attribution tags (`provider_kind` / `provider_featured` /
/// `branded_provider` / `pk_label` / `byo_label`) ARE populated — same
/// lookup as chat / messages / responses / embeddings (AISIX-Cloud#867
/// parity) via `usage_attr::apply_pk_telemetry` below.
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
    // follow-up): the wire struct is the CP contract, so they ride
    // alongside rather than in it.
    provider: &str,
    upstream_model: &str,
    applied_guardrails: &[AppliedGuardrail],
    status_code: u16,
    elapsed: Duration,
    usage: &CompletionUsage,
    answer: &AnswerIdentity,
    client: &ClientContext,
    guardrail_blocked: bool,
    // The output refusal's text; see `CompletionDispatchSuccess`.
    guardrail_block_message: &str,
    // The provider broke off mid-answer.
    failure: Option<&BridgeError>,
    // Per-detector PII mask counts (#932). Empty = no redaction.
    redacted_entity_counts: crate::redact::RedactionCounts,
    // Monitor-mode guardrail observations (AISIX-Cloud#562).
    guardrail_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    // Captured request/response content for content-capturing exporters
    // (AISIX-Cloud#947). Forwarded only to `fan_out`, never to the CP sink.
    content: Option<&CapturedContent>,
    // The request's enforced-guardrail audit handle (AISIX-Cloud#1330).
    audit: &crate::usage_attr::GuardrailAudit,
    dispatched: bool,
    // The attempt that answered (#655); `None` when none was dispatched.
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
        cached_prompt_tokens: usage.cached_prompt_tokens,
        cache_write_tokens: usage.cache_write_tokens,
        cache_creation_ttl: usage.cache_write_ttl,
        modality_tokens: usage.modality,
        reasoning_tokens: usage.reasoning_tokens,
        total_tokens: usage.upstream_total_tokens,
        usage_estimated: usage.usage_estimated,
        estimated_counts: usage.estimated_counts,
        // Narrowed to the winning attempt's own latency below
        // (`apply_winning_attempt`) once a failover put earlier attempts
        // in front of it; they emitted their own events.
        upstream_latency_ms: crate::attempt::measured_ms(elapsed),
        downstream_latency_ms: crate::attempt::measured_ms(elapsed),
        status_code,
        provider_request_id: answer.provider_request_id.clone(),
        provider_model_version: answer.provider_model_version.clone(),
        finish_reason: answer.finish_reason.clone(),
        inbound_protocol: "openai".to_string(),
        applied_guardrails: applied_guardrails.to_vec(),
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        request_headers: client.request_headers.clone(),
        // #911 [23]: a billed-then-output-blocked completion surfaces on the
        // dashboard's Blocked tab while still carrying its billed token counts.
        guardrail_blocked,
        redacted_entity_counts,
        guardrail_monitor_hits,
        guardrail_enforced_hits: crate::usage_attr::enforced_hits(audit),
        guardrail_scores: crate::usage_attr::guardrail_scores(audit),
        guardrail_bypassed_reason: crate::usage_attr::bypass_reason(audit),
        ..Default::default()
    };
    crate::usage_attr::apply_pk_telemetry(&mut event, pk);
    crate::usage_attr::apply_winning_attempt(&mut event, winner);
    // An output guardrail's refusal names itself like an input refusal does.
    if guardrail_blocked {
        event.error_class = crate::attempt::GUARDRAIL_BLOCK_CLASS.to_string();
        event.error_message = guardrail_block_message.to_string();
    }
    if let Some(failure) = failure {
        let failure = crate::attempt::StreamFailure::from_bridge(failure);
        event.error_class = failure.error_class.to_string();
        event.error_message = failure.error_message;
    }
    crate::usage_attr::apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
    crate::usage_attr::report_findings(&mut event, true, audit);
    let usage_model =
        crate::usage_attr::usage_event_model_label(snap, &event.requested_model).into_owned();
    crate::usage_attr::emit_usage(
        state,
        snap,
        crate::operation::COMPLETIONS,
        event,
        crate::usage_attr::usage_attribution(&usage_model, pk),
        content,
        client.trace.as_ref(),
        /* terminal */ true,
        dispatched,
    );
    let owned_caller = crate::request_metrics::Caller::from_api_key_id(snap, api_key_id);
    crate::request_metrics::record_usage(
        state,
        "/v1/completions",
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
            cached: usage.cached_prompt_tokens,
            // The legacy completions surface is OpenAI-shape only: its
            // cache hits are the subset above, never a counter beside
            // the prompt tokens.
            cache_read: 0,
            cache_creation: 0,
            client_type: client.client_type(),
        },
    );
}
#[allow(clippy::too_many_arguments)]
fn emit_access_log(
    model: &str,
    provider: &str,
    api_key_id: &str,
    status: u16,
    latency: Duration,
    request_id: &str,
    // Provider response id; `None`/empty when the call produced none.
    provider_request_id: Option<&str>,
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
    let _now_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let target = crate::attribution::AccessLogTarget::current();
    let summary = routing.access_log_summary();
    crate::attribution::emit_access_log(AccessLog {
        method: "POST",
        path: "/v1/completions",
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

#[cfg(test)]
mod tests {

    use aisix_core::resource::ResourceEntry;
    use aisix_core::snapshot::SnapshotHandle;
    use aisix_core::{AisixSnapshot, ApiKey, Model, ProxyConfig};
    use aisix_gateway::Hub;
    use aisix_provider_openai::OpenAiBridge;
    use axum::body::to_bytes;
    use axum::http::{Request, StatusCode};
    use std::sync::Arc;
    use wiremock::matchers::{method, path};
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
        }
    }

    const PK_ID: &str = "11111111-1111-1111-1111-111111111111";

    fn model_entry(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "openai",
                "model_name": "gpt-3.5-turbo-instruct",
                "provider_key_id": "{PK_ID}"
            }}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-1", m, 1)
    }

    fn provider_key_entry(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-up","api_base":"{api_base}","provider":"openai","adapter":"openai"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    /// Same PK as `provider_key_entry` (reuses `PK_ID` so existing model
    /// fixtures resolve to it) but carries `telemetry_tags` so the emitted
    /// UsageEvent picks up the per-PK attribution fields (AISIX-Cloud#867).
    fn provider_key_entry_tagged(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-up","api_base":"{api_base}","provider":"openai","adapter":"openai","telemetry_tags":{{"kind":"catalog","featured":true,"branded_provider":"openai","pk_label":"prod-completions-key"}}}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    fn new_snap(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(provider_key_entry(api_base));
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

    fn make_req(body: serde_json::Value) -> Request<axum::body::Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap()
    }

    fn keyword_input_guardrail(literal: &str) -> ResourceEntry<aisix_core::Guardrail> {
        let json = format!(
            r#"{{"name":"t","enabled":true,"hook_point":"input","fail_open":false,"kind":"keyword","patterns":[{{"kind":"literal","value":"{literal}"}}]}}"#
        );
        let g: aisix_core::Guardrail = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("g-1", g, 1)
    }

    /// #545: a configured input guardrail must fire on /v1/completions — a
    /// blocked `prompt` returns 422 content_filter and the upstream is never
    /// contacted (`expect(0)`).
    #[tokio::test]
    async fn input_guardrail_blocks_prompt_returns_422() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"object":"text_completion"})),
            )
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "instruct", "prompt": "please BLOCKME now"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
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

    /// #545 companion: a benign prompt with a guardrail configured still
    /// forwards (`expect(1)`) and returns 200.
    #[tokio::test]
    async fn input_guardrail_allows_benign_prompt_forwards_200() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "text_completion",
                "choices": [{"text": "ok", "index": 0, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "instruct", "prompt": "a fine prompt"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["object"], "text_completion");
    }

    #[tokio::test]
    async fn happy_path_forwards_to_completions_endpoint() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-abc",
                "object": "text_completion",
                "created": 1_700_000_000i64,
                "model": "gpt-3.5-turbo-instruct",
                "choices": [{
                    "text": " is a test",
                    "index": 0,
                    "logprobs": null,
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "instruct", "prompt": "Say this"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["object"], "text_completion");
        assert_eq!(v["choices"][0]["text"], " is a test");
    }

    #[tokio::test]
    async fn unauthenticated_request_returns_401() {
        let snap = new_snap("http://unused");
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"instruct","prompt":"hi"}"#,
            ))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn forbidden_model_returns_403() {
        let snap = new_snap("http://unused");
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["other-model"]));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "instruct", "prompt": "hi"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn unknown_model_returns_404() {
        let snap = new_snap("http://unused");
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "nonexistent", "prompt": "hi"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn upstream_error_propagates_as_502() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(ResponseTemplate::new(500).set_body_string("error"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let app = build_app(snap);
        let body = serde_json::json!({"model": "instruct", "prompt": "hi"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    }

    /// Issue #403: a successful /v1/completions call must emit a
    /// `UsageEvent` with the upstream-reported prompt + completion
    /// tokens, status_code, model_id, api_key_id, and
    /// `inbound_protocol = "openai"`. Pre-#403 the legacy
    /// completions handler dropped the event entirely.
    #[tokio::test]
    async fn emits_usage_event_on_200_with_tokens_issue_403() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // Legacy OpenAI completions wire shape. Pin specific token
        // counts so a regression that swapped prompt/completion
        // semantics would fail here.
        let upstream_body = serde_json::json!({
            "id": "cmpl-up-1",
            "object": "text_completion",
            "model": "gpt-3.5-turbo-instruct",
            "choices": [{
                "text": "hi",
                "index": 0,
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
        });
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "instruct", "prompt": "hello"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for /v1/completions 200")
            .expect("usage_sink sender dropped");

        assert_eq!(event.prompt_tokens, 11);
        assert_eq!(event.completion_tokens, 7);
        assert_eq!(event.finish_reason, "stop");
        assert_eq!(event.provider_request_id, "cmpl-up-1");
        assert_eq!(event.provider_model_version, "gpt-3.5-turbo-instruct");
        assert_eq!(event.status_code, 200);
        assert_eq!(event.api_key_id, "k-1");
        assert_eq!(event.model_id, "m-1");
        assert_eq!(event.inbound_protocol, "openai");
        assert!(!event.request_id.is_empty());
        assert!(!event.occurred_at.is_empty());
    }

    /// AISIX-Cloud#1289: the legacy completions response object carries a
    /// `cmpl-…` id, and it must reach the UsageEvent — the handler recorded
    /// none before, so this endpoint's calls had nothing an operator could
    /// look up in the provider's console. Fails before the fix (empty),
    /// passes after.
    #[tokio::test]
    async fn records_the_provider_response_id_1289() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl_1289",
                "object": "text_completion",
                "model": "gpt-3.5-turbo-instruct",
                "choices": [{"index": 0, "text": "hi", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));

        let resp = tower::ServiceExt::oneshot(
            crate::build_router(state),
            make_req(serde_json::json!({"model": "instruct", "prompt": "hello"})),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert_eq!(event.provider_request_id, "cmpl_1289");
        assert_ne!(event.request_id, event.provider_request_id);
    }

    /// Companion: an upstream 200 with `usage: {}` (malformed —
    /// `prompt_tokens` is a required field on every legitimate
    /// completion response) now emits an ESTIMATED usage event
    /// (AISIX-Cloud#1074) instead of dropping the record: the tokens
    /// are counted locally and the event is marked `usage_estimated`.
    /// (Pre-#1074 this dropped the event entirely — per audit MEDIUM-1
    /// on PR #425 — which left the request invisible to billing.)
    #[tokio::test]
    async fn estimates_usage_event_when_upstream_usage_block_is_empty() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let upstream_body = serde_json::json!({
            "id": "cmpl-up-1",
            "object": "text_completion",
            "choices": [],
            "usage": {}  // malformed — prompt_tokens required by spec
        });
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "instruct", "prompt": "x"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("estimated UsageEvent must be emitted when usage block is malformed")
            .expect("usage_sink sender dropped");
        // prompt "x" = 1 token; the upstream body has no choices text, so
        // the completion side stays 0 (nothing to count).
        assert_eq!(event.prompt_tokens, 1);
        assert_eq!(event.completion_tokens, 0);
        assert!(
            event.usage_estimated,
            "locally-counted tokens must be flagged"
        );
    }

    /// #429 follow-up: a 200 whose `usage` carries
    /// `prompt_tokens` but omits `completion_tokens` is still a real
    /// billable call — the prompt was processed. It MUST emit a
    /// UsageEvent with `completion_tokens = 0` (coercing the missing
    /// side to 0), NOT be dropped. Only a fully
    /// absent / prompt-less usage block skips (see the two tests below).
    #[tokio::test]
    async fn emits_with_zero_completion_when_completion_tokens_missing() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let upstream_body = serde_json::json!({
            "id": "cmpl-up-1",
            "object": "text_completion",
            "choices": [],
            "usage": { "prompt_tokens": 50 }  // missing completion_tokens
        });
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "instruct", "prompt": "x"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must still be emitted when only completion_tokens is missing")
            .expect("usage_sink sender dropped");
        assert_eq!(event.prompt_tokens, 50, "prompt side must be recorded");
        assert_eq!(
            event.completion_tokens, 0,
            "missing completion_tokens must default to 0, not drop the event"
        );
    }

    /// Per #655 parity (was #403 negative pinning): an upstream 5xx now emits
    /// ONE zero-token UsageEvent so the failed request is visible in Logs
    /// (status + error class) and attributed to the api_key — instead of being
    /// dropped, as the non-chat handlers used to do. The 501 NotImplemented
    /// path emits a zero-token event too; see the test below.
    #[tokio::test]
    async fn upstream_5xx_emits_zero_token_error_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(ResponseTemplate::new(500).set_body_string("Internal"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "instruct", "prompt": "x"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("a failed /v1/completions must emit a zero-token UsageEvent")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.status_code, 502, "upstream 5xx maps to 502");
        assert_eq!(ev.prompt_tokens, 0);
        assert_eq!(ev.completion_tokens, 0);
        assert_eq!(ev.api_key_id, "k-1");
        assert_eq!(ev.requested_model, "instruct");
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

    /// A 501 emits a zero-token event, and one reached after a mask carries
    /// that attribution (#1083). Triggers the path
    /// by routing /v1/completions at an Anthropic-backed model;
    /// `AnthropicBridge` doesn't override `Bridge::complete()`, so the trait
    /// default returns `UnsupportedCapability(TextCompletions)`, which maps to
    /// 501.
    #[tokio::test]
    async fn provider_lacking_complete_emits_a_zero_token_event() {
        use aisix_obs::UsageSink;
        use aisix_provider_anthropic::AnthropicBridge;

        const ANTHROPIC_PK_ID: &str = "22222222-2222-2222-2222-222222222222";

        let anthropic_pk_json = r#"{"display_name":"anthropic-up","api_key":"sk-ant-test","provider":"anthropic","adapter":"anthropic"}"#;
        let anthropic_pk: aisix_core::ProviderKey =
            serde_json::from_str(anthropic_pk_json).unwrap();
        let anthropic_pk_entry = ResourceEntry::new(ANTHROPIC_PK_ID, anthropic_pk, 1);

        let anthropic_model_json = format!(
            r#"{{"display_name":"claude-instruct","provider":"anthropic","model_name":"claude-3-haiku-20240307","provider_key_id":"{ANTHROPIC_PK_ID}"}}"#
        );
        let anthropic_model: Model = serde_json::from_str(&anthropic_model_json).unwrap();
        let anthropic_model_entry = ResourceEntry::new("m-anthropic", anthropic_model, 1);

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(anthropic_pk_entry);
        snap.models.insert(anthropic_model_entry);
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, masking_input_guardrail());

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "claude-instruct", "prompt": "hi"});
        let resp = tower::ServiceExt::oneshot(app.clone(), make_req(body))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::NOT_IMPLEMENTED,
            "Anthropic-backed /v1/completions must surface as 501 \
             (default Bridge::complete returns BridgeError::Config)",
        );

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("the 501 must emit its zero-token UsageEvent")
            .expect("usage sink remains open");
        assert_eq!(ev.status_code, 501);
        assert_eq!(ev.error_class, "config", "{ev:?}");
        assert!(ev.error_message.contains("does not support"), "{ev:?}");
        assert_eq!((ev.prompt_tokens, ev.completion_tokens), (0, 0));
        assert!(ev.guardrail_enforced_hits.is_empty(), "{ev:?}");

        let body = serde_json::json!({
            "model": "claude-instruct",
            "prompt": "build version: 9.9.9"
        });
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("the masked 501 must emit its guardrail attribution")
            .expect("usage sink remains open");
        assert_eq!(ev.status_code, 501);
        assert_eq!((ev.prompt_tokens, ev.completion_tokens), (0, 0));
        assert_eq!(ev.guardrail_enforced_hits.len(), 1, "{ev:?}");
        assert_eq!(ev.guardrail_enforced_hits[0].action, "masked");
        assert_eq!(ev.applied_guardrails.len(), 1);
    }

    /// The same 501 path, but the guardrail FAILS OPEN instead of masking:
    /// the bypass reason, which leaves no enforced hit and no score, still
    /// lands on the unbilled event.
    #[tokio::test]
    async fn a_fail_open_bypass_alone_keeps_the_unbilled_event_alive() {
        use aisix_obs::UsageSink;
        use aisix_provider_anthropic::AnthropicBridge;

        const ANTHROPIC_PK_ID: &str = "22222222-2222-2222-2222-222222222222";

        let anthropic_pk: aisix_core::ProviderKey = serde_json::from_str(
            r#"{"display_name":"anthropic-up","api_key":"sk-ant-test","provider":"anthropic","adapter":"anthropic"}"#,
        )
        .unwrap();
        let anthropic_model: Model = serde_json::from_str(&format!(
            r#"{{"display_name":"claude-instruct","provider":"anthropic","model_name":"claude-3-haiku-20240307","provider_key_id":"{ANTHROPIC_PK_ID}"}}"#
        ))
        .unwrap();

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(ResourceEntry::new(ANTHROPIC_PK_ID, anthropic_pk, 1));
        snap.models
            .insert(ResourceEntry::new("m-anthropic", anthropic_model, 1));
        snap.apikeys.insert(apikey_entry(&["*"]));
        // Faults instead of deciding, input hook only.
        let row: aisix_core::Guardrail = serde_json::from_value(serde_json::json!({
            "name": "completions-fail-open",
            "enabled": true,
            "kind": "custom",
            "hook_point": "input",
            "fail_open": true,
            "script": "export function checkInput() { throw new Error('x'); }",
            "timeout_ms": 5000,
        }))
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-open", row, 1));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));

        let resp = tower::ServiceExt::oneshot(
            crate::build_router(state),
            make_req(serde_json::json!({"model": "claude-instruct", "prompt": "hi"})),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("a bypassed request must not have its event suppressed")
            .expect("usage sink remains open");
        assert_eq!(
            ev.guardrail_bypassed_reason, "custom_script_error",
            "{ev:?}"
        );
        // The premise: nothing else on this event could have kept it alive.
        assert!(ev.guardrail_enforced_hits.is_empty(), "{ev:?}");
        assert!(ev.guardrail_scores.is_empty(), "{ev:?}");
        assert!(ev.guardrail_monitor_hits.is_empty(), "{ev:?}");
        assert_eq!((ev.prompt_tokens, ev.completion_tokens), (0, 0));
    }

    /// A 200 response with NO `usage` block at all (vs `usage: {}`
    /// which is empty-but-present) emits an ESTIMATED usage event
    /// (AISIX-Cloud#1074) — the request must not stay invisible to
    /// billing. (Pre-#1074, per issue #403 audit LOW-1, this dropped
    /// the event entirely.)
    #[tokio::test]
    async fn estimates_usage_event_when_upstream_omits_usage_block_entirely() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // No `usage` key at all — distinct from `usage: {}`.
        let upstream_body = serde_json::json!({
            "id": "cmpl-no-usage",
            "object": "text_completion",
            "choices": []
        });
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "instruct", "prompt": "x"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("estimated UsageEvent must be emitted when `usage` is absent")
            .expect("usage_sink sender dropped");
        // prompt "x" = 1 token; no choices text → completion stays 0.
        assert_eq!(event.prompt_tokens, 1);
        assert_eq!(event.completion_tokens, 0);
        assert!(
            event.usage_estimated,
            "locally-counted tokens must be flagged"
        );
    }

    /// AISIX-Cloud#867 parity: a successful /v1/completions 200 must stamp
    /// the five per-PK telemetry attribution fields (provider_kind /
    /// provider_featured / branded_provider / pk_label / byo_label) onto the
    /// emitted UsageEvent, sourced from the resolved ProviderKey's
    /// `telemetry_tags` — exactly like `/v1/responses` and `/v1/embeddings`.
    /// Pre-fix the completions emitter left these at Default (wire NULL).
    #[tokio::test]
    async fn emits_provider_telemetry_tags_issue_867() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let upstream_body = serde_json::json!({
            "id": "cmpl-up-1",
            "object": "text_completion",
            "model": "gpt-3.5-turbo-instruct",
            "choices": [{"text": "hi", "index": 0, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
        });
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry_tagged(&upstream.uri()));
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({"model": "instruct", "prompt": "hello"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for /v1/completions 200")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.provider_kind, "catalog");
        assert!(ev.provider_featured);
        assert_eq!(ev.branded_provider, "openai");
        assert_eq!(ev.pk_label, "prod-completions-key");
    }

    /// #701: an upstream 5xx must mark the model's runtime status (cooldown)
    /// so a flapping upstream reached only via /v1/completions trips the
    /// circuit breaker like rerank/audio/chat. Pre-#701 the status stayed
    /// Healthy.
    #[tokio::test]
    async fn upstream_5xx_marks_cooldown_issue_701() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        // Cooldown is opt-in (AISIX-Cloud#1499). The subject here is that
        // this handler routes its failures through the cooldown
        // chokepoint at all, so the model has to ask for cooldown.
        let mut entry = model_entry("instruct");
        entry.value.cooldown = Some(aisix_core::CooldownConfig {
            enabled: Some(true),
            ..Default::default()
        });
        snap.models.insert(entry);
        snap.apikeys.insert(apikey_entry(&["*"]));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg()).without_cache();
        let app = crate::build_router(state.clone());

        let body = serde_json::json!({"model": "instruct", "prompt": "x"});
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        let status = state.runtime_status.status("m-1");
        assert!(
            status.cooldown_until.is_some(),
            "a 500 must mark the model in cooldown, got {status:?}"
        );
    }

    /// AISIX-Cloud#1330 / #1024: a guardrail BLOCK leaves this handler
    /// through `Err`, so the terminal usage event is the shared
    /// zero-token error event. That branch is the one an auditor reads —
    /// "which policy refused this request" — and a drain wired only into
    /// the success path misses it silently.
    #[tokio::test]
    async fn blocked_request_names_the_policy_on_the_usage_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-completions"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_usage_sink(UsageSink::new(tx)),
        );

        let resp = tower::ServiceExt::oneshot(
            app,
            make_req(serde_json::json!({"model": "my-completions", "prompt": "please BLOCKME"})),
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
    /// A `kind: "pii"` row whose one custom pattern masks a version string
    /// on input — the in-process rewrite this handler actually performs,
    /// as opposed to the keyword BLOCK the sibling test drives.
    fn masking_input_guardrail() -> ResourceEntry<aisix_core::Guardrail> {
        let g: aisix_core::Guardrail = serde_json::from_str(
            r#"{"name":"eda-mask","enabled":true,"hook_point":"input","kind":"pii","detectors":[],"custom_patterns":[{"name":"eda_version","regex":"version\\s*:\\s*(\\d+(?:\\.\\d+)+)","action":"mask","replacement":"***"}]}"#,
        )
        .unwrap();
        ResourceEntry::new("g-mask", g, 1)
    }

    /// AISIX-Cloud#1330 / #1024: the SUCCESS emitter drains too.
    ///
    /// The sibling test drives a refusal, which leaves through the shared
    /// error event — so on its own it would stay green if the drain were
    /// deleted from the success path. An enforcing MASK is the case that
    /// only the success emitter can report, and the case a masking
    /// deployment lives on: the request is served, nothing errors, and
    /// without the drain the /logs row is indistinguishable from one no
    /// guardrail touched.
    #[tokio::test]
    async fn masked_request_names_the_policy_on_the_usage_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "text_completion",
                "choices": [{"text": "ok", "index": 0, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, masking_input_guardrail());

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_usage_sink(UsageSink::new(tx)),
        );

        let resp = tower::ServiceExt::oneshot(
            app,
            make_req(serde_json::json!({"model": "instruct", "prompt": "build version: 9.9.9 ok"})),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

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

    /// `/v1/completions` refuses `stream: true`, so it has no stream to
    /// defer its line to and writes it where it always did — at the handler
    /// tail. What AISIX-Cloud#1571 adds here is the second figure, and on a
    /// buffered request the two are the same number: the caller waited for
    /// the whole response, which is the whole request.
    #[tokio::test]
    async fn a_buffered_request_reports_one_line_whose_duration_is_its_latency() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-abc",
                "object": "text_completion",
                "created": 1_700_000_000i64,
                "model": "gpt-3.5-turbo-instruct",
                "choices": [{"text": " is a test", "index": 0, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("instruct"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let capture = crate::test_log::Capture::install();
        let resp = tower::ServiceExt::oneshot(
            app,
            make_req(serde_json::json!({"model": "instruct", "prompt": "Say this"})),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = to_bytes(resp.into_body(), 65536).await.unwrap();

        let line = capture.only("a buffered request");
        assert_eq!(line.status(), 200);
        assert_eq!(line.field("path").as_deref(), Some("/v1/completions"));
        assert_eq!(
            line.num("duration_ms"),
            line.num("downstream_latency_ms"),
            "nothing is streamed here, so the wait and the request are the same span",
        );
    }
}
