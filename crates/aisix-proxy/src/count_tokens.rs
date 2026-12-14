//! `POST /v1/messages/count_tokens` — Anthropic token-counting passthrough.
//!
//! The Anthropic SDK exposes this as `anthropic.messages.countTokens(...)`,
//! the documented endpoint customers use to size a prompt (messages +
//! system + tools + images) before issuing a paid `/v1/messages` call.
//! Claude Code and most Anthropic-SDK apps call it, so a gateway that
//! omits the route forces callers to over-provision or bypass it (#418).
//!
//! This is the sibling sub-route of `/v1/messages`: same model-alias
//! resolution, same `x-api-key` + `anthropic-version` auth shape, same
//! Anthropic-shape error envelope (#336). The only differences from the
//! `/v1/messages` Anthropic passthrough are the upstream suffix
//! (`/messages/count_tokens`), the absence of streaming, and the tiny
//! `{"input_tokens": <int>}` response, which is forwarded verbatim.
//!
//! Guardrails: the **input** hook runs here, exactly as on `/v1/messages`;
//! the **output** hook does not (#555, revising #545).
//!
//! The two halves are asymmetric because the endpoint is. The response is
//! `{"input_tokens": <int>}` — the provider generated nothing, so an output
//! guardrail has no content to moderate and running one would be theatre.
//! The REQUEST is a different matter: this route ships the caller's entire
//! `system` + `messages` + `tools` payload to the provider, which is
//! precisely the transmission a PII / DLP / data-exfiltration guardrail
//! exists to govern. The original exemption argued the same payload gets
//! scanned when the caller issues the real `/v1/messages` call — but nothing
//! obliges a caller to ever issue it. `count_tokens` on its own is a
//! complete egress channel, and an operator's input policy was silently not
//! applied to it.
//!
//! Mask-action rules rewrite the body here too, before it is forwarded. That
//! also keeps the answer honest: `/v1/messages` masks the same spans, so the
//! count now describes the body the gateway would really send.
//!
//! Telemetry: this route is NOT metered and still emits a terminal
//! `UsageEvent` on every outcome, with `prompt_tokens`/`completion_tokens`
//! at zero. Those are two different questions, and the route answered only
//! the first: it generates nothing, so there is nothing to bill — but it
//! does forward the caller's whole payload to a real upstream, so every
//! question Logs exists to answer (did this request happen, which key sent
//! it, how long did it take, did a guardrail refuse it) had no row to read.
//! A refusal was the sharp end: `/v1/messages/count_tokens` can be blocked
//! by an input guardrail, and a refusal that emits no event is a 422 the
//! caller definitely saw and the "Guardrail blocks" view cannot find
//! (AISIX-Cloud#1435, the same failure mode as AISIX-Cloud#1428).
//! `guardrail_coverage`'s census asserts the reporting half over the
//! surfaces it reads out of the router, so this cannot regress quietly.
//!
//! Scope: Anthropic-backed models only. `count_tokens` has no upstream
//! equivalent for OpenAI/Gemini/DeepSeek, so a non-Anthropic Model is
//! rejected with a 400 at the gateway boundary (parallel to `/v1/rerank`
//! §168 / `/v1/responses` §4.6) rather than dispatched to an upstream
//! that would 404 — and rather than the gateway emitting a misleading
//! 404 of its own, which was the bug this route closes.
//!
//! Reference:
//! - Anthropic Count Message Tokens API:
//!   <https://platform.claude.com/docs/en/api/messages-count-tokens>
//!   (`POST /v1/messages/count_tokens` → `{"input_tokens": <int>}`).
//! - Other OpenAI-compatible gateways expose the same route as a
//!   user-facing passthrough and hit the identical "route missing from
//!   the list" bug.

use aisix_obs::AccessLog;
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue};
use axum::response::Response;
use axum::Json;
use serde_json::Value;
use std::time::{Duration, Instant};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::messages::ANTHROPIC_VERSION;
use crate::state::ProxyState;

pub async fn count_tokens(
    State(state): State<ProxyState>,
    auth: Result<AuthenticatedKey, ProxyError>,
    client: ClientContext,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    // Auth / body-extractor rejections must render the Anthropic-shape
    // envelope so the Claude SDK's parser recognises them (#336) — same
    // policy as /v1/messages. The shared helper keeps the body-rejection
    // discrimination (malformed JSON vs 413 cap vs transport error) in
    // lockstep with the sibling route.
    let auth = match auth {
        Ok(a) => a,
        Err(e) => return e.into_anthropic_response(),
    };
    let started = Instant::now();
    let Json(mut body) = match body {
        Ok(j) => j,
        // Answer through `reject` — see messages.rs.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/messages/count_tokens",
                &client.request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::Anthropic,
                crate::error::proxy_error_from_json_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };

    let request_id = client.request_id.clone();
    let api_key_id = auth.entry.id.clone();

    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();

    // Filled inside `dispatch`, so the failure branch — where a guardrail
    // block lands — stamps the enforced hits too (AISIX-Cloud#1330 / #1024).
    let mut screening = InputScreening::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();
    match dispatch(
        &state,
        &snapshot,
        &auth,
        &mut body,
        &request_id,
        &client,
        &mut screening,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            let elapsed = started.elapsed();
            let status = success.response.status().as_u16();
            // One ProviderKey lookup per completion (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            crate::request_metrics::record(
                &state,
                "/v1/messages/count_tokens",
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
                crate::attempt::answered_error_source(false, &routing),
                elapsed,
            );
            // One zero-token event per attempt that failed first (#655);
            // the winner's is the terminal one below.
            crate::usage_attr::emit_failed_attempts_as(
                &state,
                &snapshot,
                crate::operation::COUNT_TOKENS,
                "anthropic",
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &screening.applied,
                &routing.attempts,
                false,
                false,
                Vec::new(),
                crate::redact::RedactionCounts::new(),
                &screening.audit,
            );
            emit_usage_event(
                &state,
                &snapshot,
                &pk,
                &request_id,
                &success.model_id,
                &model_name,
                &api_key_id,
                status,
                success.upstream_elapsed,
                elapsed,
                &client,
                &screening,
                routing.winner(),
            );
            // After the event: the count's id comes off the provider's
            // response head, which the event took.
            let provider_request_id = crate::attribution::terminal_provider_request_id();
            emit_access_log(
                &model_name,
                &success.provider,
                &api_key_id,
                status,
                elapsed,
                &request_id,
                Some(&provider_request_id),
                None,
                &routing,
            );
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
                Some(&err),
                &routing,
            );
            let metric_model = crate::usage_attr::metric_model_label(&snapshot, &model_name);
            // AISIX-Cloud#1325: name the target the request died on. This
            // branch used to emit `Upstream::default()`, so a 502 from a
            // real provider landed on `provider="unknown"` while the same
            // key's successes landed on the real one.
            crate::request_metrics::record(
                &state,
                "/v1/messages/count_tokens",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                crate::attempt::error_source(&err),
                elapsed,
            );
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            crate::usage_attr::note_client_error_body(&snapshot, || err.anthropic_body());
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts_as(
                &state,
                &snapshot,
                crate::operation::COUNT_TOKENS,
                "anthropic",
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &screening.applied,
                &routing.attempts,
                failed_terminal,
                err.is_guardrail_block(),
                screening.monitor_hits.clone(),
                screening.redactions.clone(),
                &screening.audit,
            );
            // A failed count_tokens is a request the operator has to be
            // able to find, and a guardrail refusal is the one that must
            // carry the flag the "Guardrail blocks" view filters on. A
            // failure no attempt answers for — pre-dispatch — is this one
            // zero-token terminal event.
            if !failed_terminal {
                crate::usage_attr::emit_error_usage_event(
                    &state,
                    &snapshot,
                    crate::operation::COUNT_TOKENS,
                    "anthropic",
                    &request_id,
                    &model_name,
                    &api_key_id,
                    status,
                    crate::usage_attr::EventError::of(&err),
                    err.is_guardrail_block(),
                    &client,
                    crate::usage_attr::applied_guardrails(&screening.audit),
                    crate::usage_attr::enforced_hits(&screening.audit),
                    crate::usage_attr::guardrail_scores(&screening.audit),
                    crate::usage_attr::bypass_reason(&screening.audit),
                );
            }
            // Anthropic-shape envelope (#336) — count_tokens callers are
            // the Anthropic SDK, not OpenAI-compatible clients.
            err.into_anthropic_response()
        }
    }
}

/// What the input hook produced, for the terminal `UsageEvent` to carry.
///
/// An out-param rather than part of [`CountTokensSuccess`] because the
/// failure branch needs it too — a guardrail refusal IS the error, so the
/// error event is the one that must not drop the audit.
#[derive(Default)]
struct InputScreening {
    /// The request's ENFORCE-mode audit handle (AISIX-Cloud#1330).
    audit: crate::usage_attr::GuardrailAudit,
    /// The `{kind, hook}` set of guardrails that governed the request
    /// (#379 parity) — surfaced on the event so Logs can show them.
    applied: Vec<aisix_core::AppliedGuardrail>,
    /// Monitor-mode observations (AISIX-Cloud#562).
    monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// Per-detector PII mask counts (#932/#696). Empty = no redaction.
    redactions: crate::redact::RedactionCounts,
}

/// Run the resolved input guardrail chain over the Anthropic-shaped body,
/// blocking before dispatch and writing mask-action rewrites back into
/// `body` (which is what `count_tokens_to_target` forwards upstream).
///
/// Deliberately mirrors `messages::dispatch_inner`'s block rather than
/// sharing a helper with it: that one threads the same telemetry through a
/// retrying per-attempt emitter, and this route has a single terminal
/// event. Keeping the shapes parallel is what the `guardrail_coverage`
/// census asserts.
async fn screen_input(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    model_entry: &aisix_core::ResourceEntry<aisix_core::Model>,
    model_name: &str,
    body: &mut Value,
    screening: &mut InputScreening,
) -> Result<(), ProxyError> {
    let chain = state
        .guardrail_index
        .resolve(&aisix_guardrails::RequestContext {
            passthrough_route_id: "",
            model_id: &model_entry.id,
            model_tags: Some(&model_entry.value.tags),
            mcp_server_id: "",
            api_key_id: &auth.entry.id,
            team_id: auth.key().team_id.as_deref(),
        });
    screening.applied = chain.applied().to_vec();
    screening.audit = chain.audit_log();
    if chain.is_empty() {
        return Ok(());
    }
    // Fail closed on a body the scanner cannot read — see the same arm in
    // `messages.rs`. Only when some guardrail would both read the request
    // and refuse when it cannot evaluate it.
    let chat = match aisix_provider_anthropic::parse_inbound_request_for_scan(body) {
        Ok(chat) => chat,
        Err(err) => {
            if !aisix_guardrails::Guardrail::refuses_unevaluable_input(&chain) {
                tracing::debug!(
                    guardrail_hook = "input",
                    model = %model_name,
                    error = %err,
                    "cannot scan /v1/messages/count_tokens body for guardrails; \
                     nothing attached both reads the request and fails closed",
                );
                // See the same arm in `messages.rs`: unscreened is a
                // bypass, under the tag the fail-closed direction uses.
                chain.record_unevaluable_input_bypass(crate::error::TAG_UNSCANNABLE_BODY);
                return Ok(());
            }
            tracing::warn!(
                guardrail_hook = "input",
                model = %model_name,
                error = %err,
                "cannot scan /v1/messages/count_tokens body for guardrails; blocking",
            );
            return Err(crate::error::guardrail_block_error(
                "request",
                None,
                Some(crate::error::TAG_UNSCANNABLE_BODY),
            ));
        }
    };
    let (verdict, monitor_hits) =
        aisix_guardrails::Guardrail::check_input_non_segment_observed(&chain, &chat).await;
    screening.monitor_hits = monitor_hits;
    // Same scan-only submission as `/v1/messages` — the two routes screen
    // the same body with the same chain and must reach the same verdict.
    let signed_reasoning = crate::redact::anthropic_signed_reasoning_texts(body);
    let verdict = crate::redact::moderate_body_scanning(
        &chain,
        crate::redact::Direction::Input,
        Some(chat.model.as_str()),
        verdict,
        &mut screening.redactions,
        // The segment pass's monitor-mode observations belong on the same
        // event as the non-segment ones above. A throwaway `Vec` here made
        // this route report fewer monitor hits than `/v1/messages` for an
        // identical body and chain — and the scan-only channel feeds this
        // pass more text, so the gap would have widened.
        &mut screening.monitor_hits,
        signed_reasoning,
        |g| crate::redact::redact_anthropic_request(g, body),
    )
    .await;
    if let aisix_guardrails::GuardrailVerdict::Block {
        reason,
        guardrail_name,
        unavailable,
    } = verdict
    {
        tracing::warn!(
            guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
            guardrail_hook = "input",
            model = %model_name,
            reason = %reason,
            "guardrail blocked /v1/messages/count_tokens request",
        );
        // A blocked request exports what the success path would have sent.
        if crate::usage_attr::content_cap(snapshot).is_some() {
            crate::redact::redact_anthropic_request(&chain.without_audit(), body);
            crate::usage_attr::note_failure_request(snapshot, || body.to_string());
        }
        return Err(crate::error::guardrail_block_error(
            "request",
            guardrail_name.as_deref(),
            unavailable.as_deref(),
        ));
    }
    // Mask-action rules rewrite the body that is about to be forwarded.
    // Merged, not discarded: `/v1/messages` merges the same pass into the
    // counts its event reports (#932), and the two routes screen the same
    // body with the same chain — a mask this side under-reported would
    // read as the sibling route masking more of the same payload.
    crate::redact::merge_counts(
        &mut screening.redactions,
        crate::redact::redact_anthropic_request(&chain, body),
    );
    Ok(())
}

/// What the winning attempt resolved, for the request-metric label set —
/// which has to match what chat / messages / responses report
/// (AISIX-Cloud#1234) — and for the terminal `UsageEvent`.
struct CountTokensSuccess {
    response: Response,
    provider: String,
    upstream_model: String,
    provider_key_id: String,
    /// The DISPATCHED target's Model row id: a group resolves to one of
    /// its members, and `UsageEvent::model_id` records that target while
    /// `requested_model` keeps the alias the caller addressed.
    model_id: String,
    /// How long the WINNING attempt took. Not the handler's own elapsed:
    /// this route fails over across a group's Anthropic targets and
    /// retries within one, so on a group the two diverge by every attempt
    /// that lost — and `upstream_latency_ms` is attempt-scoped everywhere
    /// else in Logs (`downstream_latency_ms` is the request-scoped one).
    upstream_elapsed: Duration,
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    body: &mut Value,
    request_id: &str,
    client: &ClientContext,
    screening: &mut InputScreening,
    routing: &mut crate::attempt::RoutingTelemetry,
) -> Result<CountTokensSuccess, ProxyError> {
    crate::usage_attr::note_failure_request(snapshot, || body.to_string());
    let model_name = body
        .get("model")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ProxyError::InvalidRequest("`model` field missing".into()))?
        .to_string();

    let model_entry = crate::model_resolve::resolve_model(snapshot, &model_name)
        .ok_or_else(|| ProxyError::ModelNotFound(model_name.clone()))?;

    if !auth.key().can_access(snapshot, &model_name) {
        return Err(ProxyError::ModelForbidden(model_name.clone()));
    }

    // Client-IP allowlist gate (#557): reject before quota / upstream.
    crate::dispatch::check_ip_access(&model_entry.value, &client.source_ip)?;
    let semantic_routes =
        crate::semantic::authorize_routes(snapshot, &model_entry.value, &model_name, auth.key())?;

    // Input guardrails (#555). Same chain, same order and same ordering
    // rationale as the `/v1/messages` sibling: before the reservation, so a
    // content-policy refusal doesn't burn an RPM slot. See the module doc
    // for why the input hook applies here and the output hook does not.
    screen_input(
        state,
        snapshot,
        auth,
        &model_entry,
        &model_name,
        body,
        screening,
    )
    .await?;
    crate::usage_attr::note_failure_request(snapshot, || body.to_string());

    let model_rl =
        crate::quota::ModelRateLimit::from_model(&model_name, &model_entry.id, &model_entry.value);
    // Never token-committed — count_tokens burns no generation tokens; the
    // drop at return releases the concurrency slots.
    let mut reservation = crate::quota::enforce(state, snapshot, auth, Some(&model_rl)).await?;

    // Resolve the attempt list (routing-aware). A target that cannot count
    // is dropped before the group's strategy and its `max_fallbacks` cut,
    // so a group whose countable member sits behind one that cannot still
    // counts; one not yet known (an unresolved application inference
    // profile) stays, and is judged once prepared in the loop below. A
    // direct model resolves to itself (#471). A semantic router decides as
    // /v1/messages does, its decision call included, among the targets
    // that can count.
    let may_count = |model: &aisix_core::Model| {
        counts_anthropic_tokens(state, snapshot, model) != Counting::Cannot
    };
    let budget_gate = crate::budget::gate(state, snapshot)
        .with_credential_surface(crate::dispatch::CredentialSurface::CountTokens);
    let plan = crate::dispatch_plan::plan(
        state,
        snapshot,
        &model_name,
        &model_entry,
        semantic_routes,
        request_id,
        |blocks| crate::semantic::anthropic_prompt(body, blocks),
        crate::routing::RoutingRequest {
            tags: &client.routing_tags,
            headers: Some(&client.headers),
            api_key_id: auth.entry.id.as_str(),
            source_ip: &client.source_ip,
            // No context pin: it names the member whose upstream issued
            // the state, often one that cannot count (Gemini, an
            // OpenAI-compatible endpoint), and would push a member that can
            // out of the attempt cut.
            context_origin: None,
            target_filter: Some(crate::routing::TargetFilter::CountTokens {
                counts: &may_count,
                model_name: &model_name,
            }),
            budget: Some(&budget_gate),
            checked_ancestor_tags: None,
            client: Some(client),
        },
        crate::semantic::SessionRequest {
            metadata: body.get("metadata"),
            create_pins: false,
        },
    )
    .await;
    let plan = crate::quota::refund_budget_refusal(plan, &mut reservation).await?;
    plan.reserve_group(state, snapshot, auth, &mut reservation)
        .await?;
    let attempt_models = &plan.attempts;
    let retry_on_429 = plan.retry_on_429(&model_entry.value);
    let fallback_statuses: &[u16] = plan.fallback_statuses(&model_entry.value);

    // Also arms the per-target quota pass the request gate deferred a
    // routing/semantic parent's model-property policies to.
    let is_routing_request = crate::dispatch_plan::is_routing_request(&model_entry.value);
    *routing = crate::attempt::RoutingTelemetry::for_request(&model_entry.value.display_name)
        .with_trace(client.trace.clone());
    let mut last_err: Option<ProxyError> = None;
    let mut any_anthropic = false;
    let mut target_gate = crate::quota::TargetGate::new(
        plan.quota_parent(&model_entry),
        &model_name,
        crate::dispatch::CredentialSurface::CountTokens,
    );
    'targets: for (target_idx, target) in attempt_models.iter().enumerate() {
        crate::dispatch::prepare_target_model(&state.hub, snapshot, &target.model).await;
        // Only a target not yet known when the list was cut can fail this
        // now: an application inference profile that names no Claude model.
        if counts_anthropic_tokens(state, snapshot, &target.model) != Counting::Counts {
            continue;
        }
        any_anthropic = true;
        let pk_id = crate::dispatch::resolve_provider_key(snapshot, &target.model)
            .map(|e| e.id.clone())
            .unwrap_or_default();
        // The routing target's name on the attempt record; empty for a
        // direct model, whose `model_id` already identifies it.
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
        // Same-target retries before failing over, like the other
        // group-capable endpoints. This loop had fail-over only: a
        // transient 502 on the sole Anthropic target failed the request
        // outright even with a retry budget configured.
        //
        // "Another target queued" counts only targets known to count: an
        // unresolved application inference profile behind this one may name
        // no Claude model, and treating it as a fallback would suppress the
        // default budget on the only target that can actually serve.
        let has_usable_fallback = attempt_models[target_idx + 1..]
            .iter()
            .any(|t| counts_anthropic_tokens(state, snapshot, &t.model) == Counting::Counts);
        let budget = crate::routing::effective_retries(
            &target.model,
            plan.group_retries(&model_entry.value),
            state.default_retries,
            has_usable_fallback,
        );
        for attempt_idx in 0..=budget.attempts {
            if attempt_idx > 0 {
                let hint = last_err.as_ref().and_then(|e| match e {
                    ProxyError::Bridge(be) => crate::routing::retry_after_hint(be),
                    _ => None,
                });
                tokio::time::sleep(crate::routing::retry_backoff(attempt_idx as u32, hint)).await;
            }
            let (index, kind) = routing.begin_attempt(attempt_target);
            // Reserve THIS target's own model rate-limit layers for every
            // attempt, retries included (AISIX-Cloud#1087, #1954);
            // over-limit → skip it and try the remaining targets.
            let _member_reservation = match target_gate
                .reserve(
                    state,
                    snapshot,
                    auth,
                    &mut reservation,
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
                        (index, kind),
                        attempt_target,
                        &pk_id,
                        &e,
                    );
                    last_err = Some(e);
                    continue 'targets;
                }
            };
            let attempt_started = Instant::now();
            match count_tokens_to_target(
                state,
                snapshot,
                body,
                &target.model,
                &target.id,
                plan.timeouts(&target.model, &model_entry.value, state.default_timeouts),
                request_id,
                client,
            )
            .await
            {
                Ok(mut success) => {
                    routing.record(
                        state,
                        crate::attempt::AttemptRecord {
                            index,
                            kind,
                            target_model: target_model.clone(),
                            target_model_id: target.id.clone(),
                            provider_key_id: success.provider_key_id.clone(),
                            status: success.response.status().as_u16(),
                            success: true,
                            error_class: String::new(),
                            error_message: String::new(),
                            latency_ms: crate::attempt::ms_since(attempt_started),
                            dispatched: true,
                        },
                    );
                    if state.expose_debug_headers {
                        crate::dispatch_plan::insert_route_header(
                            success.response.headers_mut(),
                            plan.semantic_route.as_deref(),
                        );
                    }
                    return Ok(success);
                }
                Err(e) => {
                    let (error_class, error_message) = crate::attempt::attempt_error_from_proxy(&e);
                    routing.record(
                        state,
                        crate::attempt::AttemptRecord {
                            index,
                            kind,
                            target_model: target_model.clone(),
                            target_model_id: target.id.clone(),
                            provider_key_id: pk_id.clone(),
                            status: e.status().as_u16(),
                            success: false,
                            error_class,
                            error_message,
                            latency_ms: crate::attempt::ms_since(attempt_started),
                            dispatched: crate::attempt::attempt_reached_upstream(&e),
                        },
                    );
                    let retryable = matches!(
                        &e,
                        ProxyError::Bridge(be) if crate::routing::is_retryable(be, retry_on_429, fallback_statuses)
                    );
                    crate::routing::log_attempt_failure(
                        request_id,
                        &target.model.display_name,
                        attempt_idx + 1,
                        &e,
                        retryable,
                        fallback_statuses,
                    );
                    // See `RetryBudget::covers`: a default budget skips
                    // same-target retries for timeouts; fail-over is
                    // unaffected (the outer loop still moves on).
                    let budget_covers = match &e {
                        ProxyError::Bridge(be) => budget.covers(be),
                        _ => true,
                    };
                    last_err = Some(e);
                    // A platform's token-counting API serves fewer models and
                    // regions than its Messages route, so a refusal there moves
                    // on to the group's next target rather than ending the
                    // request a target behind it could have answered.
                    if !retryable
                        && crate::dispatch::anthropic_platform_bridge(
                            &state.hub,
                            snapshot,
                            &target.model,
                        )
                        .is_some()
                        && (has_usable_fallback
                            || prepared_fallback(
                                state,
                                snapshot,
                                &attempt_models[target_idx + 1..],
                            )
                            .await)
                    {
                        break;
                    }
                    if !retryable {
                        return Err(last_err.unwrap_or(ProxyError::ProviderUnavailable));
                    }
                    if !budget_covers {
                        break;
                    }
                }
            }
        }
    }

    // No Anthropic target to serve count_tokens. Reject at the boundary
    // with a 400 (parallel to /v1/rerank's provider gate) rather than
    // dispatching to an upstream that would 404.
    target_gate.refund_unserved(&mut reservation).await;
    if !any_anthropic {
        return Err(not_countable(&model_name));
    }
    Err(last_err.unwrap_or(ProxyError::ProviderUnavailable))
}

/// The refusal when nothing behind `model_name` can count.
pub(crate) fn not_countable(model_name: &str) -> ProxyError {
    ProxyError::InvalidRequest(format!(
        "model `{model_name}` is not backed by an Anthropic-protocol upstream; \
         /v1/messages/count_tokens requires a provider key that either uses \
         the anthropic adapter or declares `apis.messages`, or a Claude model \
         on Amazon Bedrock or Vertex AI"
    ))
}

/// Whether one of `rest` answers this route once its model is prepared (an
/// application inference profile resolved). Asked only when a target has
/// refused, so a request its first target answers looks up no fallback.
async fn prepared_fallback(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    rest: &[crate::routing::AttemptModel],
) -> bool {
    for t in rest {
        crate::dispatch::prepare_target_model(&state.hub, snapshot, &t.model).await;
        if counts_anthropic_tokens(state, snapshot, &t.model) == Counting::Counts {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Counting {
    Counts,
    Cannot,
    /// The target's model id names no model until it is prepared.
    Unknown,
}

/// Whether a target answers this route: an Anthropic-protocol upstream, or
/// Claude on a platform with a token-counting API of its own.
fn counts_anthropic_tokens(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    model: &aisix_core::Model,
) -> Counting {
    if crate::dispatch::speaks_anthropic(snapshot, model)
        || crate::dispatch::anthropic_platform_bridge(&state.hub, snapshot, model).is_some()
    {
        Counting::Counts
    } else if crate::dispatch::awaits_preparation(&state.hub, snapshot, model) {
        Counting::Unknown
    } else {
        Counting::Cannot
    }
}

/// Dispatch one concrete target's count_tokens passthrough. The route is
/// a sub-route of `/v1/messages` and rides the same declaration, so it
/// resolves against that surface's own base when the Provider Key names
/// one and against `api_base` otherwise. The caller has already confirmed
/// the target speaks the Anthropic protocol (`dispatch::speaks_anthropic`).
#[allow(clippy::too_many_arguments)]
async fn count_tokens_to_target(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    body: &Value,
    model: &aisix_core::Model,
    model_id: &str,
    // Deadlines resolved by the caller across target → group → deployment
    // default (`routing::effective_timeouts`); this fn only applies them.
    timeouts: crate::routing::TimeoutBudget,
    request_id: &str,
    client: &ClientContext,
) -> Result<CountTokensSuccess, ProxyError> {
    let attempt_started = Instant::now();
    let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;
    let upstream_model = crate::dispatch::require_upstream_model(model)?.to_string();
    let platform = crate::dispatch::anthropic_platform_bridge(&state.hub, snapshot, model);
    // Counted for the history `/v1/messages` would send this target.
    let replayed =
        crate::dispatch::replay_native_envelopes(state, snapshot, model, platform.is_some(), body);
    let body = replayed.as_ref();
    if let Some(bridge) = platform {
        return platform_count_tokens(
            state,
            bridge,
            body,
            model,
            model_id,
            timeouts,
            &pk_entry,
            upstream_model,
            request_id,
            client,
            attempt_started,
        )
        .await;
    }
    let api_key = crate::dispatch::require_api_key(&pk_entry.value, model)?;
    // Only the outbound wire bytes outlive this block — see
    // `crate::util::outbound_json`.
    let body = {
        // Same billing-attribution strip as `/v1/messages` (see
        // `messages::dispatch_to_target`). This route only ever dispatches to
        // an Anthropic-protocol upstream, but that includes third-party ones,
        // and the count it returns must be the count for the body the sibling
        // route would actually send — which, for Anthropic's own API, is also
        // without unsigned thinking blocks.
        let body = if crate::dispatch::is_first_party_anthropic(snapshot, model) {
            aisix_provider_anthropic::strip_unsigned_thinking_blocks(body)
        } else {
            aisix_provider_anthropic::strip_billing_header_attribution(body)
        };
        // This route dispatches only to Anthropic-protocol upstreams, which
        // read the mapped effort themselves, so the mapping outcome the
        // cross-provider bridge needs has no consumer here.
        let (mapped, _) = crate::effort_mapping::anthropic_request(body.as_ref(), model);
        let body = match mapped {
            std::borrow::Cow::Owned(mapped) => std::borrow::Cow::Owned(mapped),
            std::borrow::Cow::Borrowed(_) => body,
        };
        let only_model_renamed = match &body {
            std::borrow::Cow::Borrowed(body) => {
                crate::util::model_only_fields(body, &pk_entry.value, Some("messages"))
            }
            _ => None,
        };
        if let Some(fields) = only_model_renamed {
            crate::util::outbound_json(&crate::util::ModelRenamed {
                fields,
                model: &upstream_model,
            })?
        } else {
            let mut body = body.into_owned();

            // Rewrite the `model` field to the upstream value, exactly as the
            // /v1/messages passthrough does — the caller speaks the gateway's
            // display name; the upstream expects its own id.
            if let Some(m) = body.get_mut("model") {
                *m = Value::String(upstream_model.clone());
            }
            // A Gemini thought signature riding in a tool id is for Gemini only.
            if let Some(messages) = body.get_mut("messages") {
                aisix_gateway::tool_calls::strip_thought_signatures_in_body(messages);
            }

            // Apply the PK's `request.*` override block to the outbound body,
            // identically to the /v1/messages passthrough — count_tokens shares
            // the same Anthropic ProviderKey, so operator-configured renames /
            // constraints / defaults must reach this sibling route too. Apply
            // order matches §5: renames → constraints → defaults; each is a
            // no-op when its configured map is empty.
            if let Some(r) = pk_entry.value.request.as_ref() {
                aisix_provider_openai::overrides::apply_param_renames(&mut body, &r.param_renames);
                if let Some(constraints) = &r.param_constraints {
                    aisix_provider_openai::overrides::apply_param_constraints(
                        &mut body,
                        constraints,
                    );
                }
                aisix_provider_openai::overrides::apply_default_body_fields(
                    &mut body,
                    &r.default_body_fields,
                );
            }

            crate::util::outbound_json(&body)?
        }
    };

    // `build_anthropic_url` tolerates an api_base with or without `/v1` (the
    // Anthropic dashboard placeholder and copy-pasted full URLs both
    // resolve to `…/v1/messages/count_tokens`).
    let url = aisix_gateway::url_cache::cached_endpoint_url(
        &pk_entry.id,
        "proxy/messages/count_tokens",
        // Every resolve_base_url_for input (#1017) via the shared constructor.
        &crate::dispatch::pk_surface_url_fingerprint(
            &pk_entry.value,
            aisix_core::ApiSurface::Messages,
        ),
        || {
            let base = crate::dispatch::resolve_base_url_for(
                &pk_entry.value,
                aisix_core::ApiSurface::Messages,
            )?;
            Ok::<_, crate::error::ProxyError>(crate::dispatch::build_anthropic_url(
                &base,
                "/messages/count_tokens",
            ))
        },
    )?;

    // Build the outbound HeaderMap explicitly so the PK's
    // `request.default_headers` / `request.forward_client_headers` can
    // inject operator-supplied and allowlisted client headers (e.g.
    // `anthropic-beta`) via the shared apply pipeline. The bridge-owned
    // headers (x-api-key, anthropic-version, content-type,
    // x-aisix-request-id) are inserted FIRST; `apply_request_headers`
    // skips keys already present + the reserved auth-header blacklist
    // (`x-api-key`), so neither source can clobber auth here
    // (ai-gateway#337). Anthropic auth shape:
    // `x-api-key` + `anthropic-version`, NOT `Authorization: Bearer`.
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
        &crate::dispatch::upstream_header_ctx(
            &pk_entry.value,
            &pk_entry.id,
            model,
            model_id,
            client,
        ),
    )
    .note_auth_source("x-api-key");
    crate::messages::forward_client_anthropic_beta(&mut headers, client);

    let client = crate::http_client::client_for(pk_entry.value.upstream_connection().as_ref());
    let mut req = url.post_on(&client).headers(headers).body(body);
    // #554: count_tokens is non-streaming; apply the E2E request timeout.
    if let Some(d) = timeouts.request {
        req = req.timeout(d);
    }
    let send_started = Instant::now();
    let upstream_resp = req
        .send()
        .await
        .map_err(|e| {
            crate::cooldown::note_failure(
                &state.runtime_status,
                model_id,
                model.cooldown.as_ref(),
                crate::dispatch::reqwest_error_to_bridge(&e, send_started),
            )
        })
        .map_err(ProxyError::Bridge)?;
    let upstream_resp = aisix_gateway::tap_upstream_response(upstream_resp);

    let status = upstream_resp.status();

    if !status.is_success() {
        let err = aisix_provider_anthropic::map_http_error(status, upstream_resp).await;
        if let Some((ttl, reason)) = crate::cooldown::decide_cooldown(&err, model.cooldown.as_ref())
        {
            state.runtime_status.mark_cooldown(model_id, ttl, reason);
        }
        return Err(ProxyError::Bridge(err));
    }

    // Forward the `{"input_tokens": <int>}` response body verbatim — the
    // gateway adds nothing to the token-counting contract.
    let upstream_headers = upstream_resp.headers().clone();
    let body_bytes = aisix_gateway::upstream_body(upstream_resp)
        .await
        .map_err(|e| {
            crate::cooldown::note_failure(
                &state.runtime_status,
                model_id,
                model.cooldown.as_ref(),
                aisix_gateway::upstream_body_read_error(&e),
            )
        })
        .map_err(ProxyError::Bridge)?;
    if let Some(err) = aisix_gateway::in_band_error_body(&body_bytes)
        .as_ref()
        .and_then(aisix_provider_anthropic::wire::body_in_band_error)
    {
        return Err(ProxyError::Bridge(crate::cooldown::note_failure(
            &state.runtime_status,
            model_id,
            model.cooldown.as_ref(),
            err,
        )));
    }

    state.health.record_success(&model.display_name);
    state.runtime_status.mark_healthy(model_id);

    let mut resp = axum::response::Response::new(axum::body::Body::from(body_bytes));
    if let Some(ct) = upstream_headers.get("content-type") {
        if let Ok(hv) = HeaderValue::from_bytes(ct.as_bytes()) {
            resp.headers_mut()
                .insert(axum::http::header::CONTENT_TYPE, hv);
        }
    }
    // Only emit the request-id header when it parses — matching the
    // /v1/messages handler. An empty fallback value would hurt log
    // correlation more than an absent header.
    if let Ok(hv) = HeaderValue::from_str(request_id) {
        resp.headers_mut()
            .insert(HeaderName::from_static("x-aisix-request-id"), hv);
    }

    Ok(CountTokensSuccess {
        response: resp,
        // The target model's own vendor id, as every other endpoint
        // labels it. This used to read "anthropic" on the grounds that
        // the loop only dispatches Anthropic targets — true of the wire,
        // never of the vendor: a `byo` + `adapter: anthropic` key already
        // reported `byo` on /v1/chat/completions, and a Provider Key that
        // declares `apis.messages` brings any vendor down this path.
        provider: model
            .provider
            .as_deref()
            .unwrap_or("unknown")
            .to_ascii_lowercase(),
        upstream_model,
        provider_key_id: pk_entry.id.to_string(),
        model_id: model_id.to_string(),
        upstream_elapsed: attempt_started.elapsed(),
    })
}

/// count_tokens for Claude on a platform, on the platform's own
/// token-counting API, with the same body rewrites `/v1/messages` gives
/// that target.
#[allow(clippy::too_many_arguments)]
async fn platform_count_tokens(
    state: &ProxyState,
    bridge: std::sync::Arc<dyn aisix_gateway::Bridge>,
    body: &Value,
    model: &aisix_core::Model,
    model_id: &str,
    timeouts: crate::routing::TimeoutBudget,
    pk_entry: &aisix_core::resource::ResourceEntry<aisix_core::ProviderKey>,
    upstream_model: String,
    request_id: &str,
    client: &ClientContext,
    attempt_started: Instant,
) -> Result<CountTokensSuccess, ProxyError> {
    let stripped = aisix_provider_anthropic::strip_billing_header_attribution(body);
    let stripped =
        aisix_provider_anthropic::strip_unsigned_thinking_blocks(stripped.as_ref()).into_owned();
    let (mapped, _) = crate::effort_mapping::anthropic_request(&stripped, model);
    let mut outbound = mapped.into_owned();
    if let Some(messages) = outbound.get_mut("messages") {
        aisix_gateway::tool_calls::strip_thought_signatures_in_body(messages);
    }
    let mut ctx = crate::dispatch::bridge_ctx(
        request_id,
        model_id,
        std::sync::Arc::new(model.clone()),
        &pk_entry.id,
        std::sync::Arc::new(pk_entry.value.clone()),
        Some(client),
    );
    if let Some(d) = timeouts.request {
        ctx = ctx.with_deadline(d);
    }
    let counted = bridge
        .anthropic_count_tokens(outbound, &ctx)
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
    state.health.record_success(&model.display_name);
    state.runtime_status.mark_healthy(model_id);
    let mut resp = axum::response::IntoResponse::into_response(axum::Json(counted));
    if let Ok(hv) = HeaderValue::from_str(request_id) {
        resp.headers_mut()
            .insert(HeaderName::from_static("x-aisix-request-id"), hv);
    }
    Ok(CountTokensSuccess {
        response: resp,
        provider: model
            .provider
            .as_deref()
            .unwrap_or("unknown")
            .to_ascii_lowercase(),
        upstream_model,
        provider_key_id: pk_entry.id.to_string(),
        model_id: model_id.to_string(),
        upstream_elapsed: attempt_started.elapsed(),
    })
}

/// The terminal `UsageEvent` for a served count_tokens.
///
/// Token counters stay at zero, deliberately: the `{"input_tokens": N}` the
/// caller gets back is a MEASUREMENT of a prompt, not tokens any upstream
/// consumed or billed. Copying it into `prompt_tokens` would put spend on
/// a request that cost nothing and double-count the prompt once the caller
/// goes on to issue the real `/v1/messages` call.
///
/// No `request_metrics::record_usage` call for the same reason — the
/// `aisix_llm_*_tokens_total` families count consumed tokens, and this
/// route consumes none. The request families already carry the call
/// (`request_metrics::record`, above), and `aisix_usage_events_emitted_total`
/// counts this event under `handler="count_tokens"`.
#[allow(clippy::too_many_arguments)]
fn emit_usage_event(
    state: &ProxyState,
    snap: &aisix_core::AisixSnapshot,
    pk: &crate::usage_attr::ResolvedPk<'_>,
    request_id: &str,
    model_id: &str,
    requested_model: &str,
    api_key_id: &str,
    status_code: u16,
    // Attempt-scoped, from the winning attempt; see `CountTokensSuccess`.
    upstream_elapsed: Duration,
    // Request-scoped: what the caller actually waited for, guardrails and
    // any lost attempts included.
    elapsed: Duration,
    client: &ClientContext,
    screening: &InputScreening,
    // The attempt that answered, which this event describes (#655).
    winner: Option<&crate::attempt::AttemptRecord>,
) {
    let mut event = aisix_obs::UsageEvent {
        request_id: request_id.to_string(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        model_id: model_id.to_string(),
        api_key_id: api_key_id.to_string(),
        requested_model: requested_model.to_string(),
        upstream_latency_ms: crate::attempt::measured_ms(upstream_elapsed),
        downstream_latency_ms: crate::attempt::measured_ms(elapsed),
        status_code,
        inbound_protocol: "anthropic".to_string(),
        applied_guardrails: screening.applied.clone(),
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        request_headers: client.request_headers.clone(),
        redacted_entity_counts: screening.redactions.clone(),
        guardrail_monitor_hits: screening.monitor_hits.clone(),
        guardrail_enforced_hits: crate::usage_attr::enforced_hits(&screening.audit),
        guardrail_scores: crate::usage_attr::guardrail_scores(&screening.audit),
        guardrail_bypassed_reason: crate::usage_attr::bypass_reason(&screening.audit),
        ..Default::default()
    };
    if let Some(w) = winner {
        event.attempt_index = w.index;
        event.attempt_kind = w.kind.to_string();
        event.attempt_model = w.target_model.clone();
    }
    crate::usage_attr::apply_pk_telemetry(&mut event, pk);
    crate::usage_attr::apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
    let usage_model =
        crate::usage_attr::usage_event_model_label(snap, &event.requested_model).into_owned();
    crate::usage_attr::emit_usage(
        state,
        snap,
        crate::operation::COUNT_TOKENS,
        event,
        crate::usage_attr::usage_attribution(&usage_model, pk),
        // Content capture (#700) is not wired for a counted request; a failed
        // one reports its body through `failure_row_content`.
        None,
        client.trace.as_ref(),
        /* terminal */ true,
        /* dispatched */ true,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_access_log(
    model: &str,
    provider: &str,
    api_key_id: &str,
    status: u16,
    elapsed: Duration,
    request_id: &str,
    provider_request_id: Option<&str>,
    error: Option<&ProxyError>,
    routing: &crate::attempt::RoutingTelemetry,
) {
    let summary = routing.access_log_summary();
    let (error_kind, error) = match error {
        Some(e) => {
            let (kind, msg) = crate::attempt::access_log_error(e);
            (Some(kind), Some(msg))
        }
        None => (None, None),
    };
    let target = crate::attribution::AccessLogTarget::current();
    crate::attribution::emit_access_log(AccessLog {
        method: "POST",
        path: "/v1/messages/count_tokens",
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
    use aisix_core::resource::ResourceEntry;
    use aisix_core::snapshot::SnapshotHandle;
    use aisix_core::{AisixSnapshot, ApiKey, Model, ProxyConfig};
    use aisix_gateway::Hub;
    use axum::body::to_bytes;
    use axum::http::{Request, StatusCode};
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
            thread_per_core: None,
            workers: None,
        }
    }

    const PK_ID: &str = "11111111-1111-1111-1111-111111111111";

    fn anthropic_model(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{"display_name":"{name}","provider":"anthropic","model_name":"claude-haiku-4-5-20251001","provider_key_id":"{PK_ID}"}}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-1", m, 1)
    }

    fn openai_model(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{"display_name":"{name}","provider":"openai","model_name":"gpt-4o","provider_key_id":"{PK_ID}"}}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-1", m, 1)
    }

    fn anthropic_pk(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"anthropic-up","api_key":"sk-ant-test","api_base":"{api_base}","provider":"anthropic","adapter":"anthropic"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    fn new_snap(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(anthropic_pk(api_base));
        snap
    }

    fn apikey_entry(allowed: &[&str]) -> ResourceEntry<ApiKey> {
        // SHA-256 of "sk-caller".
        let json = format!(
            r#"{{"key_hash":"8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891","allowed_models":{}}}"#,
            serde_json::to_string(&allowed).unwrap()
        );
        let k: ApiKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("k-1", k, 1)
    }

    fn build_app(snap: AisixSnapshot) -> axum::Router {
        let hub = Arc::new(Hub::new());
        let handle = SnapshotHandle::new(snap);
        crate::build_router(crate::ProxyState::new(handle, hub, &cfg()).without_cache())
    }

    fn make_req(body: serde_json::Value) -> Request<axum::body::Body> {
        // Anthropic SDK auth shape: x-api-key + anthropic-version.
        Request::builder()
            .method("POST")
            .uri("/v1/messages/count_tokens")
            .header("x-api-key", "sk-caller")
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap()
    }

    /// AISIX-Cloud#1435: the served request leaves a row, and that row
    /// carries what the guardrail chain did to the body.
    ///
    /// The mask count is the part worth pinning. `/v1/messages` merges the
    /// post-block-check masking pass into the counts its event reports
    /// (#932), and this route screens the same body with the same chain —
    /// so a mask counted on one and not the other reads as the sibling
    /// route masking more of the same payload. It is also invisible from
    /// the audit side: the enforced hit carries its own copy, so a reader
    /// checking only that would see the mask recorded while the field
    /// cp-api persists stayed empty. The upstream answers
    /// `input_tokens: 42`, which must NOT become spend: it measures a
    /// prompt, it does not consume one.
    #[tokio::test]
    async fn a_served_request_emits_a_zero_token_row_carrying_the_mask_it_applied() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"input_tokens": 42})),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("ct-mask"));
        snap.apikeys.insert(apikey_entry(&["ct-mask"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{
                "name": "eda-mask",
                "kind": "pii",
                "hook_point": "input",
                "detectors": [],
                "custom_patterns": [
                    {"name": "eda_version", "regex": "version\\s*:\\s*(\\d+(?:\\.\\d+)+)", "action": "mask", "replacement": "***"}
                ]
            }"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-mask", row, 1));

        let hub = Arc::new(Hub::new());
        hub.register_specialized(
            "anthropic",
            Arc::new(aisix_provider_anthropic::AnthropicBridge::new()),
        );
        let handle = SnapshotHandle::new(snap);
        let index = aisix_guardrails::LiveGuardrailIndex::new(handle.clone(), None);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_guardrail_index(index)
                .with_usage_sink(UsageSink::new(tx)),
        );

        let res = app
            .oneshot(make_req(serde_json::json!({
                "model": "ct-mask",
                "messages": [{ "role": "user", "content": "version: 9.9.9" }],
            })))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("count_tokens must emit a usage event")
            .expect("channel open");
        assert_eq!(event.status_code, 200);
        assert_eq!(event.inbound_protocol, "anthropic");
        assert_eq!(event.requested_model, "ct-mask");
        assert_eq!(event.prompt_tokens, 0);
        assert_eq!(event.completion_tokens, 0);
        assert_eq!(
            event.redacted_entity_counts.get("eda_version").copied(),
            Some(1),
            "the mask this route applied is missing from its own row: {event:?}",
        );
    }

    /// Same gate as `/v1/messages`: a body the scan parser rejects is
    /// refused only when a guardrail would have read it. An output-hook-only
    /// row resolves into the chain but never sees the request, so the body
    /// goes upstream. Fails on `a456ab71` with 422.
    #[tokio::test]
    async fn unparseable_body_with_an_output_only_guardrail_is_forwarded() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"input_tokens": 7})),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("ct-out"));
        snap.apikeys.insert(apikey_entry(&["ct-out"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"out-only","kind":"keyword","hook_point":"output","patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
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
        hub.register_specialized(
            "anthropic",
            Arc::new(aisix_provider_anthropic::AnthropicBridge::new()),
        );
        let handle = SnapshotHandle::new(snap);
        let index = aisix_guardrails::LiveGuardrailIndex::new(handle.clone(), None);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_guardrail_index(index),
        );

        // No `messages` key: the scan parser rejects it.
        let res = app
            .oneshot(make_req(serde_json::json!({ "model": "ct-out" })))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(upstream.received_requests().await.unwrap().len(), 1);
    }

    /// `fail_open: true` opts the row out of the refusal — same grounds as
    /// `/v1/messages`. Fails on `8955d6ab` with 422.
    #[tokio::test]
    async fn unparseable_body_with_a_fail_open_guardrail_is_forwarded() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"input_tokens": 7})),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("ct-open"));
        snap.apikeys.insert(apikey_entry(&["ct-open"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"in-open","kind":"keyword","hook_point":"input","fail_open":true,"patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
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
        hub.register_specialized(
            "anthropic",
            Arc::new(aisix_provider_anthropic::AnthropicBridge::new()),
        );
        let handle = SnapshotHandle::new(snap);
        let index = aisix_guardrails::LiveGuardrailIndex::new(handle.clone(), None);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_guardrail_index(index),
        );

        let res = app
            .oneshot(make_req(serde_json::json!({ "model": "ct-open" })))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(upstream.received_requests().await.unwrap().len(), 1);
    }

    /// The forwarding above is a fail-open BYPASS, and an operator has to
    /// be able to find it: the request reached the provider with nothing
    /// screening it, and its usage row otherwise reads exactly like a
    /// screened one. The tag matches what the fail-CLOSED direction puts in
    /// its refusal envelope, so one unscannable body reads the same
    /// whichever way the chain is configured.
    #[tokio::test]
    async fn a_forwarded_unparseable_body_records_the_bypass_on_its_usage_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"input_tokens": 7})),
            )
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("ct-open"));
        snap.apikeys.insert(apikey_entry(&["ct-open"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"in-open","kind":"keyword","hook_point":"input","fail_open":true,"patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-open", row, 1));

        let hub = Arc::new(Hub::new());
        hub.register_specialized(
            "anthropic",
            Arc::new(aisix_provider_anthropic::AnthropicBridge::new()),
        );
        let handle = SnapshotHandle::new(snap);
        let index = aisix_guardrails::LiveGuardrailIndex::new(handle.clone(), None);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_guardrail_index(index)
                .with_usage_sink(UsageSink::new(tx)),
        );

        // No `messages` — the scan parser rejects it, which is what makes
        // the body unscannable.
        let res = app
            .oneshot(make_req(serde_json::json!({ "model": "ct-open" })))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("count_tokens must emit a usage event")
            .expect("channel open");
        assert_eq!(
            event.guardrail_bypassed_reason,
            crate::error::TAG_UNSCANNABLE_BODY,
            "{event:?}",
        );
    }

    /// The same body with an INPUT-hook row keeps the fail-closed refusal.
    #[tokio::test]
    async fn unparseable_body_with_an_input_guardrail_is_refused() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"input_tokens": 7})),
            )
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("ct-in"));
        snap.apikeys.insert(apikey_entry(&["ct-in"]));
        let row: aisix_core::models::Guardrail = serde_json::from_str(
            r#"{"name":"in-only","kind":"keyword","hook_point":"input","patterns":[{"kind":"literal","value":"NEVERAPPEARS"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-in", row, 1));

        let hub = Arc::new(Hub::new());
        hub.register_specialized(
            "anthropic",
            Arc::new(aisix_provider_anthropic::AnthropicBridge::new()),
        );
        let handle = SnapshotHandle::new(snap);
        let index = aisix_guardrails::LiveGuardrailIndex::new(handle.clone(), None);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_guardrail_index(index),
        );

        let res = app
            .oneshot(make_req(serde_json::json!({ "model": "ct-in" })))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body = axum::body::to_bytes(res.into_body(), 1 << 16)
            .await
            .unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains(crate::error::TAG_UNSCANNABLE_BODY),
            "{v}"
        );
    }

    /// Mixed group [anthropic, openai]: the openai target is `continue`d
    /// past (count_tokens has no upstream there), so it is NOT a usable
    /// fallback — the default retry budget must apply on the anthropic
    /// target as if it were the last one. Counting the skipped target as
    /// a fallback would have suppressed the budget and failed the request
    /// on the first transient 502.
    #[tokio::test]
    async fn mixed_group_spends_the_default_budget_on_the_only_anthropic_target() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(ResponseTemplate::new(502).set_body_string("upstream down"))
            .up_to_n_times(2)
            .with_priority(1)
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"input_tokens": 7})),
            )
            .with_priority(2)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        let claude = {
            let json = format!(
                r#"{{"display_name":"ct-claude","provider":"anthropic","model_name":"claude-haiku-4-5-20251001","provider_key_id":"{PK_ID}"}}"#
            );
            let m: Model = serde_json::from_str(&json).unwrap();
            ResourceEntry::new("m-ct-claude", m, 1)
        };
        let gpt = {
            let json = format!(
                r#"{{"display_name":"ct-gpt","provider":"openai","model_name":"gpt-4o","provider_key_id":"{PK_ID}"}}"#
            );
            let m: Model = serde_json::from_str(&json).unwrap();
            ResourceEntry::new("m-ct-gpt", m, 1)
        };
        let group = {
            let json = r#"{"display_name":"ct-mixed","routing":{"strategy":"failover","targets":[{"model":"ct-claude"},{"model":"ct-gpt"}]}}"#;
            let m: Model = serde_json::from_str(json).unwrap();
            ResourceEntry::new("m-ct-mixed", m, 1)
        };
        snap.models.insert(claude);
        snap.models.insert(gpt);
        snap.models.insert(group);
        snap.apikeys.insert(apikey_entry(&["ct-mixed"]));

        let app = build_app(snap);
        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "ct-mixed",
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .await
            .unwrap();

        // Two 502s absorbed by the default budget, third attempt wins.
        assert_eq!(resp.status(), StatusCode::OK);
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(
            received.len(),
            3,
            "initial + 2 retries on the sole anthropic target",
        );
    }

    #[tokio::test]
    async fn unauthenticated_returns_401_anthropic_envelope() {
        let snap = new_snap("http://unused");
        let app = build_app(snap);

        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages/count_tokens")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        // Anthropic-shape envelope: `{type:"error", error:{type,message}}`.
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "authentication_error");
    }

    #[tokio::test]
    async fn unknown_model_returns_404() {
        let snap = new_snap("http://unused");
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "no-such-model",
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn forbidden_model_returns_403() {
        let snap = new_snap("http://unused");
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["other-model"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    /// A non-Anthropic Model has no upstream count_tokens surface;
    /// reject at the boundary with 400 (Anthropic-shape) rather than
    /// 404-ing the caller or dispatching to an upstream that would 404.
    #[tokio::test]
    async fn non_anthropic_provider_returns_400() {
        let snap = AisixSnapshot::new();
        let pk_json = r#"{"display_name":"openai-up","api_key":"sk-openai","api_base":"https://api.openai.com","provider":"openai","adapter":"openai"}"#;
        let pk: aisix_core::ProviderKey = serde_json::from_str(pk_json).unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        snap.models.insert(openai_model("gpt-model"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "gpt-model",
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let message = v["error"]["message"].as_str().unwrap();
        assert!(message.contains("Anthropic"), "got {message:?}");
    }

    /// Regression: a >1024-byte upstream error body whose 1024th byte
    /// falls mid-codepoint must not panic the handler — a raw
    /// `&message[..1024]` slice would. Reaching the assertions at all
    /// proves no panic; the upstream 5xx collapses to a gateway 5xx with
    /// the Anthropic-shape error envelope.
    #[tokio::test]
    async fn oversize_non_ascii_upstream_error_does_not_panic() {
        // 1023 ASCII bytes + a 3-byte '€' occupying bytes 1023..1026, so
        // byte index 1024 lands in the middle of a multibyte character.
        let big_body = format!("{}€", "a".repeat(1023));
        assert!(!big_body.is_char_boundary(1024), "test setup invariant");

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(ResponseTemplate::new(500).set_body_string(big_body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .await
            .unwrap();

        assert!(resp.status().is_server_error());
        let bytes = to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["type"], "error");
    }

    /// #418 happy path: the route is registered, dispatches to the
    /// Anthropic upstream at `…/v1/messages/count_tokens`, rewrites the
    /// model field, sends the Anthropic auth headers, and returns the
    /// `{"input_tokens": <n>}` body verbatim.
    #[tokio::test]
    async fn happy_path_forwards_to_anthropic_count_tokens() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .and(header("x-api-key", "sk-ant-test"))
            .and(header("anthropic-version", "2023-06-01"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "input_tokens": 17
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "hello"}]
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["input_tokens"], 17);

        // The model field must be rewritten to the upstream id, and the
        // request must reach the count_tokens sub-route (not /v1/messages).
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        assert_eq!(received[0].url.path(), "/v1/messages/count_tokens");
        let sent: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(sent["model"], "claude-haiku-4-5-20251001");
        assert_eq!(sent["messages"][0]["content"], "hello");
    }

    /// A `provider: "byo"` model whose ProviderKey carries
    /// `adapter: anthropic` fronts an Anthropic-protocol upstream, so
    /// count_tokens must serve it exactly like the catalog vendor.
    /// Gating on the vendor id rejected it with a 400 while its sibling
    /// `/v1/messages` happily served the same model.
    #[tokio::test]
    async fn byo_model_on_the_anthropic_adapter_is_served() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .and(header("x-api-key", "sk-byo"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "input_tokens": 23
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        let pk_json = format!(
            r#"{{"display_name":"byo-anthropic","api_key":"sk-byo","api_base":"{}","provider":"byo","adapter":"anthropic"}}"#,
            upstream.uri()
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&pk_json).unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        let model_json = format!(
            r#"{{"display_name":"byo-claude","provider":"byo","model_name":"claude-sonnet-4-5","provider_key_id":"{PK_ID}"}}"#
        );
        let m: Model = serde_json::from_str(&model_json).unwrap();
        snap.models.insert(ResourceEntry::new("m-1", m, 1));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "byo-claude",
                "messages": [{"role": "user", "content": "hello"}]
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["input_tokens"], 23);
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received[0].url.path(), "/v1/messages/count_tokens");
    }

    // ─── PK request.* overrides must apply identically to /v1/messages ──
    //
    // count_tokens shares the same Anthropic ProviderKey as /v1/messages,
    // so the operator's `request.*` overrides must reach this sibling too.
    // The mocks strict-match the EXPECTED post-override shape — if an
    // override silently no-ops, the matcher rejects the request and
    // wiremock 404s, surfacing here as a non-200.

    fn anthropic_pk_with_overrides(
        api_base: &str,
        request_overrides: serde_json::Value,
    ) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = serde_json::json!({
            "display_name": "anthropic-up",
            "api_key": "sk-ant-test",
            "api_base": api_base,
            "provider": "anthropic",
            "adapter": "anthropic",
            "request": request_overrides,
        });
        let pk: aisix_core::ProviderKey = serde_json::from_value(json).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    /// The concrete count_tokens case: an operator `default_headers`
    /// block injecting `anthropic-beta` must reach the upstream request.
    #[tokio::test]
    async fn applies_default_headers_anthropic_beta() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .and(header("anthropic-beta", "token-counting-2024-11-01"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "input_tokens": 5
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(anthropic_pk_with_overrides(
            &upstream.uri(),
            serde_json::json!({
                "default_headers": {"anthropic-beta": "token-counting-2024-11-01"}
            }),
        ));
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "default_headers must inject anthropic-beta on count_tokens"
        );
    }

    /// `param_renames` must rewrite the body field on the outbound
    /// count_tokens request, exactly as on /v1/messages.
    #[tokio::test]
    async fn applies_param_renames() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .and(wiremock::matchers::body_partial_json(
                serde_json::json!({"renamed_field": "v"}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "input_tokens": 5
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(anthropic_pk_with_overrides(
            &upstream.uri(),
            serde_json::json!({
                "param_renames": {"orig_field": "renamed_field"}
            }),
        ));
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "hi"}],
                "orig_field": "v"
            })))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "param_renames must rewrite orig_field → renamed_field on count_tokens"
        );
    }

    /// Operator `default_headers` must NOT be able to overwrite the
    /// gateway-owned `x-api-key` auth header (ai-gateway#337) — the
    /// reserved blacklist in `apply_request_headers` protects it.
    #[tokio::test]
    async fn default_headers_cannot_overwrite_x_api_key() {
        let upstream = MockServer::builder().start().await;
        // Mock only 200s when x-api-key is the PK secret, NOT the value
        // the operator tried to smuggle via default_headers.
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .and(header("x-api-key", "sk-ant-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "input_tokens": 5
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(anthropic_pk_with_overrides(
            &upstream.uri(),
            serde_json::json!({
                "default_headers": {"x-api-key": "attacker-key"}
            }),
        ));
        snap.models.insert(anthropic_model("claude-haiku"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "the PK secret x-api-key must survive an operator default_headers override attempt"
        );
    }
}
