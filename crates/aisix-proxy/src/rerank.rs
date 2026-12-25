//! `POST /v1/rerank` — Cohere-style rerank pass-through.
//!
//! This endpoint proxies rerank requests to the upstream provider.
//! The `model` field is resolved and authorised via the same path as
//! chat completions. The body is forwarded verbatim after rewriting the
//! `model` field to the upstream model name, and the response is relayed
//! verbatim except for that same field, restamped back to the name the
//! caller addressed (`model_echo`). NVIDIA's ranking API takes and answers
//! another shape, converted both ways in [`crate::nvidia_rerank`].
//!
//! The upstream path and credential depend on the target provider.

use aisix_core::AppliedGuardrail;
use aisix_obs::{content_capture_cap, AccessLog, CapturedContent, UsageEvent};
use axum::extract::State;
use axum::http::HeaderValue;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::Value;
use std::time::{Duration, Instant};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::state::ProxyState;

/// Per-request payload from a successful dispatch — carries the
/// response + provider + the bits the handler needs to emit a
/// UsageEvent on the success path (#405).
struct RerankDispatchSuccess {
    response: Response,
    provider: String,
    /// UUID of the resolved Model row — required for UsageEvent
    /// `model_id`. Always present on success.
    model_id: String,
    /// Resolved ProviderKey UUID — feeds per-PK telemetry attribution
    /// (AISIX-Cloud#867 parity).
    provider_key_id: String,
    /// Provider-side model name, for the `upstream_model` metric label
    /// (AISIX-Cloud#1234 parity with chat / messages / responses).
    upstream_model: String,
    /// Rerank response object `id` (Cohere sends one; Jina-style upstreams
    /// do not). Empty when the upstream omitted it (AISIX-Cloud#1289).
    provider_request_id: String,
    /// The `{kind, hook}` set of guardrails that governed this request (#379
    /// parity) — surfaced on the emitted UsageEvent.
    applied_guardrails: Vec<AppliedGuardrail>,
    /// Upstream-reported token count. `None` on a 200 with no
    /// recognisable usage field (provider returned malformed body,
    /// or a wire shape this gateway doesn't yet support). Handler
    /// gates UsageEvent emission on this being `Some`.
    usage: Option<RerankUsage>,
    /// Per-detector PII mask counts (#932/#696) applied to the request.
    /// Attached to the emitted UsageEvent. Empty = no redaction.
    redactions: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations (AISIX-Cloud#562).
    monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// Captured request/response content for content-capturing exporters
    /// (#700, LiteLLM parity: the full rerank response JSON). `Some` only
    /// when an exporter opted into `content_mode = full`.
    captured_content: Option<CapturedContent>,
}

/// Rerank has no completion side — only the input (query + docs)
/// gets tokenised. Wire shapes by provider:
/// - Cohere: `meta.billed_units.input_tokens`
/// - Jina: `usage.total_tokens`
/// - OpenAI-compat: `usage.prompt_tokens` / `usage.input_tokens`
///
/// All three end up here as a single `prompt_tokens` counter
/// because cp-api's `dpmgr_usage_events` table has no rerank-
/// specific columns; the value is what gets multiplied by the
/// model's per-token price for billing.
pub(crate) struct RerankUsage {
    pub(crate) prompt_tokens: u32,
    /// `usage.total_tokens` as reported.
    pub(crate) upstream_total_tokens: Option<u32>,
}

pub async fn rerank(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    // Result-wrapped so an extractor-layer 413 maps to the OpenAI
    // envelope — see completions.rs.
    body: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let started = Instant::now();
    let Json(mut body) = match body {
        Ok(json) => json,
        // Answer through `reject` — see completions.rs.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/rerank",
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
        .unwrap_or("")
        .to_string();

    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();

    // See `embeddings`: filled inside `dispatch` so the failure branch —
    // where a guardrail block lands — stamps the enforced hits too
    // (AISIX-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    // Every upstream attempt, filled by the dispatch (#655).
    let mut routing = crate::attempt::RoutingTelemetry::default();
    match dispatch(
        &state,
        &snapshot,
        &auth,
        &mut body,
        &request_id,
        &client,
        &mut audit,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            let elapsed = started.elapsed();
            let status = success.response.status().as_u16();
            emit_access_log(
                &model_name,
                &success.provider,
                &api_key_id,
                status,
                elapsed,
                &request_id,
                Some(success.provider_request_id.as_str()),
                &routing,
                None,
            );
            // One ProviderKey lookup for the metric emit + the usage event
            // below (#941).
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            crate::request_metrics::record(
                &state,
                "/v1/rerank",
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
            // One zero-token event per attempt that failed before the
            // winner (#655).
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::RERANK,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &success.applied_guardrails,
                &routing.attempts,
                /* terminal_last */ false,
                false,
                Vec::new(),
                crate::redact::RedactionCounts::new(),
                &audit,
            );
            // Issue #405: emit UsageEvent so cp-api's budget ledger
            // and customer-facing /logs see /v1/rerank traffic. An upstream
            // that reports no token count (Cohere bills search units) still
            // gets its event, at zero tokens.
            {
                let usage = success.usage.as_ref().unwrap_or(&RerankUsage {
                    prompt_tokens: 0,
                    upstream_total_tokens: None,
                });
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
                    &success.provider_request_id,
                    &client,
                    success.redactions.clone(),
                    success.monitor_hits.clone(),
                    success.captured_content.as_ref(),
                    &audit,
                    routing.winner(),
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
                "/v1/rerank",
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                crate::attempt::error_source(&err),
                elapsed,
            );
            // Per #655 parity: surface the failed request in Logs with a
            // zero-token event (status + error class), instead of dropping it.
            // Per #655: one zero-token event per failed upstream attempt,
            // the last of them terminal when every attempt failed.
            crate::usage_attr::note_client_error(&snapshot, &err);
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                crate::operation::RERANK,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &crate::usage_attr::applied_guardrails(&audit),
                &routing.attempts,
                failed_terminal,
                err.is_guardrail_block(),
                Vec::new(),
                crate::redact::RedactionCounts::new(),
                &audit,
            );
            // A failure no attempt answers for — pre-dispatch, or after the
            // winner — is one zero-token terminal event.
            if !failed_terminal {
                crate::usage_attr::emit_error_usage_event(
                    &state,
                    &snapshot,
                    crate::operation::RERANK,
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
                    crate::usage_attr::guardrail_scores(&audit),
                    crate::usage_attr::bypass_reason(&audit),
                );
            }
            err.into_response()
        }
    }
}

/// Build a [`ChatFormat`](aisix_gateway::ChatFormat) of user messages from
/// the rerank `query` + `documents` so the input guardrail chain can scan
/// them (#545), as [`screened_query`] and [`screened_document`] read them.
/// Never sent upstream.
fn rerank_input_to_chat(model: &str, body: &Value) -> aisix_gateway::ChatFormat {
    let mut messages = Vec::new();
    if let Some(q) = body.get("query").map(screened_query) {
        if !q.is_empty() {
            messages.push(aisix_gateway::ChatMessage::user(q.to_string()));
        }
    }
    if let Some(docs) = body.get("documents").and_then(|v| v.as_array()) {
        for d in docs {
            if let Some(text) = screened_document(d).filter(|t| !t.is_empty()) {
                messages.push(aisix_gateway::ChatMessage::user(text.into_owned()));
            }
        }
    }
    aisix_gateway::ChatFormat::new(model, messages)
}

/// The text a model reads from one `documents` entry: a string itself, an
/// object's `text`, and the JSON text of an entry with neither a `text` nor
/// an `image` field. `None` for an entry whose content is not text.
pub(crate) fn document_text(document: &Value) -> Option<std::borrow::Cow<'_, str>> {
    if let Some(text) = document.as_str() {
        return Some(text.into());
    }
    if has_document_fields(document) {
        return Some(document.get("text")?.as_str()?.into());
    }
    Some(document.to_string().into())
}

/// The verdict on what the mask pass reads and cannot rewrite: a mask rule
/// matching an object key or a number refuses the request, because an entry
/// sent whole carries it upstream.
fn check_unmaskable(
    chain: &dyn aisix_guardrails::Guardrail,
    body: &mut Value,
) -> aisix_guardrails::GuardrailVerdict {
    let mut segments = crate::redact::collect_segments(|collector| {
        crate::redact::redact_rerank_request(collector, body);
    });
    segments.retain(|segment| segment.role == aisix_guardrails::SegmentRole::Label);
    if segments.is_empty() {
        return aisix_guardrails::GuardrailVerdict::Allow;
    }
    // Monitor hits were recorded on the same text by the check before this.
    chain.check_local_segments(&segments, true).0
}

/// What the guardrails read of the `query`: a string itself, and otherwise
/// the whole value, which is sent as it is.
fn screened_query(query: &Value) -> std::borrow::Cow<'_, str> {
    let only_text = query.as_object().is_none_or(|fields| fields.len() == 1);
    match content_string(query).filter(|_| only_text) {
        Some(text) => text.into(),
        None => entry_text(query).into(),
    }
}

/// What the guardrails read of a `documents` entry: a string itself, an
/// object's string `text`, and otherwise the whole entry, all of which some
/// upstream reads. `None` for an `image` without a `text`.
fn screened_document(document: &Value) -> Option<std::borrow::Cow<'_, str>> {
    if let Some(text) = content_string(document) {
        return Some(text.into());
    }
    (!has_image_alone(document)).then(|| entry_text(document).into())
}

/// Every key, number and string of an entry sent whole, a line each and
/// decoded: a rule matches the text itself, not its JSON escapes. Inline
/// images are left out, except from the entry's own string `text`, which the
/// mask pass always reads too.
fn entry_text(entry: &Value) -> String {
    fn collect(value: &Value, out: &mut Vec<String>) {
        match value {
            Value::String(s) if is_inline_image(s) => {}
            Value::String(s) => out.push(s.clone()),
            Value::Number(n) => out.push(n.to_string()),
            Value::Array(items) => items.iter().for_each(|item| collect(item, out)),
            Value::Object(fields) => {
                for (key, value) in fields {
                    out.push(key.clone());
                    collect(value, out);
                }
            }
            Value::Bool(_) | Value::Null => {}
        }
    }
    let mut lines = Vec::new();
    collect(entry, &mut lines);
    lines.extend(
        content_string(entry)
            .filter(|text| is_inline_image(text))
            .map(str::to_owned),
    );
    lines.join("\n")
}

/// The one string an entry's content is, when it is one.
pub(crate) fn content_string(entry: &Value) -> Option<&str> {
    entry.as_str().or_else(|| entry.get("text")?.as_str())
}

pub(crate) fn has_image_alone(entry: &Value) -> bool {
    entry.get("text").is_none() && entry.get("image").is_some()
}

/// A base64 `data:` URL of an image: bytes no text guardrail can read, and
/// that a mask would corrupt. The type and the image's signature must both
/// be there, so a bare `data:` prefix excuses no text; what a caller hides
/// inside bytes that look like an image is not seen, as with any image.
pub(crate) fn is_inline_image(value: &str) -> bool {
    // PNG, JPEG, GIF, WebP (RIFF).
    const SIGNATURES: [&str; 4] = ["iVBORw0KGgo", "/9j/", "R0lGOD", "UklGR"];
    const TYPES: [&str; 5] = ["png", "jpeg", "jpg", "gif", "webp"];
    let Some((subtype, payload)) = value
        .strip_prefix("data:image/")
        .and_then(|rest| rest.split_once(";base64,"))
    else {
        return false;
    };
    TYPES.contains(&subtype)
        && SIGNATURES.iter().any(|s| payload.starts_with(s))
        && payload
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
}

/// Whether a `documents` entry is an object naming its own content.
pub(crate) fn has_document_fields(document: &Value) -> bool {
    document.get("text").is_some() || document.get("image").is_some()
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    body: &mut Value,
    request_id: &str,
    client_ctx: &ClientContext,
    audit_out: &mut crate::usage_attr::GuardrailAudit,
    routing_out: &mut crate::attempt::RoutingTelemetry,
) -> Result<RerankDispatchSuccess, ProxyError> {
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

    // Client-IP allowlist gate (#557): reject before guardrails / upstream.
    crate::dispatch::check_ip_access(&model_entry.value, &client_ctx.source_ip)?;

    // #545: /v1/rerank must run input guardrails. Before this it forwarded
    // the user `query` + `documents` with no configured content/DLP check,
    // so a block enforced on /v1/chat/completions was bypassable by
    // switching surface. Run before the rate-limit reservation so a
    // content-policy refusal doesn't burn an RPM slot. (Output is reranked
    // indices/scores, not generated text, so there is no output hook.)
    let guardrail_ctx = aisix_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &model_entry.id,
        model_tags: Some(&model_entry.value.tags),
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let resolved_chain = state.guardrail_index.resolve(&guardrail_ctx);
    // Record which guardrails govern this request (#379 parity) so the emitted
    // UsageEvent surfaces them in Logs, like chat / messages. Empty when no
    // guardrail is attached.
    let applied_guardrails = resolved_chain.applied().to_vec();
    *audit_out = resolved_chain.audit_log();
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    if !resolved_chain.is_empty() {
        let chat = rerank_input_to_chat(&model_name, &*body);
        let (verdict, hits) =
            aisix_guardrails::Guardrail::check_input_observed(&resolved_chain, &chat).await;
        monitor_hits.extend(hits);
        let verdict = if verdict.is_block() {
            verdict
        } else {
            check_unmaskable(&resolved_chain, body)
        };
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
                "guardrail blocked /v1/rerank request",
            );
            // A blocked request exports what the success path would have sent.
            if crate::usage_attr::content_cap(snapshot).is_some() {
                crate::redact::redact_rerank_request(&resolved_chain.without_audit(), body);
                crate::usage_attr::note_failure_request(snapshot, || body.to_string());
            }
            return Err(crate::error::guardrail_block_error(
                "request",
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            ));
        }
    }

    // #932/#696: mask-action PII rules rewrite `query` + `documents[]` in
    // place AFTER the block check passes, BEFORE the body is forwarded
    // upstream. Pre-#696 a mask-action detector was a silent no-op here.
    let redactions = crate::redact::redact_rerank_request(&resolved_chain, body);
    crate::usage_attr::note_failure_request(snapshot, || body.to_string());

    // Content capture (#700): the client-facing request body
    // (post-#932-redaction) is the prompt; the response is the upstream's
    // rerank JSON verbatim (LiteLLM parity), both truncated at the cap.
    let content_cap = content_capture_cap(
        snapshot
            .observability_exporters
            .entries()
            .iter()
            .map(|e| &e.value),
    );

    let model_rl =
        crate::quota::ModelRateLimit::from_model(&model_name, &model_entry.id, &model_entry.value);
    let mut reservation = crate::quota::enforce(state, snapshot, auth, Some(&model_rl)).await?;

    // A Model Group walks its targets (AISIX-Cloud#1111). Each attempt builds
    // its own wire body — the `model` field and the PK's `request.*` overrides
    // belong to the target it is sent to.
    let base_body: &Value = body;
    *routing_out = crate::attempt::RoutingTelemetry::for_request(&model_entry.value.display_name)
        .with_trace(client_ctx.trace.clone());
    let dispatched = crate::routing::dispatch_with_failover(
        state,
        snapshot,
        auth,
        &mut reservation,
        client_ctx,
        crate::dispatch::CredentialSurface::Rerank,
        &model_name,
        &model_entry,
        routing_out,
        |_| true,
        |_| None,
        |target, timeouts| {
            let model_name = &model_name;
            async move {
                let model = &target.model;

                let provider_label = model
                    .provider
                    .clone()
                    .unwrap_or_else(|| "unknown".to_string());

                let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;
                let upstream_model = crate::dispatch::require_upstream_model(model)?.to_string();
                if pk_entry.value.adapter == Some(aisix_core::Adapter::Bedrock) {
                    let bridge = state
                        .hub
                        .family_bridge_for(aisix_core::Adapter::Bedrock)
                        .ok_or(ProxyError::ProviderUnavailable)?;
                    let mut ctx = crate::dispatch::bridge_ctx(
                        request_id,
                        &target.id,
                        std::sync::Arc::new(model.clone()),
                        &pk_entry.id,
                        std::sync::Arc::new(pk_entry.value.clone()),
                        Some(client_ctx),
                    );
                    ctx.deadline = timeouts.request;
                    let body = bridge.rerank(base_body, &ctx).await.map_err(|err| {
                        ProxyError::Bridge(crate::cooldown::note_failure(
                            &state.runtime_status,
                            &target.id,
                            model.cooldown.as_ref(),
                            err,
                        ))
                    })?;
                    let mut headers = axum::http::HeaderMap::new();
                    headers.insert(
                        axum::http::header::CONTENT_TYPE,
                        HeaderValue::from_static("application/json"),
                    );
                    return Ok((
                        headers,
                        body,
                        provider_label,
                        pk_entry.id.clone(),
                        upstream_model,
                    ));
                }

                let azure_cohere = pk_entry.value.uses_azure_cohere();
                let nvidia = !azure_cohere && provider_label == "nvidia";
                let api_base = pk_entry.value.api_base.as_deref().unwrap_or_default();
                let attempt_started = Instant::now();
                let tracker = &state.runtime_status;
                let model_id: &str = &target.id;
                let cooldown_cfg = model.cooldown.as_ref();
                let (url, auth_hv) = if azure_cohere {
                    use aisix_provider_azure_openai::{
                        cohere_auth_header, cohere_endpoint_url, resolve_credential,
                        CohereOperation,
                    };
                    let url = cohere_endpoint_url(
                        &pk_entry.id,
                        &pk_entry.value,
                        CohereOperation::Rerank,
                    )?;
                    let credential = aisix_gateway::upstream_http::with_deadline(
                        timeouts.request,
                        attempt_started,
                        resolve_credential(&pk_entry.value.api_key),
                    )
                    .await
                    .map_err(|err| {
                        ProxyError::Bridge(crate::cooldown::note_failure(
                            tracker,
                            model_id,
                            cooldown_cfg,
                            err,
                        ))
                    })?;
                    (url, cohere_auth_header(&credential)?)
                } else {
                    let url = if nvidia {
                        aisix_gateway::url_cache::cached_model_endpoint_url(
                            &pk_entry.id,
                            "proxy/rerank/nvidia",
                            &upstream_model,
                            &[api_base],
                            || {
                                Ok::<_, ProxyError>(crate::nvidia_rerank::endpoint_url(
                                    api_base,
                                    &upstream_model,
                                ))
                            },
                        )?
                    } else {
                        aisix_gateway::url_cache::cached_endpoint_url(
                            &pk_entry.id,
                            "proxy/rerank",
                            &[api_base, &provider_label],
                            || {
                                rerank_url(&provider_label, api_base).ok_or_else(|| {
                                    ProxyError::InvalidRequest(format!(
                                        "/v1/rerank does not support {}. Supported upstreams are \
                                         OpenAI, Cohere, Jina, NVIDIA, OpenRouter, Vercel, Azure \
                                         with Cohere enabled, and Cohere Rerank on Amazon Bedrock",
                                        crate::routing::refused_model_label(model_name, model),
                                    ))
                                })
                            },
                        )?
                    };
                    let api_key = crate::dispatch::require_api_key(&pk_entry.value, model)?;
                    let auth =
                        HeaderValue::from_str(&format!("Bearer {api_key}")).map_err(|e| {
                            ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
                                "api key contains invalid header chars: {e}"
                            )))
                        })?;
                    (url, auth)
                };
                let nvidia_options = nvidia
                    .then(|| {
                        crate::nvidia_rerank::Options::new(
                            base_body,
                            pk_entry.value.request.as_ref(),
                        )
                    })
                    .transpose()?;
                // This attempt's body exists only as its wire bytes past this
                // block (see `crate::util::outbound_json`).
                let body = if let Some(options) = &nvidia_options {
                    crate::util::outbound_json(&crate::nvidia_rerank::request(
                        base_body,
                        &upstream_model,
                        options,
                    )?)?
                } else if azure_cohere {
                    let mut body = aisix_provider_openai::cohere::native_rerank_body(
                        base_body,
                        pk_entry.value.request.as_ref(),
                    );
                    body["model"] = Value::String(upstream_model.clone());
                    crate::util::outbound_json(&body)?
                } else if let Some(fields) =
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

                    // Apply the PK's `request.*` body overrides, matching the OpenAI bridge's
                    // chat() path and /v1/messages passthrough (AISIX-Cloud#867 follow-up). The
                    // /v1/rerank path builds the request directly, so without this the override
                    // pipeline silently no-ops here. No-op when the PK carries none.
                    if let Some(r) = pk_entry.value.request.as_ref() {
                        aisix_provider_openai::overrides::apply_request_body_overrides(body, r);
                    }
                    crate::util::outbound_json(body)?
                };

                // Build headers explicitly so the PK's `request.default_headers` and
                // `request.forward_client_headers` can inject operator/client headers
                // (reserved auth headers are protected by the apply step).
                let mut headers = axum::http::HeaderMap::new();
                headers.insert(axum::http::header::AUTHORIZATION, auth_hv);
                headers.insert(
                    axum::http::header::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                );
                let rid_hv = HeaderValue::from_str(request_id).map_err(|e| {
                    ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
                        "request_id contains invalid header chars: {e}"
                    )))
                })?;
                headers.insert(
                    axum::http::header::HeaderName::from_static("x-aisix-request-id"),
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
                )
                .note_auth_source("authorization");

                let client =
                    crate::http_client::client_for(pk_entry.value.upstream_connection().as_ref());
                // Send, check the status, and read the body as one retryable unit, so a
                // transient fault anywhere in that sequence is retried rather than
                // surfacing to the caller. `note_failure` runs per attempt, matching
                // chat.rs: the cooldown decision is independent of the retry decision —
                // a target that just failed should be deprioritised for the NEXT
                // request even if this one recovers on retry.
                let (upstream_headers, body_bytes) = match {
                    let mut req = url
                        .clone()
                        .post_on(&client)
                        .headers(headers.clone())
                        .body(body.clone());
                    // The remaining attempt budget covers both send and body read.
                    if let Some(d) = timeouts.request {
                        let remaining = if azure_cohere {
                            d.saturating_sub(attempt_started.elapsed())
                        } else {
                            d
                        };
                        req = req.timeout(remaining);
                    }
                    async move {
                        let send_started = Instant::now();
                        let upstream_resp = req.send().await.map_err(|e| {
                            crate::cooldown::note_failure(
                                tracker,
                                model_id,
                                cooldown_cfg,
                                crate::dispatch::reqwest_error_to_bridge(&e, send_started),
                            )
                        })?;
                        let upstream_resp = aisix_gateway::tap_upstream_response(upstream_resp);

                        let status = upstream_resp.status();
                        if !status.is_success() {
                            return Err(crate::cooldown::note_failure(
                                tracker,
                                model_id,
                                cooldown_cfg,
                                crate::dispatch::held_route_http_error(azure_cohere, upstream_resp)
                                    .await,
                            ));
                        }

                        let upstream_headers = upstream_resp.headers().clone();
                        let body_bytes = aisix_gateway::upstream_body(upstream_resp)
                            .await
                            .map_err(|e| {
                                crate::cooldown::note_failure(
                                    tracker,
                                    model_id,
                                    cooldown_cfg,
                                    aisix_gateway::upstream_body_read_error(&e),
                                )
                            })?;
                        Ok((upstream_headers, body_bytes))
                    }
                }
                .await
                {
                    Ok(v) => v,
                    Err(err) => return Err(ProxyError::Bridge(err)),
                };
                // Converted inside the attempt, so a 2xx that answers no
                // rankings fails this target instead of marking it healthy.
                let body_bytes = match &nvidia_options {
                    Some(options) => {
                        crate::nvidia_rerank::response(&body_bytes, base_body, options).map_err(
                            |err| {
                                ProxyError::Bridge(crate::cooldown::note_failure(
                                    tracker,
                                    model_id,
                                    cooldown_cfg,
                                    err,
                                ))
                            },
                        )?
                    }
                    None => body_bytes,
                };
                Ok((
                    upstream_headers,
                    body_bytes,
                    provider_label,
                    pk_entry.id.to_string(),
                    upstream_model,
                ))
            }
        },
    )
    .await;
    // Serialized once the upstream has answered, not before: a copy made
    // up front would be alive for the whole upstream wait.
    let captured_prompt = content_cap.map(|_| serde_json::to_string(&*body).unwrap_or_default());
    let crate::routing::Dispatched {
        value: (upstream_headers, body_bytes, provider_label, pk_id, upstream_model),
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

    state.health.record_success(&target.model.display_name);
    state.runtime_status.mark_healthy(&target.id);

    // Extract usage from the upstream body BEFORE handing the bytes
    // off to the response builder. We parse for telemetry but still
    // forward raw bytes downstream — preserves any provider-specific
    // fields (Cohere `meta.api_version`, Jina-specific fields, etc.)
    // that the JSON round-trip would otherwise re-format. A parse
    // failure here is non-fatal: the request still succeeds and still
    // leaves a usage event, at zero tokens. Audit HIGH: log the parse
    // failure so a silent billing gap is visible in operator
    // dashboards (the upstream returned 200 + claimed JSON but the body
    // was unparseable — this is upstream-malformed, not gateway-bug, but
    // operators need to see it).
    let (usage, provider_request_id) = match serde_json::from_slice::<Value>(&body_bytes) {
        Ok(v) => (
            rerank_usage(&v),
            crate::usage_attr::provider_response_id(&v),
        ),
        Err(e) => {
            tracing::warn!(
                request_id = %request_id,
                model = %model_name,
                error = %e,
                "rerank: upstream body parse failed; no usage counts to attribute"
            );
            (None, String::new())
        }
    };

    // #1087: echo the model name the CALLER addressed, not the id the
    // upstream answered with (the `model_echo` contract). The request half
    // already rewrote `model` to the upstream id. If the response names a
    // model, splice the alias so the other bytes the provider wrote
    // (relevance-score spellings included) still reach the caller.
    let body_bytes = match crate::model_echo::restamp_json_bytes(
        &body_bytes,
        &model_name,
        crate::model_echo::top_level_model,
    ) {
        Some(rewritten) => bytes::Bytes::from(rewritten),
        None => body_bytes,
    };

    // Content capture (#700): the relayed response bytes are the JSON the
    // caller sees; non-UTF-8 (unexpected) degrades to lossy text.
    let captured_content = match (&captured_prompt, content_cap) {
        (Some(prompt), Some(cap)) => Some(CapturedContent::new(
            prompt,
            &String::from_utf8_lossy(&body_bytes),
            cap as usize,
        )),
        _ => None,
    };

    let mut resp = axum::response::Response::new(axum::body::Body::from(body_bytes));

    // Forward content-type from upstream.
    if let Some(ct) = upstream_headers.get("content-type") {
        if let Ok(hv) = HeaderValue::from_bytes(ct.as_bytes()) {
            resp.headers_mut()
                .insert(axum::http::header::CONTENT_TYPE, hv);
        }
    }
    resp.headers_mut().insert(
        axum::http::header::HeaderName::from_static("x-aisix-request-id"),
        HeaderValue::from_str(request_id).unwrap_or_else(|_| HeaderValue::from_static("")),
    );

    // #911 [21]: commit the reserved layers with the actual token cost so
    // TPM/TPD is enforced for /v1/rerank like chat + embeddings. Pre-fix the
    // reservation dropped uncommitted and the token counter never moved.
    let total_tokens = usage
        .as_ref()
        .map(|u| u64::from(u.prompt_tokens))
        .unwrap_or(0);
    reservation
        .commit_tokens(aisix_ratelimit::TokenCharge::reported(total_tokens))
        .await;

    Ok(RerankDispatchSuccess {
        response: resp,
        provider: provider_label,
        model_id: target.id.clone(),
        provider_key_id: pk_id,
        upstream_model,
        applied_guardrails: applied_guardrails.clone(),
        usage,
        provider_request_id,
        redactions,
        monitor_hits,
        captured_content,
    })
}

/// Pull the input token counter out of a rerank response body.
/// Returns `None` when no recognisable usage field is present.
///
/// Three known wire shapes (per #213):
/// - **OpenAI-compat** — `usage.prompt_tokens` (or `usage.input_tokens`)
/// - **Cohere** — `meta.billed_units.input_tokens`, when present
///   (<https://docs.cohere.com/reference/rerank>); its rerank models
///   report only `search_units`, which yields `None`
/// - **Jina** — `usage.total_tokens`
///   (<https://api.jina.ai/v1/rerank>)
///
/// Rerank has no completion side — all three providers tokenise
/// only the input (query + documents). The single counter is what
/// cp-api multiplies by the model's per-token price for billing.
///
/// Shared with passthrough routes that relay a rerank body, so the typed
/// endpoint and a route meter the same response identically.
pub(crate) fn rerank_usage(body: &Value) -> Option<RerankUsage> {
    rerank_prompt_tokens(body).map(|prompt_tokens| RerankUsage {
        prompt_tokens,
        upstream_total_tokens: crate::usage_attr::reported_total_tokens(body.get("usage")),
    })
}

fn rerank_prompt_tokens(body: &Value) -> Option<u32> {
    // OpenAI-compat / Jina shape: `usage` object at the top level.
    if let Some(usage) = body.get("usage") {
        let tokens = usage
            .get("prompt_tokens")
            .or_else(|| usage.get("input_tokens"))
            .or_else(|| usage.get("total_tokens"))
            .and_then(|v| v.as_u64());
        if let Some(t) = tokens {
            return Some(t as u32);
        }
    }
    // Cohere shape: `meta.billed_units.input_tokens`.
    if let Some(units) = body.get("meta").and_then(|m| m.get("billed_units")) {
        if let Some(t) = units.get("input_tokens").and_then(|v| v.as_u64()) {
            return Some(t as u32);
        }
    }
    None
}

/// Issue #405: push one `UsageEvent` onto cp-api's telemetry sink
/// and fan it out to per-env OTLP exporters. Mirrors the shape of
/// `embeddings::emit_usage_event` (#402) — rerank, like embeddings,
/// has no completion side, no streaming, no reasoning tokens.
/// `inbound_protocol = "openai"` per chat.rs convention; rerank
/// uses the OpenAI-compatible request shape regardless of upstream.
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
    usage: &RerankUsage,
    provider_request_id: &str,
    client: &ClientContext,
    // Per-detector PII mask counts (#932/#696). Empty = no redaction.
    redacted_entity_counts: crate::redact::RedactionCounts,
    // Monitor-mode guardrail observations (AISIX-Cloud#562).
    guardrail_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    // Captured request/response content (#700). Forwarded only to `fan_out`,
    // never to the CP sink.
    content: Option<&CapturedContent>,
    // The request's enforced-guardrail audit handle (AISIX-Cloud#1330).
    audit: &crate::usage_attr::GuardrailAudit,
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
        total_tokens: usage.upstream_total_tokens.unwrap_or(0),
        // Narrowed to the winning attempt's own latency below
        // (`apply_winning_attempt`) once a failover put earlier attempts
        // in front of it; they emitted their own events.
        upstream_latency_ms: crate::attempt::measured_ms(elapsed),
        downstream_latency_ms: crate::attempt::measured_ms(elapsed),
        status_code,
        provider_request_id: provider_request_id.to_string(),
        inbound_protocol: "openai".to_string(),
        applied_guardrails: applied_guardrails.to_vec(),
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        request_headers: client.request_headers.clone(),
        redacted_entity_counts,
        guardrail_monitor_hits,
        guardrail_enforced_hits: crate::usage_attr::enforced_hits(audit),
        guardrail_scores: crate::usage_attr::guardrail_scores(audit),
        guardrail_bypassed_reason: crate::usage_attr::bypass_reason(audit),
        ..Default::default()
    };
    // Per-PK attribution tags (provider_kind / provider_featured /
    // branded_provider / pk_label / byo_label) ARE populated — same lookup as
    // chat / messages / responses / embeddings (AISIX-Cloud#867 parity).
    crate::usage_attr::apply_pk_telemetry(&mut event, pk);
    crate::usage_attr::apply_winning_attempt(&mut event, winner);
    crate::usage_attr::apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
    let usage_model =
        crate::usage_attr::usage_event_model_label(snap, &event.requested_model).into_owned();
    crate::usage_attr::emit_usage(
        state,
        snap,
        crate::operation::RERANK,
        event,
        crate::usage_attr::usage_attribution(&usage_model, pk),
        content,
        client.trace.as_ref(),
        /* terminal */ true,
        /* dispatched */ true,
    );
    let owned_caller = crate::request_metrics::Caller::from_api_key_id(snap, api_key_id);
    crate::request_metrics::record_usage(
        state,
        "/v1/rerank",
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
            output: 0,
            total: usage.prompt_tokens,
            // No upstream on this surface reports prompt-cache detail.
            cached: 0,
            cache_read: 0,
            cache_creation: 0,
            client_type: client.client_type(),
        },
    );
}
/// Only vendors with a compatible HTTP rerank route have a built-in base.
/// NVIDIA's is [`crate::nvidia_rerank::endpoint_url`].
fn rerank_url(provider: &str, api_base: &str) -> Option<String> {
    let default_base = match provider {
        "openai" => "https://api.openai.com",
        "cohere" => "https://api.cohere.com",
        "jina" => "https://api.jina.ai",
        "openrouter" => "https://openrouter.ai/api/v1",
        "vercel" => "https://ai-gateway.vercel.sh/v1",
        _ => return None,
    };
    let api_base = api_base.trim();
    let base = if api_base.is_empty() {
        default_base
    } else {
        api_base
    };
    if provider == "cohere" {
        return Some(format!(
            "{}/v2/rerank",
            aisix_provider_openai::cohere::api_root(base)
        ));
    }
    Some(crate::dispatch::build_openai_url(base, "/rerank"))
}

#[allow(clippy::too_many_arguments)]
fn emit_access_log(
    model: &str,
    provider: &str,
    api_key_id: &str,
    status: u16,
    elapsed: Duration,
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
    let target = crate::attribution::AccessLogTarget::current();
    let summary = routing.access_log_summary();
    crate::attribution::emit_access_log(AccessLog {
        method: "POST",
        path: "/v1/rerank",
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
    use aisix_provider_openai::OpenAiBridge;
    use axum::body::to_bytes;
    use axum::http::{Request, StatusCode};
    use std::sync::Arc;
    use tower::ServiceExt;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn compatible_retrieval_vendors_have_their_own_rerank_base() {
        assert_eq!(
            super::rerank_url("openrouter", "").as_deref(),
            Some("https://openrouter.ai/api/v1/rerank")
        );
        assert_eq!(
            super::rerank_url("vercel", "").as_deref(),
            Some("https://ai-gateway.vercel.sh/v1/rerank")
        );
        assert_eq!(super::rerank_url("custom", "https://example.com/v1"), None);
    }

    /// Everything a conversion sends upstream as text is offered to the
    /// input guardrails.
    #[test]
    fn a_query_object_and_an_untyped_document_are_screened() {
        let chat = super::rerank_input_to_chat(
            "m",
            &serde_json::json!({
                "query": {"text": "Q"},
                "documents": [
                    "A",
                    {"text": "B", "id": 1},
                    {"title": "C\n\"D\"", "n": 7, "img": "data:image/png;base64,iVBORw0KGgoAAAA"},
                    {"image": "data:x"},
                    {"text": ["E"]},
                    "data:image/png;base64,iVBORw0KGgoAAAA",
                ]
            }),
        );
        let texts: Vec<_> = chat.messages.iter().map(|m| m.content_str()).collect();
        assert_eq!(
            texts,
            [
                "Q",
                "A",
                "B",
                "img\nn\n7\ntitle\nC\n\"D\"",
                "text\nE",
                "data:image/png;base64,iVBORw0KGgoAAAA",
            ]
        );

        let extended = super::rerank_input_to_chat(
            "m",
            &serde_json::json!({"query": {"text": "a\nb", "note": "N"}}),
        );
        assert_eq!(extended.messages[0].content_str(), "note\nN\ntext\na\nb");

        // The text itself is read whatever it looks like, alone or not.
        let image = "data:image/png;base64,iVBORw0KGgo/forbidden";
        for query in [
            serde_json::json!({"text": image}),
            serde_json::json!({"text": image, "note": ""}),
        ] {
            let chat = super::rerank_input_to_chat("m", &serde_json::json!({"query": query}));
            assert!(chat.messages[0].content_str().contains("/forbidden"));
        }
    }

    #[test]
    fn only_a_real_inline_image_is_left_out_of_screening() {
        assert!(super::is_inline_image("data:image/jpeg;base64,/9j/4AAQ"));
        for text in [
            "data:forbidden text;base64,",
            "data:;base64,forbidden",
            "data:image/png;base64,forbidden",
            "data:image/forbidden;base64,iVBORw0KGgoAAAA",
            "data:image/png;base64,iVBORw0KGgo a@x.com",
            "https://example.com/a.png",
        ] {
            assert!(!super::is_inline_image(text), "{text}");
        }
    }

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

    fn openai_model(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{"display_name":"{name}","provider":"openai","model_name":"text-embedding-3-small","provider_key_id":"{PK_ID}"}}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-1", m, 1)
    }

    fn anthropic_model(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{"display_name":"{name}","provider":"anthropic","model_name":"claude-3-5-haiku-20241022","provider_key_id":"{PK_ID}"}}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-1", m, 1)
    }

    fn cohere_model(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{"display_name":"{name}","provider":"cohere","model_name":"rerank-english-v3.0","provider_key_id":"{PK_ID}"}}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-1", m, 1)
    }

    fn jina_model(name: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{"display_name":"{name}","provider":"jina","model_name":"jina-reranker-v2-base-multilingual","provider_key_id":"{PK_ID}"}}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("m-1", m, 1)
    }

    fn provider_key_entry(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-test","api_base":"{api_base}","provider":"openai","adapter":"openai"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    fn new_snap(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(provider_key_entry(api_base));
        snap
    }

    /// An OpenAI PK carrying per-PK telemetry attribution tags
    /// (AISIX-Cloud#867) so an emitted /v1/rerank UsageEvent can be asserted
    /// to surface the upstream vendor + PK label the dashboard's Logs detail
    /// shows. Reuses `PK_ID` so the rerank model fixtures still reference it.
    fn provider_key_entry_tagged(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-test","api_base":"{api_base}","provider":"openai","adapter":"openai","telemetry_tags":{{"kind":"catalog","featured":true,"branded_provider":"openai","pk_label":"prod-rerank-key"}}}}"#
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

    /// AISIX-Cloud#867: an OpenAI PK that carries `request.*` overrides
    /// (`default_body_fields` + `default_headers`). Clones the plain openai PK
    /// JSON and appends a `request` block; reuses `PK_ID` so the rerank model
    /// fixtures still reference it. Used to prove the resolved PK's request
    /// overrides reach the rerank upstream body + headers.
    fn provider_key_entry_overrides(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-test","api_base":"{api_base}","provider":"openai","adapter":"openai","request":{{"default_body_fields":{{"safe_flag":true}},"default_headers":{{"x-custom":"trace-on"}}}}}}"#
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
        Request::builder()
            .method("POST")
            .uri("/v1/rerank")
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

    /// #545: a configured input guardrail must fire on /v1/rerank — a blocked
    /// `query` returns 422 content_filter and the upstream is never contacted.
    #[tokio::test]
    async fn input_guardrail_blocks_query_returns_422() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"results": []})),
            )
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(cohere_model("rr"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let app = build_app(snap);
        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "rr", "query": "find BLOCKME", "documents": ["x", "y"]
            })))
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

    /// #545: a blocked literal in `documents` (not the query) is also scanned.
    #[tokio::test]
    async fn input_guardrail_blocks_document_returns_422() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"results": []})),
            )
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(cohere_model("rr"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let app = build_app(snap);
        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "rr", "query": "fine query", "documents": ["clean", "has BLOCKME inside"]
            })))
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

    /// #545 companion: a benign query/documents with a guardrail configured
    /// still dispatches to the upstream (`expect(1)`) and returns 200 — the
    /// guardrail must not block clean rerank traffic.
    #[tokio::test]
    async fn input_guardrail_allows_benign_rerank_forwards_200() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v2/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "rr-ok",
                "results": [{"index": 0, "relevance_score": 0.9}],
                "meta": {"billed_units": {"search_units": 1}}
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        let pk_json = format!(
            r#"{{"display_name":"cohere-up","api_key":"sk-cohere-mock","api_base":"{}","provider":"cohere","adapter":"openai"}}"#,
            upstream.uri()
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&pk_json).unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        snap.models.insert(cohere_model("rr"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "rr", "query": "a fine query", "documents": ["clean a", "clean b"]
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn unauthenticated_returns_401() {
        let snap = new_snap("http://unused");
        let app = build_app(snap);

        let req = Request::builder()
            .method("POST")
            .uri("/v1/rerank")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model":"m","query":"hi","documents":["a"]}"#,
            ))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn unknown_model_returns_404() {
        let snap = new_snap("http://unused");
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "no-such/model",
                "query": "search",
                "documents": ["doc1"]
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn forbidden_model_returns_403() {
        let snap = new_snap("https://api.openai.com");
        snap.models.insert(openai_model("rerank-model"));
        snap.apikeys.insert(apikey_entry(&["other-model"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "rerank-model",
                "query": "search",
                "documents": ["doc1"]
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    /// Issue #168 regression: only OpenAI's API exposes the
    /// documented `/v1/rerank` route + body shape. A non-OpenAI
    /// Model configured here must be rejected at the gateway
    /// boundary with 400 (parallel to /v1/responses §4.6) rather
    /// than dispatched to an upstream that would 404.
    #[tokio::test]
    async fn non_openai_provider_returns_400_invalid_request() {
        let snap = new_snap("https://api.anthropic.com");
        snap.models.insert(anthropic_model("anthropic-rerank"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "anthropic-rerank",
                "query": "search",
                "documents": ["doc1"]
            })))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let message = v["error"]["message"].as_str().unwrap();
        // Per #213 Phases 1–2: the rejection message enumerates the
        // accepted set `{OpenAI, Cohere, Jina}`. Pin each provider
        // name individually so:
        //   - a regression that drops a provider from the gate's
        //     accepted set fails this assertion (the missing name
        //     wouldn't appear in the error message);
        //   - future Phase 2.5+ additions can reword the message
        //     freely without breaking this test (substring-per-
        //     provider is forward-compatible per audit LOW-2 on
        //     PR #227).
        assert!(message.contains("OpenAI"), "got {message:?}");
        assert!(message.contains("Cohere"), "got {message:?}");
        assert!(message.contains("Jina"), "got {message:?}");
        assert!(message.contains("NVIDIA"), "got {message:?}");
    }

    /// Issue #213 Phase 2: a Model with `provider: "jina"` MUST
    /// dispatch successfully on `/v1/rerank`. Jina's rerank
    /// (https://api.jina.ai/v1/rerank) is identity-mapped to the
    /// Cohere/OpenAI-compat wire shape — same body fields
    /// (`{model, query, documents, top_n, ...}`), same Bearer
    /// auth, same `results: [{index, relevance_score}]` response
    /// shape — so the gateway forwards verbatim with only the
    /// `model` field rewritten.
    #[tokio::test]
    async fn jina_provider_dispatches_to_upstream_with_bearer_auth() {
        use wiremock::matchers::header;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .and(header("authorization", "Bearer jina_mock_secret"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "jina-reranker-v2-base-multilingual",
                "usage": {"total_tokens": 42},
                "results": [
                    {"index": 0, "relevance_score": 0.91},
                    {"index": 1, "relevance_score": 0.27}
                ]
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        // Operator-style configuration: bare host, no /v1 suffix.
        // The gateway's `build_openai_url` produces `/v1/rerank` correctly
        // for both `https://api.jina.ai` and `https://api.jina.ai/v1`.
        let pk_json = format!(
            r#"{{"display_name":"jina-up","api_key":"jina_mock_secret","api_base":"{}","provider":"jina"}}"#,
            upstream.uri()
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&pk_json).unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        snap.models.insert(jina_model("jina-rerank"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "jina-rerank",
                "query": "search query",
                "documents": ["doc one", "doc two"],
                "top_n": 2
            })))
            .await
            .unwrap();

        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "Jina provider must dispatch successfully on /v1/rerank per #213 Phase 2"
        );

        // Pin the EXACT field set forwarded to Jina (parallel to the
        // Cohere case). Jina's documented body is
        // `{model, query, documents, top_n, return_documents}`; the
        // gateway forwards verbatim with only `model` rewritten. A
        // regression injecting an OpenAI-only field would 400 against
        // Jina without failing a happy-path 200 alone.
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        let upstream_body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(
            upstream_body["model"], "jina-reranker-v2-base-multilingual",
            "model field MUST be rewritten to upstream model_name"
        );
        let upstream_obj = upstream_body.as_object().unwrap();
        let mut keys: Vec<&str> = upstream_obj.keys().map(String::as_str).collect();
        keys.sort();
        assert_eq!(keys, vec!["documents", "model", "query", "top_n"]);
    }

    /// Issue #213 Phase 1: a Model with `provider: "cohere"` MUST
    /// dispatch successfully on `/v1/rerank` (Cohere natively
    /// implements the same body shape OpenAI-compat servers use).
    /// Pre-#213 the gate only accepted OpenAI; this test pins the
    /// expansion at the unit level.
    #[tokio::test]
    async fn cohere_provider_dispatches_to_upstream_with_bearer_auth() {
        use wiremock::matchers::header;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v2/rerank"))
            .and(header("authorization", "Bearer sk-cohere-mock"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "rerank-resp-cohere-01",
                "results": [
                    {"index": 1, "relevance_score": 0.95},
                    {"index": 0, "relevance_score": 0.42},
                ],
                "meta": {
                    "api_version": {"version": "1"},
                    "billed_units": {"search_units": 1}
                }
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        // Cohere's API base form: bare host. Rerank goes to the native
        // `/v2/rerank` under it.
        let pk_json = format!(
            r#"{{"display_name":"cohere-up","api_key":"sk-cohere-mock","api_base":"{}","provider":"cohere","adapter":"openai"}}"#,
            upstream.uri()
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&pk_json).unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        snap.models.insert(cohere_model("cohere-rerank"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "cohere-rerank",
                "query": "search query",
                "documents": ["doc one", "doc two"],
                "top_n": 2
            })))
            .await
            .unwrap();

        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "Cohere provider must dispatch successfully on /v1/rerank per #213 Phase 1"
        );

        // Verify the upstream-side body: model rewritten to the
        // `model_name` from the Cohere Model entry; everything else
        // verbatim. wiremock's `matchers::header` already pinned the
        // Bearer auth on the upstream request matcher.
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received.len(), 1, "exactly one upstream call expected");
        let upstream_body: serde_json::Value =
            serde_json::from_slice(&received[0].body).expect("upstream body is valid JSON");
        assert_eq!(
            upstream_body["model"], "rerank-english-v3.0",
            "model field MUST be rewritten to upstream model_name; got {}",
            upstream_body["model"]
        );
        assert_eq!(upstream_body["query"], "search query");
        assert_eq!(
            upstream_body["documents"],
            serde_json::json!(["doc one", "doc two"])
        );
        assert_eq!(upstream_body["top_n"], 2);

        // Per #213 audit MEDIUM-2: pin the EXACT field set sent to
        // Cohere. Cohere's `/v1/rerank` documents `{model, query,
        // documents, top_n, return_documents, max_chunks_per_doc}`
        // (https://docs.cohere.com/reference/rerank). The gateway
        // forwards verbatim — but a future regression that injects
        // an OpenAI-only field (e.g. `dimensions` from embeddings,
        // or `stream` from chat) would break Cohere upstream
        // without failing a "happy path 200" test. Pinning the
        // exact key set catches that.
        let upstream_obj = upstream_body
            .as_object()
            .expect("upstream body is a JSON object");
        let mut keys: Vec<&str> = upstream_obj.keys().map(String::as_str).collect();
        keys.sort();
        assert_eq!(
            keys,
            vec!["documents", "model", "query", "top_n"],
            "upstream body must contain ONLY the fields the caller sent (no gateway-injected extras)"
        );
    }

    #[tokio::test]
    async fn happy_path_forwards_to_upstream() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "results": [{"index": 0, "relevance_score": 0.9}]
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(openai_model("my-reranker"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "my-reranker",
                "query": "search query",
                "documents": ["doc1", "doc2"]
            })))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        upstream.verify().await;
    }

    /// AISIX-Cloud#1289: a rerank response object carries an `id` (Cohere
    /// sends one) and it must reach the UsageEvent — the handler recorded
    /// none before. Fails before the fix (empty), passes after.
    #[tokio::test]
    async fn records_the_provider_response_id_1289() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "rerank_1289",
                "results": [{"index": 0, "relevance_score": 0.9}],
                "model": "rerank-multilingual-v3.0",
                "usage": {"prompt_tokens": 12, "total_tokens": 12}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(openai_model("rerank-openai"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));

        let resp = tower::ServiceExt::oneshot(
            crate::build_router(state),
            make_req(serde_json::json!({
                "model": "rerank-openai",
                "query": "q",
                "documents": ["a", "b"]
            })),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert_eq!(event.provider_request_id, "rerank_1289");
        assert_ne!(event.request_id, event.provider_request_id);
    }

    /// Issue #405: a successful /v1/rerank call must emit a
    /// `UsageEvent` with the upstream-reported `prompt_tokens`,
    /// `inbound_protocol = "openai"`, `model_id`, `api_key_id`.
    /// Pre-#405 the rerank handler dropped the event entirely.
    #[tokio::test]
    async fn emits_usage_event_on_200_openai_compat_issue_405() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // OpenAI-compat rerank: `usage.prompt_tokens`.
        let upstream_body = serde_json::json!({
            "id": "rerank-1",
            "results": [{"index": 0, "relevance_score": 0.9}],
            "model": "rerank-multilingual-v3.0",
            "usage": {"prompt_tokens": 31, "total_tokens": 31}
        });
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(openai_model("rerank-openai"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "rerank-openai",
            "query": "what is the capital of France?",
            "documents": ["Paris", "London", "Berlin"]
        });
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for /v1/rerank 200")
            .expect("usage_sink sender dropped");

        assert_eq!(event.prompt_tokens, 31);
        assert_eq!(
            event.completion_tokens, 0,
            "rerank has no completion side — completion_tokens must be 0",
        );
        assert_eq!(event.status_code, 200);
        assert_eq!(event.api_key_id, "k-1");
        assert_eq!(event.model_id, "m-1");
        assert_eq!(event.inbound_protocol, "openai");
        assert!(!event.request_id.is_empty());
        assert!(!event.occurred_at.is_empty());
    }

    /// #379 parity: a successful /v1/rerank 200 whose request was governed by a
    /// configured guardrail must surface that guardrail's `{kind, hook}` on the
    /// emitted UsageEvent — exactly like /v1/embeddings. An env-scoped keyword
    /// guardrail (literal the benign request never matches) is attached so the
    /// request passes (200) but the applied set is non-empty. Pre-fix the rerank
    /// handler left `applied_guardrails` at Default (empty), so Logs couldn't
    /// show which guardrails ran on rerank traffic.
    #[tokio::test]
    async fn applied_guardrails_recorded_on_usage_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // OpenAI-compat rerank: `usage.prompt_tokens` so the handler reaches
        // the emit path (emission is gated on a recognisable usage field).
        let upstream_body = serde_json::json!({
            "id": "rerank-guarded",
            "results": [{"index": 0, "relevance_score": 0.9}],
            "model": "rerank-multilingual-v3.0",
            "usage": {"prompt_tokens": 23, "total_tokens": 23}
        });
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(openai_model("rerank-openai"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        // ALLOW guardrail: a literal the benign request below never matches, so
        // it governs the request (non-empty applied set) without blocking it.
        crate::seed_env_scoped_guardrail(&snap, keyword_input_guardrail("BLOCKME"));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "rerank-openai",
            "query": "a perfectly fine query",
            "documents": ["Paris", "London", "Berlin"]
        });
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for /v1/rerank 200")
            .expect("usage_sink sender dropped");
        assert!(
            !ev.applied_guardrails.is_empty(),
            "the configured guardrail must surface on the UsageEvent's applied set",
        );
        assert_eq!(
            ev.applied_guardrails[0].kind, "keyword",
            "applied entry kind must mirror the configured guardrail's kind",
        );
    }

    /// Issue #405 audit MEDIUM: Jina's wire shape only puts
    /// `total_tokens` in the usage block (no `prompt_tokens` or
    /// `input_tokens` field). The extractor's precedence chain
    /// must fall through correctly — without this test, a refactor
    /// that broke the `total_tokens` arm would silently zero out
    /// every Jina-backed billing row.
    #[tokio::test]
    async fn emits_usage_event_on_jina_total_tokens_only_shape_audit_m1() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // Jina wire shape: `usage.total_tokens` only (no prompt /
        // input variant). Real Jina rerank responses look exactly
        // like this.
        let upstream_body = serde_json::json!({
            "model": "jina-reranker-v1-base-en",
            "results": [{"index": 0, "relevance_score": 0.87}],
            "usage": {"total_tokens": 19}
        });
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(jina_model("rerank-jina"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "rerank-jina",
            "query": "x",
            "documents": ["a", "b"]
        });
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for Jina-shape rerank 200")
            .expect("usage_sink sender dropped");

        assert_eq!(
            event.prompt_tokens, 19,
            "Jina usage.total_tokens must be surfaced as prompt_tokens \
             (rerank has no completion side; precedence chain must fall through)",
        );
        assert_eq!(event.completion_tokens, 0);
        assert_eq!(event.inbound_protocol, "openai");
    }

    /// Issue #405: Cohere reports `meta.billed_units.search_units` and no
    /// token count. The request must still reach the usage-event table,
    /// which the console Logs and budgets read, at zero tokens.
    #[tokio::test]
    async fn emits_usage_event_on_cohere_wire_shape_issue_405() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // Cohere's live wire shape: search units only, no token count.
        let upstream_body = serde_json::json!({
            "id": "rerank-cohere",
            "results": [{"index": 0, "relevance_score": 0.95}],
            "meta": {
                "api_version": {"version": "2"},
                "billed_units": {"search_units": 1}
            }
        });
        Mock::given(method("POST"))
            .and(path("/v2/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(cohere_model("rerank-cohere"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "rerank-cohere",
            "query": "x",
            "documents": ["a", "b"]
        });
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for Cohere-shape rerank 200")
            .expect("usage_sink sender dropped");

        assert_eq!(
            event.prompt_tokens, 0,
            "Cohere reports search units, not tokens: the event records zero tokens",
        );
        assert_eq!(event.status_code, 200);
        assert_eq!(event.inbound_protocol, "openai");
    }

    /// An upstream 200 with no recognisable usage field (neither `usage`
    /// nor `meta.billed_units`) still emits its usage event, at zero
    /// tokens: every request is recorded.
    #[tokio::test]
    async fn emits_zero_token_usage_event_when_upstream_lacks_usage_fields() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let upstream_body = serde_json::json!({
            "id": "rerank-bare",
            "results": []
        });
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(openai_model("rerank-openai"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "rerank-openai",
            "query": "x",
            "documents": ["a"]
        });
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted when upstream lacks usage fields")
            .expect("usage_sink sender dropped");
        assert_eq!(event.prompt_tokens, 0);
        assert_eq!(event.completion_tokens, 0);
        assert_eq!(event.status_code, 200);
    }

    #[tokio::test]
    async fn no_usage_response_still_emits_guardrail_attribution() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "rerank-bare",
                "results": []
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(openai_model("rerank-openai"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, masking_input_guardrail());

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let state = crate::ProxyState::new(SnapshotHandle::new(snap), hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));

        let resp = tower::ServiceExt::oneshot(
            crate::build_router(state),
            make_req(serde_json::json!({
                "model": "rerank-openai",
                "query": "build version: 9.9.9",
                "documents": ["clean"]
            })),
        )
        .await
        .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("a guardrail decision is not token-accounting noise")
            .expect("usage sink remains open");
        assert_eq!(ev.prompt_tokens, 0);
        assert_eq!(ev.guardrail_enforced_hits.len(), 1, "{ev:?}");
        assert_eq!(ev.guardrail_enforced_hits[0].action, "masked");
        assert_eq!(ev.applied_guardrails.len(), 1);
    }

    /// Per #655 parity (was #405 negative pinning): an upstream 5xx now emits
    /// ONE zero-token UsageEvent so the failed /v1/rerank request is visible in
    /// Logs (status + error class), instead of being dropped. The 200-without-
    /// usage-fields case (test above) still emits nothing.
    #[tokio::test]
    async fn upstream_5xx_emits_zero_token_error_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .respond_with(ResponseTemplate::new(500).set_body_string("Internal"))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(openai_model("rerank-openai"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "rerank-openai",
            "query": "x",
            "documents": ["a"]
        });
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("a failed /v1/rerank must emit a zero-token UsageEvent")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.status_code, 502, "upstream 5xx maps to 502");
        assert_eq!(ev.prompt_tokens, 0);
        assert_eq!(ev.requested_model, "rerank-openai");
        assert_eq!(ev.api_key_id, "k-1");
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

    /// AISIX-Cloud#867 parity: a successful /v1/rerank 200 must stamp the
    /// five per-PK telemetry attribution fields (provider_kind /
    /// provider_featured / branded_provider / pk_label) from the resolved
    /// ProviderKey's `telemetry_tags` — exactly like /v1/chat/completions,
    /// /v1/messages, /v1/responses, and /v1/embeddings. Pre-fix the rerank
    /// handler left these at Default (wire NULL), so the dashboard's Logs
    /// detail couldn't show the upstream vendor + PK label for rerank spend.
    #[tokio::test]
    async fn emits_provider_telemetry_tags_issue_867() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // OpenAI-compat rerank: `usage.prompt_tokens` so the handler reaches
        // the emit path (emission is gated on a recognisable usage field).
        let upstream_body = serde_json::json!({
            "id": "rerank-tagged",
            "results": [{"index": 0, "relevance_score": 0.9}],
            "model": "rerank-multilingual-v3.0",
            "usage": {"prompt_tokens": 12, "total_tokens": 12}
        });
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body))
            .mount(&upstream)
            .await;

        let snap = new_snap_tagged(&upstream.uri());
        snap.models.insert(openai_model("rerank-openai"));
        snap.apikeys.insert(apikey_entry(&["*"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "rerank-openai",
            "query": "what is the capital of France?",
            "documents": ["Paris", "London", "Berlin"]
        });
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for /v1/rerank 200")
            .expect("usage_sink sender dropped");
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
            ev.pk_label, "prod-rerank-key",
            "pk_label must mirror telemetry_tags.pk_label",
        );
    }

    /// AISIX-Cloud#867: the resolved ProviderKey's `request.*` overrides
    /// (`default_body_fields` + `default_headers`) must be applied to the
    /// outbound /v1/rerank request — exactly like the other proxy passthrough
    /// endpoints. The mock matcher ONLY accepts the request when BOTH the
    /// injected body field (`safe_flag:true`) and the injected header
    /// (`x-custom: trace-on`) are present, so a 200 proves the overrides were
    /// applied. Pre-fix the rerank handler dropped them → mock unmatched →
    /// non-200.
    #[tokio::test]
    async fn applies_pk_request_overrides_issue_867() {
        use wiremock::matchers::{body_partial_json, header};

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .and(body_partial_json(serde_json::json!({"safe_flag": true})))
            .and(header("x-custom", "trace-on"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "rerank-1",
                "results": [{"index": 0, "relevance_score": 0.9}],
                "model": "rerank-multilingual-v3.0",
                "usage": {"prompt_tokens": 31, "total_tokens": 31}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap_overrides(&upstream.uri());
        snap.models.insert(openai_model("rerank-openai"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let resp = app
            .oneshot(make_req(serde_json::json!({
                "model": "rerank-openai",
                "query": "what is the capital of France?",
                "documents": ["Paris", "London", "Berlin"]
            })))
            .await
            .unwrap();

        // The mock only matches when both the injected body field and header
        // are present — a 200 proves the PK request overrides were applied.
        assert_eq!(resp.status(), StatusCode::OK);
    }

    fn pii_mask_guardrail() -> ResourceEntry<aisix_core::Guardrail> {
        let json = r#"{"name":"pii","enabled":true,"hook_point":"input","kind":"pii","detectors":[{"type":"email","action":"mask"}]}"#;
        let g: aisix_core::Guardrail = serde_json::from_str(json).unwrap();
        ResourceEntry::new("g-pii", g, 1)
    }

    /// #696: a mask-action PII detector must rewrite `query` + `documents[]`
    /// (plain strings AND `{text}` objects) before the body reaches the
    /// upstream. Pre-#696 the mask action was a silent no-op on /v1/rerank —
    /// the raw text was forwarded. Also pins the counts on the UsageEvent.
    #[tokio::test]
    async fn pii_mask_rewrites_query_and_documents_before_upstream_issue_696() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "results": [],
                "usage": {"total_tokens": 3}
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(openai_model("rr"));
        snap.apikeys.insert(apikey_entry(&["*"]));
        crate::seed_env_scoped_guardrail(&snap, pii_mask_guardrail());

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        let handle = SnapshotHandle::new(snap);
        let state = crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_usage_sink(aisix_obs::UsageSink::new(tx));
        let app = crate::build_router(state);

        let body = serde_json::json!({
            "model": "rr",
            "query": "who is a@x.com",
            "documents": ["contact b@y.org now", {"text": "reach c@z.io"}]
        });
        let resp = tower::ServiceExt::oneshot(app, make_req(body))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let reqs = upstream.received_requests().await.unwrap();
        let sent = String::from_utf8_lossy(&reqs[0].body).into_owned();
        assert!(sent.contains("[EMAIL_REDACTED]"), "sent: {sent}");
        for raw in ["a@x.com", "b@y.org", "c@z.io"] {
            assert!(!sent.contains(raw), "raw PII forwarded upstream: {sent}");
        }

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted")
            .expect("usage_sink sender dropped");
        assert_eq!(
            event.redacted_entity_counts.get("email"),
            Some(&3),
            "mask counts must reach the UsageEvent"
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
        snap.models.insert(openai_model("rerank-model"));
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
            make_req(serde_json::json!({
                "model": "rerank-model",
                "query": "please BLOCKME",
                "documents": ["a"]
            })),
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
            .and(path("/v1/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "results": [{"index": 0, "relevance_score": 0.9}],
                "usage": {"prompt_tokens": 4, "total_tokens": 4}
            })))
            .mount(&upstream)
            .await;

        let snap = new_snap(&upstream.uri());
        snap.models.insert(openai_model("rerank-model"));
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
            make_req(serde_json::json!({
                "model": "rerank-model",
                "query": "build version: 9.9.9 ok",
                "documents": ["clean"]
            })),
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
}
