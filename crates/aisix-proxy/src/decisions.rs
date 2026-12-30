//! `POST /v1/systemone` and `POST /v1/decisions` — structured decision
//! endpoints.
//!
//! The two routes take the same kind of request in two wire formats: the
//! System One format (TypeSafe's `{state, questions: {<name>: …}}`) and
//! OpenAI's Decisions format (`{input, questions: [...]}`). Which upstream
//! serves a request is decided by the resolved target's Provider Key:
//!
//! | provider     | upstream                                           | format     |
//! |--------------|----------------------------------------------------|------------|
//! | `typesafe`   | `{api_base or https://api.typesafe.ai}/v1/systemone` | System One |
//! | `azure`      | Microsoft Foundry `{base}/providers/microsoft/v1/systemone` | System One |
//! | `openrouter` | `{api_base}/systemone`                             | System One |
//! | `openai`     | `{api_base or https://api.openai.com/v1}/decisions` | Decisions  |
//!
//! `/v1/systemone` also takes `multipart/form-data`, which is turned into
//! the JSON request it carries before anything else reads it. A System One
//! upstream receives the caller's `TypeSafe-Danger-Zone-*` headers.
//!
//! When the caller's format is the upstream's, the body goes out verbatim
//! with only `model` rewritten and comes back verbatim with only `model`
//! restamped (`model_echo`), so fields this gateway does not know pass in
//! both directions. Otherwise the request and response are converted
//! (`decisions_convert`).
//!
//! Attached guardrails do not run here, and nothing is redacted: that is the
//! product decision for these endpoints (`guardrail_coverage` declares it).

use aisix_obs::{content_capture_cap, AccessLog, CapturedContent, UsageEvent};
use axum::extract::{FromRequest, State};
use axum::http::HeaderValue;
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use serde_json::Value;
use std::time::{Duration, Instant};

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::decisions_convert::{self as convert, DecisionUsage, Json};
use crate::error::ProxyError;
use crate::operation::Surface;
use crate::state::ProxyState;

/// The two decision wire formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    SystemOne,
    Decisions,
}

/// One of the two client-facing routes.
struct Endpoint {
    path: &'static str,
    format: Format,
    surface: Surface,
}

const SYSTEMONE: Endpoint = Endpoint {
    path: "/v1/systemone",
    format: Format::SystemOne,
    surface: crate::operation::SYSTEMONE,
};

const DECISIONS: Endpoint = Endpoint {
    path: "/v1/decisions",
    format: Format::Decisions,
    surface: crate::operation::DECISIONS,
};

/// The providers that serve a decision request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Upstream {
    TypeSafe,
    /// Microsoft Foundry, reached through an `azure` Provider Key.
    Foundry,
    OpenRouter,
    OpenAi,
}

pub(crate) fn uses_foundry_credential(key: &aisix_core::ProviderKey) -> bool {
    matches!(Upstream::of(&key.provider), Some(Upstream::Foundry))
}

impl Upstream {
    fn of(provider: &str) -> Option<Self> {
        match provider.trim().to_ascii_lowercase().as_str() {
            aisix_core::models::TYPESAFE_PROVIDER => Some(Upstream::TypeSafe),
            "azure" => Some(Upstream::Foundry),
            "openrouter" => Some(Upstream::OpenRouter),
            "openai" => Some(Upstream::OpenAi),
            _ => None,
        }
    }

    fn format(self) -> Format {
        match self {
            Upstream::OpenAi => Format::Decisions,
            Upstream::TypeSafe | Upstream::Foundry | Upstream::OpenRouter => Format::SystemOne,
        }
    }
}

/// `POST /v1/systemone` takes its body as JSON, or as `multipart/form-data`
/// whose `request` part holds the JSON and whose other parts hold the
/// bytes of the assets that name them in `part`.
pub async fn systemone(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    req: axum::extract::Request,
) -> Response {
    let limit = state.request_body_limit_bytes;
    let body = if is_multipart(req.headers()) {
        match axum::extract::Multipart::from_request(req, &()).await {
            Ok(form) => systemone_form(form, limit).await,
            Err(rej) => Err(ProxyError::InvalidRequest(format!(
                "invalid multipart body: {}",
                rej.body_text()
            ))),
        }
    } else {
        Bytes::from_request(req, &())
            .await
            .map_err(|rej| crate::error::proxy_error_from_bytes_rejection(rej, limit))
    };
    handle(&SYSTEMONE, state, auth, client, body).await
}

pub async fn decisions(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    body: Result<Bytes, axum::extract::rejection::BytesRejection>,
) -> Response {
    let body = body.map_err(|rej| {
        crate::error::proxy_error_from_bytes_rejection(rej, state.request_body_limit_bytes)
    });
    handle(&DECISIONS, state, auth, client, body).await
}

fn is_multipart(headers: &axum::http::HeaderMap) -> bool {
    headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| {
            ct.split(';')
                .next()
                .is_some_and(|m| m.trim().eq_ignore_ascii_case("multipart/form-data"))
        })
}

/// The multipart part that holds the JSON request.
const FORM_REQUEST_PART: &str = "request";

/// The JSON request a multipart `/v1/systemone` body carries, each asset
/// that names a part inlined as base64.
async fn systemone_form(
    mut form: axum::extract::Multipart,
    limit: usize,
) -> Result<Bytes, ProxyError> {
    let read_error = |e| crate::error::proxy_error_from_multipart(e, limit, "multipart read error");
    let mut request: Vec<Bytes> = Vec::new();
    let mut files: Vec<(String, Bytes)> = Vec::new();
    while let Some(field) = form.next_field().await.map_err(read_error)? {
        let name = field.name().unwrap_or("").to_owned();
        let data = field.bytes().await.map_err(read_error)?;
        if name == FORM_REQUEST_PART {
            request.push(data);
        } else {
            files.push((name, data));
        }
    }
    let invalid = |msg: String| ProxyError::InvalidRequest(msg);
    let [request] = request.as_slice() else {
        return Err(invalid(format!(
            "a multipart body needs exactly one `{FORM_REQUEST_PART}` part holding the JSON request"
        )));
    };
    let doc = serde_json::from_slice::<Json>(request).map_err(|_| {
        invalid(format!(
            "the `{FORM_REQUEST_PART}` part must hold a JSON request"
        ))
    })?;
    let doc = convert::inline_form_assets(doc, files).map_err(invalid)?;
    serde_json::to_vec(&doc).map(Bytes::from).map_err(|e| {
        ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
            "serialize request body: {e}"
        )))
    })
}

/// What a successful dispatch hands the handler for its telemetry.
struct Success {
    response: Response,
    provider: String,
    model_id: String,
    provider_key_id: String,
    upstream_model: String,
    /// The model name the upstream reported answering with.
    reported_model: String,
    provider_request_id: String,
    usage: DecisionUsage,
    captured_content: Option<CapturedContent>,
}

async fn handle(
    endpoint: &Endpoint,
    state: ProxyState,
    auth: AuthenticatedKey,
    client: ClientContext,
    body: Result<Bytes, ProxyError>,
) -> Response {
    let started = crate::attribution::request_started();
    let reject = |err: ProxyError| {
        crate::reject::reject_before_dispatch(
            &state,
            "POST",
            endpoint.path,
            &client.request_id,
            Some(&auth.entry.id),
            started,
            crate::reject::Envelope::OpenAi,
            err,
        )
    };
    let raw = match body {
        Ok(raw) => raw,
        Err(err) => return reject(err),
    };
    let doc = match serde_json::from_slice::<Json>(&raw) {
        Ok(doc) => doc,
        Err(_) => {
            return reject(ProxyError::InvalidRequest(
                "invalid JSON request body".into(),
            ))
        }
    };
    let request_id = client.request_id.clone();
    let api_key_id = auth.entry.id.clone();
    let model_name = doc.model().unwrap_or("").to_string();

    let snapshot = state.load_dispatch_snapshot();
    // No guardrail chain is ever resolved on these endpoints, so the audit
    // the emitters read stays empty.
    let audit = crate::usage_attr::GuardrailAudit::default();
    let mut routing = crate::attempt::RoutingTelemetry::default();
    match dispatch(
        endpoint,
        &state,
        &snapshot,
        &auth,
        &client,
        &raw,
        doc,
        &mut routing,
    )
    .await
    {
        Ok(success) => {
            let elapsed = started.elapsed();
            let status = success.response.status().as_u16();
            emit_access_log(
                endpoint,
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
            let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &success.provider_key_id);
            crate::request_metrics::record(
                &state,
                endpoint.path,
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
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                endpoint.surface,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &[],
                &routing.attempts,
                /* terminal_last */ false,
                false,
                &audit,
            );
            emit_usage_event(
                endpoint,
                &state,
                &snapshot,
                &pk,
                &request_id,
                &model_name,
                &api_key_id,
                status,
                elapsed,
                &success,
                &client,
                routing.winner(),
            );
            success.response
        }
        Err(err) => {
            let status = err.status().as_u16();
            let elapsed = started.elapsed();
            let attributed = crate::attribution::current().unwrap_or_default();
            let last_target = crate::request_metrics::LastTarget::new(&snapshot, &attributed);
            emit_access_log(
                endpoint,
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
            crate::request_metrics::record(
                &state,
                endpoint.path,
                crate::request_metrics::Caller::new(&auth),
                last_target.upstream(metric_model.as_ref(), false, routing.fallback_count() > 0),
                status,
                crate::attempt::error_source(&err),
                elapsed,
            );
            crate::usage_attr::note_client_error(&snapshot, &err);
            let failed_terminal = crate::usage_attr::failed_attempts_are_terminal(&routing);
            crate::usage_attr::emit_failed_attempts(
                &state,
                &snapshot,
                endpoint.surface,
                &request_id,
                &model_name,
                &api_key_id,
                &client,
                &[],
                &routing.attempts,
                failed_terminal,
                false,
                &audit,
            );
            if !failed_terminal {
                crate::usage_attr::emit_error_usage_event(
                    &state,
                    &snapshot,
                    endpoint.surface,
                    "openai",
                    &request_id,
                    &model_name,
                    &api_key_id,
                    status,
                    crate::usage_attr::EventError::of(&err),
                    false,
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

/// The kind a decision endpoint refuses to serve, if `model` is one, with
/// the article it takes.
fn unserved_kind(model: &aisix_core::Model) -> Option<&'static str> {
    if model.is_ensemble() {
        Some("an `ensemble`")
    } else if model.is_semantic() {
        Some("a `semantic`")
    } else if model.is_embedding() {
        Some("an `embedding`")
    } else {
        None
    }
}

fn unserved_kind_error(endpoint: &Endpoint, label: String, kind: &str) -> ProxyError {
    ProxyError::InvalidRequest(format!(
        "{label} is {kind} model; {} serves direct and routing models only",
        endpoint.path
    ))
}

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    endpoint: &Endpoint,
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    client_ctx: &ClientContext,
    raw: &Bytes,
    doc: Json,
    routing_out: &mut crate::attempt::RoutingTelemetry,
) -> Result<Success, ProxyError> {
    crate::usage_attr::note_failure_request(snapshot, || String::from_utf8_lossy(raw).into_owned());
    if !matches!(&doc, Json::Object(_)) {
        return Err(ProxyError::InvalidRequest(
            "request body must be a JSON object".into(),
        ));
    }
    let model_name = doc
        .model()
        .ok_or_else(|| ProxyError::InvalidRequest("`model` field missing".into()))?
        .to_string();
    // Only a target that needs the request converted reads it again, from
    // the bytes: nothing parsed is kept while an upstream answers.
    drop(doc);
    let model_entry = crate::model_resolve::resolve_model(snapshot, &model_name)
        .ok_or_else(|| ProxyError::ModelNotFound(model_name.clone()))?;
    if !auth.key().can_access(snapshot, &model_name) {
        return Err(ProxyError::ModelForbidden(model_name.clone()));
    }
    crate::dispatch::check_ip_access(&model_entry.value, &client_ctx.source_ip)?;
    if let Some(kind) = unserved_kind(&model_entry.value) {
        return Err(unserved_kind_error(
            endpoint,
            crate::routing::refused_model_label(&model_name, &model_entry.value),
            kind,
        ));
    }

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

    *routing_out = crate::attempt::RoutingTelemetry::for_request(&model_entry.value.display_name)
        .with_trace(client_ctx.trace.clone());
    let request_id = client_ctx.request_id.as_str();
    let dispatched = crate::routing::dispatch_with_failover(
        state,
        snapshot,
        auth,
        &mut reservation,
        client_ctx,
        crate::dispatch::CredentialSurface::Decisions,
        &model_name,
        &model_entry,
        routing_out,
        |_| true,
        |_| None,
        |target, timeouts| {
            let model_name = &model_name;
            async move {
                let model = &target.model;
                let label = || crate::routing::refused_model_label(model_name, model);
                if let Some(kind) = unserved_kind(model) {
                    return Err(unserved_kind_error(endpoint, label(), kind));
                }
                let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;
                let pk = &pk_entry.value;
                let Some(upstream) = Upstream::of(&pk.provider) else {
                    return Err(ProxyError::InvalidRequest(format!(
                        "{} uses provider `{}`; {} requires a typesafe, azure, openai, or \
                         openrouter provider",
                        label(),
                        pk.provider,
                        endpoint.path
                    )));
                };
                let api_key = crate::dispatch::require_api_key(pk, model)?.to_string();
                let upstream_model = crate::dispatch::require_upstream_model(model)?.to_string();

                let url = aisix_gateway::url_cache::cached_endpoint_url(
                    &pk_entry.id,
                    "proxy/decisions",
                    &[pk.api_base.as_deref().unwrap_or(""), &pk.provider],
                    || upstream_url(upstream, pk),
                )?;

                let token_started = Instant::now();
                let mut headers = axum::http::HeaderMap::new();
                let invalid = |what: &str, e: axum::http::header::InvalidHeaderValue| {
                    ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
                        "{what} contains invalid header chars: {e}"
                    )))
                };
                let (auth_name, auth_value) = match upstream {
                    Upstream::Foundry => match aisix_provider_azure_openai::resolve_credential(
                        &api_key,
                        timeouts.request,
                    )
                    .await
                    .map_err(ProxyError::Bridge)?
                    {
                        aisix_provider_azure_openai::AzureCredential::ApiKey(key) => (
                            axum::http::HeaderName::from_static("api-key"),
                            HeaderValue::from_str(&key).map_err(|e| invalid("api key", e))?,
                        ),
                        aisix_provider_azure_openai::AzureCredential::Bearer(token) => (
                            axum::http::header::AUTHORIZATION,
                            HeaderValue::from_str(&format!("Bearer {token}"))
                                .map_err(|e| invalid("access token", e))?,
                        ),
                    },
                    _ => (
                        axum::http::header::AUTHORIZATION,
                        HeaderValue::from_str(&format!("Bearer {api_key}"))
                            .map_err(|e| invalid("api key", e))?,
                    ),
                };
                let token_wait = token_started.elapsed();
                headers.insert(auth_name.clone(), auth_value);
                headers.insert(
                    axum::http::header::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                );
                headers.insert(
                    axum::http::header::HeaderName::from_static("x-aisix-request-id"),
                    HeaderValue::from_str(request_id).map_err(|e| invalid("request_id", e))?,
                );
                let forwarded_prefixes: &[&str] = match upstream.format() {
                    Format::SystemOne => &[DANGER_ZONE_PREFIX],
                    Format::Decisions => &[],
                };
                aisix_gateway::apply_request_headers(
                    &mut headers,
                    &crate::dispatch::upstream_header_ctx(
                        pk,
                        &pk_entry.id,
                        model,
                        &target.id,
                        client_ctx,
                    )
                    .with_forwarded_prefixes(forwarded_prefixes),
                    auth_name.as_str(),
                );

                let mut request_timeout = timeouts.request;
                let mut asked = None;
                let outbound = if upstream.format() == endpoint.format {
                    // Verbatim but for `model`, spliced so every other byte
                    // the caller wrote goes out as written.
                    crate::model_echo::restamp_json_bytes(
                        raw,
                        &upstream_model,
                        crate::model_echo::top_level_model,
                    )
                    .map_or_else(
                        // A `model` key the byte scanner does not match
                        // (an escaped spelling, a duplicate) still has to
                        // carry the upstream model.
                        || {
                            let doc: Json = serde_json::from_slice(raw)?;
                            serde_json::to_vec(&doc.with_model(&upstream_model)).map(Bytes::from)
                        },
                        |spliced| Ok(Bytes::from(spliced)),
                    )
                    .map_err(|e| {
                        ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
                            "serialize request body: {e}"
                        )))
                    })?
                } else {
                    let request =
                        parse_request(endpoint.format, raw).map_err(ProxyError::InvalidRequest)?;
                    let mut fetched = None;
                    let doc = match upstream.format() {
                        Format::SystemOne => {
                            let mut images = convert::Images {
                                opted_in: convert::Images::opted_in(&headers),
                                fetched: None,
                            };
                            let remote = convert::remote_images(&request);
                            if images.opted_in && !remote.is_empty() {
                                let ctx = fetch_context(
                                    request_id,
                                    model,
                                    pk,
                                    raw.len(),
                                    request_timeout,
                                );
                                let media = aisix_gateway::media_fetch::fetch_urls(
                                    remote,
                                    &ctx,
                                    aisix_gateway::media_fetch::Encoding::Base64,
                                )
                                .await
                                .map_err(ProxyError::Bridge)?;
                                request_timeout = media.charge(&ctx).non_streaming_deadline;
                                fetched = Some(media);
                            }
                            images.fetched = fetched.as_ref();
                            convert::to_systemone_request(&upstream_model, &request, &images)
                                .map_err(ProxyError::InvalidRequest)
                        }
                        Format::Decisions => convert::to_decisions_request(
                            &upstream_model,
                            &request,
                            state.request_body_limit_bytes,
                            raw.len(),
                        ),
                    }?;
                    asked = Some(request.questions_only());
                    Bytes::from(serde_json::to_vec(&doc).map_err(|e| {
                        ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
                            "serialize request body: {e}"
                        )))
                    })?)
                };
                let outbound = apply_body_overrides(pk, outbound)?;

                let http = crate::http_client::client_for(pk.upstream_connection().as_ref());
                let tracker = &state.runtime_status;
                let model_id: &str = &target.id;
                let cooldown_cfg = model.cooldown.as_ref();
                let mut req = url.post_on(&http).headers(headers).body(outbound);
                if let Some(d) = request_timeout {
                    req = req.timeout(d.saturating_sub(token_wait));
                }
                let send_started = Instant::now();
                let upstream_resp = req.send().await.map_err(|e| {
                    ProxyError::Bridge(crate::cooldown::note_failure(
                        tracker,
                        model_id,
                        cooldown_cfg,
                        crate::dispatch::reqwest_error_to_bridge(&e, send_started),
                    ))
                })?;
                let upstream_resp = aisix_gateway::tap_upstream_response(upstream_resp);
                let status = upstream_resp.status();
                if !status.is_success() {
                    return Err(ProxyError::Bridge(crate::cooldown::note_failure(
                        tracker,
                        model_id,
                        cooldown_cfg,
                        aisix_gateway::upstream_status_parsed_from_response(
                            upstream_resp,
                            aisix_gateway::UpstreamWire::OpenAI,
                            decision_error_view,
                        )
                        .await,
                    )));
                }
                let body_bytes =
                    aisix_gateway::upstream_body(upstream_resp)
                        .await
                        .map_err(|e| {
                            ProxyError::Bridge(crate::cooldown::note_failure(
                                tracker,
                                model_id,
                                cooldown_cfg,
                                aisix_gateway::upstream_body_read_error(&e, send_started),
                            ))
                        })?;
                // A converted answer is read here, inside the attempt, so a 200
                // that is not JSON, or whose answers lack a field their type
                // requires, counts against the target like any other upstream
                // fault instead of after it was marked healthy.
                let answers = match asked {
                    Some(request) => {
                        let read = serde_json::from_slice::<Value>(&body_bytes)
                            .map_err(|_| {
                                "the decision upstream answered with a body that is not JSON"
                                    .to_string()
                            })
                            .and_then(|v| match upstream.format() {
                                Format::SystemOne => convert::answers_from_systemone(
                                    &v,
                                    &request,
                                    upstream == Upstream::OpenRouter,
                                ),
                                Format::Decisions => convert::answers_from_decisions(&v, &request),
                            });
                        let answers = read.map_err(|msg| {
                            ProxyError::Bridge(crate::cooldown::note_failure(
                                tracker,
                                model_id,
                                cooldown_cfg,
                                aisix_gateway::BridgeError::UpstreamDecodeWithPublicMessage(msg),
                            ))
                        })?;
                        Some((request, answers))
                    }
                    None => None,
                };
                Ok((
                    body_bytes,
                    answers,
                    upstream,
                    pk.provider.clone(),
                    pk_entry.id.to_string(),
                    upstream_model,
                ))
            }
        },
    )
    .await;
    let captured_prompt = content_cap.map(|_| String::from_utf8_lossy(raw).into_owned());
    let crate::routing::Dispatched {
        value: (body_bytes, answers, upstream, provider, pk_id, upstream_model),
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
    let mut reservation = reservation;
    if let Some(member) = member_reservation {
        reservation.merge(member);
    }
    state.health.record_success(&target.model.display_name);
    state.runtime_status.mark_healthy(&target.id);

    let parsed = serde_json::from_slice::<Value>(&body_bytes);
    let (usage, reported_model, provider_request_id) = match &parsed {
        Ok(v) => (
            match upstream.format() {
                Format::SystemOne => convert::systemone_usage(v),
                Format::Decisions => convert::decisions_usage(v),
            },
            v.get("model")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            crate::usage_attr::provider_response_id(v),
        ),
        Err(e) => {
            tracing::warn!(
                request_id = %request_id,
                model = %model_name,
                error = %e,
                "decision upstream body parse failed; no usage counts to attribute"
            );
            (None, String::new(), String::new())
        }
    };
    let usage = usage.unwrap_or_default();
    reservation
        .commit_tokens(aisix_ratelimit::TokenCharge::reported(
            u64::from(usage.input) + u64::from(usage.output),
        ))
        .await;

    let client_body = match answers {
        Some((request, answers)) => {
            let doc = match endpoint.format {
                Format::Decisions => {
                    convert::to_decisions_response(&model_name, &request, &answers, &usage)
                }
                Format::SystemOne => {
                    convert::to_systemone_response(&model_name, &request, &answers, &usage)
                }
            };
            Bytes::from(serde_json::to_vec(&doc).unwrap_or_default())
        }
        None => crate::model_echo::restamp_json_bytes(
            &body_bytes,
            &model_name,
            crate::model_echo::top_level_model,
        )
        .map(Bytes::from)
        .unwrap_or(body_bytes),
    };

    let captured_content = match (&captured_prompt, content_cap) {
        (Some(prompt), Some(cap)) => Some(CapturedContent::new(
            prompt,
            &String::from_utf8_lossy(&client_body),
            cap as usize,
        )),
        _ => None,
    };

    let mut resp = Response::new(axum::body::Body::from(client_body));
    resp.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp.headers_mut().insert(
        axum::http::header::HeaderName::from_static("x-aisix-request-id"),
        HeaderValue::from_str(request_id).unwrap_or_else(|_| HeaderValue::from_static("")),
    );

    Ok(Success {
        response: resp,
        provider,
        model_id: target.id.clone(),
        provider_key_id: pk_id,
        upstream_model,
        reported_model,
        provider_request_id,
        usage,
        captured_content,
    })
}

/// The caller's request in the intermediate shape, for a target whose
/// upstream speaks the other format.
fn parse_request(format: Format, raw: &[u8]) -> Result<convert::Request, String> {
    let doc: Json =
        serde_json::from_slice(raw).map_err(|_| "invalid JSON request body".to_string())?;
    match format {
        Format::SystemOne => convert::parse_systemone_request(&doc),
        Format::Decisions => convert::parse_decisions_request(&doc),
    }
}

/// Client headers a System One upstream receives without an allowlist:
/// TypeSafe's opt-in switches for experimental input.
const DANGER_ZONE_PREFIX: &str = "typesafe-danger-zone-";

/// The context an image download for this attempt runs under: the
/// attempt's own deadline, and the inbound body it shares the request's
/// size limit with.
fn fetch_context(
    request_id: &str,
    model: &aisix_core::Model,
    pk: &aisix_core::ProviderKey,
    inbound_body_bytes: usize,
    deadline: Option<Duration>,
) -> aisix_gateway::BridgeContext {
    let mut ctx = aisix_gateway::BridgeContext::new(
        request_id,
        std::sync::Arc::new(model.clone()),
        std::sync::Arc::new(pk.clone()),
    );
    ctx.non_streaming_deadline = deadline;
    ctx.inbound_body_bytes = inbound_body_bytes;
    ctx
}

/// Apply the Provider Key's `request.*` body overrides, as every other
/// directly-built upstream request does. A no-op without overrides, so the
/// verbatim body is only re-serialised when an operator asked for a change.
pub(crate) fn apply_body_overrides(
    pk: &aisix_core::ProviderKey,
    outbound: Bytes,
) -> Result<Bytes, ProxyError> {
    let Some(r) = pk.request.as_ref() else {
        return Ok(outbound);
    };
    if !r.rewrites_body() {
        return Ok(outbound);
    }
    let mut body: Value = serde_json::from_slice(&outbound).map_err(|e| {
        ProxyError::Bridge(aisix_gateway::BridgeError::Config(format!(
            "re-read request body: {e}"
        )))
    })?;
    aisix_provider_openai::overrides::apply_request_body_overrides(&mut body, r);
    crate::util::outbound_json(&body)
}

/// Endpoint a `typesafe` Provider Key reaches when it sets no `api_base`.
const TYPESAFE_DEFAULT_API_BASE: &str = crate::semantic::TYPESAFE_DEFAULT_API_BASE;

/// The System One endpoint a `typesafe` Provider Key reaches. Shared with
/// the semantic router's classifier, so a classifier call and a direct
/// `POST /v1/systemone` on the same key go to the same URL.
pub(crate) fn typesafe_systemone_url(pk: &aisix_core::ProviderKey) -> String {
    let base = pk
        .api_base
        .as_deref()
        .map(str::trim)
        .filter(|b| !b.is_empty())
        .unwrap_or(TYPESAFE_DEFAULT_API_BASE)
        .trim_end_matches('/');
    let base = base.strip_suffix("/systemone").unwrap_or(base);
    format!("{}/v1/systemone", base.strip_suffix("/v1").unwrap_or(base))
}

fn upstream_url(upstream: Upstream, pk: &aisix_core::ProviderKey) -> Result<String, ProxyError> {
    let configured = pk
        .api_base
        .as_deref()
        .map(str::trim)
        .filter(|b| !b.is_empty());
    Ok(match upstream {
        Upstream::TypeSafe => typesafe_systemone_url(pk),
        Upstream::Foundry => {
            let base = configured.ok_or_else(|| crate::dispatch::missing_api_base(pk))?;
            format!("{}/providers/microsoft/v1/systemone", foundry_root(base))
        }
        Upstream::OpenRouter => {
            crate::dispatch::build_openai_url(&crate::dispatch::resolve_base_url(pk)?, "/systemone")
        }
        Upstream::OpenAi => {
            crate::dispatch::build_openai_url(&crate::dispatch::resolve_base_url(pk)?, "/decisions")
        }
    })
}

/// The Foundry resource root an Azure key's `api_base` names. Operators
/// paste whichever endpoint the portal showed them — the project endpoint,
/// the OpenAI-compatible one, or the models one — and all of them sit under
/// the same root.
fn foundry_root(api_base: &str) -> &str {
    let mut base = api_base.trim_end_matches('/');
    if let Some(i) = base.rfind("/api/projects/") {
        if !base[i + "/api/projects/".len()..].contains('/') {
            base = base[..i].trim_end_matches('/');
        }
    }
    for suffix in ["/openai/v1", "/openai", "/models", "/v1"] {
        if let Some(rest) = base.strip_suffix(suffix) {
            return rest.trim_end_matches('/');
        }
    }
    base
}

/// The OpenAI envelope of a decision upstream's error body, as OpenAI, Foundry
/// and OpenRouter send it, except that OpenRouter's validation failures put a
/// JSON-encoded list of issues in `error.message`. TypeSafe's `{detail: string}`
/// and `{detail: {error_type, message}}` are not an envelope, and the shared
/// reader takes their text.
fn decision_error_view(body: &[u8]) -> Option<aisix_gateway::UpstreamErrorView> {
    let mut view = aisix_provider_openai::parse_openai_error_envelope(body)?;
    view.message = view
        .message
        .map(|message| readable_issue_list(&message).unwrap_or(message));
    Some(view)
}

/// `path.to.field: message; …` for a message that is itself a JSON list of
/// validation issues.
fn readable_issue_list(message: &str) -> Option<String> {
    let issues: Vec<Value> = serde_json::from_str(message).ok()?;
    let lines: Vec<String> = issues
        .iter()
        .filter_map(|issue| {
            let text = issue.get("message")?.as_str()?;
            let path: Vec<String> = issue
                .get("path")
                .and_then(Value::as_array)
                .map(|p| {
                    p.iter()
                        .map(|seg| seg.as_str().map_or_else(|| seg.to_string(), str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            Some(if path.is_empty() {
                text.to_string()
            } else {
                format!("{}: {text}", path.join("."))
            })
        })
        .collect();
    (!lines.is_empty()).then(|| lines.join("; "))
}

#[allow(clippy::too_many_arguments)]
fn emit_usage_event(
    endpoint: &Endpoint,
    state: &ProxyState,
    snap: &aisix_core::AisixSnapshot,
    pk: &crate::usage_attr::ResolvedPk<'_>,
    request_id: &str,
    requested_model: &str,
    api_key_id: &str,
    status_code: u16,
    elapsed: Duration,
    success: &Success,
    client: &ClientContext,
    winner: Option<&crate::attempt::AttemptRecord>,
) {
    let usage = &success.usage;
    let elapsed_ms = crate::attempt::measured_ms(elapsed);
    let mut event = UsageEvent {
        // NO-GUARDRAIL-CHAIN: guardrails do not apply to the decision
        // endpoints, so no chain is ever resolved for this request.
        request_id: request_id.to_string(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        model_id: success.model_id.clone(),
        api_key_id: api_key_id.to_string(),
        requested_model: requested_model.to_string(),
        prompt_tokens: usage.input,
        completion_tokens: usage.output,
        cached_prompt_tokens: usage.cached,
        cache_write_tokens: usage.cache_write,
        cache_creation_ttl: usage.cache_write_ttl,
        modality_tokens: usage.modality,
        reasoning_tokens: usage.reasoning,
        total_tokens: usage.upstream_total,
        upstream_latency_ms: elapsed_ms,
        downstream_latency_ms: elapsed_ms,
        status_code,
        provider_request_id: success.provider_request_id.clone(),
        provider_model_version: success.reported_model.clone(),
        inbound_protocol: "openai".to_string(),
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        request_headers: client.request_headers.clone(),
        ..Default::default()
    };
    crate::usage_attr::apply_pk_telemetry(&mut event, pk);
    crate::usage_attr::apply_winning_attempt(&mut event, winner);
    crate::usage_attr::apply_caller_identity(&mut event, client.jwt.as_ref(), &client.caller);
    let usage_model =
        crate::usage_attr::usage_event_model_label(snap, &event.requested_model).into_owned();
    crate::usage_attr::emit_usage(
        state,
        snap,
        endpoint.surface,
        event,
        crate::usage_attr::usage_attribution(&usage_model, pk),
        success.captured_content.as_ref(),
        client.trace.as_ref(),
        /* terminal */ true,
        /* dispatched */ true,
    );
    let owned_caller = crate::request_metrics::Caller::from_api_key_id(snap, api_key_id);
    crate::request_metrics::record_usage(
        state,
        endpoint.path,
        owned_caller.as_caller(),
        crate::request_metrics::Upstream {
            provider: &success.provider,
            model: requested_model,
            upstream_model: &success.upstream_model,
            pk: pk.labels(),
            ..Default::default()
        },
        crate::request_metrics::Tokens {
            input: usage.input,
            output: usage.output,
            total: usage.input.saturating_add(usage.output),
            cached: usage.cached,
            cache_read: 0,
            cache_creation: 0,
            client_type: client.client_type(),
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_access_log(
    endpoint: &Endpoint,
    model: &str,
    provider: &str,
    api_key_id: &str,
    status: u16,
    elapsed: Duration,
    request_id: &str,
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
        path: endpoint.path,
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
    use super::*;

    #[test]
    fn foundry_root_strips_every_documented_endpoint_form() {
        for base in [
            "https://acme.services.ai.azure.com",
            "https://acme.services.ai.azure.com/",
            "https://acme.services.ai.azure.com/api/projects/proj-1",
            "https://acme.services.ai.azure.com/openai/v1/",
            "https://acme.services.ai.azure.com/openai",
            "https://acme.services.ai.azure.com/models",
            "https://acme.services.ai.azure.com/v1",
        ] {
            assert_eq!(
                foundry_root(base),
                "https://acme.services.ai.azure.com",
                "{base}"
            );
        }
    }

    #[test]
    fn typesafe_url_tolerates_a_pasted_endpoint() {
        for base in [
            None,
            Some("https://api.typesafe.ai/"),
            Some("https://api.typesafe.ai/v1"),
            Some("https://api.typesafe.ai/v1/systemone"),
        ] {
            let pk: aisix_core::ProviderKey = serde_json::from_value(serde_json::json!({
                "display_name": "ts", "api_key": "k", "provider": "typesafe", "api_base": base,
            }))
            .unwrap();
            assert_eq!(
                upstream_url(Upstream::TypeSafe, &pk).unwrap(),
                "https://api.typesafe.ai/v1/systemone",
                "{base:?}"
            );
        }
    }

    #[test]
    fn a_decision_upstreams_issue_list_is_made_readable() {
        let message = |body: &[u8]| decision_error_view(body).and_then(|v| v.message);
        assert_eq!(
            message(
                br#"{"error":{"message":"Missing required parameter","type":"invalid_request_error"}}"#
            )
            .as_deref(),
            Some("Missing required parameter")
        );
        let openrouter = serde_json::json!({"error": {"code": 400, "message":
            "[{\"code\":\"invalid_union\",\"path\":[\"questions\",\"is_bug\",\"instructions\"],\"message\":\"Invalid input\"}]"}});
        assert_eq!(
            message(openrouter.to_string().as_bytes()).as_deref(),
            Some("questions.is_bug.instructions: Invalid input")
        );
    }

    /// A Foundry key whose secret is the Entra ID client-credentials shape
    /// authenticates with a minted bearer token instead of `api-key`, the
    /// same way the Azure bridge does.
    #[tokio::test]
    async fn foundry_entra_id_secret_sends_a_minted_bearer_token() {
        use aisix_core::resource::ResourceEntry;
        use tower::ServiceExt;
        use wiremock::matchers::{body_string_contains, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/tenant-1/oauth2/v2.0/token"))
            .and(body_string_contains("client_id=app-1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                serde_json::json!({"access_token": "entra-token", "expires_in": 3600}),
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/providers/microsoft/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "jev-1.13.0",
                "answers": {"ok": {"type": "noul", "noul": 0.9}},
                "usage": {"input_tokens": 3, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let secret = serde_json::json!({
            "tenant_id": "tenant-1",
            "client_id": "app-1",
            "client_secret": "s3cret",
            "authority_host": server.uri(),
        })
        .to_string();
        let snap = aisix_core::AisixSnapshot::new();
        let pk: aisix_core::ProviderKey = serde_json::from_value(serde_json::json!({
            "display_name": "foundry",
            "api_key": secret,
            "api_base": format!("{}/api/projects/p1", server.uri()),
            "provider": "azure",
            "adapter": "azure-openai",
        }))
        .unwrap();
        snap.provider_keys.insert(ResourceEntry::new("pk-1", pk, 1));
        let model: aisix_core::Model = serde_json::from_value(serde_json::json!({
            "display_name": "judge",
            "provider": "azure",
            "model_name": "jev-deployment",
            "provider_key_id": "pk-1",
        }))
        .unwrap();
        snap.models.insert(ResourceEntry::new("m-1", model, 1));
        let key: aisix_core::ApiKey = serde_json::from_value(serde_json::json!({
            // SHA-256 of `sk-caller`.
            "key_hash": "8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891",
            "allowed_models": ["*"],
        }))
        .unwrap();
        snap.apikeys.insert(ResourceEntry::new("k-1", key, 1));
        let app = crate::build_router(
            crate::ProxyState::new(
                aisix_core::snapshot::SnapshotHandle::new(snap),
                std::sync::Arc::new(aisix_gateway::Hub::new()),
                &aisix_core::ProxyConfig {
                    addr: "127.0.0.1:0".into(),
                    request_body_limit_bytes: 1_048_576,
                    real_ip: Default::default(),
                    request_id: Default::default(),
                    url_rewrites: Vec::new(),
                    expose_debug_headers: false,
                    tls: None,
                    listeners: Vec::new(),
                    workers: None,
                },
            )
            .without_cache(),
        );
        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("authorization", "Bearer sk-caller")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        r#"{"model":"judge","state":"x","questions":{"ok":{"type":"noul","instructions":"OK?"}}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);

        let calls = server.received_requests().await.unwrap();
        let call = calls
            .iter()
            .find(|r| r.url.path() == "/providers/microsoft/v1/systemone")
            .expect("the Foundry endpoint was called");
        assert_eq!(
            call.headers.get("authorization").unwrap(),
            "Bearer entra-token"
        );
        assert!(call.headers.get("api-key").is_none());
        let sent: Value = serde_json::from_slice(&call.body).unwrap();
        assert_eq!(sent["model"], "jev-deployment");
    }
}
