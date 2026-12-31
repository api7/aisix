//! First-class OpenAI-compatible **Files / Batches / Fine-tuning** surface
//! (#720, AISIX-Cloud#873 §⑤).
//!
//! Before this module the only way to reach these provider APIs was the
//! opaque `/passthrough/:provider/*` tunnel — no unified id routing, no
//! token/cost attribution. These handlers expose the standard OpenAI
//! routes and solve the one problem the raw tunnel can't: **routing a
//! request whose body carries no `model`** (a batch create references a
//! previously-uploaded file id; the models are inside the JSONL lines).
//!
//! ## Routing (LiteLLM-baseline mechanism)
//!
//! Following LiteLLM's file-id encoding scheme
//! (`litellm/proxy/openai_files_endpoints/common_utils.py`), a file
//! uploaded through the gateway names its routing Model once (multipart
//! `model` field, `?model=` query, or `x-aisix-model` header); the file id
//! returned to the caller is re-encoded to embed that Model. Every later
//! call that references the id (batch create, file retrieve/delete/content,
//! fine-tuning `training_file`) decodes the id and routes automatically —
//! no per-call provider hint needed. Precedence per call, matching
//! LiteLLM's scenario order: **id-embedded model → explicit
//! body/query/header model → first accessible OpenAI-compatible model**.
//!
//! Ids minted by the gateway are signed and name the API key that created
//! the object (`job_ids`): only that key, or another key of its team, can
//! use one. A raw provider id is not accepted on any id-addressed call;
//! upstream objects the gateway did not mint stay reachable only through
//! the raw passthrough. Lists are scoped to the caller the same way (a
//! batch or fine-tuning job carries its signed owner in `metadata`), and
//! `GET /v1/files` is refused because a file carries nothing to scope by.
//!
//! ## Provider coverage
//!
//! v1 targets adapter `openai` (any OpenAI-compatible `api_base`,
//! including DeepSeek/xAI-style vendors) and `azure-openai`
//! (resource-scoped `/openai/*` routes + `api-key` header). Vertex
//! (GCS-staged) / Bedrock (S3-staged) / Anthropic native
//! `/v1/messages/batches` are different wire+storage flows — tracked
//! separately, rejected here with a clear 400.
//!
//! ## Usage / cost attribution
//!
//! Management calls emit zero-token UsageEvents (parity with
//! `/passthrough`, #699). When a **batch retrieve or list** first observes
//! a finished batch (completed, or failed, expired or cancelled with some
//! lines run), the gateway downloads the output JSONL once
//! (per-process dedup + a deterministic UUIDv5 `request_id` derived
//! from the batch identity — the telemetry contract requires a UUID),
//! aggregates per-line `usage`, and
//! emits real token counts grouped by the provider-billed model —
//! LiteLLM's `_handle_completed_batch` equivalent
//! (`litellm/batches/batch_utils.py`). The rows are attributed to the API
//! key that created the batch, read from its signed id or owner token,
//! whoever observed the completion.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aisix_core::models::model::Adapter;
use aisix_core::resource::ResourceEntry;
use aisix_core::{Model, ProviderKey};
use aisix_obs::{AccessLog, UsageEvent};
use axum::body::Body;
use axum::extract::{Multipart, Query, RawQuery, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use serde_json::Value;

use crate::auth::AuthenticatedKey;
use crate::client_ip::ClientContext;
use crate::error::ProxyError;
use crate::form_body::FormBody;
use crate::job_ids::{IdSigner, JobModel, Owner, OWNER_METADATA_KEY};
use crate::reject::AisixPath;
use crate::state::ProxyState;

/// Azure OpenAI data-plane API version used for the resource-scoped
/// jobs routes (`/openai/files`, `/openai/batches`,
/// `/openai/fine_tuning/jobs`) when the Provider Key sets no
/// `api_version`; callers can override per request via an explicit
/// `api-version` query parameter. On the v1 route none is sent, a
/// caller's own included.
const AZURE_JOBS_API_VERSION: &str = "2024-10-21";

/// Timeout for the background output-file download of the batch cost
/// attribution task. Deliberately generous — a batch's output file can be
/// large, and the task runs detached from any caller.
const BATCH_ATTRIBUTION_TIMEOUT: Duration = Duration::from_secs(120);

// ─────────────────────────── id codec ───────────────────────────

/// Charset guard for ids interpolated into upstream URL paths. A decoded
/// (attacker-suppliable) id must never smuggle path separators or query
/// metacharacters into the upstream URL. `pub(crate)`: the videos
/// surface applies the same guard to decoded upstream task ids.
pub(crate) fn require_safe_upstream_id(raw: &str) -> Result<(), ProxyError> {
    let ok = !raw.is_empty()
        && raw.len() <= 256
        // `.` / `..` are valid under the charset but are path-segment
        // aliases some upstream routers normalise — never forward them.
        && raw != "."
        && raw != ".."
        && raw
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':'));
    if ok {
        Ok(())
    } else {
        Err(ProxyError::InvalidRequest(format!(
            "malformed resource id {raw:?}"
        )))
    }
}

// ──────────────────────── target resolution ────────────────────────

/// The Model + ProviderKey a jobs request routes through.
pub(crate) struct JobTarget {
    pub model_entry: Arc<ResourceEntry<Model>>,
    /// The name the request addressed the Model by: the one it sent, or the
    /// one recorded in the id it sent. A wildcard row serves many.
    requested: String,
    pub pk_entry: Arc<ResourceEntry<ProviderKey>>,
    pub secret: String,
    pub adapter: Adapter,
    /// The ProviderKey's rendered `default_headers`, resolved once when the
    /// target is resolved so every round-trip on this surface (upload,
    /// poll, download) sends the same set (AISIX-Cloud#1112).
    pub extra_headers: Vec<(axum::http::HeaderName, axum::http::HeaderValue)>,
    /// The client headers this ProviderKey's `forward_client_headers`
    /// admits, resolved from the same inbound request and reused on the
    /// same round-trips (AISIX-Cloud#1167). Kept beside `extra_headers`
    /// because it OVERWRITES its slots while `extra_headers` merges with
    /// skip-if-present — a forwarded credential is meant to displace the
    /// gateway's own.
    forwarded_client: aisix_gateway::ForwardedClientHeaders,
}

impl JobTarget {
    fn display_name(&self) -> &str {
        &self.model_entry.value.display_name
    }
    /// What an object created through this target records.
    fn job_model(&self) -> JobModel {
        JobModel {
            name: self.requested.clone(),
            id: Some(self.model_entry.id.clone()),
        }
    }
    fn provider_label(&self) -> &str {
        self.model_entry.value.provider.as_deref().unwrap_or("")
    }

    fn configured_credential(&self) -> Option<&ResourceEntry<ProviderKey>> {
        (!self.forwarded_client.brings_credential()).then_some(self.pk_entry.as_ref())
    }
}

fn supported_adapter(pk: &ProviderKey) -> Option<Adapter> {
    match crate::dispatch::openai_relay_adapter(pk) {
        Some(Adapter::Openai) => Some(Adapter::Openai),
        Some(Adapter::AzureOpenai) => Some(Adapter::AzureOpenai),
        _ => None,
    }
}

/// Explicit routing hint from `?model=` / `x-aisix-model` header.
fn explicit_model(params: &HashMap<String, String>, headers: &HeaderMap) -> Option<String> {
    if let Some(m) = params.get("model").filter(|m| !m.trim().is_empty()) {
        return Some(m.trim().to_string());
    }
    headers
        .get("x-aisix-model")
        // A Model name is UTF-8; a header that is not names no Model, which
        // is not the same as naming none.
        .map(|v| String::from_utf8_lossy(v.as_bytes()).trim().to_string())
        .filter(|m| !m.is_empty())
}

/// Resolve the routing target for a jobs request.
///
/// `wanted = None` falls back to the first non-routing Model the key can
/// access from its address whose ProviderKey uses a supported adapter (LiteLLM's
/// `custom_llm_provider="openai"` default). Deterministic operation
/// should pass an explicit model — documented in the proxy docs.
pub(crate) fn resolve_target(
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    wanted: Option<&str>,
    client_ctx: &ClientContext,
) -> Result<JobTarget, ProxyError> {
    let (model_entry, requested) = match wanted {
        Some(name) => {
            let entry = crate::model_resolve::resolve_model(snapshot, name)
                .ok_or_else(|| ProxyError::ModelNotFound(name.to_string()))?;
            check_addressed_model(snapshot, auth, name, &entry.value)?;
            (entry, name.to_string())
        }
        None => {
            let usable: Vec<_> = snapshot
                .models
                .entries()
                .into_iter()
                .filter(|e| {
                    let m = &e.value;
                    !m.is_routing()
                        && !m.is_ensemble()
                        && !m.is_semantic()
                        && !m.display_name.contains('*')
                        && auth.key().can_access(snapshot, &m.display_name)
                        && m.provider_key_id
                            .as_deref()
                            .and_then(|id| snapshot.provider_keys.get_by_id(id))
                            .is_some_and(|pk| supported_adapter(&pk.value).is_some())
                })
                .collect();
            usable
                .iter()
                .find(|e| e.value.ip_allowed(&client_ctx.source_ip))
                // Refused by its address, not told there is no such Model.
                .or(usable.first())
                .cloned()
            .map(|entry| {
                let name = entry.value.display_name.clone();
                (entry, name)
            })
            .ok_or_else(|| {
                ProxyError::InvalidRequest(
                    "no model specified and no accessible OpenAI-compatible model found; \
                     pass `model` (query/header/form field) to select the routing model"
                        .into(),
                )
            })?
        }
    };
    crate::attribution::note_requested_model(&model_entry.value.display_name, &model_entry.id);

    target_through(snapshot, model_entry, requested, client_ctx)
}

/// The target of a request that names an object by id: the Model the object
/// was created through, whatever it is called by now.
fn resolve_recorded_target(
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    recorded: &JobModel,
    client_ctx: &ClientContext,
) -> Result<JobTarget, ProxyError> {
    let (entry, name) =
        crate::model_resolve::find_recorded_model(snapshot, recorded.id.as_deref(), &recorded.name)
            .ok_or_else(|| ProxyError::ModelNotFound(recorded.name.clone()))?;
    crate::model_resolve::note_addressed_model(&name, &entry);
    check_addressed_model(snapshot, auth, &name, &entry.value)?;
    target_through(snapshot, entry, name, client_ctx)
}

fn check_addressed_model(
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    name: &str,
    model: &Model,
) -> Result<(), ProxyError> {
    if !auth.key().can_access(snapshot, name) {
        return Err(ProxyError::ModelForbidden(name.to_string()));
    }
    if model.is_routing() || model.is_ensemble() || model.is_semantic() {
        return Err(ProxyError::InvalidRequest(format!(
            "model {name:?} is a virtual router; files/batches/fine-tuning \
             requests must route to a direct model"
        )));
    }
    Ok(())
}

fn target_through(
    snapshot: &aisix_core::AisixSnapshot,
    model_entry: Arc<ResourceEntry<Model>>,
    requested: String,
    client_ctx: &ClientContext,
) -> Result<JobTarget, ProxyError> {
    let model = &model_entry.value;
    crate::dispatch::check_ip_access(model, &client_ctx.source_ip)?;

    let pk_entry = crate::dispatch::resolve_provider_key(snapshot, model)?;
    let adapter = supported_adapter(&pk_entry.value).ok_or_else(|| {
        ProxyError::InvalidRequest(format!(
            "model {:?} uses provider {:?} which is not supported on the \
             files/batches/fine-tuning surface yet (supported: OpenAI-compatible, \
             Azure OpenAI)",
            model.display_name, pk_entry.value.provider
        ))
    })?;
    let secret = crate::dispatch::require_api_key(&pk_entry.value, model)?.to_string();

    let header_ctx = crate::dispatch::upstream_header_ctx(
        &pk_entry.value,
        &pk_entry.id,
        model,
        &model_entry.id,
        client_ctx,
    );
    let forwarded_client = aisix_gateway::ForwardedClientHeaders::resolve(&header_ctx);
    let extra_headers = aisix_gateway::resolve_default_headers(&header_ctx);
    Ok(JobTarget {
        model_entry,
        requested,
        pk_entry,
        secret,
        adapter,
        extra_headers,
        forwarded_client,
    })
}

// ──────────────────────── upstream plumbing ────────────────────────

/// Build the upstream URL for a jobs path (`path` starts with `/`,
/// version-independent, e.g. `/files` or `/batches/<id>/cancel`).
///
/// `query` is the pre-filtered client query string to forward (routing
/// hints already removed).
fn upstream_url(target: &JobTarget, path: &str, query: &str) -> Result<String, ProxyError> {
    match target.adapter {
        Adapter::Openai => {
            let base = crate::dispatch::resolve_base_url(&target.pk_entry.value)?;
            let url = crate::dispatch::build_openai_url(&base, path);
            if query.is_empty() {
                Ok(url)
            } else {
                Ok(format!("{url}?{query}"))
            }
        }
        Adapter::AzureOpenai => {
            // Resource-scoped Azure route: {base}/openai{path}?api-version=…
            // (files/batches/fine-tuning are not deployment-scoped).
            let base = aisix_provider_azure_openai::AzureUpstreamRef::api_base_url(
                target.pk_entry.value.api_base.as_deref(),
            )
            .map_err(ProxyError::Bridge)?;
            Ok(azure_jobs_url(
                &base,
                target.pk_entry.value.api_version.as_deref(),
                path,
                query,
            ))
        }
        // resolve_target only admits the two adapters above.
        _ => unreachable!("unsupported adapter reached upstream_url"),
    }
}

/// The Azure jobs URL for `path` and the client's `query`: the dated route
/// `{base}/openai{path}?api-version=…` (the client's version, else the key's
/// `api_version`, else [`AZURE_JOBS_API_VERSION`]), or the v1 route
/// `{base}/openai/v1{path}`, which takes none, the client's included.
fn azure_jobs_url(base: &str, api_version: Option<&str>, path: &str, query: &str) -> String {
    let is_version = |pair: &&str| pair.split('=').next() == Some("api-version");
    let dated = aisix_provider_azure_openai::dated_api_version(api_version, AZURE_JOBS_API_VERSION);
    let (mut url, query) = match dated {
        Some(_) if query.split('&').any(|pair| is_version(&pair)) => {
            (format!("{base}/openai{path}"), query.to_string())
        }
        Some(version) => (
            format!("{base}/openai{path}?api-version={version}"),
            query.to_string(),
        ),
        None => (
            format!("{base}/openai/v1{path}"),
            query
                .split('&')
                .filter(|pair| !is_version(pair))
                .collect::<Vec<_>>()
                .join("&"),
        ),
    };
    if !query.is_empty() {
        url.push(if url.contains('?') { '&' } else { '?' });
        url.push_str(&query);
    }
    url
}

/// The client's `api-version` pair of `raw_query`, for a call that forwards
/// nothing else of it. Only Azure takes one.
fn api_version_query(adapter: Adapter, raw_query: Option<&str>) -> &str {
    if adapter != Adapter::AzureOpenai {
        return "";
    }
    raw_query
        .unwrap_or("")
        .split('&')
        .find(|pair| {
            pair.strip_prefix("api-version=")
                .is_some_and(|v| !v.is_empty())
        })
        .unwrap_or("")
}

/// Client query pairs forwarded upstream — routing hints are gateway-only.
fn forwardable_query(raw_query: Option<&str>) -> String {
    raw_query
        .unwrap_or("")
        .split('&')
        .filter(|pair| {
            let key = pair.split('=').next().unwrap_or("");
            !pair.is_empty() && key != "model" && key != "provider"
        })
        .collect::<Vec<_>>()
        .join("&")
}

enum UpstreamBody {
    Empty,
    Json(Bytes),
    Multipart(FormBody),
}

/// How the wait for an upstream is bounded.
enum ReadBudget {
    /// The Model's request timeout, over the whole exchange.
    Whole,
    /// Its stream timeout, over the wait for the head and for each chunk: a
    /// file takes as long as it takes.
    PerChunk,
}

fn stream_budget(state: &ProxyState, target: &JobTarget) -> Option<Duration> {
    crate::routing::effective_timeouts(&target.model_entry.value, None, state.default_timeouts)
        .stream
}

/// Record a failed exchange with the target: its deployment status and its
/// cooldown.
fn note_upstream_failure(
    state: &ProxyState,
    target: &JobTarget,
    err: aisix_gateway::BridgeError,
) -> ProxyError {
    crate::attempt::RoutingTelemetry::record_deployment(
        state,
        &target.model_entry.id,
        err.http_status(),
    );
    ProxyError::Bridge(crate::cooldown::note_failure(
        &state.runtime_status,
        &target.model_entry.id,
        target.model_entry.value.cooldown.as_ref(),
        err,
    ))
}

/// One buffered upstream exchange, under the Model's request timeout.
async fn send_upstream(
    state: &ProxyState,
    target: &JobTarget,
    method: Method,
    url: &str,
    body: UpstreamBody,
    request_id: &str,
) -> Result<(StatusCode, HeaderMap, Bytes), ProxyError> {
    let started = Instant::now();
    let resp = open_upstream(
        state,
        target,
        method,
        url,
        body,
        request_id,
        ReadBudget::Whole,
    )
    .await?;
    read_upstream(state, target, resp, None, started).await
}

/// Send one upstream request with per-adapter auth and cooldown accounting
/// on transport failures (parity with `/passthrough`, #701), and return at
/// the response head. The caller reads the body and closes the upstream wait.
async fn open_upstream(
    state: &ProxyState,
    target: &JobTarget,
    method: Method,
    url: &str,
    body: UpstreamBody,
    request_id: &str,
    budget: ReadBudget,
) -> Result<reqwest::Response, ProxyError> {
    let client =
        crate::http_client::client_for(target.pk_entry.value.upstream_connection().as_ref());
    let mut builder = client.request(
        reqwest::Method::from_bytes(method.as_str().as_bytes())
            .map_err(|_| ProxyError::InvalidRequest("unsupported method".into()))?,
        url,
    );

    // Gateway-owned headers, the body's own among them, go into the map
    // first; the operator / client set is merged on top and skips any name
    // already there.
    // `RequestBuilder::header` APPENDS on a repeat name, so building the map
    // is what keeps a colliding operator header from putting two values of
    // e.g. `x-aisix-request-id` on the wire.
    let mut headers = HeaderMap::new();
    let body = match body {
        // The client sends no length for a request without a body, and some
        // upstreams answer these methods 411 without one.
        UpstreamBody::Empty => {
            if matches!(method, Method::POST | Method::PUT | Method::PATCH) {
                headers.insert(header::CONTENT_LENGTH, HeaderValue::from(0));
            }
            None
        }
        UpstreamBody::Json(bytes) => {
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            Some(bytes.into())
        }
        UpstreamBody::Multipart(form) => {
            form.insert_headers(&mut headers);
            Some(form.into_body())
        }
    };
    let deadline = match budget {
        ReadBudget::Whole => {
            crate::routing::effective_timeouts(
                &target.model_entry.value,
                None,
                state.default_timeouts,
            )
            .request
        }
        ReadBudget::PerChunk => stream_budget(state, target),
    };
    let token_started = Instant::now();
    if let Ok(v) = axum::http::HeaderValue::from_str(request_id) {
        headers.insert(axum::http::HeaderName::from_static("x-aisix-request-id"), v);
    }
    insert_account_headers(
        &mut headers,
        target.adapter,
        &target.secret,
        &target.extra_headers,
        &target.forwarded_client,
        deadline,
    )
    .await
    .map_err(ProxyError::Bridge)?;
    let deadline = deadline.map(|d| d.saturating_sub(token_started.elapsed()));

    builder = builder.headers(headers);
    if let Some(body) = body {
        builder = builder.body::<reqwest::Body>(body);
    }

    let head_deadline = match budget {
        ReadBudget::Whole => {
            if let Some(d) = deadline {
                builder = builder.timeout(d);
            }
            None
        }
        ReadBudget::PerChunk => deadline,
    };

    crate::attribution::note_upstream_wait_begin();
    let caller_credential = target.forwarded_client.brings_credential();
    aisix_gateway::response_tap::note_upstream_credential(caller_credential);
    let send_started = Instant::now();
    let sent = async {
        builder
            .send()
            .await
            .map_err(|e| crate::dispatch::reqwest_error_to_bridge(&e, send_started))
    };
    let sent = match head_deadline {
        Some(d) => tokio::time::timeout(d, sent)
            .await
            .unwrap_or_else(|_| Err(timed_out(d))),
        None => sent.await,
    };
    if sent.is_ok() && !caller_credential {
        crate::attribution::note_confirmed_provider_key(&target.pk_entry.id);
    }
    if sent.is_err() {
        crate::attribution::note_upstream_wait_end(false);
    }
    let resp = sent.map_err(|e| note_upstream_failure(state, target, e))?;
    // Jobs' output chain examines error bodies too. Only a completed scan
    // can release one, even if the read or the scan ends early.
    Ok(
        if aisix_gateway::response_tap::upstream_output_is_protected() {
            aisix_gateway::note_upstream_response(resp.headers());
            resp
        } else {
            aisix_gateway::tap_upstream_response(resp)
        },
    )
}

/// Add what identifies the upstream account to `headers`, which already hold
/// the gateway's own: the credential, then the ProviderKey's configured
/// headers.
async fn insert_account_headers(
    headers: &mut HeaderMap,
    adapter: Adapter,
    secret: &str,
    extra: &[(header::HeaderName, HeaderValue)],
    forwarded: &aisix_gateway::ForwardedClientHeaders,
    deadline: Option<Duration>,
) -> Result<(), aisix_gateway::BridgeError> {
    let slot = match adapter {
        // An Entra ID client-credentials secret is exchanged for a bearer
        // token, as on every other Azure route; a resource key goes out as
        // `api-key`.
        Adapter::AzureOpenai => {
            let credential =
                aisix_provider_azure_openai::resolve_credential(secret, deadline).await?;
            let (name, value) = aisix_provider_azure_openai::auth_header(&credential)?;
            headers.insert(name.clone(), value);
            name
        }
        _ => {
            if let Ok(v) = HeaderValue::from_str(&format!("Bearer {secret}")) {
                headers.insert(header::AUTHORIZATION, v);
            }
            header::AUTHORIZATION
        }
    };
    for (name, value) in extra {
        if !headers.contains_key(name) {
            headers.insert(name.clone(), value.clone());
        }
    }
    // Last, and overwriting: an operator who forwards the caller's own
    // credential into the slot the gateway just filled is choosing it over
    // the gateway's, and the upstream must receive exactly one.
    forwarded.apply(headers, slot.as_str());
    Ok(())
}

fn timed_out(after: Duration) -> aisix_gateway::BridgeError {
    aisix_gateway::BridgeError::Timeout {
        elapsed_ms: after.as_millis() as u64,
        cause: String::new(),
    }
}

/// Read an opened exchange to its end, within `deadline` when the request
/// carries no timeout of its own.
async fn read_upstream(
    state: &ProxyState,
    target: &JobTarget,
    resp: reqwest::Response,
    deadline: Option<Duration>,
    started: Instant,
) -> Result<(StatusCode, HeaderMap, Bytes), ProxyError> {
    let status = resp.status();
    let headers = resp.headers().clone();
    let read = async {
        aisix_gateway::upstream_body(resp).await.map_err(|e| {
            if status.is_success() {
                aisix_gateway::upstream_body_read_error(&e, started)
            } else {
                aisix_gateway::BridgeError::upstream_body_unread(status.as_u16(), &e)
            }
        })
    };
    let bytes = match deadline {
        Some(d) => tokio::time::timeout(d, read)
            .await
            .unwrap_or_else(|_| Err(timed_out(d))),
        None => read.await,
    };
    crate::attribution::note_upstream_wait_end(bytes.is_ok());
    if let (false, Ok(body)) = (status.is_success(), &bytes) {
        crate::attribution::note_relayed_error_body(body);
    }
    let bytes = bytes.map_err(|e| note_upstream_failure(state, target, e))?;
    crate::attempt::RoutingTelemetry::record_deployment(
        state,
        &target.model_entry.id,
        status.as_u16(),
    );

    Ok((
        StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
        headers,
        bytes,
    ))
}

/// The text a guardrail reads on a jobs request or response body: the
/// string values of the JSON document in order, one per line, never its
/// keys, syntax or escape sequences. A body that is not one JSON document
/// within the scanner's limits is read as sent.
fn job_body_text(body: &[u8]) -> String {
    use crate::json_splice::PathSeg;
    // The owner token the gateway writes is no text of the caller's or the
    // provider's.
    let owner_token = |path: &[PathSeg]| {
        let key = |seg: &PathSeg, name: &str| matches!(seg, PathSeg::Key(k) if k == name);
        let object = match path {
            [data, PathSeg::Index(_), object @ ..] if key(data, "data") => object,
            object => object,
        };
        matches!(object, [m, k] if key(m, "metadata") && key(k, OWNER_METADATA_KEY))
    };
    crate::json_splice::collect_string_values_where(body, |path| !owner_token(path))
        .unwrap_or_else(|_| String::from_utf8_lossy(body).into_owned())
}

fn remove_owner_token(v: &mut Value) {
    if let Some(Value::Object(metadata)) = v.get_mut("metadata") {
        metadata.shift_remove(OWNER_METADATA_KEY);
    }
}

/// Run the resolved input-guardrail chain over an opaque blob (whole-body
/// text scan — the `/passthrough` precedent from #911 [6]).
#[allow(clippy::too_many_arguments)]
async fn scan_input_blob(
    state: &ProxyState,
    auth: &AuthenticatedKey,
    target: &JobTarget,
    blob: &[u8],
    monitor_hits: &mut Vec<aisix_core::GuardrailMonitorHit>,
    // Accumulated rather than handed back as one handle: the input and
    // output scans resolve their own chain, so a request can produce two
    // audit logs (AISIX-Cloud#1330 / #1024).
    enforced_hits: &mut Vec<aisix_core::GuardrailEnforcedHit>,
    scores: &mut Vec<aisix_core::GuardrailScore>,
    // The request's fail-open bypass tag, accumulated the same way and
    // for the same reason. First one sticks, matching the chain folds.
    bypass: &mut String,
    // The applied set. Both scans resolve the same context, so the first
    // non-empty chain's set is the request's.
    applied: &mut Vec<aisix_core::AppliedGuardrail>,
) -> Result<(), ProxyError> {
    let chain = state.resolve_guardrails(&job_guardrail_context(auth, target));
    if chain.is_empty() {
        return Ok(());
    }
    if applied.is_empty() {
        *applied = chain.applied().to_vec();
    }
    let chat = aisix_gateway::ChatFormat::new(
        target.requested.as_str(),
        vec![aisix_gateway::ChatMessage::user(job_body_text(blob))],
    );
    let (verdict, hits) =
        aisix_guardrails::Guardrail::check_input_unmaskable_observed(&chain, &chat).await;
    monitor_hits.extend(hits);
    // Drained BEFORE the block branch: a `blocked` hit is exactly the one
    // that leaves through `Err`, and the caller's `?` would drop it.
    enforced_hits.extend(chain.enforced_hits());
    scores.extend(chain.scores());
    if bypass.is_empty() {
        if let Some(reason) = chain.bypass_reason() {
            *bypass = reason;
        }
    }
    if let aisix_guardrails::GuardrailVerdict::Block {
        reason,
        guardrail_name,
        unavailable,
    } = verdict
    {
        tracing::warn!(
            guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
            guardrail_hook = "input",
            model = %target.display_name(),
            reason = %reason,
            "guardrail blocked jobs request",
        );
        return Err(crate::error::guardrail_block_error(
            "request",
            guardrail_name.as_deref(),
            unavailable.as_deref(),
        ));
    }
    Ok(())
}

fn job_guardrail_context<'a>(
    auth: &'a AuthenticatedKey,
    target: &'a JobTarget,
) -> aisix_guardrails::RequestContext<'a> {
    aisix_guardrails::RequestContext {
        passthrough_route_id: "",
        model_id: &target.model_entry.id,
        model_tags: Some(&target.model_entry.value.tags),
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    }
}

/// Run the resolved output-guardrail chain over an upstream body, as one
/// synthetic assistant turn. The body is decoded best-effort and relayed
/// as the provider sent it.
#[allow(clippy::too_many_arguments)]
async fn scan_output_blob(
    chain: &aisix_guardrails::GuardrailChain,
    target: &JobTarget,
    response: &(StatusCode, HeaderMap, Bytes),
    monitor_hits: &mut Vec<aisix_core::GuardrailMonitorHit>,
    // Accumulated rather than handed back as one handle: the input and
    // output scans resolve their own chain, so a request can produce two
    // audit logs (AISIX-Cloud#1330 / #1024).
    enforced_hits: &mut Vec<aisix_core::GuardrailEnforcedHit>,
    scores: &mut Vec<aisix_core::GuardrailScore>,
    // The request's fail-open bypass tag, accumulated the same way and
    // for the same reason. First one sticks, matching the chain folds.
    bypass: &mut String,
    // The applied set. Both scans resolve the same context, so the first
    // non-empty chain's set is the request's.
    applied: &mut Vec<aisix_core::AppliedGuardrail>,
) -> Result<(), ProxyError> {
    if chain.is_empty() {
        return Ok(());
    }
    let (status, headers, blob) = response;
    if applied.is_empty() {
        *applied = chain.applied().to_vec();
    }
    let synth = aisix_gateway::ChatResponse {
        provider_fields: Default::default(),
        logprobs: None,
        more_choices: Vec::new(),
        id: String::new(),
        model: target.requested.clone(),
        message: aisix_gateway::ChatMessage::assistant(job_body_text(blob)),
        finish_reason: aisix_gateway::FinishReason::Stop,
        usage: aisix_gateway::UsageStats::default(),
        service_tier: None,
    };
    let (verdict, hits) =
        aisix_guardrails::Guardrail::check_output_unmaskable_observed(chain, &synth).await;
    monitor_hits.extend(hits);
    // See `scan_input_blob`.
    enforced_hits.extend(chain.enforced_hits());
    scores.extend(chain.scores());
    if bypass.is_empty() {
        if let Some(reason) = chain.bypass_reason() {
            *bypass = reason;
        }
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
            model = %target.display_name(),
            reason = %reason,
            "guardrail blocked jobs response",
        );
        return Err(crate::error::guardrail_block_error(
            "response",
            guardrail_name.as_deref(),
            unavailable.as_deref(),
        ));
    }
    if !status.is_success() && aisix_gateway::response_tap::upstream_output_is_protected() {
        aisix_gateway::response_tap::note_checked_http_error_body(headers, blob);
    }
    Ok(())
}

// ─────────────────────── response id rewrite ───────────────────────

/// Top-level id fields the gateway signs on every object it relays, so
/// later calls route automatically and only the object's owner can use
/// them.
const ID_FIELDS: &[&str] = &[
    "id",
    "input_file_id",
    "output_file_id",
    "error_file_id",
    "training_file",
    "validation_file",
];

/// How an object's ids are rewritten: signed for the Model it routes
/// through and the API key that owns it — the object's creator, never the
/// caller that happens to read it.
#[derive(Clone, Copy)]
struct Rewrite<'a> {
    model: &'a JobModel,
    owner: &'a Owner,
    signer: &'a IdSigner,
}

fn rewrite_response_ids(v: &mut Value, rewrite: Rewrite<'_>) {
    // The owner token is the gateway's bookkeeping, not the caller's
    // metadata.
    remove_owner_token(v);
    let Some(obj) = v.as_object_mut() else { return };
    let sign = |s: &mut String| {
        if !s.is_empty() {
            *s = rewrite.signer.sign_id(s, rewrite.model, rewrite.owner);
        }
    };
    for field in ID_FIELDS {
        if let Some(Value::String(s)) = obj.get_mut(*field) {
            sign(s);
        }
    }
    // Fine-tuning: `result_files` is an array of file ids.
    if let Some(Value::Array(files)) = obj.get_mut("result_files") {
        for f in files {
            if let Value::String(s) = f {
                sign(s);
            }
        }
    }
}

/// Whether the provider path stores a batch's or fine-tuning job's
/// `metadata` and returns it on every list entry — what scoping a list to
/// the caller needs. Per the providers' API references: OpenAI-compatible
/// upstreams carry it on both; Azure OpenAI's dated api-versions carry it
/// on batches but define none on fine-tuning jobs, and its v1 route
/// defines it on fine-tuning job creation but not on batch creation.
fn carries_owner_metadata(target: &JobTarget, surface: crate::operation::Surface) -> bool {
    match target.adapter {
        Adapter::AzureOpenai => {
            let dated = aisix_provider_azure_openai::dated_api_version(
                target.pk_entry.value.api_version.as_deref(),
                AZURE_JOBS_API_VERSION,
            )
            .is_some();
            if surface == crate::operation::BATCHES {
                dated
            } else {
                surface == crate::operation::FINE_TUNING && !dated
            }
        }
        _ => true,
    }
}

/// Write the owner token into a create body's `metadata`, replacing any
/// caller-supplied value of the reserved key. A `metadata` that is not an
/// object is left for the provider to refuse.
fn stamp_owner(body: &mut Value, token: String) -> Result<(), ProxyError> {
    let Some(obj) = body.as_object_mut() else {
        return Ok(());
    };
    match obj.get_mut("metadata") {
        Some(Value::Object(metadata)) => {
            // The providers take at most 16 pairs, and one is the gateway's.
            if !metadata.contains_key(OWNER_METADATA_KEY)
                && metadata.len() > MAX_CALLER_METADATA_PAIRS
            {
                return Err(ProxyError::InvalidRequest(format!(
                    "`metadata` may carry at most {MAX_CALLER_METADATA_PAIRS} pairs here: the \
                     gateway reserves one, `{OWNER_METADATA_KEY}`, to record the object's owner"
                )));
            }
            metadata.insert(OWNER_METADATA_KEY.into(), Value::String(token));
        }
        None | Some(Value::Null) => {
            obj.insert(
                "metadata".into(),
                serde_json::json!({ OWNER_METADATA_KEY: token }),
            );
        }
        Some(_) => {}
    }
    Ok(())
}

/// Metadata pairs a caller may send where the gateway writes its owner
/// token: the providers' limit of 16, less the gateway's one.
const MAX_CALLER_METADATA_PAIRS: usize = 15;

// ─────────────────────── telemetry plumbing ───────────────────────

/// A multipart field joins the capture beside any earlier one of its name:
/// every repeat is forwarded, so none may disappear from the export.
fn push_captured(captured: &mut serde_json::Map<String, Value>, key: String, value: String) {
    match captured.get_mut(&key) {
        Some(Value::String(existing)) => {
            existing.push('\n');
            existing.push_str(&value);
        }
        _ => {
            captured.insert(key, Value::String(value));
        }
    }
}

/// Zero-token UsageEvent for one management call (create/list/retrieve/
/// cancel/delete). Same contract as the `/passthrough` event (#699),
/// but with the resolved Model attributed.
#[allow(clippy::too_many_arguments)]
fn emit_job_usage_event(
    state: &ProxyState,
    // The request's snapshot, loaded once by the handler (#941).
    snap: &aisix_core::AisixSnapshot,
    surface: crate::operation::Surface,
    request_id: &str,
    auth: &AuthenticatedKey,
    target: &JobTarget,
    status_code: u16,
    // What cut a relayed body short after its head went out.
    relay_failure: Option<crate::attempt::StreamFailure>,
    // Since the handler had the request's body, and since the request arrived.
    upstream_elapsed: Duration,
    elapsed: Duration,
    client: &ClientContext,
    guardrail_monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    applied_guardrails: Vec<aisix_core::AppliedGuardrail>,
    // What an ENFORCING guardrail actually did to this request
    // (AISIX-Cloud#1330).
    guardrail_enforced_hits: Vec<aisix_core::GuardrailEnforcedHit>,
    guardrail_scores: Vec<aisix_core::GuardrailScore>,
    guardrail_bypassed_reason: String,
) {
    // A refused job call is answered with the upstream's own response, so no
    // error reaches this point.
    let (error_class, error_message) = if let Some(failure) = relay_failure {
        (failure.error_class.to_string(), failure.error_message)
    } else if crate::attempt::relayed_response_failed(status_code) {
        let (class, message) = crate::attempt::relayed_failure(
            status_code,
            &crate::attribution::relayed_error_body().unwrap_or_default(),
        );
        (class.to_string(), message)
    } else {
        Default::default()
    };
    let mut event = UsageEvent {
        request_id: request_id.to_string(),
        occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
        model_id: target.model_entry.id.clone(),
        api_key_id: auth.entry.id.clone(),
        requested_model: target.display_name().to_string(),
        // The jobs surface only routes to a direct model, which is the entry
        // `requested_model` names here, including the auto-selected one.
        requested_model_id: target.model_entry.id.clone(),
        status_code,
        // Single-attempt endpoint: the attempt spans the handler's whole run.
        upstream_latency_ms: crate::attempt::measured_ms(upstream_elapsed),
        downstream_latency_ms: crate::attempt::measured_ms(elapsed),
        inbound_protocol: "openai".to_string(),
        client_source_ip: client.source_ip.clone(),
        client_user_agent: client.user_agent.value.clone(),
        request_headers: client.request_headers.clone(),
        guardrail_monitor_hits,
        applied_guardrails,
        guardrail_enforced_hits,
        guardrail_scores,
        guardrail_bypassed_reason,
        error_class,
        error_message,
        ..Default::default()
    };
    let pk = crate::usage_attr::ResolvedPk::resolve(snap, &target.pk_entry.id);
    crate::usage_attr::apply_pk_telemetry(&mut event, &pk);
    crate::usage_attr::apply_caller_identity(&mut event, auth.jwt.as_ref(), &auth.caller());
    let usage_model =
        crate::usage_attr::usage_event_model_label(snap, &event.requested_model).into_owned();
    crate::usage_attr::emit_usage(
        state,
        snap,
        surface,
        event,
        crate::usage_attr::usage_attribution(&usage_model, &pk),
        None,
        client.trace.as_ref(),
        /* terminal */ true,
        /* dispatched */ true,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_access_log(
    method: &Method,
    path: &str,
    target: Option<&JobTarget>,
    api_key_id: &str,
    status: u16,
    elapsed: Duration,
    request_id: &str,
    error: Option<&ProxyError>,
) {
    let (error_kind, error) = match error {
        Some(e) => {
            let (kind, msg) = crate::attempt::access_log_error(e);
            (Some(kind), Some(msg))
        }
        None => (None, None),
    };
    let log_target = crate::attribution::AccessLogTarget::current();
    crate::attribution::emit_access_log(AccessLog {
        method: method.as_str(),
        path,
        status,
        latency: elapsed,
        duration: elapsed,
        provider: target.map(|t| t.provider_label()).filter(|p| !p.is_empty()),
        model: target.map(|t| t.display_name()),
        upstream_model: log_target.upstream_model(),
        provider_key_id: log_target.provider_key_id(),
        api_key_id: Some(api_key_id),
        prompt_tokens: None,
        completion_tokens: None,
        total_tokens: None,
        request_id,
        // Files / batches / fine-tuning return resource ids the caller keeps
        // using, not a per-call response-object id — same reasoning as the
        // video-job id (AISIX-Cloud#1289).
        provider_request_id: None,
        served_by_model: None,
        routing_attempt_count: None,
        routing_fallback_count: None,
        error_kind,
        error: error.as_deref(),
        mcp: None,
        cache: None,
        request_body_bytes: None,
        response_body_bytes: None,
    });
}

/// Shared success/error tail for every handler: access log, metrics,
/// usage event, response header.
#[allow(clippy::too_many_arguments)]
fn finish(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    surface: crate::operation::Surface,
    method: Method,
    path: String,
    auth: &AuthenticatedKey,
    client: &ClientContext,
    // When the handler had the request's body.
    dispatch_started: Instant,
    request_id: String,
    result: Result<(Response, JobTarget), ProxyError>,
    monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    enforced_hits: Vec<aisix_core::GuardrailEnforcedHit>,
    scores: Vec<aisix_core::GuardrailScore>,
    bypass: String,
    applied: Vec<aisix_core::AppliedGuardrail>,
) -> Response {
    let started = crate::attribution::request_started();
    let elapsed = started.elapsed();
    // `path` carries the real job/file id — bounded route template only.
    let endpoint = crate::normalize_endpoint_label(&path);
    let attributed = crate::attribution::current().unwrap_or_default();
    let last_target = crate::request_metrics::LastTarget::new(snapshot, &attributed);
    match result {
        Ok((mut resp, target)) => {
            let status = resp.status().as_u16();
            if let Ok(hv) = HeaderValue::from_str(&request_id) {
                resp.headers_mut().insert("x-aisix-request-id", hv);
            }
            if let Some(on_end) = resp.extensions_mut().remove::<RelayEnd>() {
                // How the request ended is known when the relay ends, so the
                // log line and the metrics wait for its usage event.
                crate::attribution::defer_access_log(
                    crate::attribution::PendingAccessLog::new(
                        method.as_str(),
                        &path,
                        &request_id,
                        &auth.entry.id,
                        started,
                    )
                    .with_model(target.provider_label(), target.display_name()),
                    crate::request_metrics::PendingRequestMetrics::at_stream_end(
                        state,
                        endpoint,
                        crate::request_metrics::Caller::new(auth),
                        last_target.upstream(target.display_name(), false, false),
                        started,
                    ),
                );
                let (state, auth, client) = (state.clone(), auth.clone(), client.clone());
                let record: OnRelayEnd = Box::new(move |reached_end, failure| {
                    if let Some(cause) = failure.as_ref().and_then(|f| f.cause.as_deref()) {
                        crate::cooldown::note_failure(
                            &state.runtime_status,
                            &target.model_entry.id,
                            target.model_entry.value.cooldown.as_ref(),
                            cause.clone(),
                        );
                    }
                    let ended = crate::attempt::stream_status(reached_end, failure.as_ref());
                    let failure = failure.or_else(|| {
                        (!reached_end).then(|| crate::attempt::StreamFailure {
                            status: ended,
                            error_class: crate::CLIENT_DISCONNECTED_KIND,
                            error_message: crate::cancel::CANCELLED_MID_STREAM.to_string(),
                            cause: None,
                        })
                    });
                    emit_job_usage_event(
                        &state,
                        // A relay can outlive several config generations.
                        &state.snapshot.load(),
                        surface,
                        &request_id,
                        &auth,
                        &target,
                        if ended == 200 { status } else { ended },
                        failure,
                        dispatch_started.elapsed(),
                        started.elapsed(),
                        &client,
                        monitor_hits,
                        applied,
                        enforced_hits,
                        scores,
                        bypass,
                    );
                });
                if let Ok(mut slot) = on_end.0.lock() {
                    *slot = Some(record);
                }
                return resp;
            }
            emit_access_log(
                &method,
                &path,
                Some(&target),
                &auth.entry.id,
                status,
                elapsed,
                &request_id,
                None,
            );
            crate::request_metrics::record(
                state,
                endpoint,
                crate::request_metrics::Caller::new(auth),
                last_target.upstream(target.display_name(), false, false),
                status,
                crate::attempt::relayed_error_source(status),
                elapsed,
            );
            emit_job_usage_event(
                state,
                snapshot,
                surface,
                &request_id,
                auth,
                &target,
                status,
                None,
                dispatch_started.elapsed(),
                elapsed,
                client,
                monitor_hits,
                applied,
                enforced_hits,
                scores,
                bypass,
            );
            resp
        }
        Err(err) => {
            let status = err.status().as_u16();
            crate::usage_attr::note_client_error(snapshot, &err);
            emit_access_log(
                &method,
                &path,
                None,
                &auth.entry.id,
                status,
                elapsed,
                &request_id,
                Some(&err),
            );
            crate::request_metrics::record(
                state,
                endpoint,
                crate::request_metrics::Caller::new(auth),
                last_target.upstream(
                    &crate::request_metrics::LastTarget::requested_model(snapshot, &attributed),
                    false,
                    false,
                ),
                status,
                crate::attempt::error_source(&err),
                elapsed,
            );
            crate::usage_attr::emit_error_usage_event(
                state,
                snapshot,
                surface,
                "openai",
                &request_id,
                "",
                &auth.entry.id,
                status,
                crate::usage_attr::EventError::of(&err),
                err.is_guardrail_block(),
                client,
                applied,
                enforced_hits,
                monitor_hits,
                scores,
                bypass,
            );
            err.into_response()
        }
    }
}

/// JSON response from upstream bytes with the object's id rewrite
/// applied. Non-JSON upstream bodies (error HTML etc.) relay verbatim.
fn json_response(
    status: StatusCode,
    upstream_headers: &HeaderMap,
    bytes: Bytes,
    rewrite: Option<Rewrite<'_>>,
) -> Response {
    let body = match (rewrite, serde_json::from_slice::<Value>(&bytes).ok()) {
        (Some(rewrite), Some(mut v)) => {
            rewrite_response_ids(&mut v, rewrite);
            Bytes::from(serde_json::to_vec(&v).unwrap_or_else(|_| bytes.to_vec()))
        }
        _ => bytes,
    };
    let mut resp = Response::builder()
        .status(status)
        .body(Body::from(body))
        .unwrap();
    let ct = upstream_headers
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| HeaderValue::from_static("application/json"));
    resp.headers_mut().insert(header::CONTENT_TYPE, ct);
    relay_retry_after(&mut resp, upstream_headers);
    resp
}

/// Tell the caller of a rate-limited upstream how long it asked to wait.
fn relay_retry_after(resp: &mut Response, upstream_headers: &HeaderMap) {
    if resp.status() != StatusCode::TOO_MANY_REQUESTS {
        return;
    }
    if let Some(wait) = aisix_gateway::parse_retry_after(upstream_headers) {
        resp.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from(wait.as_secs()));
    }
}

// ──────────────────────────── /v1/files ────────────────────────────

/// One part of an upload, in the order it came.
enum FilePart {
    Text(String, String),
    File {
        name: String,
        content_type: Option<String>,
        bytes: Bytes,
    },
}

pub(crate) async fn create_file(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    RawQuery(query): RawQuery,
    Query(params): Query<HashMap<String, String>>,
    headers: HeaderMap,
    multipart: Result<Multipart, axum::extract::multipart::MultipartRejection>,
) -> Response {
    let started = Instant::now();
    let request_id = client.request_id.clone();

    // Same silent class as the body-extractor rejections #863 collected: a
    // non-multipart content-type answered axum's bare 400 with no access
    // log, metrics, or envelope.
    let mut multipart = match multipart {
        Ok(multipart) => multipart,
        Err(_) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/files",
                &request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::OpenAi,
                ProxyError::InvalidRequest("invalid multipart form data".into()),
            );
        }
    };
    // Loaded below, after the upload is drained — see the note in
    // `audio::multipart_dispatch` (#941 audit M2).
    let mut snapshot = None;

    let result = async {
        // Re-build the outbound multipart form, extracting the gateway-only
        // `model` routing field. Text fields (purpose, expires_after[...])
        // forward verbatim.
        let mut parts: Vec<FilePart> = Vec::new();
        let mut batch_input = false;
        let mut form_model: Option<String> = None;
        let mut saw_file = false;
        // The upload as a failure row reports it: the text fields, with the
        // file represented by its checksum (the audio convention).
        let capture = crate::usage_attr::content_cap(&state.snapshot.load()).is_some();
        let mut captured = serde_json::Map::new();

        while let Some(field) = multipart.next_field().await.map_err(|e| {
            crate::error::proxy_error_from_multipart(
                e,
                state.request_body_limit_bytes,
                "malformed multipart body",
            )
        })? {
            let name = field.name().unwrap_or_default().to_string();
            if name == "model" {
                let v = field.text().await.map_err(|e| {
                    crate::error::proxy_error_from_multipart(
                        e,
                        state.request_body_limit_bytes,
                        "malformed multipart field",
                    )
                })?;
                if !v.trim().is_empty() {
                    form_model = Some(v.trim().to_string());
                }
                continue;
            }
            if name == "file" {
                let file_name = field.file_name().unwrap_or("file").to_string();
                let content_type = field.content_type().map(str::to_string);
                let bytes = field.bytes().await.map_err(|e| {
                    crate::error::proxy_error_from_multipart(
                        e,
                        state.request_body_limit_bytes,
                        "failed to read file field",
                    )
                })?;
                if capture {
                    use sha2::Digest;
                    push_captured(
                        &mut captured,
                        "file_sha256".to_string(),
                        format!("{:x}", sha2::Sha256::digest(&bytes)),
                    );
                }
                parts.push(FilePart::File {
                    name: file_name,
                    content_type,
                    bytes,
                });
                saw_file = true;
                continue;
            }
            let v = field.text().await.map_err(|e| {
                crate::error::proxy_error_from_multipart(
                    e,
                    state.request_body_limit_bytes,
                    "malformed multipart field",
                )
            })?;
            if capture {
                push_captured(&mut captured, name.clone(), v.clone());
            }
            batch_input |= name == "purpose" && v.trim() == "batch";
            parts.push(FilePart::Text(name, v));
        }

        let snapshot = &**snapshot.insert(state.load_dispatch_snapshot());
        crate::usage_attr::note_failure_request(snapshot, || Value::Object(captured).to_string());

        if !saw_file {
            return Err(ProxyError::InvalidRequest(
                "multipart body must include a `file` field".into(),
            ));
        }

        let signer = IdSigner::resolve(&state, snapshot)?;
        let wanted = form_model.or_else(|| explicit_model(&params, &headers));
        let target = resolve_target(snapshot, &auth, wanted.as_deref(), &client)?;

        // The provider knows the Model by its upstream name only.
        let renamed = wanted
            .as_deref()
            .filter(|_| batch_input)
            .zip(target.model_entry.value.model_name.as_deref())
            .filter(|(alias, upstream)| alias != upstream);
        let ids = crate::job_ids::IdOpener::new(&state, snapshot, &auth);
        let mut form = FormBody::new();
        for part in parts {
            match part {
                FilePart::Text(name, value) => form.part(&name, None, None, Bytes::from(value)),
                FilePart::File {
                    name,
                    content_type,
                    bytes,
                } => {
                    // The provider runs the lines itself, and knows only
                    // its own ids.
                    let opened = if batch_input {
                        crate::batch_lines::open_ids(&bytes, &ids).await?
                    } else {
                        None
                    };
                    let bytes = opened.map_or(bytes, Bytes::from);
                    let renamed = match renamed {
                        Some((alias, upstream)) => {
                            crate::batch_lines::rename_model(&bytes, alias, upstream).await
                        }
                        None => None,
                    };
                    let bytes = renamed.map_or(bytes, Bytes::from);
                    if let Some(ct) = &content_type {
                        crate::form_body::check_media_type(ct).map_err(|e| {
                            ProxyError::InvalidRequest(format!("invalid file content-type: {e}"))
                        })?;
                    }
                    form.part("file", Some(&name), content_type.as_deref(), bytes);
                }
            }
        }

        let _reservation = crate::quota::enforce_single_attempt(
            &state,
            snapshot,
            &auth,
            Some(&crate::quota::ModelRateLimit::from_model(
                &target.requested,
                &target.model_entry.id,
                &target.model_entry.value,
            )),
            Some(&target.model_entry.value.tags),
            target.configured_credential(),
            Some(&target.pk_entry.id),
        )
        .await?;

        let url = upstream_url(
            &target,
            "/files",
            api_version_query(target.adapter, query.as_deref()),
        )?;
        let (status, resp_headers, bytes) = send_upstream(
            &state,
            &target,
            Method::POST,
            &url,
            UpstreamBody::Multipart(form),
            &request_id,
        )
        .await?;
        let rewrite = Rewrite {
            model: &target.job_model(),
            owner: &Owner::of(&auth),
            signer: &signer,
        };
        let resp = json_response(status, &resp_headers, bytes, Some(rewrite));
        Ok((resp, target))
    }
    .await;

    finish(
        &state,
        // A form that failed before the model field was read never loaded
        // one.
        &snapshot.unwrap_or_else(|| state.snapshot.load()),
        crate::operation::FILES,
        Method::POST,
        "/v1/files".into(),
        &auth,
        &client,
        started,
        request_id,
        result,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        String::new(),
        Vec::new(),
    )
}

/// Refused: the provider keeps no owner on a file, so a list of the
/// upstream account could not be narrowed to the caller's own uploads.
pub(crate) async fn list_files(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
) -> Response {
    let started = Instant::now();
    let request_id = client.request_id.clone();
    let snapshot = state.load_dispatch_snapshot();
    finish(
        &state,
        &snapshot,
        crate::operation::FILES,
        Method::GET,
        "/v1/files".into(),
        &auth,
        &client,
        started,
        request_id,
        Err(ProxyError::JobListForbidden(
            "listing files is not supported: a file records no owner the gateway could \
             limit the list to, so keep the id returned when the file was uploaded",
        )),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        String::new(),
        Vec::new(),
    )
}

pub(crate) async fn get_file(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    RawQuery(query): RawQuery,
    AisixPath(id): AisixPath<String>,
) -> Response {
    forward_simple(
        state,
        auth,
        client,
        FwdSpec {
            surface: crate::operation::FILES,
            method: Method::GET,
            log_path: format!("/v1/files/{id}"),
            upstream_path: "/files/{id}",
            id,
            query,
            rewrite_ids: true,
            relay_raw_body: None,
        },
    )
    .await
}

pub(crate) async fn delete_file(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    RawQuery(query): RawQuery,
    AisixPath(id): AisixPath<String>,
) -> Response {
    forward_simple(
        state,
        auth,
        client,
        FwdSpec {
            surface: crate::operation::FILES,
            method: Method::DELETE,
            log_path: format!("/v1/files/{id}"),
            upstream_path: "/files/{id}",
            id,
            query,
            rewrite_ids: true,
            relay_raw_body: None,
        },
    )
    .await
}

pub(crate) async fn file_content(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    RawQuery(query): RawQuery,
    method: Method,
    AisixPath(id): AisixPath<String>,
) -> Response {
    forward_simple(
        state,
        auth,
        client,
        FwdSpec {
            surface: crate::operation::FILES,
            method: Method::GET,
            log_path: format!("/v1/files/{id}/content"),
            upstream_path: "/files/{id}/content",
            id,
            query,
            rewrite_ids: false,
            relay_raw_body: Some(method),
        },
    )
    .await
}

// ─────────────────────────── /v1/batches ───────────────────────────

/// Refuse a batch whose input file names a model the caller may not use. The
/// provider reads the names, so what counts is which Models the caller may
/// use that upstream model through ([`crate::model_resolve::callable_for_upstream`]):
/// the batch's own, or any its key may call and its address is allowed on. A
/// key that may use every model may also name one no Model stands for.
///
/// `Some` is the provider's answer when it would not hand out the file.
async fn check_input_models(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    auth: &AuthenticatedKey,
    target: &JobTarget,
    raw_file_id: &str,
    query: Option<&str>,
    client: &ClientContext,
) -> Result<Option<(StatusCode, HeaderMap, Bytes)>, ProxyError> {
    use std::ops::ControlFlow;

    let url = upstream_url(
        target,
        &format!("/files/{raw_file_id}/content"),
        api_version_query(target.adapter, query),
    )?;
    let started = Instant::now();
    let resp = open_upstream(
        state,
        target,
        Method::GET,
        &url,
        UpstreamBody::Empty,
        &client.request_id,
        ReadBudget::PerChunk,
    )
    .await?;
    let budget = stream_budget(state, target);
    if !resp.status().is_success() {
        return read_upstream(state, target, resp, budget, started)
            .await
            .map(Some);
    }
    // The file is not the answer to this request, so no failure row may
    // report it as one.
    aisix_gateway::response_tap::discard_upstream_body();

    let key = auth.key();
    let any_model = key.can_access_all_models(snapshot);
    let refusal = |model: &str, line: u64| {
        if target.model_entry.value.model_name.as_deref() == Some(model) {
            return None;
        }
        let usable =
            crate::model_resolve::callable_for_upstream(snapshot, key, &target.pk_entry.id, model);
        let model = model.to_owned();
        match usable.first() {
            None if any_model => None,
            None => Some(ProxyError::BatchLineModelForbidden { model, line }),
            Some(_) if usable.iter().any(|m| m.value.ip_allowed(&client.source_ip)) => None,
            Some(entry) => crate::dispatch::check_ip_access(&entry.value, &client.source_ip)
                .err()
                .map(|_| ProxyError::BatchLineModelIpRestricted { model, line }),
        }
    };
    let status = resp.status().as_u16();
    let stalled = crate::stream_timeout::ReadTimeoutSignal::default();
    let chunks = crate::stream_timeout::with_read_timeout_bytes(
        aisix_gateway::upstream_body_stream(resp),
        budget,
        stalled.clone(),
    );
    let mut line_no = 0u64;
    let mut seen = std::collections::HashSet::new();
    let refused = crate::batch_lines::for_each_line(chunks, |line| {
        line_no += 1;
        let Ok(models) = crate::batch_lines::line_models(line) else {
            return ControlFlow::Break(ProxyError::BatchLineUnreadable { line: line_no });
        };
        for model in models {
            if seen.contains(&model) {
                continue;
            }
            if let Some(refused) = refusal(&model, line_no) {
                return ControlFlow::Break(refused);
            }
            seen.insert(model);
        }
        ControlFlow::Continue(())
    })
    .await
    .map_err(|e| aisix_gateway::upstream_body_read_error(&e, started));
    let refused = match stalled.fired() {
        Some(timeout) => Err(timeout),
        None => refused,
    };
    crate::attribution::note_upstream_wait_end(refused.is_ok());
    let refused = refused.map_err(|e| note_upstream_failure(state, target, e))?;
    crate::attempt::RoutingTelemetry::record_deployment(state, &target.model_entry.id, status);
    refused.map_or(Ok(None), Err)
}

pub(crate) async fn create_batch(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    RawQuery(query): RawQuery,
    // Result-wrapped so an extractor-layer 413 (chunked body over the
    // cap) maps to the OpenAI envelope instead of axum's stock
    // text/plain rejection — see completions.rs.
    body: Result<Bytes, axum::extract::rejection::BytesRejection>,
) -> Response {
    let started = Instant::now();
    let body = match body {
        Ok(bytes) => bytes,
        // Answer through `reject` — see completions.rs.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/batches",
                &client.request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::OpenAi,
                crate::error::proxy_error_from_bytes_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };
    let request_id = client.request_id.clone();
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    let mut enforced_hits: Vec<aisix_core::GuardrailEnforcedHit> = Vec::new();
    let mut scores: Vec<aisix_core::GuardrailScore> = Vec::new();
    let mut bypass = String::new();
    let mut applied: Vec<aisix_core::AppliedGuardrail> = Vec::new();

    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();
    crate::usage_attr::note_failure_request(&snapshot, || {
        String::from_utf8_lossy(&body).into_owned()
    });

    let result = async {
        let mut req_json: Value = serde_json::from_slice(&body)
            .map_err(|e| ProxyError::InvalidRequest(format!("invalid JSON body: {e}")))?;

        let input_file_id = req_json
            .get("input_file_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if input_file_id.is_empty() {
            return Err(ProxyError::InvalidRequest(
                "`input_file_id` is required".into(),
            ));
        }

        // The input file routes the batch: it must be one the caller may
        // use, so a batch cannot read another key's upload.
        let signer = IdSigner::resolve(&state, &snapshot)?;
        let file = signer.open_for(&input_file_id, &auth)?;
        require_safe_upstream_id(&file.raw)?;
        let target = resolve_recorded_target(&snapshot, &auth, &file.model, &client)?;
        let owner = Owner::of(&auth);
        let job_model = target.job_model();

        // Forward the provider wire shape: raw file id, no gateway-only
        // routing fields.
        if let Some(obj) = req_json.as_object_mut() {
            obj.insert("input_file_id".into(), Value::String(file.raw.clone()));
            obj.shift_remove("model");
            obj.shift_remove("provider");
        }
        if carries_owner_metadata(&target, crate::operation::BATCHES) {
            stamp_owner(&mut req_json, signer.sign_owner(&job_model, &owner))?;
        } else {
            // No caller's text either: it would go unscreened.
            remove_owner_token(&mut req_json);
        }
        let out_body = Bytes::from(serde_json::to_vec(&req_json).unwrap_or_default());
        // Several times the size of the body, and nothing below reads it.
        drop(req_json);

        scan_input_blob(
            &state,
            &auth,
            &target,
            &out_body,
            &mut monitor_hits,
            &mut enforced_hits,
            &mut scores,
            &mut bypass,
            &mut applied,
        )
        .await?;
        let _reservation = crate::quota::enforce_single_attempt(
            &state,
            &snapshot,
            &auth,
            Some(&crate::quota::ModelRateLimit::from_model(
                &target.requested,
                &target.model_entry.id,
                &target.model_entry.value,
            )),
            Some(&target.model_entry.value.tags),
            target.configured_credential(),
            Some(&target.pk_entry.id),
        )
        .await?;

        let url = upstream_url(
            &target,
            "/batches",
            api_version_query(target.adapter, query.as_deref()),
        )?;
        let output_chain = state.resolve_output_guardrails(&job_guardrail_context(&auth, &target));
        // The lines, not the batch, name the models that run.
        let unreadable = if auth.key().can_access_all_models(&snapshot)
            && !crate::model_resolve::upstream_names_may_be_ip_restricted(
                &snapshot,
                &target.pk_entry.id,
                &client.source_ip,
            ) {
            None
        } else {
            check_input_models(
                &state,
                &snapshot,
                &auth,
                &target,
                &file.raw,
                query.as_deref(),
                &client,
            )
            .await?
        };
        let response = match unreadable {
            Some(answer) => answer,
            None => {
                send_upstream(
                    &state,
                    &target,
                    Method::POST,
                    &url,
                    UpstreamBody::Json(out_body),
                    &request_id,
                )
                .await?
            }
        };
        scan_output_blob(
            &output_chain,
            &target,
            &response,
            &mut monitor_hits,
            &mut enforced_hits,
            &mut scores,
            &mut bypass,
            &mut applied,
        )
        .await?;
        let (status, resp_headers, bytes) = response;
        let rewrite = Rewrite {
            model: &job_model,
            owner: &owner,
            signer: &signer,
        };
        let resp = json_response(status, &resp_headers, bytes, Some(rewrite));
        Ok((resp, target))
    }
    .await;

    finish(
        &state,
        &snapshot,
        crate::operation::BATCHES,
        Method::POST,
        "/v1/batches".into(),
        &auth,
        &client,
        started,
        request_id,
        result,
        monitor_hits,
        enforced_hits,
        scores,
        bypass,
        applied,
    )
}

pub(crate) async fn get_batch(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    RawQuery(query): RawQuery,
    AisixPath(id): AisixPath<String>,
) -> Response {
    let started = Instant::now();
    let request_id = client.request_id.clone();
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    let mut enforced_hits: Vec<aisix_core::GuardrailEnforcedHit> = Vec::new();
    let mut scores: Vec<aisix_core::GuardrailScore> = Vec::new();
    let mut bypass = String::new();
    let mut applied: Vec<aisix_core::AppliedGuardrail> = Vec::new();

    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();

    let result = async {
        let signer = IdSigner::resolve(&state, &snapshot)?;
        let batch = signer.open_for(&id, &auth)?;
        require_safe_upstream_id(&batch.raw)?;
        let target = resolve_recorded_target(&snapshot, &auth, &batch.model, &client)?;
        let _reservation = crate::quota::enforce_single_attempt(
            &state,
            &snapshot,
            &auth,
            Some(&crate::quota::ModelRateLimit::from_model(
                &target.requested,
                &target.model_entry.id,
                &target.model_entry.value,
            )),
            Some(&target.model_entry.value.tags),
            target.configured_credential(),
            Some(&target.pk_entry.id),
        )
        .await?;

        let url = upstream_url(
            &target,
            &format!("/batches/{}", batch.raw),
            api_version_query(target.adapter, query.as_deref()),
        )?;
        let output_chain = state.resolve_output_guardrails(&job_guardrail_context(&auth, &target));
        let response = send_upstream(
            &state,
            &target,
            Method::GET,
            &url,
            UpstreamBody::Empty,
            &request_id,
        )
        .await?;
        // Batch cost attribution (#720): first observation of a completed
        // batch downloads the output JSONL and emits real token usage,
        // billed to the batch's creator. Ahead of the guardrail: the
        // upstream has billed a batch whose object it refuses too.
        if response.0 == StatusCode::OK {
            if let Ok(v) = serde_json::from_slice::<Value>(&response.2) {
                maybe_attribute_batch(
                    &state,
                    &snapshot,
                    &batch.owner,
                    &client,
                    BillingTarget::of(&target, query.as_deref()),
                    &batch.raw,
                    &v,
                );
            }
        }
        scan_output_blob(
            &output_chain,
            &target,
            &response,
            &mut monitor_hits,
            &mut enforced_hits,
            &mut scores,
            &mut bypass,
            &mut applied,
        )
        .await?;
        let (status, resp_headers, bytes) = response;

        let rewrite = Rewrite {
            model: &batch.model,
            owner: &batch.owner,
            signer: &signer,
        };
        let resp = json_response(status, &resp_headers, bytes, Some(rewrite));
        Ok((resp, target))
    }
    .await;

    finish(
        &state,
        &snapshot,
        crate::operation::BATCHES,
        Method::GET,
        format!("/v1/batches/{id}"),
        &auth,
        &client,
        started,
        request_id,
        result,
        monitor_hits,
        enforced_hits,
        scores,
        bypass,
        applied,
    )
}

pub(crate) async fn cancel_batch(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    RawQuery(query): RawQuery,
    AisixPath(id): AisixPath<String>,
) -> Response {
    forward_simple(
        state,
        auth,
        client,
        FwdSpec {
            surface: crate::operation::BATCHES,
            method: Method::POST,
            log_path: format!("/v1/batches/{id}/cancel"),
            upstream_path: "/batches/{id}/cancel",
            id,
            query,
            rewrite_ids: true,
            relay_raw_body: None,
        },
    )
    .await
}

pub(crate) async fn list_batches(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    Query(params): Query<HashMap<String, String>>,
    headers: HeaderMap,
    req: axum::extract::Request,
) -> Response {
    list_owned(
        state,
        auth,
        client,
        params,
        headers,
        req.uri().query().map(str::to_string),
        crate::operation::BATCHES,
        "/v1/batches",
        "/batches",
    )
    .await
}

// ──────────────────────── /v1/fine_tuning/jobs ────────────────────────

pub(crate) async fn create_ft_job(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    RawQuery(query): RawQuery,
    // Result-wrapped so an extractor-layer 413 (chunked body over the
    // cap) maps to the OpenAI envelope instead of axum's stock
    // text/plain rejection — see completions.rs.
    body: Result<Bytes, axum::extract::rejection::BytesRejection>,
) -> Response {
    let started = Instant::now();
    let body = match body {
        Ok(bytes) => bytes,
        // Answer through `reject` — see completions.rs.
        Err(rej) => {
            return crate::reject::reject_before_dispatch(
                &state,
                "POST",
                "/v1/fine_tuning/jobs",
                &client.request_id,
                Some(&auth.entry.id),
                started,
                crate::reject::Envelope::OpenAi,
                crate::error::proxy_error_from_bytes_rejection(rej, state.request_body_limit_bytes),
            );
        }
    };
    let request_id = client.request_id.clone();
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    let mut enforced_hits: Vec<aisix_core::GuardrailEnforcedHit> = Vec::new();
    let mut scores: Vec<aisix_core::GuardrailScore> = Vec::new();
    let mut bypass = String::new();
    let mut applied: Vec<aisix_core::AppliedGuardrail> = Vec::new();

    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();
    crate::usage_attr::note_failure_request(&snapshot, || {
        String::from_utf8_lossy(&body).into_owned()
    });

    let result = async {
        let mut req_json: Value = serde_json::from_slice(&body)
            .map_err(|e| ProxyError::InvalidRequest(format!("invalid JSON body: {e}")))?;

        // `training_file` routes the job (it was uploaded through the
        // gateway); the body's `model` is the provider's BASE model to
        // fine-tune and forwards verbatim — it is NOT a gateway Model name.
        let training_file = req_json
            .get("training_file")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if training_file.is_empty() {
            return Err(ProxyError::InvalidRequest(
                "`training_file` is required".into(),
            ));
        }
        // Both files must be ones the caller may use, so a job cannot
        // train on another key's upload.
        let signer = IdSigner::resolve(&state, &snapshot)?;
        let training = signer.open_for(&training_file, &auth)?;
        require_safe_upstream_id(&training.raw)?;
        let validation = match req_json.get("validation_file").and_then(Value::as_str) {
            Some(vf) => {
                let validation = signer.open_for(vf, &auth)?;
                require_safe_upstream_id(&validation.raw)?;
                Some(validation)
            }
            None => None,
        };
        let target = resolve_recorded_target(&snapshot, &auth, &training.model, &client)?;
        // Both files go to the training file's upstream account, which only
        // knows the validation file if it was uploaded there too.
        let validation = match validation {
            Some(v) => {
                let same_account = crate::model_resolve::find_recorded_model(
                    &snapshot,
                    v.model.id.as_deref(),
                    &v.model.name,
                )
                .and_then(|(m, _)| m.value.provider_key_id.clone())
                .and_then(|pk| snapshot.provider_keys.get_by_id(&pk))
                .is_some_and(|pk| {
                    let (a, b) = (&pk.value, &target.pk_entry.value);
                    pk.id == target.pk_entry.id
                        || (a.provider == b.provider
                            && a.adapter == b.adapter
                            && a.api_base == b.api_base
                            && a.api_key == b.api_key)
                });
                if !same_account {
                    return Err(ProxyError::InvalidRequest(format!(
                        "`validation_file` was uploaded through model {:?}, whose provider \
                         account differs from that of `training_file` (model {:?})",
                        v.model.name, training.model.name
                    )));
                }
                Some(v.raw)
            }
            None => None,
        };
        let owner = Owner::of(&auth);
        let job_model = target.job_model();

        if let Some(obj) = req_json.as_object_mut() {
            obj.insert("training_file".into(), Value::String(training.raw));
            if let Some(raw_vf) = validation {
                obj.insert("validation_file".into(), Value::String(raw_vf));
            }
            obj.shift_remove("provider");
        }
        if carries_owner_metadata(&target, crate::operation::FINE_TUNING) {
            stamp_owner(&mut req_json, signer.sign_owner(&job_model, &owner))?;
        } else {
            // No caller's text either: it would go unscreened.
            remove_owner_token(&mut req_json);
        }
        let out_body = Bytes::from(serde_json::to_vec(&req_json).unwrap_or_default());
        // Several times the size of the body, and nothing below reads it.
        drop(req_json);

        scan_input_blob(
            &state,
            &auth,
            &target,
            &out_body,
            &mut monitor_hits,
            &mut enforced_hits,
            &mut scores,
            &mut bypass,
            &mut applied,
        )
        .await?;
        let _reservation = crate::quota::enforce_single_attempt(
            &state,
            &snapshot,
            &auth,
            Some(&crate::quota::ModelRateLimit::from_model(
                &target.requested,
                &target.model_entry.id,
                &target.model_entry.value,
            )),
            Some(&target.model_entry.value.tags),
            target.configured_credential(),
            Some(&target.pk_entry.id),
        )
        .await?;

        let url = upstream_url(
            &target,
            "/fine_tuning/jobs",
            api_version_query(target.adapter, query.as_deref()),
        )?;
        let output_chain = state.resolve_output_guardrails(&job_guardrail_context(&auth, &target));
        let response = send_upstream(
            &state,
            &target,
            Method::POST,
            &url,
            UpstreamBody::Json(out_body),
            &request_id,
        )
        .await?;
        scan_output_blob(
            &output_chain,
            &target,
            &response,
            &mut monitor_hits,
            &mut enforced_hits,
            &mut scores,
            &mut bypass,
            &mut applied,
        )
        .await?;
        let (status, resp_headers, bytes) = response;
        let rewrite = Rewrite {
            model: &job_model,
            owner: &owner,
            signer: &signer,
        };
        let resp = json_response(status, &resp_headers, bytes, Some(rewrite));
        Ok((resp, target))
    }
    .await;

    finish(
        &state,
        &snapshot,
        crate::operation::FINE_TUNING,
        Method::POST,
        "/v1/fine_tuning/jobs".into(),
        &auth,
        &client,
        started,
        request_id,
        result,
        monitor_hits,
        enforced_hits,
        scores,
        bypass,
        applied,
    )
}

pub(crate) async fn get_ft_job(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    RawQuery(query): RawQuery,
    AisixPath(id): AisixPath<String>,
) -> Response {
    forward_simple(
        state,
        auth,
        client,
        FwdSpec {
            surface: crate::operation::FINE_TUNING,
            method: Method::GET,
            log_path: format!("/v1/fine_tuning/jobs/{id}"),
            upstream_path: "/fine_tuning/jobs/{id}",
            id,
            query,
            rewrite_ids: true,
            relay_raw_body: None,
        },
    )
    .await
}

pub(crate) async fn cancel_ft_job(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    RawQuery(query): RawQuery,
    AisixPath(id): AisixPath<String>,
) -> Response {
    forward_simple(
        state,
        auth,
        client,
        FwdSpec {
            surface: crate::operation::FINE_TUNING,
            method: Method::POST,
            log_path: format!("/v1/fine_tuning/jobs/{id}/cancel"),
            upstream_path: "/fine_tuning/jobs/{id}/cancel",
            id,
            query,
            rewrite_ids: true,
            relay_raw_body: None,
        },
    )
    .await
}

pub(crate) async fn list_ft_jobs(
    State(state): State<ProxyState>,
    auth: AuthenticatedKey,
    client: ClientContext,
    Query(params): Query<HashMap<String, String>>,
    headers: HeaderMap,
    req: axum::extract::Request,
) -> Response {
    list_owned(
        state,
        auth,
        client,
        params,
        headers,
        req.uri().query().map(str::to_string),
        crate::operation::FINE_TUNING,
        "/v1/fine_tuning/jobs",
        "/fine_tuning/jobs",
    )
    .await
}

// ─────────────────────── shared simple forward ───────────────────────

// ─────────────────────── owner-scoped lists ───────────────────────

/// Upstream pages one list request reads at most while looking for the
/// caller's own entries.
const MAX_LIST_PAGES: usize = 10;

/// Entries per upstream page while scanning — the providers' maximum.
const LIST_SCAN_PAGE_SIZE: usize = 100;

/// Default and largest `limit` of a list response (the providers' own).
const LIST_DEFAULT_LIMIT: usize = 20;
const LIST_MAX_LIMIT: usize = 100;

/// `GET /v1/batches` and `GET /v1/fine_tuning/jobs`: the upstream
/// account's list narrowed to entries whose owner token admits the caller,
/// each rewritten with ids signed for its own owner. A page is read until
/// `limit` entries are kept, the upstream runs out, or
/// [`MAX_LIST_PAGES`] pages have been read; `after` takes the id of the
/// last entry the caller received. Every finished batch seen on the way
/// is settled for its creator, so a list followed by a download bills the
/// batch like a retrieve does.
#[allow(clippy::too_many_arguments)]
async fn list_owned(
    state: ProxyState,
    auth: AuthenticatedKey,
    client: ClientContext,
    params: HashMap<String, String>,
    headers: HeaderMap,
    raw_query: Option<String>,
    surface: crate::operation::Surface,
    log_path: &'static str,
    upstream_path: &'static str,
) -> Response {
    let started = Instant::now();
    let request_id = client.request_id.clone();
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    let mut enforced_hits: Vec<aisix_core::GuardrailEnforcedHit> = Vec::new();
    let mut scores: Vec<aisix_core::GuardrailScore> = Vec::new();
    let mut bypass = String::new();
    let mut applied: Vec<aisix_core::AppliedGuardrail> = Vec::new();

    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();

    let result = async {
        let signer = IdSigner::resolve(&state, &snapshot)?;
        let wanted = explicit_model(&params, &headers);
        let target = resolve_target(&snapshot, &auth, wanted.as_deref(), &client)?;
        if !carries_owner_metadata(&target, surface) {
            return Err(ProxyError::JobListForbidden(
                "listing is not supported for this model's provider: it keeps no metadata on \
                 these objects that the gateway could limit the list to, so keep the id \
                 returned when the object was created",
            ));
        }
        let limit = match params.get("limit") {
            Some(l) => l
                .parse::<usize>()
                .ok()
                .filter(|l| (1..=LIST_MAX_LIMIT).contains(l))
                .ok_or_else(|| {
                    ProxyError::InvalidRequest(format!(
                        "`limit` must be an integer from 1 to {LIST_MAX_LIMIT}"
                    ))
                })?,
            None => LIST_DEFAULT_LIMIT,
        };
        let mut after = match params.get("after").filter(|a| !a.is_empty()) {
            Some(after) => {
                let raw = signer.open_after(after, &auth)?;
                require_safe_upstream_id(&raw)?;
                Some(raw)
            }
            None => None,
        };
        // Everything else the caller filters by (a fine-tuning list's
        // `metadata[k]=v`) forwards; paging is the gateway's.
        let passed: Vec<String> = forwardable_query(raw_query.as_deref())
            .split('&')
            .filter(|pair| {
                let key = pair.split('=').next().unwrap_or("");
                !pair.is_empty() && key != "limit" && key != "after"
            })
            .map(str::to_string)
            .collect();

        let _reservation = crate::quota::enforce_single_attempt(
            &state,
            &snapshot,
            &auth,
            Some(&crate::quota::ModelRateLimit::from_model(
                &target.requested,
                &target.model_entry.id,
                &target.model_entry.value,
            )),
            Some(&target.model_entry.value.tags),
            target.configured_credential(),
            Some(&target.pk_entry.id),
        )
        .await?;

        // Resolved before the first upstream call, as on every jobs route:
        // an upstream body is held back from failure rows until it has
        // been screened.
        let output_chain = state.resolve_output_guardrails(&job_guardrail_context(&auth, &target));
        let listed_through = target.job_model();
        let mut kept: Vec<Value> = Vec::new();
        // The Model and owner each of `kept` signs its ids for.
        let mut kept_for: Vec<(Option<JobModel>, Owner)> = Vec::new();
        let mut has_more = false;
        let mut budget_spent = false;
        let mut settle: Vec<(JobModel, Owner, String, Value)> = Vec::new();
        let mut envelope: Option<(StatusCode, HeaderMap, serde_json::Map<String, Value>)> = None;
        for page_no in 1..=MAX_LIST_PAGES {
            let mut query = passed.clone();
            query.push(format!("limit={LIST_SCAN_PAGE_SIZE}"));
            if let Some(after) = &after {
                query.push(format!("after={after}"));
            }
            let url = upstream_url(&target, upstream_path, &query.join("&"))?;
            let response = send_upstream(
                &state,
                &target,
                Method::GET,
                &url,
                UpstreamBody::Empty,
                &request_id,
            )
            .await?;
            let page = match serde_json::from_slice::<Value>(&response.2) {
                Ok(Value::Object(page)) if response.0 == StatusCode::OK => page,
                // The upstream refused or answered something unlistable:
                // relay it as sent, screened like any other answer.
                _ => {
                    scan_output_blob(
                        &output_chain,
                        &target,
                        &response,
                        &mut monitor_hits,
                        &mut enforced_hits,
                        &mut scores,
                        &mut bypass,
                        &mut applied,
                    )
                    .await?;
                    let (status, resp_headers, bytes) = response;
                    return Ok((json_response(status, &resp_headers, bytes, None), target));
                }
            };
            let (status, resp_headers, _) = response;
            let entries = page
                .get("data")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let upstream_more = page.get("has_more").and_then(Value::as_bool) == Some(true);
            envelope = Some((status, resp_headers, page));
            for entry in entries {
                let Some(raw) = entry.get("id").and_then(Value::as_str).map(str::to_string) else {
                    continue;
                };
                after = Some(raw.clone());
                let Some((model, owner)) = entry
                    .get("metadata")
                    .and_then(|m| m.get(OWNER_METADATA_KEY))
                    .and_then(Value::as_str)
                    .and_then(|token| signer.open_owner(token))
                else {
                    continue;
                };
                if !owner.admits(&auth) {
                    continue;
                }
                if kept.len() == limit {
                    has_more = true;
                    continue;
                }
                // Settled for the entries the caller is shown — the ones it
                // can go on to download — so one request starts at most
                // `limit` settlements, never one per batch in the account;
                // and only once the list is actually returned.
                if let (true, Some(model)) = (surface == crate::operation::BATCHES, &model) {
                    settle.push((model.clone(), owner.clone(), raw.clone(), entry.clone()));
                }
                kept.push(entry);
                kept_for.push((model, owner));
            }
            if kept.len() == limit {
                has_more |= upstream_more;
                break;
            }
            if !upstream_more {
                break;
            }
            // The page budget ran out with the upstream still holding more.
            has_more = page_no == MAX_LIST_PAGES;
            budget_spent = has_more;
        }

        let Some((status, resp_headers, mut page)) = envelope else {
            unreachable!("MAX_LIST_PAGES reads at least one page");
        };
        // What the caller receives is screened, not the whole account, and
        // by the provider's ids, not the gateway's long signed ones.
        page.insert("has_more".into(), Value::Bool(has_more));
        let has_first_id = page.shift_remove("first_id").is_some();
        let has_last_id = page.shift_remove("last_id").is_some();
        page.insert("data".into(), Value::Array(std::mem::take(&mut kept)));
        let response = (
            status,
            resp_headers,
            Bytes::from(serde_json::to_vec(&page).unwrap_or_default()),
        );
        for (model, owner, raw, entry) in &settle {
            if let Some(billing) =
                BillingTarget::resolve(&snapshot, model, &client, raw_query.as_deref())
            {
                maybe_attribute_batch(&state, &snapshot, owner, &client, billing, raw, entry);
            }
        }
        scan_output_blob(
            &output_chain,
            &target,
            &response,
            &mut monitor_hits,
            &mut enforced_hits,
            &mut scores,
            &mut bypass,
            &mut applied,
        )
        .await?;
        let (status, resp_headers, _) = response;
        if let Some(Value::Array(screened)) = page.shift_remove("data") {
            kept = screened;
        }
        for (entry, (model, owner)) in kept.iter_mut().zip(&kept_for) {
            // A token with no room for its Model: the ids are minted for the
            // Model this list went through, which reaches the same upstream
            // account.
            rewrite_response_ids(
                entry,
                Rewrite {
                    model: model.as_ref().unwrap_or(&listed_through),
                    owner,
                    signer: &signer,
                },
            );
        }
        let first = kept.first().and_then(|e| e.get("id")).cloned();
        let last = kept.last().and_then(|e| e.get("id")).cloned();
        if has_first_id {
            page.insert("first_id".into(), first.unwrap_or(Value::Null));
        }
        match (budget_spent, &after) {
            // Scanning stopped short: `last_id` resumes where it did, so a
            // caller whose entries lie further down still reaches them.
            (true, Some(scanned)) => {
                page.insert("last_id".into(), signer.sign_cursor(scanned, &auth).into());
            }
            _ if has_last_id => {
                page.insert("last_id".into(), last.unwrap_or(Value::Null));
            }
            _ => {}
        }
        page.insert("data".into(), Value::Array(kept));
        let bytes = Bytes::from(serde_json::to_vec(&page).unwrap_or_default());
        Ok((json_response(status, &resp_headers, bytes, None), target))
    }
    .await;

    finish(
        &state,
        &snapshot,
        surface,
        Method::GET,
        log_path.into(),
        &auth,
        &client,
        started,
        request_id,
        result,
        monitor_hits,
        enforced_hits,
        scores,
        bypass,
        applied,
    )
}

/// One id-addressed call (retrieve / delete / content / cancel).
struct FwdSpec {
    surface: crate::operation::Surface,
    method: Method,
    log_path: String,
    /// Upstream path with `{id}` standing for the provider's id.
    upstream_path: &'static str,
    /// The id as the caller sent it; verified before anything else.
    id: String,
    /// The caller's query string.
    query: Option<String>,
    rewrite_ids: bool,
    /// Relay the upstream body verbatim (file content download) instead
    /// of JSON id rewriting: the caller's method, a `HEAD` being served as
    /// the `GET` it asks about.
    relay_raw_body: Option<Method>,
}

/// Relay a file's bytes as they arrive, with the upstream's status, content
/// type and length. A file that ends early fails the download rather than
/// passing for a complete one.
async fn relay_file(
    state: &ProxyState,
    target: &JobTarget,
    url: &str,
    asked: &Method,
    request_id: &str,
    reservation: aisix_ratelimit::MultiReservation,
) -> Result<Response, ProxyError> {
    let started = Instant::now();
    let upstream = open_upstream(
        state,
        target,
        Method::GET,
        url,
        UpstreamBody::Empty,
        request_id,
        ReadBudget::PerChunk,
    )
    .await?;
    let budget = stream_budget(state, target);
    let resp = if upstream.status().is_success() {
        crate::attribution::note_upstream_wait_end(true);
        crate::attempt::RoutingTelemetry::record_deployment(
            state,
            &target.model_entry.id,
            upstream.status().as_u16(),
        );
        let status = upstream.status();
        let length = upstream.headers().get(header::CONTENT_LENGTH).cloned();
        let content_type = upstream.headers().get(header::CONTENT_TYPE).cloned();
        let stalled = crate::stream_timeout::ReadTimeoutSignal::default();
        let chunks = crate::stream_timeout::with_read_timeout_bytes(
            aisix_gateway::upstream_body_stream(upstream),
            budget,
            stalled.clone(),
        );
        let stream_hold = reservation.into_stream_hold();
        let on_end = RelayEnd::default();
        let ended = on_end.clone();
        let chunks = async_stream::stream! {
            let _hold = stream_hold;
            futures::pin_mut!(chunks);
            while let Some(chunk) = futures::StreamExt::next(&mut chunks).await {
                yield chunk;
            }
        };
        let expected_len = length
            .as_ref()
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok());
        let body = crate::audio::relay_bytes(chunks, stalled, expected_len, None, move |outcome| {
            let on_end = ended.0.lock().ok().and_then(|mut slot| slot.take());
            if let Some(f) = on_end {
                f(outcome.reached_end, outcome.failure);
            }
        });
        let mut resp = Response::new(Body::from_stream(body));
        *resp.status_mut() = status;
        if let Some(length) = length {
            resp.headers_mut().insert(header::CONTENT_LENGTH, length);
        }
        if let Some(ct) = content_type {
            resp.headers_mut().insert(header::CONTENT_TYPE, ct);
        }
        // The server never reads a body it does not send, so nothing would
        // end it.
        let sends_body =
            *asked != Method::HEAD && status != StatusCode::NO_CONTENT && expected_len != Some(0);
        if sends_body {
            resp.extensions_mut().insert(on_end);
        }
        resp
    } else {
        let (status, headers, bytes) =
            read_upstream(state, target, upstream, budget, started).await?;
        let mut resp = Response::new(Body::from(bytes));
        *resp.status_mut() = status;
        if let Some(ct) = headers.get(header::CONTENT_TYPE) {
            resp.headers_mut().insert(header::CONTENT_TYPE, ct.clone());
        }
        relay_retry_after(&mut resp, &headers);
        resp
    };
    Ok(resp)
}

type OnRelayEnd = Box<dyn FnOnce(bool, Option<crate::attempt::StreamFailure>) + Send>;

/// Carried by a response whose body is still arriving when the handler
/// returns: [`finish`] leaves here what records the request once the relay
/// ends, given whether the body ran to its end and what cut it short.
#[derive(Clone, Default)]
struct RelayEnd(Arc<std::sync::Mutex<Option<OnRelayEnd>>>);

async fn forward_simple(
    state: ProxyState,
    auth: AuthenticatedKey,
    client: ClientContext,
    spec: FwdSpec,
) -> Response {
    let started = Instant::now();
    let request_id = client.request_id.clone();
    let method = spec.method.clone();
    let log_path = spec.log_path.clone();
    let surface = spec.surface;
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    let mut enforced_hits: Vec<aisix_core::GuardrailEnforcedHit> = Vec::new();
    let mut scores: Vec<aisix_core::GuardrailScore> = Vec::new();
    let mut bypass = String::new();
    let mut applied: Vec<aisix_core::AppliedGuardrail> = Vec::new();

    // One snapshot for the whole request (#941) — see `embeddings`.
    let snapshot = state.load_dispatch_snapshot();

    let result = async {
        let signer = IdSigner::resolve(&state, &snapshot)?;
        let owned = signer.open_for(&spec.id, &auth)?;
        require_safe_upstream_id(&owned.raw)?;
        let target = resolve_recorded_target(&snapshot, &auth, &owned.model, &client)?;

        let reservation = crate::quota::enforce_single_attempt(
            &state,
            &snapshot,
            &auth,
            Some(&crate::quota::ModelRateLimit::from_model(
                &target.requested,
                &target.model_entry.id,
                &target.model_entry.value,
            )),
            Some(&target.model_entry.value.tags),
            target.configured_credential(),
            Some(&target.pk_entry.id),
        )
        .await?;

        let url = upstream_url(
            &target,
            &spec.upstream_path.replace("{id}", &owned.raw),
            api_version_query(target.adapter, spec.query.as_deref()),
        )?;
        if let Some(asked) = &spec.relay_raw_body {
            let resp = relay_file(&state, &target, &url, asked, &request_id, reservation).await?;
            return Ok((resp, target));
        }
        // The files surface carries opaque payloads, not model output: an
        // uploaded batch file is thousands of independent requests and a
        // download is whatever the provider stored under an id. Screening
        // either as one synthetic message is #1120's job, per record,
        // through the ordinary request chain.
        let output_chain = (surface != crate::operation::FILES)
            .then(|| state.resolve_output_guardrails(&job_guardrail_context(&auth, &target)));
        let response = send_upstream(
            &state,
            &target,
            spec.method,
            &url,
            UpstreamBody::Empty,
            &request_id,
        )
        .await?;
        if let Some(chain) = &output_chain {
            scan_output_blob(
                chain,
                &target,
                &response,
                &mut monitor_hits,
                &mut enforced_hits,
                &mut scores,
                &mut bypass,
                &mut applied,
            )
            .await?;
        }

        let (status, resp_headers, bytes) = response;
        let rewrite = spec.rewrite_ids.then_some(Rewrite {
            model: &owned.model,
            owner: &owned.owner,
            signer: &signer,
        });
        let resp = json_response(status, &resp_headers, bytes, rewrite);
        Ok((resp, target))
    }
    .await;

    finish(
        &state,
        &snapshot,
        surface,
        method,
        log_path,
        &auth,
        &client,
        started,
        request_id,
        result,
        monitor_hits,
        enforced_hits,
        scores,
        bypass,
        applied,
    )
}

// ─────────────────── batch completion attribution ───────────────────

/// Deterministic UUIDv5 request_id for a batch attribution event.
///
/// The same (batch, model-slice) always gets the same id: a restarted
/// process or another replica re-emits a batch's rows under it, and the
/// control plane drops the re-sent row at ingest by `(env_id, request_id)`
/// while the original is still within usage retention. A UUID rather than a
/// readable id keeps a synthesized batch row distinguishable from a
/// caller-supplied request id.
/// The service tier of one aggregated batch row: known only while every
/// line folded into the row reports the same non-empty tier.
#[derive(Default)]
enum TierAgreement {
    #[default]
    NoLines,
    Agreed(String),
    Mixed,
}

impl TierAgreement {
    fn observe(&mut self, line_tier: Option<&str>) {
        let line_tier = line_tier.filter(|t| !t.is_empty());
        *self = match (std::mem::take(self), line_tier) {
            (Self::NoLines, Some(t)) => Self::Agreed(t.to_owned()),
            (Self::Agreed(prev), Some(t)) if prev == t => Self::Agreed(prev),
            _ => Self::Mixed,
        };
    }

    fn agreed(&self) -> Option<&str> {
        match self {
            Self::Agreed(t) => Some(t),
            Self::NoLines | Self::Mixed => None,
        }
    }
}

fn batch_attribution_request_id(raw_batch_id: &str, idx: usize, multi: bool) -> String {
    let name = if multi {
        format!("aisix:batch:{raw_batch_id}:{idx}")
    } else {
        format!("aisix:batch:{raw_batch_id}")
    };
    uuid::Uuid::new_v5(&uuid::Uuid::NAMESPACE_URL, name.as_bytes()).to_string()
}

/// Batch output downloads in flight at once, process-wide.
const MAX_CONCURRENT_ATTRIBUTIONS: usize = 8;

static ATTRIBUTION_SLOTS: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(MAX_CONCURRENT_ATTRIBUTIONS);

/// The Model and credential a batch's usage is attributed and downloaded
/// through.
struct BillingTarget {
    model_id: String,
    display_name: String,
    pk_entry: Arc<ResourceEntry<ProviderKey>>,
    secret: String,
    adapter: Adapter,
    extra_headers: Vec<(header::HeaderName, HeaderValue)>,
    forwarded_client: aisix_gateway::ForwardedClientHeaders,
    /// [`api_version_query`] of the call that found the batch finished.
    version_query: String,
}

impl BillingTarget {
    fn of(target: &JobTarget, raw_query: Option<&str>) -> Self {
        Self {
            model_id: target.model_entry.id.clone(),
            display_name: target.display_name().to_string(),
            pk_entry: target.pk_entry.clone(),
            secret: target.secret.clone(),
            adapter: target.adapter,
            extra_headers: target.extra_headers.clone(),
            forwarded_client: target.forwarded_client.clone(),
            version_query: api_version_query(target.adapter, raw_query).to_string(),
        }
    }

    /// The batch's own Model, named by its owner token. Resolved without
    /// the observer's access check: billing follows the batch, not the
    /// caller that listed it. For the same reason none of that caller's own
    /// headers are forwarded.
    fn resolve(
        snapshot: &aisix_core::AisixSnapshot,
        model: &JobModel,
        client: &ClientContext,
        raw_query: Option<&str>,
    ) -> Option<Self> {
        let (model_entry, _) =
            crate::model_resolve::find_recorded_model(snapshot, model.id.as_deref(), &model.name)?;
        let m = &model_entry.value;
        if m.is_routing() || m.is_ensemble() || m.is_semantic() {
            return None;
        }
        // Read straight from the snapshot: `dispatch::resolve_provider_key`
        // records the request's target, and this batch is not it.
        let pk_entry = snapshot
            .provider_keys
            .get_by_id(m.provider_key_id.as_deref()?)?;
        crate::dispatch::require_resolved(&pk_entry.value).ok()?;
        let adapter = supported_adapter(&pk_entry.value)?;
        let secret = crate::dispatch::require_api_key(&pk_entry.value, m)
            .ok()?
            .to_string();
        let extra_headers =
            aisix_gateway::resolve_default_headers(&crate::dispatch::upstream_header_ctx(
                &pk_entry.value,
                &pk_entry.id,
                m,
                &model_entry.id,
                client,
            ));
        Some(Self {
            model_id: model_entry.id.clone(),
            display_name: m.display_name.clone(),
            pk_entry,
            secret,
            adapter,
            extra_headers,
            forwarded_client: Default::default(),
            version_query: api_version_query(adapter, raw_query).to_string(),
        })
    }
}

/// The identity a batch's usage rows carry: the creating key as the
/// snapshot knows it now, with its member, team and tags, overlaid with the
/// token identity that created the batch when it was a JWT caller. A key
/// deleted since keeps its id and the team the batch recorded.
fn creator_identity(
    snapshot: &aisix_core::AisixSnapshot,
    creator: &Owner,
) -> aisix_gateway::CallerIdentity {
    let mut caller = match snapshot.apikeys.get_by_id(&creator.key_id) {
        Some(entry) => {
            let names = aisix_core::KeyOwnerNames::resolve(snapshot, &entry.value);
            let tags = Arc::new(names.effective_tags(&entry.value));
            aisix_gateway::CallerIdentity::from_entry(&entry, &names, tags)
        }
        None => aisix_gateway::CallerIdentity {
            api_key_id: creator.key_id.clone(),
            api_key_name: None,
            team_id: creator.team_id.clone(),
            user_id: None,
            user_name: None,
            tags: Arc::default(),
        },
    };
    if let Some(jwt) = creator.jwt.as_ref().filter(|j| !j.tags.is_empty()) {
        let tags = Arc::make_mut(&mut caller.tags);
        tags.extend(jwt.tags.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    caller
}

/// Claim a finished batch when it is first observed, in the process-lifetime
/// billed set (so this process attributes it once), then attribute usage in
/// a detached task. Re-emission from a restarted process or another replica
/// is deduplicated by the control plane on the deterministic `request_id`
/// (see [`batch_attribution_request_id`]).
fn maybe_attribute_batch(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    // The batch's creator, from its signed id or owner token — the usage is
    // theirs whoever observed the completion.
    creator: &Owner,
    // The request that observed completion: its headers and client type
    // describe how the completion was seen.
    client: &ClientContext,
    billing: BillingTarget,
    raw_batch_id: &str,
    batch: &Value,
) {
    // Whatever ended it: the provider charges for the lines it ran, and has
    // an output file only when there are any.
    if !matches!(
        batch.get("status").and_then(Value::as_str),
        Some("completed" | "failed" | "expired" | "cancelled")
    ) {
        return;
    }
    let Some(output_file_id) = batch
        .get("output_file_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
    else {
        return;
    };
    if require_safe_upstream_id(&output_file_id).is_err() {
        tracing::warn!(batch_id = %raw_batch_id, "batch output_file_id failed charset guard; skipping attribution");
        return;
    }
    if !state.billed_batches.insert(raw_batch_id.to_string()) {
        return; // already attributed, or about to be, by this process
    }

    let state = state.clone();
    let resource_tags = state.resource_tags.for_snapshot(snapshot);
    let caller = creator_identity(snapshot, creator);
    let creator_jwt = creator.jwt.clone();
    let api_key_id = caller.api_key_id.clone();
    let request_headers = client.request_headers.clone();
    let client_type = client.client_type().to_owned();
    let raw_batch_id = raw_batch_id.to_string();
    let usage_request = state
        .usage_sink
        .is_enabled()
        .then(crate::attribution::usage_request);

    let livez = Arc::clone(&state.livez);
    livez.spawn_background(async move {
        // Each download reads a whole output file. Waited for here: nobody may
        // ask about this batch again.
        let _slot = ATTRIBUTION_SLOTS.acquire().await;
        if let Err(e) = attribute_batch_usage(
            &state,
            &resource_tags,
            &api_key_id,
            creator_jwt.as_ref(),
            &caller,
            &request_headers,
            &client_type,
            &billing,
            &raw_batch_id,
            &output_file_id,
            usage_request.as_ref(),
        )
        .await
        {
            // Release the guard so a later retrieve can retry the download.
            state.billed_batches.remove(&raw_batch_id);
            tracing::warn!(
                batch_id = %raw_batch_id,
                error = %e,
                "batch usage attribution failed; will retry on next retrieve",
            );
        }
    });
}

/// Download the finished batch's output JSONL and emit aggregated
/// UsageEvents (one per provider-billed model appearing in the lines).
/// LiteLLM parity: `_handle_completed_batch` → per-line usage/cost.
#[allow(clippy::too_many_arguments)]
async fn attribute_batch_usage(
    state: &ProxyState,
    resource_tags: &crate::usage_attr::ResourceTagSnapshot,
    api_key_id: &str,
    jwt: Option<&crate::job_ids::CreatorJwt>,
    caller: &aisix_gateway::CallerIdentity,
    request_headers: &std::collections::BTreeMap<String, String>,
    client_type: &str,
    billing: &BillingTarget,
    raw_batch_id: &str,
    output_file_id: &str,
    usage_request: Option<&Arc<aisix_obs::UsageRequest>>,
) -> Result<(), String> {
    let provider_key = &billing.pk_entry.value;
    let pk_id = &billing.pk_entry.id;
    let url = match billing.adapter {
        Adapter::AzureOpenai => {
            let base = aisix_provider_azure_openai::AzureUpstreamRef::api_base_url(
                provider_key.api_base.as_deref(),
            )
            .map_err(|e| e.to_string())?;
            azure_jobs_url(
                &base,
                provider_key.api_version.as_deref(),
                &format!("/files/{output_file_id}/content"),
                &billing.version_query,
            )
        }
        _ => {
            let base =
                crate::dispatch::resolve_base_url(provider_key).map_err(|e| e.to_string())?;
            crate::dispatch::build_openai_url(&base, &format!("/files/{output_file_id}/content"))
        }
    };

    let mut headers = HeaderMap::new();
    insert_account_headers(
        &mut headers,
        billing.adapter,
        &billing.secret,
        &billing.extra_headers,
        &billing.forwarded_client,
        Some(BATCH_ATTRIBUTION_TIMEOUT),
    )
    .await
    .map_err(|e| e.to_string())?;
    let resp = crate::http_client::client_for(provider_key.upstream_connection().as_ref())
        .get(&url)
        .timeout(BATCH_ATTRIBUTION_TIMEOUT)
        .headers(headers)
        .send()
        .await
        .map_err(|e| aisix_gateway::transport_error_message(&e))?;
    if !resp.status().is_success() {
        return Err(format!("output file download returned {}", resp.status()));
    }

    // Aggregate per provider-billed model (`response.body.model`).
    #[derive(Default)]
    struct Agg {
        prompt: u64,
        completion: u64,
        cached: u64,
        modality: aisix_gateway::ModalityTokens,
        total: crate::usage_attr::ReportedTotalSum,
        lines: u64,
        service_tier: TierAgreement,
    }
    let mut per_model: std::collections::BTreeMap<String, Agg> = Default::default();
    crate::batch_lines::for_each_line(resp.bytes_stream(), |line| {
        let next = std::ops::ControlFlow::<()>::Continue(());
        let Ok(v) = serde_json::from_slice::<Value>(line) else {
            return next;
        };
        let resp_body = &v["response"]["body"];
        let usage = &resp_body["usage"];
        // A line has the shape of the endpoint it ran on: the Responses API
        // names input and output what the others name prompt and completion.
        let (input, output) =
            if usage["prompt_tokens"].is_u64() || usage["completion_tokens"].is_u64() {
                ("prompt", "completion")
            } else {
                ("input", "output")
            };
        let count = |side: &str| usage[format!("{side}_tokens")].as_u64().unwrap_or(0);
        let details = |side: &str| usage.get(format!("{side}_tokens_details"));
        let prompt = count(input);
        let completion = count(output);
        let cached = details(input)
            .and_then(|d| d["cached_tokens"].as_u64())
            .unwrap_or(0);
        if prompt == 0 && completion == 0 {
            return next; // errored line or embeddings-shape without usage
        }
        let model = resp_body["model"].as_str().unwrap_or("").to_string();
        let agg = per_model.entry(model).or_default();
        agg.prompt += prompt;
        agg.completion += completion;
        agg.cached += cached;
        // Lines that counted nothing were skipped above.
        agg.total.add(usage, true);
        agg.modality =
            agg.modality
                .saturating_add(&aisix_gateway::ModalityTokens::from_openai_details(
                    details(input),
                    details(output),
                ));
        agg.lines += 1;
        agg.service_tier.observe(resp_body["service_tier"].as_str());
        next
    })
    .await
    .map_err(|e| aisix_gateway::transport_error_message(&e))?;

    if per_model.is_empty() {
        tracing::info!(batch_id = %raw_batch_id, "batch output contained no usage lines");
        return Ok(());
    }

    let snap = state.snapshot.load();
    let pk = crate::usage_attr::ResolvedPk::resolve(&snap, pk_id);
    // Same exporter set for every model slice of one batch.
    let exporters = crate::usage_attr::live_exporters(state, &snap);
    let multi = per_model.len() > 1;
    for (idx, (provider_model, agg)) in per_model.iter().enumerate() {
        let request_id = batch_attribution_request_id(raw_batch_id, idx, multi);
        let mut event = UsageEvent {
            // NO-GUARDRAIL-CHAIN: a retroactive billing row for work the
            // provider did inside a batch. There is no request here, so no
            // chain was ever resolved and nothing could have been bypassed.
            request_id,
            usage_request: usage_request.cloned(),
            occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
            model_id: billing.model_id.clone(),
            api_key_id: api_key_id.to_string(),
            requested_model: billing.display_name.clone(),
            // A batch dispatches to one direct model, which is the entry
            // its caller addressed. Taken from the batch's own record, not
            // looked up by name: the poll runs long after the request, and
            // the model may have been renamed since.
            requested_model_id: billing.model_id.clone(),
            prompt_tokens: agg.prompt.min(u32::MAX as u64) as u32,
            completion_tokens: agg.completion.min(u32::MAX as u64) as u32,
            total_tokens: agg.total.recorded(),
            cached_prompt_tokens: agg.cached.min(u32::MAX as u64) as u32,
            modality_tokens: agg.modality,
            status_code: 200,
            provider_model_version: provider_model.clone(),
            // This path bypasses the emission chokepoint, so the bound it
            // applies is applied here.
            service_tier: agg
                .service_tier
                .agreed()
                .map(|t| crate::chat::sanitize_tag(t.to_owned()))
                .filter(|t| !t.is_empty()),
            inbound_protocol: "batch".to_string(),
            // Set here rather than by the emit chokepoint: this path
            // deliberately bypasses it (no live request, so no trace
            // bundle), and both labels still come from one constant.
            operation: crate::operation::BATCH_COMPLETION.operation.to_string(),
            // Each slice has its own request id, so each is its own last row.
            is_final_attempt: true,
            request_headers: request_headers.clone(),
            client_type: client_type.to_owned(),
            ..Default::default()
        };
        crate::usage_attr::apply_pk_telemetry(&mut event, &pk);
        resource_tags.stamp(&mut event);
        // Attribution names the batch's creator — the same key the event's
        // api_key_id already reflects.
        crate::usage_attr::apply_caller_identity(&mut event, None, caller);
        if let Some(jwt) = jwt {
            crate::usage_attr::apply_jwt_identity(
                &mut event,
                &jwt.subject,
                &jwt.provider,
                jwt.claim_mapping.as_deref(),
            );
        }
        let usage_model =
            crate::usage_attr::usage_event_model_label(&snap, &event.requested_model).into_owned();
        state.usage_sink.try_emit(
            crate::operation::BATCH_COMPLETION.handler,
            event.clone(),
            crate::usage_attr::usage_event_labels(&usage_model, &pk),
        );
        // A background poll attributes usage after the fact — there is no
        // live request and therefore no trace bundle; the exporter falls
        // back to the legacy flat span (AISIX-Cloud#1279).
        let facts = std::sync::Arc::new(aisix_obs::SpanFacts {
            upstream: crate::span_facts::upstream_facts(&snap, &event, pk_id, false),
            ..Default::default()
        });
        state.otlp_fan_out.fan_out(
            &std::sync::Arc::new(event),
            None,
            None,
            Some(&facts),
            exporters.iter().map(std::sync::Arc::as_ref),
        );
        tracing::info!(
            batch_id = %raw_batch_id,
            provider_model = %provider_model,
            prompt_tokens = agg.prompt,
            completion_tokens = agg.completion,
            lines = agg.lines,
            "attributed batch usage",
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_core::resource::ResourceEntry;
    use aisix_core::snapshot::SnapshotHandle;
    use aisix_core::{AisixSnapshot, ApiKey, Model, ProxyConfig};
    use aisix_gateway::Hub;
    use aisix_obs::{UsageEvent as ObsUsageEvent, UsageSink};
    use axum::body::to_bytes;
    use axum::http::{Request, StatusCode};
    use std::sync::Arc;
    use tower::ServiceExt;
    use wiremock::matchers::{method as wm_method, path, query_param};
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

    const PK_A: &str = "11111111-1111-1111-1111-11111111111a";
    const PK_B: &str = "11111111-1111-1111-1111-11111111111b";

    fn openai_pk(id: &str, api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"pk-{id}","api_key":"sk-up-{id}","api_base":"{api_base}","provider":"openai","adapter":"openai"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(id, pk, 1)
    }

    fn azure_pk(id: &str, api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"pk-az","api_key":"az-secret","api_base":"{api_base}","provider":"azure-openai","adapter":"azure-openai"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(id, pk, 1)
    }

    fn anthropic_pk(id: &str, api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let json = format!(
            r#"{{"display_name":"pk-ant","api_key":"sk-ant","api_base":"{api_base}","provider":"anthropic","adapter":"anthropic"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(id, pk, 1)
    }

    fn model(entry_id: &str, name: &str, pk_id: &str) -> ResourceEntry<Model> {
        let json = format!(
            r#"{{"display_name":"{name}","provider":"openai","model_name":"gpt-4o","provider_key_id":"{pk_id}"}}"#
        );
        let m: Model = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(entry_id, m, 1)
    }

    fn apikey_entry(allowed: &[&str]) -> ResourceEntry<ApiKey> {
        let json = format!(
            r#"{{"key_hash":"8b6712790a2089c67aa97a2d80022df18cc65c7814350e33baebe79aab508891","allowed_models":{}}}"#,
            serde_json::to_string(&allowed).unwrap()
        );
        let k: ApiKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("k-1", k, 1)
    }

    const TEST_SIGNING_SECRET: &str = "jobs-unit-test-signing-secret-0123456789";

    fn test_state(snap: AisixSnapshot) -> crate::ProxyState {
        let hub = Arc::new(Hub::new());
        let handle = SnapshotHandle::new(snap);
        crate::ProxyState::new(handle, hub, &cfg())
            .without_cache()
            .with_id_signing_key(Some(TEST_SIGNING_SECRET.to_string().into()))
    }

    fn build_app(snap: AisixSnapshot) -> axum::Router {
        crate::build_router(test_state(snap))
    }

    fn signer() -> IdSigner {
        IdSigner::new(TEST_SIGNING_SECRET.as_bytes())
    }

    fn recorded(model: &str) -> JobModel {
        JobModel {
            name: model.into(),
            id: None,
        }
    }

    /// An id the gateway would have handed key `k-1` ([`apikey_entry`]).
    fn signed(raw: &str, model: &str) -> String {
        signer().sign_id(
            raw,
            &recorded(model),
            &Owner {
                key_id: "k-1".into(),
                team_id: None,
                jwt: None,
            },
        )
    }

    fn opened(id: &str) -> Option<(String, String)> {
        signer().open_id(id).map(|o| (o.raw, o.model.name))
    }

    fn build_app_with_sink(
        snap: AisixSnapshot,
    ) -> (axum::Router, tokio::sync::mpsc::Receiver<ObsUsageEvent>) {
        let (tx, rx) = tokio::sync::mpsc::channel::<ObsUsageEvent>(32);
        let state = test_state(snap).with_usage_sink(UsageSink::new(tx));
        (crate::build_router(state), rx)
    }

    // ---- id codec ----

    #[test]
    fn a_batch_row_has_a_tier_only_when_every_line_agrees() {
        let fold = |lines: &[Option<&str>]| {
            let mut t = TierAgreement::default();
            for l in lines {
                t.observe(*l);
            }
            t.agreed().map(str::to_owned)
        };
        assert_eq!(fold(&[Some("flex"), Some("flex")]).as_deref(), Some("flex"));
        assert_eq!(fold(&[Some("flex"), Some("default")]), None);
        assert_eq!(fold(&[Some("flex"), None]), None);
        assert_eq!(fold(&[None, Some("flex")]), None);
        assert_eq!(fold(&[Some("")]), None);
        assert_eq!(fold(&[]), None);
    }

    #[test]
    fn batch_attribution_request_id_is_a_stable_uuid() {
        let single = batch_attribution_request_id("batch_1", 0, false);
        uuid::Uuid::parse_str(&single).expect("must be a UUID");
        assert_eq!(single, batch_attribution_request_id("batch_1", 0, false));
        // Multi-model slices and different batches get distinct ids.
        let s0 = batch_attribution_request_id("batch_1", 0, true);
        let s1 = batch_attribution_request_id("batch_1", 1, true);
        assert_ne!(s0, s1);
        assert_ne!(single, s0);
        assert_ne!(single, batch_attribution_request_id("batch_2", 0, false));
    }

    #[test]
    fn safe_upstream_id_rejects_path_and_query_injection() {
        assert!(require_safe_upstream_id("file-abc_1.2:3").is_ok());
        for bad in [
            "",
            "file/../../admin",
            "file?x=1",
            "file#frag",
            "file abc",
            "file&x=1",
            // Bare path-segment aliases: valid charset, but some
            // upstream routers normalise them into the parent path.
            ".",
            "..",
        ] {
            assert!(
                require_safe_upstream_id(bad).is_err(),
                "{bad:?} must be rejected"
            );
        }
    }

    // ---- files ----

    fn multipart_body(boundary: &str, model: Option<&str>) -> Vec<u8> {
        multipart_body_with_file(boundary, model, br#"{"custom_id":"r1"}"#)
    }

    /// [`multipart_body`] with the `file` part's bytes chosen by the
    /// caller, so a test can upload something that is not valid UTF-8.
    fn multipart_body_with_file(boundary: &str, model: Option<&str>, file: &[u8]) -> Vec<u8> {
        multipart_body_with_purpose(boundary, model, Some("batch"), file)
    }

    /// [`multipart_body_with_file`] with the declared `purpose` chosen by
    /// the caller — `None` omits the field entirely.
    fn multipart_body_with_purpose(
        boundary: &str,
        model: Option<&str>,
        purpose: Option<&str>,
        file: &[u8],
    ) -> Vec<u8> {
        let mut b = Vec::new();
        if let Some(m) = model {
            b.extend_from_slice(
                format!(
                    "--{boundary}\r\ncontent-disposition: form-data; name=\"model\"\r\n\r\n{m}\r\n"
                )
                .as_bytes(),
            );
        }
        if let Some(p) = purpose {
            b.extend_from_slice(
                format!(
                    "--{boundary}\r\ncontent-disposition: form-data; name=\"purpose\"\r\n\r\n{p}\r\n"
                )
                .as_bytes(),
            );
        }
        b.extend_from_slice(
            format!(
                "--{boundary}\r\ncontent-disposition: form-data; name=\"file\"; filename=\"input.jsonl\"\r\ncontent-type: application/jsonl\r\n\r\n"
            )
            .as_bytes(),
        );
        b.extend_from_slice(file);
        b.extend_from_slice(b"\r\n");
        b.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        b
    }

    #[tokio::test]
    async fn create_file_routes_by_form_model_and_encodes_response_id() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .and(path("/v1/files"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "file-abc",
                "object": "file",
                "purpose": "batch",
                "filename": "input.jsonl"
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let boundary = "XBOUNDARYX";
        let req = Request::builder()
            .method("POST")
            .uri("/v1/files")
            .header("authorization", "Bearer sk-caller")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(axum::body::Body::from(multipart_body(
                boundary,
                Some("jobs-a"),
            )))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        let got_id = v["id"].as_str().unwrap();
        assert_eq!(
            opened(got_id),
            Some(("file-abc".to_string(), "jobs-a".to_string())),
            "response id must embed the routing model"
        );

        // The gateway-only `model` form field must NOT reach the provider.
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        let body = String::from_utf8_lossy(&received[0].body);
        assert!(
            !body.contains("name=\"model\""),
            "routing field must be stripped from the upstream form; got: {body}"
        );
        assert!(body.contains("name=\"purpose\""), "purpose must forward");
        assert!(
            body.contains("filename=\"input.jsonl\""),
            "file part must forward"
        );
        // Upstream auth is the PK secret.
        assert_eq!(
            received[0]
                .headers
                .get("authorization")
                .and_then(|v| v.to_str().ok()),
            Some(format!("Bearer sk-up-{PK_A}").as_str())
        );
    }

    #[tokio::test]
    async fn file_content_relays_bytes_routed_by_the_signed_id() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .and(path("/v1/files/file-raw/content"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw("{\"custom_id\":\"r1\"}\n", "application/jsonl"),
            )
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let req = Request::builder()
            .method("GET")
            .uri(format!(
                "/v1/files/{}/content",
                signed("file-raw", "jobs-a")
            ))
            .header("authorization", "Bearer sk-caller")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(&bytes[..], b"{\"custom_id\":\"r1\"}\n");
    }

    // ---- batches ----

    #[tokio::test]
    async fn create_batch_decodes_input_file_id_and_routes_to_embedded_model() {
        // Two providers; the encoded file id names model B — the request
        // must land on upstream B with the RAW file id and no gateway
        // routing fields.
        let upstream_a = MockServer::builder().start().await;
        let upstream_b = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .and(path("/v1/batches"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "batch_777",
                "object": "batch",
                "status": "validating",
                "input_file_id": "file-realB"
            })))
            .mount(&upstream_b)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(openai_pk(PK_A, &upstream_a.uri()));
        snap.provider_keys
            .insert(openai_pk(PK_B, &upstream_b.uri()));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.models.insert(model("m-b", "jobs-b", PK_B));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let encoded = signed("file-realB", "jobs-b");
        let body = serde_json::json!({
            "input_file_id": encoded,
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h"
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/batches")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let received = upstream_b.received_requests().await.unwrap();
        assert_eq!(received.len(), 1, "request must land on upstream B");
        let sent: Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(sent["input_file_id"], "file-realB");
        assert!(sent.get("model").is_none(), "routing hints must not leak");

        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            opened(v["id"].as_str().unwrap()),
            Some(("batch_777".to_string(), "jobs-b".to_string()))
        );
        assert_eq!(
            opened(v["input_file_id"].as_str().unwrap()),
            Some(("file-realB".to_string(), "jobs-b".to_string()))
        );
        assert!(
            upstream_a.received_requests().await.unwrap().is_empty(),
            "upstream A must not be touched"
        );
    }

    #[test]
    fn azure_jobs_url_follows_the_key_api_version() {
        let b = "https://acme.openai.azure.com";
        assert_eq!(
            azure_jobs_url(b, None, "/files", ""),
            format!("{b}/openai/files?api-version={AZURE_JOBS_API_VERSION}")
        );
        assert_eq!(
            azure_jobs_url(b, Some("2025-03-01-preview"), "/batches", "after=b1"),
            format!("{b}/openai/batches?api-version=2025-03-01-preview&after=b1")
        );
        // The client's own api-version is the one sent.
        assert_eq!(
            azure_jobs_url(
                b,
                Some("2025-03-01-preview"),
                "/batches",
                "api-version=2024-10-21"
            ),
            format!("{b}/openai/batches?api-version=2024-10-21")
        );
        for v in ["v1", "preview", "latest"] {
            assert_eq!(
                azure_jobs_url(b, Some(v), "/fine_tuning/jobs", "api-version=2024-10-21"),
                format!("{b}/openai/v1/fine_tuning/jobs")
            );
        }
    }

    /// The detached output download for cost attribution takes the same
    /// route as the request that observed the batch complete.
    #[tokio::test]
    async fn azure_v1_batch_attribution_downloads_on_the_v1_route() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .and(path("/openai/v1/batches/batch_1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "batch_1",
                "object": "batch",
                "status": "completed",
                "input_file_id": "file-in",
                "output_file_id": "file-out"
            })))
            .mount(&upstream)
            .await;
        let line = serde_json::json!({
            "id": "batch_req_1",
            "custom_id": "r1",
            "response": {"status_code": 200, "body": {
                "model": "gpt-4o",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}
            }}
        });
        Mock::given(wm_method("GET"))
            .and(path("/openai/v1/files/file-out/content"))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(format!("{line}\n"), "application/jsonl"),
            )
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        let mut pk = azure_pk(PK_A, &upstream.uri());
        pk.value.api_version = Some("v1".into());
        snap.provider_keys.insert(pk);
        snap.models.insert(model("m-a", "jobs-az", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let (app, mut rx) = build_app_with_sink(snap);

        let encoded = signed("batch_1", "jobs-az");
        let resp = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/v1/batches/{encoded}"))
                    .header("authorization", "Bearer sk-caller")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let mut batch_event = false;
        for _ in 0..2 {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .expect("expected a usage event")
                .expect("sink closed");
            batch_event |= ev.inbound_protocol == "batch";
        }
        assert!(
            batch_event,
            "the attribution download must reach the v1 route"
        );
        for req in upstream.received_requests().await.unwrap() {
            assert_eq!(req.url.query(), None, "v1 route carries no api-version");
            assert_eq!(req.headers.get("api-key").unwrap(), "az-secret");
        }
    }

    #[tokio::test]
    async fn batch_attribution_downloads_from_the_base_the_retrieve_used() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .and(path("/v1/batches/batch_1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "batch_1",
                "object": "batch",
                "status": "completed",
                "input_file_id": "file-in",
                "output_file_id": "file-out"
            })))
            .mount(&upstream)
            .await;
        let line = serde_json::json!({
            "id": "batch_req_1",
            "custom_id": "r1",
            "response": {"status_code": 200, "body": {
                "model": "gpt-4o",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}
            }}
        });
        Mock::given(wm_method("GET"))
            .and(path("/v1/files/file-out/content"))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(format!("{line}\n"), "application/jsonl"),
            )
            .mount(&upstream)
            .await;

        // A pasted endpoint URL: the request routes strip the suffix.
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(
            PK_A,
            &format!("{}/v1/chat/completions", upstream.uri()),
        ));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let (app, mut rx) = build_app_with_sink(snap);

        let encoded = signed("batch_1", "jobs-a");
        let resp = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/v1/batches/{encoded}"))
                    .header("authorization", "Bearer sk-caller")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let mut batch_event = false;
        for _ in 0..2 {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .expect("expected a usage event")
                .expect("sink closed");
            batch_event |= ev.inbound_protocol == "batch";
        }
        assert!(
            batch_event,
            "the attribution download must reach the same base as the retrieve"
        );
    }

    /// The upstream billed the batch whether or not the guardrail lets its
    /// object through.
    #[tokio::test]
    async fn a_refused_batch_object_still_bills_the_batch() {
        let batch = serde_json::json!({
            "id": "batch_1",
            "object": "batch",
            "status": "completed",
            "output_file_id": "file-out",
            "metadata": {"note": "forbidden-term"}
        });
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .and(path("/v1/batches/batch_1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(batch))
            .mount(&upstream)
            .await;
        let line = serde_json::json!({"custom_id": "r1", "response": {"status_code": 200,
            "body": {"model": "gpt-4o", "usage": {"prompt_tokens": 10, "completion_tokens": 5}}}});
        Mock::given(wm_method("GET"))
            .and(path("/v1/files/file-out/content"))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(format!("{line}\n"), "application/jsonl"),
            )
            .mount(&upstream)
            .await;
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        seed_blocking_output_guardrail(&snap);
        let (app, mut rx) = build_app_with_sink(snap);

        let req = Request::builder()
            .uri(format!("/v1/batches/{}", signed("batch_1", "jobs-a")))
            .header("authorization", "Bearer sk-caller")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let billed = loop {
            let event = tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .expect("the batch's usage event")
                .expect("sink closed");
            if event.inbound_protocol == "batch" {
                break event;
            }
        };
        assert_eq!((billed.prompt_tokens, billed.completion_tokens), (10, 5));
    }

    #[tokio::test]
    async fn completed_batch_retrieve_attributes_usage_once() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .and(path("/v1/batches/batch_1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "batch_1",
                "object": "batch",
                "status": "completed",
                "input_file_id": "file-in",
                "output_file_id": "file-out"
            })))
            .mount(&upstream)
            .await;
        let line1 = serde_json::json!({
            "id": "batch_req_1",
            "custom_id": "r1",
            "response": {"status_code": 200, "body": {
                "model": "gpt-4o-2024-08-06",
                "service_tier": "default",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                           "prompt_tokens_details": {"cached_tokens": 2}}
            }}
        });
        let line2 = serde_json::json!({
            "id": "batch_req_2",
            "custom_id": "r2",
            "response": {"status_code": 200, "body": {
                "model": "gpt-4o-2024-08-06",
                "service_tier": "default",
                "usage": {"prompt_tokens": 7, "completion_tokens": 3}
            }}
        });
        Mock::given(wm_method("GET"))
            .and(path("/v1/files/file-out/content"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw(format!("{line1}\n{line2}\n"), "application/jsonl"),
            )
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let (app, mut rx) = build_app_with_sink(snap);

        let encoded = signed("batch_1", "jobs-a");
        let mk_req = || {
            Request::builder()
                .method("GET")
                .uri(format!("/v1/batches/{encoded}"))
                .header("authorization", "Bearer sk-caller")
                .body(axum::body::Body::empty())
                .unwrap()
        };

        let resp = app.clone().oneshot(mk_req()).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        // Response ids re-encoded for the caller.
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            opened(v["output_file_id"].as_str().unwrap()),
            Some(("file-out".to_string(), "jobs-a".to_string()))
        );

        // Two events expected: the zero-token management event plus ONE
        // aggregated batch event from the detached attribution task.
        let mut mgmt = 0u32;
        let mut agg: Option<ObsUsageEvent> = None;
        for _ in 0..2 {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .expect("expected a usage event")
                .expect("sink closed");
            if ev.inbound_protocol == "batch" {
                agg = Some(ev);
            } else {
                assert_eq!(ev.provider_key_id, PK_A);
                mgmt += 1;
            }
        }
        assert_eq!(mgmt, 1);
        let agg = agg.expect("aggregated batch event must be emitted");
        // cp-api accepts any visible-ASCII request_id since
        // AISIX-Cloud#1288, so this is no longer a wire constraint — but a
        // synthesised batch id has no caller behind it to correlate with,
        // and minting a UUID keeps it distinguishable from a caller's own
        // id in /logs. It must also stay deterministic for re-emission.
        uuid::Uuid::parse_str(&agg.request_id)
            .expect("batch attribution request_id must be a UUID");
        assert_eq!(
            agg.request_id,
            batch_attribution_request_id("batch_1", 0, false)
        );
        assert!(agg.is_final_attempt, "a batch row stands for itself");
        assert!(agg.provider_key_id.is_empty());
        assert_eq!(agg.prompt_tokens, 17);
        assert_eq!(agg.completion_tokens, 8);
        assert_eq!(agg.cached_prompt_tokens, 2);
        assert_eq!(agg.provider_model_version, "gpt-4o-2024-08-06");
        // Every line of the row reported the same tier.
        assert_eq!(agg.service_tier.as_deref(), Some("default"));
        assert_eq!(agg.requested_model, "jobs-a");

        // Every later retrieve: management event only — this process
        // attributes a batch once for as long as it runs.
        for _ in 0..3 {
            let resp = app.clone().oneshot(mk_req()).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .expect("management event expected")
                .expect("sink closed");
            assert_ne!(ev.inbound_protocol, "batch");
            tokio::time::sleep(Duration::from_millis(300)).await;
            assert!(
                rx.try_recv().is_err(),
                "no second aggregated event for the same batch"
            );
        }
    }

    // ---- fine-tuning ----

    #[tokio::test]
    async fn ft_create_routes_by_training_file_and_reencodes_ids() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .and(path("/v1/fine_tuning/jobs"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "ftjob-9",
                "object": "fine_tuning.job",
                "model": "gpt-4o-mini-2024-07-18",
                "training_file": "file-train",
                "result_files": ["file-res"]
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let body = serde_json::json!({
            // The provider BASE model forwards verbatim; routing rides the
            // encoded training_file id.
            "model": "gpt-4o-mini-2024-07-18",
            "training_file": signed("file-train", "jobs-a"),
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/fine_tuning/jobs")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let received = upstream.received_requests().await.unwrap();
        let sent: Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(sent["training_file"], "file-train");
        assert_eq!(
            sent["model"], "gpt-4o-mini-2024-07-18",
            "FT base model must forward verbatim"
        );

        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            opened(v["id"].as_str().unwrap()),
            Some(("ftjob-9".to_string(), "jobs-a".to_string()))
        );
        assert_eq!(
            opened(v["result_files"][0].as_str().unwrap()),
            Some(("file-res".to_string(), "jobs-a".to_string()))
        );
    }

    // ---- azure ----

    #[tokio::test]
    async fn azure_adapter_uses_api_key_header_and_resource_scoped_path() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .and(path("/openai/batches/batch_az"))
            .and(query_param("api-version", AZURE_JOBS_API_VERSION))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "batch_az",
                "object": "batch",
                "status": "in_progress"
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(azure_pk(PK_A, &upstream.uri()));
        let m_json = format!(
            r#"{{"display_name":"jobs-az","provider":"azure-openai","model_name":"gpt-4o","provider_key_id":"{PK_A}"}}"#
        );
        let m: Model = serde_json::from_str(&m_json).unwrap();
        snap.models.insert(ResourceEntry::new("m-az", m, 1));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let encoded = signed("batch_az", "jobs-az");
        let req = Request::builder()
            .method("GET")
            .uri(format!("/v1/batches/{encoded}"))
            .header("authorization", "Bearer sk-caller")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        assert_eq!(
            received[0]
                .headers
                .get("api-key")
                .and_then(|v| v.to_str().ok()),
            Some("az-secret"),
            "azure auth is the api-key header"
        );
        assert!(
            !received[0].headers.contains_key("authorization"),
            "no Bearer header on the azure wire"
        );
    }

    #[tokio::test]
    async fn azure_v1_key_sends_no_api_version_not_even_the_callers() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .and(path("/openai/v1/fine_tuning/jobs"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"object": "list", "data": []})),
            )
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        let mut pk = azure_pk(PK_A, &upstream.uri());
        pk.value.api_version = Some("v1".into());
        snap.provider_keys.insert(pk);
        snap.models.insert(model("m-az", "jobs-az", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let req = Request::builder()
            .method("GET")
            .uri("/v1/fine_tuning/jobs?model=jobs-az&api-version=2024-10-21&suffix=x")
            .header("authorization", "Bearer sk-caller")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        assert_eq!(received[0].url.query(), Some("suffix=x&limit=100"));
    }

    // ---- owner metadata per provider path ----

    /// What a list can be scoped by follows each provider path's contract:
    /// a path whose create request defines no `metadata` gets none written
    /// and its list is refused, before anything reaches the upstream.
    #[tokio::test]
    async fn owner_metadata_follows_each_provider_paths_contract() {
        let upstream = MockServer::builder().start().await;
        for route in [
            "/v1/batches",
            "/v1/fine_tuning/jobs",
            "/openai/batches",
            "/openai/fine_tuning/jobs",
            "/openai/v1/batches",
            "/openai/v1/fine_tuning/jobs",
        ] {
            Mock::given(wm_method("POST"))
                .and(path(route))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(serde_json::json!({"id": "obj_1", "status": "queued"})),
                )
                .mount(&upstream)
                .await;
            Mock::given(wm_method("GET"))
                .and(path(route))
                .respond_with(ResponseTemplate::new(200).set_body_json(
                    serde_json::json!({"object": "list", "data": [], "has_more": false}),
                ))
                .mount(&upstream)
                .await;
        }
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.provider_keys.insert(azure_pk(PK_B, &upstream.uri()));
        let mut az_v1 = azure_pk("11111111-1111-1111-1111-11111111111c", &upstream.uri());
        az_v1.value.api_version = Some("v1".into());
        snap.provider_keys.insert(az_v1);
        snap.models.insert(model("m-oa", "jobs-oa", PK_A));
        snap.models.insert(model("m-azd", "jobs-az-dated", PK_B));
        snap.models.insert(model(
            "m-azv1",
            "jobs-az-v1",
            "11111111-1111-1111-1111-11111111111c",
        ));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        // (model, batches carry metadata, fine-tuning jobs carry metadata)
        let cases = [
            ("jobs-oa", true, true),
            ("jobs-az-dated", true, false),
            ("jobs-az-v1", false, true),
        ];
        for (model_name, batch_meta, ft_meta) in cases {
            for (create, list, body, carried) in [
                (
                    "/v1/batches",
                    "/v1/batches",
                    serde_json::json!({
                        "input_file_id": signed("file-in", model_name),
                        "endpoint": "/v1/chat/completions",
                        "completion_window": "24h",
                    }),
                    batch_meta,
                ),
                (
                    "/v1/fine_tuning/jobs",
                    "/v1/fine_tuning/jobs",
                    serde_json::json!({
                        "model": "gpt-4o-mini-2024-07-18",
                        "training_file": signed("file-in", model_name),
                    }),
                    ft_meta,
                ),
            ] {
                let before = upstream.received_requests().await.unwrap().len();
                let resp = app
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri(create)
                            .header("authorization", "Bearer sk-caller")
                            .header("content-type", "application/json")
                            .body(axum::body::Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(resp.status(), StatusCode::OK, "{model_name} {create}");
                let received = upstream.received_requests().await.unwrap();
                let sent: Value = serde_json::from_slice(&received[before].body).unwrap();
                assert_eq!(
                    sent["metadata"][OWNER_METADATA_KEY].is_string(),
                    carried,
                    "{model_name} {create}: {sent}"
                );

                let resp = app
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("GET")
                            .uri(format!("{list}?model={model_name}"))
                            .header("authorization", "Bearer sk-caller")
                            .body(axum::body::Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                if carried {
                    assert_eq!(resp.status(), StatusCode::OK, "{model_name} {list}");
                    let received = upstream.received_requests().await.unwrap();
                    assert_eq!(received.len(), before + 2, "{model_name} {list}");
                    let expected = match model_name {
                        "jobs-oa" => list.to_string(),
                        "jobs-az-dated" => format!("/openai{}", list.trim_start_matches("/v1")),
                        _ => format!("/openai{list}"),
                    };
                    assert_eq!(received[before + 1].url.path(), expected, "{model_name}");
                } else {
                    assert_eq!(resp.status(), StatusCode::FORBIDDEN, "{model_name} {list}");
                    assert_eq!(
                        upstream.received_requests().await.unwrap().len(),
                        before + 1,
                        "a refused list reaches no upstream"
                    );
                }
            }
        }
    }

    /// A list that spends its scan budget on other keys' entries still
    /// hands the caller a position to resume from, and only the caller.
    #[tokio::test]
    async fn a_list_out_of_scan_budget_returns_a_resumable_cursor() {
        let upstream = MockServer::builder().start().await;
        let foreign: Vec<Value> = (0..100)
            .map(|i| serde_json::json!({"id": format!("batch_f{i}"), "object": "batch", "metadata": null}))
            .collect();
        Mock::given(wm_method("GET"))
            .and(path("/v1/batches"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "list", "data": foreign, "first_id": "batch_f0",
                "last_id": "batch_f99", "has_more": true
            })))
            .mount(&upstream)
            .await;
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);
        let get = |uri: String| {
            Request::builder()
                .method("GET")
                .uri(uri)
                .header("authorization", "Bearer sk-caller")
                .body(axum::body::Body::empty())
                .unwrap()
        };

        let resp = app
            .clone()
            .oneshot(get("/v1/batches?model=jobs-a".into()))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v: Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await.unwrap()).unwrap();
        assert_eq!(v["data"], serde_json::json!([]));
        assert_eq!(v["has_more"], true);
        let cursor = v["last_id"].as_str().expect("a cursor").to_string();
        assert!(!cursor.contains("batch_f99"), "the cursor is not a raw id");
        assert_eq!(
            upstream.received_requests().await.unwrap().len(),
            MAX_LIST_PAGES
        );

        // The caller's own batch lies just past where the scan stopped.
        let mine = signer().sign_owner(
            &recorded("jobs-a"),
            &Owner {
                key_id: "k-1".into(),
                team_id: None,
                jwt: None,
            },
        );
        Mock::given(wm_method("GET"))
            .and(path("/v1/batches"))
            .and(query_param("after", "batch_f99"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "list", "has_more": false,
                "data": [{"id": "batch_mine", "object": "batch", "metadata": {"aisix_owner": mine}}],
            })))
            .with_priority(1)
            .mount(&upstream)
            .await;
        let resp = app
            .clone()
            .oneshot(get(format!("/v1/batches?model=jobs-a&after={cursor}")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v: Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await.unwrap()).unwrap();
        let data = v["data"].as_array().unwrap();
        assert_eq!(data.len(), 1, "{v}");
        assert_eq!(
            opened(data[0]["id"].as_str().unwrap()),
            Some(("batch_mine".to_string(), "jobs-a".to_string()))
        );
        let received = upstream.received_requests().await.unwrap();
        assert_eq!(
            received[MAX_LIST_PAGES].url.query(),
            Some("limit=100&after=batch_f99"),
            "the next scan resumes where the last one stopped"
        );

        // A cursor is no object id.
        let resp = app
            .clone()
            .oneshot(get(format!("/v1/batches/{cursor}")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        // A malformed limit is refused rather than guessed.
        let resp = app
            .oneshot(get("/v1/batches?model=jobs-a&limit=abc".into()))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    /// A fine-tuning job's files must live on one provider account.
    #[tokio::test]
    async fn a_validation_file_from_another_account_is_refused() {
        let upstream = MockServer::builder().start().await;
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.provider_keys.insert(openai_pk(PK_B, &upstream.uri()));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.models.insert(model("m-b", "jobs-b", PK_B));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "gpt-4o-mini-2024-07-18",
            "training_file": signed("file-train", "jobs-a"),
            "validation_file": signed("file-val", "jobs-b"),
        });
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/fine_tuning/jobs")
                    .header("authorization", "Bearer sk-caller")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert!(upstream.received_requests().await.unwrap().is_empty());
    }

    /// Two provider-key rows on one account (same endpoint and credential)
    /// may carry a job's two files.
    #[tokio::test]
    async fn a_validation_file_from_another_row_of_the_same_account_is_accepted() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .and(path("/v1/fine_tuning/jobs"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"id": "ft1"})),
            )
            .mount(&upstream)
            .await;
        let snap = AisixSnapshot::new();
        let mut twin = openai_pk(PK_B, &upstream.uri());
        twin.value.api_key = openai_pk(PK_A, &upstream.uri()).value.api_key;
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.provider_keys.insert(twin);
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.models.insert(model("m-b", "jobs-b", PK_B));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);
        let body = serde_json::json!({
            "model": "gpt-4o-mini-2024-07-18",
            "training_file": signed("file-train", "jobs-a"),
            "validation_file": signed("file-val", "jobs-b"),
        });
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/fine_tuning/jobs")
                    .header("authorization", "Bearer sk-caller")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let sent: Value =
            serde_json::from_slice(&upstream.received_requests().await.unwrap()[0].body).unwrap();
        assert_eq!(sent["validation_file"], "file-val");
    }

    /// The owner token takes a metadata slot: a create already using every
    /// slot the provider allows is refused with a reason, not sent to fail.
    #[tokio::test]
    async fn a_create_with_full_metadata_is_refused_before_the_upstream() {
        let upstream = MockServer::builder().start().await;
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);
        // Fifteen caller pairs leave the gateway its slot.
        Mock::given(wm_method("POST"))
            .and(path("/v1/batches"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"id": "b1"})))
            .mount(&upstream)
            .await;
        let fifteen: serde_json::Map<String, Value> = (0..15)
            .map(|i| (format!("k{i}"), Value::from("v")))
            .collect();
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/batches")
                    .header("authorization", "Bearer sk-caller")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(
                        serde_json::json!({
                            "input_file_id": signed("file-in", "jobs-a"),
                            "endpoint": "/v1/chat/completions",
                            "completion_window": "24h",
                            "metadata": fifteen,
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let sent: Value =
            serde_json::from_slice(&upstream.received_requests().await.unwrap()[0].body).unwrap();
        assert_eq!(sent["metadata"].as_object().unwrap().len(), 16);
        let before = upstream.received_requests().await.unwrap().len();

        let metadata: serde_json::Map<String, Value> = (0..16)
            .map(|i| (format!("k{i}"), Value::from("v")))
            .collect();
        let body = serde_json::json!({
            "input_file_id": signed("file-in", "jobs-a"),
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "metadata": metadata,
        });
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/batches")
                    .header("authorization", "Bearer sk-caller")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(upstream.received_requests().await.unwrap().len(), before);
    }

    /// A key naming only its provider is an OpenAI key, and the upstream's
    /// `Retry-After` reaches the caller on both kinds of relay.
    #[tokio::test]
    async fn a_rate_limited_job_call_keeps_the_retry_after() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", "17")
                    .set_body_json(serde_json::json!({
                        "error": {"message": "slow down", "type": "rate_limit_error"}
                    })),
            )
            .expect(2)
            .mount(&upstream)
            .await;
        let snap = AisixSnapshot::new();
        let key: aisix_core::ProviderKey = serde_json::from_value(serde_json::json!({
            "display_name": "pk", "api_key": "sk-up", "provider": "openai",
            "api_base": upstream.uri()
        }))
        .unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_A, key, 1));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        for uri in [
            format!("/v1/batches/{}", signed("batch_1", "jobs-a")),
            format!("/v1/files/{}/content", signed("file-1", "jobs-a")),
        ] {
            let req = Request::builder()
                .method("GET")
                .uri(&uri)
                .header("authorization", "Bearer sk-caller")
                .body(axum::body::Body::empty())
                .unwrap();
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS, "{uri}");
            assert_eq!(resp.headers()["retry-after"], "17", "{uri}");
        }
    }

    // ---- guards ----

    #[tokio::test]
    async fn unsupported_adapter_is_rejected_with_400() {
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(anthropic_pk(PK_A, "http://unused"));
        let m_json = format!(
            r#"{{"display_name":"claude","provider":"anthropic","model_name":"claude-3-5-haiku-20241022","provider_key_id":"{PK_A}"}}"#
        );
        let m: Model = serde_json::from_str(&m_json).unwrap();
        snap.models.insert(ResourceEntry::new("m-ant", m, 1));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let req = Request::builder()
            .method("GET")
            .uri(format!("/v1/batches/{}", signed("batch_1", "claude")))
            .header("authorization", "Bearer sk-caller")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("not supported"),
            "clear unsupported-provider message expected, got {v}"
        );
    }

    #[tokio::test]
    async fn model_acl_is_enforced() {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, "http://unused"));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["something-else"]));
        let app = build_app(snap);

        let req = Request::builder()
            .method("GET")
            .uri(format!("/v1/batches/{}", signed("batch_1", "jobs-a")))
            .header("authorization", "Bearer sk-caller")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn no_default_model_yields_clear_400() {
        // Only an anthropic model exists — the default-target scan must
        // fail with the actionable message, not a panic or 404.
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(anthropic_pk(PK_A, "http://unused"));
        let m_json = format!(
            r#"{{"display_name":"claude","provider":"anthropic","model_name":"claude-3-5-haiku-20241022","provider_key_id":"{PK_A}"}}"#
        );
        let m: Model = serde_json::from_str(&m_json).unwrap();
        snap.models.insert(ResourceEntry::new("m-ant", m, 1));
        snap.apikeys.insert(apikey_entry(&["*"]));
        let app = build_app(snap);

        let req = Request::builder()
            .method("GET")
            .uri("/v1/batches")
            .header("authorization", "Bearer sk-caller")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("no model specified"),
            "got {v}"
        );
    }

    /// GBK bytes for 你好 inside an otherwise well-formed JSONL line.
    /// `0xC4` opens a two-byte sequence and `0xE3` is not a continuation
    /// byte, so the blob does not decode as UTF-8. It also carries
    /// `custom_id`, the literal [`seed_blocking_input_guardrail`] blocks
    /// on, so one upload exercises both ways a scan of the whole blob
    /// could stop it.
    const BLOB_UPLOAD: &[u8] = b"{\"custom_id\":\"r1\",\"note\":\"\xc4\xe3\xba\xc3\"}";

    /// A fail-closed input row matching `custom_id`, which every request
    /// fixture below carries. The files surface must forward regardless;
    /// `a_batch_create_is_still_screened` is what proves the literal still
    /// matches, so a pattern that quietly stopped matching cannot turn the
    /// forwarding assertions into tautologies.
    fn seed_blocking_input_guardrail(snap: &AisixSnapshot) {
        let g: aisix_core::Guardrail = serde_json::from_str(
            r#"{"name":"blocks-a-term","enabled":true,"hook_point":"input","fail_open":false,"kind":"keyword","patterns":[{"kind":"literal","value":"custom_id"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(
            snap,
            aisix_core::resource::ResourceEntry::new("g-in", g, 1),
        );
    }

    /// The response-side counterpart, matching `forbidden-term`, which
    /// every response fixture below carries.
    /// `a_fine_tuning_job_read_is_still_screened` pins that it matches.
    fn seed_blocking_output_guardrail(snap: &AisixSnapshot) {
        let g: aisix_core::Guardrail = serde_json::from_str(
            r#"{"name":"blocks-a-term","enabled":true,"hook_point":"output","fail_open":false,"kind":"keyword","patterns":[{"kind":"literal","value":"forbidden-term"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(
            snap,
            aisix_core::resource::ResourceEntry::new("g-out", g, 1),
        );
    }

    fn upload_request_with_purpose(
        boundary: &str,
        purpose: Option<&str>,
        file: &[u8],
    ) -> Request<axum::body::Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/files")
            .header("authorization", "Bearer sk-caller")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(axum::body::Body::from(multipart_body_with_purpose(
                boundary,
                Some("jobs-a"),
                purpose,
                file,
            )))
            .unwrap()
    }

    fn files_upstream_mock() -> Mock {
        Mock::given(wm_method("POST"))
            .and(path("/v1/files"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "file-abc",
                "object": "file",
                "purpose": "batch",
                "filename": "forbidden-term.jsonl"
            })))
    }

    /// An upload reaches the provider whatever the chain says, under every
    /// class of declared `purpose`: one whose payload is contractually
    /// JSONL, one that legitimately carries binary, and none at all. The
    /// fixture is both undecodable AND a policy hit, so each leg covers
    /// the two ways a whole-blob scan used to stop an upload.
    ///
    /// The usage event must not claim a bypass either: nothing offered to
    /// screen this request, which is not the same as a check that ran and
    /// was let past.
    #[tokio::test]
    async fn an_upload_is_forwarded_under_every_purpose_class() {
        for purpose in [Some("batch"), Some("assistants"), None] {
            let upstream = MockServer::builder().start().await;
            files_upstream_mock().expect(1).mount(&upstream).await;

            let snap = AisixSnapshot::new();
            snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
            snap.models.insert(model("m-a", "jobs-a", PK_A));
            snap.apikeys.insert(apikey_entry(&["*"]));
            seed_blocking_input_guardrail(&snap);
            let (app, mut rx) = build_app_with_sink(snap);

            let resp = app
                .oneshot(upload_request_with_purpose(
                    "XBOUNDARYX",
                    purpose,
                    BLOB_UPLOAD,
                ))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "purpose {purpose:?}");

            let received = upstream.received_requests().await.unwrap();
            assert_eq!(received.len(), 1, "purpose {purpose:?}");
            assert!(
                received[0]
                    .body
                    .windows(BLOB_UPLOAD.len())
                    .any(|w| w == BLOB_UPLOAD),
                "purpose {purpose:?}: the original bytes must forward byte-for-byte"
            );

            let ev = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
                .await
                .expect("/v1/files must emit a usage event")
                .expect("channel open");
            assert!(
                ev.guardrail_enforced_hits.is_empty(),
                "purpose {purpose:?}: {ev:?}"
            );
            assert_eq!(
                ev.guardrail_bypassed_reason, "",
                "purpose {purpose:?}: nothing offered to screen this request, \
                 so nothing was bypassed: {ev:?}"
            );
        }
    }

    /// The upload's response is relayed too. The row matches `input.jsonl`,
    /// which the provider echoes back as the stored file's `filename`.
    #[tokio::test]
    async fn an_upload_response_is_relayed_past_a_blocking_output_row() {
        let upstream = MockServer::builder().start().await;
        files_upstream_mock().expect(1).mount(&upstream).await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        seed_blocking_output_guardrail(&snap);
        let app = build_app(snap);

        let resp = app
            .oneshot(upload_request_with_purpose(
                "XBOUNDARYX",
                Some("batch"),
                br#"{"custom_id":"r1"}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["filename"], "forbidden-term.jsonl");
    }

    /// And a download: `GET /v1/files/{id}/content` relays the provider's
    /// bytes verbatim, matching row or not.
    #[tokio::test]
    async fn a_file_download_is_relayed_past_a_blocking_output_row() {
        const STORED: &[u8] = b"{\"custom_id\":\"r1\",\"note\":\"forbidden-term\"}\n";

        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .and(path("/v1/files/file-abc/content"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(STORED))
            .expect(1)
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        seed_blocking_output_guardrail(&snap);
        let app = build_app(snap);

        let req = Request::builder()
            .method("GET")
            .uri(format!(
                "/v1/files/{}/content",
                signed("file-abc", "jobs-a")
            ))
            .header("authorization", "Bearer sk-caller")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(bytes.as_ref(), STORED);
    }

    /// The scope boundary, request side: `/v1/batches` sends a serialised
    /// JSON request body, which is a different thing from a caller's
    /// uploaded blob and is still screened.
    #[tokio::test]
    async fn a_batch_create_is_still_screened() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .and(path("/v1/batches"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "batch_777",
                "object": "batch",
                "status": "validating"
            })))
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        seed_blocking_input_guardrail(&snap);
        let app = build_app(snap);

        let body = serde_json::json!({
            "input_file_id": signed("file-real", "jobs-a"),
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "metadata": { "note": "custom_id" }
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/batches")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter", "{v}");
    }

    /// The scope boundary, response side. Fine-tuning reads share
    /// `forward_simple` with the files reads, so this is what fails if the
    /// files surface is exempted by deleting that scan rather than by
    /// naming the surface it belongs to.
    #[tokio::test]
    async fn a_fine_tuning_job_read_is_still_screened() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .and(path("/v1/fine_tuning/jobs/ftjob-9"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "ftjob-9",
                "object": "fine_tuning.job",
                "status": "forbidden-term"
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(openai_pk(PK_A, &upstream.uri()));
        snap.models.insert(model("m-a", "jobs-a", PK_A));
        snap.apikeys.insert(apikey_entry(&["*"]));
        seed_blocking_output_guardrail(&snap);
        let app = build_app(snap);

        let req = Request::builder()
            .method("GET")
            .uri(format!(
                "/v1/fine_tuning/jobs/{}",
                signed("ftjob-9", "jobs-a")
            ))
            .header("authorization", "Bearer sk-caller")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter", "{v}");
    }
}
