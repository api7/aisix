//! Explicit passthrough routes (`PassthroughRoute` resources).
//!
//! Replaces the removed implicit `/passthrough/:provider/*rest` tunnel: a
//! route binds a gateway entry (path prefix and/or inbound `Host`) to ONE
//! upstream target with its own gateway-auth mode and credential handling.
//! There is no implicit provider→Model credential borrowing
//! (AISIX-Cloud#1127) and no forced `Authorization` replacement
//! (AISIX-Cloud#1312).
//!
//! ## Envelope detection
//!
//! The request body's envelope is detected once per exchange from its
//! top-level keys ([`detect_protocol`]), with the `messages` envelope split
//! into OpenAI Chat and Anthropic Messages by the request path or the
//! `anthropic-version` header ([`refine_request_protocol`]). It drives
//! guardrail text extraction, content capture and usage extraction for both
//! the request and the response (buffered or streamed). Detection never
//! affects the relay itself — bodies are forwarded verbatim regardless,
//! except that the gateway's own markers never reach the upstream: a
//! Responses body loses its context markers
//! (`responses_affinity::passthrough_body`), a Messages body its
//! reasoning-state envelopes, and any body the thought signatures the
//! Gemini ingress tagged (`gemini::native::passthrough_body`); a body that
//! carries none keeps its bytes —
//! and every extraction degrades to the whole lossy-UTF-8 body when the
//! detected shape yields no text, so a mis-detected envelope loses no audit
//! coverage. SSE upstream responses are always relayed incrementally;
//! anything else is buffered (guardrails and usage need the whole body).
//!
//! Two further request shapes are recognised among bodies that carry no
//! LLM envelope ([`detect_raw_usage_shape`]): a Cohere-style rerank
//! (`query` + a `documents` array, or the `passages` array of NVIDIA's
//! ranking API) and the DashScope native service envelope (`model` + an
//! `input` object). They stay opaque for guardrails, capture and streams;
//! only a unary JSON response's token counts are read. Behind any other JSON
//! request, a unary JSON response is read only for a top-level `usage` in
//! OpenAI's spelling ([`unidentified_usage`]).
//!
//! An exchange whose usage can be read is negotiated uncompressed: the
//! upstream is sent `Accept-Encoding: identity` in place of the caller's
//! value, because the relay never decodes what comes back. An upstream that
//! compresses anyway is relayed as is, and not metered.
//!
//! ## What a detected envelope observes
//!
//! Usage is read by the TYPED endpoint's own parser for the protocol the
//! exchange is metered as ([`Metering`]): the envelope above, refined by the
//! request path for embeddings and image surfaces, whose bodies carry
//! another envelope's key — and for a buffered reply, the envelope the
//! response itself names first. Every counter then carries that protocol's
//! accounting; a report its parser cannot read records nothing, as on the
//! typed endpoint. A shape no typed endpoint serves gets a per-shape adapter
//! that states its own (see [`PassthroughUsage`]). An exchange metered as a
//! protocol a typed endpoint serves counts once in the LLM request tier and
//! records the `aisix_llm_*` token families as that endpoint does, and like
//! it the caller's model alias, TTFT, and a 499 for a stream the client
//! abandoned; anything else stays proxy-only.
//!
//! Guardrail text and capture are deliberately WIDER than the typed
//! endpoints' scans: the relay forwards every field of the body, so the
//! scan reads every decoded string value and leaves out only the slots
//! known to be opaque (media, signatures, ids), rather than parsing the
//! body into the typed request and scanning the fields it models.
//!
//! ## Entry points
//!
//! - [`entry`] — the proxy router's **fallback** handler. Path-prefix
//!   routes match here, after every typed route has had its chance, so a
//!   route can never shadow `/v1/*`, `/mcp`, or `/a2a`. A no-match request
//!   keeps the pre-existing plain 404, `/passthrough/*` included — that
//!   namespace is claimed by explicit routes like any other.
//! - [`host_dispatch`] — the **pre-routing** probe (after URL rewriting, see
//!   `layers::BeforeRouting`). A request whose `Host` matches an enabled route's
//!   `hosts` was never addressed to this gateway's own API, so it must not
//!   fall into a typed route that happens to share the path (forward-proxy
//!   traffic: a TLS-terminating device delivers e.g.
//!   `Host: api.githubcopilot.com` with its original path). On a host
//!   match the request is dispatched straight to [`entry`]. Existing
//!   path mounts for Gemini generation also take this path, preserving
//!   their routing and authentication when the gateway is upgraded.
//!
//! ## Auth
//!
//! Per-route `auth_mode`: `gateway_key` reads the standard
//! `Authorization: Bearer` / `x-api-key` gateway credential; `header_key`
//! reads it from the route's `auth_header_name` (leaving `Authorization`
//! for the upstream credential); `anonymous` binds the request to the
//! route's `anonymous_key_id` principal, gated by `source_cidrs`. Every
//! mode ends in an [`AuthenticatedKey`] whose `allowed_routes` ACL, rate
//! limits, and budget apply unchanged.
//!
//! ## Credentials
//!
//! `inject` strips every inbound credential slot plus the ProviderKey's
//! `strip_headers`, and injects the configured ProviderKey's secret with
//! the per-provider auth shape (#166). `forward_client` forwards the
//! caller's own credential headers verbatim and strips only the gateway's
//! side-channel headers, so the gateway credential never leaks upstream.

use std::sync::Arc;
use std::time::{Duration, Instant};

use aisix_obs::AccessLog;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use percent_encoding::percent_decode;
use url::Url;

use aisix_core::resource::ResourceEntry;
use aisix_core::{PassthroughAuthMode, PassthroughCredentialMode, PassthroughRoute};

use crate::auth::AuthenticatedKey;
use crate::error::ProxyError;
use crate::host::inbound_host;
use crate::state::ProxyState;

/// Bounded `model` metric label for passthrough-route requests. Route
/// traffic resolves no Model; per-route attribution lives on the usage
/// event (`passthrough_route_name`), not in Prometheus label space.
pub(crate) const PASSTHROUGH_MODEL_LABEL: &str = "passthrough";

/// `provider` metric label for `forward_client` routes, which have no
/// ProviderKey to take a provider name from.
const BYO_PROVIDER_LABEL: &str = "byo";

/// Endpoint label for metrics/usage attribution: one family for all
/// passthrough-route traffic (route names are operator data, not label
/// space).
const ENDPOINT_LABEL: &str = "/passthrough_route";

/// Cap on the recorded `client_identity` value (an operator-injected
/// header, but the value itself arrives from the wire).
const IDENTITY_VALUE_CAP: usize = 256;

/// Headers ALWAYS stripped before forwarding upstream, regardless of route
/// configuration: HTTP protocol metadata the outbound client recomputes,
/// plus RFC 7230 §6.1 hop-by-hop headers.
const ALWAYS_STRIP: &[&str] = &[
    "host",
    "content-length",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "traceparent",
    // W3C trace context (AISIX-Cloud#1279): stripped unconditionally, same
    // as the standard pipeline's never-forward set — the caller's trace
    // ids are not the provider's to see, and passthrough forwarded them
    // verbatim before this entry existed. A future provider-side
    // propagation opt-in would inject the gateway's own context instead.
    "tracestate",
    "transfer-encoding",
    "upgrade",
    // Gateway-owned correlation id: the dispatch sets its own value, and
    // `RequestBuilder::header` appends — an inbound copy would reach the
    // upstream as a duplicate.
    "x-aisix-request-id",
];

/// What describes the body, which a route relays as the caller sent it, so the
/// key's `default_headers` has no say in them here.
const DESCRIBES_RELAYED_BODY: &[&str] = &["content-encoding", "content-length", "content-type"];

// ---------------------------------------------------------------------------
// Routing entry points
// ---------------------------------------------------------------------------

/// `true` when any enabled route's `hosts` matches the request's inbound
/// host. The cheap pre-routing probe [`host_dispatch`] uses to decide
/// whether the request belongs to a foreign-host route at all.
///
/// The request's host is only read when a route asks for one.
fn has_host_match(snapshot: &aisix_core::AisixSnapshot, req: &Request) -> bool {
    let mut host = None;
    snapshot
        .passthrough_routes
        .entries()
        .iter()
        .filter(|e| e.value.enabled && e.value.hosts.is_some())
        .any(|e| {
            host.get_or_insert_with(|| inbound_host(req))
                .as_deref()
                .is_some_and(|host| e.value.matches_host(host))
        })
}

#[derive(Clone)]
pub(crate) struct PassthroughDispatch;

/// Whether `req` is foreign-host traffic, which goes to the entry stack
/// before the typed router can match on the path. See the module doc. A
/// request it claims is marked as such for the layers behind it.
pub(crate) fn host_dispatch(state: &ProxyState, req: &mut Request) -> bool {
    let snapshot = state.snapshot.load();
    let path = req.uri().path();
    let matched = has_host_match(&snapshot, req)
        || (req.method() == axum::http::Method::POST
            && crate::gemini::path(path).is_some()
            && match_route(&snapshot, None, path).is_some());
    drop(snapshot);
    if matched {
        req.extensions_mut().insert(PassthroughDispatch);
    }
    matched
}

/// One matched route plus how it matched (what the target path remainder
/// is).
struct MatchedRoute {
    entry: Arc<ResourceEntry<PassthroughRoute>>,
    /// The request path with the route's `path_prefix` stripped when the
    /// match used one; the full path for host-only matches. Empty or
    /// `/`-leading.
    remainder: String,
    /// Whether the route's `path_prefix` was STRIPPED from the path (a
    /// `target_url` mount). Enables the `/v1` dedup, which only makes
    /// sense when an operator-written prefix joins an operator-written
    /// target — never for a `preserve_host` mirror of the caller's URL.
    prefix_matched: bool,
    /// The inbound host, when one was present. Needed for
    /// `preserve_host` targets.
    host: Option<String>,
}

impl MatchedRoute {
    /// The part of `remainder` that is joined below the target. The `/v1`
    /// dedup (#164) only applies when an operator-written prefix joins an
    /// operator-written target; a host-matched full path is the real client's
    /// own URL and is never rewritten.
    fn forwarded_rest<'a>(&self, base: &str, remainder: &'a str) -> &'a str {
        let rest = remainder.trim_start_matches('/');
        if self.prefix_matched {
            strip_redundant_version_segment(base, rest)
        } else {
            rest
        }
    }

    /// The request path as this route forwards it, when that is not how it
    /// was sent.
    fn forwarded_spelling(&self) -> Option<String> {
        let route = &self.entry.value;
        let rest = self.forwarded_rest(
            route.target_url.as_deref().unwrap_or_default(),
            &self.remainder,
        );
        if self.remainder.is_empty() || self.remainder.strip_prefix('/') == Some(rest) {
            return None;
        }
        let prefix = mount_prefix(route)
            .filter(|_| self.prefix_matched)
            .unwrap_or_default();
        Some(format!("{prefix}/{rest}"))
    }
}

/// The route's `path_prefix` as a mount point: a slash at its end is not part
/// of it. One of nothing but slashes adds no condition to a route's `hosts`,
/// and is taken as written on a route that has none.
fn mount_prefix(route: &PassthroughRoute) -> Option<&str> {
    let prefix = route.path_prefix.as_deref()?;
    match prefix.trim_end_matches('/') {
        "" if route.hosts.is_none() => Some(prefix),
        "" => None,
        mount => Some(mount),
    }
}

/// `true` when `path` sits under `prefix` on a segment boundary:
/// `/copilot` matches `/copilot` and `/copilot/x`, never `/copilotx`.
fn path_under_prefix(path: &str, prefix: &str) -> bool {
    match path.strip_prefix(prefix) {
        Some(rest) => rest.is_empty() || rest.starts_with('/'),
        None => false,
    }
}

/// Select the route serving `(host, path)`, or `None`.
///
/// A route matches when every dimension it configures matches (`hosts`,
/// `path_prefix`, or both). The most specific match wins: host-matched
/// routes beat path-only ones, longer path prefixes beat shorter, a route
/// naming the host itself beats one matching it by wildcard, and a residual
/// tie picks the smallest resource id so replicas agree.
///
/// The path is read the way the matched route forwards it: a spelling the
/// join rewrites (`/openai//files`, or `/openai/v1/files` under a target that
/// ends in `/v1`) belongs to the route that claims `/openai/files`. What the
/// selected route forwards is unchanged.
fn match_route(
    snapshot: &aisix_core::AisixSnapshot,
    host: Option<&str>,
    path: &str,
) -> Option<MatchedRoute> {
    let mut matched = match_route_as_sent(snapshot, host, path)?;
    // Each change of route is to a longer prefix, so this ends.
    while let Some(forwarded) = matched.forwarded_spelling() {
        match match_route_as_sent(snapshot, host, &forwarded) {
            Some(claimed) if claimed.entry.id != matched.entry.id => matched = claimed,
            _ => break,
        }
    }
    Some(matched)
}

fn match_route_as_sent(
    snapshot: &aisix_core::AisixSnapshot,
    host: Option<&str>,
    path: &str,
) -> Option<MatchedRoute> {
    type Rank = (bool, usize, bool);
    let mut best: Option<(Rank, Arc<ResourceEntry<PassthroughRoute>>)> = None;
    for e in snapshot.passthrough_routes.entries() {
        let r = &e.value;
        if !r.enabled {
            continue;
        }
        let host_matched = match &r.hosts {
            Some(_) => match host {
                Some(h) => r.matches_host(h),
                None => false,
            },
            None => false,
        };
        if r.hosts.is_some() && !host_matched {
            continue;
        }
        let prefix_len = match mount_prefix(r) {
            Some(p) => {
                if !path_under_prefix(path, p) {
                    continue;
                }
                p.len()
            }
            None => 0,
        };
        if r.hosts.is_none() && r.path_prefix.is_none() {
            // Schema-unreachable, but never let such a row match everything.
            continue;
        }
        let host_named = host.is_some_and(|host| {
            let mut hosts = r.hosts.iter().flatten();
            hosts.any(|pattern| pattern.eq_ignore_ascii_case(host))
        });
        let candidate = ((host_matched, prefix_len, host_named), Arc::clone(&e));
        best = Some(match best.take() {
            None => candidate,
            Some(cur) => match candidate.0.cmp(&cur.0) {
                std::cmp::Ordering::Greater => candidate,
                std::cmp::Ordering::Equal if candidate.1.id < cur.1.id => candidate,
                _ => cur,
            },
        });
    }
    best.map(|((_, prefix_len, _), entry)| {
        // A `preserve_host` route mirrors an upstream that owns its own
        // path space (the forward-proxy shape): the prefix is a MATCH
        // condition there, not a mount point, so the path is relayed whole.
        // Stripping is for `target_url` routes, where the prefix is the
        // gateway-side mount and the remainder joins the target's base.
        let prefix_matched = prefix_len > 0 && !entry.value.preserve_host;
        let remainder = if prefix_matched {
            path[prefix_len..].to_string()
        } else {
            path.to_string()
        };
        MatchedRoute {
            entry,
            remainder,
            prefix_matched,
            host: host.map(str::to_string),
        }
    })
}

/// Router fallback + host-dispatch target. Resolves the route, runs the
/// pipeline, and owns the request-level telemetry for both outcomes.
pub async fn entry(
    State(state): State<ProxyState>,
    mut client: crate::client_ip::ClientContext,
    req: Request,
) -> Response {
    let started = crate::attribution::request_started();
    let snapshot = state.load_dispatch_snapshot();
    let host = inbound_host(&req);
    let path = req.uri().path().to_string();

    let method = req.method().clone();
    let request_id = client.request_id.clone();

    let Some(matched) = match_route(&snapshot, host.as_deref(), &path) else {
        // Every unmatched path, `/passthrough/*` included, takes the
        // router's ordinary miss path: the namespace is entirely the
        // operator's to claim with explicit `passthrough_route` resources.
        crate::reject::emit_unrouted_access_log(
            method.as_str(),
            &path,
            &request_id,
            None,
            StatusCode::NOT_FOUND.as_u16(),
            started,
        );
        return StatusCode::NOT_FOUND.into_response();
    };

    let route_name = matched.entry.value.name.clone();
    // The route is this family's attribution — it names no model — so the
    // cancel guard needs it to file a row for a caller that hangs up while
    // the upstream is still thinking (AISIX-Cloud#1571).
    crate::attribution::note_passthrough_route(&route_name);
    // The route names its own credential slot (`auth_header_name`), which
    // no exporter list may capture: it carries the caller's gateway key.
    if let Some(slot) = matched.entry.value.auth_header_name.as_deref() {
        if client
            .request_headers
            .remove(&slot.to_ascii_lowercase())
            .is_some()
        {
            crate::attribution::note_request_headers(&client.request_headers);
        }
    }

    // Filled inside `dispatch` at chain resolution, so the failure branch
    // — where an input-guardrail block lands — stamps the enforced hits
    // too (AISIX-Cloud#1330 / #1024).
    let mut audit = crate::usage_attr::GuardrailAudit::default();
    let mut facts = RequestFacts::default();
    match dispatch(
        &state,
        &snapshot,
        &matched,
        req,
        &mut client,
        started,
        &mut audit,
        &mut facts,
    )
    .await
    {
        Ok(resp) => resp,
        Err(RouteError {
            error,
            auth,
            anonymous,
        }) => {
            let status = error.status().as_u16();
            let elapsed = started.elapsed();
            let api_key_id = auth.as_deref().unwrap_or("");
            let (error_kind, error_message) = crate::attempt::access_log_error(&error);
            emit_access_log(
                &method,
                &path,
                BYO_PROVIDER_LABEL,
                api_key_id,
                status,
                elapsed,
                elapsed,
                &request_id,
                None,
                None,
                Some((error_kind, error_message.as_str())),
            );
            let route = &matched.entry.value;
            let pk = match &route.provider_key_id {
                Some(id)
                    if auth.is_some()
                        && route.credential_mode == PassthroughCredentialMode::Inject =>
                {
                    crate::usage_attr::ResolvedPk::resolve(&snapshot, id)
                }
                _ => crate::usage_attr::ResolvedPk::unresolved(),
            };
            let caller = auth
                .as_deref()
                .map(|id| crate::request_metrics::Caller::from_api_key_id(&snapshot, id));
            let usage_model =
                crate::usage_attr::usage_event_model_label(&snapshot, &facts.requested_model);
            let llm_tier = facts.metering.llm_tier();
            let attributed = crate::attribution::current().unwrap_or_default();
            crate::request_metrics::record_in_tier(
                &state,
                ENDPOINT_LABEL,
                llm_tier,
                caller.as_ref().map_or_else(
                    || crate::request_metrics::Caller::unattributed(None),
                    |caller| caller.as_caller(),
                ),
                crate::request_metrics::Upstream {
                    provider: if attributed.provider.is_empty() {
                        BYO_PROVIDER_LABEL
                    } else {
                        &attributed.provider
                    },
                    model: if llm_tier {
                        &usage_model
                    } else {
                        PASSTHROUGH_MODEL_LABEL
                    },
                    pk: pk.labels(),
                    ..Default::default()
                },
                status,
                crate::attempt::error_source(&error),
                elapsed,
            );
            crate::usage_attr::note_client_error(&snapshot, &error);
            let mut event = crate::usage_attr::build_error_usage_event(
                "passthrough",
                &request_id,
                &facts.requested_model,
                api_key_id,
                status,
                crate::usage_attr::EventError::of(&error),
                error.is_guardrail_block(),
                &client,
                crate::usage_attr::applied_guardrails(&audit),
                crate::usage_attr::enforced_hits(&audit),
                crate::usage_attr::monitor_hits(&audit),
                crate::usage_attr::guardrail_scores(&audit),
                crate::usage_attr::bypass_reason(&audit),
            );
            // The route matched before the pipeline failed, so a rejected
            // request still attributes to it — an operator triaging 401s
            // per route needs the name on the event, not just in the log.
            event.passthrough_route_name = route_name.clone();
            event.client_identity = std::mem::take(&mut facts.client_identity);
            if anonymous {
                event.auth_type = "anonymous".to_string();
            }
            crate::usage_attr::apply_pk_telemetry(&mut event, &pk);
            crate::usage_attr::emit_prepared_usage_event(
                &state,
                &snapshot,
                crate::operation::PASSTHROUGH,
                event,
                crate::usage_attr::usage_attribution(&usage_model, &pk),
                client.trace.as_ref(),
            );
            error.into_response()
        }
    }
}

/// Pipeline error plus whatever caller identity was established before it
/// fired, so the error-path telemetry can still attribute the request.
struct RouteError {
    error: ProxyError,
    auth: Option<String>,
    anonymous: bool,
}

/// What was read off the request before the pipeline failed.
#[derive(Default)]
struct RequestFacts {
    client_identity: String,
    requested_model: String,
    metering: Metering,
}

impl RouteError {
    fn pre_auth(error: ProxyError) -> Self {
        Self {
            error,
            auth: None,
            anonymous: false,
        }
    }
    fn of(error: ProxyError, auth: &AuthenticatedKey) -> Self {
        Self {
            error,
            auth: Some(auth.entry.id.clone()),
            anonymous: auth.anonymous,
        }
    }
}

/// `true` only for the SSE media type itself. Parameters are permitted, but a
/// prefix such as `text/event-streaming` is an ordinary buffered response and
/// must remain subject to the normal output-guardrail path.
fn response_is_sse(headers: &HeaderMap) -> bool {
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

/// A raw-relay client must never hand encoded success bytes to an output
/// selector. `identity` is harmless; every other (or malformed) coding is
/// unavailable for inspection unless the upstream honored our identity-only
/// request negotiation.
fn response_has_non_identity_content_encoding(headers: &HeaderMap) -> bool {
    headers
        .get_all(header::CONTENT_ENCODING)
        .iter()
        .any(|value| {
            let Ok(value) = value.to_str() else {
                return true;
            };
            let mut saw_coding = false;
            for coding in value.split(',') {
                let coding = coding.trim();
                if coding.is_empty() || !coding.eq_ignore_ascii_case("identity") {
                    return true;
                }
                saw_coding = true;
            }
            !saw_coding
        })
}

// ---------------------------------------------------------------------------
// The pipeline
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
async fn dispatch(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    matched: &MatchedRoute,
    req: Request,
    client: &mut crate::client_ip::ClientContext,
    started: Instant,
    audit_out: &mut crate::usage_attr::GuardrailAudit,
    facts: &mut RequestFacts,
) -> Result<Response, RouteError> {
    let route = &matched.entry.value;
    let route_id: &str = &matched.entry.id;

    // Route-level source allowlist. For `anonymous` it is the only gate in
    // front of the bound principal; for the other modes optional hardening.
    if !source_allowed(route, &client.source_ip) {
        tracing::warn!(
            route = %route.name,
            source_ip = %client.source_ip,
            "request rejected: client IP not in passthrough route source_cidrs"
        );
        let auth_type = match route.auth_mode {
            PassthroughAuthMode::Anonymous => "anonymous",
            PassthroughAuthMode::GatewayKey | PassthroughAuthMode::HeaderKey => "none",
        };
        state
            .metrics
            .record_auth_decision(auth_type, false, "source_not_allowed");
        return Err(RouteError::pre_auth(ProxyError::RouteIpRestricted(
            route.name.clone(),
        )));
    }

    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let query = req.uri().query().map(str::to_string);
    let incoming_headers = req.headers().clone();

    // Gateway authentication per the route's mode. Every mode ends in a
    // real AuthenticatedKey so ACL / rate limits / budget / attribution
    // downstream need no per-mode branches.
    let auth = authenticate(
        state,
        snapshot,
        route,
        &incoming_headers,
        client,
        &method,
        &path,
    )
    .await
    .map_err(RouteError::pre_auth)?;
    client.caller = auth.caller();
    client.jwt = auth.jwt.clone();
    let client = &*client;

    // Route ACL: explicit grant, mirroring allowed_agents.
    if !auth.key().can_access_route(&route.name) {
        return Err(RouteError::of(
            ProxyError::RouteForbidden(route.name.clone()),
            &auth,
        ));
    }

    // Resolve the upstream credential source before spending work on the
    // body: a misconfigured route should fail fast and identically on
    // every request.
    let pk_entry = match route.credential_mode {
        PassthroughCredentialMode::Inject => {
            let id = route.provider_key_id.as_deref().unwrap_or_default();
            let entry = snapshot.provider_keys.get_by_id(id).ok_or_else(|| {
                RouteError::of(
                    ProxyError::InvalidRequest(format!(
                        "passthrough route {:?} references an unknown provider key",
                        route.name
                    )),
                    &auth,
                )
            })?;
            // One that is missing for now is refused once the body is noted.
            if entry.value.api_key.is_empty() && entry.value.unresolved_secret.is_none() {
                return Err(RouteError::of(
                    ProxyError::InvalidRequest(format!(
                        "passthrough route {:?} provider_key has empty api_key",
                        route.name
                    )),
                    &auth,
                ));
            }
            // Credentials of several parts are exchanged or signed with, never
            // sent: as a header value they would hand the long-lived secret to
            // the route's target.
            if aisix_core::credential::is_json_document(&entry.value.api_key) {
                return Err(RouteError::of(
                    ProxyError::InvalidRequest(format!(
                        "passthrough route {:?} provider_key holds a structured credential \
                         (such as AWS keys, a Google service account or a Microsoft Entra \
                         application), which cannot be injected as an API key",
                        route.name
                    )),
                    &auth,
                ));
            }
            Some(entry)
        }
        PassthroughCredentialMode::ForwardClient => None,
    };

    let base = if route.preserve_host {
        // `preserve_host` is only schema-legal with a `hosts` allowlist,
        // and only host-matched requests reach a hosts-bearing route — so
        // the derived target is bounded by the operator's own list.
        let host = matched.host.as_deref().ok_or_else(|| {
            RouteError::of(
                ProxyError::InvalidRequest(format!(
                    "passthrough route {:?} preserves the host but the request carries none",
                    route.name
                )),
                &auth,
            )
        })?;
        preserved_host_base(route, host).map_err(|e| RouteError::of(e, &auth))?
    } else {
        route
            .target_url
            .as_deref()
            .unwrap_or_default()
            .trim_end_matches('/')
            .to_string()
    };

    // Build the target URL from the matched remainder.
    let ids = crate::job_ids::IdOpener::new(state, snapshot, &auth);
    let remainder = crate::responses_affinity::passthrough_path(&matched.remainder, &ids)
        .map_err(|e| RouteError::of(e, &auth))?;
    let rest = matched.forwarded_rest(&base, remainder.as_deref().unwrap_or(&matched.remainder));
    let url =
        join_target_url(&base, rest, query.as_deref()).map_err(|e| RouteError::of(e, &auth))?;

    // End-user identity injected by the upstream device, captured before
    // the strip pass and recorded on the usage event.
    let client_identity = route
        .identity_header
        .as_deref()
        .and_then(|h| incoming_headers.get(h))
        .and_then(|v| v.to_str().ok())
        .map(|v| {
            v.chars()
                .filter(|c| !c.is_control())
                .take(IDENTITY_VALUE_CAP)
                .collect::<String>()
        })
        .unwrap_or_default();
    facts.client_identity.clone_from(&client_identity);
    crate::attribution::note_client_identity(&client_identity);

    // Buffer the request body under the configured cap (guardrails and
    // the protocol probe need the whole thing; the tunnel forwards it
    // verbatim).
    let body_limit = state.request_body_limit_bytes;
    let body_bytes: Bytes =
        axum::body::to_bytes(req.into_body(), crate::error::body_read_cap(body_limit))
            .await
            .map_err(|err| {
                RouteError::of(
                    if crate::error::is_length_limit_error(&err) {
                        ProxyError::RequestTooLarge {
                            limit_bytes: body_limit,
                        }
                    } else {
                        ProxyError::InvalidRequest("failed to read request body".into())
                    },
                    &auth,
                )
            })?;
    // Guardrail chain for this route (+ the caller's key/team/env scopes).
    let guardrail_ctx = aisix_guardrails::RequestContext {
        passthrough_route_id: route_id,
        model_id: "",
        model_tags: None,
        mcp_server_id: "",
        api_key_id: &auth.entry.id,
        team_id: auth.key().team_id.as_deref(),
    };
    let resolved_chain = state.resolve_output_guardrails(&guardrail_ctx);
    *audit_out = resolved_chain.audit_log();
    let mut monitor_hits: Vec<aisix_core::GuardrailMonitorHit> = Vec::new();
    let output_guardrail_active = aisix_guardrails::Guardrail::runs_on_output(&resolved_chain);

    // Envelope detection: once per exchange, from the request body's
    // top-level keys; the response and stream frames reuse it. Keep a
    // malformed JSON-like root distinct from an ordinary opaque body: a
    // failed selector must never silently become a whole-body raw scan.
    let decoded_body = decode_request_body(&incoming_headers, &body_bytes, body_limit);
    let probe = match &decoded_body {
        None => probe_json(&body_bytes),
        Some(Ok(decoded)) => probe_json(decoded),
        Some(Err(())) => JsonProbe::Unevaluable(crate::json_splice::SpliceError::unevaluable()),
    };
    let (protocol, probe_error) = match probe {
        JsonProbe::Raw => (PassthroughProtocol::Raw, None),
        JsonProbe::Protocol(protocol) => (protocol, None),
        JsonProbe::Unevaluable(error) => (PassthroughProtocol::Raw, Some(error)),
    };
    let protocol = refine_request_protocol(protocol, &path, &incoming_headers);
    // A route forwards the caller's headers by default, so the operator's
    // `forward_client_headers` is an OVERRIDE of the strip set above: the
    // names it admits ride upstream even though this route would otherwise
    // have removed them. That is what puts the caller's own credential on
    // an internal upstream that authorizes on it — in `gateway_key` mode
    // `authorization` is exactly the header the gateway just consumed to
    // identify this caller, and the strip set would otherwise take it.
    //
    // `header_forward_blocked` still holds: `host`, the hop-by-hop
    // headers, and the gateway's own namespace break the exchange rather
    // than changing who it comes from, so no pattern reaches them. And
    // `content-length` on top of it, which the standard pipeline gets from
    // its second tier: reqwest derives the outbound length from the body
    // it is handed, but hyper honours a caller-set value verbatim instead,
    // so a relayed copy is a request-framing bug waiting for the first
    // body this route rewrites.
    //
    // The exact-name rule is per ROUTE here. `/v1/*` and MCP read the
    // caller's credential out of `authorization` or `x-api-key`, both on
    // the shared list, but a route names its own slots: under `auth_mode:
    // header_key` the gateway credential arrives in `auth_header_name`,
    // and `identity_header` is one the route promises to strip. Neither
    // can be a name the shared list already covers in any way that helps:
    // the route schema rejects most of them outright, and the two it
    // permits are on that list anyway. So without this a `["x-*"]`
    // pattern would relay the very header this gateway authenticated the
    // caller with. Naming either in full still forwards it — the rule is
    // unchanged, only its input.
    //
    // A fixed array rather than a collected `Vec`: there are at most two,
    // on a per-request path. An unset slot stands as `""`, which matches
    // nothing — a header name is never empty, on the wire or in the
    // schema, so the empty entry needs no filtering out.
    let route_slots = [
        route.auth_header_name.as_deref().unwrap_or_default(),
        route.identity_header.as_deref().unwrap_or_default(),
    ];
    let forwards = |name: &str| {
        aisix_core::forward_pattern_admits_with(&route.forward_client_headers, name, &route_slots)
            && !aisix_core::header_forward_blocked(name)
            && name != "content-length"
    };

    // Whether the caller's own credential takes the slot the configured
    // provider key would be injected into, so the injection below leaves
    // it alone and the upstream authenticates as the caller. Resolved from
    // what the caller ACTUALLY sent, not from the configuration: an
    // operator who opts a slot in must not blank the gateway's credential
    // for every caller who happens to send nothing there. (Under `inject`
    // every credential slot is in the strip set, so `forwards` decides.)
    let caller_credential = pk_entry.as_ref().is_some_and(|pk| {
        let slot = if pk.value.provider.eq_ignore_ascii_case("anthropic") {
            "x-api-key"
        } else {
            "authorization"
        };
        incoming_headers.contains_key(slot) && forwards(slot)
    });

    // Content capture (exporter-gated): the request body text, in the same
    // exporter-only channel the typed endpoints use.
    let content_cap = crate::usage_attr::content_cap(snapshot).map(|cap| cap as usize);
    let capture = |body: &[u8]| capture_source(body, content_cap.unwrap_or_default());

    // The rewrites of a relayed body: the gateway's own markers, which no
    // upstream can read, go before anything else reads it.
    let body_bytes = crate::responses_affinity::passthrough_response_ids(&body_bytes, &ids)
        .map_err(|e| {
            crate::usage_attr::note_failure_request(snapshot, || capture(&body_bytes));
            RouteError::of(e, &auth)
        })?
        .map_or(body_bytes, Bytes::from);
    let body_bytes = match protocol {
        PassthroughProtocol::OpenaiResponses => crate::responses_affinity::passthrough_body(
            snapshot,
            &body_bytes,
            pk_entry
                .as_ref()
                .filter(|_| !caller_credential)
                .map(|pk| pk.id.as_str()),
        )
        .map_or(body_bytes, Bytes::from),
        // A Messages history gets back what this route's provider key
        // sealed and never an envelope ([`aisix_provider_anthropic::replay_envelopes`]).
        PassthroughProtocol::AnthropicMessages => {
            let reaches_claude = pk_entry
                .as_ref()
                .is_some_and(|pk| pk.value.provider.eq_ignore_ascii_case("anthropic"))
                || reqwest::Url::parse(url.as_str())
                    .ok()
                    .is_some_and(|u| u.host_str() == Some("api.anthropic.com"));
            let provider_key = pk_entry
                .as_ref()
                .filter(|_| !caller_credential)
                .map_or("", |pk| pk.id.as_str());
            let target = if reaches_claude {
                aisix_provider_anthropic::EnvelopeTarget::Claude
            } else {
                aisix_provider_anthropic::EnvelopeTarget::Other { provider_key }
            };
            let key = crate::job_ids::envelope_key(state, snapshot);
            replay_messages_envelopes(&body_bytes, key.as_ref(), target)
                .map_or(body_bytes, Bytes::from)
        }
        _ => body_bytes,
    };
    // A thought signature the Gemini ingress tagged goes back only as the
    // upstream that issued it can read it.
    let body_bytes = crate::gemini::native::passthrough_body(
        &body_bytes,
        pk_entry
            .as_ref()
            .filter(|_| !caller_credential)
            .map_or("", |pk| pk.id.as_str()),
    )
    .map_or(body_bytes, Bytes::from);
    // What the gateway reads of the request from here on: the body itself, or
    // its decoded copy. `body_bytes` is what goes upstream.
    let readable_body = match decoded_body {
        None => body_bytes.clone(),
        Some(decoded) => decoded.unwrap_or_default(),
    };
    crate::usage_attr::note_failure_request(snapshot, || capture(&readable_body));
    let raw_shape = detect_raw_usage_shape(protocol, &readable_body);
    let metering = forwarded_metering_protocol(protocol, raw_shape, &path, &url);
    // The alias the caller addressed, for the usage event's attribution.
    let requested_model = body_model_name(&readable_body);
    facts.metering = metering;
    facts.requested_model.clone_from(&requested_model);
    if let Some(pk) = &pk_entry {
        crate::dispatch::require_resolved(&pk.value)
            .map_err(|e| RouteError::of(ProxyError::Bridge(e), &auth))?;
    }

    // INPUT guardrails on the (envelope-extracted) request text.
    if aisix_guardrails::Guardrail::runs_on_input(&resolved_chain) {
        let request_scan =
            probe_error.map_or_else(|| try_request_scan(protocol, &readable_body), Err);
        let scan = match request_scan {
            Ok(scan) => Some(scan),
            Err(err) if !err.is_unevaluable() => {
                Some(request_scan_with_error(protocol, &readable_body, &mut None))
            }
            Err(err)
                if !aisix_guardrails::Guardrail::refuses_unevaluable_input(&resolved_chain) =>
            {
                tracing::debug!(
                    guardrail_hook = "input",
                    route = %route.name,
                    error = %err,
                    "cannot safely select passthrough-route request text; resolved chain does not fail closed",
                );
                resolved_chain.record_unevaluable_input_bypass(crate::error::TAG_UNSCANNABLE_BODY);
                None
            }
            Err(err) => {
                tracing::warn!(
                    guardrail_hook = "input",
                    route = %route.name,
                    error = %err,
                    "cannot safely select passthrough-route request text; blocking",
                );
                return Err(RouteError::of(
                    crate::error::guardrail_block_error(
                        "request",
                        None,
                        Some(crate::error::TAG_UNSCANNABLE_BODY),
                    ),
                    &auth,
                ));
            }
        };
        if let Some(scan) = scan {
            let chat =
                aisix_gateway::ChatFormat::new(route.name.clone(), scan.into_chat_messages());
            let (verdict, hits) = aisix_guardrails::Guardrail::check_input_unmaskable_observed(
                &resolved_chain,
                &chat,
            )
            .await;
            monitor_hits.extend(hits);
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
                    route = %route.name,
                    reason = %reason,
                    "guardrail blocked passthrough-route request",
                );
                return Err(RouteError::of(
                    crate::error::guardrail_block_error(
                        "request",
                        guardrail_name.as_deref(),
                        unavailable.as_deref(),
                    ),
                    &auth,
                ));
            }
        }
    }

    // The whole request body, as the typed endpoints capture it — they
    // serialize the parsed request, not the text they extracted from it.
    // Structure matters to an audit (roles, tool definitions, parameters),
    // and the capture truncator is JSON-aware, so it reduces the body
    // rather than cutting it mid-token.
    let captured_prompt = content_cap.map(|cap| capture_source(&readable_body, cap));

    // Rate limits AFTER the input guardrail so a content block doesn't burn
    // an RPM slot (matching the typed endpoints). The body's `model` field
    // reserves a configured Model's own layers only for `inject` routes,
    // scoped to the ProviderKey's provider — the #805 contract, minus the
    // credential borrowing. `forward_client` upstreams are not configured
    // Models, so a same-named model of some provider must never match.
    let model_rl = pk_entry
        .as_ref()
        .map(|pk| pk.value.provider.to_ascii_lowercase())
        .filter(|prov| !prov.is_empty())
        .and_then(|prov| body_model_rate_limit(snapshot, &prov, &readable_body));

    // ----- outbound request -----

    let conn = pk_entry
        .as_ref()
        .and_then(|pk| pk.value.upstream_connection());
    // A passthrough route promises provider response bytes verbatim. Use the
    // no-decode client even for buffered responses: otherwise reqwest can
    // transparently inflate a non-success SSE body while stripping its
    // representation headers before `stream_opaque_response` relays it.
    let http_client = crate::http_client::raw_relay_client_for(conn.as_ref());

    // Strip set: protocol metadata always; per-mode credential handling.
    let mut strip: std::collections::HashSet<String> =
        ALWAYS_STRIP.iter().map(|s| (*s).to_string()).collect();
    if let Some(h) = route.identity_header.as_deref() {
        strip.insert(h.to_ascii_lowercase());
    }
    match route.credential_mode {
        PassthroughCredentialMode::Inject => {
            // The ProviderKey's configurable strip list (defaults:
            // authorization, cookie, set-cookie, x-api-key — #411).
            if let Some(pk) = pk_entry.as_ref() {
                strip.extend(
                    pk.value
                        .strip_headers
                        .iter()
                        .map(|s| s.to_ascii_lowercase()),
                );
            }
            // Every credential slot is stripped UNCONDITIONALLY, whatever
            // `strip_headers` says: this upstream authenticates on the
            // gateway's credential, so the caller's has no business there.
            // It also keeps the injection below from double-sending, since
            // `RequestBuilder::header` appends. Explicit client-credential
            // forwarding is what `forward_client` is for, and
            // `forward_client_headers` puts back a slot it names exactly.
            strip.extend(
                aisix_core::CREDENTIAL_SLOT_HEADERS
                    .iter()
                    .map(|s| (*s).to_string()),
            );
            // The header-key slot never goes upstream either.
            if let Some(h) = route.auth_header_name.as_deref() {
                strip.insert(h.to_ascii_lowercase());
            }
        }
        PassthroughCredentialMode::ForwardClient => {
            // BYO: forward the caller's credentials, strip exactly the
            // headers the GATEWAY consumed, so its own credential never
            // leaks upstream.
            match route.auth_mode {
                // A caller that sent the gateway key in its dedicated
                // header left `authorization` / `x-api-key` for the
                // upstream; that header itself never leaves
                // (`header_forward_blocked`).
                PassthroughAuthMode::GatewayKey
                    if crate::auth::admitted_via_gateway_key_header(&incoming_headers) => {}
                PassthroughAuthMode::GatewayKey => {
                    strip.insert("authorization".into());
                    strip.insert("x-api-key".into());
                }
                PassthroughAuthMode::HeaderKey => {
                    if let Some(h) = route.auth_header_name.as_deref() {
                        strip.insert(h.to_ascii_lowercase());
                    }
                }
                PassthroughAuthMode::Anonymous => {}
            }
        }
    }

    if let Some(sse) = crate::attribution::sse_request() {
        sse.note_route_credentials(&url, &incoming_headers, &route_slots);
        if let Some(key) = &pk_entry {
            sse.note_provider_key(&key.value);
        }
    }
    let needs_plain_response = output_guardrail_active || metering != Metering::Opaque;
    // The headers the injected key's `default_headers` sets. A name it sets is
    // the operator's: the caller's copy stays behind, even when the configured
    // value does not resolve. A credential slot keeps the rules above.
    let configured = pk_entry
        .as_ref()
        .and_then(|pk| pk.value.request.as_ref())
        .filter(|_| route.credential_mode == PassthroughCredentialMode::Inject);
    let is_configured = |name: &str| {
        !DESCRIBES_RELAYED_BODY.contains(&name)
            && configured.is_some_and(|request| {
                request
                    .default_headers
                    .keys()
                    .any(|set| set.eq_ignore_ascii_case(name))
            })
    };
    let mut builder = http_client.request(method.clone(), &url);
    for (name, value) in &incoming_headers {
        let lower = name.as_str().to_ascii_lowercase();
        // Asked of EVERY inbound header, not only the ones the strip set
        // named: `x-aisix-*` is the gateway's own namespace, and only
        // `x-aisix-request-id` was ever in `ALWAYS_STRIP`, so a caller's
        // `x-aisix-routing-tags` used to ride upstream and forge a
        // gateway assertion there. Nothing an operator writes overrides
        // this, which is what the field's own description promises.
        if aisix_core::header_forward_blocked(&lower) {
            continue;
        }
        // The raw relay disables reqwest decompression to preserve an
        // upstream's non-success SSE bytes. When output guardrails need to
        // inspect successful replies, or their usage can be read, negotiate
        // an inspectable response rather than forwarding a client request
        // for a compressed one.
        if needs_plain_response && lower == "accept-encoding" {
            continue;
        }
        if strip.contains(&lower) && !forwards(&lower) {
            continue;
        }
        if is_configured(&lower) && !aisix_core::displaces_a_gateway_header(&lower) {
            continue;
        }
        builder = builder.header(name, value);
    }

    if needs_plain_response {
        builder = builder.header(header::ACCEPT_ENCODING, "identity");
    }

    // Inject the gateway-held upstream credential (inject mode only).
    // Strip ran first, so this never adds a second value to a slot the
    // caller's own header already took (#411 ordering). That is a
    // statement about the INJECTION, not about the wire: a caller who
    // repeated the slot still has every value relayed below, which is
    // what `forward_client_headers` promises on this surface.
    if let Some(pk) = pk_entry.as_ref() {
        let api_key = pk.value.api_key.as_str();
        let provider_lower = pk.value.provider.to_ascii_lowercase();
        if provider_lower == "anthropic" {
            // Anthropic's documented auth shape (#166): `x-api-key` +
            // `anthropic-version`, never a redundant Bearer alongside.
            if !caller_credential {
                builder = builder.header("x-api-key", api_key);
            }
            // Only when the caller sent none. `RequestBuilder::header`
            // appends, and `anthropic-version` is in no strip set — every
            // Anthropic SDK sends its own, so injecting unconditionally
            // put two revisions on the wire and let the upstream pick.
            // A route relays the body verbatim and decodes nothing, so
            // the caller's revision is the right one to keep.
            if !incoming_headers.contains_key("anthropic-version")
                && !is_configured("anthropic-version")
            {
                builder = builder.header("anthropic-version", "2023-06-01");
            }
        } else if !caller_credential {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {api_key}"));
        }
        let provider_slot = if provider_lower == "anthropic" {
            "x-api-key"
        } else {
            "authorization"
        };
        let header_ctx = aisix_gateway::UpstreamHeaderContext::from_overrides(configured)
            .with_vars(aisix_core::HeaderVars {
                request_id: Some(&client.request_id),
                api_key_id: Some(&client.caller.api_key_id),
                api_key_name: client.caller.api_key_name.as_deref(),
                api_key_team_id: client.caller.team_id.as_deref(),
                api_key_user_id: client.caller.user_id.as_deref(),
                provider_key_id: Some(&pk.id),
                provider_key_name: Some(&pk.value.display_name),
                ..Default::default()
            });
        let mut added = aisix_gateway::resolve_default_headers(&header_ctx);
        added.retain(|(name, _)| {
            let name = name.as_str();
            let taken = name == provider_slot
                || (name == "accept-encoding" && needs_plain_response)
                || (aisix_core::displaces_a_gateway_header(name)
                    && incoming_headers.contains_key(name)
                    && forwards(name));
            is_configured(name) && !taken
        });
        aisix_gateway::response_tap::note_sse_credential_headers(
            added.iter().map(|(name, value)| (name, value)),
        );
        for (name, value) in added {
            builder = builder.header(name, value);
        }
    }

    let reservation = crate::quota::enforce_single_attempt(
        state,
        snapshot,
        &auth,
        model_rl.as_ref(),
        None,
        pk_entry.as_deref().filter(|_| !caller_credential),
        pk_entry.as_ref().map(|pk| pk.id.as_str()),
    )
    .await
    .map_err(|e| RouteError::of(e, &auth))?;

    builder = builder.header("x-aisix-request-id", &client.request_id);

    if !body_bytes.is_empty() {
        builder = builder.body(body_bytes.clone());
    } else if matches!(method, Method::POST | Method::PUT | Method::PATCH) {
        // The client sends no length for a request without a body, and some
        // upstreams answer these methods 411 without one.
        builder = builder.header(header::CONTENT_LENGTH, 0);
    }

    // Exchange bound. The timeout (route override, else the gateway
    // default) must not bound the relay itself — a healthy long-lived SSE
    // stream is the point — but a blackholed upstream still can't pin the
    // connection: the header phase (and, below, a non-SSE body read) get
    // the bound via an explicit timer.
    let exchange_timeout = route
        .timeout_ms
        .map(Duration::from_millis)
        .or(state.default_timeouts.request);
    // A healthy SSE relay can be arbitrarily long, but no single silence
    // gap may keep its concurrency reservation forever. Route-level timeout
    // is the most specific bound; otherwise mirror the deployment stream →
    // request fallback used by typed streaming routes.
    let stream_read_timeout = route
        .timeout_ms
        .map(Duration::from_millis)
        .or(state.default_timeouts.stream)
        .or(state.default_timeouts.request);

    let bridge_timeout = |d: Duration| aisix_gateway::BridgeError::Timeout {
        elapsed_ms: d.as_millis().min(u64::MAX as u128) as u64,
        cause: "passthrough route upstream exchange".into(),
    };
    // The attempt begins here. `upstream_latency_ms` / `upstream_ttft_ms`
    // are attempt-scoped by contract, so they must not count the gateway's
    // own pre-dispatch work (auth, guardrail scan, rate-limit reservation)
    // — that belongs to `downstream_latency_ms`, which runs from `started`.
    let attempt_started = Instant::now();
    crate::attribution::note_upstream_wait_begin();
    if let Some(key) = &pk_entry {
        aisix_gateway::response_tap::note_sse_provider(&key.value.provider);
    }
    aisix_gateway::response_tap::note_upstream_credential(caller_credential);
    let pk_id = pk_entry
        .as_ref()
        .map(|pk| pk.id.as_str())
        .unwrap_or_default();
    let provider_label = pk_entry
        .as_ref()
        .map(|pk| pk.value.provider.to_ascii_lowercase())
        .filter(|p| !p.is_empty())
        .unwrap_or_else(|| BYO_PROVIDER_LABEL.to_string());
    crate::attribution::note_passthrough_target(
        &provider_label,
        if caller_credential { "" } else { pk_id },
    );
    let send_fut = builder.send();
    let sent = match exchange_timeout {
        Some(d) => match tokio::time::timeout(d, send_fut).await {
            Ok(r) => r,
            Err(_) => {
                crate::attribution::note_upstream_wait_end(false);
                return Err(RouteError::of(ProxyError::Bridge(bridge_timeout(d)), &auth));
            }
        },
        None => send_fut.await,
    };
    if sent.is_ok() && !caller_credential {
        crate::attribution::note_confirmed_provider_key(pk_id);
    }
    if sent.is_err() {
        crate::attribution::note_upstream_wait_end(false);
    }
    let upstream_resp = sent.map_err(|e| {
        RouteError::of(
            ProxyError::Bridge(crate::dispatch::reqwest_error_to_bridge(&e, started)),
            &auth,
        )
    })?;

    let status = upstream_resp.status();
    let resp_headers = upstream_resp.headers().clone();
    let upstream_resp = aisix_gateway::tap_upstream_response(upstream_resp);
    // Explicit `text/event-stream` only. Deliberately STRICTER than
    // `dispatch::upstream_body_is_sse`, which the typed relays use: a
    // passthrough route carries arbitrary REST traffic where most responses
    // are not SSE, so an unknown content type buffers — the arm that scans
    // — here, while on a relay that has just asked an LLM to stream the
    // same guess would 502 an upstream that merely mislabels itself. Not
    // drift: see that function's doc comment for why the two populations
    // take opposite defaults.
    let is_sse = response_is_sse(&resp_headers);
    // A success whose bytes the gateway can read.
    let readable =
        status.is_success() && !response_has_non_identity_content_encoding(&resp_headers);
    let success_response_is_encoded = status.is_success() && output_guardrail_active && !readable;
    let bypass_uninspectable_output = success_response_is_encoded
        && !aisix_guardrails::Guardrail::refuses_unevaluable_output(&resolved_chain);

    crate::attribution::note_passthrough_answered(attempt_started);
    let mut telemetry = RouteTelemetry {
        state: state.clone(),
        route_name: route.name.clone(),
        trace: client.trace.clone(),
        provider_label,
        pk_id: pk_id.to_owned(),
        method: method.clone(),
        path: path.clone(),
        request_id: client.request_id.clone(),
        api_key_id: auth.entry.id.clone(),
        caller: auth.caller(),
        jwt: auth.jwt.clone(),
        anonymous: auth.anonymous,
        client_identity,
        client_source_ip: client.source_ip.clone(),
        user_agent: client.user_agent.clone(),
        request_headers: client.request_headers.clone(),
        started,
        attempt_started,
        upstream_latency: None,
        status: status.as_u16(),
        usage: None,
        labelled_usage: None,
        stream_token_buckets: Vec::new(),
        record: None,
        usage_estimated: false,
        estimated_counts: Default::default(),
        provider_request_id: String::new(),
        provider_model_version: String::new(),
        finish_reason: String::new(),
        service_tier: None,
        requested_model,
        metering,
        upstream_ttft_ms: 0,
        downstream_first_ms: None,
        reached_end: false,
        streaming: false,
        error_class: String::new(),
        error_message: String::new(),
        failure_status: None,
        error_detail: Vec::new(),
        error_body_encoded: !status.is_success()
            && response_has_non_identity_content_encoding(upstream_resp.headers()),
        monitor_hits,
        audit: audit_out.clone(),
        captured_prompt,
        content_cap,
        response_text: String::new(),
        guardrail_blocked: false,
        emitted: false,
    };

    // The raw relay keeps error representations untouched, including their
    // `Content-Encoding` and byte length. A successful reply that ignores
    // our identity-only negotiation cannot be parsed safely by either the
    // buffered or SSE output selector, so refuse it before any compressed
    // bytes can become a guardrail input. A configured fail-open output
    // policy still forwards the original representation and records the
    // bypass; fail-closed keeps the refusal contract.
    if success_response_is_encoded {
        if bypass_uninspectable_output {
            tracing::debug!(
                guardrail_hook = "output",
                route = %route.name,
                "cannot inspect an encoded successful passthrough-route response; resolved chain does not fail closed",
            );
            resolved_chain.record_unevaluable_output_bypass(crate::error::TAG_UNSCANNABLE_BODY);
        } else {
            tracing::warn!(
                guardrail_hook = "output",
                route = %route.name,
                "cannot inspect an encoded successful passthrough-route response; blocking",
            );
            return Ok(telemetry.fail_answered(
                snapshot,
                crate::error::guardrail_block_error(
                    "response",
                    None,
                    Some(crate::error::TAG_UNSCANNABLE_BODY),
                ),
            ));
        }
    }

    if is_sse {
        telemetry.streaming = true;
        telemetry.stream_token_buckets = reservation.keys();
        if readable {
            telemetry.record =
                StreamRecord::new(metering, &telemetry.requested_model, &readable_body);
        }
        let stream_hold = reservation.into_stream_hold();
        // Non-success replies, and success replies in a content coding, are
        // opaque relay contracts. They must remain byte-for-byte data: no
        // output guardrail, heartbeat, or SSE parsing may rewrite them.
        if !readable {
            return Ok(stream_opaque_response(
                upstream_resp,
                resp_headers,
                status,
                telemetry,
                &client.request_id,
                stream_hold,
                stream_read_timeout,
            ));
        }
        return Ok(stream_response(
            protocol,
            resolved_chain,
            upstream_resp,
            resp_headers,
            status,
            telemetry,
            &client.request_id,
            stream_hold,
            stream_read_timeout,
        ));
    }

    // ----- buffered response -----

    // A non-SSE answer: the reqwest request carries no built-in timeout,
    // so the body read gets the exchange bound explicitly (same blackhole
    // guard as the send).
    let body_fut = aisix_gateway::upstream_body(upstream_resp);
    let read = match exchange_timeout {
        Some(d) => match tokio::time::timeout(d, body_fut).await {
            Ok(r) => r,
            Err(_) => {
                return Ok(telemetry.fail_answered(snapshot, ProxyError::Bridge(bridge_timeout(d))));
            }
        },
        None => body_fut.await,
    };
    crate::attribution::note_upstream_wait_end(read.is_ok());
    let took = attempt_started.elapsed();
    crate::attribution::note_passthrough_read(took);
    telemetry.upstream_latency = Some(took);
    let resp_body = match read {
        Ok(body) => body,
        Err(e) => {
            let err = if status.is_success() {
                aisix_gateway::upstream_body_read_error(&e, started)
            } else {
                aisix_gateway::BridgeError::upstream_body_unread(status.as_u16(), &e)
            };
            return Ok(telemetry.fail_answered(snapshot, ProxyError::Bridge(err)));
        }
    };

    // Output guardrails govern generated successful answers. A provider's
    // non-success body is its error contract, so preserve its status, headers,
    // and bytes instead of replacing a 4xx/5xx with a local guardrail 422.
    // A 2xx body that reports a failure in-band is the provider's error,
    // relayed as sent like a non-success one, and recorded as a failure.
    let in_band = if status.is_success() {
        body_in_band_error(protocol, &resp_body)
    } else {
        None
    };
    if let Some(err) = &in_band {
        telemetry.record_failure(err);
    }
    let answered = readable && in_band.is_none();
    let requested_model = telemetry.requested_model.clone();
    let call = answered.then_some(crate::token_estimate::RelayedCall {
        model: &requested_model,
        request: &readable_body,
        limiter: &state.limiter,
        reservation: &reservation,
        attempt_started,
    });
    // A caller that leaves while the answer is being counted is recorded by
    // the cancel guard, with the count and as a 499, not by this telemetry.
    crate::attribution::note_requested_model(&requested_model, "");
    telemetry.emitted = true;
    let observed = observe_buffered_response(metering, &resp_body, call).await;
    telemetry.emitted = false;
    let charge = aisix_ratelimit::TokenCharge::new(
        observed.record.charged_tokens,
        observed.record.usage_estimated,
    );
    // Recorded before the guardrails: the upstream billed an answer they
    // refuse too.
    telemetry.usage = observed.usage;
    telemetry.take_record(observed.record, answered);
    reservation.commit_tokens(charge).await;

    if readable && output_guardrail_active {
        let media_text = (protocol != PassthroughProtocol::Raw)
            .then(|| media_answer_text(&resp_body))
            .flatten();
        // The error itself is the provider's failure, not an answer: only what
        // stands beside it is scanned.
        let beside_error = || {
            let mut error = vec!["error"];
            raw_object_members(&resp_body, |key, value| {
                // Some providers describe the error beside it.
                error.extend(
                    ["message", "code", "type", "status", "request_id"]
                        .into_iter()
                        .filter(|name| *name == key && !value.get().starts_with(['{', '['])),
                );
            })?;
            decoded_json_string_values_except_root_keys(&resp_body, &error, &mut None)
                .filter(|text| !text.is_empty())
        };
        let text = match media_text {
            _ if in_band.is_some()
                && matches!(detect_buffered_response_protocol(&resp_body), Ok(None)) =>
            {
                Ok(beside_error())
            }
            Some(text) => Ok(Some(text).filter(|text| !text.is_empty())),
            None => try_buffered_response_guardrail_text(protocol, &resp_body).map(Some),
        };
        let text = match text {
            Ok(text) => text,
            Err(_) if in_band.is_some() => beside_error(),
            Err(err)
                if !aisix_guardrails::Guardrail::refuses_unevaluable_output(&resolved_chain) =>
            {
                tracing::debug!(
                    guardrail_hook = "output",
                    route = %route.name,
                    error = %err,
                    "cannot safely select passthrough-route response text; resolved chain does not fail closed",
                );
                resolved_chain.record_unevaluable_output_bypass(crate::error::TAG_UNSCANNABLE_BODY);
                None
            }
            Err(err) => {
                tracing::warn!(
                    guardrail_hook = "output",
                    route = %route.name,
                    error = %err,
                    "cannot safely select passthrough-route response text; blocking",
                );
                return Ok(telemetry.fail_answered(
                    snapshot,
                    crate::error::guardrail_block_error(
                        "response",
                        None,
                        Some(crate::error::TAG_UNSCANNABLE_BODY),
                    ),
                ));
            }
        };
        if let Some(text) = text {
            let synth = aisix_gateway::ChatResponse {
                provider_fields: Default::default(),
                logprobs: None,
                more_choices: Vec::new(),
                id: String::new(),
                model: route.name.clone(),
                message: aisix_gateway::ChatMessage::assistant(text),
                finish_reason: aisix_gateway::FinishReason::Stop,
                usage: aisix_gateway::UsageStats::default(),
                service_tier: None,
            };
            let (verdict, hits) = aisix_guardrails::Guardrail::check_output_unmaskable_observed(
                &resolved_chain,
                &synth,
            )
            .await;
            telemetry.monitor_hits.extend(hits);
            if let aisix_guardrails::GuardrailVerdict::Block {
                reason,
                guardrail_name,
                unavailable,
            } = verdict
            {
                tracing::warn!(
                    guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                    guardrail_hook = "output",
                    route = %route.name,
                    reason = %reason,
                    "guardrail blocked passthrough-route response",
                );
                return Ok(telemetry.fail_answered(
                    snapshot,
                    crate::error::guardrail_block_error(
                        "response",
                        guardrail_name.as_deref(),
                        unavailable.as_deref(),
                    ),
                ));
            }
        }
    }

    if let Some(err) = observed.response_failure.filter(|_| status.is_success()) {
        telemetry.record_failure(&err);
    }
    if !status.is_success() {
        telemetry.keep_error_detail(&resp_body);
    }
    if let Some(cap) = telemetry.content_cap.filter(|_| readable) {
        telemetry.response_text = response_capture_text(protocol, &resp_body, cap);
    }

    let mut response = Response::builder()
        .status(status)
        .body(Body::from(resp_body))
        .unwrap();
    copy_safe_headers(&resp_headers, response.headers_mut());
    if let Ok(hv) = HeaderValue::from_str(&client.request_id) {
        response
            .headers_mut()
            .insert(header::HeaderName::from_static("x-aisix-request-id"), hv);
    }

    telemetry.reached_end = true;
    telemetry.emit();
    Ok(response)
}

// ---------------------------------------------------------------------------
// Auth
// ---------------------------------------------------------------------------

/// Authenticate the caller per the route's `auth_mode`, ending in a real
/// [`AuthenticatedKey`] in every mode.
async fn authenticate(
    state: &ProxyState,
    snapshot: &aisix_core::AisixSnapshot,
    route: &PassthroughRoute,
    headers: &HeaderMap,
    client: &crate::client_ip::ClientContext,
    method: &Method,
    path: &str,
) -> Result<AuthenticatedKey, ProxyError> {
    let ctx = crate::auth::DenialContext {
        method: method.as_str(),
        path,
        request_id: &client.request_id,
        source_ip: crate::auth::LazySourceIp::Ready(&client.source_ip),
    };
    let denied = |auth_type: &str, reason: &str| {
        state.metrics.record_auth_decision(auth_type, false, reason);
    };
    match route.auth_mode {
        PassthroughAuthMode::GatewayKey => {
            // Read exactly as `/v1/*` reads it: the first credential header
            // present decides, never a fall-through to the next.
            let token = crate::auth::header_credential(headers)
                .unwrap_or(Err(ProxyError::MissingAuth(
                    crate::auth::AUTHORIZATION_LABEL,
                )))
                .inspect_err(|_| crate::auth::note_missing_credential(state, &ctx))?;
            crate::auth::authenticate_token(state, &token, ctx).await
        }
        PassthroughAuthMode::HeaderKey => {
            let name = route.auth_header_name.as_deref().unwrap_or_default();
            let token = headers
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(|v| {
                    aisix_core::forwarded_headers::strip_bearer_scheme(v)
                        .unwrap_or(v)
                        .trim()
                        .to_string()
                })
                .filter(|v| !v.is_empty())
                .ok_or_else(|| {
                    crate::auth::note_missing_credential(state, &ctx);
                    ProxyError::MissingRouteAuthHeader(name.to_string())
                })?;
            crate::auth::authenticate_token(state, &token, ctx).await
        }
        PassthroughAuthMode::Anonymous => {
            let id = route.anonymous_key_id.as_deref().unwrap_or_default();
            let entry = snapshot.apikeys.get_by_id(id).ok_or_else(|| {
                // Operator misconfiguration, not a caller mistake — but
                // never an anonymous pass.
                denied("anonymous", "principal_missing");
                ProxyError::InvalidRequest(format!(
                    "passthrough route {:?} anonymous key is not configured",
                    route.name
                ))
            })?;
            // The bound principal keeps its full lifecycle: a disabled or
            // expired anonymous key closes the route.
            if entry.value.disabled {
                denied("anonymous", "principal_disabled");
                return Err(ProxyError::ApiKeyDisabled);
            }
            if entry.value.expires_at.is_some() && entry.value.is_expired_at(chrono::Utc::now()) {
                denied("anonymous", "principal_expired");
                return Err(ProxyError::ApiKeyExpired);
            }
            state.metrics.record_auth_decision("anonymous", true, "");
            let authed = AuthenticatedKey::new(snapshot, entry, None, true);
            // Verified credentials are noted inside `authenticate_token`;
            // a minted anonymous principal has to note itself, or a caller
            // that hangs up on an anonymous route files no row at all
            // (AISIX-Cloud#1571).
            crate::attribution::note_authenticated(&authed);
            Ok(authed)
        }
    }
}

/// Route-level source allowlist: unset means unrestricted (the schema
/// forces a non-empty list for `anonymous` routes).
fn source_allowed(route: &PassthroughRoute, source_ip: &str) -> bool {
    match route.source_cidrs.as_deref() {
        Some(ranges) if !ranges.is_empty() => crate::client_ip::ip_in_cidrs(source_ip, ranges),
        _ => true,
    }
}

// ---------------------------------------------------------------------------
// Protocol-aware body handling
// ---------------------------------------------------------------------------

/// Concatenated text content of an OpenAI-style `content` value: a plain
/// string, or an array of parts with `{"type":"text","text":...}`.
fn content_text(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// The captured text of ONE chat-envelope message: its content plus the
/// whole serialized `tool_calls` payload, and — when `reasoning` is set —
/// an assistant turn's replayed `reasoning_content`. Telemetry capture
/// only: guardrails read the source-preserving selectors below, which
/// leave tool-call ids out.
///
/// `reasoning` splits the two callers because this helper reads BOTH the
/// request's `messages[]` and the buffered response's `choices[].message`:
/// caller-replayed reasoning is request text and in scope, while reasoning
/// the model generated is out of the output-guardrail scope.
fn message_scan_text(msg: &serde_json::Value, reasoning: bool) -> String {
    let mut parts: Vec<String> = Vec::new();
    let content = msg
        .get("content")
        .map(|c| {
            if reasoning {
                request_content_text(c)
            } else {
                content_text(c)
            }
        })
        .unwrap_or_default();
    if !content.is_empty() {
        parts.push(content);
    }
    if let Some(tool_calls) = msg.get("tool_calls").filter(|t| !t.is_null()) {
        parts.push(tool_calls.to_string());
    }
    if reasoning {
        if let Some(r) = msg
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .filter(|r| !r.is_empty())
        {
            parts.push(r.to_string());
        }
    }
    parts.join("\n")
}

/// Request text of one chat-envelope `content` value, which on this
/// envelope may also be an Anthropic Messages block array: `text` blocks,
/// a `tool_result`'s own content, a replayed `tool_use`'s input, and a
/// replayed `thinking` block — the same slots the typed `/v1/messages`
/// route scans once it has parsed the body. Caller-replayed reasoning is
/// request text, as it is for `reasoning_content` above.
fn request_content_text(v: &serde_json::Value) -> String {
    let serde_json::Value::Array(blocks) = v else {
        return content_text(v);
    };
    blocks
        .iter()
        .filter_map(|b| match b.get("type").and_then(|t| t.as_str()) {
            Some("tool_result") => b.get("content").map(request_content_text),
            Some("tool_use") => b.get("input").map(|i| i.to_string()),
            Some("thinking" | "reasoning") if aisix_gateway::chat::is_reasoning_part(b) => {
                aisix_gateway::chat::reasoning_part_text(b)
            }
            Some("thinking") => b
                .get("thinking")
                .and_then(|t| t.as_str())
                .map(str::to_string),
            _ => b.get("text").and_then(|t| t.as_str()).map(str::to_string),
        })
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The generated text of a buffered Anthropic Messages response carried on
/// the chat envelope: its `text` blocks and each `tool_use` input.
/// `thinking` is generated reasoning and stays out of the output scan.
fn anthropic_message_output_text(v: &serde_json::Value) -> String {
    v.get("content")
        .and_then(|c| c.as_array())
        .into_iter()
        .flatten()
        .filter_map(|b| match b.get("type").and_then(|t| t.as_str()) {
            Some("text") => b.get("text").and_then(|t| t.as_str()).map(str::to_string),
            Some("tool_use") => b.get("input").map(|i| i.to_string()),
            _ => None,
        })
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The Messages body with its reasoning-state envelopes restored or
/// removed; `None` when it carries none, so the body keeps its bytes.
fn replay_messages_envelopes(
    body: &[u8],
    key: Option<&aisix_gateway::reasoning_envelope::EnvelopeKey>,
    target: aisix_provider_anthropic::EnvelopeTarget<'_>,
) -> Option<Vec<u8>> {
    let marker = b"aisix_enc_v1:state_";
    if !body.windows(marker.len()).any(|w| w == marker) {
        return None;
    }
    let value: serde_json::Value = serde_json::from_slice(body).ok()?;
    match aisix_provider_anthropic::replay_envelopes(&value, key, target) {
        std::borrow::Cow::Owned(replayed) => serde_json::to_vec(&replayed).ok(),
        std::borrow::Cow::Borrowed(_) => None,
    }
}

/// The most content a compressed request body is decoded to.
const MAX_DECODED_BODY_BYTES: usize = 50 * 1024 * 1024;

/// A readable copy of a request body whose bytes are not UTF-8 text as sent:
/// one in a gzip or zstd content coding, or JSON behind a Unicode byte-order
/// mark. `None` when the body reads as it is, `Err` when the coding does not
/// decode or its content is over [`MAX_DECODED_BODY_BYTES`] or the request
/// body limit.
fn decode_request_body(
    headers: &HeaderMap,
    body: &Bytes,
    limit_bytes: usize,
) -> Option<Result<Bytes, ()>> {
    let mut codings = headers
        .get_all(header::CONTENT_ENCODING)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(|coding| coding.trim().to_ascii_lowercase())
        .filter(|coding| !coding.is_empty() && coding != "identity");
    let cap = crate::error::body_read_cap(limit_bytes).min(MAX_DECODED_BODY_BYTES);
    let mut content = Vec::new();
    let decoded = match (codings.next().as_deref(), codings.next()) {
        _ if body.is_empty() => return None,
        (Some("gzip" | "x-gzip"), None) => read_within(
            flate2::read::MultiGzDecoder::new(&body[..]),
            &mut content,
            cap,
        ),
        (Some("zstd"), None) => read_zstd_within(body, &mut content, cap),
        _ => return decode_byte_order_mark(body).map(Ok),
    };
    Some(decoded.and_then(|()| {
        let text = decode_byte_order_mark(&content).unwrap_or(Bytes::from(content));
        // UTF-16 text can be longer as UTF-8.
        (text.len() <= cap).then_some(text).ok_or(())
    }))
}

/// Append everything `reader` yields to `out`, unless it fails or takes `out`
/// over `cap`. Reads no further than one byte past it.
fn read_within(reader: impl std::io::Read, out: &mut Vec<u8>, cap: usize) -> Result<(), ()> {
    use std::io::Read;
    let left = (cap - out.len()) as u64;
    reader.take(left + 1).read_to_end(out).map_err(|_| ())?;
    (out.len() <= cap).then_some(()).ok_or(())
}

fn read_zstd_within(mut body: &[u8], out: &mut Vec<u8>, cap: usize) -> Result<(), ()> {
    // The content is one or more frames; the decoder reads one. It yields
    // nothing until a whole window is decoded, so the window is bounded too.
    while !body.is_empty() {
        // A skippable frame carries no content: a magic number, its length and
        // that many bytes.
        if let [0x50..=0x5F, 0x2A, 0x4D, 0x18, a, b, c, d, rest @ ..] = body {
            let length = u32::from_le_bytes([*a, *b, *c, *d]) as usize;
            body = rest.get(length..).ok_or(())?;
            continue;
        }
        let frame = ruzstd::decoding::StreamingDecoder::new_with_max_window_size(
            &mut body,
            MAX_DECODED_BODY_BYTES as u64,
        )
        .map_err(|_| ())?;
        read_within(frame, out, cap)?;
    }
    Ok(())
}

/// The UTF-8 text of a JSON body that starts with a byte-order mark. Only
/// JSON, because other bytes can start with the same values.
fn decode_byte_order_mark(body: &[u8]) -> Option<Bytes> {
    fn utf16(rest: &[u8], unit: fn([u8; 2]) -> u16) -> String {
        let units: Vec<u16> = rest.chunks_exact(2).map(|b| unit([b[0], b[1]])).collect();
        String::from_utf16_lossy(&units)
    }
    fn utf32(rest: &[u8], unit: fn([u8; 4]) -> u32) -> String {
        rest.chunks_exact(4)
            .map(|b| char::from_u32(unit([b[0], b[1], b[2], b[3]])))
            .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
            .collect()
    }
    let text = match body {
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        // Before UTF-16 LE, whose mark is a prefix of this one.
        [0xFF, 0xFE, 0, 0, rest @ ..] => utf32(rest, u32::from_le_bytes),
        [0, 0, 0xFE, 0xFF, rest @ ..] => utf32(rest, u32::from_be_bytes),
        [0xFF, 0xFE, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, u16::from_be_bytes),
        _ => return None,
    };
    raw_json_container_like(text.as_bytes()).then(|| Bytes::from(text))
}

/// The body envelope detected for one exchange. Not configuration:
/// detected per request from the body's top-level keys
/// ([`detect_protocol`]) and sticky for request extraction, stream frames,
/// capture, and usage. Buffered output guardrails independently classify the
/// response envelope, because a provider can return a different compatible
/// envelope than the request. Detection drives extraction only; the relay
/// forwards bytes verbatim regardless.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PassthroughProtocol {
    /// No recognized envelope: guardrails scan every decoded JSON string
    /// value, falling back to one lossy-UTF-8 text when the body is not JSON;
    /// buffered responses are not probed for usage.
    /// A streamed opaque response reports usage from an explicit `usage`
    /// object, or — for the flat token shape agent backends use — only
    /// from a frame the server itself labels one (`event: token_usage`),
    /// see [`frame_delta`].
    Raw,
    /// OpenAI-compatible chat envelope (`messages`, streamed
    /// `choices[].delta.content`, final-chunk / response `usage`).
    OpenaiChat,
    /// Anthropic Messages envelope: a `messages` request addressed to a
    /// `…/messages` path or carrying `anthropic-version`
    /// ([`refine_request_protocol`]). Its guardrail and capture scans are
    /// the chat envelope's — those read both event shapes, which are
    /// disjoint — so the distinction matters for usage, whose cache
    /// counters sit BESIDE the prompt here rather than inside it.
    AnthropicMessages,
    /// OpenAI-compatible legacy completions / FIM envelope (`prompt` [+
    /// `suffix`], streamed `choices[].text`, `usage`).
    OpenaiCompletions,
    /// OpenAI Responses API envelope: `input` on the request, `output`
    /// items on the response, `response.output_text.delta` events while
    /// streaming, and `usage` in the `input_tokens`/`output_tokens`
    /// spelling — carried on the terminal `response.completed` event when
    /// the response streams.
    OpenaiResponses,
}

/// Detection preserves the safety outcome separately from the protocol hint.
/// A malformed root that merely resembles JSON cannot be treated as an opaque
/// raw request: doing so would turn a failed typed selector into a whole-body
/// scan and expose media fields to an external guardrail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonProbe {
    Raw,
    Protocol(PassthroughProtocol),
    Unevaluable(crate::json_splice::SpliceError),
}

/// Detect the request envelope from the body's top-level keys. The three
/// LLM envelopes are structurally exclusive — `messages`, `input` (a string
/// or an array) and `prompt` are each the required carrier field of exactly
/// one API — so real LLM traffic detects unambiguously, and everything else
/// (JSON-RPC, REST, rerank, DashScope native, non-JSON, empty/GET bodies)
/// is `Raw`; [`detect_raw_usage_shape`] then picks out the `Raw` bodies
/// whose unary response is still meterable. An unknown API colliding
/// with a carrier key costs nothing: detection drives extraction only,
/// and extraction degrades to the whole body when the detected shape
/// yields no text.
fn detect_protocol(body: &[u8]) -> PassthroughProtocol {
    // Do not materialize the entire document just to inspect its envelope:
    // a valid request can exceed serde_json::Value's nesting limit in an
    // unrelated forwarded field. The shallow source selector keeps the
    // chosen top-level carrier bounded while preserving the last-key behavior
    // of a JSON map.
    if raw_top_level_last_has_shape(body, "messages", false) {
        PassthroughProtocol::OpenaiChat
    } else if raw_top_level_last_has_shape(body, "input", true) {
        PassthroughProtocol::OpenaiResponses
    } else if raw_top_level_last_has_shape(body, "prompt", true) {
        PassthroughProtocol::OpenaiCompletions
    } else {
        PassthroughProtocol::Raw
    }
}

/// Split the `messages` envelope into OpenAI Chat and Anthropic Messages,
/// which share the request carrier. Anthropic is recognised from what its
/// SDKs always send: the `anthropic-version` header, or a request path
/// ending in `/messages` (`/v1/messages`, a provider-prefixed variant),
/// where OpenAI Chat ends in `/chat/completions`. Neither signal is
/// consulted for any other envelope.
///
/// This is the request-side hint; usage reads the response's own shape
/// first ([`response_usage`], [`frame_parts`]), so a request that carries
/// neither signal is still metered as Anthropic when the reply is one.
fn refine_request_protocol(
    protocol: PassthroughProtocol,
    path: &str,
    headers: &HeaderMap,
) -> PassthroughProtocol {
    if protocol == PassthroughProtocol::OpenaiChat
        && (headers.contains_key("anthropic-version")
            || path.trim_end_matches('/').ends_with("/messages"))
    {
        PassthroughProtocol::AnthropicMessages
    } else {
        protocol
    }
}

/// The two `messages` envelopes, which the guardrail and capture
/// extraction treat as one family.
fn is_messages_family(protocol: PassthroughProtocol) -> bool {
    matches!(
        protocol,
        PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages
    )
}

/// The concrete envelope carried by a buffered provider response. This is
/// intentionally distinct from [`detect_protocol`]: a Chat request may
/// receive a Responses body (and vice versa), so an output guardrail must
/// select visible text from what the provider actually returned.
fn resolve_buffered_response_protocol(
    request_protocol: PassthroughProtocol,
    body: &[u8],
) -> Result<PassthroughProtocol, crate::json_splice::SpliceError> {
    if matches!(request_protocol, PassthroughProtocol::Raw) {
        // Raw traffic deliberately retains its broad decoded-string scan.
        return Ok(PassthroughProtocol::Raw);
    }

    // Every generation response is a JSON object. Anything else (audio, a
    // transcript, a JSON list) is an ordinary body.
    let start = body.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(body);
    let start = start.trim_ascii_start();
    if !start.starts_with(b"{") || start.len() < body.trim_ascii_start().len() {
        // An event stream sent under another content type is a generation
        // response whose events cannot be told apart from here. JSON behind a
        // byte-order mark is one its reader does not decode.
        let event_stream = [b"data:".as_slice(), b"event:"]
            .iter()
            .any(|field| start.starts_with(field))
            || ([b":".as_slice(), b"id:", b"retry:"]
                .iter()
                .any(|field| start.starts_with(field))
                && start
                    .split(|b| matches!(b, b'\n' | b'\r'))
                    .any(|line| line.starts_with(b"data:")));
        if event_stream || decode_byte_order_mark(body).is_some() {
            return Err(crate::json_splice::SpliceError::unevaluable());
        }
        return Ok(PassthroughProtocol::Raw);
    }
    // So is an object that names no generation envelope: a moderation or
    // token-count answer, or a provider's own chat shape.
    Ok(detect_buffered_response_protocol(body)
        .map_err(|_| crate::json_splice::SpliceError::unevaluable())?
        .unwrap_or(PassthroughProtocol::Raw))
}

/// Classify only providers' known response carriers: `None` when the body
/// names none, `Err` when it names one without the content that goes with it,
/// or two that disagree. This uses source slices
/// rather than `Value`, so duplicate response carriers remain visible to the
/// existing selectors and opaque nested data never needs full deserialization.
fn detect_buffered_response_protocol(body: &[u8]) -> Result<Option<PassthroughProtocol>, ()> {
    let object_label = raw_top_level_unique_string(body, "object")?;
    let output = response_top_level_array_values(body, "output")?
        .map(|_| PassthroughProtocol::OpenaiResponses);
    let (has_choices, choices) = buffered_choices_response_protocol(body, object_label.as_deref())?;
    if output.is_some() && has_choices {
        // The two carriers name incompatible envelope families. Neither a
        // request hint nor an empty `choices` array may choose between them.
        return Err(());
    }
    if has_choices
        && choices.is_none()
        && !matches!(
            object_label.as_deref(),
            Some("chat.completion" | "text_completion")
        )
    {
        // Choices that hold nothing readable, and no label to say why.
        return Err(());
    }
    let object = match object_label.as_deref() {
        // An object label only disambiguates an otherwise empty concrete
        // carrier. A bare label could be an opaque provider extension and
        // must not turn a typed fail-closed scan into an empty selector.
        Some("response") if output.is_some() => Some(PassthroughProtocol::OpenaiResponses),
        Some("chat.completion") if has_choices => Some(PassthroughProtocol::OpenaiChat),
        Some("text_completion") if has_choices => Some(PassthroughProtocol::OpenaiCompletions),
        Some("response" | "chat.completion" | "text_completion") => return Err(()),
        Some(_) | None => None,
    };
    let anthropic = match raw_top_level_unique_type(body)?.as_deref() {
        Some("message") => response_top_level_array_values(body, "content")?
            .is_some()
            .then_some(PassthroughProtocol::AnthropicMessages)
            .ok_or(())?,
        Some(_) | None => return select_buffered_response_protocol([output, choices, object]),
    };

    select_buffered_response_protocol([output, choices, object, Some(anthropic)])
}

fn select_buffered_response_protocol<const N: usize>(
    candidates: [Option<PassthroughProtocol>; N],
) -> Result<Option<PassthroughProtocol>, ()> {
    let mut selected = None;
    for candidate in candidates.into_iter().flatten() {
        if let Some(previous) = selected {
            // Chat `choices` beside an Anthropic `type: "message"` body name
            // two envelopes, and each selector reads only its own carrier —
            // so it is as unscannable as `output` beside `choices`.
            if previous != candidate {
                return Err(());
            }
        } else {
            selected = Some(candidate);
        }
    }
    Ok(selected)
}

/// Return every occurrence of a response carrier only when all values are
/// arrays. Repeated Responses and Chat carriers are deliberately retained:
/// the downstream selector scans every client-visible occurrence.
fn response_top_level_array_values<'a>(
    body: &'a [u8],
    key: &str,
) -> Result<Option<Vec<RawJson<'a>>>, ()> {
    let mut values = raw_top_level_values(body, key).ok_or(())?;
    values.retain(|value| value.get() != "null");
    if values.is_empty() {
        return Ok(None);
    }
    if values
        .iter()
        .all(|value| value.get().trim_start().starts_with('['))
    {
        Ok(Some(values))
    } else {
        Err(())
    }
}

/// `choices[].message` and `choices[].text` are mutually exclusive response
/// envelopes. Empty choices need an explicit root `object` hint; they cannot
/// safely inherit the request's protocol.
fn buffered_choices_response_protocol(
    body: &[u8],
    object_label: Option<&str>,
) -> Result<(bool, Option<PassthroughProtocol>), ()> {
    let Some(arrays) = response_top_level_array_values(body, "choices")? else {
        return Ok((false, None));
    };
    let mut selected = None;
    for array in &arrays {
        for choice in raw_array_items(array).ok_or(())? {
            if !raw_is_object(&choice) {
                return Err(());
            }
            let choice_body = choice.get().as_bytes();
            let message = raw_top_level_unique_object(choice_body, "message")?.is_some();
            let text = raw_top_level_unique_string(choice_body, "text")?.is_some();
            let candidate = match (message, text) {
                (true, false) => Some(PassthroughProtocol::OpenaiChat),
                (false, true) => Some(PassthroughProtocol::OpenaiCompletions),
                (false, false) => None,
                // Some compatibility Chat replies retain their legacy
                // `text` alongside the structured message. The response
                // label is the only safe disambiguator; a bare mixed choice
                // remains unevaluable rather than inheriting the request.
                (true, true) => match object_label {
                    Some("chat.completion") => Some(PassthroughProtocol::OpenaiChat),
                    Some("text_completion") => Some(PassthroughProtocol::OpenaiCompletions),
                    _ => return Err(()),
                },
            };
            if let Some(candidate) = candidate {
                if let Some(previous) = selected {
                    if previous != candidate {
                        return Err(());
                    }
                } else {
                    selected = Some(candidate);
                }
            }
        }
    }
    if matches!(selected, Some(PassthroughProtocol::OpenaiCompletions)) && arrays.len() != 1 {
        return Err(());
    }
    Ok((true, selected))
}

fn raw_json_container_like(body: &[u8]) -> bool {
    body.iter()
        .copied()
        .find(|byte| !matches!(*byte, b' ' | b'\t' | b'\n' | b'\r'))
        .is_some_and(|byte| matches!(byte, b'{' | b'['))
}

fn raw_json_scan_error(
    body: &[u8],
    error: crate::json_splice::SpliceError,
) -> crate::json_splice::SpliceError {
    if raw_json_container_like(body) && !error.is_unevaluable() {
        crate::json_splice::SpliceError::unevaluable()
    } else {
        error
    }
}

fn probe_json(body: &[u8]) -> JsonProbe {
    let protocol = detect_protocol(body);
    if !matches!(protocol, PassthroughProtocol::Raw) {
        return JsonProbe::Protocol(protocol);
    }
    if !raw_json_container_like(body) {
        return JsonProbe::Raw;
    }
    match crate::json_splice::validate_json(body) {
        Ok(()) => JsonProbe::Raw,
        Err(error) => JsonProbe::Unevaluable(raw_json_scan_error(body, error)),
    }
}

/// What a `Raw` request says about the usage its unary JSON response reports.
/// Consulted for the BUFFERED response's usage only — guardrail text,
/// capture and every stream frame keep the `Raw` treatment, so a streamed
/// response reports tokens only from a server-labelled usage frame, exactly
/// as any opaque stream does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawUsageShape {
    /// A rerank `/v1/rerank` serves: top-level `query` beside a `documents`
    /// array (Cohere, Jina, DashScope's compatible rerank) or a `passages`
    /// one (NVIDIA's ranking API). Usage is read exactly as `/v1/rerank`
    /// reads it ([`crate::rerank::rerank_usage`]).
    Rerank,
    /// DashScope native service envelope: `{model, input: {…}, parameters}`
    /// (native rerank, multimodal embedding, …). Usage per
    /// [`dashscope_native_usage`].
    DashscopeNative,
    /// Any other JSON object or array. Usage per [`unidentified_usage`].
    Json,
}

/// Classify a body [`detect_protocol`] left `Raw`; `None` for any other
/// protocol, so the three LLM envelopes are never re-read, and for a body
/// that is not JSON — a bodiless poll included, whose every answer would
/// repeat the tokens of the one job it asks about.
fn detect_raw_usage_shape(protocol: PassthroughProtocol, body: &[u8]) -> Option<RawUsageShape> {
    if !matches!(protocol, PassthroughProtocol::Raw) {
        return None;
    }
    if raw_is_array_document(body) {
        return Some(RawUsageShape::Json);
    }
    let fields = ["query", "documents", "passages", "model", "input"];
    let [query, documents, passages, model, input] = raw_top_level_last(body, fields)?;
    let starts =
        |value: Option<RawJson<'_>>, open| value.is_some_and(|v| v.get().starts_with(open));
    let documents = starts(documents, '[') || starts(documents, '"');
    if query.is_some() && (documents || starts(passages, '[')) {
        Some(RawUsageShape::Rerank)
    } else if starts(model, '"') && starts(input, '{') {
        Some(RawUsageShape::DashscopeNative)
    } else {
        Some(RawUsageShape::Json)
    }
}

/// The protocol an exchange is METERED as: which typed endpoint's parser
/// reads its usage, and whether it belongs to the LLM metric tier.
///
/// Finer than [`PassthroughProtocol`], which picks the guardrail and capture
/// selectors: an embeddings request carries the Responses `input` key and an
/// image request the Completions `prompt` key, but their usage is read the
/// way `/v1/embeddings` and `/v1/images/*` read it. Identified by
/// [`metering_protocol`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Metering {
    /// Nothing identified: no usage is read, except an agent backend's
    /// server-labelled token frame ([`agent_token_usage`]).
    #[default]
    Opaque,
    /// Nothing identified, behind a JSON request: as [`Metering::Opaque`],
    /// and a buffered response's [`unidentified_usage`].
    OpaqueJson,
    Chat,
    Anthropic,
    Responses,
    Completions,
    Embeddings,
    Images,
    Speech,
    Rerank,
    /// DashScope's native service envelope: read by its own adapter, and
    /// outside the LLM tier because no typed endpoint serves it.
    DashscopeNative,
}

impl Metering {
    /// Whether the exchange is model inference of a kind a typed endpoint
    /// serves, and so belongs to the LLM request and token families.
    fn llm_tier(self) -> bool {
        !matches!(
            self,
            Metering::Opaque | Metering::OpaqueJson | Metering::DashscopeNative
        )
    }
}

/// Identify the metered protocol. The request path decides the two OpenAI
/// surfaces whose bodies carry another envelope's key — a path ending in
/// `/embeddings`, or in `/images/generations` / `/images/edits` (whose
/// multipart body is not JSON at all) — then the body: the raw rerank and
/// DashScope shapes, and otherwise the request envelope.
fn metering_protocol(
    protocol: PassthroughProtocol,
    raw_shape: Option<RawUsageShape>,
    path: &str,
) -> Metering {
    let path = path.trim_end_matches('/');
    if path.ends_with("/embeddings") {
        return Metering::Embeddings;
    }
    if path.ends_with("/images/generations") || path.ends_with("/images/edits") {
        return Metering::Images;
    }
    if path.ends_with("/audio/speech") {
        return Metering::Speech;
    }
    // Counts tokens and generates nothing, whatever envelope it is asked in.
    if path.ends_with("/messages/count_tokens") || path.ends_with("/responses/input_tokens") {
        return Metering::Opaque;
    }
    match raw_shape {
        Some(RawUsageShape::Rerank) => return Metering::Rerank,
        Some(RawUsageShape::DashscopeNative) => return Metering::DashscopeNative,
        Some(RawUsageShape::Json) => return Metering::OpaqueJson,
        None => {}
    }
    match protocol {
        PassthroughProtocol::Raw => Metering::Opaque,
        PassthroughProtocol::OpenaiChat => Metering::Chat,
        PassthroughProtocol::AnthropicMessages => Metering::Anthropic,
        PassthroughProtocol::OpenaiResponses => Metering::Responses,
        PassthroughProtocol::OpenaiCompletions => Metering::Completions,
    }
}

/// Classify speech by the upstream endpoint the route actually forwards to,
/// which can differ from the caller's path. Other path-specific
/// classifications keep reading the inbound path.
fn forwarded_metering_protocol(
    protocol: PassthroughProtocol,
    raw_shape: Option<RawUsageShape>,
    inbound_path: &str,
    upstream_url: &str,
) -> Metering {
    let inbound = metering_protocol(protocol, raw_shape, inbound_path);
    let Ok(upstream) = Url::parse(upstream_url) else {
        return inbound;
    };
    let forwarded = metering_protocol(protocol, raw_shape, upstream.path());
    if forwarded == Metering::Speech {
        return Metering::Speech;
    }
    if matches!(inbound, Metering::Embeddings | Metering::Images) {
        return inbound;
    }
    if forwarded == Metering::Speech || inbound == Metering::Speech {
        forwarded
    } else {
        inbound
    }
}

/// Cap on the recorded `requested_model` value. The body is the caller's,
/// so the alias is bounded before it reaches telemetry.
const REQUESTED_MODEL_CAP: usize = 128;

/// The model alias the caller addressed: the body's top-level string `model`,
/// whatever the envelope — what a typed endpoint records as
/// `UsageEvent::requested_model`. Empty when the body names none.
/// The Prometheus side is already collapse-guarded (an unregistered name
/// folds to the `unresolved` sentinel), so an arbitrary alias here cannot
/// mint label cardinality.
fn body_model_name(body: &[u8]) -> String {
    raw_top_level_last(body, ["model"])
        .and_then(|[model]| serde_json::from_str::<String>(model?.get()).ok())
        .map(|m| {
            m.chars()
                .filter(|c| !c.is_control())
                .take(REQUESTED_MODEL_CAP)
                .collect::<String>()
        })
        .unwrap_or_default()
}

fn append_scan_text(out: &mut String, text: &str) -> Option<()> {
    if text.is_empty() {
        return Some(());
    }
    let separator = if out.is_empty() { 0 } else { 1 };
    out.try_reserve(separator + text.len()).ok()?;
    if separator != 0 {
        out.push('\n');
    }
    out.push_str(text);
    Some(())
}

fn decoded_json_string_values(body: &[u8]) -> Option<String> {
    crate::json_splice::collect_string_values(body)
        .ok()
        .filter(|out| !out.is_empty())
}

fn try_raw_json_string_values(body: &[u8]) -> Result<String, crate::json_splice::SpliceError> {
    crate::json_splice::collect_string_values(body)
        .map_err(|error| raw_json_scan_error(body, error))
}

fn decoded_json_string_values_vec_where(
    body: &[u8],
    include: impl FnMut(&[crate::json_splice::PathSeg]) -> bool,
) -> Option<Vec<String>> {
    crate::json_splice::collect_string_values_where_vec(body, include)
        .ok()
        .filter(|out| !out.is_empty())
}

/// The string values of a typed carrier in order; a tool call's
/// `arguments` among them read by value
/// ([`aisix_gateway::tool_calls::arguments_scan_text`]); a value of that
/// name anywhere else is read as sent.
fn collect_carrier_values(
    body: &[u8],
    root: Option<&str>,
) -> Result<String, crate::json_splice::SpliceError> {
    use crate::json_splice::PathSeg;
    let key = |seg: &PathSeg, name: &str| matches!(seg, PathSeg::Key(k) if k == name);
    let in_metadata = root == Some("metadata");
    // The upstream's own ciphertext, replayed with the turn that carried it: a
    // short pattern can match it by chance, and then does on every later turn.
    let ciphertext = |path: &[PathSeg]| match (root, path) {
        (
            Some("reasoning_details" | "thinking_blocks"),
            [PathSeg::Index(_), PathSeg::Key(field)],
        ) => matches!(field.as_str(), "data" | "signature"),
        (_, [parents @ .., last]) if key(last, "thought_signature") => {
            let carrier = |name: &str| matches!(name, "extra_content" | "provider_specific_fields");
            root.is_some_and(carrier)
                || parents
                    .iter()
                    .any(|seg| matches!(seg, PathSeg::Key(k) if carrier(k)))
        }
        _ => false,
    };
    crate::json_splice::collect_scan_values_where(body, |path| {
        if ciphertext(path) {
            return None;
        }
        // A Chat call's `function.arguments` or a legacy
        // `function_call.arguments`, `root` naming the key the carrier was
        // read under; not a value of that name in a tool's schema or the
        // caller's metadata.
        let parent_is_call = |seg: Option<&PathSeg>| {
            seg.is_some_and(|s| key(s, "function") || key(s, "function_call"))
        };
        Some(match path.split_last() {
            Some((last, parents)) if key(last, "arguments") => {
                let parent_call = match parents.last() {
                    Some(parent) => parent_is_call(Some(parent)),
                    None => matches!(root, Some("function" | "function_call")),
                };
                parent_call && !in_metadata && !parents.iter().any(|s| key(s, "metadata"))
            }
            _ => false,
        })
    })
}

/// A tool call's arguments selected from source: `arguments` (a JSON string)
/// or an Anthropic `input` (a JSON value), read by value — each parameter
/// name, string value and number on a line of its own. A value serde cannot
/// read (past its nesting limit) is read by its string values instead,
/// under the bounded walker's limits.
fn arguments_source_text(
    raw: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<String> {
    if raw.get().trim_start().starts_with('"') {
        let text = serde_json::from_str::<String>(raw.get()).ok()?;
        return Some(aisix_gateway::tool_calls::arguments_scan_text(&text).into_owned());
    }
    match serde_json::from_str::<serde_json::Value>(raw.get()) {
        Ok(value) => Some(aisix_gateway::tool_calls::arguments_value_scan_text(&value)),
        Err(_) => decoded_json_string_values_including_empty(raw.get().as_bytes(), scan_error),
    }
}

/// [`append_raw_top_level_strings`] for a tool call's `arguments`: each
/// string value read by value.
fn append_raw_top_level_arguments(out: &mut String, body: &[u8], key: &str) -> Option<()> {
    for value in raw_top_level_values(body, key)? {
        if let Ok(text) = serde_json::from_str::<String>(value.get()) {
            append_scan_text(out, &aisix_gateway::tool_calls::arguments_scan_text(&text))?;
        }
    }
    Some(())
}

fn decoded_json_string_values_including_empty(
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<String> {
    match collect_carrier_values(body, None) {
        Ok(values) => Some(values),
        Err(error) => {
            if scan_error.is_none() {
                *scan_error = Some(error);
            }
            None
        }
    }
}

fn mark_unevaluable(scan_error: &mut Option<crate::json_splice::SpliceError>) {
    // A malformed typed carrier is not safe for a raw-body fallback either.
    // Preserve a depth error for observability, but turn every other selector
    // failure into the fail-closed class used at the dispatch boundary.
    if !scan_error.is_some_and(crate::json_splice::SpliceError::is_depth_exceeded) {
        *scan_error = Some(crate::json_splice::SpliceError::unevaluable());
    }
}

fn decoded_json_string_values_except_root_keys(
    body: &[u8],
    excluded: &[&str],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<String> {
    let mut out = String::new();
    for (root, value) in raw_top_level_members_except(body, excluded)? {
        match collect_carrier_values(value.get().as_bytes(), Some(&root)) {
            Ok(values) => append_scan_text(&mut out, &values)?,
            Err(error) => {
                if scan_error.is_none() {
                    *scan_error = Some(error);
                }
                return None;
            }
        }
    }
    Some(out)
}

/// A source fragment selected without asking serde to recursively skip an
/// arbitrary caller-controlled value. The shallow parser below uses bounded
/// stack space while crossing opaque image/document/reasoning payloads; a
/// fragment is only walked with `json_splice` once it is eligible for a
/// guardrail scan, which is where [`crate::json_splice::MAX_JSON_DEPTH`]
/// applies.
#[derive(Clone, Copy)]
struct RawJson<'a> {
    source: &'a str,
}

impl<'a> RawJson<'a> {
    fn get(self) -> &'a str {
        self.source
    }
}

/// Bytes the nested content walk may read, as a multiple of the content's
/// own length, with a floor for small content. Each `tool_result` level reads
/// what is left of the content again, so the walk is quadratic only in how
/// deep it nests: ordinary content of any size stays far below this.
const NESTED_CONTENT_WORK_FACTOR: usize = 32;
const MIN_NESTED_CONTENT_WORK_BYTES: usize = 2 * 1024 * 1024;

fn charge_nested_content_work(budget: &mut usize, bytes: usize) -> Option<()> {
    *budget = budget.checked_sub(bytes)?;
    Some(())
}

fn raw_skip_ws(bytes: &[u8], pos: &mut usize) {
    while bytes
        .get(*pos)
        .is_some_and(|byte| matches!(*byte, b' ' | b'\t' | b'\n' | b'\r'))
    {
        *pos += 1;
    }
}

fn raw_string_end(bytes: &[u8], start: usize) -> Option<usize> {
    (bytes.get(start) == Some(&b'"')).then_some(())?;
    let mut pos = start + 1;
    while let Some(&byte) = bytes.get(pos) {
        match byte {
            b'"' => return Some(pos + 1),
            b'\\' => match bytes.get(pos + 1).copied()? {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => pos += 2,
                b'u' => {
                    let hex = bytes.get(pos + 2..pos + 6)?;
                    hex.iter().all(u8::is_ascii_hexdigit).then_some(())?;
                    pos += 6;
                }
                _ => return None,
            },
            0..=0x1f => return None,
            _ => pos += 1,
        }
    }
    None
}

/// Find one raw JSON value's end without recursively deserializing it. The
/// caller enforces object/array separators around the returned span. The
/// pairing stack is capped at the guardrail traversal bound; farther opaque
/// descendants keep only a depth count so an image/document can remain
/// source-preserved without allocating one selector frame per nested value.
fn raw_value_end(bytes: &[u8], start: usize) -> Option<usize> {
    match bytes.get(start).copied()? {
        b'"' => raw_string_end(bytes, start),
        b'{' | b'[' => {
            let mut pos = start;
            let mut frames = Vec::new();
            let mut opaque_depth = 0usize;
            while let Some(&byte) = bytes.get(pos) {
                match byte {
                    b'"' => pos = raw_string_end(bytes, pos)?,
                    b'{' | b'[' => {
                        if frames.len() < crate::json_splice::MAX_JSON_DEPTH {
                            frames.push(byte);
                        } else {
                            opaque_depth = opaque_depth.checked_add(1)?;
                        }
                        pos += 1;
                    }
                    b'}' | b']' => {
                        if opaque_depth > 0 {
                            opaque_depth -= 1;
                        } else {
                            let opener = frames.pop()?;
                            if !matches!((opener, byte), (b'{', b'}') | (b'[', b']')) {
                                return None;
                            }
                        }
                        pos += 1;
                        if frames.is_empty() && opaque_depth == 0 {
                            return Some(pos);
                        }
                    }
                    _ => pos += 1,
                }
            }
            None
        }
        _ => {
            let mut pos = start;
            while bytes.get(pos).is_some_and(|byte| {
                !matches!(*byte, b',' | b']' | b'}' | b' ' | b'\t' | b'\n' | b'\r')
            }) {
                pos += 1;
            }
            let token = bytes.get(start..pos)?;
            if token == b"true" || token == b"false" || token == b"null" {
                Some(pos)
            } else {
                crate::json_splice::is_json_number(token).then_some(pos)
            }
        }
    }
}

/// Visit a root object's source members without `RawValue` / `IgnoredAny`.
/// The caller-facing relay keeps opaque payloads raw, and this parser must do
/// the same rather than making their nesting a guardrail traversal.
fn raw_object_members<'a>(body: &'a [u8], mut visit: impl FnMut(&str, RawJson<'a>)) -> Option<()> {
    let source = std::str::from_utf8(body).ok()?;
    let bytes = source.as_bytes();
    let mut pos = 0;
    raw_skip_ws(bytes, &mut pos);
    (bytes.get(pos) == Some(&b'{')).then_some(())?;
    pos += 1;
    loop {
        raw_skip_ws(bytes, &mut pos);
        if bytes.get(pos) == Some(&b'}') {
            pos += 1;
            raw_skip_ws(bytes, &mut pos);
            return (pos == bytes.len()).then_some(());
        }
        let key_start = pos;
        let key_end = raw_string_end(bytes, key_start)?;
        let key = serde_json::from_slice::<String>(&bytes[key_start..key_end]).ok()?;
        pos = key_end;
        raw_skip_ws(bytes, &mut pos);
        (bytes.get(pos) == Some(&b':')).then_some(())?;
        pos += 1;
        raw_skip_ws(bytes, &mut pos);
        let value_start = pos;
        let value_end = raw_value_end(bytes, value_start)?;
        visit(
            &key,
            RawJson {
                source: &source[value_start..value_end],
            },
        );
        pos = value_end;
        raw_skip_ws(bytes, &mut pos);
        match bytes.get(pos) {
            Some(b',') => pos += 1,
            Some(b'}') => {
                pos += 1;
                raw_skip_ws(bytes, &mut pos);
                return (pos == bytes.len()).then_some(());
            }
            _ => return None,
        }
    }
}

/// Source values of all occurrences of one top-level key. The shallow source
/// selector keeps repeated keys separate without recursively deserializing
/// unrelated forwarded fields.
fn raw_top_level_values<'a>(body: &'a [u8], wanted_key: &str) -> Option<Vec<RawJson<'a>>> {
    let mut values = Vec::new();
    raw_object_members(body, |key, value| {
        if key == wanted_key {
            values.push(value);
        }
    })?;
    Some(values)
}

/// The value of each of `keys` at the top level of an object, the last one
/// where a key repeats, as a materialized JSON map would hold. `None` when
/// `body` is not an object.
fn raw_top_level_last<'a, const N: usize>(
    body: &'a [u8],
    keys: [&str; N],
) -> Option<[Option<RawJson<'a>>; N]> {
    let mut last = [None; N];
    raw_object_members(body, |key, value| {
        if let Some(at) = keys.iter().position(|wanted| *wanted == key) {
            last[at] = Some(value);
        }
    })?;
    Some(last)
}

/// Whether `body` is one JSON array.
fn raw_is_array_document(body: &[u8]) -> bool {
    let mut pos = 0;
    raw_skip_ws(body, &mut pos);
    if body.get(pos) != Some(&b'[') || std::str::from_utf8(body).is_err() {
        return false;
    }
    raw_value_end(body, pos).is_some_and(|mut end| {
        raw_skip_ws(body, &mut end);
        end == body.len()
    })
}

/// Source values of top-level keys other than `excluded`, each with its
/// key. Known opaque carriers are skipped before their internals are
/// traversed for a scan.
fn raw_top_level_members_except<'a>(
    body: &'a [u8],
    excluded: &[&str],
) -> Option<Vec<(String, RawJson<'a>)>> {
    let mut values = Vec::new();
    raw_object_members(body, |key, value| {
        if !excluded.contains(&key) {
            values.push((key.to_owned(), value));
        }
    })?;
    Some(values)
}

/// Match the last source occurrence, the same duplicate-key convention a
/// materialized JSON map used before protocol detection became shallow.
/// `allow_string` is for the Responses and Completions bare-string forms;
/// Chat requires an array of messages.
fn raw_top_level_last_has_shape(body: &[u8], key: &str, allow_string: bool) -> bool {
    let mut last = None;
    raw_object_members(body, |candidate, value| {
        if candidate == key {
            last = Some(value);
        }
    })
    .and(last)
    .is_some_and(|value| match value.get().trim_start().as_bytes().first() {
        Some(b'[') => true,
        Some(b'"') => allow_string,
        _ => false,
    })
}

/// The source value of a top-level key that may appear once. A `null` is the
/// same as no value: some servers send every field of a delta, unused ones
/// `null`.
fn raw_top_level_unique_value<'a>(body: &'a [u8], key: &str) -> Result<Option<RawJson<'a>>, ()> {
    let mut values = raw_top_level_values(body, key).ok_or(())?;
    match values.len() {
        0 => Ok(None),
        1 => Ok(values.pop().filter(|value| value.get() != "null")),
        _ => Err(()),
    }
}

fn raw_is_object(raw: &RawJson<'_>) -> bool {
    raw.get().trim_start().starts_with('{')
}

fn raw_array_items<'a>(raw: &RawJson<'a>) -> Option<Vec<RawJson<'a>>> {
    let source = raw.get();
    let bytes = source.as_bytes();
    let mut pos = 0;
    raw_skip_ws(bytes, &mut pos);
    (bytes.get(pos) == Some(&b'[')).then_some(())?;
    pos += 1;
    let mut values = Vec::new();
    loop {
        raw_skip_ws(bytes, &mut pos);
        if bytes.get(pos) == Some(&b']') {
            pos += 1;
            raw_skip_ws(bytes, &mut pos);
            return (pos == bytes.len()).then_some(values);
        }
        let value_start = pos;
        let value_end = raw_value_end(bytes, value_start)?;
        values.push(RawJson {
            source: &source[value_start..value_end],
        });
        pos = value_end;
        raw_skip_ws(bytes, &mut pos);
        match bytes.get(pos) {
            Some(b',') => pos += 1,
            Some(b']') => {
                pos += 1;
                raw_skip_ws(bytes, &mut pos);
                return (pos == bytes.len()).then_some(values);
            }
            _ => return None,
        }
    }
}

/// `true` only for an unambiguous typed item. Conflicting or non-string
/// duplicate `type` fields stay in the output scan rather than becoming a
/// way to hide content.
fn raw_object_has_only_types(raw: &RawJson<'_>, allowed: &[&str]) -> bool {
    let Some(values) = raw_top_level_values(raw.get().as_bytes(), "type") else {
        return false;
    };
    let mut types = values
        .into_iter()
        .map(|value| serde_json::from_str::<String>(value.get()).ok());
    let Some(Some(first)) = types.next() else {
        return false;
    };
    allowed.iter().any(|allowed| first == *allowed)
        && types.all(|kind| kind.as_deref() == Some(first.as_str()))
}

fn raw_top_level_unique_type(body: &[u8]) -> Result<Option<String>, ()> {
    let mut types = raw_top_level_values(body, "type")
        .ok_or(())?
        .into_iter()
        .map(|value| serde_json::from_str::<String>(value.get()).ok());
    let Some(Some(first)) = types.next() else {
        return Ok(None);
    };
    Ok(types
        .all(|kind| kind.as_deref() == Some(first.as_str()))
        .then_some(first))
}

fn raw_top_level_items_have_only_types(body: &[u8], key: &str, allowed: &[&str]) -> Option<bool> {
    let values = raw_top_level_values(body, key)?;
    Some(
        !values.is_empty()
            && values
                .iter()
                .all(|value| raw_object_has_only_types(value, allowed)),
    )
}

fn append_raw_string_value(out: &mut String, raw: &RawJson<'_>) -> Option<()> {
    append_scan_text(out, &serde_json::from_str::<String>(raw.get()).ok()?)?;
    Some(())
}

fn append_raw_top_level_strings(out: &mut String, body: &[u8], key: &str) -> Option<()> {
    for value in raw_top_level_values(body, key)? {
        // A valid but wrongly typed nominal text field must not make its
        // opaque object/array sibling content eligible for a whole-body raw
        // fallback at the guardrail boundary.
        if let Ok(value) = serde_json::from_str::<String>(value.get()) {
            append_scan_text(out, &value)?;
        }
    }
    Some(())
}

fn append_typed_top_level_strings(
    out: &mut String,
    body: &[u8],
    key: &str,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    let Some(values) = raw_top_level_values(body, key) else {
        mark_unevaluable(scan_error);
        return None;
    };
    for value in values {
        let Ok(value) = serde_json::from_str::<String>(value.get()) else {
            mark_unevaluable(scan_error);
            return None;
        };
        append_scan_text(out, &value)?;
    }
    Some(())
}

fn raw_top_level_string_values(body: &[u8], key: &str) -> Option<Vec<String>> {
    raw_top_level_values(body, key)?
        .into_iter()
        .filter(|value| value.get() != "null")
        .map(|value| serde_json::from_str::<String>(value.get()).ok())
        .collect()
}

fn raw_top_level_unique_string(body: &[u8], key: &str) -> Result<Option<String>, ()> {
    raw_top_level_unique_value(body, key)?
        .map(|value| serde_json::from_str(value.get()).map_err(|_| ()))
        .transpose()
}

fn raw_top_level_unique_index(body: &[u8], key: &str) -> Result<Option<usize>, ()> {
    raw_top_level_unique_value(body, key)?
        .map(|value| serde_json::from_str(value.get()).map_err(|_| ()))
        .transpose()
}

fn raw_top_level_unique_object<'a>(body: &'a [u8], key: &str) -> Result<Option<RawJson<'a>>, ()> {
    match raw_top_level_unique_value(body, key)? {
        Some(value) if !raw_is_object(&value) => Err(()),
        value => Ok(value),
    }
}

fn raw_top_level_unique_array<'a>(body: &'a [u8], key: &str) -> Result<Option<RawJson<'a>>, ()> {
    match raw_top_level_unique_value(body, key)? {
        Some(value) if !value.get().starts_with('[') => Err(()),
        value => Ok(value),
    }
}

/// The typed content extractors inspect a bare string or the direct `text`
/// field of typed parts. Keep that boundary when walking raw source, so image
/// and document payloads never reach external guardrails as text.
fn append_raw_text_value(
    out: &mut String,
    raw: &RawJson<'_>,
    strict_content_parts: bool,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    let value = raw.get().trim_start();
    if value.starts_with('"') {
        return append_raw_string_value(out, raw);
    }
    if !value.starts_with('[') {
        return Some(());
    }
    for part in raw_array_items(raw)? {
        if !raw_is_object(&part) {
            if strict_content_parts {
                mark_unevaluable(scan_error);
                return None;
            }
            continue;
        }
        let part_body = part.get().as_bytes();
        let kind = match raw_top_level_unique_type(part_body) {
            Ok(kind) => kind,
            Err(()) => {
                mark_unevaluable(scan_error);
                return None;
            }
        };
        if strict_content_parts && matches!(kind.as_deref(), Some("input_text" | "text")) {
            append_typed_top_level_strings(out, part_body, "text", scan_error)?;
        } else {
            append_raw_top_level_strings(out, part_body, "text")?;
            if kind.as_deref() == Some("refusal") {
                append_raw_top_level_strings(out, part_body, "refusal")?;
            }
        }
    }
    Some(())
}

/// Source-preserving request text from Chat content parts and Anthropic
/// content blocks: `text`, `refusal`, a `tool_use` name and input, plaintext
/// `thinking`, a `search_result`, and what a `document` holds as text. Images,
/// files (base64, URL or PDF documents) and signed `redacted_thinking`
/// payloads are deliberately opaque. An ambiguous duplicate `type` is scanned
/// as source rather than becoming a bypass. The content of a `tool_result` or
/// `mcp_tool_result` goes to `tool_results`.
fn append_chat_request_content_strings(
    out: &mut String,
    tool_results: &mut String,
    content: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    enum Work<'a> {
        Content {
            value: RawJson<'a>,
            depth: usize,
            in_tool_result: bool,
        },
        Block {
            value: RawJson<'a>,
            depth: usize,
            in_tool_result: bool,
        },
    }

    // `tool_result.content` can itself contain another `tool_result`. Keep
    // that caller-controlled nesting off the Rust call stack. This measures
    // the content-carrier depth, while a wide valid array stays valid just as
    // it does for the byte scanner's frame stack. A carrier at the cap still
    // scans; only one more nested carrier is unevaluable.
    let mut budget = content
        .get()
        .len()
        .saturating_mul(NESTED_CONTENT_WORK_FACTOR)
        .max(MIN_NESTED_CONTENT_WORK_BYTES);
    let mut work = vec![Work::Content {
        value: *content,
        depth: 0,
        in_tool_result: false,
    }];
    while let Some(work_item) = work.pop() {
        let (Work::Content { in_tool_result, .. } | Work::Block { in_tool_result, .. }) = work_item;
        let out = if in_tool_result {
            &mut *tool_results
        } else {
            &mut *out
        };
        match work_item {
            Work::Content { value, depth, .. } => {
                let value_text = value.get().trim_start();
                if value_text.starts_with('"') {
                    append_raw_string_value(out, &value)?;
                    continue;
                }
                if !value_text.starts_with('[') {
                    // `null` is the normal empty assistant-content shape;
                    // every other non-string/non-array carrier cannot be
                    // selected without treating arbitrary source as text.
                    if value_text != "null" {
                        mark_unevaluable(scan_error);
                        return None;
                    }
                    continue;
                }
                // Push backwards so the LIFO work stack preserves the
                // previous depth-first, source-order traversal.
                if charge_nested_content_work(&mut budget, value.get().len()).is_none() {
                    mark_unevaluable(scan_error);
                    return None;
                }
                let Some(blocks) = raw_array_items(&value) else {
                    mark_unevaluable(scan_error);
                    return None;
                };
                work.extend(blocks.into_iter().rev().map(|block| Work::Block {
                    value: block,
                    depth,
                    in_tool_result,
                }));
            }
            Work::Block {
                value: block,
                depth,
                ..
            } => {
                if !raw_is_object(&block) {
                    mark_unevaluable(scan_error);
                    return None;
                }
                let block_body = block.get().as_bytes();
                // Read three times below: its types twice, then its content.
                if charge_nested_content_work(&mut budget, block_body.len().saturating_mul(3))
                    .is_none()
                {
                    mark_unevaluable(scan_error);
                    return None;
                }
                let Some(types) = raw_top_level_values(block_body, "type") else {
                    mark_unevaluable(scan_error);
                    return None;
                };
                let kind = match raw_top_level_unique_type(block_body) {
                    Ok(kind) => kind,
                    Err(()) => {
                        mark_unevaluable(scan_error);
                        return None;
                    }
                };
                if !types.is_empty() && kind.is_none() {
                    append_scan_text(
                        out,
                        &decoded_json_string_values_including_empty(block_body, scan_error)?,
                    )?;
                    continue;
                }
                match kind.as_deref() {
                    Some("redacted_thinking") => {}
                    Some(
                        kind @ ("tool_result" | "mcp_tool_result" | "search_result" | "document"),
                    ) => {
                        let is_tool_result = matches!(kind, "tool_result" | "mcp_tool_result");
                        if !is_tool_result {
                            for key in ["title", "context", "text"] {
                                append_raw_top_level_strings(out, block_body, key)?;
                            }
                        }
                        let nested = if kind == "document" {
                            document_source_content(out, block_body)
                        } else {
                            raw_top_level_values(block_body, "content")
                        };
                        let Some(mut nested) = nested else {
                            mark_unevaluable(scan_error);
                            return None;
                        };
                        if !is_tool_result {
                            nested.retain(|value| value.get().starts_with(['"', '[']));
                        }
                        if nested.is_empty() {
                            continue;
                        }
                        let Some(depth) = depth
                            .checked_add(1)
                            .filter(|depth| *depth <= crate::json_splice::MAX_JSON_DEPTH)
                        else {
                            if scan_error.is_none() {
                                *scan_error =
                                    Some(crate::json_splice::SpliceError::depth_exceeded());
                            }
                            return None;
                        };
                        work.extend(nested.into_iter().rev().map(|value| Work::Content {
                            value,
                            depth,
                            in_tool_result: in_tool_result || is_tool_result,
                        }));
                    }
                    Some("tool_use" | "mcp_tool_use") => {
                        append_raw_top_level_strings(out, block_body, "name")?;
                        let Some(inputs) = raw_top_level_values(block_body, "input") else {
                            mark_unevaluable(scan_error);
                            return None;
                        };
                        for input in inputs {
                            append_scan_text(out, &arguments_source_text(&input, scan_error)?)?;
                        }
                    }
                    Some("thinking") => {
                        append_reasoning_part_strings(out, block_body, "thinking", scan_error)?
                    }
                    Some("reasoning") => {
                        append_reasoning_part_strings(out, block_body, "summary", scan_error)?;
                        append_raw_top_level_strings(out, block_body, "text")?
                    }
                    Some("text") => {
                        append_typed_top_level_strings(out, block_body, "text", scan_error)?
                    }
                    Some("refusal") => {
                        append_raw_top_level_strings(out, block_body, "refusal")?;
                        append_raw_top_level_strings(out, block_body, "text")?
                    }
                    _ => append_raw_top_level_strings(out, block_body, "text")?,
                }
            }
        }
    }
    Some(())
}

/// The text a `document` block's `source` holds inline: a `text` source's
/// `data` is appended, a `content` source's blocks are returned. A base64 or
/// URL source is a file.
fn document_source_content<'a>(out: &mut String, block_body: &'a [u8]) -> Option<Vec<RawJson<'a>>> {
    let mut nested = Vec::new();
    for source in raw_top_level_values(block_body, "source")? {
        if !raw_is_object(&source) {
            continue;
        }
        let source_body = source.source.as_bytes();
        match raw_top_level_unique_type(source_body).ok()?.as_deref() {
            Some("text") => append_raw_top_level_strings(out, source_body, "data")?,
            Some("content") => nested.extend(raw_top_level_values(source_body, "content")?),
            _ => {}
        }
    }
    Some(nested)
}

/// Request text of a replayed reasoning part's `key`: an Anthropic
/// `thinking` string, or the entry array of Mistral's `thinking` and
/// Databricks' `reasoning.summary` — each entry's `text`, every duplicate
/// included, the same text the typed chat route reads through
/// `aisix_gateway::chat::reasoning_part_slots`. A signed entry is scanned
/// too; nothing on this route is rewritten. Opaque members beside the text
/// (`signature`, `encrypted_content`) are never scan text. A carrier of
/// another shape is read the same way rather than refused: an object for
/// its `text`, a bare string as text, anything else as nothing.
fn append_reasoning_part_strings(
    out: &mut String,
    block_body: &[u8],
    key: &str,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    let Some(values) = raw_top_level_values(block_body, key) else {
        mark_unevaluable(scan_error);
        return None;
    };
    for value in values {
        match raw_array_items(&value) {
            Some(entries) => {
                for entry in entries {
                    append_reasoning_entry_strings(out, &entry, scan_error)?;
                }
            }
            None if value.get().trim_start().starts_with('[') => {
                mark_unevaluable(scan_error);
                return None;
            }
            None => append_reasoning_entry_strings(out, &value, scan_error)?,
        }
    }
    Some(())
}

fn append_reasoning_entry_strings(
    out: &mut String,
    entry: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    let source = entry.get().trim_start();
    if raw_is_object(entry) {
        let Some(texts) = raw_top_level_values(entry.get().as_bytes(), "text") else {
            mark_unevaluable(scan_error);
            return None;
        };
        for text in texts {
            append_scan_text(
                out,
                &decoded_json_string_values_including_empty(text.get().as_bytes(), scan_error)?,
            )?;
        }
    } else if source.starts_with('"') {
        let Ok(decoded) = serde_json::from_str::<String>(source) else {
            mark_unevaluable(scan_error);
            return None;
        };
        append_scan_text(out, &decoded)?;
    }
    Some(())
}

/// The request text a guardrail reads, one entry per message with the role
/// that said it, so a rule narrowed to the user's messages or to the latest
/// turn reads what it would on the typed endpoint. What no message carries
/// (instructions, tool definitions, every other field) is the first, system
/// one.
#[derive(Default)]
struct RequestScan {
    messages: Vec<(aisix_gateway::Role, String)>,
    /// The body names no roles, or one that cannot be read: it is checked as
    /// one user text.
    whole: bool,
}

impl RequestScan {
    fn whole(text: String) -> Self {
        Self {
            messages: vec![(aisix_gateway::Role::User, text)],
            whole: true,
        }
    }

    fn text(&self) -> String {
        self.messages
            .iter()
            .map(|(_, text)| text.as_str())
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// A message with no text is kept: it can still be where a turn ends.
    fn into_chat_messages(self) -> Vec<aisix_gateway::ChatMessage> {
        use aisix_gateway::{ChatMessage, Role};
        if self.whole {
            return vec![ChatMessage::user(self.text())];
        }
        self.messages
            .into_iter()
            .map(|(role, text)| match role {
                Role::System | Role::Developer => ChatMessage::system(text),
                Role::User => ChatMessage::user(text),
                Role::Assistant => ChatMessage::assistant(text),
                Role::Tool | Role::Function => ChatMessage::tool(text),
            })
            .collect()
    }
}

fn append_chat_request_message_strings(
    scan: &mut RequestScan,
    message: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    if !raw_is_object(message) {
        mark_unevaluable(scan_error);
        return None;
    }
    let message_body = message.get().as_bytes();
    let role = raw_top_level_unique_value(message_body, "role")
        .ok()
        .flatten()
        .and_then(|role| serde_json::from_str::<aisix_gateway::Role>(role.get()).ok());
    let mut excluded = vec![
        "content",
        "tool_calls",
        "reasoning_content",
        "reasoning",
        "tool_call_id",
    ];
    excluded.extend(role.map(|_| "role"));
    let mut text =
        decoded_json_string_values_except_root_keys(message_body, &excluded, scan_error)?;
    let out = &mut text;
    let mut tool_results = String::new();
    let Some(contents) = raw_top_level_values(message_body, "content") else {
        mark_unevaluable(scan_error);
        return None;
    };
    for content in contents {
        append_chat_request_content_strings(out, &mut tool_results, &content, scan_error)?;
    }
    let Some(tool_calls) = raw_top_level_values(message_body, "tool_calls") else {
        mark_unevaluable(scan_error);
        return None;
    };
    for tool_calls in tool_calls {
        append_chat_request_tool_call_strings(out, &tool_calls, scan_error)?;
    }
    append_raw_top_level_strings(out, message_body, "reasoning_content")?;
    append_raw_top_level_strings(out, message_body, "reasoning")?;
    // An Anthropic user message answers a tool call beside what the user says.
    if role == Some(aisix_gateway::Role::User) && !tool_results.is_empty() {
        let only_tool_results = text.is_empty();
        scan.messages
            .push((aisix_gateway::Role::Tool, tool_results));
        if only_tool_results {
            return Some(());
        }
    } else {
        append_scan_text(out, &tool_results)?;
    }
    scan.whole |= role.is_none();
    scan.messages
        .push((role.unwrap_or(aisix_gateway::Role::User), text));
    Some(())
}

/// Every string of a replayed `tool_calls` carrier except each call's id
/// keys: a tool-call id is an opaque handle, never scan text.
fn append_chat_request_tool_call_strings(
    out: &mut String,
    tool_calls: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    if !tool_calls.get().trim_start().starts_with('[') {
        return append_scan_text(
            out,
            &decoded_json_string_values_including_empty(tool_calls.get().as_bytes(), scan_error)?,
        );
    }
    let Some(calls) = raw_array_items(tool_calls) else {
        mark_unevaluable(scan_error);
        return None;
    };
    for call in calls {
        let text = if raw_is_object(&call) {
            decoded_json_string_values_except_root_keys(
                call.get().as_bytes(),
                &aisix_gateway::tool_calls::TOOL_CALL_ID_KEYS,
                scan_error,
            )?
        } else {
            decoded_json_string_values_including_empty(call.get().as_bytes(), scan_error)?
        };
        append_scan_text(out, &text)?;
    }
    Some(())
}

fn decoded_chat_request_scan(
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<RequestScan> {
    let mut out = decoded_json_string_values_except_root_keys(
        body,
        &["model", "system", "messages"],
        scan_error,
    )?;
    let Some(system_values) = raw_top_level_values(body, "system") else {
        mark_unevaluable(scan_error);
        return None;
    };
    for system in system_values {
        let mut nested = String::new();
        append_chat_request_content_strings(&mut out, &mut nested, &system, scan_error)?;
        append_scan_text(&mut out, &nested)?;
    }
    let Some(message_values) = raw_top_level_values(body, "messages") else {
        mark_unevaluable(scan_error);
        return None;
    };
    let mut scan = RequestScan {
        messages: vec![(aisix_gateway::Role::System, out)],
        // Which of two `messages` the upstream reads is its own choice, so
        // neither can decide what the latest turn is.
        whole: message_values.len() != 1,
    };
    for array in message_values {
        // The selected (last) carrier made this a Chat envelope. Preserve
        // other duplicate source values without turning a malformed earlier
        // carrier into a whole-body fallback that exposes opaque media.
        let Some(messages) = raw_array_items(&array) else {
            mark_unevaluable(scan_error);
            return None;
        };
        for message in messages {
            append_chat_request_message_strings(&mut scan, &message, scan_error)?;
        }
    }
    Some(scan)
}

/// A function or custom tool's result, read from source as
/// `/v1/responses` reads it (`responses::tool_output_scan_text`).
fn append_tool_output(
    out: &mut String,
    raw: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    if !raw.get().starts_with('[') {
        return append_tool_output_value(out, raw, false, scan_error);
    }
    for element in &raw_array_items(raw)? {
        append_tool_output_value(out, element, true, scan_error)?;
    }
    Some(())
}

fn append_tool_output_value(
    out: &mut String,
    raw: &RawJson<'_>,
    in_list: bool,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    if raw.get().starts_with('"') {
        return append_raw_string_value(out, raw);
    }
    if raw_is_object(raw) {
        let is_part = in_list
            && serde_json::from_str(raw.get())
                .is_ok_and(|value| crate::responses::is_tool_output_part(&value));
        // Read by value below, a repeated `text` would show only its last.
        if is_part || raw_top_level_values(raw.get().as_bytes(), "text")?.len() > 1 {
            append_raw_top_level_strings(out, raw.get().as_bytes(), "text")?;
        }
        if is_part {
            return Some(());
        }
    }
    append_scan_text(out, &arguments_source_text(raw, scan_error)?)
}

fn append_responses_item_strings(
    out: &mut String,
    item: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    // An embeddings, moderations or token-count `input` shares this
    // envelope: a list of texts, of token ids, or of token id lists.
    if item.get().starts_with('"') {
        return append_raw_string_value(out, item);
    }
    if raw_is_token_ids(item) {
        return Some(());
    }
    if !raw_is_object(item) {
        mark_unevaluable(scan_error);
        return None;
    }
    let item_body = item.get().as_bytes();
    let text_keys = [
        "content",
        "output",
        "reason",
        "summary",
        "name",
        "arguments",
        "input",
    ];
    // Opaque handles and ciphertext are never scan text, matching the typed
    // `/v1/responses` scan: `call_id` / `approval_request_id` on every item,
    // the `id` of a tool call, tool result, item reference, MCP approval
    // request or reasoning item, and the `encrypted_content` of a
    // reasoning or compaction item.
    let kind = raw_top_level_unique_type(item_body).ok().flatten();
    let kind = kind.as_deref().unwrap_or_default();
    let tool_output = raw_top_level_values(item_body, "type")?.iter().any(|kind| {
        matches!(
            serde_json::from_str::<String>(kind.get()).as_deref(),
            Ok("function_call_output" | "custom_tool_call_output")
        )
    });
    let mut excluded = text_keys.to_vec();
    excluded.extend(["call_id", "approval_request_id"]);
    if matches!(raw_top_level_unique_string(item_body, "role"), Ok(Some(_))) {
        excluded.push("role");
    }
    if kind == "message" {
        excluded.push("type");
    }
    if kind.ends_with("_call")
        || kind.ends_with("_call_output")
        || matches!(
            kind,
            "item_reference" | "mcp_approval_request" | "reasoning"
        )
    {
        excluded.push("id");
    }
    if matches!(kind, "reasoning" | "compaction") {
        excluded.push("encrypted_content");
    }
    // The generated image's base64 bytes.
    if kind == "image_generation_call" {
        excluded.push("result");
    }
    append_scan_text(
        out,
        &decoded_json_string_values_except_root_keys(item_body, &excluded, scan_error)?,
    )?;
    for key in text_keys {
        for value in raw_top_level_values(item_body, key)? {
            if key == "arguments" {
                append_scan_text(out, &arguments_source_text(&value, scan_error)?)?;
            } else if key == "output" && tool_output {
                append_tool_output(out, &value, scan_error)?;
            } else {
                append_raw_text_value(out, &value, key == "content", scan_error)?;
            }
        }
    }
    Some(())
}

/// A number, or an array of nothing but numbers: token ids, which hold no
/// text a guardrail reads.
fn raw_is_token_ids(raw: &RawJson<'_>) -> bool {
    let is_number = |raw: &RawJson<'_>| crate::json_splice::is_json_number(raw.get().as_bytes());
    is_number(raw) || raw_array_items(raw).is_some_and(|items| items.iter().all(is_number))
}

/// The role an `input[]` item replays, as `/v1/responses` reads it.
fn responses_request_item_role(item: &RawJson<'_>) -> Option<aisix_gateway::Role> {
    if !raw_is_object(item) {
        return None;
    }
    let member = |key| raw_top_level_unique_string(item.get().as_bytes(), key).ok();
    Some(crate::responses::responses_item_role(&serde_json::json!({
        "role": member("role")?,
        "type": member("type")?,
    })))
}

fn decoded_responses_request_scan(
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<RequestScan> {
    use aisix_gateway::Role;
    let rest = decoded_json_string_values_except_root_keys(body, &["model", "input"], scan_error)?;
    let inputs = raw_top_level_values(body, "input")?;
    let mut scan = RequestScan {
        messages: vec![(Role::System, rest)],
        whole: inputs.len() != 1,
    };
    for input in inputs {
        let value = input.get().trim_start();
        if value.starts_with('"') {
            let mut text = String::new();
            append_raw_string_value(&mut text, &input)?;
            scan.messages.push((Role::User, text));
        } else if value.starts_with('[') {
            for item in raw_array_items(&input)? {
                let mut text = String::new();
                append_responses_item_strings(&mut text, &item, scan_error)?;
                let role = responses_request_item_role(&item);
                scan.whole |= role.is_none();
                scan.messages.push((role.unwrap_or(Role::User), text));
            }
        } else {
            mark_unevaluable(scan_error);
            return None;
        }
    }
    Some(scan)
}

fn decoded_completions_request_string_values(
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<String> {
    let mut out = decoded_json_string_values_except_root_keys(
        body,
        &["model", "prompt", "suffix"],
        scan_error,
    )?;
    for prompt in raw_top_level_values(body, "prompt")? {
        let value = prompt.get().trim_start();
        if value.starts_with('"') {
            append_raw_string_value(&mut out, &prompt)?;
        } else if value.starts_with('[') {
            for part in raw_array_items(&prompt)? {
                if part.get().trim_start().starts_with('"') {
                    append_raw_string_value(&mut out, &part)?;
                }
            }
        }
    }
    append_raw_top_level_strings(&mut out, body, "suffix")?;
    Some(out)
}

/// The request text a guardrail scans, per the detected envelope.
///
/// The route relays source bytes verbatim, while `serde_json::Value` drops
/// duplicate keys and stops at its default nesting limit. Scan decoded source
/// values while preserving typed opaque boundaries: signed Anthropic
/// `redacted_thinking`, image, and document payloads are not caller text.
fn request_scan_with_error(
    protocol: PassthroughProtocol,
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> RequestScan {
    let scan = match protocol {
        PassthroughProtocol::Raw => {
            return RequestScan::whole(
                decoded_json_string_values(body)
                    .unwrap_or_else(|| String::from_utf8_lossy(body).into_owned()),
            )
        }
        PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages => {
            decoded_chat_request_scan(body, scan_error)
        }
        PassthroughProtocol::OpenaiCompletions => {
            decoded_completions_request_string_values(body, scan_error).map(RequestScan::whole)
        }
        PassthroughProtocol::OpenaiResponses => decoded_responses_request_scan(body, scan_error),
    };
    // A malformed carrier is unevaluable rather than a reason to send its
    // opaque media source through an input guardrail.
    scan.unwrap_or_else(|| {
        mark_unevaluable(scan_error);
        RequestScan::default()
    })
}

/// Like [`request_scan_with_error`], but preserves scanner failures from the
/// exact typed source selectors that read a value for input inspection.
fn try_request_scan(
    protocol: PassthroughProtocol,
    body: &[u8],
) -> Result<RequestScan, crate::json_splice::SpliceError> {
    if matches!(protocol, PassthroughProtocol::Raw) {
        return try_raw_json_string_values(body).map(RequestScan::whole);
    }
    let mut scan_error = None;
    let scan = request_scan_with_error(protocol, body, &mut scan_error);
    scan_error.map_or(Ok(scan), Err)
}

#[cfg(test)]
fn request_guardrail_text(protocol: PassthroughProtocol, body: &[u8]) -> String {
    request_scan_with_error(protocol, body, &mut None).text()
}

#[cfg(test)]
fn try_request_guardrail_text(
    protocol: PassthroughProtocol,
    body: &[u8],
) -> Result<String, crate::json_splice::SpliceError> {
    try_request_scan(protocol, body).map(|scan| scan.text())
}

/// Return the string field which an explicitly typed Chat content part
/// exposes to the client. Image, audio, file, and future part types stay
/// opaque at the external output-guardrail boundary.
fn chat_visible_content_part_field(kind: &str) -> Option<&'static str> {
    match kind {
        "text" => Some("text"),
        "refusal" => Some("refusal"),
        _ => None,
    }
}

/// Append a Chat `content` value that is known to be client-visible output.
/// A bare string is the Chat response's ordinary text shape; array entries
/// need one unambiguous known discriminator before their text or refusal
/// field may cross the output-guardrail boundary.
fn append_chat_visible_content_strings(out: &mut String, content: &RawJson<'_>) -> Option<()> {
    let value = content.get().trim_start();
    if value.starts_with('"') {
        return append_raw_string_value(out, content);
    }
    if !value.starts_with('[') {
        return Some(());
    }
    for part in raw_array_items(content)? {
        if !raw_is_object(&part) {
            continue;
        }
        let part_body = part.get().as_bytes();
        if let Some(field) = raw_top_level_unique_type(part_body)
            .ok()?
            .as_deref()
            .and_then(chat_visible_content_part_field)
        {
            append_raw_top_level_strings(out, part_body, field)?;
        }
    }
    Some(())
}

/// The stream can omit a tool-call's discriminator after its first delta.
/// Accept that continuation shape, but never let an explicit unknown or
/// conflicting type borrow a function/custom field as visible tool text.
fn chat_tool_continuation_fields(body: &[u8]) -> Option<&'static [(&'static str, &'static str)]> {
    let types = raw_top_level_values(body, "type")?;
    match raw_top_level_unique_type(body).ok()?.as_deref() {
        Some("function") => Some(&[("function", "arguments")]),
        Some("custom") => Some(&[("custom", "input")]),
        None if types.iter().all(|kind| kind.get() == "null") => {
            Some(&[("function", "arguments"), ("custom", "input")])
        }
        _ => Some(&[]),
    }
}

fn append_chat_tool_call_strings(out: &mut String, tool_calls: &RawJson<'_>) -> Option<()> {
    if !tool_calls.get().trim_start().starts_with('[') {
        return Some(());
    }
    for tool_call in raw_array_items(tool_calls)? {
        if !raw_is_object(&tool_call) {
            continue;
        }
        let tool_body = tool_call.get().as_bytes();
        for (container, field) in chat_tool_continuation_fields(tool_body)? {
            for payload in raw_top_level_values(tool_body, container)? {
                if !raw_is_object(&payload) {
                    continue;
                }
                let payload_body = payload.get().as_bytes();
                append_raw_top_level_strings(out, payload_body, "name")?;
                if *field == "arguments" {
                    append_raw_top_level_arguments(out, payload_body, field)?;
                } else {
                    append_raw_top_level_strings(out, payload_body, field)?;
                }
            }
        }
    }
    Some(())
}

/// Preserve the pre-`tool_calls` Chat tool shape without widening the
/// response walk beyond its explicit `name` and `arguments` fields.
fn append_chat_legacy_function_call_strings(
    out: &mut String,
    function_call: &RawJson<'_>,
) -> Option<()> {
    if !raw_is_object(function_call) {
        return Some(());
    }
    let function_body = function_call.get().as_bytes();
    append_raw_top_level_strings(out, function_body, "name")?;
    append_raw_top_level_arguments(out, function_body, "arguments")?;
    Some(())
}

fn append_chat_output_message_strings(out: &mut String, message: &RawJson<'_>) -> Option<()> {
    if !raw_is_object(message) {
        return Some(());
    }
    let message_body = message.get().as_bytes();
    for content in raw_top_level_values(message_body, "content")? {
        append_chat_visible_content_strings(out, &content)?;
    }
    // OpenAI Chat also exposes a refusal as a direct message member rather
    // than a typed content part.
    append_raw_top_level_strings(out, message_body, "refusal")?;
    for tool_calls in raw_top_level_values(message_body, "tool_calls")? {
        append_chat_tool_call_strings(out, &tool_calls)?;
    }
    for function_call in raw_top_level_values(message_body, "function_call")? {
        append_chat_legacy_function_call_strings(out, &function_call)?;
    }
    Some(())
}

/// The Anthropic block types that call a tool: the caller's, a hosted one, or
/// one on an MCP server.
fn is_anthropic_tool_use(kind: &str) -> bool {
    matches!(kind, "tool_use" | "server_tool_use" | "mcp_tool_use")
}

/// Anthropic Messages replies can travel through a Chat passthrough route.
/// Their generated text and tool-use payloads are visible output; all other
/// content-block kinds remain opaque.
fn append_anthropic_output_content_strings(
    out: &mut String,
    content: &RawJson<'_>,
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<()> {
    if !content.get().trim_start().starts_with('[') {
        return Some(());
    }
    for block in raw_array_items(content)? {
        if !raw_is_object(&block) {
            continue;
        }
        let block_body = block.get().as_bytes();
        match raw_top_level_unique_type(block_body).ok()?.as_deref() {
            Some("text") => append_raw_top_level_strings(out, block_body, "text")?,
            Some(kind) if is_anthropic_tool_use(kind) => {
                append_raw_top_level_strings(out, block_body, "name")?;
                for input in raw_top_level_values(block_body, "input")? {
                    append_scan_text(out, &arguments_source_text(&input, scan_error)?)?;
                }
            }
            Some(_) | None => {}
        }
    }
    Some(())
}

/// OpenAI Completions exposes generated text only through a top-level
/// `choices` array. Do not use a broad JSON-string collection here: an
/// otherwise-valid provider extension may contain image, audio, or other
/// opaque data that must never cross an external output-guardrail boundary.
///
/// Unlike the Chat selector, a detected Completions response has no other
/// compatible response envelope. Its `choices` carrier is therefore required
/// and must be unambiguous; a malformed, repeated, or over-cap selector is
/// unevaluable rather than a reason to scan arbitrary source fields.
fn decoded_completions_response_string_values(
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<String> {
    let choices = match raw_top_level_unique_array(body, "choices") {
        Ok(Some(choices)) => choices,
        Ok(None) | Err(()) => {
            mark_unevaluable(scan_error);
            return None;
        }
    };
    let choices = match raw_array_items(&choices) {
        Some(choices) => choices,
        None => {
            mark_unevaluable(scan_error);
            return None;
        }
    };
    let mut out = String::new();
    for choice in choices {
        if !raw_is_object(&choice) {
            mark_unevaluable(scan_error);
            return None;
        }
        match raw_top_level_unique_string(choice.get().as_bytes(), "text") {
            Ok(Some(text)) => append_scan_text(&mut out, &text)?,
            // An empty choice has no generated text to inspect. It is not a
            // reason to widen the output selector to another field.
            Ok(None) => {}
            Err(()) => {
                mark_unevaluable(scan_error);
                return None;
            }
        }
    }
    Some(out)
}

fn decoded_chat_response_string_values(
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> Option<String> {
    let mut out = String::new();
    let choices = raw_top_level_values(body, "choices")?;
    let has_chat_choices = choices
        .iter()
        .any(|choices| choices.get().trim_start().starts_with('['));
    for array in choices {
        let choices = raw_array_items(&array)?;
        for choice in choices {
            if !raw_is_object(&choice) {
                continue;
            }
            for message in raw_top_level_values(choice.get().as_bytes(), "message")? {
                append_chat_output_message_strings(&mut out, &message)?;
            }
        }
    }
    if !has_chat_choices && raw_top_level_unique_type(body).ok()?.as_deref() == Some("message") {
        for content in raw_top_level_values(body, "content")? {
            append_anthropic_output_content_strings(&mut out, &content, scan_error)?;
        }
    }
    Some(out)
}

/// One direct Responses stream carrier that exposes client-visible output.
/// `content_index` separates text/refusal parts; tool calls are item-scoped.
#[derive(Clone, Copy)]
struct ResponsesDirectStreamEvent {
    fields: &'static [&'static str],
    content_index: bool,
}

fn responses_direct_stream_event(kind: &str) -> Option<ResponsesDirectStreamEvent> {
    match kind {
        "response.output_text.delta" | "response.refusal.delta" => {
            Some(ResponsesDirectStreamEvent {
                fields: &["delta"],
                content_index: true,
            })
        }
        "response.output_text.done" => Some(ResponsesDirectStreamEvent {
            fields: &["text"],
            content_index: true,
        }),
        "response.refusal.done" => Some(ResponsesDirectStreamEvent {
            fields: &["refusal"],
            content_index: true,
        }),
        "response.function_call_arguments.delta" | "response.mcp_call_arguments.delta" => {
            Some(ResponsesDirectStreamEvent {
                fields: &["delta"],
                content_index: false,
            })
        }
        "response.function_call_arguments.done" => Some(ResponsesDirectStreamEvent {
            fields: &["name", "arguments"],
            content_index: false,
        }),
        "response.mcp_call_arguments.done" => Some(ResponsesDirectStreamEvent {
            fields: &["arguments"],
            content_index: false,
        }),
        "response.custom_tool_call_input.delta" => Some(ResponsesDirectStreamEvent {
            fields: &["delta"],
            content_index: false,
        }),
        "response.custom_tool_call_input.done" => Some(ResponsesDirectStreamEvent {
            fields: &["input"],
            content_index: false,
        }),
        _ => None,
    }
}

fn responses_stream_event_is_visible(kind: &str) -> bool {
    responses_direct_stream_event(kind).is_some()
        || matches!(
            kind,
            "response.content_part.added"
                | "response.content_part.done"
                | "response.output_item.added"
                | "response.output_item.done"
                | "response.completed"
                | "response.incomplete"
                | "response.failed"
        )
}

/// The only Responses content-part fields the typed output guardrail reads.
/// Other part types can carry image, audio, file, or reasoning data.
fn responses_visible_content_part_field(kind: &str) -> Option<&'static str> {
    match kind {
        "output_text" | "text" | "input_text" => Some("text"),
        "refusal" => Some("refusal"),
        _ => None,
    }
}

/// Source-preserving counterpart to the typed Responses output scanner's
/// content-part walk. A missing or conflicting discriminator is opaque: a
/// media item can use any string-shaped field, so only a unique known text
/// part may cross the external guardrail boundary.
fn append_responses_visible_part_strings(out: &mut String, part: &RawJson<'_>) -> Option<()> {
    let part_body = part.get().as_bytes();
    if let Some(field) = raw_top_level_unique_type(part_body)
        .ok()?
        .as_deref()
        .and_then(responses_visible_content_part_field)
    {
        append_raw_top_level_strings(out, part_body, field)?;
    }
    Some(())
}

fn append_responses_visible_content_strings(out: &mut String, content: &RawJson<'_>) -> Option<()> {
    let value = content.get().trim_start();
    if value.starts_with('"') {
        return append_raw_string_value(out, content);
    }
    if !value.starts_with('[') {
        return Some(());
    }
    let parts = raw_array_items(content)?;
    for part in parts {
        append_responses_visible_part_strings(out, &part)?;
    }
    Some(())
}

/// Source-preserving counterpart to `responses::responses_output_text`.
/// Restrict the walk to client-visible message text and the tool payloads the
/// typed output guardrail already reads. A missing or conflicting item type
/// is opaque rather than a generic raw fallback: without a unique item kind,
/// `text`, `arguments`, and `input` could be an image/audio/file payload.
fn append_responses_output_item_strings(out: &mut String, item: &RawJson<'_>) -> Option<()> {
    let item_body = item.get().as_bytes();
    match raw_top_level_unique_type(item_body).ok()?.as_deref() {
        Some("reasoning") => {}
        Some("message") => {
            for content in raw_top_level_values(item_body, "content")? {
                append_responses_visible_content_strings(out, &content)?;
            }
        }
        Some("function_call" | "mcp_call") => {
            append_raw_top_level_strings(out, item_body, "name")?;
            append_raw_top_level_arguments(out, item_body, "arguments")?;
        }
        Some("custom_tool_call") => {
            for key in ["name", "input"] {
                append_raw_top_level_strings(out, item_body, key)?;
            }
        }
        // Its arguments are a JSON value, not an encoded string.
        Some("tool_search_call") => {
            append_raw_top_level_strings(out, item_body, "name")?;
            for arguments in raw_top_level_values(item_body, "arguments")? {
                append_scan_text(out, &arguments_source_text(&arguments, &mut None)?)?;
            }
        }
        Some(_) | None => {}
    }
    Some(())
}

fn append_responses_output_strings(out: &mut String, body: &[u8]) -> Option<()> {
    for output in raw_top_level_values(body, "output")? {
        let items = raw_array_items(&output)?;
        for item in items {
            append_responses_output_item_strings(out, &item)?;
        }
    }
    Some(())
}

fn decoded_responses_response_string_values(body: &[u8]) -> Option<String> {
    let mut out = String::new();
    append_responses_output_strings(&mut out, body)?;
    Some(out)
}

/// The response text a guardrail scans, per the route's protocol hint.
///
/// This deliberately reads raw source values rather than `Value`, retaining
/// duplicate visible text and tool carriers which the client receives
/// verbatim. Generated reasoning and opaque media remain out of scope.
fn response_guardrail_text_with_scan_error(
    protocol: PassthroughProtocol,
    body: &[u8],
    scan_error: &mut Option<crate::json_splice::SpliceError>,
) -> String {
    let raw = || String::from_utf8_lossy(body).into_owned();
    match protocol {
        PassthroughProtocol::Raw => decoded_json_string_values(body).unwrap_or_else(raw),
        PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages => {
            // A detected Chat response can carry opaque multimodal values.
            // Without a successful type-aware selection, relay it but do not
            // send a raw fallback to an external output guardrail.
            match decoded_chat_response_string_values(body, scan_error) {
                Some(text) => text,
                None => {
                    mark_unevaluable(scan_error);
                    String::new()
                }
            }
        }
        PassthroughProtocol::OpenaiCompletions => {
            // A detected Completions response may carry opaque provider
            // extensions. Only `choices[].text` may leave this process for
            // output inspection; a bad selector is unevaluable, never a
            // whole-body fallback.
            match decoded_completions_response_string_values(body, scan_error) {
                Some(text) => text,
                None => {
                    mark_unevaluable(scan_error);
                    String::new()
                }
            }
        }
        PassthroughProtocol::OpenaiResponses => {
            // Without a safely decoded Responses envelope, no discriminator
            // can establish that a string is visible text rather than opaque
            // image/audio/file data. Privacy wins over a raw fallback here.
            decoded_responses_response_string_values(body).unwrap_or_default()
        }
    }
}

fn response_guardrail_text(protocol: PassthroughProtocol, body: &[u8]) -> String {
    let mut ignored_scan_error = None;
    response_guardrail_text_with_scan_error(protocol, body, &mut ignored_scan_error)
}

/// Like [`response_guardrail_text`], but preserves scanner failures from the
/// exact typed source selectors that read a value for output inspection.
fn try_response_guardrail_text(
    protocol: PassthroughProtocol,
    body: &[u8],
) -> Result<String, crate::json_splice::SpliceError> {
    match protocol {
        PassthroughProtocol::Raw => try_raw_json_string_values(body),
        PassthroughProtocol::OpenaiCompletions => {
            let mut scan_error = None;
            let text = response_guardrail_text_with_scan_error(protocol, body, &mut scan_error);
            scan_error.map_or(Ok(text), Err)
        }
        PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages => {
            let mut scan_error = None;
            let text = response_guardrail_text_with_scan_error(protocol, body, &mut scan_error);
            scan_error.map_or(Ok(text), Err)
        }
        PassthroughProtocol::OpenaiResponses => decoded_responses_response_string_values(body)
            .ok_or_else(crate::json_splice::SpliceError::unevaluable),
    }
}

/// Select buffered output from the response envelope itself before scanning.
/// Request detection stays authoritative for request processing and streams;
/// this one boundary prevents a compatible provider response from becoming an
/// empty typed selector under the request's different protocol hint.
fn try_buffered_response_guardrail_text(
    request_protocol: PassthroughProtocol,
    body: &[u8],
) -> Result<String, crate::json_splice::SpliceError> {
    let response_protocol = resolve_buffered_response_protocol(request_protocol, body)?;
    match try_response_guardrail_text(response_protocol, body) {
        Err(error) if !error.is_unevaluable() => {
            Ok(response_guardrail_text(response_protocol, body))
        }
        result => result,
    }
}

/// The text of a standard embeddings or image answer: the prompts the model
/// rewrote for its images, and otherwise none, because vectors and images are
/// nothing an output guardrail reads. `None` when `body` is neither answer: a
/// field they do not define, one sent twice, or one whose value is not what
/// they define may hold text.
fn media_answer_text(body: &[u8]) -> Option<String> {
    use serde_json::value::RawValue;
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Answer<'a> {
        #[serde(borrow)]
        data: Vec<Item<'a>>,
        #[serde(default, borrow)]
        object: Option<&'a RawValue>,
        #[serde(default, borrow)]
        id: Option<&'a RawValue>,
        #[serde(default, borrow)]
        created: Option<&'a RawValue>,
        #[serde(default, borrow)]
        model: Option<&'a RawValue>,
        #[serde(default, borrow)]
        usage: Option<&'a RawValue>,
        #[serde(default)]
        provider: Option<String>,
        #[serde(default, borrow)]
        expires_at: Option<&'a RawValue>,
        #[serde(default, borrow)]
        background: Option<&'a RawValue>,
        #[serde(default, borrow)]
        output_format: Option<&'a RawValue>,
        #[serde(default, borrow)]
        quality: Option<&'a RawValue>,
        #[serde(default, borrow)]
        size: Option<&'a RawValue>,
    }
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Item<'a> {
        #[serde(default)]
        object: Option<String>,
        #[serde(default, borrow)]
        index: Option<&'a RawValue>,
        #[serde(default, borrow)]
        embedding: Option<&'a RawValue>,
        #[serde(default, borrow)]
        b64_json: Option<&'a RawValue>,
        #[serde(default, borrow)]
        url: Option<&'a RawValue>,
        #[serde(default, borrow)]
        media_type: Option<&'a RawValue>,
        #[serde(default)]
        revised_prompt: Option<String>,
        // Azure OpenAI's moderation verdicts.
        #[serde(default, borrow)]
        content_filter_results: Option<&'a RawValue>,
        #[serde(default, borrow)]
        prompt_filter_results: Option<&'a RawValue>,
        #[serde(default, borrow)]
        size: Option<&'a RawValue>,
    }
    let answer = serde_json::from_slice::<Answer<'_>>(body).ok()?;
    let labels = [
        answer.object,
        answer.id,
        answer.created,
        answer.model,
        answer.expires_at,
        answer.background,
        answer.output_format,
        answer.quality,
        answer.size,
    ];
    let item_metadata = |item: &Item<'_>| {
        [item.index, item.size, item.media_type]
            .into_iter()
            .all(is_label)
            && [item.content_filter_results, item.prompt_filter_results]
                .into_iter()
                .all(|v| has_no_text_but(v, is_label_text))
    };
    let embeddings = |item: &Item<'_>| {
        item.object.as_deref().is_none_or(|o| o == "embedding")
            && item.revised_prompt.is_none()
            && item.b64_json.is_none()
            && item.url.is_none()
            && item.embedding.is_some_and(is_vector)
    };
    let image = |item: &Item<'_>| {
        item.object.as_deref().is_none_or(|o| o == "image")
            && item.embedding.is_none()
            && (item.b64_json.is_some() || item.url.is_some())
            && item.b64_json.is_none_or(is_base64)
            && item.url.is_none_or(is_url)
    };
    let standard = !answer.data.is_empty()
        && labels.into_iter().all(is_label)
        && has_no_text_but(answer.usage, |_| false)
        && answer.data.iter().all(item_metadata)
        && (answer.data.iter().all(embeddings) || answer.data.iter().all(image));
    standard.then(|| {
        // A provider's name can be several words, which only a scan can tell
        // from any other text.
        let provider = answer.provider.filter(|name| !is_label_text(name));
        let prompts = answer.data.into_iter().filter_map(|i| i.revised_prompt);
        let text = provider.into_iter().chain(prompts);
        text.filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    })
}

/// A name or an enumerated value, such as a model id or `1024x1024`: nothing
/// that reads as a sentence.
fn is_label_text(text: &str) -> bool {
    text.len() <= 256
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-._:/@+".contains(&b))
}

/// Whether a field is left out, a number, a boolean or a label.
fn is_label(value: Option<&serde_json::value::RawValue>) -> bool {
    value.is_none_or(|v| !v.get().starts_with(['{', '['])) && has_no_text_but(value, is_label_text)
}

/// Whether every string in `value` passes `allowed`.
fn has_no_text_but(value: Option<&serde_json::value::RawValue>, allowed: fn(&str) -> bool) -> bool {
    fn walk(value: &serde_json::Value, allowed: fn(&str) -> bool) -> bool {
        match value {
            serde_json::Value::String(text) => allowed(text),
            serde_json::Value::Array(items) => items.iter().all(|v| walk(v, allowed)),
            serde_json::Value::Object(fields) => fields
                .iter()
                .all(|(key, v)| is_label_text(key) && walk(v, allowed)),
            _ => true,
        }
    }
    value.is_none_or(|v| serde_json::from_str(v.get()).is_ok_and(|v| walk(&v, allowed)))
}

fn is_base64(value: &serde_json::value::RawValue) -> bool {
    serde_json::from_str::<std::borrow::Cow<'_, str>>(value.get()).is_ok_and(|text| {
        text.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"+/-_=".contains(&b))
    })
}

fn is_url(value: &serde_json::value::RawValue) -> bool {
    serde_json::from_str::<String>(value.get()).is_ok_and(|text| {
        ["http://", "https://", "data:image/"]
            .iter()
            .any(|scheme| text.starts_with(scheme))
            && !text.contains(char::is_whitespace)
            // Some servers send every field, unused ones empty.
            || text.is_empty()
    })
}

/// An embedding: numbers, or their bytes in base64.
fn is_vector(value: &serde_json::value::RawValue) -> bool {
    let raw = value.get();
    (raw.starts_with('[') && !raw.contains(['"', '{'])) || is_base64(value)
}

/// Whether `payload` is one event of a streamed image answer, which carries
/// no text.
fn image_event_has_no_text(payload: &[u8]) -> bool {
    use serde_json::value::RawValue;
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Event<'a> {
        #[serde(rename = "type")]
        kind: String,
        #[serde(borrow)]
        b64_json: &'a RawValue,
        #[serde(default, borrow)]
        created: Option<&'a RawValue>,
        #[serde(default, borrow)]
        created_at: Option<&'a RawValue>,
        #[serde(default, borrow)]
        media_type: Option<&'a RawValue>,
        #[serde(default, borrow)]
        partial_image_index: Option<&'a RawValue>,
        #[serde(default, borrow)]
        usage: Option<&'a RawValue>,
        #[serde(default, borrow)]
        background: Option<&'a RawValue>,
        #[serde(default, borrow)]
        output_format: Option<&'a RawValue>,
        #[serde(default, borrow)]
        quality: Option<&'a RawValue>,
        #[serde(default, borrow)]
        size: Option<&'a RawValue>,
    }
    serde_json::from_slice::<Event<'_>>(payload).is_ok_and(|event| {
        let labels = [
            event.created,
            event.created_at,
            event.media_type,
            event.partial_image_index,
            event.background,
            event.output_format,
            event.quality,
            event.size,
        ];
        ["image_generation.", "image_edit."]
            .iter()
            .any(|family| event.kind.starts_with(family))
            && is_label_text(&event.kind)
            && labels.into_iter().all(is_label)
            && has_no_text_but(event.usage, |_| false)
            && is_base64(event.b64_json)
    })
}

/// The typed visible-response extraction used for telemetry capture. It is
/// intentionally separate from the broader guardrail source scan above.
fn response_visible_text(protocol: PassthroughProtocol, body: &[u8]) -> String {
    let raw = || String::from_utf8_lossy(body).into_owned();
    let Ok(v) = crate::answer_json::from_slice(body) else {
        return decoded_json_string_values(body).unwrap_or_else(raw);
    };
    if matches!(protocol, PassthroughProtocol::OpenaiResponses) {
        let joined = crate::responses::responses_output_text(&v);
        return if joined.is_empty() { raw() } else { joined };
    }
    if is_messages_family(protocol) && v.get("choices").is_none() {
        let text = anthropic_message_output_text(&v);
        if !text.is_empty() {
            return text;
        }
    }
    let choices = v.get("choices").and_then(|c| c.as_array());
    let Some(choices) = choices else { return raw() };
    let texts: Vec<String> = choices
        .iter()
        .filter_map(|c| match protocol {
            PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages => {
                c.get("message").map(|m| message_scan_text(m, false))
            }
            PassthroughProtocol::OpenaiCompletions => {
                c.get("text").and_then(|t| t.as_str()).map(str::to_string)
            }
            PassthroughProtocol::OpenaiResponses | PassthroughProtocol::Raw => None,
        })
        .filter(|t| !t.is_empty())
        .collect();
    if texts.is_empty() {
        raw()
    } else {
        texts.join("\n")
    }
}

/// `body` as the text a content capture of `cap` bytes starts from. The capture
/// cuts anything but JSON after its first `cap` bytes, so only those are
/// decoded, unless they hold media it replaces first.
fn capture_source(body: &[u8], cap: usize) -> String {
    /// Enough past the cap that the text is over it, and that a media marker
    /// starting before it is seen.
    const MARGIN: usize = 64;
    let is_json = |body| serde_json::from_slice::<serde::de::IgnoredAny>(body).is_ok();
    if let Some(prefix) = cap.checked_add(MARGIN).and_then(|end| body.get(..end)) {
        if !is_json(body) && !is_json(prefix) {
            let text = String::from_utf8_lossy(prefix);
            if let std::borrow::Cow::Borrowed(_) = aisix_obs::sink::omit_base64_media_in_json(&text)
            {
                return text.into_owned();
            }
        }
    }
    String::from_utf8_lossy(body).into_owned()
}

/// Captures preserve the existing typed visible-content contract; guardrail
/// scanning may include additional raw fields that are forwarded downstream.
fn response_capture_text(protocol: PassthroughProtocol, body: &[u8], cap: usize) -> String {
    if matches!(protocol, PassthroughProtocol::Raw) {
        let text = capture_source(body, cap);
        return match aisix_obs::sink::omit_base64_media_in_json(&text) {
            std::borrow::Cow::Borrowed(_) => text,
            std::borrow::Cow::Owned(omitted) => omitted,
        };
    }
    let text = response_visible_text(protocol, body);
    // Only the upstream's own body can carry media fields: extracted text is a
    // model's answer, whatever it looks like.
    if text.as_bytes() != body {
        return text;
    }
    match aisix_obs::sink::omit_base64_media_in_json(&text) {
        std::borrow::Cow::Borrowed(_) => text,
        std::borrow::Cow::Owned(omitted) => omitted,
    }
}

/// Every token dimension a passthrough exchange can report, mirroring the
/// token fields of [`aisix_obs::UsageEvent`] 1:1.
///
/// Never filled by reading field names: each report is built by the parser
/// of the protocol that produced it — the typed endpoint's own for an LLM
/// envelope ([`PassthroughUsage::from_stats`]), a declared adapter for a
/// shape no typed endpoint serves — so a counter carries that protocol's
/// accounting (a cache hit INSIDE the prompt on the OpenAI shape, cache
/// counters BESIDE it on the Anthropic one).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct PassthroughUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    modality: aisix_gateway::ModalityTokens,
    cache_creation_ttl: aisix_gateway::CacheCreationTtl,
    reasoning_tokens: u32,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
    /// The upstream's own `total_tokens`, verbatim; `None` when a report
    /// carried none. Never a sum computed here — see
    /// `UsageStats::upstream_total_tokens`.
    upstream_total_tokens: Option<u32>,
    /// See `UsageStats::reasoning_folded_into_completion`.
    reasoning_folded_into_completion: u32,
}

impl PassthroughUsage {
    /// The tokens this usage costs the caller's token limits: what the typed
    /// endpoint for the metered protocol charges for the same usage. Where no
    /// typed endpoint serves it, the upstream's total counts as on chat.
    fn charged_tokens(self, metering: Metering) -> u64 {
        if metering == Metering::Speech {
            return 0;
        }
        let reported_total = match metering {
            Metering::Chat
            | Metering::Anthropic
            | Metering::Responses
            | Metering::Embeddings
            | Metering::DashscopeNative
            | Metering::OpaqueJson
            | Metering::Opaque => self.upstream_total_tokens.unwrap_or(0),
            Metering::Completions | Metering::Images | Metering::Speech | Metering::Rerank => 0,
        };
        crate::chat::cache_inclusive_total(
            u64::from(reported_total),
            self.prompt_tokens,
            self.completion_tokens,
            self.cache_creation_tokens,
            self.cache_read_tokens,
        )
    }

    /// One report as the typed endpoint's parser read it.
    fn from_stats(u: &aisix_gateway::UsageStats) -> Self {
        Self {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            cached_prompt_tokens: u.cached_prompt_tokens,
            cache_write_tokens: u.cache_write_tokens,
            modality: u.modality,
            cache_creation_ttl: u.cache_creation_ttl,
            reasoning_tokens: u.reasoning_tokens,
            cache_creation_tokens: u.cache_creation_tokens,
            cache_read_tokens: u.cache_read_tokens,
            upstream_total_tokens: (u.upstream_total_tokens > 0).then_some(u.upstream_total_tokens),
            reasoning_folded_into_completion: u.reasoning_folded_into_completion,
        }
    }

    /// The completion count the usage event records (see
    /// `aisix_gateway::chat::recorded_completion_tokens`).
    fn recorded_completion_tokens(&self) -> u32 {
        aisix_gateway::chat::recorded_completion_tokens(
            self.prompt_tokens,
            self.completion_tokens,
            self.reasoning_tokens,
            self.reasoning_folded_into_completion,
            self.upstream_total_tokens.unwrap_or(0),
        )
    }

    /// The usage a typed endpoint recorded; `None` when the upstream
    /// reported none and none was estimated.
    fn of_record(record: &crate::token_estimate::AnswerRecord) -> Option<Self> {
        (record.usage != Default::default()).then(|| Self::from_stats(&record.usage))
    }

    /// Field-wise max, the accumulation the typed streaming paths use.
    ///
    /// One stream reports usage across several frames — Anthropic's
    /// `message_start` carries the input and cache counters while its
    /// terminal `message_delta` carries only the output ones — so a later
    /// partial report must EXTEND the record rather than replace it. Max
    /// also makes a provider that repeats a cumulative usage object
    /// harmless.
    fn merge(&mut self, other: Self) {
        self.prompt_tokens = self.prompt_tokens.max(other.prompt_tokens);
        self.completion_tokens = self.completion_tokens.max(other.completion_tokens);
        self.cached_prompt_tokens = self.cached_prompt_tokens.max(other.cached_prompt_tokens);
        self.cache_write_tokens = self.cache_write_tokens.max(other.cache_write_tokens);
        self.modality = self.modality.max_fieldwise(&other.modality);
        self.cache_creation_ttl = self
            .cache_creation_ttl
            .max_fieldwise(&other.cache_creation_ttl);
        self.reasoning_tokens = self.reasoning_tokens.max(other.reasoning_tokens);
        self.cache_creation_tokens = self.cache_creation_tokens.max(other.cache_creation_tokens);
        self.cache_read_tokens = self.cache_read_tokens.max(other.cache_read_tokens);
        // A total stands only while every merged report carried one.
        self.upstream_total_tokens = self
            .upstream_total_tokens
            .zip(other.upstream_total_tokens)
            .map(|(a, b)| a.max(b));
        self.reasoning_folded_into_completion = other.reasoning_folded_into_completion;
    }
}

/// A relayed stream read as the typed endpoint of its protocol reads it
/// ([`crate::token_estimate::StreamReader`]): its record is that endpoint's.
struct StreamRecord {
    metering: Metering,
    model: String,
    request: Bytes,
    reader: Box<dyn crate::token_estimate::StreamReader>,
    /// The reader took a frame as its protocol's own.
    recognised: bool,
    /// Some frame carried a payload that is not `[DONE]`.
    saw_payload: bool,
    /// The protocol's last frame arrived. A client may leave once it has
    /// been sent, so the estimate is counted before it is.
    ended: bool,
    /// Which of the answers asked for have finished.
    finish: crate::answer_finish::AnswerFinish,
    /// A choice went on after its finish reason, as it does where a server
    /// puts one on every chunk: only the stream's own end counts then.
    went_on: bool,
}

impl StreamRecord {
    /// `None` for a protocol whose streams record no usage.
    fn new(metering: Metering, model: &str, request: &Bytes) -> Option<Self> {
        Some(Self {
            metering,
            model: model.to_owned(),
            request: request.clone(),
            reader: Self::reader(metering, model, request)?,
            recognised: false,
            saw_payload: false,
            ended: false,
            finish: crate::answer_finish::AnswerFinish::for_choices(
                model,
                Self::answers_asked_for(metering, request),
            ),
            went_on: false,
        })
    }

    /// `n`, for each prompt a completions request holds.
    fn answers_asked_for(metering: Metering, request: &Bytes) -> u32 {
        let Some([n, prompt]) = raw_top_level_last(request, ["n", "prompt"]) else {
            return 1;
        };
        let n: Option<u32> = n.and_then(|n| serde_json::from_str(n.get()).ok());
        // An array of token ids is one prompt.
        let prompts = prompt
            .filter(|_| metering == Metering::Completions)
            .and_then(|prompt| raw_array_items(&prompt))
            .filter(|items| items.iter().all(|i| i.get().starts_with(['"', '['])))
            .map_or(1, |items| u32::try_from(items.len()).unwrap_or(u32::MAX));
        n.unwrap_or(1).saturating_mul(prompts.max(1))
    }

    fn reader(
        metering: Metering,
        model: &str,
        request: &Bytes,
    ) -> Option<Box<dyn crate::token_estimate::StreamReader>> {
        let request = request.clone();
        Some(match metering {
            Metering::Chat => Box::new(crate::chat::ChatStreamReader::new(model, request)),
            Metering::Anthropic => {
                Box::new(crate::messages::MessagesStreamReader::new(model, request))
            }
            Metering::Responses => {
                Box::new(crate::responses::ResponsesStreamReader::new(model, request))
            }
            Metering::Completions => Box::new(crate::completions::CompletionStreamReader::new(
                model, request,
            )),
            Metering::Speech => Box::new(crate::audio::SpeechStreamReader::new()),
            Metering::Embeddings
            | Metering::Images
            | Metering::Rerank
            | Metering::DashscopeNative
            | Metering::OpaqueJson
            | Metering::Opaque => return None,
        })
    }

    fn observe(&mut self, event: &serde_json::Value) {
        self.saw_payload = true;
        // A chat-shaped request can be answered by either protocol's stream.
        // Its first event says which: the two event shapes are disjoint.
        if !self.recognised && matches!(self.metering, Metering::Chat | Metering::Anthropic) {
            let answered = if crate::messages::is_anthropic_stream_event(event) {
                Metering::Anthropic
            } else if event.get("choices").is_some() {
                Metering::Chat
            } else {
                self.metering
            };
            if answered != self.metering {
                if let Some(reader) = Self::reader(answered, &self.model, &self.request) {
                    self.metering = answered;
                    self.reader = reader;
                }
            }
        }
        for choice in event
            .get("choices")
            .and_then(|c| c.as_array())
            .into_iter()
            .flatten()
        {
            let index = choice.get("index").and_then(|i| i.as_u64()).unwrap_or(0);
            let index = u32::try_from(index).unwrap_or(u32::MAX);
            let reason = choice.get("finish_reason").and_then(|r| r.as_str());
            self.went_on |= self.finish.has_finished(index)
                && [choice.pointer("/delta/content"), choice.get("text")]
                    .into_iter()
                    .flatten()
                    .any(|text| text.as_str().is_some_and(|text| !text.is_empty()));
            self.finish.finished_with(index, reason.unwrap_or_default());
        }
        if let Some(reason) = event
            .get("delta")
            .and_then(|d| d.get("stop_reason"))
            .and_then(|r| r.as_str())
        {
            self.finish.finished_with(0, reason);
        }
        // An error frame is no answer, whatever envelope it comes in.
        let error = self.metering != Metering::Responses && chat_in_band_error(event).is_some();
        self.recognised |= self.reader.observe(event) && !error;
        self.ended |= event.get("type").and_then(|t| t.as_str()) == Some("message_stop")
            || (self.metering == Metering::Speech
                && event.get("type").and_then(|t| t.as_str()) == Some("speech.audio.done"))
            || crate::responses::is_terminal_response_event(event);
    }

    /// Whether the whole answer arrived, so that a failure of the upstream
    /// after it is none of the request's.
    fn complete(&self) -> bool {
        self.ended || (self.finish.is_complete() && !self.went_on)
    }

    /// Whether missing counts may be estimated: never for a stream that is
    /// not the protocol's.
    fn estimable(&self) -> bool {
        self.recognised || !self.saw_payload
    }
}

/// Merge one usage report into an exchange's accumulated usage. The first
/// report is adopted whole rather than merged into zeros, so a total it
/// carried survives until a report without one arrives.
fn merge_usage(acc: &mut Option<PassthroughUsage>, report: PassthroughUsage) {
    match acc {
        Some(acc) => acc.merge(report),
        None => *acc = Some(report),
    }
}

/// An OpenAI-shape `usage` object, read exactly as `/v1/chat/completions`
/// reads it from an OpenAI-compatible upstream.
///
/// `None` for an object carrying none of that shape's counters: the wire type
/// defaults every field, so decoding an object in another spelling would
/// otherwise mint a zero report.
fn openai_chat_usage(usage: &serde_json::Value) -> Option<PassthroughUsage> {
    use serde::Deserialize as _;
    let carries_openai_counter = [
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
    ]
    .iter()
    .any(|k| usage.get(*k).is_some());
    if !carries_openai_counter {
        return None;
    }
    let wire = aisix_provider_openai::wire::OpenAiUsage::deserialize(usage).ok()?;
    Some(PassthroughUsage::from_stats(
        &aisix_provider_openai::wire::into_usage(wire),
    ))
}

/// `usage` of an answer no protocol was identified for: OpenAI's spelling
/// only, read as [`openai_chat_usage`] reads it. Those counters have one
/// accounting, the whole input and the whole output. The other spellings do
/// not (`input_tokens` counts the cached input for one protocol and leaves it
/// out for another), so they record nothing. A total reported alone is all
/// input, as on rerank and embeddings.
fn unidentified_usage(usage: &serde_json::Value) -> Option<PassthroughUsage> {
    let count = |k: &str| usage.get(k).is_some_and(serde_json::Value::is_u64);
    if count("prompt_tokens") || count("completion_tokens") {
        return openai_chat_usage(usage);
    }
    if usage.get("input_tokens").is_some() || usage.get("output_tokens").is_some() {
        return None;
    }
    let total = openai_chat_usage(usage).filter(|_| count("total_tokens"))?;
    Some(PassthroughUsage {
        prompt_tokens: total.upstream_total_tokens?,
        ..total
    })
}

/// A buffered answer's record without an estimate; see
/// [`observe_buffered_response`].
#[cfg(test)]
fn response_usage(metering: Metering, body: &[u8]) -> Option<PassthroughUsage> {
    use futures::FutureExt;
    observe_buffered_response(metering, body, None)
        .now_or_never()
        .expect("only an estimate waits")
        .usage
}

#[derive(Default)]
struct BufferedResponseObservation {
    usage: Option<PassthroughUsage>,
    /// The rest of the typed endpoint's record.
    record: crate::token_estimate::AnswerRecord,
    response_failure: Option<aisix_gateway::BridgeError>,
}

impl BufferedResponseObservation {
    /// A shape no typed endpoint reads usage from.
    fn untyped(usage: Option<PassthroughUsage>, metering: Metering) -> Self {
        Self {
            usage,
            record: crate::token_estimate::AnswerRecord {
                charged_tokens: usage.map_or(0, |u| u.charged_tokens(metering)),
                ..Default::default()
            },
            response_failure: None,
        }
    }
}

/// Read a buffered answer as the typed endpoint of its protocol does — the
/// envelope the RESPONSE carries when it names one (so an Anthropic reply is
/// metered as one whichever request hint reached it), the request's
/// otherwise. `call` is what a count the upstream left out is estimated
/// from, `None` where it must stay out; an answer of another protocol than
/// the request's is never estimated.
async fn observe_buffered_response(
    metering: Metering,
    body: &[u8],
    call: Option<crate::token_estimate::RelayedCall<'_>>,
) -> BufferedResponseObservation {
    if matches!(metering, Metering::Opaque | Metering::Speech) {
        return BufferedResponseObservation::default();
    }
    if metering == Metering::OpaqueJson {
        // The answer is any API's, of any size: only `usage` is decoded.
        let usage = raw_top_level_unique_object(body, "usage")
            .ok()
            .flatten()
            .and_then(|raw| serde_json::from_str(raw.get()).ok())
            .and_then(|usage| unidentified_usage(&usage));
        return BufferedResponseObservation::untyped(usage, metering);
    }
    let Ok(v) = crate::answer_json::from_slice(body) else {
        return BufferedResponseObservation::default();
    };
    match metering {
        Metering::Rerank => {
            let usage = crate::rerank::rerank_usage(&v).map(|u| PassthroughUsage {
                prompt_tokens: u.prompt_tokens,
                upstream_total_tokens: u.upstream_total_tokens,
                ..PassthroughUsage::default()
            });
            let mut observed = BufferedResponseObservation::untyped(usage, metering);
            observed.record.provider_request_id = crate::usage_attr::provider_response_id(&v);
            return observed;
        }
        Metering::DashscopeNative => {
            let usage = v
                .get("usage")
                .and_then(|u| dashscope_native_usage(u, false));
            return BufferedResponseObservation::untyped(usage, metering);
        }
        _ => {}
    }
    let named = response_metering(body, &v);
    let wire = named.unwrap_or(metering);
    let call = call.filter(|_| {
        named.is_some()
            && match wire {
                Metering::Chat | Metering::Anthropic => {
                    matches!(metering, Metering::Chat | Metering::Anthropic)
                }
                // An embeddings request carries the Responses `input` key.
                Metering::Embeddings => {
                    matches!(metering, Metering::Embeddings | Metering::Responses)
                }
                _ => wire == metering,
            }
    });
    let mut record = match wire {
        Metering::Chat => crate::chat::read_relayed_answer(&v, call).await,
        Metering::Anthropic => crate::messages::read_relayed_answer(&v, call).await,
        Metering::Responses => crate::responses::read_relayed_answer(&v, call).await,
        Metering::Completions => crate::completions::read_relayed_answer(&v, call).await,
        Metering::Embeddings => crate::embeddings::read_relayed_answer(&v, call).await,
        _ => {
            let usage = crate::images::image_usage_stats(&v);
            return BufferedResponseObservation::untyped(
                usage.as_ref().map(PassthroughUsage::from_stats),
                wire,
            );
        }
    };
    if named.is_none() {
        // Not an answer the typed endpoint would have taken a call from.
        record.provider_request_id.clear();
        record.provider_model_version.clear();
        record.finish_reason.clear();
    }
    // An answer that names no protocol may be another surface's: the total
    // alone, beside counters this parser does not read, is not its report.
    let reported = record.usage.reported;
    let own = named.is_some() || wire == Metering::Chat || reported.prompt || reported.completion;
    BufferedResponseObservation {
        usage: PassthroughUsage::of_record(&record).filter(|_| own),
        record,
        response_failure: (wire == Metering::Responses)
            .then(|| crate::responses::failed_response_in_band_error(&v))
            .flatten(),
    }
}

/// The protocol a buffered response's own envelope names, if any: the LLM
/// envelopes [`detect_buffered_response_protocol`] recognises, and an
/// embeddings list (`object: "list"` whose `data` items are
/// `object: "embedding"`).
fn response_metering(body: &[u8], v: &serde_json::Value) -> Option<Metering> {
    if let Some(protocol) = detect_buffered_response_protocol(body).ok().flatten() {
        return match protocol {
            PassthroughProtocol::Raw => None,
            PassthroughProtocol::OpenaiChat => Some(Metering::Chat),
            PassthroughProtocol::AnthropicMessages => Some(Metering::Anthropic),
            PassthroughProtocol::OpenaiResponses => Some(Metering::Responses),
            PassthroughProtocol::OpenaiCompletions => Some(Metering::Completions),
        };
    }
    let embedding_list = v.get("object").and_then(|o| o.as_str()) == Some("list")
        && v.get("data")
            .and_then(|d| d.as_array())
            .and_then(|d| d.first())
            .and_then(|e| e.get("object"))
            .and_then(|o| o.as_str())
            == Some("embedding");
    embedding_list.then_some(Metering::Embeddings)
}

/// Token counts from a DashScope native response's top-level `usage` — a
/// shape no typed endpoint serves, so this adapter declares its own
/// semantics.
///
/// The flat `image_tokens` means different things per service:
/// multimodal generation counts it inside `input_tokens`
/// (`{input_tokens: 79, image_tokens: 66, output_tokens: 14,
/// total_tokens: 93}`), while the multimodal embedding and rerank services
/// count it beside (`{input_tokens: 44, image_tokens: 64,
/// total_tokens: 108}`). So `total_tokens` less the completion is the
/// prompt whenever a total is reported. Without one, prompt is
/// `input_tokens` (or `prompt_tokens`), plus the flat `image_tokens` unless
/// the reply generated something: a generation model omits the total on image
/// input and counts the images inside `input_tokens`. A
/// nested `input_tokens_details.image_tokens` is a breakdown already inside
/// `input_tokens` and is never added. The cache hit and reasoning count
/// are OpenAI-style subsets of prompt and completion.
///
/// A streamed frame (`stream_frame`) reads its prompt as `input_tokens` (or
/// `prompt_tokens`) alone: the total-less-completion rule is a reading of a
/// unary reply, not of a frame's running counters.
fn dashscope_native_usage(
    usage: &serde_json::Value,
    stream_frame: bool,
) -> Option<PassthroughUsage> {
    let num = |v: Option<&serde_json::Value>| {
        v.and_then(serde_json::Value::as_u64)
            .map(|n| n.min(u32::MAX as u64) as u32)
    };
    let flat = |k: &str| num(usage.get(k));
    // A zeroed detail must not mask a non-zero count under the other name.
    let detail = |parents: [&str; 2], child: &str| {
        parents
            .iter()
            .filter_map(|p| num(usage.get(*p).and_then(|d| d.get(child))))
            .max()
    };
    let completion = flat("output_tokens").or_else(|| flat("completion_tokens"));
    let prompt = match flat("total_tokens").filter(|_| !stream_frame) {
        Some(total) => Some(total.saturating_sub(completion.unwrap_or(0))),
        None if stream_frame => flat("input_tokens").or_else(|| flat("prompt_tokens")),
        None => {
            let input = flat("input_tokens").or_else(|| flat("prompt_tokens"));
            let image = flat("image_tokens");
            let beside = image.filter(|image| completion.is_none() || Some(*image) > input);
            (input.is_some() || image.is_some())
                .then(|| input.unwrap_or(0).saturating_add(beside.unwrap_or(0)))
        }
    };
    let cached = detail(
        ["prompt_tokens_details", "input_tokens_details"],
        "cached_tokens",
    );
    let reasoning = detail(
        ["completion_tokens_details", "output_tokens_details"],
        "reasoning_tokens",
    );
    if prompt.is_none() && completion.is_none() && cached.is_none() && reasoning.is_none() {
        return None;
    }
    Some(PassthroughUsage {
        prompt_tokens: prompt.unwrap_or(0),
        completion_tokens: completion.unwrap_or(0),
        cached_prompt_tokens: cached.unwrap_or(0),
        reasoning_tokens: reasoning.unwrap_or(0),
        upstream_total_tokens: flat("total_tokens"),
        ..PassthroughUsage::default()
    })
}

/// The flat token report an IDE agent backend puts on its own
/// `event: token_usage` frame — no typed endpoint serves it, so this
/// adapter declares its semantics:
///
/// ```text
/// {"prompt_tokens":14603,"completion_tokens":8,"total_tokens":14611,
///  "cache_creation_input_tokens":0,"cache_read_input_tokens":14272,
///  "reasoning_tokens":8}
/// ```
///
/// `total_tokens` is `prompt + completion`, so the prompt is the WHOLE
/// input and the cache read is a subset of it, as is the reasoning of the
/// completion: OpenAI accounting under Anthropic-style names. The cache
/// read is therefore the subset `cached_prompt_tokens`, and the cache write
/// the subset `cache_write_tokens`. The write's placement is an inference:
/// every captured report carried `0` for it, and the backend reporting the
/// prompt as total input says it is inside the prompt too.
fn agent_token_usage(usage: &serde_json::Value) -> Option<PassthroughUsage> {
    let num = |k: &str| {
        usage
            .get(k)
            .and_then(serde_json::Value::as_u64)
            .map(|n| n.min(u32::MAX as u64) as u32)
    };
    let prompt = num("prompt_tokens");
    let completion = num("completion_tokens");
    if prompt.is_none() && completion.is_none() {
        return None;
    }
    Some(PassthroughUsage {
        prompt_tokens: prompt.unwrap_or(0),
        completion_tokens: completion.unwrap_or(0),
        cached_prompt_tokens: num("cache_read_input_tokens").unwrap_or(0),
        cache_write_tokens: num("cache_creation_input_tokens"),
        reasoning_tokens: num("reasoning_tokens").unwrap_or(0),
        upstream_total_tokens: num("total_tokens"),
        ..PassthroughUsage::default()
    })
}

/// Model-level rate-limit identity from the JSON body's top-level `model`
/// field, scoped to `provider_lower` — the #805 contract carried over from
/// the removed implicit tunnel: `display_name` exact hit first, then the
/// provider-native `model_name` (deterministic on ties, wildcards
/// excluded), with the reservation keyed by `display_name` so route and
/// typed traffic to the same Model draw from one bucket. `None` for
/// non-JSON bodies, absent/unregistered names, or cross-provider names —
/// the request then reserves only the caller-level layers.
fn body_model_rate_limit(
    snapshot: &aisix_core::AisixSnapshot,
    provider_lower: &str,
    body: &[u8],
) -> Option<crate::quota::ModelRateLimit> {
    // The last of repeated `model` keys, like the recorded model name
    // ([`body_model_name`]).
    let [model] = raw_top_level_last(body, ["model"])?;
    let name = &*serde_json::from_str::<String>(model?.get()).ok()?;
    let matches_provider = |m: &aisix_core::Model| {
        m.provider
            .as_deref()
            .is_some_and(|p| p.eq_ignore_ascii_case(provider_lower))
    };
    let entry = snapshot
        .models
        .get_by_name(name)
        .filter(|e| matches_provider(&e.value))
        .or_else(|| {
            snapshot
                .models
                .entries()
                .into_iter()
                .filter(|e| {
                    matches_provider(&e.value)
                        && e.value.model_name.as_deref() == Some(name)
                        && !e.value.display_name.contains('*')
                })
                .min_by_key(|e| e.id.clone())
        })?;
    Some(crate::quota::ModelRateLimit::from_model(
        &entry.value.display_name,
        &entry.id,
        &entry.value,
    ))
}

/// `true` if `seg` is a strict api-version path component matching `v\d+`.
fn is_api_version_segment(seg: &str) -> bool {
    seg.starts_with('v') && seg.len() > 1 && seg[1..].chars().all(|c| c.is_ascii_digit())
}

/// Strip one leading api-version segment from `rest` when it exactly
/// matches the trailing version segment of `base` (#164): an operator's
/// `target_url` ending in `/v1` joined with a caller path starting `v1/`
/// would otherwise produce `/v1/v1/...`.
fn strip_redundant_version_segment<'a>(base: &str, rest: &'a str) -> &'a str {
    let base_path = Url::parse(base)
        .map(|url| url.path().to_owned())
        .unwrap_or_else(|_| base.to_owned());
    let base_tail = base_path
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("");
    if !is_api_version_segment(base_tail) {
        return rest;
    }
    if let Some(remainder) = rest.strip_prefix(base_tail) {
        if remainder.is_empty() {
            return remainder;
        }
        if let Some(after_slash) = remainder.strip_prefix('/') {
            return after_slash;
        }
    }
    rest
}

/// The `https://<host>` base of a `preserve_host` route. The parsed URL must
/// name exactly the matched host on the default port, with no userinfo,
/// path, query or fragment; URL parsing normalises some host spellings
/// (e.g. numeric IPv4 forms) into a different host.
fn preserved_host_base(route: &PassthroughRoute, host: &str) -> Result<String, ProxyError> {
    let base = format!("https://{host}");
    let parsed = Url::parse(&base).ok();
    let intact = parsed.as_ref().is_some_and(|url| {
        url.host_str() == Some(host)
            && route.matches_host(host)
            && url.port().is_none()
            && url.username().is_empty()
            && url.password().is_none()
            && url.path() == "/"
            && url.query().is_none()
            && url.fragment().is_none()
    });
    if !intact {
        return Err(ProxyError::InvalidRequest(format!(
            "passthrough route {:?} cannot use the request host as its upstream",
            route.name
        )));
    }
    Ok(base)
}

/// Join a caller-controlled route remainder below the operator-configured
/// target URL. Parsing the candidate before the prefix check is deliberate:
/// the URL implementation canonicalises both literal and percent-encoded dot
/// segments, so the check observes the path reqwest will actually send.
fn join_target_url(base: &str, rest: &str, query: Option<&str>) -> Result<String, ProxyError> {
    if has_path_traversal_segment(rest) {
        return Err(ProxyError::InvalidRequest(
            "passthrough path is outside the configured target URL".into(),
        ));
    }

    let mut base_url = Url::parse(base).map_err(|_| {
        ProxyError::InvalidRequest("passthrough route has an invalid target URL".into())
    })?;
    // A configured query is part of the operator-owned target. Preserve it
    // and append a non-conflicting caller query after it, while keeping it
    // out of the URL string used for path joining. A caller must not be able
    // to override an operator-owned key through a last-value query parser.
    let base_query = base_url
        .query()
        .filter(|query| !query.is_empty())
        .map(str::to_owned);
    base_url.set_query(None);
    base_url.set_fragment(None);
    let base_for_join = base_url.as_str().trim_end_matches('/');
    let joined = if rest.is_empty() {
        base_for_join.to_string()
    } else {
        format!("{base_for_join}/{rest}")
    };
    let mut target = Url::parse(&joined).map_err(|_| {
        ProxyError::InvalidRequest("passthrough path is outside the configured target URL".into())
    })?;
    let inbound_query = query.filter(|query| !query.is_empty());
    if let (Some(base), Some(inbound)) = (base_query.as_deref(), inbound_query) {
        if query_keys_overlap(base, inbound) {
            return Err(ProxyError::InvalidRequest(
                "passthrough query conflicts with the configured target URL".into(),
            ));
        }
    }
    let merged_query = match (base_query.as_deref(), inbound_query) {
        (Some(base), Some(inbound)) => Some(format!("{base}&{inbound}")),
        (Some(base), _) => Some(base.to_owned()),
        (_, Some(inbound)) => Some(inbound.to_owned()),
        (None, None) => None,
    };
    target.set_query(merged_query.as_deref());

    if target.origin() != base_url.origin() || !path_is_within_base(target.path(), base_url.path())
    {
        return Err(ProxyError::InvalidRequest(
            "passthrough path is outside the configured target URL".into(),
        ));
    }
    Ok(target.into())
}

/// Query key comparison examines each bounded whole-query decoded form. A
/// backend may decode before splitting on `&` or `;`, so checking only keys
/// from the original form would miss `safe=1%26tenant%3Dcaller` becoming a
/// `tenant` key downstream. Some form parsers also canonicalize a key's
/// bracketed suffix and ASCII dot/space spelling, so compare that normalized
/// form at every decode level. Query sets here are tiny, so a simple vector
/// keeps the parser behavior explicit without adding a dependency.
fn query_keys_overlap(base: &str, inbound: &str) -> bool {
    let Some(base_keys) = query_keys_at_all_decode_levels(base) else {
        return true;
    };
    let Some(inbound_keys) = query_keys_at_all_decode_levels(inbound) else {
        return true;
    };
    inbound_keys
        .iter()
        .any(|key| base_keys.iter().any(|base_key| base_key == key))
}

fn query_keys_at_all_decode_levels(query: &str) -> Option<Vec<Vec<u8>>> {
    let mut decoded = query.as_bytes().to_vec();
    let mut keys = Vec::new();
    for _ in 0..=MAX_PERCENT_DECODE_PASSES {
        for field in decoded.split(|byte| matches!(*byte, b'&' | b';')) {
            for (key, _) in url::form_urlencoded::parse(field) {
                let key = normalize_form_query_key(&key);
                if !keys.iter().any(|existing| existing == &key) {
                    keys.push(key);
                }
            }
        }
        let next = percent_decode(&decoded).collect::<Vec<_>>();
        if next == decoded {
            return Some(keys);
        }
        decoded = next;
    }
    None
}

/// Match PHP-style form-key registration after form decoding: leading ASCII
/// spaces are ignored, a NUL or bracketed suffix terminates the base key, and
/// ASCII dots/spaces in that base key are aliases for underscores.
fn normalize_form_query_key(key: &str) -> Vec<u8> {
    key.as_bytes()
        .iter()
        .skip_while(|byte| **byte == b' ')
        .take_while(|byte| !matches!(**byte, b'\0' | b'['))
        .map(|byte| match *byte {
            b'.' | b' ' => b'_',
            byte => byte,
        })
        .collect()
}

/// A backend may decode percent escapes before routing. Decode a bounded
/// number of times, so nested encoding cannot turn a harmless-looking
/// segment into `..` downstream. Inputs that keep changing beyond the bound
/// are rejected rather than delegated to an upstream with unknown decoding.
const MAX_PERCENT_DECODE_PASSES: usize = 4;

fn has_path_traversal_segment(path: &str) -> bool {
    let mut decoded = path.as_bytes().to_vec();
    for _ in 0..=MAX_PERCENT_DECODE_PASSES {
        if decoded
            .split(|byte| matches!(*byte, b'/' | b'\\'))
            .any(|segment| {
                let path_part = segment
                    .split(|byte| *byte == b';')
                    .next()
                    .unwrap_or_default();
                path_part == b"." || path_part == b".."
            })
        {
            return true;
        }

        let next = percent_decode(&decoded).collect::<Vec<_>>();
        if next == decoded {
            return false;
        }
        decoded = next;
    }

    true
}

/// `candidate` must remain at `base` itself or below it on a path-segment
/// boundary. A root target intentionally permits every absolute path.
fn path_is_within_base(candidate: &str, base: &str) -> bool {
    let base = base.trim_end_matches('/');
    if base.is_empty() {
        return candidate.starts_with('/');
    }
    candidate == base
        || candidate
            .strip_prefix(base)
            .is_some_and(|remainder| remainder.starts_with('/'))
}

// ---------------------------------------------------------------------------
// Streaming relay
// ---------------------------------------------------------------------------

/// The gateway's shared frame splitter, with this relay's overflow policy:
/// an oversized unterminated run is handed on as a frame. Bytes after the
/// last complete frame stay buffered until more arrive; `take_rest` drains
/// them at end-of-stream.
struct SseFrameSplitter(aisix_gateway::sse::SseFrameSplitter);

struct SseFrame {
    bytes: Vec<u8>,
    /// The upstream did not terminate the frame before the configured
    /// hold-back raw-byte bound, so `bytes` cannot safely be decoded as an
    /// SSE payload.
    overflowed: bool,
}

impl SseFrameSplitter {
    fn with_max_frame_bytes(max_frame_bytes: usize) -> Self {
        Self(aisix_gateway::sse::SseFrameSplitter::new(max_frame_bytes))
    }

    fn push(&mut self, chunk: &[u8]) -> Vec<SseFrame> {
        self.0.push(chunk);
        let mut frames = Vec::new();
        loop {
            match self.0.next_frame() {
                Ok(Some(bytes)) => frames.push(SseFrame {
                    bytes,
                    overflowed: false,
                }),
                Ok(None) => break,
                // Frame-terminator starvation: hand the oversized run on as-is
                // rather than buffering without bound.
                Err(_) => {
                    frames.push(SseFrame {
                        bytes: self.0.take_rest(),
                        overflowed: true,
                    });
                    break;
                }
            }
        }
        frames
    }

    fn at_frame_boundary(&self) -> bool {
        self.0.at_frame_boundary()
    }

    fn take_rest(&mut self) -> Vec<u8> {
        self.0.take_rest()
    }
}

/// `true` when the frame carries an `event:` line the server itself names
/// a usage report. The only evidence an opaque stream offers that a
/// token-shaped payload IS usage — see [`frame_delta`].
fn is_usage_labelled_frame(frame: &[u8]) -> bool {
    aisix_gateway::sse::lines(frame).any(|line| {
        aisix_gateway::sse::parse_field(&frame[line.start..line.end]).is_some_and(
            |(name, value)| {
                let value = value.trim_ascii();
                name == b"event"
                    && (value.eq_ignore_ascii_case(b"token_usage")
                        || value.eq_ignore_ascii_case(b"usage"))
            },
        )
    })
}

/// The upstream failure an SSE frame reports in-band, read with the same
/// mappings the typed endpoints use for the protocol the route carries. An
/// opaque (`Raw`) stream has no error envelope the gateway could recognise.
fn frame_in_band_error(
    protocol: PassthroughProtocol,
    event: &serde_json::Value,
) -> Option<aisix_gateway::BridgeError> {
    match protocol {
        PassthroughProtocol::Raw => None,
        PassthroughProtocol::OpenaiResponses => crate::responses::responses_in_band_error(event),
        _ => chat_in_band_error(event),
    }
}

/// The upstream failure a buffered 2xx body reports in place of an
/// answer.
fn body_in_band_error(
    protocol: PassthroughProtocol,
    body: &[u8],
) -> Option<aisix_gateway::BridgeError> {
    if matches!(protocol, PassthroughProtocol::Raw) {
        return None;
    }
    let value = aisix_gateway::in_band_error_body(body)?;
    match protocol {
        PassthroughProtocol::OpenaiResponses => {
            crate::responses::responses_body_in_band_error(&value)
        }
        _ => chat_in_band_error(&value),
    }
}

/// The chat envelope carries Anthropic Messages traffic too, whose in-band
/// failure is a `type: "error"` event read with the Anthropic taxonomy.
fn chat_in_band_error(value: &serde_json::Value) -> Option<aisix_gateway::BridgeError> {
    if value.get("type").and_then(|t| t.as_str()) == Some("error") {
        return aisix_provider_anthropic::wire::body_in_band_error(value);
    }
    aisix_gateway::capture_in_band_error_value(value, aisix_gateway::UpstreamWire::OpenAI)
}

#[cfg(test)]
fn frame_delta(protocol: PassthroughProtocol, frame: &[u8]) -> (String, Option<PassthroughUsage>) {
    let (parts, usage) = frame_parts(protocol, metering_protocol(protocol, None, ""), frame);
    (parts.scan, usage)
}

/// Whether one unambiguous Anthropic stream event carries only generated
/// reasoning. `None` means the source shape was not safely inspectable, so
/// callers must preserve it rather than treating it as hidden.
fn hidden_chat_stream_reasoning_frame(body: &[u8]) -> Option<bool> {
    match raw_top_level_unique_type(body).ok()?.as_deref() {
        Some("content_block_delta") => raw_top_level_items_have_only_types(
            body,
            "delta",
            &["thinking_delta", "signature_delta"],
        ),
        Some("content_block_start") => raw_top_level_items_have_only_types(
            body,
            "content_block",
            &["thinking", "redacted_thinking"],
        ),
        _ => Some(false),
    }
}

#[cfg(test)]
fn decoded_chat_frame_string_values(body: &[u8]) -> Option<String> {
    let mut out = String::new();
    for value in decoded_chat_frame_continuations(body)? {
        append_scan_text(&mut out, &value)?;
    }
    for value in decoded_chat_frame_supplemental_values(body)? {
        append_scan_text(&mut out, &value)?;
    }
    Some(out)
}

/// The raw stream selector accepts every typed, client-visible Responses
/// carrier. A provider may legally end after an authoritative `.done`, item,
/// part, or terminal snapshot without having sent a delta first.
#[cfg(test)]
fn decoded_responses_frame_string_values(body: &[u8]) -> Option<String> {
    let mut out = String::new();
    for value in responses_stream_selected_values(body).ok()? {
        append_scan_text(&mut out, &value)?;
    }
    Some(out)
}

/// The input a tool block already carries when it starts, as one text: a call
/// made from code execution sends it whole there, others send `{}` and stream
/// it as deltas.
fn anthropic_start_input(block_body: &[u8]) -> Option<Vec<String>> {
    let mut out = Vec::new();
    for input in raw_top_level_values(block_body, "input")? {
        let text = if input.get().starts_with('"') {
            serde_json::from_str(input.get()).ok()?
        } else {
            arguments_source_text(&input, &mut None)?
        };
        if !text.is_empty() {
            out.push(text);
        }
    }
    Some(out)
}

fn decoded_chat_frame_continuations(body: &[u8]) -> Option<Vec<String>> {
    match raw_top_level_unique_type(body).ok()?.as_deref() {
        Some("content_block_delta") => {
            let delta = raw_top_level_unique_object(body, "delta").ok()??;
            match raw_top_level_unique_type(delta.get().as_bytes())
                .ok()?
                .as_deref()
            {
                Some("text_delta") => raw_top_level_string_values(delta.get().as_bytes(), "text"),
                Some("input_json_delta") => {
                    raw_top_level_string_values(delta.get().as_bytes(), "partial_json")
                }
                Some(_) | None => Some(Vec::new()),
            }
        }
        Some("content_block_start") => {
            let block = raw_top_level_unique_object(body, "content_block").ok()??;
            let block_body = block.get().as_bytes();
            match raw_top_level_unique_type(block_body).ok()?.as_deref() {
                Some("text") => raw_top_level_string_values(block_body, "text"),
                Some(kind) if is_anthropic_tool_use(kind) => anthropic_start_input(block_body),
                Some(_) | None => Some(Vec::new()),
            }
        }
        _ => {
            let choices = raw_top_level_unique_array(body, "choices").ok()??;
            let choices = raw_array_items(&choices)?;
            let mut out = Vec::new();
            for choice in choices {
                if !raw_is_object(&choice) {
                    return None;
                }
                let delta = match raw_top_level_unique_object(choice.get().as_bytes(), "delta") {
                    Ok(Some(delta)) => delta,
                    Ok(None) => continue,
                    Err(()) => return None,
                };
                let delta_body = delta.get().as_bytes();
                let mut content = raw_top_level_values(delta_body, "content")?;
                if content.len() > 1 {
                    return None;
                }
                if let Some(content) = content.pop() {
                    match content.get().trim_start().as_bytes().first() {
                        Some(b'"') => out.push(serde_json::from_str(content.get()).ok()?),
                        Some(b'[') => {
                            for part in raw_array_items(&content)? {
                                if !raw_is_object(&part) {
                                    return None;
                                }
                                let part_body = part.get().as_bytes();
                                if let Some(field) = raw_top_level_unique_type(part_body)
                                    .ok()?
                                    .as_deref()
                                    .and_then(chat_visible_content_part_field)
                                {
                                    out.extend(raw_top_level_string_values(part_body, field)?);
                                }
                            }
                        }
                        Some(b'n') => {}
                        _ => return None,
                    }
                }
                out.extend(raw_top_level_string_values(delta_body, "refusal")?);
                let tool_calls = raw_top_level_unique_array(delta_body, "tool_calls").ok()?;
                if let Some(tool_calls) = tool_calls {
                    for tool_call in raw_array_items(&tool_calls)? {
                        if !raw_is_object(&tool_call) {
                            return None;
                        }
                        let tool_body = tool_call.get().as_bytes();
                        for (container, field) in chat_tool_continuation_fields(tool_body)? {
                            for payload in raw_top_level_values(tool_body, container)? {
                                if payload.get() == "null" {
                                    continue;
                                }
                                if !raw_is_object(&payload) {
                                    return None;
                                }
                                out.extend(raw_top_level_string_values(
                                    payload.get().as_bytes(),
                                    field,
                                )?);
                            }
                        }
                    }
                }
                let function_call =
                    raw_top_level_unique_object(delta_body, "function_call").ok()?;
                if let Some(function_call) = function_call {
                    out.extend(raw_top_level_string_values(
                        function_call.get().as_bytes(),
                        "arguments",
                    )?);
                }
            }
            Some(out)
        }
    }
}

/// The raw source continuations preserve every occurrence of visible carrier
/// fields. Supplementary scan text therefore excludes those same paths: a
/// normal frame must not send one visible value to a guardrail as typed,
/// source, and supplementary text at once.
fn decoded_chat_frame_supplemental_values(body: &[u8]) -> Option<Vec<String>> {
    if raw_top_level_unique_type(body).ok()?.as_deref() == Some("content_block_delta") {
        return Some(Vec::new());
    }
    if raw_top_level_unique_type(body).ok()?.as_deref() == Some("content_block_start") {
        let block = raw_top_level_unique_object(body, "content_block").ok()??;
        return match raw_top_level_unique_type(block.get().as_bytes())
            .ok()?
            .as_deref()
        {
            Some(kind) if is_anthropic_tool_use(kind) => {
                raw_top_level_string_values(block.get().as_bytes(), "name")
            }
            Some(_) | None => Some(Vec::new()),
        };
    }

    let choices = raw_top_level_unique_array(body, "choices").ok()??;
    let choices = raw_array_items(&choices)?;
    let mut out = Vec::new();
    for choice in choices {
        if !raw_is_object(&choice) {
            return None;
        }
        let delta = match raw_top_level_unique_object(choice.get().as_bytes(), "delta") {
            Ok(Some(delta)) => delta,
            Ok(None) => continue,
            Err(()) => return None,
        };
        let tool_calls = raw_top_level_unique_array(delta.get().as_bytes(), "tool_calls").ok()?;
        if let Some(tool_calls) = tool_calls {
            for tool_call in raw_array_items(&tool_calls)? {
                if !raw_is_object(&tool_call) {
                    return None;
                }
                let tool_body = tool_call.get().as_bytes();
                for (container, _) in chat_tool_continuation_fields(tool_body)? {
                    for payload in raw_top_level_values(tool_body, container)? {
                        if payload.get() == "null" {
                            continue;
                        }
                        if !raw_is_object(&payload) {
                            return None;
                        }
                        out.extend(raw_top_level_string_values(
                            payload.get().as_bytes(),
                            "name",
                        )?);
                    }
                }
            }
        }
        let function_call =
            raw_top_level_unique_object(delta.get().as_bytes(), "function_call").ok()?;
        if let Some(function_call) = function_call {
            out.extend(raw_top_level_string_values(
                function_call.get().as_bytes(),
                "name",
            )?);
        }
    }
    Some(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StreamContinuation {
    key: String,
    /// A semantic carrier family. A source form that has no durable carrier
    /// identity is never allowed to merge with a different member of this
    /// family on a later frame.
    family: String,
    identity: String,
    identity_is_ambiguous: bool,
    text: String,
}

impl StreamContinuation {
    /// Whether this carrier streams a tool call's JSON-encoded arguments,
    /// read by value once joined: a Chat call's `function.arguments` (or the
    /// legacy `function_call.arguments`), an Anthropic `input_json_delta`,
    /// a Responses call's argument deltas and `arguments`.
    fn carries_arguments(&self) -> bool {
        let id = self.identity.as_str();
        id == "arguments"
            || id == "partial_json"
            || id.ends_with(":arguments")
            || id.contains("_arguments.delta\"")
    }
}

enum SourceContinuations {
    Absent,
    Ready(Vec<StreamContinuation>),
    Unevaluable,
}

/// The key prefix every carrier of one Responses output item shares. The
/// item's `output_index` names it; an upstream (GitHub Copilot) can give each
/// event of one item a different `item_id`, so that is read only when there is
/// no index.
fn responses_item_family(payload: &[u8], item: Option<&RawJson<'_>>) -> Result<Option<String>, ()> {
    if let Some(index) = raw_top_level_unique_index(payload, "output_index")? {
        return Ok(Some(format!("responses:{index}")));
    }
    let top_level = raw_top_level_unique_string(payload, "item_id")?;
    let nested = match item {
        Some(item) => raw_top_level_unique_string(item.get().as_bytes(), "id")?,
        None => None,
    };
    let id = match (top_level, nested) {
        (Some(top_level), Some(nested)) if top_level != nested => return Err(()),
        (top_level, nested) => top_level.or(nested),
    };
    Ok(id
        .filter(|id| !id.is_empty())
        .map(|id| format!("responses:id:{id:?}")))
}

fn append_source_branches(
    out: &mut Vec<StreamContinuation>,
    seen_keys: &mut std::collections::HashSet<String>,
    source_values: &mut Vec<String>,
    family: String,
    identity: String,
    identity_is_ambiguous: bool,
    values: Vec<String>,
) -> Result<(), ()> {
    let (first, last) = match values.as_slice() {
        [] => return Ok(()),
        [only] => (only, only),
        [first, last] => (first, last),
        _ => return Err(()),
    };
    source_values.extend(values.iter().cloned());
    for (branch, value) in [("first", first), ("last", last)] {
        let key = format!("{family}:{identity}:{branch}");
        if !seen_keys.insert(key.clone()) {
            return Err(());
        }
        out.push(StreamContinuation {
            key,
            family: family.clone(),
            identity: identity.clone(),
            identity_is_ambiguous,
            text: value.clone(),
        });
    }
    Ok(())
}

fn source_values_match_expected(mut source_values: Vec<String>, mut expected: Vec<String>) -> bool {
    // Object member order is not semantic. Keep duplicate counts, but do not
    // reject a valid source frame merely because a provider serialised its
    // tool fields before its text field.
    source_values.sort_unstable();
    expected.sort_unstable();
    source_values == expected
}

fn responses_content_index(payload: &[u8]) -> Result<String, ()> {
    raw_top_level_unique_index(payload, "content_index")?
        .map(|index| index.to_string())
        .ok_or(())
}

fn responses_content_part_selected_values(payload: &[u8]) -> Result<Vec<String>, ()> {
    let part = raw_top_level_unique_object(payload, "part")?.ok_or(())?;
    let Some(field) = raw_top_level_unique_type(part.get().as_bytes())?
        .as_deref()
        .and_then(responses_visible_content_part_field)
    else {
        return Ok(Vec::new());
    };
    raw_top_level_string_values(part.get().as_bytes(), field).ok_or(())
}

fn responses_output_item_selected_values(item: &RawJson<'_>) -> Result<Vec<String>, ()> {
    let mut text = String::new();
    append_responses_output_item_strings(&mut text, item).ok_or(())?;
    Ok((!text.is_empty()).then_some(text).into_iter().collect())
}

fn responses_terminal_selected_values(payload: &[u8]) -> Result<Vec<String>, ()> {
    let response = raw_top_level_unique_object(payload, "response")?.ok_or(())?;
    let mut text = String::new();
    append_responses_output_strings(&mut text, response.get().as_bytes()).ok_or(())?;
    Ok((!text.is_empty()).then_some(text).into_iter().collect())
}

/// The client-visible source values on one Responses event. Every arm is
/// type-aware: media/reasoning carriers remain opaque even when an upstream
/// sends the event without any preceding delta.
fn responses_stream_selected_values(payload: &[u8]) -> Result<Vec<String>, ()> {
    let Some(kind) = raw_top_level_unique_string(payload, "type")? else {
        return Ok(Vec::new());
    };
    if let Some(event) = responses_direct_stream_event(&kind) {
        let mut values = Vec::new();
        for field in event.fields {
            values.extend(raw_top_level_string_values(payload, field).ok_or(())?);
        }
        return Ok(values);
    }
    match kind.as_str() {
        "response.content_part.added" | "response.content_part.done" => {
            responses_content_part_selected_values(payload)
        }
        "response.output_item.added" | "response.output_item.done" => {
            let item = raw_top_level_unique_object(payload, "item")?.ok_or(())?;
            responses_output_item_selected_values(&item)
        }
        "response.completed" | "response.incomplete" | "response.failed" => {
            responses_terminal_selected_values(payload)
        }
        _ => Ok(Vec::new()),
    }
}

fn append_responses_source_continuation(
    out: &mut Vec<StreamContinuation>,
    keys: &mut std::collections::HashSet<String>,
    family: String,
    identity: String,
    values: Vec<String>,
) -> Result<(), ()> {
    let mut source_values = Vec::new();
    append_source_branches(
        out,
        keys,
        &mut source_values,
        family,
        identity,
        false,
        values,
    )
}

fn responses_source_continuations(payload: &[u8]) -> SourceContinuations {
    let kind = match raw_top_level_unique_string(payload, "type") {
        Ok(Some(kind)) => kind,
        Ok(None) => return SourceContinuations::Absent,
        Err(()) => return SourceContinuations::Unevaluable,
    };
    if !responses_stream_event_is_visible(&kind) {
        return SourceContinuations::Absent;
    }

    let mut out = Vec::new();
    let mut keys = std::collections::HashSet::new();
    let result = (|| -> Result<(), ()> {
        if let Some(event) = responses_direct_stream_event(&kind) {
            let fields = event
                .fields
                .iter()
                .map(|field| {
                    Ok((
                        *field,
                        raw_top_level_string_values(payload, field).ok_or(())?,
                    ))
                })
                .collect::<Result<Vec<_>, ()>>()?;
            if fields.iter().all(|(_, values)| values.is_empty()) {
                return Ok(());
            }
            let family = responses_item_family(payload, None)?.ok_or(())?;
            let content_index = if event.content_index {
                responses_content_index(payload)?
            } else {
                String::new()
            };
            for (field, values) in fields {
                append_responses_source_continuation(
                    &mut out,
                    &mut keys,
                    family.clone(),
                    format!("{kind:?}:{content_index}:{field}"),
                    values,
                )?;
            }
            return Ok(());
        }
        match kind.as_str() {
            "response.content_part.added" | "response.content_part.done" => {
                let values = responses_content_part_selected_values(payload)?;
                if values.is_empty() {
                    return Ok(());
                }
                let content_index = responses_content_index(payload)?;
                append_responses_source_continuation(
                    &mut out,
                    &mut keys,
                    responses_item_family(payload, None)?.ok_or(())?,
                    format!("{kind:?}:{content_index}:part"),
                    values,
                )
            }
            "response.output_item.added" | "response.output_item.done" => {
                let item = raw_top_level_unique_object(payload, "item")?.ok_or(())?;
                let values = responses_output_item_selected_values(&item)?;
                if values.is_empty() {
                    return Ok(());
                }
                append_responses_source_continuation(
                    &mut out,
                    &mut keys,
                    responses_item_family(payload, Some(&item))?.ok_or(())?,
                    format!("{kind:?}:item"),
                    values,
                )
            }
            "response.completed" | "response.incomplete" | "response.failed" => {
                let values = responses_terminal_selected_values(payload)?;
                if values.is_empty() {
                    return Ok(());
                }
                append_responses_source_continuation(
                    &mut out,
                    &mut keys,
                    "responses:terminal".to_owned(),
                    format!("{kind:?}:response"),
                    values,
                )
            }
            _ => Ok(()),
        }
    })();
    if result.is_err() {
        SourceContinuations::Unevaluable
    } else if out.is_empty() {
        SourceContinuations::Absent
    } else {
        SourceContinuations::Ready(out)
    }
}

struct SourceBranchIdentity {
    family: String,
    identity: String,
    identity_is_ambiguous: bool,
}

fn append_raw_string_carrier(
    out: &mut Vec<StreamContinuation>,
    keys: &mut std::collections::HashSet<String>,
    source_values: &mut Vec<String>,
    source: SourceBranchIdentity,
    body: &[u8],
    key: &str,
) -> Result<(), ()> {
    append_source_branches(
        out,
        keys,
        source_values,
        source.family,
        source.identity,
        source.identity_is_ambiguous,
        raw_top_level_string_values(body, key).ok_or(())?,
    )
}

fn raw_part_identity(body: &[u8]) -> Result<String, ()> {
    // Content arrays can repeat a visible text or refusal field. Their numeric index
    // is the only canonical identity that remains stable when a provider
    // later adds an optional `id`.
    raw_top_level_unique_index(body, "index")?
        .map(|index| format!("index:{index}"))
        .ok_or(())
}

fn anthropic_source_continuations(
    payload: &[u8],
    kind: &str,
    expected: Vec<String>,
) -> SourceContinuations {
    let index = match raw_top_level_unique_index(payload, "index") {
        Ok(Some(index)) => index.to_string(),
        _ => return SourceContinuations::Unevaluable,
    };
    let family = format!("anthropic:{index}");
    let mut out = Vec::new();
    let mut keys = std::collections::HashSet::new();
    let mut source_values = Vec::new();
    let result = match kind {
        "content_block_delta" => {
            let delta = match raw_top_level_unique_object(payload, "delta") {
                Ok(Some(delta)) => delta,
                _ => return SourceContinuations::Unevaluable,
            };
            let delta_body = delta.get().as_bytes();
            let kind = match raw_top_level_unique_type(delta_body) {
                Ok(kind) => kind,
                Err(()) => return SourceContinuations::Unevaluable,
            };
            match kind.as_deref() {
                Some("text_delta") => append_raw_string_carrier(
                    &mut out,
                    &mut keys,
                    &mut source_values,
                    SourceBranchIdentity {
                        family: family.clone(),
                        identity: "text".to_owned(),
                        identity_is_ambiguous: false,
                    },
                    delta_body,
                    "text",
                ),
                Some("input_json_delta") => append_raw_string_carrier(
                    &mut out,
                    &mut keys,
                    &mut source_values,
                    SourceBranchIdentity {
                        family: family.clone(),
                        identity: "partial_json".to_owned(),
                        identity_is_ambiguous: false,
                    },
                    delta_body,
                    "partial_json",
                ),
                Some(_) | None => Ok(()),
            }
        }
        "content_block_start" => {
            let block = match raw_top_level_unique_object(payload, "content_block") {
                Ok(Some(block)) => block,
                _ => return SourceContinuations::Unevaluable,
            };
            let block_body = block.get().as_bytes();
            let kind = match raw_top_level_unique_type(block_body) {
                Ok(kind) => kind,
                Err(()) => return SourceContinuations::Unevaluable,
            };
            match kind.as_deref() {
                Some("text") => append_raw_string_carrier(
                    &mut out,
                    &mut keys,
                    &mut source_values,
                    SourceBranchIdentity {
                        family: family.clone(),
                        identity: "text".to_owned(),
                        identity_is_ambiguous: false,
                    },
                    block_body,
                    "text",
                ),
                Some(kind) if is_anthropic_tool_use(kind) => {
                    match anthropic_start_input(block_body) {
                        Some(values) => append_source_branches(
                            &mut out,
                            &mut keys,
                            &mut source_values,
                            family.clone(),
                            "input".to_owned(),
                            false,
                            values,
                        ),
                        None => Err(()),
                    }
                }
                Some(_) | None => Ok(()),
            }
        }
        _ => return SourceContinuations::Absent,
    };
    if result.is_err() || !source_values_match_expected(source_values, expected) {
        SourceContinuations::Unevaluable
    } else if out.is_empty() {
        SourceContinuations::Absent
    } else {
        SourceContinuations::Ready(out)
    }
}

fn chat_choice_source_continuations(payload: &[u8]) -> SourceContinuations {
    let Some(expected) = decoded_chat_frame_continuations(payload) else {
        return SourceContinuations::Absent;
    };
    let kind = match raw_top_level_unique_string(payload, "type") {
        Ok(Some(kind)) => Some(kind),
        Ok(None) => None,
        Err(()) => return SourceContinuations::Unevaluable,
    };
    if let Some(kind @ ("content_block_delta" | "content_block_start")) = kind.as_deref() {
        return anthropic_source_continuations(payload, kind, expected);
    }
    let choices = match raw_top_level_unique_array(payload, "choices") {
        Ok(Some(choices)) => match raw_array_items(&choices) {
            Some(choices) => choices,
            None => return SourceContinuations::Unevaluable,
        },
        Ok(None) | Err(()) => return SourceContinuations::Unevaluable,
    };
    let mut out = Vec::new();
    let mut keys = std::collections::HashSet::new();
    let mut source_values = Vec::new();
    let mut choice_indexes = std::collections::HashSet::new();
    for choice in choices {
        if !raw_is_object(&choice) {
            return SourceContinuations::Unevaluable;
        }
        let choice_body = choice.get().as_bytes();
        let choice_index = match raw_top_level_unique_index(choice_body, "index") {
            Ok(Some(index)) if choice_indexes.insert(index) => index.to_string(),
            _ => return SourceContinuations::Unevaluable,
        };
        let delta = match raw_top_level_unique_object(choice_body, "delta") {
            Ok(Some(delta)) => delta,
            Ok(None) => continue,
            Err(()) => return SourceContinuations::Unevaluable,
        };
        let delta_body = delta.get().as_bytes();
        let mut content = match raw_top_level_values(delta_body, "content") {
            Some(content) => content,
            None => return SourceContinuations::Unevaluable,
        };
        if content.len() > 1 {
            return SourceContinuations::Unevaluable;
        }
        if let Some(content) = content.pop() {
            match content.get().trim_start().as_bytes().first() {
                Some(b'"') => {
                    let value = match serde_json::from_str::<String>(content.get()) {
                        Ok(value) => value,
                        Err(_) => return SourceContinuations::Unevaluable,
                    };
                    if append_source_branches(
                        &mut out,
                        &mut keys,
                        &mut source_values,
                        format!("chat:{choice_index}:content"),
                        "scalar".to_owned(),
                        true,
                        vec![value],
                    )
                    .is_err()
                    {
                        return SourceContinuations::Unevaluable;
                    }
                }
                Some(b'[') => {
                    let Some(parts) = raw_array_items(&content) else {
                        return SourceContinuations::Unevaluable;
                    };
                    let mut part_ids = std::collections::HashSet::new();
                    let mut unindexed: Vec<String> = Vec::new();
                    for part in parts {
                        if !raw_is_object(&part) {
                            return SourceContinuations::Unevaluable;
                        }
                        let part_body = part.get().as_bytes();
                        let kind = match raw_top_level_unique_type(part_body) {
                            Ok(kind) => kind,
                            Err(()) => return SourceContinuations::Unevaluable,
                        };
                        let Some(field) = kind.as_deref().and_then(chat_visible_content_part_field)
                        else {
                            continue;
                        };
                        let visible_values = match raw_top_level_string_values(part_body, field) {
                            Some(visible_values) => visible_values,
                            None => return SourceContinuations::Unevaluable,
                        };
                        if visible_values.is_empty() {
                            continue;
                        }
                        // Mistral's reasoning models send text parts with no
                        // `index`, then plain strings: one text, in order.
                        if field == "text"
                            && visible_values.len() == 1
                            && raw_top_level_unique_index(part_body, "index") == Ok(None)
                        {
                            unindexed.extend(visible_values);
                            continue;
                        }
                        let part_id = match raw_part_identity(part_body) {
                            Ok(part_id) if part_ids.insert(part_id.clone()) => part_id,
                            _ => return SourceContinuations::Unevaluable,
                        };
                        if append_source_branches(
                            &mut out,
                            &mut keys,
                            &mut source_values,
                            format!("chat:{choice_index}:content"),
                            format!("part:{part_id}:{field}"),
                            false,
                            visible_values,
                        )
                        .is_err()
                        {
                            return SourceContinuations::Unevaluable;
                        }
                    }
                    if !unindexed.is_empty() {
                        let text = unindexed.concat();
                        source_values.extend(unindexed);
                        if append_source_branches(
                            &mut out,
                            &mut keys,
                            &mut Vec::new(),
                            format!("chat:{choice_index}:content"),
                            "scalar".to_owned(),
                            true,
                            vec![text],
                        )
                        .is_err()
                        {
                            return SourceContinuations::Unevaluable;
                        }
                    }
                }
                Some(b'n') => {}
                _ => return SourceContinuations::Unevaluable,
            }
        }
        if append_raw_string_carrier(
            &mut out,
            &mut keys,
            &mut source_values,
            SourceBranchIdentity {
                family: format!("chat:{choice_index}:refusal"),
                identity: "refusal".to_owned(),
                identity_is_ambiguous: false,
            },
            delta_body,
            "refusal",
        )
        .is_err()
        {
            return SourceContinuations::Unevaluable;
        }
        let tool_calls = match raw_top_level_unique_array(delta_body, "tool_calls") {
            Ok(tool_calls) => tool_calls,
            Err(()) => return SourceContinuations::Unevaluable,
        };
        if let Some(tool_calls) = tool_calls {
            let Some(tool_calls) = raw_array_items(&tool_calls) else {
                return SourceContinuations::Unevaluable;
            };
            let mut tool_indexes = std::collections::HashSet::new();
            for tool_call in tool_calls {
                if !raw_is_object(&tool_call) {
                    return SourceContinuations::Unevaluable;
                }
                let tool_body = tool_call.get().as_bytes();
                // Gemini's OpenAI-compatible endpoint sends each call whole,
                // with an `id` and no `index`.
                let tool_index = match (
                    raw_top_level_unique_index(tool_body, "index"),
                    raw_top_level_unique_string(tool_body, "id"),
                ) {
                    (Ok(Some(index)), _) => index.to_string(),
                    (Ok(None), Ok(Some(id))) if !id.is_empty() => format!("id:{id:?}"),
                    _ => return SourceContinuations::Unevaluable,
                };
                if !tool_indexes.insert(tool_index.clone()) {
                    return SourceContinuations::Unevaluable;
                }
                for (container, field) in match chat_tool_continuation_fields(tool_body) {
                    Some(fields) => fields,
                    None => return SourceContinuations::Unevaluable,
                } {
                    let nested = match raw_top_level_unique_object(tool_body, container) {
                        Ok(nested) => nested,
                        Err(()) => return SourceContinuations::Unevaluable,
                    };
                    if let Some(nested) = nested {
                        if append_raw_string_carrier(
                            &mut out,
                            &mut keys,
                            &mut source_values,
                            SourceBranchIdentity {
                                family: format!("chat:{choice_index}:tool:{tool_index}"),
                                identity: format!("{container}:{field}"),
                                identity_is_ambiguous: false,
                            },
                            nested.get().as_bytes(),
                            field,
                        )
                        .is_err()
                        {
                            return SourceContinuations::Unevaluable;
                        }
                    }
                }
            }
        }
        let function_call = match raw_top_level_unique_object(delta_body, "function_call") {
            Ok(function_call) => function_call,
            Err(()) => return SourceContinuations::Unevaluable,
        };
        if let Some(function_call) = function_call {
            if append_raw_string_carrier(
                &mut out,
                &mut keys,
                &mut source_values,
                SourceBranchIdentity {
                    family: format!("chat:{choice_index}:legacy_function"),
                    identity: "arguments".to_owned(),
                    identity_is_ambiguous: false,
                },
                function_call.get().as_bytes(),
                "arguments",
            )
            .is_err()
            {
                return SourceContinuations::Unevaluable;
            }
        }
    }
    if source_values_match_expected(source_values, expected) {
        SourceContinuations::Ready(out)
    } else {
        SourceContinuations::Unevaluable
    }
}

fn completions_source_continuations(payload: &[u8]) -> SourceContinuations {
    let choices = match raw_top_level_unique_array(payload, "choices") {
        Ok(Some(choices)) => match raw_array_items(&choices) {
            Some(choices) => choices,
            None => return SourceContinuations::Unevaluable,
        },
        // The upstream's own failure carries no answer.
        Ok(None) if aisix_gateway::in_band_error_body(payload).is_some() => {
            return SourceContinuations::Absent
        }
        Ok(None) | Err(()) => return SourceContinuations::Unevaluable,
    };
    let mut out = Vec::new();
    let mut keys = std::collections::HashSet::new();
    let mut source_values = Vec::new();
    let mut choice_indexes = std::collections::HashSet::new();
    for choice in choices {
        if !raw_is_object(&choice) {
            return SourceContinuations::Unevaluable;
        }
        let choice_body = choice.get().as_bytes();
        let choice_index = match raw_top_level_unique_index(choice_body, "index") {
            Ok(Some(index)) if choice_indexes.insert(index) => index.to_string(),
            _ => return SourceContinuations::Unevaluable,
        };
        // A chat-shaped answer: what it says is not where this envelope has it.
        for carrier in ["delta", "message"] {
            let filled = |raw: &RawJson<'_>| {
                let mut says = false;
                let read = raw_object_members(raw.get().as_bytes(), |name, value| {
                    says |=
                        name != "role" && !matches!(value.get(), "null" | r#""""# | "[]" | "{}");
                });
                raw.get() != "null" && (read.is_none() || says)
            };
            if raw_top_level_values(choice_body, carrier).is_none_or(|v| v.iter().any(filled)) {
                return SourceContinuations::Unevaluable;
            }
        }
        let text = match raw_top_level_unique_string(choice_body, "text") {
            Ok(Some(text)) => vec![text],
            Ok(None) => Vec::new(),
            Err(()) => return SourceContinuations::Unevaluable,
        };
        if append_source_branches(
            &mut out,
            &mut keys,
            &mut source_values,
            format!("completions:{choice_index}"),
            "text".to_owned(),
            false,
            text,
        )
        .is_err()
        {
            return SourceContinuations::Unevaluable;
        }
    }
    if out.is_empty() {
        SourceContinuations::Absent
    } else {
        SourceContinuations::Ready(out)
    }
}

fn stream_source_continuations(
    protocol: PassthroughProtocol,
    payload: &[u8],
) -> SourceContinuations {
    let payload = payload.trim_ascii();
    if payload.is_empty() || payload == b"[DONE]" {
        return SourceContinuations::Absent;
    }
    match protocol {
        // An opaque protocol offers no carrier identity inside a JSON object
        // or array. A bare JSON string is the one unambiguous source carrier;
        // every broader Raw shape follows the configured unevaluable policy.
        PassthroughProtocol::Raw => {
            if payload.first() != Some(&b'"') {
                return SourceContinuations::Unevaluable;
            }
            let Ok(mut values) =
                crate::json_splice::collect_string_values_where_vec(payload, |_| true)
            else {
                return SourceContinuations::Unevaluable;
            };
            let Some(text) = values.pop() else {
                return SourceContinuations::Unevaluable;
            };
            if !values.is_empty() {
                return SourceContinuations::Unevaluable;
            }
            if text.is_empty() {
                SourceContinuations::Absent
            } else {
                SourceContinuations::Ready(vec![StreamContinuation {
                    key: "raw:payload:first".to_owned(),
                    family: "raw".to_owned(),
                    identity: "payload".to_owned(),
                    identity_is_ambiguous: false,
                    text,
                }])
            }
        }
        PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages => {
            chat_choice_source_continuations(payload)
        }
        PassthroughProtocol::OpenaiCompletions => completions_source_continuations(payload),
        PassthroughProtocol::OpenaiResponses => responses_source_continuations(payload),
    }
}

/// The key prefixes of the carriers a frame ends: a Responses output item, an
/// Anthropic content block, or a Chat choice. Their text is complete, so once
/// it has been scanned and released a window need not keep it. A Chat choice
/// ends only on a chunk that adds nothing to it, because some servers put a
/// finish reason on every chunk.
fn closed_continuation_prefixes(
    protocol: PassthroughProtocol,
    payload: &[u8],
) -> Result<Vec<String>, ()> {
    if payload.is_empty() || payload == b"[DONE]" {
        return Ok(Vec::new());
    }
    match protocol {
        PassthroughProtocol::OpenaiResponses => {
            if raw_top_level_unique_string(payload, "type")?.as_deref()
                != Some("response.output_item.done")
            {
                return Ok(Vec::new());
            }
            let item = raw_top_level_unique_object(payload, "item")?;
            let family = responses_item_family(payload, item.as_ref())?;
            Ok(family.map(|f| format!("{f}:")).into_iter().collect())
        }
        PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages => {
            Ok(closed_chat_prefixes(payload).unwrap_or_default())
        }
        PassthroughProtocol::Raw | PassthroughProtocol::OpenaiCompletions => Ok(Vec::new()),
    }
}

fn closed_chat_prefixes(payload: &[u8]) -> Option<Vec<String>> {
    if raw_top_level_unique_type(payload).ok()?.as_deref() == Some("content_block_stop") {
        let index = raw_top_level_unique_index(payload, "index").ok()??;
        return Some(vec![format!("anthropic:{index}:")]);
    }
    let choices = raw_top_level_unique_array(payload, "choices").ok()??;
    let mut closed = Vec::new();
    for choice in raw_array_items(&choices)? {
        let choice = choice.get().as_bytes();
        let mut adds = false;
        if let Some(delta) = raw_top_level_unique_object(choice, "delta").ok()? {
            raw_object_members(delta.get().as_bytes(), |name, value| {
                adds |= name != "role" && !matches!(value.get(), "null" | "\"\"" | "[]" | "{}");
            })?;
        }
        if !adds
            && raw_top_level_unique_string(choice, "finish_reason")
                .ok()?
                .is_some_and(|reason| !matches!(&*reason, "" | "null"))
        {
            let index = raw_top_level_unique_index(choice, "index").ok()??;
            closed.push(format!("chat:{index}:"));
        }
    }
    Some(closed)
}

fn frame_guardrail_supplemental_values(
    protocol: PassthroughProtocol,
    frame: &[u8],
    has_source_continuations: bool,
    has_typed_continuation: bool,
) -> Result<Vec<String>, ()> {
    // A detected Completions frame exposes no output carrier beyond
    // `choices[].text`, which `completions_source_continuations` reads
    // directly. Provider extensions are opaque, including when this frame
    // has no text delta, so they never become a generic supplemental scan.
    if matches!(protocol, PassthroughProtocol::OpenaiCompletions) {
        return Ok(Vec::new());
    }
    // A typed continuation without source proof becomes unevaluable; do not
    // add a second, generic supplemental scan for that same frame.
    if has_typed_continuation && !has_source_continuations {
        return Ok(Vec::new());
    }
    if !has_source_continuations {
        return Ok(frame_guardrail_values(protocol, frame));
    }

    let Some(payload) = crate::redact::frame_payload(frame) else {
        return Ok(Vec::new());
    };
    let payload = payload.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return Ok(Vec::new());
    }
    match protocol {
        // The raw source continuation is the complete decoded payload.
        PassthroughProtocol::Raw => Ok(Vec::new()),
        PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages => {
            decoded_chat_frame_supplemental_values(payload.as_bytes()).ok_or(())
        }
        PassthroughProtocol::OpenaiCompletions => Ok(Vec::new()),
        // Responses source continuations cover every type-aware visible
        // carrier, so no generic raw field is supplemental.
        PassthroughProtocol::OpenaiResponses => Ok(Vec::new()),
    }
}

fn decoded_chat_frame_values(body: &[u8]) -> Option<Vec<String>> {
    decoded_chat_frame_supplemental_values(body)
}

fn decoded_responses_frame_values(body: &[u8]) -> Option<Vec<String>> {
    responses_stream_selected_values(body).ok()
}

fn frame_guardrail_values(protocol: PassthroughProtocol, frame: &[u8]) -> Vec<String> {
    let Some(payload) = crate::redact::frame_payload(frame) else {
        return Vec::new();
    };
    let payload = payload.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return Vec::new();
    }
    match protocol {
        PassthroughProtocol::Raw => {
            decoded_json_string_values_vec_where(payload.as_bytes(), |_| true)
                .unwrap_or_else(|| vec![payload.to_string()])
        }
        PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages => {
            decoded_chat_frame_values(payload.as_bytes()).unwrap_or_default()
        }
        PassthroughProtocol::OpenaiCompletions => Vec::new(),
        PassthroughProtocol::OpenaiResponses => {
            decoded_responses_frame_values(payload.as_bytes()).unwrap_or_default()
        }
    }
}

/// Guardrail-only text for a streamed frame. Capture and hold-back retain
/// their typed visible-content extraction in [`frame_parts`], while this
/// source-preserving pass retains duplicate selected carriers. Chat and
/// Responses media fields remain opaque even when forwarded verbatim.
#[cfg(test)]
fn frame_guardrail_text(protocol: PassthroughProtocol, frame: &[u8]) -> String {
    let Some(payload) = crate::redact::frame_payload(frame) else {
        return String::new();
    };
    let payload = payload.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return String::new();
    }
    match protocol {
        PassthroughProtocol::Raw => {
            decoded_json_string_values(payload.as_bytes()).unwrap_or_else(|| payload.to_string())
        }
        PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages => {
            // A detected Chat frame can carry opaque multimodal values.
            // Without a successful type-aware selection, relay it but do not
            // send a raw fallback to an external output guardrail.
            decoded_chat_frame_string_values(payload.as_bytes()).unwrap_or_default()
        }
        PassthroughProtocol::OpenaiCompletions => {
            let mut scan_error = None;
            decoded_completions_response_string_values(payload.as_bytes(), &mut scan_error)
                .unwrap_or_default()
        }
        PassthroughProtocol::OpenaiResponses => {
            // As with buffered Responses output, only a successful
            // source-aware selection may cross the external guardrail
            // boundary. A malformed frame stays forwarded but opaque.
            decoded_responses_frame_string_values(payload.as_bytes()).unwrap_or_default()
        }
    }
}

/// The independent source-identified channels scanned for one stream frame.
/// `supplemental` preserves selected non-carrier source values. Keeping them
/// separate prevents frame metadata from interrupting a sensitive literal
/// split across output deltas.
#[derive(Default)]
struct StreamGuardrailText {
    continuations: Vec<StreamContinuation>,
    /// Values with no continuation carrier. They are checked separately so
    /// unrelated JSON fields cannot become one regex/remote-model segment.
    supplemental: Vec<String>,
    unevaluable: bool,
    /// A supplementary selector failed after a source carrier was proven.
    /// This is a local selection failure, not an upstream guardrail outage:
    /// output `fail_open` must not turn it into an unscanned provider field.
    supplemental_unevaluable: bool,
    /// What the frame ends ([`closed_continuation_prefixes`]). Closures wait
    /// until their already-buffered text has passed a guardrail scan.
    /// Removing them on the terminal event would erase a short delta before
    /// an end-of-stream or full-buffer scan.
    closed_prefixes: Vec<String>,
}

fn stream_guardrail_text(
    protocol: PassthroughProtocol,
    frame: &[u8],
    continuation: String,
) -> StreamGuardrailText {
    let payload = crate::redact::frame_payload(frame);
    if protocol != PassthroughProtocol::Raw
        && payload
            .as_ref()
            .is_some_and(|payload| image_event_has_no_text(payload.trim().as_bytes()))
    {
        return StreamGuardrailText::default();
    }
    let hidden_reasoning = is_messages_family(protocol)
        && payload.as_ref().is_some_and(|payload| {
            hidden_chat_stream_reasoning_frame(payload.trim().as_bytes()) == Some(true)
        });
    let responses_visible_carrier = matches!(protocol, PassthroughProtocol::OpenaiResponses)
        && payload.as_ref().is_some_and(|payload| {
            matches!(
                raw_top_level_unique_string(payload.trim().as_bytes(), "type"),
                Ok(Some(kind)) if responses_stream_event_is_visible(&kind)
            )
        });
    let typed_continuation = if hidden_reasoning
        || (matches!(protocol, PassthroughProtocol::OpenaiResponses) && !responses_visible_carrier)
    {
        String::new()
    } else if is_messages_family(protocol) {
        // `frame_parts` retains text-shaped fields for capture and hold-back,
        // including ones on opaque multimodal parts. Its raw scan text must
        // not make such a part an external-guardrail candidate or prevent a
        // sibling, type-allowed text/tool value from being scanned.
        payload
            .as_ref()
            .and_then(|payload| {
                decoded_chat_frame_continuations(payload.trim().as_bytes())
                    .map(|values| values.join("\n"))
            })
            .unwrap_or(continuation)
    } else {
        continuation
    };
    let has_typed_continuation = !typed_continuation.is_empty();
    let source = if hidden_reasoning {
        SourceContinuations::Absent
    } else {
        payload
            .as_ref()
            .map_or(SourceContinuations::Absent, |payload| {
                stream_source_continuations(protocol, payload.trim().as_bytes())
            })
    };
    let (closed_prefixes, terminal_unevaluable) = match payload
        .as_ref()
        .map(|payload| closed_continuation_prefixes(protocol, payload.trim().as_bytes()))
    {
        Some(Ok(prefixes)) => (prefixes, false),
        Some(Err(())) => (Vec::new(), true),
        None => (Vec::new(), false),
    };
    let (continuations, has_source_continuations, source_unevaluable) = match source {
        SourceContinuations::Ready(source) => {
            let has_source_continuations = !source.is_empty();
            (source, has_source_continuations, false)
        }
        // A typed visible delta without a source carrier proof cannot be
        // continued safely into the next frame. Do not create a generic
        // positional fallback channel for it.
        SourceContinuations::Absent if has_typed_continuation => (Vec::new(), false, true),
        SourceContinuations::Absent => (Vec::new(), false, false),
        // Do not assign an ordinal to an unkeyable source channel. The
        // caller applies the configured fail-open/fail-closed policy.
        SourceContinuations::Unevaluable => (Vec::new(), false, true),
    };
    let mut unevaluable = source_unevaluable || terminal_unevaluable;
    let mut supplemental_unevaluable = false;
    let supplemental = if unevaluable {
        Vec::new()
    } else {
        // A source-proofed frame can still carry supplemental selected
        // strings (for example completions metadata). If that bounded walk
        // fails, dropping it would turn a cap or malformed JSON into an
        // unscanned bypass; let the caller apply its unevaluable policy.
        match frame_guardrail_supplemental_values(
            protocol,
            frame,
            has_source_continuations,
            has_typed_continuation,
        ) {
            Ok(values) => values,
            Err(()) => {
                unevaluable = true;
                supplemental_unevaluable = true;
                Vec::new()
            }
        }
    };
    StreamGuardrailText {
        continuations,
        supplemental,
        unevaluable,
        supplemental_unevaluable,
        closed_prefixes,
    }
}

fn append_stream_guardrail_text(
    continuations: &mut Vec<StreamContinuation>,
    _continuation_tails: &mut Vec<StreamContinuation>,
    supplemental: &mut Vec<String>,
    closed_prefixes: &mut Vec<String>,
    text: &StreamGuardrailText,
) {
    // A carrier that goes on after its end has not ended.
    closed_prefixes.retain(|prefix| {
        !text
            .continuations
            .iter()
            .any(|c| !c.text.is_empty() && c.key.starts_with(prefix))
    });
    for prefix in &text.closed_prefixes {
        // Do not retain a terminal with no outstanding carrier: otherwise a
        // stream of empty item.done events could grow the close set without
        // contributing any text to the channel cap.
        if continuations
            .iter()
            .chain(text.continuations.iter())
            .any(|continuation| continuation.key.starts_with(prefix))
            && !closed_prefixes.contains(prefix)
        {
            closed_prefixes.push(prefix.clone());
        }
    }
    for incoming in &text.continuations {
        if let Some(existing) = continuations
            .iter_mut()
            .find(|continuation| continuation.key == incoming.key)
        {
            existing.text.push_str(&incoming.text);
        } else {
            continuations.push(incoming.clone());
        }
    }
    // Each is scanned on its own, so one repeated in every frame is kept once.
    for value in text.supplemental.iter().filter(|value| !value.is_empty()) {
        if !supplemental.contains(value) {
            supplemental.push(value.clone());
        }
    }
}

fn stream_continuation_identity_conflicts(
    continuations: &[StreamContinuation],
    text: &StreamGuardrailText,
) -> bool {
    let mut all = continuations.iter().collect::<Vec<_>>();
    for incoming in &text.continuations {
        if all.iter().any(|existing| {
            existing.family == incoming.family
                && existing.identity != incoming.identity
                && (existing.identity_is_ambiguous || incoming.identity_is_ambiguous)
        }) {
            return true;
        }
        all.push(incoming);
    }
    false
}

fn retire_scanned_stream_continuations(
    continuations: &mut Vec<StreamContinuation>,
    continuation_tails: &mut Vec<StreamContinuation>,
    closed_prefixes: &mut Vec<String>,
    still_held: impl Fn(&str) -> bool,
) {
    continuations.retain(|continuation| {
        !closed_prefixes
            .iter()
            .any(|prefix| continuation.key.starts_with(prefix))
    });
    continuation_tails.retain(|continuation| {
        !closed_prefixes
            .iter()
            .any(|prefix| continuation.key.starts_with(prefix))
    });
    closed_prefixes.retain(|prefix| still_held(prefix));
}

/// A fail-open frame with no provable source identity is a hard boundary:
/// nothing before it may be joined with a later keyed delta. The caller still
/// relays the frame, but starts a fresh guardrail scan epoch afterward.
fn reset_stream_guardrail_epoch(
    continuations: &mut Vec<StreamContinuation>,
    continuation_tails: &mut Vec<StreamContinuation>,
    supplemental: &mut Vec<String>,
    closed_prefixes: &mut Vec<String>,
) {
    continuations.clear();
    continuation_tails.clear();
    supplemental.clear();
    closed_prefixes.clear();
}

/// Preserve the completed epoch for its own end-of-stream scan, then make an
/// unevaluable frame a hard continuity boundary for all following carriers.
/// Keeping epochs separate both retains monitor observations and prevents a
/// literal from joining across the unknown frame.
fn seal_stream_guardrail_epoch(
    sealed_epochs: &mut Vec<Vec<String>>,
    continuations: &mut Vec<StreamContinuation>,
    continuation_tails: &mut Vec<StreamContinuation>,
    supplemental: &mut Vec<String>,
    closed_prefixes: &mut Vec<String>,
) {
    let candidates = stream_guardrail_scan_text(continuation_tails, continuations, supplemental);
    if !candidates.is_empty() {
        sealed_epochs.push(candidates);
    }
    reset_stream_guardrail_epoch(
        continuations,
        continuation_tails,
        supplemental,
        closed_prefixes,
    );
}

fn stream_guardrail_scan_text(
    continuation_tails: &[StreamContinuation],
    continuations: &[StreamContinuation],
    supplemental: &[String],
) -> Vec<String> {
    let mut text = Vec::new();
    let mut scanned = std::collections::HashSet::new();
    for continuation in continuations {
        let tail = continuation_tails
            .iter()
            .find(|candidate| candidate.key == continuation.key)
            .map(|candidate| candidate.text.as_str())
            .unwrap_or_default();
        let mut candidate = format!("{tail}{}", continuation.text);
        if continuation.carries_arguments() {
            candidate = aisix_gateway::tool_calls::arguments_scan_text(&candidate).into_owned();
        }
        if !candidate.is_empty() && scanned.insert(candidate.clone()) {
            text.push(candidate);
        }
    }
    for value in supplemental {
        if !value.is_empty() && scanned.insert(value.clone()) {
            text.push(value.clone());
        }
    }
    text
}

/// One frame's generated content, split by [`crate::held_content::Parts`]
/// into what the output guardrails scan and what only counts toward the
/// hold-back cap, plus any usage it reports. The scan and the cap read the
/// same extraction, so they cannot disagree about a frame (#513).
///
/// On a detected envelope the typed endpoint's own reader takes each event
/// ([`StreamRecord`]). On an OPAQUE (`Raw`) stream an explicit `usage`
/// object is read only on a DashScope native stream ([`Metering`]), plus a
/// flat token object on a
/// frame the server labelled a usage report (`event: token_usage`): an
/// opaque stream has no envelope to authenticate a payload against, so the
/// server's own label is the evidence — a payload that merely happens to
/// carry token-shaped fields must never mint billed tokens. Frames
/// accumulate field-wise ([`PassthroughUsage::merge`]) at the call site.
#[cfg(test)]
fn frame_parts(
    protocol: PassthroughProtocol,
    metering: Metering,
    frame: &[u8],
) -> (crate::held_content::Parts, Option<PassthroughUsage>) {
    let mut record = StreamRecord::new(metering, "", &Bytes::new());
    let event = frame_event(protocol, metering, frame);
    let (parts, usage, _) = read_frame(protocol, metering, frame, event.as_ref(), record.as_mut());
    let recorded = record.and_then(|r| {
        r.reader
            .reported()
            .then(|| PassthroughUsage::from_stats(&r.reader.settle(true, false).usage))
    });
    (parts, usage.or(recorded))
}

/// The JSON event a frame carries, parsed once for everything that reads the
/// frame by field. An opaque stream's frame is parsed only for its usage.
fn frame_event(
    protocol: PassthroughProtocol,
    metering: Metering,
    frame: &[u8],
) -> Option<serde_json::Value> {
    let wanted = protocol != PassthroughProtocol::Raw
        || metering == Metering::DashscopeNative
        || metering == Metering::Speech
        || is_usage_labelled_frame(frame);
    let payload = wanted.then(|| crate::redact::frame_payload(frame))??;
    serde_json::from_str(payload.trim()).ok()
}

/// The frame's guardrail and hold-back content, and the usage no typed
/// reader takes: an opaque stream's, and as the third value, on a DETECTED
/// protocol, the flat token object of a frame the server labelled a usage
/// report: what the stream is metered with only if the typed reader found no
/// usage on any of its frames, never added to usage it did find
/// ([`RouteTelemetry::labelled_usage`]).
fn read_frame(
    protocol: PassthroughProtocol,
    metering: Metering,
    frame: &[u8],
    // The frame's [`frame_event`].
    event: Option<&serde_json::Value>,
    mut record: Option<&mut StreamRecord>,
) -> (
    crate::held_content::Parts,
    Option<PassthroughUsage>,
    Option<PassthroughUsage>,
) {
    let mut labelled = None;
    let usage_labelled =
        matches!(protocol, PassthroughProtocol::Raw) && is_usage_labelled_frame(frame);
    let mut parts = crate::held_content::Parts::default();
    let mut usage: Option<PassthroughUsage> = None;
    let mut merge = |found: PassthroughUsage| {
        merge_usage(&mut usage, found);
    };
    // This typed extraction reads and parses one complete payload per frame: a payload spread over several
    // `data:` lines is one document joined with `\n`, so parsing each line
    // independently produced N unparseable fragments — no usage read, and
    // on a `Raw` stream the JSON source text pushed into the guardrail
    // scan instead of the values (#1100). `frame_payload` also strips the
    // per-line `\r` a CRLF-framed upstream leaves behind, and returns
    // `None` for a comment-only frame (`: OPENROUTER PROCESSING`).
    'payload: {
        let Some(payload) = crate::redact::frame_payload(frame) else {
            break 'payload;
        };
        let payload = payload.trim();
        if payload.is_empty() || payload == "[DONE]" {
            if let Some(record) = record.filter(|_| !payload.is_empty()) {
                record.ended = true;
            }
            break 'payload;
        }
        if matches!(protocol, PassthroughProtocol::Raw) {
            // Raw payloads have no typed content envelope to extract.
            // Scan them with the iterative value walker before touching
            // serde_json::Value: its default recursion limit would otherwise
            // turn a valid deeply nested escaped string into raw source text
            // and let it bypass an output guardrail.
            if let Some(v) = event {
                if metering == Metering::Speech {
                    if let Some(record) = record.as_deref_mut() {
                        record.observe(v);
                    }
                }
                // A DashScope native stream reports cumulative usage on its
                // frames; any other opaque stream only on a frame the server
                // labelled a usage report.
                let report = if metering == Metering::DashscopeNative {
                    v.get("usage").and_then(|u| dashscope_native_usage(u, true))
                } else if metering == Metering::Speech {
                    crate::audio::speech_done_usage(v)
                        .as_ref()
                        .map(PassthroughUsage::from_stats)
                } else if usage_labelled {
                    agent_token_usage(v)
                } else {
                    None
                };
                if let Some(u) = report {
                    merge(u);
                }
            }
            parts = crate::held_content::Parts {
                scan: decoded_json_string_values(payload.as_bytes())
                    .unwrap_or_else(|| payload.to_string()),
                reasoning: 0,
            };
            break 'payload;
        }
        let Some(v) = event else {
            // Unparseable joined payload — a non-conformant upstream that
            // put two independent JSON documents on two `data:` lines, say.
            // The frame is still FORWARDED, so scanning nothing here is a
            // way past an output block rule. Fall back to the raw payload
            // text on every protocol, not just `Raw`: over-scanning can only
            // produce a false positive, while under-scanning a frame the
            // client receives is the bypass. (Per-line parsing used to catch
            // the two-document case incidentally; this covers it and every
            // other shape that does not parse.)
            if let Some(record) = record {
                record.saw_payload = true;
            }
            parts.scan.push_str(
                &decoded_json_string_values(payload.as_bytes())
                    .unwrap_or_else(|| payload.to_string()),
            );
            break 'payload;
        };
        if let Some(record) = record {
            record.observe(v);
        }
        if is_usage_labelled_frame(frame) {
            labelled = agent_token_usage(v);
        }
        parts = match protocol {
            PassthroughProtocol::Raw => unreachable!("handled before typed frame parsing"),
            // The chat envelope also carries Anthropic Messages streams; the
            // two event shapes are disjoint, so reading both is exact.
            PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages => {
                let mut p = crate::held_content::chat_chunk_parts(v);
                let a = crate::held_content::anthropic_event_parts(v);
                p.scan.push_str(&a.scan);
                p.reasoning += a.reasoning;
                p
            }
            PassthroughProtocol::OpenaiCompletions => {
                crate::held_content::completions_chunk_parts(v)
            }
            PassthroughProtocol::OpenaiResponses => crate::held_content::responses_event_parts(v),
        };
    }
    (parts, usage, labelled)
}

/// The text persisted for a streamed response. Raw passthrough capture keeps
/// the provider's JSON source representation even though the guardrail scans
/// decoded string values from that same frame.
fn frame_capture_text(protocol: PassthroughProtocol, frame: &[u8], scan: &str) -> String {
    let payload = crate::redact::frame_payload(frame)
        .filter(|payload| !matches!(payload.trim(), "" | "[DONE]"));
    let Some(payload) = payload else {
        return scan.to_string();
    };
    let payload = payload.trim();
    let omitted = aisix_obs::sink::omit_base64_media_in_json(payload);
    if matches!(protocol, PassthroughProtocol::Raw) {
        return omitted.into_owned();
    }
    // A frame cut partway through a payload has no answer to extract: what the
    // scan holds for it is the frame's own text, base64 included.
    let cut = matches!(omitted, std::borrow::Cow::Owned(_))
        && serde_json::from_str::<serde::de::IgnoredAny>(payload).is_err();
    if cut {
        return omitted.into_owned();
    }
    scan.to_string()
}

/// Whether a stream speaks the protocol its request was detected as. The
/// output guardrails read nothing of one that speaks another.
#[derive(Default)]
struct StreamReading {
    own: bool,
    foreign: bool,
}

impl StreamReading {
    fn event(
        &mut self,
        protocol: PassthroughProtocol,
        frame: &[u8],
        event: Option<&serde_json::Value>,
    ) {
        let Some(event) = event.filter(|_| !self.own) else {
            return;
        };
        // Any protocol can end on an error, which tells nothing about what
        // came before it.
        if frame_in_band_error(protocol, event).is_some()
            || event["type"] == "error"
            || aisix_gateway::in_band_error_reported(&event["error"])
        {
            return;
        }
        // Where a choice has its answer tells a chat chunk from a completion
        // one and from a whole answer sent as an event. A frame whose choices
        // have none, such as one that only reports usage, tells nothing.
        let choices = event["choices"].as_array();
        let carries = |member| choices.is_some_and(|c| c.iter().any(|c| c.get(member).is_some()));
        if choices.is_some()
            && protocol != PassthroughProtocol::OpenaiResponses
            && !["delta", "text", "message"].into_iter().any(carries)
        {
            return;
        }
        let own = match protocol {
            PassthroughProtocol::Raw => true,
            PassthroughProtocol::OpenaiChat | PassthroughProtocol::AnthropicMessages => {
                carries("delta") || anthropic_stream_frame(event) == Some(true)
            }
            PassthroughProtocol::OpenaiCompletions => carries("text"),
            PassthroughProtocol::OpenaiResponses => event["type"]
                .as_str()
                .is_some_and(|kind| kind.starts_with("response.")),
        } || crate::redact::frame_payload(frame)
            .is_some_and(|payload| image_event_has_no_text(payload.trim().as_bytes()));
        self.own = own;
        self.foreign |= !own;
    }

    /// Text a guardrail is given was read, whatever frame it came in.
    fn text(&mut self, text: &StreamGuardrailText) {
        self.own |= text.continuations.iter().any(|c| !c.text.is_empty())
            || text.supplemental.iter().any(|value| !value.is_empty());
    }

    fn is_foreign(&self) -> bool {
        self.foreign && !self.own
    }
}

/// The SSE error frames appended when an output guardrail blocks mid-relay, in
/// the protocol of the stream they end: what the typed endpoint of that
/// protocol emits for the same refusal.
struct RefusalFrames {
    protocol: PassthroughProtocol,
    /// The chat envelope also carries Anthropic Messages streams; the first
    /// frame that says which one decides.
    anthropic: Option<bool>,
    /// The JSON text of a Responses stream's opening Response object, and the
    /// `sequence_number` after the last one read.
    response: Option<String>,
    next_seq: u64,
}

impl RefusalFrames {
    fn new(protocol: PassthroughProtocol) -> Self {
        Self {
            protocol,
            anthropic: None,
            response: None,
            next_seq: 0,
        }
    }

    fn observe(&mut self, event: &serde_json::Value) {
        if self.anthropic.is_none() && is_messages_family(self.protocol) {
            self.anthropic = anthropic_stream_frame(event);
        }
        if self.protocol == PassthroughProtocol::OpenaiResponses {
            if let Some(seq) = event.get("sequence_number").and_then(|seq| seq.as_u64()) {
                self.next_seq = self.next_seq.max(seq.saturating_add(1));
            }
            if event.get("type").and_then(|t| t.as_str()) == Some("response.created") {
                self.response = event.get("response").map(ToString::to_string);
            }
        }
    }

    fn render(&self, guardrail_name: Option<&str>, unavailable: Option<&str>) -> Bytes {
        if self.protocol == PassthroughProtocol::OpenaiResponses {
            return crate::responses::refusal_frames(
                self.response.as_deref(),
                self.next_seq,
                guardrail_name,
                unavailable,
            );
        }
        let requested = self.protocol == PassthroughProtocol::AnthropicMessages;
        if self.anthropic.unwrap_or(requested) {
            return Bytes::from(crate::messages::guardrail_block_frame(
                guardrail_name,
                unavailable,
            ));
        }
        let frame = format!(
            "event: error\ndata: {}\n\n",
            crate::error::guardrail_block_frame_payload(guardrail_name, unavailable)
        );
        crate::error::note_client_error_frame(&frame);
        Bytes::from(frame)
    }
}

/// Whether a relayed chat-envelope frame is an Anthropic Messages event
/// (`Some(true)`) or an OpenAI chat chunk (`Some(false)`). The two event
/// shapes are disjoint; a frame that is neither (a comment, `[DONE]`, an
/// in-band error) decides nothing.
fn anthropic_stream_frame(v: &serde_json::Value) -> Option<bool> {
    if v.get("choices").is_some() {
        return Some(false);
    }
    match v.get("type").and_then(serde_json::Value::as_str) {
        Some(
            "message_start"
            | "message_delta"
            | "message_stop"
            | "content_block_start"
            | "content_block_delta"
            | "content_block_stop"
            | "ping",
        ) => Some(true),
        _ => None,
    }
}

/// Wait until a distributed stream-concurrency renewal proves that this
/// stream's member has disappeared from Redis. A backend outage is
/// deliberately not a signal: rate limiting remains fail-open when Redis
/// cannot establish whether the lease exists.
async fn wait_for_stream_lease_loss(receiver: &mut tokio::sync::watch::Receiver<bool>) {
    loop {
        if *receiver.borrow_and_update() {
            return;
        }
        if receiver.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

/// The error that breaks a relayed body off where the upstream did, so the
/// client does not take a cut answer for a complete one. The frames released
/// before it are written out first: the connection drops what it still buffers
/// when the body fails.
pub(crate) async fn abort_relay(err: axum::BoxError) -> axum::BoxError {
    tokio::task::yield_now().await;
    err
}

/// Relay an opaque upstream SSE representation without parsing or mutating
/// its frames. This covers non-success error contracts and successful replies
/// in a content coding. The telemetry guard still fires from `Drop` when the
/// client disconnects mid-relay.
#[allow(clippy::too_many_arguments)]
fn stream_opaque_response(
    upstream_resp: reqwest::Response,
    resp_headers: HeaderMap,
    status: reqwest::StatusCode,
    mut telemetry: RouteTelemetry,
    request_id: &str,
    stream_hold: aisix_ratelimit::StreamConcurrencyGuard,
    stream_read_timeout: Option<Duration>,
) -> Response {
    use futures::StreamExt;

    let route_name = telemetry.route_name.clone();
    let mut lease_loss = stream_hold.lease_loss_receiver();
    // The server stops polling a sized body once that many bytes are written,
    // so the relay never sees its own end: reaching the length is the end.
    let expected_len = upstream_resp.content_length();
    telemetry.reached_end = expected_len == Some(0);
    let stream = async_stream::stream! {
        let _stream_hold = stream_hold;
        let mut relayed = 0;
        let mut aborted: Option<axum::BoxError> = None;
        let read_timeout = crate::stream_timeout::ReadTimeoutSignal::default();
        let mut upstream = Box::pin(crate::stream_timeout::with_read_timeout_bytes(
            aisix_gateway::upstream_body_stream(upstream_resp),
            stream_read_timeout,
            read_timeout.clone(),
        ));
        loop {
            let chunk = tokio::select! {
                biased;
                _ = wait_for_stream_lease_loss(&mut lease_loss) => {
                    telemetry.record_rate_limit_lease_lost();
                    telemetry.finish().await;
                    return;
                }
                chunk = upstream.next() => chunk,
            };
            let Some(chunk) = chunk else {
                break;
            };
            match chunk {
                Ok(chunk) => {
                    if telemetry.upstream_ttft_ms == 0 {
                        telemetry.upstream_ttft_ms = crate::attempt::measured_ms(telemetry.attempt_started.elapsed());
                        crate::attribution::note_upstream_first_frame();
                    }
                    telemetry.mark_first_delivery();
                    if !status.is_success() {
                        telemetry.keep_error_detail(&chunk);
                    }
                    relayed += chunk.len() as u64;
                    telemetry.reached_end = expected_len.is_some_and(|len| relayed >= len);
                    yield Ok::<_, axum::BoxError>(chunk);
                }
                Err(err) => {
                    let bridge = if status.is_success() {
                        crate::dispatch::reqwest_error_to_bridge(&err, telemetry.started)
                    } else {
                        aisix_gateway::BridgeError::upstream_body_unread(status.as_u16(), &err)
                    };
                    telemetry.record_failure(&bridge);
                    tracing::warn!(
                        route = %route_name,
                        error = %telemetry.error_message,
                        "passthrough-route opaque SSE relay failed mid-stream",
                    );
                    aborted = Some(err.into());
                    break;
                }
            }
        }
        if let Some(err) = read_timeout.fired() {
            telemetry.record_failure(&err);
            tracing::warn!(
                route = %route_name,
                error = %telemetry.error_message,
                "passthrough-route opaque SSE relay timed out mid-stream",
            );
            aborted = Some(err.into());
        }
        telemetry.finish().await;
        if let Some(err) = aborted {
            yield Err(abort_relay(err).await);
        }
    };

    let mut response = Response::builder()
        .status(status)
        .body(Body::from_stream(crate::request_id::in_request_span(
            stream,
        )))
        .unwrap();
    copy_safe_headers(&resp_headers, response.headers_mut());
    if let Ok(hv) = HeaderValue::from_str(request_id) {
        response
            .headers_mut()
            .insert(header::HeaderName::from_static("x-aisix-request-id"), hv);
    }
    response
}

/// Build a successful streamed relay response: upstream SSE frames are
/// forwarded incrementally, tee'd through the chain's [`StreamOutputPolicy`]
/// (window / full-buffer hold-back, end-of-stream check otherwise), while
/// usage and capture accumulate for the end-of-stream telemetry emit. The
/// telemetry guard also fires from `Drop` when the client disconnects
/// mid-relay.
#[allow(clippy::too_many_arguments)]
fn stream_response(
    protocol: PassthroughProtocol,
    chain: aisix_guardrails::GuardrailChain,
    upstream_resp: reqwest::Response,
    resp_headers: HeaderMap,
    status: reqwest::StatusCode,
    mut telemetry: RouteTelemetry,
    request_id: &str,
    stream_hold: aisix_ratelimit::StreamConcurrencyGuard,
    stream_read_timeout: Option<Duration>,
) -> Response {
    use aisix_guardrails::{Guardrail as _, GuardrailVerdict, StreamOutputPolicy};
    use futures::StreamExt;

    let output_guardrail_active = aisix_guardrails::Guardrail::runs_on_output(&chain);
    let policy = if !output_guardrail_active {
        StreamOutputPolicy::EndOfStreamCheck
    } else {
        chain.stream_output_policy()
    };
    // A window policy scans each member on its own window and releases the
    // held frames, whole, once every member that can refuse their text has
    // scanned it; released frames go out unmodified.
    let mut window = {
        let window_chain: Arc<dyn aisix_guardrails::Guardrail> = Arc::new(chain.clone());
        crate::stream_window::WindowHold::<String>::new(&window_chain, &policy)
            .map(crate::stream_window::WindowHold::unmaskable)
    };
    let route_name = telemetry.route_name.clone();
    let capture_cap = telemetry.content_cap;
    let capture_chain = capture_cap.map(|_| chain.without_audit());
    let splitter_cap = policy
        .hold_cap()
        .map(|(cap, _)| cap.saturating_mul(crate::held_content::RAW_HOLD_FACTOR))
        .unwrap_or(aisix_gateway::sse::MAX_SSE_FRAME_BYTES);
    // With nothing to hold back, the upstream's bytes go out as they arrive
    // and the frames are only read.
    let live = !policy.holds_back();
    // Whether the client was last sent part of an event.
    let mid_event = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let heartbeat_mid_event = Arc::clone(&mid_event);
    let mut lease_loss = stream_hold.lease_loss_receiver();

    let stream = async_stream::stream! {
        // The rate limiter's reservation becomes an owned hold at the handoff
        // from handler to body. It drops only when this body completes or the
        // client cancels it, rather than when the response headers are built.
        let _stream_hold = stream_hold;
        let read_timeout = crate::stream_timeout::ReadTimeoutSignal::default();
        let mut upstream = Box::pin(crate::stream_timeout::with_read_timeout_bytes(
            aisix_gateway::upstream_body_stream(upstream_resp),
            stream_read_timeout,
            read_timeout.clone(),
        ));
        let mut splitter = SseFrameSplitter::with_max_frame_bytes(splitter_cap);
        // Held-back frames (Window / BufferFull) not yet released, each with
        // what it adds to the content capture once it is sent.
        let mut pending: Vec<(Bytes, FrameCapture)> = Vec::new();
        // Under a window, per held frame: the text it carries per channel
        // and the content it holds.
        let mut pending_spans: Vec<WindowFrame> = Vec::new();
        // The supplementary values given to the window.
        let mut window_supplemental = std::collections::HashSet::new();
        // Under a window, the tool-call arguments streamed so far, read by
        // value and scanned whole with every window (as the typed relays
        // do), never a window channel; bounded by the hold cap.
        let mut window_args = WindowArguments {
            text: crate::sse_window::ScanText::default(),
            received: 0,
            uncounted: std::collections::HashSet::new(),
            cap: window.as_ref().and(policy.hold_cap()).map(|(cap, _)| cap),
            overflowed: false,
            in_held: 0,
            in_held_raw: 0,
        };
        let mut pending_held = crate::held_content::HeldBytes::default();
        // What Window and BufferFull hold (#513): content, which `max_buffer_bytes`
        // caps (the SSE framing is not counted), and the raw frame bytes it
        // bounds too.
        let mut held_content = crate::held_content::HeldBuffer::default();
        // Responses repeats a logical carrier in delta, done, part, item,
        // and terminal events. Keep a bounded identity ledger for the whole
        // response so those representations do not consume the content cap
        // repeatedly, including across Window releases.
        let mut responses_held_content = crate::held_content::ResponsesHeldContent::default();
        // Each source-identified semantic delta stays contiguous across
        // frames. Supplementary values remain individual scan candidates so
        // unrelated fields cannot form one guardrail input.
        let mut continuation_bufs: Vec<StreamContinuation> = Vec::new();
        let mut supplemental_buf: Vec<String> = Vec::new();
        // Overlap carried between Window scans, one per source channel.
        let mut continuation_tails: Vec<StreamContinuation> = Vec::new();
        // Item-done frames close a Responses carrier, but its buffered text
        // remains until a successful scan has covered it.
        let mut closed_continuation_prefixes: Vec<String> = Vec::new();
        // Each unevaluable live frame seals the previous source epoch. Those
        // epochs still need their own terminal scan, but must not concatenate
        // with text that follows the unkeyable frame.
        let mut sealed_guardrail_epochs: Vec<Vec<String>> = Vec::new();
        let mut unscanned_recorded = false;
        // Degrades a hold-back policy to live forwarding after a fail-open cap hit.
        let mut fail_opened = false;
        let mut blocked = false;
        // What the upstream's stream broke off on, before its end.
        let mut broken: Option<(aisix_gateway::BridgeError, axum::BoxError)> = None;
        let mut refusal = RefusalFrames::new(protocol);
        let mut reading = StreamReading::default();

        'outer: loop {
            let chunk = match tokio::select! {
                biased;
                _ = wait_for_stream_lease_loss(&mut lease_loss) => {
                    telemetry.record_rate_limit_lease_lost();
                    capture_held(&mut telemetry, held_captures(&pending), capture_chain.as_ref());
                    telemetry.finish().await;
                    return;
                }
                chunk = upstream.next() => chunk,
            } {
                Some(Ok(c)) => c,
                Some(Err(err)) => {
                    let bridge = crate::dispatch::reqwest_error_to_bridge(&err, telemetry.started);
                    broken = Some((bridge, err.into()));
                    break;
                }
                None => break,
            };
            // TTFT on the first upstream chunk of any type — the same
            // convention the typed streaming endpoints stamp.
            if telemetry.upstream_ttft_ms == 0 {
                telemetry.upstream_ttft_ms = crate::attempt::measured_ms(telemetry.attempt_started.elapsed());
                crate::attribution::note_upstream_first_frame();
            }
            let mut cut_event = false;
            for frame in splitter.push(&chunk) {
                // Both completed and splitter-overflowed frames take the
                // same raw-cap preflight below.
                cut_event = frame.overflowed;
                let frame = frame.bytes;
                if !fail_opened {
                    if let Some((max_buffer_bytes, on_exceeded_fail_open)) = policy.hold_cap() {
                        // Apply the raw-byte bound before parsing every frame.
                        // The splitter marks an unterminated frame as overflowed,
                        // but a complete frame can be oversized as well.
                        if held_content.would_exceed_after(0, frame.len(), window_args.raw_exempt(), max_buffer_bytes) {
                            if on_exceeded_fail_open {
                                fail_opened = true;
                                crate::guardrail_stream::release_output_buffer_unscanned(&chain);
                                for (pending_frame, captured) in pending.drain(..) {
                                    telemetry.capture_sent(&captured);
                                    telemetry.mark_first_delivery();
                                    yield Ok(pending_frame);
                                }
                                pending_held.clear();
                                held_content = crate::held_content::HeldBuffer::default();
                            } else {
                            tracing::warn!(
                                guardrail_name = crate::guardrail_stream::output_buffer_owner(&chain),
                                route = %route_name,
                                "passthrough-route stream exceeded the guardrail buffer cap (fail-closed)",
                            );
                            blocked = true;
                            telemetry.record_refusal(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED));
                            chain.record_output_buffer_exceeded();
                            pending.clear();
                            pending_held.clear();
                            yield Ok(refusal.render(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED)));
                            break 'outer;
                            }
                        }
                    }
                }
                let event = frame_event(protocol, telemetry.metering, &frame);
                if let Some(event) = &event {
                    refusal.observe(event);
                }
                if let Some(err) = event.as_ref().and_then(|event| frame_in_band_error(protocol, event)) {
                    telemetry.record_failure(&err);
                }
                let (parts, usage, labelled) =
                    read_frame(protocol, telemetry.metering, &frame, event.as_ref(), telemetry.record.as_mut());
                if telemetry.record.as_ref().is_some_and(|r| r.ended) {
                    telemetry.count_ahead(true).await;
                }
                if let Some(u) = labelled {
                    merge_usage(&mut telemetry.labelled_usage, u);
                }
                let held = if matches!(protocol, PassthroughProtocol::OpenaiResponses)
                    && policy.hold_cap().is_some()
                    && !fail_opened
                {
                    event
                        .as_ref()
                        .and_then(|event| responses_held_content.observe_event(event))
                        .unwrap_or_else(|| parts.held())
                } else {
                    parts.held()
                };
                if output_guardrail_active {
                    reading.event(protocol, &frame, event.as_ref());
                }
                drop(event);
                let delta = parts.scan;
                if let Some(u) = usage {
                    merge_usage(&mut telemetry.usage, u);
                }
                // Captured once it is sent, so a refusal never exports text
                // the client did not receive.
                let captured = frame_capture(capture_cap, protocol, &frame, &delta);
                // A visible delta that already exceeds the configured hold
                // cap is not an unscannable carrier: the established
                // streaming contract reports `output_buffer_exceeded` before
                // reading its source.
                if !fail_opened {
                    if let Some((max_buffer_bytes, on_exceeded_fail_open)) = policy.hold_cap() {
                        if held_content.would_exceed_after(held, frame.len(), window_args.raw_exempt(), max_buffer_bytes) {
                            if on_exceeded_fail_open {
                                fail_opened = true;
                                crate::guardrail_stream::release_output_buffer_unscanned(&chain);
                                for (pending_frame, captured) in pending.drain(..) {
                                    telemetry.capture_sent(&captured);
                                    telemetry.mark_first_delivery();
                                    yield Ok(pending_frame);
                                }
                                pending_held.clear();
                                held_content = crate::held_content::HeldBuffer::default();
                            } else {
                            tracing::warn!(
                                guardrail_name = crate::guardrail_stream::output_buffer_owner(&chain),
                                route = %route_name,
                                "passthrough-route stream exceeded the guardrail buffer cap (fail-closed)",
                            );
                            blocked = true;
                            telemetry.record_refusal(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED));
                            chain.record_output_buffer_exceeded();
                            pending.clear();
                            pending_held.clear();
                            yield Ok(refusal.render(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED)));
                            break 'outer;
                            }
                        }
                    }
                }
                let guardrail_text = (output_guardrail_active && !fail_opened)
                    .then(|| stream_guardrail_text(protocol, &frame, delta.clone()));
                if let Some(text) = &guardrail_text {
                    reading.text(text);
                }
                let unevaluable_output = guardrail_text.as_ref().is_some_and(|text| {
                    text.unevaluable
                        || stream_continuation_identity_conflicts(&continuation_bufs, text)
                });
                if unevaluable_output {
                    let supplemental_unevaluable = guardrail_text
                        .as_ref()
                        .is_some_and(|text| text.supplemental_unevaluable);
                    // A live stream has a chain that only observes: it is
                    // never cut. A held one is refused unless every member
                    // that reads it is fail-open, and then what is held
                    // around this frame still goes out only once scanned.
                    let must_refuse = !live
                        && (supplemental_unevaluable
                            || aisix_guardrails::Guardrail::refuses_unevaluable_output(&chain));
                    if must_refuse {
                        tracing::warn!(
                            guardrail_hook = "output",
                            route = %route_name,
                            "cannot preserve passthrough stream source continuity for guardrails; blocking",
                        );
                        pending.clear();
                        pending_held.clear();
                        blocked = true;
                        telemetry.record_refusal(None, Some(crate::error::TAG_UNSCANNABLE_BODY));
                        yield Ok(refusal.render(None,
                            Some(crate::error::TAG_UNSCANNABLE_BODY),
                        ));
                        break 'outer;
                    }
                    if !std::mem::replace(&mut unscanned_recorded, true) {
                        chain.record_bypass(crate::error::TAG_UNSCANNABLE_BODY);
                    }
                    seal_stream_guardrail_epoch(
                        &mut sealed_guardrail_epochs,
                        &mut continuation_bufs,
                        &mut continuation_tails,
                        &mut supplemental_buf,
                        &mut closed_continuation_prefixes,
                    );
                }
                let frame = Bytes::from(frame);
                match &policy {
                    _ if fail_opened => {
                        telemetry.note_last_frame(0);
                        telemetry.capture_sent(&captured);
                        telemetry.mark_first_delivery();
                        yield Ok::<_, axum::BoxError>(frame);
                    }
                    StreamOutputPolicy::EndOfStreamCheck => {
                        if let Some(text) = guardrail_text.as_ref().filter(|_| !unevaluable_output) {
                            append_stream_guardrail_text(
                                &mut continuation_bufs,
                                &mut continuation_tails,
                                &mut supplemental_buf,
                                &mut closed_continuation_prefixes,
                                text,
                            );
                        }
                        // The chunk it came in goes out below.
                        telemetry.note_last_frame(0);
                        telemetry.capture_sent(&captured);
                    }
                    StreamOutputPolicy::Window {
                        max_buffer_bytes,
                        on_exceeded_fail_open,
                        ..
                    } => {
                        let mut spans = Vec::new();
                        let mut frame_args = 0;
                        if let Some(text) = guardrail_text.as_ref().filter(|_| !unevaluable_output) {
                            append_stream_guardrail_text(
                                &mut continuation_bufs,
                                &mut continuation_tails,
                                &mut supplemental_buf,
                                &mut closed_continuation_prefixes,
                                text,
                            );
                            if let Some(w) = window.as_mut() {
                                let received = window_args.received;
                                spans = push_window_text(w, text, &mut window_supplemental, &mut window_args);
                                frame_args = (window_args.received - received).min(held);
                            }
                        }
                        // A frame with no text goes out at once when nothing
                        // is held ahead of it.
                        if spans.is_empty() && pending.is_empty() {
                            telemetry.note_last_frame(0);
                            telemetry.capture_sent(&captured);
                            telemetry.mark_first_delivery();
                            yield Ok(frame);
                            continue;
                        }
                        held_content.hold(held, frame.len());
                        pending_held.add(frame.len());
                        pending_spans.push(WindowFrame { spans, held, raw: frame.len(), args: frame_args });
                        window_args.in_held += frame_args;
                        if frame_args > 0 {
                            window_args.in_held_raw += frame.len();
                        }
                        pending.push((frame, captured));
                        // The arguments, kept to the end of the response for
                        // every window to read, count against the same cap.
                        if window_args.exceeds(&held_content, *max_buffer_bytes) {
                            if *on_exceeded_fail_open {
                                fail_opened = true;
                                crate::guardrail_stream::release_output_buffer_unscanned(&chain);
                                let mut released = pending.drain(..);
                                while let Some((f, captured)) = released.next() {
                                    telemetry.note_last_frame(released.len());
                                    telemetry.capture_sent(&captured);
                                    telemetry.mark_first_delivery();
                                    yield Ok(f);
                                }
                                drop(released);
                                pending_spans.clear();
                                pending_held.clear();
                                held_content = crate::held_content::HeldBuffer::default();
                                window_args.in_held = 0;
                                window_args.in_held_raw = 0;
                            } else {
                                tracing::warn!(
                                    guardrail_name = crate::guardrail_stream::output_buffer_owner(&chain),
                                    route = %route_name,
                                    "passthrough-route stream exceeded the guardrail buffer cap (fail-closed)",
                                );
                                blocked = true;
                                telemetry.record_refusal(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED));
                                chain.record_output_buffer_exceeded();
                                pending.clear();
                                pending_held.clear();
                                yield Ok(refusal.render(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED)));
                                break 'outer;
                            }
                        } else if let Some(w) = window.as_mut().filter(|w| w.due()) {
                            w.end(|key| {
                                key.starts_with(WINDOW_SUPPLEMENTAL)
                                    || closed_continuation_prefixes
                                        .iter()
                                        .any(|prefix| key.starts_with(prefix))
                            });
                            let (args_text, args_covered) = window_args.window_scan();
                            let scanned = w
                                .scan_due(&args_text, args_covered, route_synth(&route_name))
                                .await;
                            if let Some((verdict, hits)) = scanned {
                                telemetry.monitor_hits.extend(hits);
                                if let GuardrailVerdict::Block {
                                    reason,
                                    guardrail_name,
                                    unavailable,
                                } = verdict
                                {
                                    tracing::warn!(
                                        guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                                        guardrail_hook = "output",
                                        route = %route_name,
                                        reason = %reason,
                                        "guardrail blocked passthrough-route stream (window)",
                                    );
                                    blocked = true;
                                    telemetry.record_refusal(guardrail_name.as_deref(), unavailable.as_deref());
                                    yield Ok(refusal.render(guardrail_name.as_deref(), unavailable.as_deref()));
                                    break 'outer;
                                }
                                let args_vouched = w.vouches_for_extra(window_args.received);
                                let whole = release_window_frames(w, &pending_spans, args_vouched);
                                let kept = pending.len() - whole;
                                for (i, (f, captured)) in pending.drain(..whole).enumerate() {
                                    telemetry.note_last_frame(kept + whole - 1 - i);
                                    telemetry.capture_sent(&captured);
                                    telemetry.mark_first_delivery();
                                    yield Ok(f);
                                }
                                pending_spans.drain(..whole);
                                held_content = crate::held_content::HeldBuffer::default();
                                for f in &pending_spans {
                                    held_content.hold(f.held, f.raw);
                                }
                                window_args.in_held = pending_spans.iter().map(|f| f.args).sum();
                                window_args.in_held_raw =
                                    pending_spans.iter().filter(|f| f.args > 0).map(|f| f.raw).sum();
                                pending_held.set(pending_spans.iter().map(|f| f.raw).sum());
                                // The window holds what it still needs; the
                                // carriers only track continuity from here.
                                for continuation in &mut continuation_bufs {
                                    continuation.text.clear();
                                }
                                supplemental_buf.clear();
                                w.retire(|key| {
                                    key.starts_with(WINDOW_SUPPLEMENTAL)
                                        || closed_continuation_prefixes
                                            .iter()
                                            .any(|prefix| key.starts_with(prefix))
                                });
                                retire_scanned_stream_continuations(
                                    &mut continuation_bufs,
                                    &mut continuation_tails,
                                    &mut closed_continuation_prefixes,
                                    |prefix| w.holds(|key| key.starts_with(prefix)),
                                );
                            }
                        }
                    }
                    StreamOutputPolicy::BufferFull { max_buffer_bytes, on_exceeded_fail_open } => {
                        if let Some(text) = guardrail_text.as_ref().filter(|_| !unevaluable_output) {
                            append_stream_guardrail_text(
                                &mut continuation_bufs,
                                &mut continuation_tails,
                                &mut supplemental_buf,
                                &mut closed_continuation_prefixes,
                                text,
                            );
                        }
                        held_content.hold(held, frame.len());
                        pending_held.add(frame.len());
                        pending.push((frame, captured));
                        if held_content.exceeds(*max_buffer_bytes) {
                            if *on_exceeded_fail_open {
                                fail_opened = true;
                                crate::guardrail_stream::release_output_buffer_unscanned(&chain);
                                let mut released = pending.drain(..);
                                while let Some((f, captured)) = released.next() {
                                    telemetry.note_last_frame(released.len());
                                    telemetry.capture_sent(&captured);
                                    telemetry.mark_first_delivery();
                                    yield Ok(f);
                                }
                                drop(released);
                                pending_held.clear();
                                held_content = crate::held_content::HeldBuffer::default();
                            } else {
                                tracing::warn!(
                                    guardrail_name = crate::guardrail_stream::output_buffer_owner(&chain),
                                    route = %route_name,
                                    "passthrough-route stream exceeded the guardrail buffer cap (fail-closed)",
                                );
                                blocked = true;
                                telemetry.record_refusal(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED));
                                chain.record_output_buffer_exceeded();
                                yield Ok(refusal.render(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED)));
                                break 'outer;
                            }
                        }
                    }
                }
            }
            if live {
                mid_event.store(
                    cut_event || !splitter.at_frame_boundary(),
                    std::sync::atomic::Ordering::Relaxed,
                );
                telemetry.mark_first_delivery();
                yield Ok(chunk);
            }
        }

        if let Some(err) = read_timeout.fired() {
            let cause = err.to_string().into();
            broken = Some((err, cause));
        }
        let mut rest = splitter.take_rest();
        let mut aborted = None;
        if let Some((err, cause)) = broken.filter(|_| !blocked) {
            let complete = telemetry.record.as_ref().is_some_and(StreamRecord::complete);
            // An event the upstream never finished is neither scanned nor
            // sent on: a client discards it too. It can still name its usage.
            if !live {
                let rest = std::mem::take(&mut rest);
                let event = frame_event(protocol, telemetry.metering, &rest);
                let (_, usage, labelled) =
                    read_frame(protocol, telemetry.metering, &rest, event.as_ref(), telemetry.record.as_mut());
                if let Some(u) = labelled {
                    merge_usage(&mut telemetry.labelled_usage, u);
                }
                if let Some(u) = usage {
                    merge_usage(&mut telemetry.usage, u);
                }
            }
            if complete {
                tracing::warn!(
                    route = %route_name,
                    error = %err,
                    "passthrough-route upstream stream failed after its complete answer",
                );
            } else {
                // The response head is already on the wire, so there is no
                // status left to carry the failure: record it on the event,
                // and break the body off once what is held is released.
                telemetry.record_failure(&err);
                tracing::warn!(
                    route = %route_name,
                    error = %telemetry.error_message,
                    "passthrough-route upstream stream failed mid-relay",
                );
                aborted = Some(cause);
            }
        }

        if !blocked {
            // Trailing bytes with no frame terminator, plus the final scan
            // of whatever the policy has not cleared yet.
            if !rest.is_empty() {
                // The raw half of the hold-back cap is knowable without
                // decoding the unterminated tail. Decide it before a parser
                // can turn malformed JSON into an unrelated unscannable-body
                // refusal or capture it into telemetry.
                let tail_raw_cap_hit = match &policy {
                    StreamOutputPolicy::Window {
                        max_buffer_bytes,
                        on_exceeded_fail_open,
                        ..
                    }
                    | StreamOutputPolicy::BufferFull {
                        max_buffer_bytes,
                        on_exceeded_fail_open,
                    } if !fail_opened => held_content
                        .would_exceed_after(0, rest.len(), window_args.raw_exempt(), *max_buffer_bytes)
                        .then_some(*on_exceeded_fail_open),
                    _ => None,
                };
                match tail_raw_cap_hit {
                    Some(false) => {
                        tracing::warn!(
                            guardrail_name = crate::guardrail_stream::output_buffer_owner(&chain),
                            route = %route_name,
                            "passthrough-route stream exceeded the guardrail buffer cap (fail-closed)",
                        );
                        chain.record_output_buffer_exceeded();
                        pending.clear();
                        pending_held.clear();
                        telemetry.record_refusal(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED));
                        yield Ok(refusal.render(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED)));
                        telemetry.finish().await;
                        return;
                    }
                    Some(true) => {
                        fail_opened = true;
                        crate::guardrail_stream::release_output_buffer_unscanned(&chain);
                        for (frame, captured) in pending.drain(..) {
                            telemetry.capture_sent(&captured);
                            telemetry.mark_first_delivery();
                            yield Ok(frame);
                        }
                        pending_held.clear();
                        telemetry.mark_first_delivery();
                        yield Ok(Bytes::from(rest));
                    }
                    None => {
                let event = frame_event(protocol, telemetry.metering, &rest);
                if let Some(event) = &event {
                    refusal.observe(event);
                }
                let (parts, usage, labelled) =
                    read_frame(protocol, telemetry.metering, &rest, event.as_ref(), telemetry.record.as_mut());
                if let Some(u) = labelled {
                    merge_usage(&mut telemetry.labelled_usage, u);
                }
                let held = if matches!(protocol, PassthroughProtocol::OpenaiResponses)
                    && policy.hold_cap().is_some()
                    && !fail_opened
                {
                    event
                        .as_ref()
                        .and_then(|event| responses_held_content.observe_event(event))
                        .unwrap_or_else(|| parts.held())
                } else {
                    parts.held()
                };
                if output_guardrail_active {
                    reading.event(protocol, &rest, event.as_ref());
                }
                drop(event);
                let delta = parts.scan;
                if let Some(u) = usage {
                    merge_usage(&mut telemetry.usage, u);
                }
                let captured = frame_capture(capture_cap, protocol, &rest, &delta);

                // The raw cap was checked above before decoding. The regular
                // held-frame path below additionally applies the decoded
                // content cap to this tail.
                let tail_cap_hit = match &policy {
                    StreamOutputPolicy::Window {
                        max_buffer_bytes,
                        on_exceeded_fail_open,
                        ..
                    }
                    | StreamOutputPolicy::BufferFull {
                        max_buffer_bytes,
                        on_exceeded_fail_open,
                    } if !fail_opened => held_content
                        .would_exceed_after(held, rest.len(), window_args.raw_exempt(), *max_buffer_bytes)
                        .then_some(*on_exceeded_fail_open),
                    _ => None,
                };
                match tail_cap_hit {
                    Some(false) => {
                        tracing::warn!(
                            guardrail_name = crate::guardrail_stream::output_buffer_owner(&chain),
                            route = %route_name,
                            "passthrough-route stream exceeded the guardrail buffer cap (fail-closed)",
                        );
                        chain.record_output_buffer_exceeded();
                        pending.clear();
                        pending_held.clear();
                        telemetry.record_refusal(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED));
                        yield Ok(refusal.render(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED)));
                        telemetry.finish().await;
                        return;
                    }
                    Some(true) => {
                        fail_opened = true;
                        crate::guardrail_stream::release_output_buffer_unscanned(&chain);
                        for (frame, captured) in pending.drain(..) {
                            telemetry.capture_sent(&captured);
                            telemetry.mark_first_delivery();
                            yield Ok(frame);
                        }
                        pending_held.clear();
                        telemetry.capture_sent(&captured);
                        telemetry.mark_first_delivery();
                        yield Ok(Bytes::from(rest));
                    }
                    None => {
                        let guardrail_text =
                            (output_guardrail_active && !fail_opened)
                                .then(|| stream_guardrail_text(protocol, &rest, delta.clone()));
                        if let Some(text) = &guardrail_text {
                            reading.text(text);
                        }
                        let unevaluable_output = guardrail_text.as_ref().is_some_and(|text| {
                    text.unevaluable
                        || stream_continuation_identity_conflicts(&continuation_bufs, text)
                });
                if unevaluable_output {
                    let supplemental_unevaluable = guardrail_text
                        .as_ref()
                        .is_some_and(|text| text.supplemental_unevaluable);
                    // See the matching frame path above.
                    let must_refuse = !live
                        && (supplemental_unevaluable
                            || aisix_guardrails::Guardrail::refuses_unevaluable_output(&chain));
                    if must_refuse {
                        tracing::warn!(
                            guardrail_hook = "output",
                            route = %route_name,
                            "cannot preserve passthrough stream source continuity for guardrails; blocking",
                        );
                        pending.clear();
                        pending_held.clear();
                        telemetry.record_refusal(None, Some(crate::error::TAG_UNSCANNABLE_BODY));
                        yield Ok(refusal.render(None,
                            Some(crate::error::TAG_UNSCANNABLE_BODY),
                        ));
                        telemetry.finish().await;
                        return;
                    }
                    if !std::mem::replace(&mut unscanned_recorded, true) {
                        chain.record_bypass(crate::error::TAG_UNSCANNABLE_BODY);
                    }
                    seal_stream_guardrail_epoch(
                        &mut sealed_guardrail_epochs,
                        &mut continuation_bufs,
                        &mut continuation_tails,
                        &mut supplemental_buf,
                        &mut closed_continuation_prefixes,
                    );
                }
                if let Some(text) = guardrail_text.as_ref().filter(|_| !unevaluable_output) {
                    append_stream_guardrail_text(
                        &mut continuation_bufs,
                        &mut continuation_tails,
                        &mut supplemental_buf,
                        &mut closed_continuation_prefixes,
                        text,
                    );
                    if let Some(w) = window.as_mut() {
                        let received = window_args.received;
                        push_window_text(w, text, &mut window_supplemental, &mut window_args);
                        let args = (window_args.received - received).min(held);
                        window_args.in_held += args;
                        if args > 0 {
                            window_args.in_held_raw += rest.len();
                        }
                    }
                }
                let rest = Bytes::from(rest);
                // The tail is held like any frame, under the same cap.
                let tripped = match &policy {
                    StreamOutputPolicy::Window {
                        max_buffer_bytes,
                        on_exceeded_fail_open,
                        ..
                    }
                    | StreamOutputPolicy::BufferFull {
                        max_buffer_bytes,
                        on_exceeded_fail_open,
                    } if !fail_opened => {
                        held_content.hold(held, rest.len());
                        window_args
                            .exceeds(&held_content, *max_buffer_bytes)
                            .then_some(*on_exceeded_fail_open)
                    }
                    _ => None,
                };
                match tripped {
                    Some(false) => {
                        tracing::warn!(
                            guardrail_name = crate::guardrail_stream::output_buffer_owner(&chain),
                            route = %route_name,
                            "passthrough-route stream exceeded the guardrail buffer cap (fail-closed)",
                        );
                        chain.record_output_buffer_exceeded();
                        pending.clear();
                        pending_held.clear();
                        telemetry.record_refusal(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED));
                        yield Ok(refusal.render(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED)));
                        telemetry.finish().await;
                        return;
                    }
                    Some(true) => {
                        fail_opened = true;
                        crate::guardrail_stream::release_output_buffer_unscanned(&chain);
                        for (f, captured) in pending.drain(..) {
                            telemetry.capture_sent(&captured);
                            telemetry.mark_first_delivery();
                            yield Ok(f);
                        }
                        pending_held.clear();
                        telemetry.note_last_frame(0);
                        telemetry.capture_sent(&captured);
                        telemetry.mark_first_delivery();
                        yield Ok(rest);
                    }
                    None if policy.holds_back() && !fail_opened => {
                        pending_held.add(rest.len());
                        pending.push((rest, captured))
                    }
                    None => {
                        telemetry.note_last_frame(0);
                        telemetry.capture_sent(&captured);
                        if !live {
                            telemetry.mark_first_delivery();
                            yield Ok(rest);
                        }
                    }
                }
                    }
                }
                }
                }
            }
            // The upstream is done: with nothing held back, the caller has all
            // of it, and one that leaves during the checks below abandoned
            // nothing.
            telemetry.reached_end |= pending.is_empty();
            let foreign = output_guardrail_active && !fail_opened && reading.is_foreign();
            if let (Some(w), true, false) = (
                window.as_mut(),
                matches!(policy, StreamOutputPolicy::Window { .. }) && !foreign,
                fail_opened,
            ) {
                // Each member scans what it has not; then what is held goes
                // out.
                if let Some((verdict, hits)) = w.scan_rest(&window_args.text.text(), route_synth(&route_name)).await {
                    telemetry.monitor_hits.extend(hits);
                    if let GuardrailVerdict::Block {
                        reason,
                        guardrail_name,
                        unavailable,
                    } = verdict
                    {
                        tracing::warn!(
                            guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                            guardrail_hook = "output",
                            route = %route_name,
                            reason = %reason,
                            "guardrail blocked passthrough-route stream (end)",
                        );
                        pending.clear();
                        pending_held.clear();
                        telemetry.record_refusal(guardrail_name.as_deref(), unavailable.as_deref());
                        yield Ok(refusal.render(guardrail_name.as_deref(), unavailable.as_deref()));
                        telemetry.finish().await;
                        return;
                    }
                }
            } else if output_guardrail_active && !fail_opened {
                let candidates = stream_guardrail_scan_text(
                    &continuation_tails,
                    &continuation_bufs,
                    &supplemental_buf,
                );
                if !candidates.is_empty() || sealed_guardrail_epochs.is_empty() {
                    sealed_guardrail_epochs.push(candidates);
                }
                let unread = foreign.then(|| chain.for_unread_content());
                let chain = unread.as_ref().unwrap_or(&chain);
                for candidates in sealed_guardrail_epochs {
                    if output_guardrail_active {
                        if let GuardrailVerdict::Block {
                            reason,
                            guardrail_name,
                            unavailable,
                        } = scan_output_candidates(chain, &route_name, &candidates, &mut telemetry).await
                        {
                            tracing::warn!(
                                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                                guardrail_hook = "output",
                                route = %route_name,
                                reason = %reason,
                                "guardrail blocked passthrough-route stream (end)",
                            );
                            // Held frames are dropped (fail closed); content already
                            // forwarded under EndOfStreamCheck cannot be unsent —
                            // the error frame is the caller-visible signal either way.
                            pending.clear();
                            pending_held.clear();
                            telemetry.record_refusal(guardrail_name.as_deref(), unavailable.as_deref());
                            yield Ok(refusal.render(guardrail_name.as_deref(), unavailable.as_deref()));
                            telemetry.finish().await;
                            return;
                        }
                    }
                }
            }
            if foreign {
                tracing::warn!(
                    guardrail_hook = "output",
                    route = %route_name,
                    "the upstream streamed in another protocol than the request's; its output guardrails did not check the response",
                );
                if !unscanned_recorded {
                    chain.record_bypass(crate::error::TAG_UNSCANNABLE_BODY);
                }
            }
            let mut released = pending.drain(..);
            while let Some((f, captured)) = released.next() {
                telemetry.reached_end |= released.len() == 0;
                telemetry.capture_sent(&captured);
                telemetry.mark_first_delivery();
                yield Ok(f);
            }
            drop(released);
            pending_held.clear();
        } else {
            telemetry.guardrail_blocked = true;
        }
        // The generator ran to its own end (upstream EOF, upstream error, or
        // a guardrail block); only a client that went away first leaves this
        // unset, and the emit turns that into a 499.
        telemetry.finish().await;
        if let Some(err) = aborted {
            yield Err(abort_relay(err).await);
        }
    };

    // Re-attach the request span (the body is polled after the request-id
    // middleware returns, so end-of-stream telemetry would otherwise log
    // without a request_id) and heartbeat silence gaps — this branch is
    // SSE-only, where a comment frame is protocol-legal and identical to
    // what the typed endpoints emit; relayed frames are untouched.
    let mut response = Response::builder()
        .status(status)
        .body(Body::from_stream(
            crate::sse_keepalive::with_heartbeat_between_events(
                crate::request_id::in_request_span(stream),
                crate::sse_keepalive::interval(),
                heartbeat_mid_event,
            ),
        ))
        .unwrap();
    copy_safe_headers(&resp_headers, response.headers_mut());
    // The relay re-chunks the body; a stale upstream length must not ride
    // along (SSE normally has none, but a lying upstream shouldn't wedge
    // the client).
    response.headers_mut().remove(header::CONTENT_LENGTH);
    if let Ok(hv) = HeaderValue::from_str(request_id) {
        response
            .headers_mut()
            .insert(header::HeaderName::from_static("x-aisix-request-id"), hv);
    }
    response
}

/// What a relayed frame adds to the content capture: `sent` once it goes
/// out, `held` (Raw frames, whose sent form is JSON source) if the stream
/// stops before it does.
#[derive(Default)]
struct FrameCapture {
    sent: String,
    held: Option<String>,
}

fn frame_capture(
    cap: Option<usize>,
    protocol: PassthroughProtocol,
    frame: &[u8],
    scan: &str,
) -> FrameCapture {
    if cap.is_none() {
        return FrameCapture::default();
    }
    let sent = frame_capture_text(protocol, frame, scan);
    // A Raw frame is captured as its JSON source, where a value split across
    // frames never reads whole; held, it gives its decoded string values
    // instead so the mask rules can find such a value.
    let held = matches!(protocol, PassthroughProtocol::Raw)
        .then(|| decoded_json_string_values(sent.as_bytes()))
        .flatten();
    FrameCapture { sent, held }
}

fn held_captures(pending: &[(Bytes, FrameCapture)]) -> impl Iterator<Item = &FrameCapture> {
    pending.iter().map(|(_, captured)| captured)
}

/// Append the text of frames a stopped stream never sent to its content
/// capture, masked whole by the chain's local mask rules.
fn capture_held<'a>(
    telemetry: &mut RouteTelemetry,
    held: impl Iterator<Item = &'a FrameCapture>,
    chain: Option<&aisix_guardrails::GuardrailChain>,
) {
    let Some(chain) = chain else {
        return;
    };
    let mut text: String = held.map(|c| c.held.as_deref().unwrap_or(&c.sent)).collect();
    crate::redact::redact_captured_output(chain, &mut text);
    push_capped(&mut telemetry.response_text, &text, telemetry.content_cap);
}

/// A frame a window holds: its text per channel, and what it holds of the
/// content and raw caps.
struct WindowFrame {
    spans: Vec<(String, usize)>,
    held: usize,
    raw: usize,
    /// Of `held`, the bytes of arguments [`WindowArguments::received`]
    /// counted too.
    args: usize,
}

/// The span key a held frame records for the tool-call arguments it
/// carries: never a window channel, released once every member that can
/// refuse has scanned all the arguments received.
const WINDOW_ARGUMENTS_SPAN: &str = "\0arguments";

/// The prefix of a supplementary value's window channel: one value, never
/// continued.
const WINDOW_SUPPLEMENTAL: &str = "\0supplemental/";

/// A window's tool-call arguments: see `window_args` in [`stream_response`].
struct WindowArguments {
    text: crate::sse_window::ScanText,
    /// Bytes of arguments received, arguments repeated exactly by another
    /// carrier of the same call counted once: what the cap and every
    /// window's scan measure. Only ever grows, with every change to what
    /// is not such a repeat.
    received: usize,
    /// Carriers whose arguments repeated another's when last pushed, so
    /// were not counted: one that then diverges counts in full.
    uncounted: std::collections::HashSet<String>,
    /// The hold cap the arguments count against.
    cap: Option<usize>,
    /// The arguments passed the cap: no more of them are collected.
    overflowed: bool,
    /// Bytes of [`Self::received`] the held frames' content counts too.
    in_held: usize,
    /// Raw bytes of the held frames that carry arguments: their content
    /// counts against the cap in full, so the raw bound leaves them out
    /// ([`Self::raw_exempt`]).
    in_held_raw: usize,
}

impl WindowArguments {
    /// The held raw bytes the raw-byte guard leaves out.
    fn raw_exempt(&self) -> usize {
        crate::held_content::args_raw(self.in_held_raw, self.in_held)
    }

    /// Whether what the window holds passes `cap`: the held frames'
    /// content (its raw bound included) and the arguments kept for the
    /// windows together, arguments the held frames carry counted once; the
    /// raw bound over the frames that carry no arguments.
    fn exceeds(&self, held: &crate::held_content::HeldBuffer, cap: usize) -> bool {
        self.overflowed
            || held.exceeds_besides(0, self.raw_exempt(), cap)
            || held.content().saturating_sub(self.in_held) + self.received > cap
    }

    /// What a window scan reads of the arguments, and the bytes of
    /// [`Self::received`] it covers: a call whose arguments are still
    /// streaming is not read, so the frames carrying it stay held.
    fn window_scan(&self) -> (String, usize) {
        let (text, _) = self.text.window_scan();
        let streaming: usize = self
            .text
            .streaming_arguments()
            .filter(|(key, _)| !self.uncounted.contains(*key))
            .map(|(_, len)| len)
            .sum();
        (text, self.received.saturating_sub(streaming))
    }
}

/// Push a frame's scan text into the window, one channel per source
/// carrier and one per supplementary value, returning what it carries. A
/// call's arguments go to `args` instead, joined per carrier and read by
/// value once complete.
fn push_window_text(
    w: &mut crate::stream_window::WindowHold<String>,
    text: &StreamGuardrailText,
    supplemental: &mut std::collections::HashSet<String>,
    args: &mut WindowArguments,
) -> Vec<(String, usize)> {
    let mut spans = Vec::new();
    let mut carriers: Vec<&str> = Vec::new();
    for c in text.continuations.iter().filter(|c| !c.text.is_empty()) {
        // A carrier is read more than once (a duplicated JSON key's first
        // and last value); its text counts toward a window once.
        let carrier = c
            .key
            .rsplit_once(':')
            .map_or(c.key.as_str(), |(base, _)| base);
        if c.carries_arguments() {
            // Each value of a duplicated key is joined and read on its own,
            // as the client may keep either; the carrier counts once.
            if !args.overflowed {
                args.text.push_arguments(Some(&c.key), &c.text);
                // Arguments that repeat the same call's exactly (a single
                // value's two branches, a Responses call's `.done` after its
                // deltas) count once; anything else counts too.
                if args
                    .text
                    .repeats_arguments(&c.key, &format!("{}:", c.family))
                {
                    args.uncounted.insert(c.key.clone());
                } else {
                    args.received += if args.uncounted.remove(&c.key) {
                        args.text.arguments_len(&c.key)
                    } else {
                        c.text.len()
                    };
                    args.overflowed = args.cap.is_some_and(|cap| args.received > cap);
                }
            }
            if !carriers.contains(&carrier) {
                carriers.push(carrier);
                spans.push((WINDOW_ARGUMENTS_SPAN.to_owned(), c.text.len()));
            }
            continue;
        }
        if carriers.contains(&carrier) {
            w.push_again(c.key.clone(), &c.text);
        } else {
            carriers.push(carrier);
            w.push(c.key.clone(), &c.text);
        }
        spans.push((c.key.clone(), c.text.len()));
    }
    for v in text.supplemental.iter().filter(|v| !v.is_empty()) {
        // One seen before is scanned, or held ahead of this frame until it is.
        if !supplemental.insert(v.clone()) {
            continue;
        }
        // Never a carrier key, which is a protocol path.
        let key = format!("{WINDOW_SUPPLEMENTAL}{}", supplemental.len());
        w.push(key.clone(), v);
        spans.push((key, v.len()));
    }
    spans
}

/// Release what every member has vouched for, whole frames only; returns
/// how many of the held frames go out.
fn release_window_frames(
    w: &mut crate::stream_window::WindowHold<String>,
    frames: &[WindowFrame],
    args_vouched: bool,
) -> usize {
    let walk = |limits: &std::collections::BTreeMap<String, usize>| {
        let mut used: std::collections::BTreeMap<String, usize> = Default::default();
        let mut whole = 0;
        for f in frames {
            let mut next = used.clone();
            let mut args = false;
            for (key, len) in &f.spans {
                if key == WINDOW_ARGUMENTS_SPAN {
                    args = true;
                    continue;
                }
                *next.entry(key.clone()).or_default() += len;
            }
            if args && !args_vouched {
                break;
            }
            if next
                .iter()
                .any(|(key, n)| *n > limits.get(key).copied().unwrap_or(0))
            {
                break;
            }
            used = next;
            whole += 1;
        }
        (whole, used)
    };
    let (released, _) = w.release(|limits| walk(limits).1);
    let limits = released.iter().map(|(k, r)| (k.clone(), r.bytes)).collect();
    walk(&limits).0
}

/// The response a window scan reads.
fn route_synth(route_name: &str) -> impl Fn(String) -> aisix_gateway::ChatResponse + '_ {
    move |text| aisix_gateway::ChatResponse {
        provider_fields: Default::default(),
        logprobs: None,
        more_choices: Vec::new(),
        id: String::new(),
        model: route_name.to_string(),
        message: aisix_gateway::ChatMessage::assistant(text),
        finish_reason: aisix_gateway::FinishReason::Stop,
        usage: aisix_gateway::UsageStats::default(),
        service_tier: None,
    }
}

/// One output scan over `text`, folding monitor hits into the telemetry.
async fn scan_output(
    chain: &aisix_guardrails::GuardrailChain,
    route_name: &str,
    text: &str,
    telemetry: &mut RouteTelemetry,
) -> aisix_guardrails::GuardrailVerdict {
    use aisix_guardrails::Guardrail as _;
    let synth = aisix_gateway::ChatResponse {
        provider_fields: Default::default(),
        logprobs: None,
        more_choices: Vec::new(),
        id: String::new(),
        model: route_name.to_string(),
        message: aisix_gateway::ChatMessage::assistant(text.to_string()),
        finish_reason: aisix_gateway::FinishReason::Stop,
        usage: aisix_gateway::UsageStats::default(),
        service_tier: None,
    };
    let (verdict, hits) = chain.check_output_unmaskable_observed(&synth).await;
    telemetry.monitor_hits.extend(hits);
    verdict
}

/// Scan each independently sourced candidate without letting a fail-open
/// result for one candidate skip a later candidate that another rule blocks.
async fn scan_output_candidates(
    chain: &aisix_guardrails::GuardrailChain,
    route_name: &str,
    candidates: &[String],
    telemetry: &mut RouteTelemetry,
) -> aisix_guardrails::GuardrailVerdict {
    if candidates.is_empty() {
        return scan_output(chain, route_name, "", telemetry).await;
    }
    for candidate in candidates {
        if let verdict @ aisix_guardrails::GuardrailVerdict::Block { .. } =
            scan_output(chain, route_name, candidate, telemetry).await
        {
            return verdict;
        }
    }
    aisix_guardrails::GuardrailVerdict::Allow
}

/// Append `delta` to `buf`, bounded by `cap` bytes (capture accumulation
/// must not grow with an unbounded stream). Char boundaries are respected.
fn push_capped(buf: &mut String, delta: &str, cap: Option<usize>) {
    let Some(cap) = cap else { return };
    if buf.len() >= cap {
        return;
    }
    if buf.len() + delta.len() <= cap {
        buf.push_str(delta);
        return;
    }
    for c in delta.chars() {
        if buf.len() + c.len_utf8() > cap {
            break;
        }
        buf.push(c);
    }
}

// ---------------------------------------------------------------------------
// Telemetry
// ---------------------------------------------------------------------------

/// End-of-request telemetry for a passthrough-route exchange: one
/// UsageEvent (CP sink + exporter fan-out, with captured content on the
/// exporter path only), the request metric, and the access log line. The
/// buffered path calls [`RouteTelemetry::emit`] inline; the streaming path
/// calls it at end-of-stream, with `Drop` covering client disconnects.
struct RouteTelemetry {
    state: ProxyState,
    route_name: String,
    provider_label: String,
    /// The request's trace bundle (AISIX-Cloud#1279) — the Drop emit is
    /// the request's terminal emission, so it carries the terminal spans.
    trace: Option<Arc<aisix_obs::RequestTraceBundle>>,
    pk_id: String,
    method: Method,
    path: String,
    request_id: String,
    api_key_id: String,
    /// Who the authenticating key is: its display name, member, team and
    /// effective tags, stamped onto the usage event.
    caller: aisix_gateway::CallerIdentity,
    jwt: Option<Arc<crate::auth::JwtIdentity>>,
    /// Whether the caller reached this route through `auth_mode:
    /// anonymous` rather than a credential of its own. Stamped onto the
    /// usage event so anonymous traffic stays distinguishable from the
    /// bound key's own (see `usage_attr::apply_auth_type`).
    anonymous: bool,
    client_identity: String,
    client_source_ip: String,
    user_agent: Arc<crate::client_ip::InboundUserAgent>,
    request_headers: std::collections::BTreeMap<String, String>,
    started: Instant,
    /// When the upstream call itself began — the scope the two `upstream_*`
    /// figures are measured in, distinct from `started` (request receipt).
    attempt_started: Instant,
    /// How long a buffered answer took to arrive; a stream's upstream is done
    /// when the exchange is.
    upstream_latency: Option<Duration>,
    status: u16,
    /// Every token dimension the exchange reported, accumulated field-wise
    /// across the response (buffered) or its frames (streamed).
    usage: Option<PassthroughUsage>,
    /// What server-labelled usage frames (`event: token_usage`) reported on
    /// a stream whose protocol was detected. The stream is metered with it
    /// only when the protocol's own parser read no usage at all.
    labelled_usage: Option<PassthroughUsage>,
    /// Every token layer the request reserved, charged once by the emit of a
    /// streamed relay. Empty on the buffered path, which commits directly.
    stream_token_buckets: Vec<aisix_ratelimit::BucketKey>,
    /// The typed reading of a stream, settled by the emit into the fields
    /// below. A buffered answer's record is written to them directly.
    record: Option<StreamRecord>,
    usage_estimated: bool,
    estimated_counts: aisix_obs::EstimatedCounts,
    provider_request_id: String,
    provider_model_version: String,
    finish_reason: String,
    /// The tier the upstream reported serving on, by the metered protocol's
    /// rule; the last one reported on a stream.
    service_tier: Option<String>,
    /// The model alias the caller addressed ([`body_model_name`]).
    requested_model: String,
    /// The protocol the exchange is metered as. One a typed endpoint serves
    /// ([`Metering::llm_tier`]) records the LLM request and token families
    /// as that endpoint does; anything else stays proxy-only.
    metering: Metering,
    /// Time from the START OF THE ATTEMPT to the upstream's first streamed
    /// frame. Zero on the buffered path, where there is none.
    upstream_ttft_ms: u32,
    /// What the caller waited for on a streamed relay: the moment the first
    /// relayed frame was handed downstream, measured from `started`. `None`
    /// until one is, so a stream that delivered nothing reports no
    /// caller-wait at all rather than an invented one.
    downstream_first_ms: Option<u32>,
    /// `true` once the relay generator reached its own end — upstream EOF,
    /// upstream error, or a guardrail block. It stays `false` only when the
    /// CLIENT went away first, which is what the emit turns into a 499
    /// (same signal the typed streaming endpoints record).
    reached_end: bool,
    /// Set on a streamed relay so the `Drop` emit can tell an abandoned
    /// stream from the buffered path, which never streams at all.
    streaming: bool,
    /// Bounded error class + message for a failure the relay could not
    /// answer with a status code — an upstream that dies mid-stream, after
    /// the response head is already on the wire, or a 2xx body relayed as
    /// sent that reports a failure in-band.
    error_class: String,
    error_message: String,
    /// The status that same failure gets before the response head
    /// ([`aisix_gateway::BridgeError::http_status`]). The emit records it in
    /// place of the upstream's `200`: the caller's response line cannot
    /// change any more, but the record of what happened can.
    failure_status: Option<u16>,
    /// The start of a non-2xx body relayed as sent, whatever the request's
    /// exporters are: what the row's `error_message` is read from. Never
    /// more than [`crate::attempt::MAX_RELAYED_ERROR_DETAIL_BYTES`], and
    /// copied off the relay without holding it.
    error_detail: Vec<u8>,
    /// The relay never decodes, so a failure's compressed bytes are not text
    /// a row could report.
    error_body_encoded: bool,
    monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// The request's ENFORCE-mode audit handle (AISIX-Cloud#1330). Held
    /// rather than snapshotted at construction: this struct's emit runs
    /// from the relay's `Drop`, long after the output hook has recorded
    /// whatever it masked.
    audit: crate::usage_attr::GuardrailAudit,
    captured_prompt: Option<String>,
    content_cap: Option<usize>,
    response_text: String,
    guardrail_blocked: bool,
    emitted: bool,
}

impl RouteTelemetry {
    /// Answer `error` in place of what the upstream sent. The upstream was
    /// called and may have billed, so the one event this files keeps the
    /// provider key, the requested model and whatever usage was read.
    fn fail_answered(
        &mut self,
        snapshot: &aisix_core::AisixSnapshot,
        error: ProxyError,
    ) -> Response {
        let (class, message) = crate::attempt::access_log_error(&error);
        self.error_class = class.to_string();
        self.error_message = message;
        self.guardrail_blocked = error.is_guardrail_block();
        self.failure_status = Some(error.status().as_u16());
        crate::usage_attr::note_client_error(snapshot, &error);
        self.emit();
        error.into_response()
    }

    /// Record what the typed endpoint of the metered protocol reads off the
    /// answer; one that failed names nothing.
    fn take_record(&mut self, record: crate::token_estimate::AnswerRecord, answered: bool) {
        self.service_tier = record.service_tier;
        self.usage_estimated = record.usage_estimated;
        self.estimated_counts = record.estimated_counts;
        if answered {
            self.provider_request_id = record.provider_request_id;
            self.provider_model_version = record.provider_model_version;
            self.finish_reason = record.finish_reason;
        }
    }

    /// Whether the client has been, or is about to be, sent anything of a
    /// streamed answer.
    fn delivered(&self) -> bool {
        self.downstream_first_ms.is_some() || self.reached_end || self.guardrail_blocked
    }

    /// Count a stream's estimate on the estimation pool, so the emit does
    /// not count it inline.
    /// `released` says a frame is about to be, so it counts as delivered.
    async fn count_ahead(&mut self, released: bool) {
        let delivered = released || self.delivered();
        if let Some(record) = &mut self.record {
            if self.labelled_usage.is_none() && record.estimable() {
                record.reader.count_ahead(delivered).await;
            }
        }
    }

    /// Call before releasing a frame that has `behind` read frames held after
    /// it. Clients close the connection at the
    /// protocol's last frame, which drops the relay before it sees the
    /// upstream's end: the answer was delivered whole all the same.
    fn note_last_frame(&mut self, behind: usize) {
        self.reached_end |= behind == 0 && self.record.as_ref().is_some_and(|r| r.ended);
    }

    /// A stream's own end.
    async fn finish(&mut self) {
        self.reached_end = true;
        self.count_ahead(false).await;
        self.emit();
    }

    /// See [`Self::error_detail`].
    fn keep_error_detail(&mut self, relayed: &[u8]) {
        if self.error_body_encoded {
            return;
        }
        let room = crate::attempt::MAX_RELAYED_ERROR_DETAIL_BYTES - self.error_detail.len();
        self.error_detail
            .extend_from_slice(&relayed[..relayed.len().min(room)]);
    }

    /// Record the upstream failure that ended a streamed relay after its
    /// head went out, or that a relayed 2xx body reports in-band. The first
    /// one is the cause; later ones do not replace it.
    fn record_failure(&mut self, err: &aisix_gateway::BridgeError) {
        if self.failure_status.is_some() {
            return;
        }
        let failure = crate::attempt::StreamFailure::from_bridge(err);
        // A guardrail refusal already recorded names the event.
        if !self.guardrail_blocked {
            self.error_class = failure.error_class.to_string();
            self.error_message = failure.error_message;
        }
        self.failure_status = Some(failure.status);
    }

    /// Record the guardrail refusal that ended a streamed relay after its
    /// head went out, with the text of the error frame it ends on. The
    /// refusal sets the event's status and names it over any upstream
    /// failure recorded before it.
    fn record_refusal(&mut self, guardrail_name: Option<&str>, unavailable: Option<&str>) {
        if self.guardrail_blocked {
            return;
        }
        self.guardrail_blocked = true;
        self.error_class = crate::attempt::GUARDRAIL_BLOCK_CLASS.to_string();
        self.error_message =
            crate::attempt::StreamRefusal::new(guardrail_name, unavailable).error_message;
    }

    /// A successful renewal can prove a stream still owns its shared
    /// concurrency member; a missing member proves the opposite. The HTTP
    /// response head has already been sent, so terminate at EOF and record a
    /// distinct rate-limit outcome instead of misclassifying it as client
    /// cancellation or an upstream transport failure.
    fn record_rate_limit_lease_lost(&mut self) {
        if self.failure_status.is_some() {
            return;
        }
        // A guardrail refusal already recorded names the event.
        if !self.guardrail_blocked {
            self.error_class = "rate_limit_lease_lost".to_string();
            self.error_message = "distributed concurrency lease was lost".to_string();
        }
        self.failure_status = Some(429);
    }

    /// Stamp the caller's wait at the first RELAYED frame handed
    /// downstream.
    ///
    /// Deliberately here and not where the frame was read off the upstream:
    /// a hold-back guardrail policy sits between the two, and
    /// `UsageEvent::downstream_latency_ms` counts that hold-back as part of
    /// what the caller waited for. Called on both the live-forward and the
    /// hold-back release paths, so it catches the first frame either way.
    ///
    /// A synthetic frame (a guardrail block's error event) deliberately
    /// does NOT stamp: nothing the caller asked for was delivered. Same
    /// rule as the typed streaming endpoints, which stamp only in the
    /// chunk renderer.
    fn mark_first_delivery(&mut self) {
        if self.downstream_first_ms.is_none() {
            self.downstream_first_ms = Some(crate::attempt::measured_ms(self.started.elapsed()));
        }
    }

    /// Capture a frame's text as it goes out on the wire.
    fn capture_sent(&mut self, captured: &FrameCapture) {
        push_capped(&mut self.response_text, &captured.sent, self.content_cap);
    }

    fn emit(&mut self) {
        if self.emitted {
            return;
        }
        self.emitted = true;
        // A streamed relay the CLIENT abandoned never reached the
        // generator's end. The upstream status is then not what happened
        // to the request, so record the same 499 the typed streaming
        // endpoints do rather than a success the caller never received.
        // One an upstream failure ended records that failure's status
        // instead, and one a guardrail refused the 422 the typed streaming
        // endpoints record for it.
        match self.failure_status {
            _ if self.guardrail_blocked => {
                self.status = crate::attempt::guarded_stream_status(true, self.reached_end, None)
            }
            Some(status) => self.status = status,
            None if !self.reached_end => self.status = crate::CLIENT_CLOSED_REQUEST,
            None if crate::attempt::relayed_response_failed(self.status)
                && self.error_class.is_empty() =>
            {
                let (class, message) =
                    crate::attempt::relayed_failure(self.status, &self.error_detail);
                self.error_class = class.to_string();
                self.error_message = if self.error_body_encoded {
                    format!(
                        "upstream returned HTTP {} with a compressed error body",
                        self.status
                    )
                } else {
                    message
                };
            }
            None => {}
        }
        // Named before the line is written, so the line and the event carry
        // the same class for a stream the caller abandoned.
        crate::usage_attr::stamp_client_disconnect(
            self.status,
            &mut self.error_class,
            &mut self.error_message,
        );
        let elapsed = self.started.elapsed();
        let snapshot = self.state.snapshot.load();
        let mut charged_tokens = None;
        if let Some(stream) = self.record.take() {
            let reported = stream.reader.reported();
            let estimate = self.labelled_usage.is_none() && stream.estimable();
            let delivered = self.delivered();
            let record = stream.reader.settle(delivered, estimate);
            if reported || record.usage_estimated {
                self.usage = Some(PassthroughUsage::from_stats(&record.usage));
                charged_tokens = Some(record.charged_tokens);
            }
            self.take_record(record, true);
        }
        let usage = self.usage.or(self.labelled_usage).unwrap_or_default();
        let charge = aisix_ratelimit::TokenCharge::new(
            charged_tokens.unwrap_or_else(|| usage.charged_tokens(self.metering)),
            self.usage_estimated,
        );
        for bucket in &self.stream_token_buckets {
            self.state.limiter.add_tokens_post_stream(bucket, charge);
        }

        emit_access_log(
            &self.method,
            &self.path,
            &self.provider_label,
            &self.api_key_id,
            self.status,
            // Same rule as the typed streaming endpoints, and the same
            // figure this emit puts on the usage event below: a streamed
            // relay reports the wait to its first relayed frame, a buffered
            // one the whole response. A relay that delivered nothing waited
            // the whole request for nothing, which is what `elapsed` says.
            if self.streaming {
                self.downstream_first_ms
                    .map(|ms| Duration::from_millis(u64::from(ms)))
                    .unwrap_or(elapsed)
            } else {
                elapsed
            },
            elapsed,
            &self.request_id,
            (!self.provider_request_id.is_empty()).then_some(self.provider_request_id.as_str()),
            Some(AccessLogTokens {
                prompt: usage.prompt_tokens,
                completion: usage.completion_tokens,
                cache_creation: usage.cache_creation_tokens,
                cache_read: usage.cache_read_tokens,
            }),
            (!self.error_class.is_empty())
                .then_some((self.error_class.as_str(), self.error_message.as_str())),
        );

        let pk = crate::usage_attr::ResolvedPk::resolve(&snapshot, &self.pk_id);
        let caller = crate::request_metrics::Caller::from_api_key_id(&snapshot, &self.api_key_id);
        // The model label the usage event's metrics carry (the caller's body
        // alias, bounded to a configured name or `unresolved`). An exchange
        // in the LLM tier is labelled with it in the request families too, so
        // its request and token series join on `model` the way a typed
        // endpoint's do; an opaque relay keeps the fixed surface label.
        let usage_model = crate::usage_attr::usage_event_model_label(
            // The snapshot loaded above: a config swap between two loads
            // would make this label disagree with the emit's attribution.
            &snapshot,
            &self.requested_model,
        )
        .into_owned();
        let llm_tier = self.metering.llm_tier();
        let upstream = crate::request_metrics::Upstream {
            provider: &self.provider_label,
            model: if llm_tier {
                &usage_model
            } else {
                PASSTHROUGH_MODEL_LABEL
            },
            pk: pk.labels(),
            stream: self.streaming,
            ..Default::default()
        };
        crate::request_metrics::record_in_tier(
            &self.state,
            ENDPOINT_LABEL,
            llm_tier,
            caller.as_caller(),
            upstream,
            self.status,
            crate::attempt::error_source_of_class(&self.error_class),
            elapsed,
        );
        // An opaque relay times its first frame too, so it reports time to
        // first byte like an identified stream does.
        if self.streaming && self.upstream_ttft_ms > 0 {
            crate::request_metrics::record_stream_ttft(
                &self.state,
                ENDPOINT_LABEL,
                caller.as_caller(),
                upstream,
                self.status,
                Duration::from_millis(u64::from(self.upstream_ttft_ms)),
                Duration::from_millis(u64::from(self.downstream_first_ms.unwrap_or(0))),
            );
        }

        let mut event = aisix_obs::UsageEvent {
            request_id: self.request_id.clone(),
            occurred_at: aisix_obs::UsageEvent::occurred_at_now(),
            api_key_id: self.api_key_id.clone(),
            status_code: self.status,
            requested_model: self.requested_model.clone(),
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.recorded_completion_tokens(),
            cached_prompt_tokens: usage.cached_prompt_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            modality_tokens: usage.modality,
            cache_creation_ttl: usage.cache_creation_ttl,
            reasoning_tokens: usage.reasoning_tokens,
            total_tokens: usage.upstream_total_tokens.unwrap_or(0),
            cache_creation_tokens: usage.cache_creation_tokens,
            cache_read_tokens: usage.cache_read_tokens,
            service_tier: self.service_tier.clone(),
            usage_estimated: self.usage_estimated,
            estimated_counts: self.estimated_counts,
            provider_request_id: self.provider_request_id.clone(),
            provider_model_version: std::mem::take(&mut self.provider_model_version),
            finish_reason: std::mem::take(&mut self.finish_reason),
            upstream_latency_ms: crate::attempt::measured_ms(
                self.upstream_latency
                    .unwrap_or_else(|| self.attempt_started.elapsed()),
            ),
            upstream_ttft_ms: self.upstream_ttft_ms,
            // Streaming reports the caller's wait to the FIRST relayed
            // frame, per the field's contract — a relay is a delivery
            // mechanism for a response, not the response itself, so it is
            // not the `/a2a` exception. Absent when a stream delivered
            // nothing. The buffered path has no first frame: there the
            // caller waited for the whole response to be written.
            downstream_latency_ms: if self.streaming {
                self.downstream_first_ms.unwrap_or(0)
            } else {
                crate::attempt::measured_ms(elapsed)
            },
            error_class: std::mem::take(&mut self.error_class),
            error_message: std::mem::take(&mut self.error_message),
            inbound_protocol: "passthrough".to_string(),
            passthrough_route_name: self.route_name.clone(),
            client_identity: self.client_identity.clone(),
            client_source_ip: self.client_source_ip.clone(),
            client_user_agent: self.user_agent.value.clone(),
            request_headers: self.request_headers.clone(),
            guardrail_blocked: self.guardrail_blocked,
            guardrail_monitor_hits: std::mem::take(&mut self.monitor_hits),
            applied_guardrails: crate::usage_attr::applied_guardrails(&self.audit),
            guardrail_enforced_hits: crate::usage_attr::enforced_hits(&self.audit),
            guardrail_scores: crate::usage_attr::guardrail_scores(&self.audit),
            guardrail_bypassed_reason: crate::usage_attr::bypass_reason(&self.audit),
            ..Default::default()
        };
        event.reasoning_unfolded_from_completion = usage
            .completion_tokens
            .saturating_sub(event.completion_tokens);
        crate::usage_attr::apply_pk_telemetry(&mut event, &pk);
        crate::usage_attr::apply_caller_identity(&mut event, self.jwt.as_ref(), &self.caller);
        crate::usage_attr::report_findings(&mut event, true, &self.audit);
        if self.anonymous {
            event.auth_type = "anonymous".to_string();
        }
        if llm_tier {
            // The token families the typed endpoints record. A route
            // resolves no Model, so `model` is the caller's body alias
            // bounded the way the usage event's label is (an unregistered
            // name folds to `unresolved`), and there is no dispatched
            // upstream model to name.
            crate::request_metrics::record_usage(
                &self.state,
                ENDPOINT_LABEL,
                caller.as_caller(),
                crate::request_metrics::Upstream {
                    provider: &self.provider_label,
                    model: &usage_model,
                    pk: pk.labels(),
                    ..Default::default()
                },
                crate::request_metrics::Tokens {
                    input: usage.prompt_tokens,
                    output: usage.completion_tokens,
                    total: crate::usage_attr::total_tokens_with_cache(
                        usage.prompt_tokens,
                        usage.completion_tokens,
                        usage.cache_creation_tokens,
                        usage.cache_read_tokens,
                    )
                    .min(u64::from(u32::MAX)) as u32,
                    cached: usage.cached_prompt_tokens,
                    cache_read: usage.cache_read_tokens,
                    cache_creation: usage.cache_creation_tokens,
                    client_type: &self.user_agent.client_type,
                },
            );
        }

        // Captured content rides ONLY on the exporter fan-out, per the
        // content_mode invariant (never the CP telemetry path).
        let content = match (&self.captured_prompt, self.content_cap) {
            (Some(prompt), Some(cap)) => Some(aisix_obs::CapturedContent::new(
                prompt,
                &self.response_text,
                cap,
            )),
            _ => None,
        };
        crate::usage_attr::emit_usage(
            &self.state,
            &snapshot,
            crate::operation::PASSTHROUGH,
            event,
            crate::usage_attr::usage_attribution(&usage_model, &pk),
            content.as_ref(),
            self.trace.as_ref(),
            // The Drop emit is the request's end — body EOF or client drop.
            /* terminal */
            true,
            /* dispatched */ true,
        );
    }
}

impl Drop for RouteTelemetry {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        // The caller left before the response head, with the upstream's answer
        // unread: the cancel guard records that, as it does for every endpoint.
        if !self.streaming && self.usage.is_none() && self.failure_status.is_none() {
            return;
        }
        self.emit();
    }
}

/// Copy response headers that are safe to relay to the downstream caller.
/// `append`, not `insert`: `HeaderMap` iteration yields one entry per
/// value, and a header the upstream sent several times (`Set-Cookie`,
/// `WWW-Authenticate`, `Vary`) must keep every value on a relay.
fn copy_safe_headers(src: &HeaderMap, dst: &mut HeaderMap) {
    for (name, value) in src {
        let n = name.as_str().to_lowercase();
        if matches!(
            n.as_str(),
            "transfer-encoding"
                | "connection"
                | "keep-alive"
                | "proxy-authenticate"
                | "proxy-authorization"
                | "te"
                | "trailer"
                | "trailers"
                | "upgrade"
        ) {
            continue;
        }
        dst.append(name.clone(), value.clone());
    }
}

/// Token counts for one access-log line. `None` on the paths that never
/// reached an upstream, which is what keeps a rejected request out of the
/// token columns instead of logging it as a zero-token success.
struct AccessLogTokens {
    prompt: u32,
    completion: u32,
    cache_creation: u32,
    cache_read: u32,
}

#[allow(clippy::too_many_arguments)]
fn emit_access_log(
    method: &Method,
    path: &str,
    // The `provider` label of the request's metrics.
    provider: &str,
    api_key_id: &str,
    status: u16,
    // What the caller waited for: the first relayed frame on a streamed
    // relay, the whole response otherwise — the same figure the usage
    // event reports as `downstream_latency_ms`.
    latency: Duration,
    // How long the relay held the gateway, arrival to last byte out. On a
    // streamed relay the two differ by the length of the stream.
    duration: Duration,
    request_id: &str,
    // The upstream's own id for the answer, off its body.
    provider_request_id: Option<&str>,
    tokens: Option<AccessLogTokens>,
    // `(error_kind, error)`: [`crate::attempt::error_class`] for a failure
    // the pipeline raised, the usage event's own class for one that ended a
    // relay — the two records of one request carry one class.
    error: Option<(&str, &str)>,
) {
    let (error_kind, error) = error.unzip();
    let target = crate::attribution::AccessLogTarget::current();
    crate::attribution::emit_access_log(AccessLog {
        method: method.as_str(),
        path,
        status,
        latency,
        duration,
        provider: Some(provider),
        model: None,
        upstream_model: target.upstream_model(),
        provider_key_id: target.provider_key_id(),
        api_key_id: Some(api_key_id),
        prompt_tokens: tokens.as_ref().map(|t| u64::from(t.prompt)),
        completion_tokens: tokens.as_ref().map(|t| u64::from(t.completion)),
        // Cache-inclusive, as every typed endpoint's line computes it: the
        // Anthropic shape keeps its cache counters outside `prompt`.
        total_tokens: tokens.as_ref().map(|t| {
            crate::usage_attr::total_tokens_with_cache(
                t.prompt,
                t.completion,
                t.cache_creation,
                t.cache_read,
            )
        }),
        request_id,
        provider_request_id,
        served_by_model: None,
        routing_attempt_count: None,
        routing_fallback_count: None,
        error_kind,
        error: error.filter(|e| !e.is_empty()),
        mcp: None,
        cache: None,
        request_body_bytes: None,
        response_body_bytes: None,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_core::resource::ResourceEntry;
    use aisix_core::snapshot::SnapshotHandle;
    use aisix_core::{AisixSnapshot, ApiKey, ProviderKey, ProxyConfig};
    use aisix_gateway::Hub;
    use axum::body::to_bytes;
    use axum::http::{Request, StatusCode};
    use std::sync::Arc;
    use tower::ServiceExt;
    use wiremock::matchers::{method as wm_method, path as wm_path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn scan_candidates_contain(candidates: &[String], expected: &str) -> bool {
        candidates
            .iter()
            .any(|candidate| candidate.contains(expected))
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
            workers: None,
            max_connections_per_worker: 2048,
        }
    }

    const PK_ID: &str = "11111111-1111-1111-1111-111111111111";

    /// A compressed body is decoded up to 50 MB however large a request the
    /// gateway accepts, and up to the request body limit when that is lower.
    #[test]
    fn a_compressed_request_body_is_decoded_up_to_the_cap() {
        use std::io::Write;
        let gzip = |len: usize| {
            let mut out = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            out.write_all(&vec![b' '; len]).unwrap();
            ("gzip", out.finish().unwrap())
        };
        // One frame of RLE blocks, each repeating a space up to 128 KiB.
        let zstd = |len: usize| {
            let mut out = vec![0x28, 0xB5, 0x2F, 0xFD, 0xA0];
            out.extend((len as u32).to_le_bytes());
            let mut left = len;
            while left > 0 {
                let block = left.min(128 * 1024);
                left -= block;
                let header = (block as u32) << 3 | 1 << 1 | u32::from(left == 0);
                out.extend(&header.to_le_bytes()[..3]);
                out.push(b' ');
            }
            ("zstd", out)
        };
        let decoded = |(coding, body): (&'static str, Vec<u8>), limit: usize| {
            let mut headers = HeaderMap::new();
            headers.insert(header::CONTENT_ENCODING, HeaderValue::from_static(coding));
            decode_request_body(&headers, &Bytes::from(body), limit)
                .expect("a coded body")
                .map(|content| content.len())
        };
        for encode in [&gzip as &dyn Fn(usize) -> _, &zstd] {
            for (limit, cap) in [(0, 50 << 20), (200 << 20, 50 << 20), (1 << 20, 1 << 20)] {
                assert_eq!(decoded(encode(cap), limit), Ok(cap));
                assert_eq!(decoded(encode(cap + 1), limit), Err(()));
            }
        }
    }

    /// A skippable frame between frames of content is passed over, and one
    /// cut short leaves the body unreadable.
    #[test]
    fn a_zstd_request_body_may_hold_skippable_frames() {
        let frame = [
            &[0x28, 0xB5, 0x2F, 0xFD, 0x20, 2][..],
            &((2u32 << 3 | 1).to_le_bytes()[..3]),
            b"hi",
        ]
        .concat();
        let skipped = [0x5E, 0x2A, 0x4D, 0x18, 3, 0, 0, 0, 1, 2, 3];
        let read = |body: Vec<u8>| {
            let mut headers = HeaderMap::new();
            headers.insert(header::CONTENT_ENCODING, HeaderValue::from_static("zstd"));
            decode_request_body(&headers, &Bytes::from(body), 0).expect("a coded body")
        };
        let body = [&skipped[..], &frame, &skipped, &frame].concat();
        assert_eq!(read(body).as_deref(), Ok(&b"hihi"[..]));
        assert_eq!(read([&frame[..], &skipped[..9]].concat()), Err(()));
    }

    /// An answer sent as an event stream, or behind a byte-order mark, under
    /// another content type is not read as ordinary text.
    #[test]
    fn a_mislabelled_answer_cannot_be_read() {
        let chat = PassthroughProtocol::OpenaiChat;
        for body in [
            &b": PROCESSING\n\ndata: {}\n\n"[..],
            b"id: 1\r\ndata: {}\r\n\r\n",
            b"\xEF\xBB\xBFdata: {}\n\n",
            b"\xEF\xBB\xBF{\"choices\":[]}",
        ] {
            assert!(resolve_buffered_response_protocol(chat, body).is_err());
        }
        for body in [
            &b"id: 7, name: x"[..],
            b"\xEF\xBB\xBFplain transcript",
            b"[1]",
        ] {
            let read = resolve_buffered_response_protocol(chat, body);
            assert_eq!(read.ok(), Some(PassthroughProtocol::Raw));
        }
    }

    /// A Chat choice ends on a finish reason that comes with nothing more.
    #[test]
    fn a_finish_reason_beside_text_does_not_end_a_choice() {
        let closed = |choice: &str| {
            let frame = format!(r#"{{"choices":[{{"index":0,{choice}}}]}}"#);
            closed_chat_prefixes(frame.as_bytes()).unwrap()
        };
        for choice in [
            r#""delta":{"content":"x"},"finish_reason":"stop""#,
            r#""delta":{"tool_calls":[{"index":0}]},"finish_reason":"stop""#,
            r#""delta":{},"finish_reason":"null""#,
            r#""delta":{},"finish_reason":null"#,
        ] {
            assert!(closed(choice).is_empty(), "{choice}");
        }
        for choice in [
            r#""delta":{},"finish_reason":"stop""#,
            r#""delta":{"role":"assistant","content":""},"finish_reason":"length""#,
        ] {
            assert_eq!(closed(choice), ["chat:0:"], "{choice}");
        }
    }

    /// A finish reason on every chunk says nothing about the answer's end.
    #[test]
    fn an_answer_that_goes_on_after_its_finish_reason_is_not_complete() {
        let mut record = StreamRecord::new(Metering::Chat, "m", &Bytes::from("{}")).unwrap();
        let chunk = serde_json::json!({
            "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]
        });
        record.observe(&chunk);
        assert!(record.complete());
        record.observe(&chunk);
        assert!(!record.complete());
    }

    /// A choice that goes on after an empty chunk with a finish reason keeps
    /// the text a word may be split across.
    #[test]
    fn a_choice_that_goes_on_is_open_again() {
        let mut state = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (content, closed) in [("FORB", 0), ("", 1), ("IDDEN", 0)] {
            let frame = format!(
                "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{content}\"}},\"finish_reason\":\"stop\"}}]}}\n\n"
            );
            let text = stream_guardrail_text(
                PassthroughProtocol::OpenaiChat,
                frame.as_bytes(),
                String::new(),
            );
            append_stream_guardrail_text(
                &mut state.0,
                &mut state.1,
                &mut state.2,
                &mut state.3,
                &text,
            );
            assert_eq!(state.3.len(), closed, "{content}");
        }
    }

    /// Every prompt of a completions request is owed its own answers.
    #[test]
    fn a_completions_stream_is_complete_once_every_prompt_is_answered() {
        let complete = |request: &str, answered: &[u32]| {
            let request = Bytes::from(request.to_owned());
            let mut record = StreamRecord::new(Metering::Completions, "m", &request).unwrap();
            for index in answered {
                record.observe(&serde_json::json!({
                    "choices": [{"index": index, "text": "x", "finish_reason": "stop"}]
                }));
            }
            record.complete()
        };
        assert!(!complete(r#"{"prompt":["a","b"]}"#, &[0]));
        assert!(complete(r#"{"prompt":["a","b"]}"#, &[0, 1]));
        assert!(!complete(r#"{"prompt":[[1],[2]],"n":2}"#, &[0, 1, 2]));
        for one in [
            r#"{"prompt":"a"}"#,
            r#"{"prompt":[1,2]}"#,
            r#"{"prompt":["a"]}"#,
        ] {
            assert!(complete(one, &[0]), "{one}");
        }
    }

    /// Buffered usage for a request identified from its body alone.
    fn usage_for(
        protocol: PassthroughProtocol,
        raw_shape: Option<RawUsageShape>,
        body: &[u8],
    ) -> Option<PassthroughUsage> {
        response_usage(metering_protocol(protocol, raw_shape, ""), body)
    }

    /// A usage record carrying only the two canonical counters.
    fn usage_dims(prompt: u32, completion: u32) -> PassthroughUsage {
        PassthroughUsage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            ..Default::default()
        }
    }

    /// A relay records and charges reasoning counted beside the completion
    /// as the typed endpoints do: raw counters on the record, the upstream's
    /// own total on the limits.
    #[test]
    fn reasoning_beside_the_completion_is_recorded_raw_and_charged_once() {
        let usage = usage_for(
            PassthroughProtocol::OpenaiChat,
            None,
            br#"{"usage":{"prompt_tokens":32,"completion_tokens":9,"total_tokens":135,"completion_tokens_details":{"reasoning_tokens":94}}}"#,
        )
        .unwrap();
        assert_eq!(usage.completion_tokens, 103);
        assert_eq!(usage.recorded_completion_tokens(), 9);
        for metering in [Metering::Chat, Metering::Anthropic, Metering::Responses] {
            assert_eq!(usage.charged_tokens(metering), 135);
        }
    }

    /// More than serde_json's default container recursion limit, while still
    /// small enough to fit comfortably under the request body limit.
    fn deeply_nested_escaped_block_json() -> Vec<u8> {
        let mut json = "{\"v\":".repeat(160);
        json.push_str(r#""\u0042LOCKME""#);
        json.push_str(&"}".repeat(160));
        json.into_bytes()
    }

    fn deeply_nested_responses_request_with_opaque_media() -> Vec<u8> {
        let mut json = r#"{"input":[{"type":"message","content":[{"type":"input_image","image_url":"\u0042LOCKME"},{"type":"input_text","text":"clean"}]}],"metadata":"#.to_owned();
        json.push_str(&"{\"next\":".repeat(160));
        json.push_str(r#""deep""#);
        json.push_str(&"}".repeat(160));
        json.push('}');
        json.into_bytes()
    }

    fn nested_anthropic_tool_result_request(depth: usize, text: &str) -> Vec<u8> {
        let text = serde_json::to_string(text).expect("test text serializes");
        let content = format!(
            "{}[{{\"type\":\"text\",\"text\":{text}}}]{}",
            r#"[{"type":"tool_result","tool_use_id":"t","content":"#.repeat(depth),
            "}]".repeat(depth),
        );
        format!(r#"{{"model":"claude","messages":[{{"role":"user","content":{content}}}]}}"#)
            .into_bytes()
    }

    fn nested_chat_messages_payload(depth: usize) -> Vec<u8> {
        let metadata = format!(
            "{}\"safe\"{}",
            r#"{"next":"#.repeat(depth),
            "}".repeat(depth),
        );
        format!(
            r#"{{"model":"chat","messages":[{{"role":"user","content":"safe","metadata":{metadata}}}]}}"#
        )
        .into_bytes()
    }

    fn provider_key_entry(api_base_unused: &str) -> ResourceEntry<ProviderKey> {
        let json = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-upstream","api_base":"{api_base_unused}","provider":"openai","adapter":"openai"}}"#
        );
        let pk: ProviderKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    fn apikey_entry(plaintext: &str, allowed_routes: Option<&[&str]>) -> ResourceEntry<ApiKey> {
        let routes = match allowed_routes {
            Some(r) => format!(
                r#", "allowed_routes": {}"#,
                serde_json::to_string(r).unwrap()
            ),
            None => String::new(),
        };
        let json = format!(
            r#"{{"key_hash":"{}","allowed_models":["*"]{routes}}}"#,
            ApiKey::hash_bearer(plaintext)
        );
        let k: ApiKey = serde_json::from_str(&json).unwrap();
        ResourceEntry::new("k-1", k, 1)
    }

    fn route_entry(id: &str, json: serde_json::Value) -> ResourceEntry<PassthroughRoute> {
        let r: PassthroughRoute = serde_json::from_value(json).unwrap();
        ResourceEntry::new(id, r, 1)
    }

    fn build_app(snap: AisixSnapshot) -> axum::Router {
        let hub = Arc::new(Hub::new());
        let handle = SnapshotHandle::new(snap);
        crate::build_router(crate::ProxyState::new(handle, hub, &cfg()).without_cache())
    }

    /// The `/passthrough/*` namespace carries no special case: with no
    /// route claiming the path it is an ordinary router miss — a bare 404
    /// with an empty body, like any other unmatched path.
    #[tokio::test]
    async fn unclaimed_passthrough_path_takes_the_plain_404() {
        let app = build_app(AisixSnapshot::new());
        let req = Request::builder()
            .method("POST")
            .uri("/passthrough/openai/v1/chat/completions")
            .header("authorization", "Bearer whatever")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert!(
            bytes.is_empty(),
            "the miss path carries no error envelope, got {:?}",
            String::from_utf8_lossy(&bytes)
        );
    }

    #[tokio::test]
    async fn unmatched_paths_keep_the_plain_404() {
        let app = build_app(AisixSnapshot::new());
        let req = Request::builder()
            .method("GET")
            .uri("/definitely/not/a/route")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    fn inject_route(target: &str) -> ResourceEntry<PassthroughRoute> {
        route_entry(
            "route-1",
            serde_json::json!({
                "name": "openai-tunnel",
                "path_prefix": "/passthrough/openai",
                "target_url": target,
                "provider_key_id": PK_ID
            }),
        )
    }

    #[tokio::test]
    async fn inject_route_replaces_caller_auth_with_provider_key() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .and(wm_path("/v1/models"))
            .and(wiremock::matchers::header(
                "authorization",
                "Bearer sk-upstream",
            ))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"object": "list", "data": []})),
            )
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry("http://unused"));
        snap.apikeys.insert(apikey_entry("sk-caller", Some(&["*"])));
        snap.passthrough_routes
            .insert(inject_route(&upstream.uri()));
        let app = build_app(snap);

        let req = Request::builder()
            .method("GET")
            .uri("/passthrough/openai/v1/models")
            .header("authorization", "Bearer sk-caller")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // The caller's own Authorization must not have reached upstream.
        let received = &upstream.received_requests().await.unwrap()[0];
        let auth_values: Vec<_> = received.headers.get_all("authorization").iter().collect();
        assert_eq!(auth_values.len(), 1);
    }

    #[tokio::test]
    async fn key_without_route_grant_is_403() {
        let upstream = MockServer::builder().start().await;
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry("http://unused"));
        snap.apikeys.insert(apikey_entry("sk-caller", None));
        snap.passthrough_routes
            .insert(inject_route(&upstream.uri()));
        let app = build_app(snap);

        let req = Request::builder()
            .method("GET")
            .uri("/passthrough/openai/v1/models")
            .header("authorization", "Bearer sk-caller")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "permission_denied");
    }

    #[tokio::test]
    async fn unauthenticated_route_request_is_401() {
        let upstream = MockServer::builder().start().await;
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry("http://unused"));
        snap.passthrough_routes
            .insert(inject_route(&upstream.uri()));
        let app = build_app(snap);

        let req = Request::builder()
            .method("GET")
            .uri("/passthrough/openai/v1/models")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    /// The forward-proxy shadowing case: a host-matched request whose path
    /// collides with a typed gateway route must be served by the
    /// passthrough route, not the typed handler.
    #[tokio::test]
    async fn host_match_wins_over_typed_route_on_colliding_path() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"routed": "byo"})),
            )
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.apikeys.insert(apikey_entry("sk-caller", Some(&["*"])));
        // forward_client + header_key: Authorization belongs to the caller
        // and must reach upstream verbatim.
        snap.passthrough_routes.insert(route_entry(
            "route-h",
            serde_json::json!({
                "name": "byo-host",
                "hosts": ["ai.example.com"],
                "target_url": upstream.uri(),
                "auth_mode": "header_key",
                "auth_header_name": "x-aisix-api-key",
                "credential_mode": "forward_client"
            }),
        ));
        let app = build_app(snap);

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("host", "ai.example.com")
            .header("authorization", "Bearer employee-official-token")
            .header("x-aisix-api-key", "sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(r#"{"model":"gpt-4o"}"#))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["routed"], "byo", "typed chat handler must not serve this");

        // BYO: the employee credential reached upstream verbatim; the
        // gateway's side-channel header did not.
        let received = &upstream.received_requests().await.unwrap()[0];
        assert_eq!(
            received.headers.get("authorization").unwrap(),
            "Bearer employee-official-token"
        );
        assert!(received.headers.get("x-aisix-api-key").is_none());
    }

    #[tokio::test]
    async fn disabled_route_does_not_match() {
        let upstream = MockServer::builder().start().await;
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry("http://unused"));
        snap.apikeys.insert(apikey_entry("sk-caller", Some(&["*"])));
        let mut json = serde_json::json!({
            "name": "openai-tunnel",
            "path_prefix": "/passthrough/openai",
            "target_url": upstream.uri(),
            "provider_key_id": PK_ID,
            "enabled": false
        });
        json["enabled"] = serde_json::Value::Bool(false);
        snap.passthrough_routes.insert(route_entry("route-1", json));
        let app = build_app(snap);

        let req = Request::builder()
            .method("GET")
            .uri("/passthrough/openai/v1/models")
            .header("authorization", "Bearer sk-caller")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        // Disabled → no match → the ordinary router miss.
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn anonymous_route_fails_closed_when_source_ip_is_unresolvable() {
        let upstream = MockServer::builder().start().await;
        let snap = AisixSnapshot::new();
        snap.apikeys.insert(apikey_entry("sk-anon", Some(&["*"])));
        snap.passthrough_routes.insert(route_entry(
            "route-a",
            serde_json::json!({
                "name": "anon",
                "path_prefix": "/anon",
                "target_url": upstream.uri(),
                "auth_mode": "anonymous",
                "anonymous_key_id": "k-1",
                "source_cidrs": ["0.0.0.0/0"],
                "credential_mode": "forward_client"
            }),
        ));
        let app = build_app(snap);

        // In-process requests resolve no client socket; an unparseable
        // source must never satisfy the CIDR gate.
        let req = Request::builder()
            .method("GET")
            .uri("/anon/x")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    // ---- pure helpers ----

    /// A small splitter cap, and a text well past any single frame's norm.
    const TEST_FRAME_BYTES: usize = 1024 * 1024;
    const LARGE_TEXT_BYTES: usize = 512 * 1024;

    #[test]
    fn path_prefix_matches_on_segment_boundary_only() {
        assert!(path_under_prefix("/copilot", "/copilot"));
        assert!(path_under_prefix("/copilot/chat", "/copilot"));
        assert!(!path_under_prefix("/copilotx", "/copilot"));
    }

    #[test]
    fn joined_target_url_stays_under_its_configured_path() {
        let joined = join_target_url(
            "https://upstream.example/provider/v1",
            "models",
            Some("limit=3"),
        )
        .unwrap();
        assert_eq!(
            joined,
            "https://upstream.example/provider/v1/models?limit=3"
        );

        let joined = join_target_url(
            "https://upstream.example/provider/v1?fixed=1",
            "models",
            Some("limit=3"),
        )
        .unwrap();
        assert_eq!(
            joined,
            "https://upstream.example/provider/v1/models?fixed=1&limit=3"
        );
        assert_eq!(
            strip_redundant_version_segment(
                "https://upstream.example/provider/v1?fixed=1",
                "v1/models",
            ),
            "models"
        );

        assert!(
            join_target_url(
                "https://upstream.example/provider/v1?tenant=operator",
                "models",
                Some("tenant=caller"),
            )
            .is_err(),
            "a caller must not override an operator-owned query key"
        );
        assert!(
            join_target_url(
                "https://upstream.example/provider/v1?tenant=operator",
                "models",
                Some("%74enant=caller"),
            )
            .is_err(),
            "encoded query keys must not bypass the operator-owned key"
        );
        assert!(
            join_target_url(
                "https://upstream.example/provider/v1?tenant=operator",
                "models",
                Some("%2574enant=caller"),
            )
            .is_err(),
            "nested-encoded query keys must not bypass the operator-owned key"
        );
        assert!(
            join_target_url(
                "https://upstream.example/provider/v1?tenant=operator",
                "models",
                Some("safe=1%26tenant%3Dcaller"),
            )
            .is_err(),
            "an encoded query delimiter must not recreate an operator-owned key"
        );
        assert!(
            join_target_url(
                "https://upstream.example/provider/v1?tenant=operator",
                "models",
                Some("safe=1%2526tenant%253Dcaller"),
            )
            .is_err(),
            "a nested-encoded query delimiter must not recreate an operator-owned key"
        );
        for query in [
            "+tenant=caller",
            "%20tenant=caller",
            "%2520tenant=caller",
            "tenant%00suffix=caller",
            "tenant%2500suffix=caller",
        ] {
            assert!(
                join_target_url(
                    "https://upstream.example/provider/v1?tenant=operator",
                    "models",
                    Some(query),
                )
                .is_err(),
                "{query} must not bypass an operator-owned key through PHP-style form-key registration"
            );
        }
        for query in [
            "safe=1;tenant=caller",
            "safe=1%3Btenant%3Dcaller",
            "safe=1%253Btenant%253Dcaller",
        ] {
            assert!(
                join_target_url(
                    "https://upstream.example/provider/v1?tenant=operator",
                    "models",
                    Some(query),
                )
                .is_err(),
                "{query} must not recreate an operator-owned key through a semicolon delimiter"
            );
        }
        for query in [
            "tenant.id=caller",
            "tenant%2Eid=caller",
            "tenant%252Eid=caller",
            "tenant+id=caller",
            "tenant%20id=caller",
        ] {
            assert!(
                join_target_url(
                    "https://upstream.example/provider/v1?tenant_id=operator",
                    "models",
                    Some(query),
                )
                .is_err(),
                "{query} must not bypass an operator-owned key through form-key normalization"
            );
        }
        assert!(
            join_target_url(
                "https://upstream.example/provider/v1?tenant=operator",
                "models",
                Some("tenant%5Brole%5D=caller"),
            )
            .is_err(),
            "a bracketed caller key must not bypass its operator-owned base key"
        );

        // Test raw, percent-encoded, and encoded-separator spellings. The
        // gateway must reject them before a ProviderKey can be sent outside
        // the route's configured target path.
        for remainder in [
            "../models",
            "%2e%2e/models",
            "%2E%2E/models",
            ".%2e/models",
            "%2e./models",
            "%2e%2e%2fmodels",
            "%2e%2e%5cmodels",
            "%252e%252e/models",
            "%252e%252e%252fmodels",
            "%252e%252e%255cmodels",
            "..;ignored/models",
            "%2e%2e%3bignored/models",
            "%252e%252e%253bignored/models",
            "%2e%2e%3bignored/%2e%2e%3bignored/admin",
        ] {
            assert!(
                join_target_url("https://upstream.example/provider/v1", remainder, None).is_err(),
                "{remainder} must not escape the configured target URL path"
            );
        }
    }

    #[tokio::test]
    async fn unsafe_remainder_is_rejected_before_contacting_the_upstream() {
        let upstream = MockServer::builder().start().await;
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry("http://unused"));
        snap.apikeys.insert(apikey_entry("sk-caller", Some(&["*"])));
        snap.passthrough_routes
            .insert(inject_route(&format!("{}/provider/v1", upstream.uri())));
        let app = build_app(snap);

        for remainder in [
            "../models",
            "%2e%2e/models",
            "%2e%2e%2fmodels",
            "%252e%252e/models",
            "%252e%252e%252fmodels",
        ] {
            let req = Request::builder()
                .method("GET")
                .uri(format!("/passthrough/openai/{remainder}"))
                .header("authorization", "Bearer sk-caller")
                .body(axum::body::Body::empty())
                .unwrap();
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{remainder}");
        }
        assert!(
            upstream.received_requests().await.unwrap().is_empty(),
            "an invalid joined path must not send the ProviderKey upstream"
        );
    }

    #[test]
    fn inbound_host_strips_port_and_lowercases() {
        let req = Request::builder()
            .uri("/x")
            .header("host", "API.Example.COM:8443")
            .body(axum::body::Body::empty())
            .unwrap();
        assert_eq!(inbound_host(&req).as_deref(), Some("api.example.com"));
    }

    fn preserve_host_route(hosts: serde_json::Value) -> ResourceEntry<PassthroughRoute> {
        route_entry(
            "route-preserve",
            serde_json::json!({
                "name": "preserve",
                "hosts": hosts,
                "preserve_host": true,
                "auth_mode": "header_key",
                "auth_header_name": "x-aisix-api-key",
                "credential_mode": "forward_client"
            }),
        )
    }

    #[test]
    fn preserved_host_base_requires_the_url_to_keep_the_matched_host() {
        let entry = preserve_host_route(serde_json::json!([
            "*.example.com",
            "2130706433",
            "0x7f000001",
            "127.1"
        ]));
        let route = &entry.value;
        assert_eq!(
            preserved_host_base(route, "proxy.example.com").unwrap(),
            "https://proxy.example.com"
        );
        for host in [
            // URL parsing turns these numeric forms into 127.0.0.1.
            "2130706433",
            "0x7f000001",
            "127.1",
            // Never produced by `inbound_host`, but must not slip through.
            "localhost:1\\.example.com",
            "other.test#.example.com",
            "other.test@proxy.example.com",
            "proxy.example.com:8443",
            "other.test",
        ] {
            let err = preserved_host_base(route, host).unwrap_err();
            assert_eq!(err.status(), StatusCode::BAD_REQUEST, "{host:?}");
        }
    }

    #[tokio::test]
    async fn preserve_host_rejects_a_host_the_url_parser_rewrites() {
        let snap = AisixSnapshot::new();
        snap.apikeys.insert(apikey_entry("sk-caller", Some(&["*"])));
        snap.passthrough_routes
            .insert(preserve_host_route(serde_json::json!(["2130706433"])));
        let app = build_app(snap);

        let req = Request::builder()
            .method("GET")
            .uri("/v1/models")
            .header("host", "2130706433")
            .header("x-aisix-api-key", "sk-caller")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        assert!(
            std::str::from_utf8(&body)
                .unwrap()
                .contains("cannot use the request host as its upstream"),
            "{body:?}"
        );
    }

    #[tokio::test]
    async fn wildcard_preserve_host_ignores_hosts_outside_the_name_charset() {
        for host in [
            "localhost:1\\.example.com",
            "localhost:1/.example.com",
            "localhost:1?.example.com",
            "localhost:1#.example.com",
            "user@x.example.com",
            "127%2e0%2e0%2e1.example.com",
            "a b.example.com",
        ] {
            let snap = AisixSnapshot::new();
            snap.apikeys.insert(apikey_entry("sk-caller", Some(&["*"])));
            snap.passthrough_routes
                .insert(preserve_host_route(serde_json::json!(["*.example.com"])));
            let app = build_app(snap);

            let req = Request::builder()
                .method("GET")
                .uri("/host-check")
                .header("host", host)
                .header("x-aisix-api-key", "sk-caller")
                .body(axum::body::Body::empty())
                .unwrap();
            let resp = app.oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{host:?}");
        }
    }

    #[test]
    fn longest_prefix_and_host_specificity_win() {
        let snap = AisixSnapshot::new();
        let mk = |id: &str, json: serde_json::Value| {
            snap.passthrough_routes.insert(route_entry(id, json))
        };
        mk(
            "r-short",
            serde_json::json!({"name":"short","path_prefix":"/p","target_url":"http://a","provider_key_id":"pk"}),
        );
        mk(
            "r-long",
            serde_json::json!({"name":"long","path_prefix":"/p/deep","target_url":"http://b","provider_key_id":"pk"}),
        );
        mk(
            "r-host",
            serde_json::json!({"name":"hosty","hosts":["h.example"],"target_url":"http://c","provider_key_id":"pk"}),
        );

        let m = match_route(&snap, None, "/p/deep/x").unwrap();
        assert_eq!(m.entry.value.name, "long");
        assert_eq!(m.remainder, "/x");
        assert!(m.prefix_matched);

        // Host match beats any path-only match.
        let m = match_route(&snap, Some("h.example"), "/p/deep/x").unwrap();
        assert_eq!(m.entry.value.name, "hosty");
        assert_eq!(m.remainder, "/p/deep/x");
        assert!(!m.prefix_matched);

        // A preserve_host route narrowed by a prefix relays the WHOLE path:
        // the prefix is a match condition on an upstream that owns its own
        // path space, not a gateway mount point. GitHub Copilot's CLI needs
        // this — its MCP server answers on /mcp/readonly of the same host it
        // serves chat from, and a stripped "/readonly" 404s.
        mk(
            "r-mirror",
            serde_json::json!({
                "name":"mirror","hosts":["m.example"],"path_prefix":"/mcp",
                "preserve_host":true,"credential_mode":"forward_client"
            }),
        );
        let m = match_route(&snap, Some("m.example"), "/mcp/readonly").unwrap();
        assert_eq!(m.entry.value.name, "mirror");
        assert_eq!(m.remainder, "/mcp/readonly");
        assert!(
            !m.prefix_matched,
            "a mirrored path is never version-deduped"
        );
    }

    #[test]
    fn a_route_naming_the_host_wins_over_a_wildcard() {
        let snap = AisixSnapshot::new();
        for (id, name, hosts, prefix) in [
            ("a", "wild", "*.example.com", None),
            ("b", "named", "API.example.com", None),
            ("c", "wild-mcp", "*.example.com", Some("/mcp")),
        ] {
            snap.passthrough_routes.insert(route_entry(
                id,
                serde_json::json!({"name": name, "hosts": [hosts], "path_prefix": prefix,
                    "target_url": "http://a", "provider_key_id": "pk"}),
            ));
        }
        for (host, path, served) in [
            ("api.example.com", "/v1/x", "named"),
            ("web.example.com", "/v1/x", "wild"),
            ("api.example.com", "/mcp/x", "wild-mcp"),
        ] {
            let matched = match_route(&snap, Some(host), path).unwrap();
            assert_eq!(matched.entry.value.name, served, "{host}{path}");
        }
    }

    #[test]
    fn a_slash_at_the_end_of_a_path_prefix_is_not_part_of_it() {
        let snap = AisixSnapshot::new();
        for (id, name, hosts, prefix) in [
            ("a", "short", None, "/p"),
            ("b", "slashed", None, "/p/openai/"),
            ("c", "whole-host", Some(["h.example"]), "/"),
        ] {
            snap.passthrough_routes.insert(route_entry(
                id,
                serde_json::json!({"name": name, "hosts": hosts, "path_prefix": prefix,
                    "target_url": "http://a/v1", "provider_key_id": "pk"}),
            ));
        }
        for (host, path, served, remainder) in [
            (None, "/p/openai/files", "slashed", "/files"),
            (None, "/p/openai/v1/files", "slashed", "/v1/files"),
            (None, "/p/openai", "slashed", ""),
            (None, "/p/openaix", "short", "/openaix"),
            (Some("h.example"), "/v1/files", "whole-host", "/v1/files"),
        ] {
            let matched = match_route(&snap, host, path).unwrap();
            assert_eq!(matched.entry.value.name, served, "{path}");
            assert_eq!(matched.remainder, remainder, "{path}");
        }
        assert!(match_route(&snap, None, "/elsewhere").is_none());
    }

    /// Several upstreams name the tool in every argument delta: the name is
    /// scanned once, however many frames repeat it.
    #[test]
    fn a_tool_name_repeated_in_every_delta_is_kept_once() {
        let mut kept = Vec::new();
        for i in 0..50 {
            let frame = format!(
                "data: {}\n\n",
                serde_json::json!({"choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "function": {"name": "lookup", "arguments": i.to_string()}}
                ]}}]})
            );
            let text = stream_guardrail_text(
                PassthroughProtocol::OpenaiChat,
                frame.as_bytes(),
                String::new(),
            );
            append_stream_guardrail_text(
                &mut Vec::new(),
                &mut Vec::new(),
                &mut kept,
                &mut Vec::new(),
                &text,
            );
        }
        assert_eq!(kept, ["lookup"]);
    }

    #[test]
    fn sse_splitter_emits_complete_frames_and_keeps_partials() {
        let mut s = SseFrameSplitter::with_max_frame_bytes(TEST_FRAME_BYTES);
        let frames = s.push(b"data: a\n\ndata: b\n\ndata: par");
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].bytes, b"data: a\n\n");
        assert!(!frames[0].overflowed);
        let frames = s.push(b"tial\n\n");
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].bytes, b"data: partial\n\n");
        assert!(!frames[0].overflowed);
        assert!(s.take_rest().is_empty());
        // CRLF boundaries too.
        let mut s = SseFrameSplitter::with_max_frame_bytes(TEST_FRAME_BYTES);
        let frames = s.push(b"data: x\r\n\r\nrest");
        assert_eq!(frames.len(), 1);
        assert_eq!(s.take_rest(), b"rest");
    }

    #[test]
    fn sse_splitter_and_usage_label_read_cr_framing() {
        let frame = b"event: token_usage\rdata: {\"prompt_tokens\":3,\"completion_tokens\":4}\r\r";
        let mut s = SseFrameSplitter::with_max_frame_bytes(TEST_FRAME_BYTES);
        let frames = s.push(&[&frame[..], b"data: next"].concat());
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].bytes, frame);
        assert!(!frames[0].overflowed);
        assert_eq!(s.take_rest(), b"data: next");
        assert!(is_usage_labelled_frame(frame));
        let (_, usage) = frame_delta(PassthroughProtocol::Raw, frame);
        assert!(usage.is_some(), "a CR-framed usage report is read");
    }

    #[test]
    fn frame_in_band_error_reads_the_protocol_s_own_failure_events() {
        let in_band = |protocol, frame: &[u8]| {
            let event = frame_event(PassthroughProtocol::OpenaiChat, Metering::Chat, frame);
            frame_in_band_error(protocol, &event.unwrap())
        };
        let anthropic = b"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\"}}\n\n";
        let err = in_band(PassthroughProtocol::OpenaiChat, anthropic).unwrap();
        // Anthropic documents 529 for overloaded; not a 4xx, so it maps to 502.
        assert_eq!(err.http_status(), 502);
        let openai =
            br#"data: {"error":{"message":"slow down","type":"rate_limit_error","code":429}}

"#;
        let err = in_band(PassthroughProtocol::OpenaiCompletions, openai).unwrap();
        assert_eq!(err.http_status(), 429);
        let responses = br#"data: {"type":"response.failed","response":{"error":{"code":"server_error","message":"x"}}}

"#;
        assert!(in_band(PassthroughProtocol::OpenaiResponses, responses).is_some());
        let nested = br#"event: error
data: {"type":"error","error":{"type":"server_error","code":null,"message":"nested boom","param":null}}

"#;
        let err = in_band(PassthroughProtocol::OpenaiResponses, nested).unwrap();
        assert!(err.to_string().contains("nested boom"), "{err}");
        // An opaque stream is never read for one, and ordinary frames are not one.
        assert!(in_band(PassthroughProtocol::Raw, openai).is_none());
        let delta = br#"data: {"choices":[{"delta":{"content":"hel"}}]}

"#;
        assert!(in_band(PassthroughProtocol::OpenaiChat, delta).is_none());
    }

    /// A passthrough route records the served tier under the metered
    /// protocol's rule, buffered and streamed alike.
    #[test]
    fn passthrough_reads_the_served_tier_per_protocol() {
        let tier = |m: Metering, body: serde_json::Value| {
            use futures::FutureExt;
            observe_buffered_response(m, body.to_string().as_bytes(), None)
                .now_or_never()
                .unwrap()
                .record
                .service_tier
        };
        assert_eq!(
            tier(
                Metering::Chat,
                serde_json::json!({
                    "object": "chat.completion", "choices": [], "service_tier": "priority",
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}
                })
            )
            .as_deref(),
            Some("priority")
        );
        assert_eq!(
            tier(
                Metering::Anthropic,
                serde_json::json!({
                    "type": "message", "role": "assistant", "content": [],
                    "usage": {"input_tokens": 1, "output_tokens": 1,
                              "service_tier": "standard", "speed": "fast"}
                })
            )
            .as_deref(),
            Some("fast")
        );
        assert_eq!(
            tier(
                Metering::Responses,
                serde_json::json!({
                    "object": "response", "output": [], "service_tier": "flex",
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                })
            )
            .as_deref(),
            Some("flex")
        );
        assert_eq!(
            tier(
                Metering::Chat,
                serde_json::json!({
                    "object": "chat.completion", "choices": [],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}
                })
            ),
            None
        );
        assert_eq!(
            tier(Metering::Opaque, serde_json::json!({"service_tier": "x"})),
            None
        );

        let frame_tier = |p: PassthroughProtocol, m: Metering, payload: serde_json::Value| {
            let mut record = StreamRecord::new(m, "", &Bytes::new());
            let frame = format!("data: {payload}\n\n");
            read_frame(p, m, frame.as_bytes(), Some(&payload), record.as_mut());
            record.unwrap().reader.settle(true, false).service_tier
        };
        let chat = PassthroughProtocol::OpenaiChat;
        assert_eq!(
            frame_tier(
                chat,
                Metering::Chat,
                serde_json::json!({
                    "choices": [{"delta": {"content": "hi"}}], "service_tier": "scale"
                })
            )
            .as_deref(),
            Some("scale")
        );
        assert_eq!(
            frame_tier(
                chat,
                Metering::Anthropic,
                serde_json::json!({
                    "type": "message_start",
                    "message": {"usage": {"input_tokens": 1, "service_tier": "priority"}}
                })
            )
            .as_deref(),
            Some("priority")
        );
        let responses = PassthroughProtocol::OpenaiResponses;
        // Only the terminal snapshot names the served tier.
        assert_eq!(
            frame_tier(
                responses,
                Metering::Responses,
                serde_json::json!({
                    "type": "response.created", "response": {"service_tier": "auto"}
                })
            ),
            None
        );
        assert_eq!(
            frame_tier(
                responses,
                Metering::Responses,
                serde_json::json!({
                    "type": "response.completed", "response": {"service_tier": "flex"}
                })
            )
            .as_deref(),
            Some("flex")
        );
    }

    #[test]
    fn frame_delta_extracts_chat_content_and_usage() {
        let frame = br#"data: {"choices":[{"delta":{"content":"hel"}}]}

"#;
        let (text, usage) = frame_delta(PassthroughProtocol::OpenaiChat, frame);
        assert_eq!(text, "hel");
        assert!(usage.is_none());

        let done = br#"data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3}}

"#;
        let (text, usage) = frame_delta(PassthroughProtocol::OpenaiChat, done);
        assert_eq!(text, "");
        assert_eq!(usage, Some(usage_dims(7, 3)));

        let fim = br#"data: {"choices":[{"text":"def "}]}

"#;
        let (text, _) = frame_delta(PassthroughProtocol::OpenaiCompletions, fim);
        assert_eq!(text, "def ");
    }

    /// The recorded total is the upstream's own: adopted from the first
    /// report, kept while every later report carries one, and dropped the
    /// moment one does not — a surviving partial value would be a number
    /// no upstream stated.
    #[test]
    fn merged_usage_keeps_a_total_only_while_every_report_carries_one() {
        let with = openai_chat_usage(
            &serde_json::json!({"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}),
        )
        .unwrap();
        let without = openai_chat_usage(&serde_json::json!({"completion_tokens": 5})).unwrap();
        assert_eq!(with.upstream_total_tokens, Some(10));
        assert_eq!(without.upstream_total_tokens, None);

        let mut acc = None;
        merge_usage(&mut acc, with);
        assert_eq!(acc.unwrap().upstream_total_tokens, Some(10));
        merge_usage(&mut acc, with);
        assert_eq!(acc.unwrap().upstream_total_tokens, Some(10));
        merge_usage(&mut acc, without);
        assert_eq!(acc.unwrap().upstream_total_tokens, None);
    }

    /// Each identified protocol's usage is read by that protocol's own
    /// parser, so one counter name never decides a meaning on its own:
    /// `cache_read_input_tokens` is additive beside Anthropic's
    /// `input_tokens` and a subset of an agent backend's whole-input
    /// `prompt_tokens`, and a spelling the identified parser does not read
    /// records nothing.
    #[test]
    fn each_protocol_s_usage_is_read_by_its_own_parser() {
        let bare = |usage: serde_json::Value| serde_json::json!({ "usage": usage }).to_string();
        let read =
            |m: Metering, usage: serde_json::Value| response_usage(m, bare(usage).as_bytes());

        // OpenAI chat: the cache hit is nested under `prompt_tokens_details`
        // and the reasoning count under `completion_tokens_details`.
        let openai = serde_json::json!({
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 80},
            "completion_tokens_details": {"reasoning_tokens": 12},
        });
        assert_eq!(
            read(Metering::Chat, openai.clone()),
            Some(PassthroughUsage {
                prompt_tokens: 100,
                completion_tokens: 20,
                cached_prompt_tokens: 80,
                reasoning_tokens: 12,
                ..Default::default()
            })
        );

        // Responses API: the `input`/`output` spelling.
        let responses = serde_json::json!({
            "input_tokens": 30,
            "output_tokens": 9,
            "input_tokens_details": {"cached_tokens": 25},
            "output_tokens_details": {"reasoning_tokens": 4},
        });
        assert_eq!(
            read(Metering::Responses, responses.clone()),
            Some(PassthroughUsage {
                prompt_tokens: 30,
                completion_tokens: 9,
                cached_prompt_tokens: 25,
                reasoning_tokens: 4,
                ..Default::default()
            })
        );

        // Anthropic: cache counters are separate, additive fields.
        let anthropic = serde_json::json!({
            "input_tokens": 11,
            "output_tokens": 5,
            "cache_creation_input_tokens": 300,
            "cache_read_input_tokens": 1200,
        });
        assert_eq!(
            read(Metering::Anthropic, anthropic),
            Some(PassthroughUsage {
                prompt_tokens: 11,
                completion_tokens: 5,
                cache_creation_tokens: 300,
                cache_read_tokens: 1200,
                ..Default::default()
            })
        );

        // DeepSeek reports the cache hit flat, and a ZEROED nested detail
        // must not mask it (the typed OpenAI reader's precedence).
        let deepseek = serde_json::json!({
            "prompt_tokens": 40,
            "completion_tokens": 6,
            "prompt_tokens_details": {"cached_tokens": 0},
            "prompt_cache_hit_tokens": 32,
        });
        assert_eq!(
            read(Metering::Chat, deepseek).unwrap().cached_prompt_tokens,
            32
        );

        // A spelling the identified protocol does not use records nothing,
        // rather than being read as if it were that protocol's.
        assert_eq!(read(Metering::Chat, responses), None);
        assert_eq!(read(Metering::Responses, openai), None);

        // The agent-backend report: whole-input `prompt_tokens`, so both
        // Anthropic-named cache counters are subsets of it.
        let agent = serde_json::json!({
            "prompt_tokens": 14603,
            "completion_tokens": 8,
            "total_tokens": 14611,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 14272,
            "reasoning_tokens": 8,
        });
        assert_eq!(
            agent_token_usage(&agent),
            Some(PassthroughUsage {
                prompt_tokens: 14603,
                completion_tokens: 8,
                cached_prompt_tokens: 14272,
                cache_write_tokens: Some(0),
                reasoning_tokens: 8,
                upstream_total_tokens: Some(14611),
                ..Default::default()
            })
        );
        assert_eq!(agent_token_usage(&serde_json::json!({"disk": "80%"})), None);
    }

    #[test]
    fn anthropic_stream_reports_the_prompt_side_from_message_start() {
        // Anthropic splits usage across two frames: `message_start` carries
        // the input + cache counters, the terminal `message_delta` only the
        // output ones. Reading the top level alone loses the prompt side.
        let start = br#"data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":12,"cache_creation_input_tokens":300,"cache_read_input_tokens":1200}}}

"#;
        let (_, start_usage) = frame_delta(PassthroughProtocol::OpenaiChat, start);
        let start_usage = start_usage.expect("message_start must report usage");
        assert_eq!(start_usage.prompt_tokens, 12);
        assert_eq!(start_usage.cache_creation_tokens, 300);
        assert_eq!(start_usage.cache_read_tokens, 1200);

        let delta = br#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}

"#;
        let (_, delta_usage) = frame_delta(PassthroughProtocol::OpenaiChat, delta);
        let mut acc = start_usage;
        acc.merge(delta_usage.expect("message_delta must report usage"));
        // The later, partial report EXTENDS the record instead of
        // truncating the prompt side to zero.
        assert_eq!(
            acc,
            PassthroughUsage {
                prompt_tokens: 12,
                completion_tokens: 7,
                cache_creation_tokens: 300,
                cache_read_tokens: 1200,
                ..Default::default()
            }
        );

        // The nested read is gated on the event type: a `message` object on
        // any other frame is not a usage report.
        let other = br#"data: {"type":"conversation","message":{"usage":{"input_tokens":999}}}

"#;
        assert_eq!(frame_delta(PassthroughProtocol::OpenaiChat, other).1, None);
    }

    /// A frame's payload is ALL of its `data:` lines joined with `\n`
    /// (WHATWG SSE). Parsing each line on its own turns one document into
    /// N unparseable fragments, so the frame's usage went unread and — on
    /// a `Raw` stream — its JSON source text was pushed into the guardrail
    /// scan instead of its values.
    #[test]
    fn a_payload_spread_over_several_data_lines_is_read_as_one_document() {
        let frame = b"event: message_delta\ndata: {\"type\":\"message_delta\",\ndata: \"usage\":{\"output_tokens\":7,\"input_tokens\":12}}\n\n";
        let (_, usage) = frame_delta(PassthroughProtocol::OpenaiChat, frame);
        assert_eq!(
            usage,
            Some(PassthroughUsage {
                prompt_tokens: 12,
                completion_tokens: 7,
                ..Default::default()
            }),
        );

        // The `Raw` scan text is the payload's VALUES for a document that
        // parses — never the raw JSON source, which is what a per-line read
        // fell back to for each fragment.
        let (text, _) = frame_delta(PassthroughProtocol::Raw, frame);
        assert_eq!(text, "message_delta");
    }

    /// Framing varies per ENDPOINT, not per vendor: on one host
    /// `/v1/audio/transcriptions` streams pure CRLF with `\r\n\r\n`
    /// separators and no `event:` lines while `/v1/responses` on the same
    /// host is pure LF. The `\r` belongs to the framing and must reach
    /// neither the parser nor the scan text.
    #[test]
    fn a_crlf_framed_frame_reads_the_same_as_its_lf_twin() {
        let crlf = b"data: {\"usage\":{\"prompt_tokens\":26,\"completion_tokens\":4}}\r\n\r\n";
        let lf = b"data: {\"usage\":{\"prompt_tokens\":26,\"completion_tokens\":4}}\n\n";
        for protocol in [PassthroughProtocol::Raw, PassthroughProtocol::OpenaiChat] {
            assert_eq!(frame_delta(protocol, crlf), frame_delta(protocol, lf));
        }
        assert_eq!(
            frame_delta(PassthroughProtocol::OpenaiChat, crlf).1,
            Some(usage_dims(26, 4)),
        );
        // …and the frame splitter agrees about where such a frame ends.
        let mut splitter = SseFrameSplitter::with_max_frame_bytes(TEST_FRAME_BYTES);
        let frames = splitter.push(crlf);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].bytes, crlf);
        assert!(!frames[0].overflowed);
    }

    /// A comment-only frame — the keepalive some relays emit while the
    /// upstream thinks — carries no `data:` line at all. It must contribute
    /// no usage and no scan text on every protocol, rather than being read
    /// as an empty or unparseable payload.
    #[test]
    fn a_comment_only_frame_contributes_nothing() {
        for frame in [
            &b": OPENROUTER PROCESSING\n\n"[..],
            &b": OPENROUTER PROCESSING\r\n\r\n"[..],
            &b": keep-alive\nevent: ping\n\n"[..],
        ] {
            for protocol in [
                PassthroughProtocol::Raw,
                PassthroughProtocol::OpenaiChat,
                PassthroughProtocol::OpenaiCompletions,
                PassthroughProtocol::OpenaiResponses,
            ] {
                assert_eq!(
                    frame_delta(protocol, frame),
                    (String::new(), None),
                    "{protocol:?} on {:?}",
                    String::from_utf8_lossy(frame),
                );
            }
        }
    }

    /// A frame whose joined payload does not parse is still FORWARDED to
    /// the client, so producing no scan text for it is a way past an output
    /// block rule. Every protocol falls back to the raw payload text — the
    /// worst case is a false positive, while the alternative is a bypass.
    #[test]
    fn an_unparseable_payload_still_yields_scan_text_on_every_protocol() {
        // Two independent JSON documents on two `data:` lines: joined per
        // the SSE spec this is one unparseable payload, and per-line parsing
        // used to catch it only incidentally.
        let frame = b"data: {\"choices\":[{\"delta\":{\"content\":\"BLOCKME\"}}]}\ndata: {\"choices\":[]}\n\n";
        for protocol in [
            PassthroughProtocol::Raw,
            PassthroughProtocol::OpenaiChat,
            PassthroughProtocol::OpenaiCompletions,
            PassthroughProtocol::OpenaiResponses,
        ] {
            let (text, _) = frame_delta(protocol, frame);
            assert!(
                text.contains("BLOCKME"),
                "{protocol:?} must still offer the forwarded bytes to the scan, got {text:?}",
            );
        }

        let anthropic = b"data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"\\u0042LOCKME\"}}\n\n";
        assert!(
            !frame_guardrail_text(PassthroughProtocol::OpenaiChat, anthropic).contains("BLOCKME")
        );
    }

    /// The `[DONE]` sentinel is not content, on either framing. A stream
    /// that omits it entirely — OpenAI's Responses API sends none — is the
    /// ordinary case, so nothing may depend on having seen one.
    #[test]
    fn the_done_sentinel_contributes_nothing_on_either_framing() {
        for frame in [&b"data: [DONE]\n\n"[..], &b"data: [DONE]\r\n\r\n"[..]] {
            assert_eq!(
                frame_delta(PassthroughProtocol::Raw, frame),
                (String::new(), None),
            );
        }
    }

    /// Reasoning replayed by the caller is REQUEST text and is scanned; the
    /// same field on a buffered RESPONSE is generated reasoning and is out
    /// of the output-guardrail scope. One helper, two answers.
    #[test]
    fn replayed_reasoning_is_request_scan_text_and_not_response_scan_text() {
        let msg = serde_json::json!({
            "role": "assistant",
            "content": "visible",
            "reasoning_content": "hidden reasoning payload",
        });
        assert!(message_scan_text(&msg, true).contains("hidden reasoning payload"));
        assert!(!message_scan_text(&msg, false).contains("hidden reasoning payload"));
        assert!(message_scan_text(&msg, false).contains("visible"));
    }

    #[test]
    fn opaque_stream_reads_flat_usage_only_from_a_labelled_frame() {
        // An agent backend reached through a forward-proxy route has no
        // recognisable envelope, and reports usage on its own event as a
        // flat token object with no `usage` wrapper.
        let labelled = b"event:token_usage\ndata:{\"name\":\"\",\"prompt_tokens\":14603,\"completion_tokens\":8,\"cache_read_input_tokens\":14272,\"reasoning_tokens\":8}\n\n";
        let usage = frame_delta(PassthroughProtocol::Raw, labelled)
            .1
            .expect("a server-labelled usage frame must report usage");
        assert_eq!(usage.prompt_tokens, 14603);
        assert_eq!(usage.completion_tokens, 8);
        // A subset of the whole-input prompt, not an additive cache read.
        assert_eq!(usage.cached_prompt_tokens, 14272);
        assert_eq!(usage.cache_read_tokens, 0);
        assert_eq!(usage.reasoning_tokens, 8);

        // The same flat shape on a frame the server did NOT name a usage
        // report mints nothing: an opaque stream has no envelope to
        // authenticate token-shaped fields against.
        let unlabelled = b"event:history\ndata:{\"prompt_tokens\":99,\"completion_tokens\":9}\n\n";
        assert_eq!(frame_delta(PassthroughProtocol::Raw, unlabelled).1, None);

        // The flat allowance is Raw-only — a detected envelope keeps
        // reading usage from its own shape.
        assert_eq!(
            frame_delta(PassthroughProtocol::OpenaiChat, labelled).1,
            None
        );

        // Nor does a `usage` object on an unidentified stream: no protocol
        // says which accounting its counters follow.
        let wrapped =
            b"event:done\ndata:{\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2}}\n\n";
        assert_eq!(frame_delta(PassthroughProtocol::Raw, wrapped).1, None);
    }

    #[test]
    fn buffered_opaque_responses_report_only_a_top_level_openai_usage() {
        let usage = |usage: serde_json::Value| {
            let body = serde_json::json!({ "usage": usage }).to_string();
            usage_for(
                PassthroughProtocol::Raw,
                Some(RawUsageShape::Json),
                body.as_bytes(),
            )
        };
        assert_eq!(
            usage(serde_json::json!({
                "prompt_tokens": 99, "completion_tokens": 9, "total_tokens": 108,
                "prompt_tokens_details": {"cached_tokens": 64},
                "completion_tokens_details": {"reasoning_tokens": 5},
            })),
            Some(PassthroughUsage {
                cached_prompt_tokens: 64,
                reasoning_tokens: 5,
                upstream_total_tokens: Some(108),
                ..usage_dims(99, 9)
            })
        );
        assert_eq!(
            usage(serde_json::json!({"total_tokens": 7})),
            Some(PassthroughUsage {
                upstream_total_tokens: Some(7),
                ..usage_dims(7, 0)
            })
        );
        for ambiguous in [
            serde_json::json!({"input_tokens": 99, "output_tokens": 9}),
            serde_json::json!({"input_tokens": 99, "output_tokens": 9, "total_tokens": 108}),
            serde_json::json!({"prompt_cache_hit_tokens": 4}),
            serde_json::json!({"total_tokens": "7"}),
            serde_json::json!({"audio_seconds": 12}),
            serde_json::json!(12),
        ] {
            assert_eq!(usage(ambiguous.clone()), None, "{ambiguous}");
        }

        // The no-phantom-tokens guarantee: a usage-shaped object somewhere in
        // a REST body is not a usage report, and an exchange that sent no
        // JSON is not probed.
        let rpc = br#"{"jsonrpc":"2.0","id":1,"result":{"usage":{"prompt_tokens":99}}}"#;
        assert_eq!(
            usage_for(PassthroughProtocol::Raw, Some(RawUsageShape::Json), rpc),
            None
        );
        let top_level = br#"{"usage":{"prompt_tokens":99,"completion_tokens":9}}"#;
        assert_eq!(usage_for(PassthroughProtocol::Raw, None, top_level), None);
    }

    #[test]
    fn usage_merge_is_field_wise_max() {
        let mut acc = PassthroughUsage {
            prompt_tokens: 10,
            completion_tokens: 4,
            cache_read_tokens: 100,
            ..Default::default()
        };
        // A repeat of a cumulative usage object, and a partial one, are both
        // harmless: no dimension ever regresses.
        acc.merge(PassthroughUsage {
            prompt_tokens: 10,
            completion_tokens: 9,
            reasoning_tokens: 3,
            ..Default::default()
        });
        assert_eq!(
            acc,
            PassthroughUsage {
                prompt_tokens: 10,
                completion_tokens: 9,
                reasoning_tokens: 3,
                cache_read_tokens: 100,
                ..Default::default()
            }
        );
    }

    #[test]
    fn guardrail_text_covers_tool_calls_on_both_hooks() {
        // A deny-listed string hidden in a tool call's arguments must be
        // scanned — a benign `content` beside it would otherwise make the
        // extraction non-empty and skip the raw-body fallback, letting the
        // request pass a check the typed endpoint enforces.
        let req = br#"{"model":"m","messages":[{"role":"assistant","content":"ok","tool_calls":[{"function":{"name":"run","arguments":"{\"cmd\":\"SECRET\"}"}}]}]}"#;
        let text = request_guardrail_text(PassthroughProtocol::OpenaiChat, req);
        assert!(text.contains("ok"), "content still scanned: {text}");
        assert!(
            text.contains("SECRET"),
            "tool-call arguments scanned: {text}"
        );

        let resp = br#"{"choices":[{"message":{"content":"sure","tool_calls":[{"function":{"name":"run","arguments":"{\"cmd\":\"SECRET\"}"}}]}}]}"#;
        let text = response_guardrail_text(PassthroughProtocol::OpenaiChat, resp);
        assert!(text.contains("sure"));
        assert!(text.contains("SECRET"), "tool-call output scanned: {text}");

        // A call's arguments are read by value; a caller's metadata value
        // named `arguments` is read as sent.
        let req = br#"{"model":"m","metadata":{"arguments":"true"},"messages":[{"role":"assistant","content":"ok","tool_calls":[{"function":{"name":"run","arguments":"{\"cmd\":\"\\u5317\"}"}}]}]}"#;
        let text = request_guardrail_text(PassthroughProtocol::OpenaiChat, req);
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines.contains(&"cmd") && lines.contains(&"北"), "{text}");
        assert!(
            !text.contains("metadata") && lines.contains(&"true"),
            "{text}"
        );
    }

    #[test]
    fn buffered_output_guardrail_uses_the_response_envelope_not_the_request_hint() {
        let cases = [
            (
                PassthroughProtocol::OpenaiChat,
                br#"{"output":[{"type":"message","content":[{"type":"output_text","text":"BLOCKME"},{"type":"output_image","image_url":"MEDIA_SENTINEL"}]}]}"#
                    .as_slice(),
            ),
            (
                PassthroughProtocol::OpenaiCompletions,
                br#"{"choices":[{"message":{"content":"BLOCKME","metadata":{"image":"MEDIA_SENTINEL"}}}]}"#
                    .as_slice(),
            ),
            (
                PassthroughProtocol::OpenaiResponses,
                br#"{"choices":[{"text":"BLOCKME","metadata":{"image":"MEDIA_SENTINEL"}}]}"#
                    .as_slice(),
            ),
        ];
        for (request_protocol, body) in cases {
            let text = try_buffered_response_guardrail_text(request_protocol, body)
                .expect("a known response envelope must select its visible output");
            assert!(text.contains("BLOCKME"), "{request_protocol:?}: {text:?}");
            assert!(
                !text.contains("MEDIA_SENTINEL"),
                "{request_protocol:?} must not fall back to opaque media: {text:?}"
            );
        }
    }

    #[test]
    fn buffered_chat_response_uses_object_to_resolve_legacy_text() {
        let text = try_buffered_response_guardrail_text(
            PassthroughProtocol::OpenaiCompletions,
            br#"{"object":"chat.completion","choices":[{"message":{"content":"BLOCKME"},"text":"legacy"}]}"#,
        )
        .expect("a Chat response label resolves its structured message over legacy text");
        assert!(text.contains("BLOCKME"), "{text:?}");
        assert!(!text.contains("legacy"), "{text:?}");

        let error = try_buffered_response_guardrail_text(
            PassthroughProtocol::OpenaiChat,
            br#"{"choices":[{"message":{"content":"safe"},"text":"BLOCKME"}]}"#,
        )
        .expect_err("mixed response carriers without a recognized label stay unevaluable");
        assert!(error.is_unevaluable(), "{error}");
    }

    #[test]
    fn buffered_typed_output_without_one_response_envelope_is_unevaluable() {
        for (request_protocol, body) in [
            (
                PassthroughProtocol::OpenaiCompletions,
                br#"{"object":"chat.completion","result":{"text":"BLOCKME"}}"#.as_slice(),
            ),
            (
                PassthroughProtocol::OpenaiChat,
                br#"{"output":[],"choices":[]}"#.as_slice(),
            ),
            (
                PassthroughProtocol::OpenaiChat,
                br#"{"choices":[{"message":{"content":"safe"},"text":"BLOCKME"}]}"#.as_slice(),
            ),
            // Chat `choices` beside an Anthropic message body: each selector
            // reads only its own carrier, so the Anthropic `content` would
            // pass unscanned.
            (
                PassthroughProtocol::OpenaiChat,
                br#"{"choices":[{"message":{"content":"safe"}}],"type":"message","content":[{"type":"text","text":"BLOCKME"}]}"#.as_slice(),
            ),
            (
                PassthroughProtocol::AnthropicMessages,
                br#"{"type":"message","content":[{"type":"text","text":"BLOCKME"}],"choices":[{"message":{"content":"safe"}}]}"#.as_slice(),
            ),
        ] {
            let error = try_buffered_response_guardrail_text(request_protocol, body).expect_err(
                "a typed request must not choose an unknown or ambiguous response envelope",
            );
            assert!(error.is_unevaluable(), "{error}");
        }

        // An answer that is no generation envelope at all is read as any
        // other body, whatever the request looked like.
        for request_protocol in [PassthroughProtocol::Raw, PassthroughProtocol::OpenaiChat] {
            for body in [
                br#"{"result":{"text":"BLOCKME"}}"#.as_slice(),
                br#"[{"text":"BLOCKME"}]"#,
                b"BLOCKME, as plain text",
            ] {
                let text = try_buffered_response_guardrail_text(request_protocol, body)
                    .expect("an ordinary body is read by its decoded strings");
                assert!(text.contains("BLOCKME"), "{text:?}");
            }
        }
        for unreadable in [
            br#"{"result":"BLOCKME""#.as_slice(),
            b"data: {\"choices\":[]}\n\n",
        ] {
            try_buffered_response_guardrail_text(PassthroughProtocol::OpenaiChat, unreadable)
                .expect_err("a cut-off object or an unlabelled event stream stays unevaluable");
        }
    }

    #[test]
    fn buffered_response_envelope_ignores_opaque_sibling_size() {
        let opaque = "x".repeat(LARGE_TEXT_BYTES);
        let body = format!(r#"{{"choices":[{{"text":"BLOCKME","opaque":"{opaque}"}}]}}"#);
        let text =
            try_buffered_response_guardrail_text(PassthroughProtocol::OpenaiChat, body.as_bytes())
                .expect("a small visible completion stays scannable beside opaque data");
        assert_eq!(text, "BLOCKME");
    }

    #[test]
    fn requested_model_is_the_body_s_top_level_string() {
        let chat = br#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}"#;
        assert_eq!(body_model_name(chat), "gpt-4o");
        let ranking = br#"{"model":"nvidia/rr","query":{"text":"q"},"passages":[{"text":"a"}]}"#;
        assert_eq!(body_model_name(ranking), "nvidia/rr");
        for unnamed in [
            &br#"{"model":{"id":"x"}}"#[..],
            br#"{"params":{"model":"x"}}"#,
            br#"[{"model":"x"}]"#,
            b"model=x",
        ] {
            assert_eq!(body_model_name(unnamed), "");
        }
        // Caller-supplied, so bounded and control-char free before it
        // reaches telemetry.
        let hostile = format!(
            r#"{{"input":"x","model":"a\u0000b{}"}}"#,
            "z".repeat(REQUESTED_MODEL_CAP * 2)
        );
        let name = body_model_name(hostile.as_bytes());
        assert_eq!(name.chars().count(), REQUESTED_MODEL_CAP);
        assert!(!name.contains('\0'));
    }

    /// The passthrough route reads the SAME Responses shapes the typed
    /// `/v1/responses` handler does, in the same directions. Request:
    /// a replayed `reasoning` item's `content` AND `summary` are
    /// caller-supplied text and are scanned. Response: a generated
    /// `reasoning` item is out of the output scope and must not be —
    /// the walk reads `content` off every item regardless of type, so
    /// without an explicit skip a block rule matching only inside
    /// reasoning refuses a response the typed route allows.
    #[test]
    fn responses_passthrough_scans_replayed_reasoning_but_not_generated_reasoning() {
        let request = serde_json::json!({
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "VISIBLE"}]},
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "SUMMARYSECRET"}],
                    "content": [{"type": "reasoning_text", "text": "REASONINGSECRET"}]
                },
                {"type": "function_call_output", "call_id": "c1", "output": "TOOLRESULTSECRET"},
                {"type": "mcp_approval_response", "approve": true, "reason": "APPROVALSECRET"}
            ]
        })
        .to_string();
        let scanned =
            request_guardrail_text(PassthroughProtocol::OpenaiResponses, request.as_bytes());
        assert!(scanned.contains("VISIBLE"), "got {scanned:?}");
        assert!(scanned.contains("REASONINGSECRET"), "got {scanned:?}");
        assert!(scanned.contains("SUMMARYSECRET"), "got {scanned:?}");
        // The tool-result and approval slots too. These matter precisely
        // because the items beside them yield text: the raw-body fallback
        // fires only on a WHOLLY empty extraction, so a mixed body would
        // otherwise carry them past the scan while `/v1/responses` blocks
        // the same envelope.
        assert!(scanned.contains("TOOLRESULTSECRET"), "got {scanned:?}");
        assert!(scanned.contains("APPROVALSECRET"), "got {scanned:?}");

        let response = serde_json::json!({
            "output": [
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "SUMMARYSECRET"}],
                    "content": [{"type": "reasoning_text", "text": "REASONINGSECRET"}]
                },
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "the visible answer"}]
                }
            ]
        })
        .to_string();
        let scanned =
            response_guardrail_text(PassthroughProtocol::OpenaiResponses, response.as_bytes());
        assert!(scanned.contains("the visible answer"), "got {scanned:?}");
        assert!(!scanned.contains("REASONINGSECRET"), "got {scanned:?}");
        // Not a raw-body fallback: the message item yielded text, so a
        // green above means the reasoning item was skipped rather than the
        // whole walk having come back empty.
        assert!(!scanned.contains("\"output\""), "got {scanned:?}");
    }

    /// A repeated `type` reaches the upstream as sent, and which one it takes
    /// is its own choice.
    #[test]
    fn a_tool_result_with_a_repeated_type_is_request_scan_text() {
        for types in [
            r#""type":"message","type":"function_call_output""#,
            r#""type":"custom_tool\u005fcall_output","type":"message""#,
        ] {
            let body =
                format!(r#"{{"input":[{{{types},"call_id":"c","output":[{{"stdout":"HIT"}}]}}]}}"#);
            let scan =
                request_guardrail_text(PassthroughProtocol::OpenaiResponses, body.as_bytes());
            assert!(scan.contains("HIT"), "{body}");
        }
    }

    /// So does a repeated `text`, in a content part or in a record.
    #[test]
    fn every_repeated_text_of_a_tool_result_is_request_scan_text() {
        for member in [r#""type":"input_text""#, r#""source":"kb""#] {
            let body = format!(
                r#"{{"input":[{{"type":"function_call_output","call_id":"c","output":[{{"text":"FIRST","text":"LAST",{member}}}]}}]}}"#
            );
            let scan =
                request_guardrail_text(PassthroughProtocol::OpenaiResponses, body.as_bytes());
            assert!(scan.contains("FIRST") && scan.contains("LAST"), "{body}");
        }
    }

    /// Tool-call ids are opaque handles and never scan text, on either
    /// envelope; the call's name and arguments, and a result's output, are.
    #[test]
    fn request_scan_leaves_out_tool_call_ids() {
        let chat = serde_json::json!({
            "messages": [
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_CHATID__thought__SIG", "call_id": "call_CHATID", "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\":\"CHATARGS\"}"}
                }]},
                {"role": "tool", "tool_call_id": "call_CHATID__thought__SIG", "content": "CHATRESULT"}
            ]
        })
        .to_string();
        let scanned = request_guardrail_text(PassthroughProtocol::OpenaiChat, chat.as_bytes());
        assert!(
            !scanned.contains("CHATID") && !scanned.contains("SIG"),
            "got {scanned:?}"
        );
        for text in ["lookup", "CHATARGS", "CHATRESULT"] {
            assert!(scanned.contains(text), "{text} missing from {scanned:?}");
        }

        let responses = serde_json::json!({
            "input": [
                {"type": "function_call", "id": "fc_ITEMID", "call_id": "call_RESPID",
                 "name": "lookup", "arguments": "{\"q\":\"RESPARGS\"}"},
                {"type": "function_call_output", "id": "fco_OUTID", "call_id": "call_RESPID",
                 "output": "RESPRESULT"},
                {"type": "custom_tool_call", "id": "ctc_CUSTOMID", "call_id": "call_CUSTOMCALLID",
                 "name": "apply_patch", "input": "CUSTOMINPUT"},
                {"type": "item_reference", "id": "fc_REFID"},
                {"type": "mcp_approval_request", "id": "mcpr_APPROVALID", "server_label": "srv",
                 "name": "mcp_tool", "arguments": "{}"},
                {"type": "mcp_approval_response", "approval_request_id": "mcpr_APPROVALID",
                 "approve": true, "reason": "APPROVEREASON"},
                {"type": "reasoning", "id": "rs_REASONID", "encrypted_content": "CIPHERTEXT",
                 "summary": [{"type": "summary_text", "text": "REASONSUMMARY"}]},
                {"type": "compaction", "encrypted_content": "CIPHERTEXT"}
            ]
        })
        .to_string();
        let scanned =
            request_guardrail_text(PassthroughProtocol::OpenaiResponses, responses.as_bytes());
        for id in [
            "ITEMID",
            "RESPID",
            "OUTID",
            "CUSTOMID",
            "CUSTOMCALLID",
            "REFID",
            "APPROVALID",
            "REASONID",
            "CIPHERTEXT",
        ] {
            assert!(!scanned.contains(id), "{id} leaked into {scanned:?}");
        }
        for text in [
            "lookup",
            "RESPARGS",
            "RESPRESULT",
            "apply_patch",
            "CUSTOMINPUT",
        ] {
            assert!(scanned.contains(text), "{text} missing from {scanned:?}");
        }
    }

    /// The ciphertext a Chat upstream returns beside its reasoning and tool
    /// calls is not scan text when the turn is replayed; what sits beside it is.
    #[test]
    fn replayed_chat_ciphertext_is_not_scan_text() {
        let body = serde_json::json!({"messages": [{
            "role": "assistant",
            "reasoning_details": [
                {"type": "reasoning.text", "text": "SAIDTEXT", "signature": "CIPHERTEXT"},
                {"type": "reasoning.encrypted", "data": "CIPHERTEXT"},
            ],
            "thinking_blocks": [{"type": "thinking", "thinking": "SAIDBLOCK", "signature": "CIPHERTEXT"}],
            "tool_calls": [{
                "id": "c", "type": "function",
                "function": {
                    "name": "f", "arguments": "{\"thought_signature\":\"SAIDARGUMENT\"}",
                    "provider_specific_fields": {"thought_signature": "CIPHERTEXT"},
                },
                "extra_content": {"google": {"thought_signature": "CIPHERTEXT", "note": "SAIDNOTE"}},
            }],
        }]});
        let scanned =
            request_guardrail_text(PassthroughProtocol::OpenaiChat, body.to_string().as_bytes());
        assert!(!scanned.contains("CIPHERTEXT"), "{scanned}");
        for said in ["SAIDTEXT", "SAIDBLOCK", "SAIDARGUMENT", "SAIDNOTE"] {
            assert!(scanned.contains(said), "{said} missing from {scanned}");
        }
    }

    #[test]
    fn request_text_extraction_per_protocol() {
        let chat = br#"{"model":"routing-model-only","messages":[{"role":"system","content":"s"},{"role":"user","content":[{"type":"text","text":"part"}]}],"forwarded_extra":"supplement"}"#;
        let scanned = request_guardrail_text(PassthroughProtocol::OpenaiChat, chat);
        for text in ["s", "part", "supplement"] {
            assert!(scanned.contains(text), "{text} missing from {scanned:?}");
        }
        // `model` selects the protocol target rather than supplying caller
        // content. Arbitrary forwarded extras must still be scanned.
        assert!(
            !scanned.contains("routing-model-only"),
            "protocol routing metadata leaked into guardrail text: {scanned:?}"
        );
        let fim = br#"{"prompt":"def f(","suffix":"return"}"#;
        assert_eq!(
            request_guardrail_text(PassthroughProtocol::OpenaiCompletions, fim),
            "def f(\nreturn"
        );
        // Shape mismatch degrades to every decoded JSON string value.
        let not_chat = br#"{"input":"x"}"#;
        assert_eq!(
            request_guardrail_text(PassthroughProtocol::OpenaiChat, not_chat),
            "x"
        );
        // Envelope metadata alone is not input text, but a forwarded
        // supplementary field still is scanned.
        let empty_chat = br#"{"messages":[{"role":"tool","tool_call_id":"1"}],"state":"fallback"}"#;
        let scanned = request_guardrail_text(PassthroughProtocol::OpenaiChat, empty_chat);
        assert!(scanned.contains("fallback"), "{scanned:?}");
    }

    #[test]
    fn request_source_scan_keeps_opaque_media_out_of_guardrail_text() {
        let chat = br#"{"messages":[{"role":"user","content":[{"type":"image","source":{"data":"\u0042LOCKME"}},{"type":"document","source":{"data":"\u0042LOCKME"}},{"type":"text","text":"clean"}]}]}"#;
        let scanned = request_guardrail_text(PassthroughProtocol::OpenaiChat, chat);
        assert!(scanned.contains("clean"), "{scanned:?}");
        assert!(!scanned.contains("BLOCKME"), "{scanned:?}");

        let responses = br#"{"input":[{"type":"message","content":[{"type":"input_image","image_url":"\u0042LOCKME"},{"type":"input_text","text":"clean"}]}]}"#;
        let scanned = request_guardrail_text(PassthroughProtocol::OpenaiResponses, responses);
        assert!(scanned.contains("clean"), "{scanned:?}");
        assert!(!scanned.contains("BLOCKME"), "{scanned:?}");

        let completions = br#"{"prompt":[{"type":"image","data":"\u0042LOCKME"},"clean"]}"#;
        let scanned = request_guardrail_text(PassthroughProtocol::OpenaiCompletions, completions);
        assert!(scanned.contains("clean"), "{scanned:?}");
        assert!(!scanned.contains("BLOCKME"), "{scanned:?}");
    }

    #[test]
    fn deep_responses_request_stays_typed_and_keeps_media_opaque() {
        let request = deeply_nested_responses_request_with_opaque_media();
        assert_eq!(
            detect_protocol(&request),
            PassthroughProtocol::OpenaiResponses
        );
        let scanned = request_guardrail_text(PassthroughProtocol::OpenaiResponses, &request);
        assert!(scanned.contains("clean"), "{scanned:?}");
        assert!(
            !scanned.contains("BLOCKME"),
            "a deep valid envelope must not fall back to raw media: {scanned:?}"
        );
    }

    #[test]
    fn duplicate_chat_carrier_is_unevaluable_without_leaking_media() {
        let request = br#"{"messages":{"content":[{"type":"image","source":{"data":"\u0042LOCKME"}}]},"messages":[{"role":"user","content":"clean"}]}"#;
        assert_eq!(detect_protocol(request), PassthroughProtocol::OpenaiChat);
        let error = try_request_guardrail_text(PassthroughProtocol::OpenaiChat, request)
            .expect_err("a duplicate malformed carrier must fail closed");
        assert!(error.is_unevaluable(), "{error}");
        assert!(
            !request_guardrail_text(PassthroughProtocol::OpenaiChat, request).contains("BLOCKME"),
            "a malformed duplicate must not trigger raw fallback"
        );
    }

    #[test]
    fn malformed_typed_array_items_are_unevaluable_without_leaking_media() {
        let cases = [
            (
                PassthroughProtocol::OpenaiChat,
                br#"{"messages":["junk",{"role":"user","content":[{"type":"image","source":{"data":"\u0042LOCKME"}},{"type":"text","text":"clean"}]}]}"#.as_slice(),
            ),
            (
                PassthroughProtocol::OpenaiChat,
                br#"{"messages":[{"role":"user","content":["junk",{"type":"image","source":{"data":"\u0042LOCKME"}},{"type":"text","text":"clean"}]}]}"#.as_slice(),
            ),
            (
                PassthroughProtocol::OpenaiChat,
                br#"{"messages":[{"role":"user","content":[{"type":"text","text":{"image_url":"\u0042LOCKME"}},{"type":"text","text":"clean"}]}]}"#.as_slice(),
            ),
            (
                PassthroughProtocol::OpenaiResponses,
                br#"{"input":[true,{"type":"message","content":[{"type":"input_image","image_url":"\u0042LOCKME"},{"type":"input_text","text":"clean"}]}]}"#.as_slice(),
            ),
            (
                PassthroughProtocol::OpenaiResponses,
                br#"{"input":[{"type":"message","content":[{"type":"input_text","text":{"image_url":"\u0042LOCKME"}},{"type":"input_text","text":"clean"}]}]}"#.as_slice(),
            ),
        ];
        for (protocol, request) in cases {
            let error = try_request_guardrail_text(protocol, request)
                .expect_err("a malformed typed array item must fail closed");
            assert!(error.is_unevaluable(), "{protocol:?}: {error}");
            assert!(
                !request_guardrail_text(protocol, request).contains("BLOCKME"),
                "a malformed array item must not trigger raw fallback for {protocol:?}"
            );
        }
    }

    #[test]
    fn guardrail_text_scans_decoded_forwarded_json_strings() {
        let raw = br#"{"state":"\u0042LOCKME","nested":{"query":"\u4e2d\u6587"}}"#;
        let scanned = request_guardrail_text(PassthroughProtocol::Raw, raw);
        assert!(scanned.contains("BLOCKME"), "got {scanned:?}");
        assert!(scanned.contains("中文"), "got {scanned:?}");
        assert!(!scanned.contains(r#"\u0042"#), "got {scanned:?}");

        let duplicate = br#"{"state":"\u0042LOCKME","state":"clean"}"#;
        let scanned = request_guardrail_text(PassthroughProtocol::Raw, duplicate);
        for text in ["BLOCKME", "clean"] {
            assert!(scanned.contains(text), "{text} missing from {scanned:?}");
        }

        let chat = br#"{"messages":[{"role":"user","content":"clean"}],"state":{"query":"BLOCKME"},"state":"also-clean","documents":["\u4e2d\u6587"]}"#;
        let scanned = request_guardrail_text(PassthroughProtocol::OpenaiChat, chat);
        for text in ["clean", "BLOCKME", "also-clean", "中文"] {
            assert!(scanned.contains(text), "{text} missing from {scanned:?}");
        }

        let response = br#"{"state":"\u0042LOCKME","state":"clean"}"#;
        let scanned = response_guardrail_text(PassthroughProtocol::Raw, response);
        for text in ["BLOCKME", "clean"] {
            assert!(scanned.contains(text), "{text} missing from {scanned:?}");
        }
        assert_eq!(
            response_capture_text(PassthroughProtocol::Raw, response, usize::MAX),
            r#"{"state":"\u0042LOCKME","state":"clean"}"#
        );

        let deep = deeply_nested_escaped_block_json();
        assert!(
            request_guardrail_text(PassthroughProtocol::Raw, &deep).contains("BLOCKME"),
            "a valid deep Raw request must not fall back to escaped source"
        );
        assert!(
            response_guardrail_text(PassthroughProtocol::Raw, &deep).contains("BLOCKME"),
            "a valid deep Raw response must not fall back to escaped source"
        );
    }

    #[test]
    fn known_request_envelopes_scan_duplicate_and_nested_source_strings() {
        let cases = [
            (
                PassthroughProtocol::OpenaiChat,
                br#"{"model":"routing-only","messages":[{"role":"user","content":"\u0069nputleakliteral"}],"messages":[{"role":"user","content":"clean","metadata":{"note":"NESTED"}}]}"#
                    .as_slice(),
            ),
            (
                PassthroughProtocol::OpenaiResponses,
                br#"{"model":"routing-only","input":"\u0069nputleakliteral","input":"clean","metadata":{"note":"NESTED"}}"#
                    .as_slice(),
            ),
            (
                PassthroughProtocol::OpenaiCompletions,
                br#"{"model":"routing-only","prompt":"\u0069nputleakliteral","prompt":"clean","metadata":{"note":"NESTED"}}"#
                    .as_slice(),
            ),
        ];
        for (protocol, body) in cases {
            let scanned = request_guardrail_text(protocol, body);
            for expected in ["inputleakliteral", "clean", "NESTED"] {
                assert!(scanned.contains(expected), "{protocol:?}: {scanned:?}");
            }
            assert!(
                !scanned.contains("routing-only"),
                "{protocol:?}: {scanned:?}"
            );
        }
    }

    /// Replayed reasoning parts are request text: Mistral's `thinking`
    /// entry array (once refused as unevaluable) and Databricks'
    /// `reasoning.summary` (once never read), signed or not, every
    /// duplicate key included — but never their signatures.
    #[test]
    fn replayed_reasoning_parts_are_request_guardrail_text() {
        let body = br#"{"messages":[{"role":"assistant","content":[{"type":"thinking","signature":"SIGMISTRAL","thinking":[{"type":"text","text":"MISTRALBLOCKME"}]},{"type":"reasoning","summary":[{"type":"summary_text","text":"clean","signature":"SIGDATABRICKS"}],"summary":[{"type":"summary_text","text":"DATABRICKSBLOCKME"}]},{"type":"text","text":"answer"}]}]}"#;
        let scanned = try_request_guardrail_text(PassthroughProtocol::OpenaiChat, body)
            .expect("reasoning parts are evaluable");
        for expected in ["MISTRALBLOCKME", "DATABRICKSBLOCKME", "clean", "answer"] {
            assert!(scanned.contains(expected), "{scanned:?}");
        }
        assert!(!scanned.contains("SIG"), "{scanned:?}");

        // Opaque members beside the text are not scan text.
        let opaque = br#"{"messages":[{"role":"assistant","content":[{"type":"reasoning","summary":[{"type":"summary_text","text":"clean","encrypted_content":"OPAQUEBLOB","signature":"SIG"}]},{"type":"thinking","thinking":{"type":"text","text":"\u0042LOCKME","signature":"SIG"}}]}]}"#;
        let scanned =
            try_request_guardrail_text(PassthroughProtocol::OpenaiChat, opaque).expect("evaluable");
        assert!(
            scanned.contains("clean") && scanned.contains("BLOCKME"),
            "{scanned:?}"
        );
        assert!(
            !scanned.contains("OPAQUE") && !scanned.contains("SIG"),
            "{scanned:?}"
        );

        // Other carriers are read, never refused as unscannable.
        for body in [
            &br#"{"messages":[{"role":"assistant","content":[{"type":"reasoning","summary":null,"encrypted_content":"opaque"},{"type":"text","text":"answer"}]}]}"#[..],
            br#"{"messages":[{"role":"assistant","content":[{"type":"reasoning","summary":["BLOCKME"]},{"type":"text","text":"answer"}]}]}"#,
            br#"{"messages":[{"role":"assistant","content":[{"type":"reasoning","summary":"BLOCKME"},{"type":"text","text":"answer"}]}]}"#,
            br#"{"messages":[{"role":"assistant","content":[{"type":"reasoning","summary":[{"type":"other","text":"BLOCKME"}]},{"type":"text","text":"answer"}]}]}"#,
        ] {
            let scanned = try_request_guardrail_text(PassthroughProtocol::OpenaiChat, body)
                .expect("evaluable");
            assert!(scanned.contains("answer"), "{scanned:?}");
            if !String::from_utf8_lossy(body).contains("null") {
                assert!(scanned.contains("BLOCKME"), "{scanned:?}");
            }
        }
    }

    #[test]
    fn signed_redacted_thinking_is_not_request_guardrail_text() {
        let redacted = br#"{"messages":[{"role":"assistant","content":[{"type":"redacted_thinking","data":"\u0042LOCKME","signature":"signed"},{"type":"text","text":"clean"}]}]}"#;
        let scanned = request_guardrail_text(PassthroughProtocol::OpenaiChat, redacted);
        assert!(scanned.contains("clean"), "{scanned:?}");
        assert!(!scanned.contains("BLOCKME"), "{scanned:?}");

        let ambiguous = br#"{"messages":[{"role":"assistant","content":[{"type":"redacted_thinking","type":"text","data":"\u0042LOCKME"}]}]}"#;
        assert!(
            request_guardrail_text(PassthroughProtocol::OpenaiChat, ambiguous).contains("BLOCKME")
        );
    }

    #[test]
    fn known_response_envelopes_scan_duplicate_selected_source_strings() {
        let chat = br#"{"model":"routing-only","choices":[{"message":{"content":"\u0042LOCKME","metadata":{"note":"NESTED"}}}],"choices":[{"message":{"content":"clean"}}]}"#;
        let scanned = response_guardrail_text(PassthroughProtocol::OpenaiChat, chat);
        for expected in ["BLOCKME", "clean"] {
            assert!(scanned.contains(expected), "{scanned:?}");
        }
        assert!(!scanned.contains("NESTED"), "{scanned:?}");
        assert!(!scanned.contains("routing-only"), "{scanned:?}");

        let responses = br#"{"output":[{"type":"message","content":[{"type":"output_text","text":"\u0042LOCKME","metadata":{"note":"NESTED"}}]}],"output":[{"type":"message","content":[{"type":"output_text","text":"clean"}]}]}"#;
        let scanned = response_guardrail_text(PassthroughProtocol::OpenaiResponses, responses);
        for expected in ["BLOCKME", "clean"] {
            assert!(scanned.contains(expected), "{scanned:?}");
        }
        assert!(!scanned.contains("NESTED"), "{scanned:?}");

        let refusal = br#"{"output":[{"type":"message","content":[{"type":"refusal","refusal":"\u0042LOCKREFUSAL","metadata":{"note":"NESTED"}}]}]}"#;
        let scanned = response_guardrail_text(PassthroughProtocol::OpenaiResponses, refusal);
        assert!(scanned.contains("BLOCKREFUSAL"), "{scanned:?}");
        assert!(!scanned.contains("NESTED"), "{scanned:?}");

        let conflicting_type = br#"{"output":[{"type":"reasoning","type":"message","content":[{"text":"\u0042LOCKME"}]}]}"#;
        assert!(
            !response_guardrail_text(PassthroughProtocol::OpenaiResponses, conflicting_type)
                .contains("BLOCKME")
        );

        let same_hidden_type = br#"{"output":[{"type":"reasoning","type":"reasoning","summary":[{"text":"\u0042LOCKME"}]}]}"#;
        assert!(
            !response_guardrail_text(PassthroughProtocol::OpenaiResponses, same_hidden_type)
                .contains("BLOCKME")
        );

        let duplicate_text = br#"{"output":[{"type":"message","content":[{"type":"output_text","text":"\u0042LOCKME","text":"clean"}]}]}"#;
        assert!(
            response_guardrail_text(PassthroughProtocol::OpenaiResponses, duplicate_text)
                .contains("BLOCKME")
        );
        assert!(
            response_guardrail_text(PassthroughProtocol::OpenaiResponses, duplicate_text)
                .contains("clean")
        );
    }

    #[test]
    fn completions_output_selects_only_choice_text_and_fails_closed_on_bad_carriers() {
        let buffered = br#"{"choices":[{"text":"\u0042LOCKME","opaque":"OPAQUE"},{"text":"clean"}],"opaque":{"data":"OPAQUE"}}"#;
        let scanned = response_guardrail_text(PassthroughProtocol::OpenaiCompletions, buffered);
        assert!(scanned.contains("BLOCKME"), "{scanned:?}");
        assert!(scanned.contains("clean"), "{scanned:?}");
        assert!(!scanned.contains("OPAQUE"), "{scanned:?}");

        let cases: [&[u8]; 6] = [
            br#"{"opaque":"BLOCKME"}"#,
            br#"{"choices":{"text":"clean"},"opaque":"BLOCKME"}"#,
            br#"{"choices":[{"text":"clean"}],"choices":[{"text":"other"}],"opaque":"BLOCKME"}"#,
            br#"{"choices":["not-a-choice"],"opaque":"BLOCKME"}"#,
            br#"{"choices":[{"text":{"opaque":"BLOCKME"}}]}"#,
            br#"{"choices":[{"text":"clean","text":"other"}],"opaque":"BLOCKME"}"#,
        ];
        for body in cases {
            let error = try_response_guardrail_text(PassthroughProtocol::OpenaiCompletions, body)
                .expect_err("a malformed completions carrier must fail closed");
            assert!(error.is_unevaluable(), "{error}");
            assert!(
                !response_guardrail_text(PassthroughProtocol::OpenaiCompletions, body)
                    .contains("BLOCKME"),
                "a malformed completions response must not fall back to opaque source text"
            );
        }
    }

    #[test]
    fn streamed_completions_select_only_choice_text_and_reject_bad_carriers() {
        let frame = format!(
            "data: {{\"choices\":[{{\"index\":0,\"text\":\"clean\",\"opaque\":\"{}\"}}],\"opaque\":\"{}\"}}\n\n",
            "BLOCKME".repeat(LARGE_TEXT_BYTES / "BLOCKME".len()),
            "BLOCKME",
        );
        let typed = frame_parts(
            PassthroughProtocol::OpenaiCompletions,
            Metering::Completions,
            frame.as_bytes(),
        )
        .0
        .scan;
        let text = stream_guardrail_text(
            PassthroughProtocol::OpenaiCompletions,
            frame.as_bytes(),
            typed,
        );
        assert!(!text.unevaluable);
        let scanned = stream_guardrail_scan_text(&[], &text.continuations, &text.supplemental);
        assert!(scan_candidates_contain(&scanned, "clean"), "{scanned:?}");
        assert!(
            !scan_candidates_contain(&scanned, "BLOCKME"),
            "opaque completions extensions must not become supplemental guardrail text: {scanned:?}"
        );
        assert!(
            !frame_guardrail_text(PassthroughProtocol::OpenaiCompletions, frame.as_bytes())
                .contains("BLOCKME"),
            "a completions frame must not fall back to opaque source text"
        );

        for payload in [
            br#"{"choices":{"index":0,"text":"clean"}}"#.as_slice(),
            br#"{"choices":[{"index":0,"text":"clean"}],"choices":[{"index":1,"text":"other"}]}"#
                .as_slice(),
            br#"{"choices":["not-a-choice"]}"#.as_slice(),
            br#"{"choices":[{"index":0,"text":"clean","text":"other"}]}"#.as_slice(),
            br#"{"choices":[{"index":0,"delta":{"content":"other"}}]}"#.as_slice(),
            br#"{"choices":[{"index":0,"message":{"content":"other"}}]}"#.as_slice(),
        ] {
            assert!(matches!(
                stream_source_continuations(PassthroughProtocol::OpenaiCompletions, payload),
                SourceContinuations::Unevaluable
            ));
        }
    }

    #[test]
    fn malformed_stream_supplemental_is_marked_separately() {
        let frame = "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"input\":\"clean\",\"name\":1}}\n\n";
        {
            let typed = frame_parts(
                PassthroughProtocol::OpenaiChat,
                Metering::Chat,
                frame.as_bytes(),
            )
            .0
            .scan;
            let text =
                stream_guardrail_text(PassthroughProtocol::OpenaiChat, frame.as_bytes(), typed);
            assert!(text.unevaluable, "{frame}");
            assert!(
                text.supplemental_unevaluable,
                "the selected supplemental failure must remain distinguishable: {frame}"
            );
        }
    }

    #[test]
    fn chat_output_guardrail_keeps_media_and_unknown_parts_opaque() {
        let buffered = br#"{
            "choices": [{
                "message": {
                    "content": [
                        {"type":"image_url","image_url":{"url":"BUFFERED_IMAGE_SENTINEL"}},
                        {"type":"input_audio","input_audio":{"data":"BUFFERED_AUDIO_SENTINEL"}},
                        {"type":"file","file":{"file_data":"BUFFERED_FILE_SENTINEL"}},
                        {"type":"future_media","text":"BUFFERED_OPAQUE_PART_SENTINEL"},
                        {"type":"text","text":"BUFFERED_VISIBLE_SENTINEL"}
                    ],
                    "reasoning_content": "BUFFERED_REASONING_SENTINEL",
                    "metadata": {"note":"BUFFERED_METADATA_SENTINEL"},
                    "tool_calls": [
                        {"type":"function","function":{"name":"lookup","arguments":"BUFFERED_TOOL_ARGUMENT_SENTINEL"}},
                        {"type":"custom","custom":{"name":"custom","input":"BUFFERED_CUSTOM_INPUT_SENTINEL"}}
                    ],
                    "function_call": {"name":"legacy","arguments":"BUFFERED_LEGACY_ARGUMENT_SENTINEL"}
                }
            }]
        }"#;
        let scanned = response_guardrail_text(PassthroughProtocol::OpenaiChat, buffered);
        for expected in [
            "BUFFERED_VISIBLE_SENTINEL",
            "lookup",
            "BUFFERED_TOOL_ARGUMENT_SENTINEL",
            "custom",
            "BUFFERED_CUSTOM_INPUT_SENTINEL",
            "legacy",
            "BUFFERED_LEGACY_ARGUMENT_SENTINEL",
        ] {
            assert!(scanned.contains(expected), "{scanned:?}");
        }
        for opaque in [
            "BUFFERED_IMAGE_SENTINEL",
            "BUFFERED_AUDIO_SENTINEL",
            "BUFFERED_FILE_SENTINEL",
            "BUFFERED_OPAQUE_PART_SENTINEL",
            "BUFFERED_REASONING_SENTINEL",
            "BUFFERED_METADATA_SENTINEL",
        ] {
            assert!(!scanned.contains(opaque), "{scanned:?}");
        }

        let frame = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"index\":0,\"type\":\"image_url\",\"image_url\":{\"url\":\"STREAM_IMAGE_SENTINEL\"}},{\"index\":1,\"type\":\"input_audio\",\"input_audio\":{\"data\":\"STREAM_AUDIO_SENTINEL\"}},{\"index\":2,\"type\":\"file\",\"file\":{\"file_data\":\"STREAM_FILE_SENTINEL\"}},{\"index\":3,\"type\":\"future_media\",\"text\":\"STREAM_OPAQUE_PART_SENTINEL\"},{\"index\":4,\"type\":\"text\",\"text\":\"STREAM_VISIBLE_SENTINEL\"}],\"reasoning_content\":\"STREAM_REASONING_SENTINEL\",\"metadata\":{\"note\":\"STREAM_METADATA_SENTINEL\"},\"tool_calls\":[{\"index\":0,\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"arguments\":\"STREAM_TOOL_ARGUMENT_SENTINEL\"}},{\"index\":1,\"type\":\"custom\",\"custom\":{\"name\":\"custom\",\"input\":\"STREAM_CUSTOM_INPUT_SENTINEL\"}}],\"function_call\":{\"name\":\"legacy\",\"arguments\":\"STREAM_LEGACY_ARGUMENT_SENTINEL\"}}}]}\n\n";
        let typed = frame_parts(PassthroughProtocol::OpenaiChat, Metering::Chat, frame)
            .0
            .scan;
        assert!(typed.contains("STREAM_OPAQUE_PART_SENTINEL"), "{typed:?}");
        let text = stream_guardrail_text(PassthroughProtocol::OpenaiChat, frame, typed);
        assert!(!text.unevaluable);
        let scanned = stream_guardrail_scan_text(&[], &text.continuations, &text.supplemental);
        for expected in [
            "STREAM_VISIBLE_SENTINEL",
            "lookup",
            "STREAM_TOOL_ARGUMENT_SENTINEL",
            "custom",
            "STREAM_CUSTOM_INPUT_SENTINEL",
            "legacy",
            "STREAM_LEGACY_ARGUMENT_SENTINEL",
        ] {
            assert!(scan_candidates_contain(&scanned, expected), "{scanned:?}");
        }
        for opaque in [
            "STREAM_IMAGE_SENTINEL",
            "STREAM_AUDIO_SENTINEL",
            "STREAM_FILE_SENTINEL",
            "STREAM_OPAQUE_PART_SENTINEL",
            "STREAM_REASONING_SENTINEL",
            "STREAM_METADATA_SENTINEL",
        ] {
            assert!(!scan_candidates_contain(&scanned, opaque), "{scanned:?}");
        }
    }

    #[test]
    fn chat_output_guardrail_scans_client_visible_refusals() {
        let buffered = br#"{
            "choices": [{
                "message": {
                    "content": [
                        {"type":"image_url","image_url":{"url":"BUFFERED_MEDIA_SENTINEL"}},
                        {"type":"refusal","refusal":"CONTENT_REFUSAL_BLOCKME"}
                    ],
                    "refusal":"MESSAGE_REFUSAL_BLOCKME",
                    "reasoning_content":"BUFFERED_REASONING_SENTINEL"
                }
            }]
        }"#;
        let scanned = response_guardrail_text(PassthroughProtocol::OpenaiChat, buffered);
        for refusal in ["CONTENT_REFUSAL_BLOCKME", "MESSAGE_REFUSAL_BLOCKME"] {
            assert!(scanned.contains(refusal), "{scanned:?}");
        }
        for opaque in ["BUFFERED_MEDIA_SENTINEL", "BUFFERED_REASONING_SENTINEL"] {
            assert!(!scanned.contains(opaque), "{scanned:?}");
        }

        let first_frame =
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"refusal\":\"BLOC\"}}]}\n\n";
        let second_frame =
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"refusal\":\"KME\"}}]}\n\n";
        let first = stream_guardrail_text(
            PassthroughProtocol::OpenaiChat,
            first_frame,
            frame_parts(PassthroughProtocol::OpenaiChat, Metering::Chat, first_frame)
                .0
                .scan,
        );
        let second = stream_guardrail_text(
            PassthroughProtocol::OpenaiChat,
            second_frame,
            frame_parts(
                PassthroughProtocol::OpenaiChat,
                Metering::Chat,
                second_frame,
            )
            .0
            .scan,
        );
        assert!(!first.unevaluable);
        assert!(!second.unevaluable);

        let mut continuations = Vec::new();
        let mut tails = Vec::new();
        let mut supplemental = Vec::new();
        let mut closed_prefixes = Vec::new();
        append_stream_guardrail_text(
            &mut continuations,
            &mut tails,
            &mut supplemental,
            &mut closed_prefixes,
            &first,
        );
        append_stream_guardrail_text(
            &mut continuations,
            &mut tails,
            &mut supplemental,
            &mut closed_prefixes,
            &second,
        );
        let scanned = stream_guardrail_scan_text(&tails, &continuations, &supplemental);
        assert!(scan_candidates_contain(&scanned, "BLOCKME"), "{scanned:?}");
    }

    #[test]
    fn responses_output_guardrail_keeps_generated_media_opaque() {
        let buffered = br#"{"output":[{"type":"image_generation_call","result":"BUFFERED_MEDIA_SENTINEL"},{"type":"message","content":[{"type":"output_text","text":"VISIBLE_TEXT_SENTINEL"}]},{"type":"function_call","name":"lookup","arguments":"{\"query\":\"TOOL_ARGUMENT_SENTINEL\"}"},{"type":"mcp_call","name":"mcp","arguments":"MCP_ARGUMENT_SENTINEL"},{"type":"custom_tool_call","name":"custom","input":"CUSTOM_INPUT_SENTINEL"}]}"#;
        let scanned = response_guardrail_text(PassthroughProtocol::OpenaiResponses, buffered);
        for expected in [
            "VISIBLE_TEXT_SENTINEL",
            "TOOL_ARGUMENT_SENTINEL",
            "MCP_ARGUMENT_SENTINEL",
            "CUSTOM_INPUT_SENTINEL",
        ] {
            assert!(scanned.contains(expected), "{scanned:?}");
        }
        assert!(!scanned.contains("BUFFERED_MEDIA_SENTINEL"), "{scanned:?}");

        // A conflicting item discriminator is opaque as a whole. Even
        // safe-named fields could be an image/audio/file payload attached to
        // the other discriminator.
        let ambiguous = br#"{"output":[{"type":"image_generation_call","type":"message","result":"AMBIGUOUS_MEDIA_SENTINEL","content":[{"type":"output_text","text":"AMBIGUOUS_VISIBLE_SENTINEL"}],"arguments":"AMBIGUOUS_TOOL_SENTINEL"}]}"#;
        let scanned = response_guardrail_text(PassthroughProtocol::OpenaiResponses, ambiguous);
        for opaque in [
            "AMBIGUOUS_MEDIA_SENTINEL",
            "AMBIGUOUS_VISIBLE_SENTINEL",
            "AMBIGUOUS_TOOL_SENTINEL",
        ] {
            assert!(!scanned.contains(opaque), "{scanned:?}");
        }

        let unknown =
            br#"{"output":[{"text":"UNKNOWN_TEXT_SENTINEL","input":"UNKNOWN_MEDIA_SENTINEL"}]}"#;
        let scanned = response_guardrail_text(PassthroughProtocol::OpenaiResponses, unknown);
        assert!(!scanned.contains("UNKNOWN_TEXT_SENTINEL"), "{scanned:?}");
        assert!(!scanned.contains("UNKNOWN_MEDIA_SENTINEL"), "{scanned:?}");

        let media_frame = b"data: {\"type\":\"response.image_generation_call.partial_image\",\"partial_image_b64\":\"STREAM_MEDIA_SENTINEL\"}\n\n";
        assert!(
            !frame_guardrail_text(PassthroughProtocol::OpenaiResponses, media_frame)
                .contains("STREAM_MEDIA_SENTINEL")
        );
        let typed = frame_parts(
            PassthroughProtocol::OpenaiResponses,
            Metering::Responses,
            media_frame,
        )
        .0
        .scan;
        let media = stream_guardrail_text(PassthroughProtocol::OpenaiResponses, media_frame, typed);
        let scanned = stream_guardrail_scan_text(&[], &media.continuations, &media.supplemental);
        assert!(
            !scan_candidates_contain(&scanned, "STREAM_MEDIA_SENTINEL"),
            "{scanned:?}"
        );

        // A terminal response can be the only authoritative output carrier.
        // Its message text is scanned, while opaque image-generation data is
        // still excluded.
        let terminal = b"data: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"image_generation_call\",\"result\":\"TERMINAL_MEDIA_SENTINEL\"},{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"TERMINAL_VISIBLE_SENTINEL\"}]}]}}\n\n";
        let scanned = frame_guardrail_text(PassthroughProtocol::OpenaiResponses, terminal);
        assert!(!scanned.contains("TERMINAL_MEDIA_SENTINEL"), "{scanned:?}");
        assert!(scanned.contains("TERMINAL_VISIBLE_SENTINEL"), "{scanned:?}");

        // `delta` is not a universally textual field: on a conflicting text
        // and audio discriminator it is opaque, rather than a path for audio
        // base64 to reach a text guardrail.
        let conflicting_delta = b"data: {\"type\":\"response.output_audio.delta\",\"type\":\"response.output_text.delta\",\"delta\":\"CONFLICTING_MEDIA_SENTINEL\"}\n\n";
        let typed = frame_parts(
            PassthroughProtocol::OpenaiResponses,
            Metering::Responses,
            conflicting_delta,
        )
        .0
        .scan;
        assert!(typed.contains("CONFLICTING_MEDIA_SENTINEL"), "{typed:?}");
        let text = stream_guardrail_text(
            PassthroughProtocol::OpenaiResponses,
            conflicting_delta,
            typed,
        );
        let scanned = stream_guardrail_scan_text(&[], &text.continuations, &text.supplemental);
        assert!(
            !scan_candidates_contain(&scanned, "CONFLICTING_MEDIA_SENTINEL"),
            "{scanned:?}"
        );

        let ambiguous_event = b"data: {\"type\":\"response.output_text.done\",\"type\":\"response.output_audio.done\",\"text\":\"AMBIGUOUS_EVENT_TEXT_SENTINEL\",\"input\":\"AMBIGUOUS_EVENT_MEDIA_SENTINEL\"}\n\n";
        let scanned = frame_guardrail_text(PassthroughProtocol::OpenaiResponses, ambiguous_event);
        assert!(
            !scanned.contains("AMBIGUOUS_EVENT_TEXT_SENTINEL"),
            "{scanned:?}"
        );
        assert!(
            !scanned.contains("AMBIGUOUS_EVENT_MEDIA_SENTINEL"),
            "{scanned:?}"
        );

        let text_frame = b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"VISIBLE_STREAM_SENTINEL\"}\n\n";
        assert!(
            frame_guardrail_text(PassthroughProtocol::OpenaiResponses, text_frame)
                .contains("VISIBLE_STREAM_SENTINEL")
        );
    }

    #[test]
    fn generated_reasoning_stays_out_of_the_source_preserving_output_scan() {
        let buffered = br#"{"output":[{"type":"reasoning","summary":[{"type":"summary_text","text":"\u0042LOCKME"}]}]}"#;
        assert!(
            !response_guardrail_text(PassthroughProtocol::OpenaiResponses, buffered)
                .contains("BLOCKME")
        );

        for frame in [
            b"data: {\"type\":\"response.reasoning_text.delta\",\"delta\":\"\\u0042LOCKME\"}\n\n".as_slice(),
            b"data: {\"type\":\"response.reasoning_text.done\",\"text\":\"\\u0042LOCKME\"}\n\n".as_slice(),
            b"data: {\"type\":\"response.reasoning_summary_part.done\",\"part\":{\"type\":\"summary_text\",\"text\":\"\\u0042LOCKME\"}}\n\n".as_slice(),
            b"data: {\"type\":\"response.content_part.done\",\"part\":{\"type\":\"reasoning_text\",\"text\":\"\\u0042LOCKME\"}}\n\n".as_slice(),
            b"data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"reasoning\",\"summary\":[{\"text\":\"\\u0042LOCKME\"}]}}\n\n".as_slice(),
        ] {
            assert!(
                !frame_guardrail_text(PassthroughProtocol::OpenaiResponses, frame)
                    .contains("BLOCKME")
            );
        }
    }

    #[test]
    fn known_sse_envelopes_scan_selected_source_strings() {
        let chat = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\\u0042LOCKME\",\"metadata\":{\"note\":\"NESTED\"}}},{\"index\":1,\"delta\":{\"content\":\"clean\"}}]}\n\n";
        let scanned = frame_guardrail_text(PassthroughProtocol::OpenaiChat, chat);
        for expected in ["BLOCKME", "clean"] {
            assert!(scanned.contains(expected), "{scanned:?}");
        }
        assert!(!scanned.contains("NESTED"), "{scanned:?}");

        let responses = b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"\\u0042LOCKME\",\"delta\":\"clean\",\"metadata\":{\"note\":\"NESTED\"}}\n\n";
        let scanned = frame_guardrail_text(PassthroughProtocol::OpenaiResponses, responses);
        for expected in ["BLOCKME", "clean"] {
            assert!(scanned.contains(expected), "{scanned:?}");
        }
        assert!(!scanned.contains("NESTED"), "{scanned:?}");

        let refusal = b"data: {\"type\":\"response.refusal.delta\",\"delta\":\"\\u0042LOCKREFUSAL\",\"metadata\":{\"note\":\"NESTED\"}}\n\n";
        let scanned = frame_guardrail_text(PassthroughProtocol::OpenaiResponses, refusal);
        assert!(scanned.contains("BLOCKREFUSAL"), "{scanned:?}");
        assert!(!scanned.contains("NESTED"), "{scanned:?}");

        let conflicting = b"data: {\"type\":\"response.content_part.done\",\"part\":{\"type\":\"reasoning_text\",\"type\":\"output_text\",\"text\":\"\\u0042LOCKME\"}}\n\n";
        assert!(
            !frame_guardrail_text(PassthroughProtocol::OpenaiResponses, conflicting)
                .contains("BLOCKME")
        );

        let conflicting_item = b"data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"reasoning\",\"type\":\"message\",\"content\":[{\"text\":\"\\u0042LOCKME\"}]}}\n\n";
        assert!(
            !frame_guardrail_text(PassthroughProtocol::OpenaiResponses, conflicting_item)
                .contains("BLOCKME")
        );
        let hidden_item = b"data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"reasoning\",\"type\":\"reasoning\",\"summary\":[{\"text\":\"\\u0042LOCKME\"}]}}\n\n";
        assert!(
            !frame_guardrail_text(PassthroughProtocol::OpenaiResponses, hidden_item)
                .contains("BLOCKME")
        );

        let conflicting_anthropic = b"data: {\"type\":\"content_block_start\",\"content_block\":{\"type\":\"thinking\",\"type\":\"text\",\"text\":\"\\u0042LOCKME\"}}\n\n";
        assert!(
            !frame_guardrail_text(PassthroughProtocol::OpenaiChat, conflicting_anthropic)
                .contains("BLOCKME")
        );
        let hidden_anthropic = b"data: {\"type\":\"content_block_start\",\"content_block\":{\"type\":\"thinking\",\"type\":\"thinking\",\"thinking\":\"\\u0042LOCKME\"}}\n\n";
        assert!(
            !frame_guardrail_text(PassthroughProtocol::OpenaiChat, hidden_anthropic)
                .contains("BLOCKME")
        );
    }

    #[test]
    fn stream_guardrail_text_preserves_response_duplicate_carrier_branches() {
        let first = b"data: {\"type\":\"response.output_text.delta\",\"item_id\":\"one\",\"output_index\":0,\"content_index\":0,\"delta\":\"FOR\",\"delta\":\"ok\"}\n\n";
        let second = b"data: {\"type\":\"response.output_text.delta\",\"item_id\":\"one\",\"output_index\":0,\"content_index\":0,\"delta\":\"BIDDEN\"}\n\n";
        let first_parts = frame_parts(
            PassthroughProtocol::OpenaiResponses,
            Metering::Responses,
            first,
        )
        .0;
        let second_parts = frame_parts(
            PassthroughProtocol::OpenaiResponses,
            Metering::Responses,
            second,
        )
        .0;
        let first = stream_guardrail_text(
            PassthroughProtocol::OpenaiResponses,
            first,
            first_parts.scan,
        );
        let second = stream_guardrail_text(
            PassthroughProtocol::OpenaiResponses,
            second,
            second_parts.scan,
        );
        let mut continuations = Vec::new();
        let mut continuation_tails = Vec::new();
        let mut supplemental = Vec::new();
        let mut closed_prefixes = Vec::new();
        append_stream_guardrail_text(
            &mut continuations,
            &mut continuation_tails,
            &mut supplemental,
            &mut closed_prefixes,
            &first,
        );
        append_stream_guardrail_text(
            &mut continuations,
            &mut continuation_tails,
            &mut supplemental,
            &mut closed_prefixes,
            &second,
        );
        let scanned =
            stream_guardrail_scan_text(&continuation_tails, &continuations, &supplemental);
        assert!(
            scan_candidates_contain(&scanned, "FORBIDDEN"),
            "{scanned:?}"
        );
        assert!(scan_candidates_contain(&scanned, "okBIDDEN"), "{scanned:?}");
    }

    #[test]
    fn stream_guardrail_text_keys_reordered_chat_choices_by_source_index() {
        let first = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"FOR\"}},{\"index\":1,\"delta\":{\"content\":\"noise\"}}]}\n\n";
        let second = b"data: {\"choices\":[{\"index\":1,\"delta\":{\"content\":\"CLEAN\"}},{\"index\":0,\"delta\":{\"content\":\"BIDDEN\"}}]}\n\n";
        let first_parts = frame_parts(PassthroughProtocol::OpenaiChat, Metering::Chat, first).0;
        let second_parts = frame_parts(PassthroughProtocol::OpenaiChat, Metering::Chat, second).0;
        let first = stream_guardrail_text(PassthroughProtocol::OpenaiChat, first, first_parts.scan);
        let second =
            stream_guardrail_text(PassthroughProtocol::OpenaiChat, second, second_parts.scan);
        assert!(!first.unevaluable);
        assert!(!second.unevaluable);
        let mut continuations = Vec::new();
        let mut continuation_tails = Vec::new();
        let mut supplemental = Vec::new();
        let mut closed_prefixes = Vec::new();
        append_stream_guardrail_text(
            &mut continuations,
            &mut continuation_tails,
            &mut supplemental,
            &mut closed_prefixes,
            &first,
        );
        append_stream_guardrail_text(
            &mut continuations,
            &mut continuation_tails,
            &mut supplemental,
            &mut closed_prefixes,
            &second,
        );
        let scanned =
            stream_guardrail_scan_text(&continuation_tails, &continuations, &supplemental);
        assert!(
            scan_candidates_contain(&scanned, "FORBIDDEN"),
            "{scanned:?}"
        );
        assert!(
            !scan_candidates_contain(&scanned, "noiseBIDDEN"),
            "{scanned:?}"
        );
    }

    #[test]
    fn source_continuity_refuses_unkeyable_or_over_cap_response_branches() {
        let over_cap = br#"{"type":"response.output_text.delta","item_id":"one","output_index":0,"content_index":0,"delta":"a","delta":"b","delta":"c"}"#;
        assert!(matches!(
            stream_source_continuations(PassthroughProtocol::OpenaiResponses, over_cap),
            SourceContinuations::Unevaluable
        ));
        let missing_id =
            br#"{"type":"response.output_text.delta","content_index":0,"delta":"FOR"}"#;
        assert!(matches!(
            stream_source_continuations(PassthroughProtocol::OpenaiResponses, missing_id),
            SourceContinuations::Unevaluable
        ));
        let refusal = br#"{"type":"response.refusal.delta","item_id":"one","output_index":0,"content_index":0,"delta":"FOR"}"#;
        assert!(matches!(
            stream_source_continuations(PassthroughProtocol::OpenaiResponses, refusal),
            SourceContinuations::Ready(_)
        ));
        let refusal_missing_content_index =
            br#"{"type":"response.refusal.delta","item_id":"one","output_index":0,"delta":"FOR"}"#;
        assert!(matches!(
            stream_source_continuations(
                PassthroughProtocol::OpenaiResponses,
                refusal_missing_content_index
            ),
            SourceContinuations::Unevaluable
        ));
        assert!(matches!(
            stream_source_continuations(PassthroughProtocol::Raw, br#"{"state":"FOR"}"#),
            SourceContinuations::Unevaluable
        ));
        assert!(matches!(
            stream_source_continuations(PassthroughProtocol::Raw, br#""FOR""#),
            SourceContinuations::Ready(_)
        ));
    }

    #[test]
    fn stream_guardrail_text_keeps_keyed_normal_forms_evaluable() {
        let cases = [
            (
                PassthroughProtocol::OpenaiChat,
                b"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ANTHROPIC_TEXT\"}}\n\n".as_slice(),
                "ANTHROPIC_TEXT",
            ),
            (
                PassthroughProtocol::OpenaiChat,
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"index\":0,\"type\":\"text\",\"text\":\"PART_TEXT\"}]}}]}\n\n".as_slice(),
                "PART_TEXT",
            ),
            (
                PassthroughProtocol::OpenaiChat,
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"TOOL_ARGS\"}}],\"content\":\"CHAT_TEXT\"}}]}\n\n".as_slice(),
                "TOOL_ARGS",
            ),
            (
                PassthroughProtocol::OpenaiChat,
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"type\":\"text\",\"text\":\"NO_ID\"}]}}]}\n\n".as_slice(),
                "NO_ID",
            ),
            (
                PassthroughProtocol::OpenaiChat,
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"arguments\":\"ID_ARGS\",\"name\":\"f\"}}]}}]}\n\n".as_slice(),
                "ID_ARGS",
            ),
            (
                PassthroughProtocol::OpenaiChat,
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":null,\"content\":null,\"reasoning_content\":null,\"tool_calls\":[{\"id\":null,\"index\":0,\"type\":null,\"function\":{\"name\":null,\"arguments\":\"NULL_ARGS\"},\"custom\":null}]}}]}\n\n".as_slice(),
                "NULL_ARGS",
            ),
        ];
        for (protocol, frame, expected) in cases {
            let typed = frame_parts(protocol, metering_protocol(protocol, None, ""), frame)
                .0
                .scan;
            let text = stream_guardrail_text(protocol, frame, typed);
            assert!(!text.unevaluable, "{frame:?}");
            let scanned = stream_guardrail_scan_text(&[], &text.continuations, &text.supplemental);
            assert!(scan_candidates_contain(&scanned, expected), "{scanned:?}");
        }

        // Neither an index nor an id: nothing says which call this continues.
        let unkeyed =
            br#"{"choices":[{"index":0,"delta":{"tool_calls":[{"function":{"arguments":"X"}}]}}]}"#;
        assert!(matches!(
            stream_source_continuations(PassthroughProtocol::OpenaiChat, unkeyed),
            SourceContinuations::Unevaluable
        ));
    }

    #[test]
    fn chat_content_part_index_survives_optional_id_changes() {
        for (first_frame, second_frame) in [
            (
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"index\":0,\"type\":\"text\",\"text\":\"FOR\"}]}}]}\n\n".as_slice(),
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"index\":0,\"id\":\"later\",\"type\":\"text\",\"text\":\"BIDDEN\"}]}}]}\n\n".as_slice(),
            ),
            (
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"index\":0,\"id\":\"first\",\"type\":\"text\",\"text\":\"FOR\"}]}}]}\n\n".as_slice(),
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"index\":0,\"type\":\"text\",\"text\":\"BIDDEN\"}]}}]}\n\n".as_slice(),
            ),
        ] {
            let first = stream_guardrail_text(
                PassthroughProtocol::OpenaiChat,
                first_frame,
                frame_parts(PassthroughProtocol::OpenaiChat, Metering::Chat, first_frame).0.scan,
            );
            let second = stream_guardrail_text(
                PassthroughProtocol::OpenaiChat,
                second_frame,
                frame_parts(PassthroughProtocol::OpenaiChat, Metering::Chat, second_frame).0.scan,
            );
            assert!(!first.unevaluable);
            assert!(!second.unevaluable);
            let mut continuations = Vec::new();
            let mut tails = Vec::new();
            let mut supplemental = Vec::new();
            let mut closed_prefixes = Vec::new();
            append_stream_guardrail_text(
                &mut continuations,
                &mut tails,
                &mut supplemental,
                &mut closed_prefixes,
                &first,
            );
            append_stream_guardrail_text(
                &mut continuations,
                &mut tails,
                &mut supplemental,
                &mut closed_prefixes,
                &second,
            );
            assert!(scan_candidates_contain(
                &stream_guardrail_scan_text(&tails, &continuations, &supplemental),
                "FORBIDDEN",
            ));
        }
    }

    #[test]
    fn stream_continuity_never_joins_distinct_carriers() {
        let first = stream_guardrail_text(
            PassthroughProtocol::OpenaiResponses,
            b"data: {\"type\":\"response.output_text.delta\",\"item_id\":\"one\",\"output_index\":0,\"content_index\":0,\"delta\":\"FOR\"}\n\n",
            "FOR".to_owned(),
        );
        let second = stream_guardrail_text(
            PassthroughProtocol::OpenaiResponses,
            b"data: {\"type\":\"response.output_text.delta\",\"item_id\":\"two\",\"output_index\":1,\"content_index\":0,\"delta\":\"BIDDEN\"}\n\n",
            "BIDDEN".to_owned(),
        );
        let mut continuations = Vec::new();
        let mut tails = Vec::new();
        let mut supplemental = Vec::new();
        let mut closed_prefixes = Vec::new();
        append_stream_guardrail_text(
            &mut continuations,
            &mut tails,
            &mut supplemental,
            &mut closed_prefixes,
            &first,
        );
        append_stream_guardrail_text(
            &mut continuations,
            &mut tails,
            &mut supplemental,
            &mut closed_prefixes,
            &second,
        );
        let scanned = stream_guardrail_scan_text(&tails, &continuations, &supplemental);
        assert_eq!(scanned, vec!["FOR".to_owned(), "BIDDEN".to_owned()]);

        let scalar = stream_guardrail_text(
            PassthroughProtocol::OpenaiChat,
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"FOR\"}}]}\n\n",
            "FOR".to_owned(),
        );
        let indexed_part = stream_guardrail_text(
            PassthroughProtocol::OpenaiChat,
            b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"index\":0,\"type\":\"text\",\"text\":\"BIDDEN\"}]}}]}\n\n",
            "BIDDEN".to_owned(),
        );
        let mut scalar_continuations = Vec::new();
        let mut scalar_tails = Vec::new();
        let mut scalar_supplemental = Vec::new();
        let mut scalar_closed_prefixes = Vec::new();
        append_stream_guardrail_text(
            &mut scalar_continuations,
            &mut scalar_tails,
            &mut scalar_supplemental,
            &mut scalar_closed_prefixes,
            &scalar,
        );
        assert!(stream_continuation_identity_conflicts(
            &scalar_continuations,
            &indexed_part,
        ));
    }

    #[test]
    fn responses_index_identity_cannot_switch_mid_stream() {
        let indexed = b"data: {\"type\":\"response.output_text.delta\",\"item_id\":\"one\",\"output_index\":0,\"content_index\":0,\"delta\":\"FOR\"}\n\n";
        let missing_indexes = b"data: {\"type\":\"response.output_text.delta\",\"item_id\":\"one\",\"delta\":\"BIDDEN\"}\n\n";
        for (first, second) in [
            (&indexed[..], &missing_indexes[..]),
            (&missing_indexes[..], &indexed[..]),
        ] {
            let first = stream_guardrail_text(
                PassthroughProtocol::OpenaiResponses,
                first,
                frame_parts(
                    PassthroughProtocol::OpenaiResponses,
                    Metering::Responses,
                    first,
                )
                .0
                .scan,
            );
            let second = stream_guardrail_text(
                PassthroughProtocol::OpenaiResponses,
                second,
                frame_parts(
                    PassthroughProtocol::OpenaiResponses,
                    Metering::Responses,
                    second,
                )
                .0
                .scan,
            );
            assert!(first.unevaluable || second.unevaluable);
        }
    }

    #[test]
    fn fail_open_unscannable_frame_seals_then_resets_guardrail_continuity() {
        let first_frame = b"data: \"FOR\"\n\n";
        let opaque_frame = b"data: {\"state\":\"safe\"}\n\n";
        let second_frame = b"data: \"BIDDEN\"\n\n";
        let first = stream_guardrail_text(
            PassthroughProtocol::Raw,
            first_frame,
            frame_parts(PassthroughProtocol::Raw, Metering::Opaque, first_frame)
                .0
                .scan,
        );
        let opaque = stream_guardrail_text(
            PassthroughProtocol::Raw,
            opaque_frame,
            frame_parts(PassthroughProtocol::Raw, Metering::Opaque, opaque_frame)
                .0
                .scan,
        );
        let second = stream_guardrail_text(
            PassthroughProtocol::Raw,
            second_frame,
            frame_parts(PassthroughProtocol::Raw, Metering::Opaque, second_frame)
                .0
                .scan,
        );
        assert!(!first.unevaluable);
        assert!(opaque.unevaluable);
        assert!(!second.unevaluable);

        let mut continuations = Vec::new();
        let mut tails = Vec::new();
        let mut supplemental = Vec::new();
        let mut closed_prefixes = Vec::new();
        let mut sealed_epochs = Vec::new();
        append_stream_guardrail_text(
            &mut continuations,
            &mut tails,
            &mut supplemental,
            &mut closed_prefixes,
            &first,
        );
        seal_stream_guardrail_epoch(
            &mut sealed_epochs,
            &mut continuations,
            &mut tails,
            &mut supplemental,
            &mut closed_prefixes,
        );
        append_stream_guardrail_text(
            &mut continuations,
            &mut tails,
            &mut supplemental,
            &mut closed_prefixes,
            &second,
        );
        let scanned = stream_guardrail_scan_text(&tails, &continuations, &supplemental);
        assert_eq!(sealed_epochs, vec![vec!["FOR".to_owned()]]);
        assert!(scan_candidates_contain(&scanned, "BIDDEN"), "{scanned:?}");
        assert!(
            !scan_candidates_contain(&scanned, "FORBIDDEN"),
            "{scanned:?}"
        );
    }

    #[test]
    fn responses_item_done_waits_for_a_successful_scan_before_retiring() {
        let delta = b"data: {\"type\":\"response.output_text.delta\",\"item_id\":\"one\",\"output_index\":0,\"content_index\":0,\"delta\":\"FORBIDDEN\"}\n\n";
        let done = b"data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"one\",\"type\":\"message\"}}\n\n";
        let delta = stream_guardrail_text(
            PassthroughProtocol::OpenaiResponses,
            delta,
            frame_parts(
                PassthroughProtocol::OpenaiResponses,
                Metering::Responses,
                delta,
            )
            .0
            .scan,
        );
        let done = stream_guardrail_text(PassthroughProtocol::OpenaiResponses, done, String::new());
        assert!(!done.unevaluable);
        assert_eq!(done.closed_prefixes, vec!["responses:0:".to_owned()]);

        let mut continuations = Vec::new();
        let mut tails = Vec::new();
        let mut supplemental = Vec::new();
        let mut closed_prefixes = Vec::new();
        append_stream_guardrail_text(
            &mut continuations,
            &mut tails,
            &mut supplemental,
            &mut closed_prefixes,
            &delta,
        );
        append_stream_guardrail_text(
            &mut continuations,
            &mut tails,
            &mut supplemental,
            &mut closed_prefixes,
            &done,
        );
        assert!(scan_candidates_contain(
            &stream_guardrail_scan_text(&tails, &continuations, &supplemental),
            "FORBIDDEN",
        ));
        retire_scanned_stream_continuations(
            &mut continuations,
            &mut tails,
            &mut closed_prefixes,
            |_| false,
        );
        assert!(continuations.is_empty());
        assert!(tails.is_empty());
        assert!(closed_prefixes.is_empty());

        let unknown_done =
            b"data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"message\"}}\n\n";
        let unknown = stream_guardrail_text(
            PassthroughProtocol::OpenaiResponses,
            unknown_done,
            String::new(),
        );
        assert!(!unknown.unevaluable);
        assert!(unknown.closed_prefixes.is_empty());

        let conflicting_done = b"data: {\"type\":\"response.output_item.done\",\"item_id\":\"one\",\"item\":{\"id\":\"two\",\"type\":\"message\"}}\n\n";
        assert!(
            stream_guardrail_text(
                PassthroughProtocol::OpenaiResponses,
                conflicting_done,
                String::new(),
            )
            .unevaluable
        );

        // A legal done-only item carries its complete visible message and
        // closes itself after the current scan. It must not look like a
        // post-close continuation or leave one channel behind forever.
        let standalone_done = b"data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"standalone\",\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"VISIBLE\"}]}}\n\n";
        let standalone = stream_guardrail_text(
            PassthroughProtocol::OpenaiResponses,
            standalone_done,
            frame_parts(
                PassthroughProtocol::OpenaiResponses,
                Metering::Responses,
                standalone_done,
            )
            .0
            .scan,
        );
        assert!(!standalone.unevaluable);
        assert_eq!(standalone.closed_prefixes, vec!["responses:0:".to_owned()]);
        assert!(!stream_continuation_identity_conflicts(&[], &standalone));
        let mut standalone_continuations = Vec::new();
        let mut standalone_tails = Vec::new();
        let mut standalone_supplemental = Vec::new();
        let mut standalone_closures = Vec::new();
        append_stream_guardrail_text(
            &mut standalone_continuations,
            &mut standalone_tails,
            &mut standalone_supplemental,
            &mut standalone_closures,
            &standalone,
        );
        assert!(scan_candidates_contain(
            &stream_guardrail_scan_text(
                &standalone_tails,
                &standalone_continuations,
                &standalone_supplemental,
            ),
            "VISIBLE",
        ));
        retire_scanned_stream_continuations(
            &mut standalone_continuations,
            &mut standalone_tails,
            &mut standalone_closures,
            |_| false,
        );
        assert!(standalone_continuations.is_empty());
        assert!(standalone_tails.is_empty());
        assert!(standalone_closures.is_empty());
    }

    #[test]
    fn done_sentinel_is_not_an_unevaluable_stream_carrier() {
        for protocol in [
            PassthroughProtocol::Raw,
            PassthroughProtocol::OpenaiChat,
            PassthroughProtocol::OpenaiCompletions,
            PassthroughProtocol::OpenaiResponses,
        ] {
            let text = stream_guardrail_text(protocol, b"data: [DONE]\n\n", String::new());
            assert!(!text.unevaluable, "{protocol:?}");
        }
    }

    #[test]
    fn stream_guardrail_text_scans_a_visible_carrier_once() {
        let email = "carol@example.com";
        let frame = b"data: {\"id\":\"chatcmpl-once\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ask carol@example.com\"}}]}\n\n";
        let typed = frame_parts(PassthroughProtocol::OpenaiChat, Metering::Chat, frame)
            .0
            .scan;
        let text = stream_guardrail_text(PassthroughProtocol::OpenaiChat, frame, typed);
        let scanned = stream_guardrail_scan_text(&[], &text.continuations, &text.supplemental);
        assert_eq!(
            scanned
                .iter()
                .map(|candidate| candidate.matches(email).count())
                .sum::<usize>(),
            1,
            "typed, raw source, and supplemental channels must not multiply one carrier: {scanned:?}"
        );
    }

    #[test]
    fn stream_guardrail_text_excludes_unambiguous_anthropic_reasoning() {
        let frame = b"data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"text\":\"BLOCKME\"}}\n\n";
        let typed = frame_parts(PassthroughProtocol::OpenaiChat, Metering::Chat, frame)
            .0
            .scan;
        assert!(typed.contains("BLOCKME"), "{typed:?}");
        let text = stream_guardrail_text(PassthroughProtocol::OpenaiChat, frame, typed);
        let scanned = stream_guardrail_scan_text(&[], &text.continuations, &text.supplemental);
        assert!(!scan_candidates_contain(&scanned, "BLOCKME"), "{scanned:?}");

        let signature = b"data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"signature_delta\",\"signature\":\"BLOCKME\"}}\n\n";
        let typed = frame_parts(PassthroughProtocol::OpenaiChat, Metering::Chat, signature)
            .0
            .scan;
        let text = stream_guardrail_text(PassthroughProtocol::OpenaiChat, signature, typed);
        let scanned = stream_guardrail_scan_text(&[], &text.continuations, &text.supplemental);
        assert!(!scan_candidates_contain(&scanned, "BLOCKME"), "{scanned:?}");
    }

    #[test]
    fn detect_protocol_from_request_envelope() {
        // The real Copilot CLI surface, one shape per endpoint family.
        let cases: [(&[u8], PassthroughProtocol); 8] = [
            // Chat: `messages` array.
            (
                br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
                PassthroughProtocol::OpenaiChat,
            ),
            // Responses API: `input` as items or a bare string.
            (
                br#"{"model":"m","input":[{"role":"user","content":"hi"}]}"#,
                PassthroughProtocol::OpenaiResponses,
            ),
            (
                br#"{"model":"m","input":"hi"}"#,
                PassthroughProtocol::OpenaiResponses,
            ),
            // FIM / legacy completions: `prompt`.
            (
                br#"{"prompt":"def f(","suffix":"return"}"#,
                PassthroughProtocol::OpenaiCompletions,
            ),
            // MCP JSON-RPC relays as raw.
            (
                br#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
                PassthroughProtocol::Raw,
            ),
            // Plain REST / unrecognized JSON relays as raw.
            (br#"{"ref":"main","inputs":{}}"#, PassthroughProtocol::Raw),
            // Carrier keys of the wrong TYPE stay raw: only the API's own
            // shape (array/string) counts as that envelope.
            (br#"{"messages":"not-an-array"}"#, PassthroughProtocol::Raw),
            // Non-JSON / empty (GET) bodies are raw.
            (b"", PassthroughProtocol::Raw),
        ];
        for (body, want) in cases {
            assert_eq!(
                detect_protocol(body),
                want,
                "body {:?}",
                String::from_utf8_lossy(body)
            );
        }
    }

    #[test]
    fn passthrough_sse_detection_requires_the_exact_media_type() {
        for (value, expected) in [
            ("text/event-stream", true),
            (" TEXT/EVENT-STREAM ; charset=utf-8", true),
            ("text/event-streaming", false),
            ("application/json", false),
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(header::CONTENT_TYPE, HeaderValue::from_str(value).unwrap());
            assert_eq!(response_is_sse(&headers), expected, "{value}");
        }

        let mut repeated = HeaderMap::new();
        repeated.append(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        repeated.append(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-streaming"),
        );
        assert!(!response_is_sse(&repeated));
    }

    #[test]
    fn encoded_success_response_is_not_an_inspectable_guardrail_input() {
        for (value, encoded) in [
            (None, false),
            (Some("identity"), false),
            (Some(" IDENTITY , identity "), false),
            (Some("gzip"), true),
            (Some("gzip, identity"), true),
            (Some(""), true),
        ] {
            let mut headers = HeaderMap::new();
            if let Some(value) = value {
                headers.insert(
                    header::CONTENT_ENCODING,
                    HeaderValue::from_str(value).unwrap(),
                );
            }
            assert_eq!(
                response_has_non_identity_content_encoding(&headers),
                encoded,
                "{value:?}"
            );
        }

        let mut invalid = HeaderMap::new();
        invalid.insert(
            header::CONTENT_ENCODING,
            HeaderValue::from_bytes(b"\xff").unwrap(),
        );
        assert!(response_has_non_identity_content_encoding(&invalid));
    }

    #[test]
    fn responses_protocol_extracts_prompt_completion_and_usage() {
        // GitHub's Copilot CLI sends every inference turn to POST
        // /responses, so a forward-proxy route left on `openai_chat`
        // recorded that traffic with zero tokens and no captured text.
        let req = br#"{"model":"gpt-5","input":[
            {"role":"user","content":[{"type":"input_text","text":"list the files"}]}
        ]}"#;
        assert!(
            request_guardrail_text(PassthroughProtocol::OpenaiResponses, req)
                .contains("list the files")
        );
        // A bare-string input is equally valid.
        let req_str = br#"{"model":"gpt-5","input":"hello there"}"#;
        assert_eq!(
            request_guardrail_text(PassthroughProtocol::OpenaiResponses, req_str),
            "hello there"
        );

        let resp = br#"{"output":[
            {"type":"message","content":[{"type":"output_text","text":"done"}]}
        ],"usage":{"input_tokens":11,"output_tokens":3}}"#;
        assert!(
            response_guardrail_text(PassthroughProtocol::OpenaiResponses, resp).contains("done")
        );
        assert_eq!(
            usage_for(PassthroughProtocol::OpenaiResponses, None, resp),
            Some(usage_dims(11, 3))
        );
    }

    #[test]
    fn responses_stream_accumulates_deltas_and_terminal_usage() {
        // Text arrives as output_text.delta events; the terminal
        // response.completed event repeats the full output (which must NOT
        // be appended again) and carries usage nested under `response`.
        let (t1, u1) = frame_delta(
            PassthroughProtocol::OpenaiResponses,
            br#"data: {"type":"response.output_text.delta","delta":"he"}"#,
        );
        assert_eq!(t1, "he");
        assert_eq!(u1, None);
        let (t2, _) = frame_delta(
            PassthroughProtocol::OpenaiResponses,
            br#"data: {"type":"response.output_text.delta","delta":"llo"}"#,
        );
        assert_eq!(t2, "llo");
        let terminal = br#"data: {"type":"response.completed","response":{"output":[{"content":[{"text":"hello"}]}],"usage":{"input_tokens":7,"output_tokens":2}}}"#;
        let (t3, u3) = frame_delta(PassthroughProtocol::OpenaiResponses, terminal);
        assert_eq!(
            t3, "",
            "terminal event must not duplicate the streamed text"
        );
        assert_eq!(u3, Some(usage_dims(7, 2)));

        // The nested shape is read ONLY for Responses: another protocol's
        // frame that happens to carry `response.usage` must not have its
        // reported usage overwritten from there.
        for other in [
            PassthroughProtocol::Raw,
            PassthroughProtocol::OpenaiChat,
            PassthroughProtocol::OpenaiCompletions,
        ] {
            let (_, u) = frame_delta(other, terminal);
            assert_eq!(u, None, "{other:?} must ignore nested response.usage");
        }
    }

    /// A buffered response is metered by the parser of the envelope it
    /// carries, the request hint only standing in when it names none.
    #[test]
    fn response_usage_follows_the_response_envelope() {
        let openai = br#"{"object":"chat.completion","choices":[],"usage":{"prompt_tokens":50,"completion_tokens":2,"total_tokens":52,"prompt_tokens_details":{"cached_tokens":40}}}"#;
        assert_eq!(
            usage_for(PassthroughProtocol::OpenaiChat, None, openai),
            Some(PassthroughUsage {
                cached_prompt_tokens: 40,
                upstream_total_tokens: Some(52),
                ..usage_dims(50, 2)
            })
        );
        let anthropic = br#"{"type":"message","content":[{"type":"text","text":"hi"}],"usage":{"input_tokens":9,"output_tokens":4,"cache_creation_input_tokens":100,"cache_read_input_tokens":800}}"#;
        let additive = Some(PassthroughUsage {
            cache_creation_tokens: 100,
            cache_read_tokens: 800,
            ..usage_dims(9, 4)
        });
        // An Anthropic reply is Anthropic usage whichever hint reached it.
        for hint in [
            PassthroughProtocol::OpenaiChat,
            PassthroughProtocol::AnthropicMessages,
        ] {
            assert_eq!(usage_for(hint, None, anthropic), additive);
        }
        // A bare usage object names no envelope, so the hint decides.
        let bare =
            br#"{"usage":{"input_tokens":9,"output_tokens":4,"cache_read_input_tokens":800}}"#;
        assert_eq!(
            usage_for(PassthroughProtocol::AnthropicMessages, None, bare),
            Some(PassthroughUsage {
                cache_read_tokens: 800,
                ..usage_dims(9, 4)
            })
        );
        assert_eq!(usage_for(PassthroughProtocol::Raw, None, openai), None);

        // Embeddings and image results are their own protocols: identified
        // from the path (or, for embeddings, the response's `list` of
        // `embedding` objects) and read the way `/v1/embeddings` and
        // `/v1/images/*` read them.
        let embeddings = br#"{"object":"list","data":[{"object":"embedding","embedding":[0.1]}],"usage":{"prompt_tokens":8,"total_tokens":8}}"#;
        assert_eq!(
            usage_for(PassthroughProtocol::OpenaiResponses, None, embeddings),
            Some(PassthroughUsage {
                upstream_total_tokens: Some(8),
                ..usage_dims(8, 0)
            })
        );
        let total_only = br#"{"object":"list","data":[],"usage":{"total_tokens":6}}"#;
        assert_eq!(
            response_usage(Metering::Embeddings, total_only),
            Some(PassthroughUsage {
                upstream_total_tokens: Some(6),
                ..usage_dims(6, 0)
            })
        );
        let image = br#"{"created":1,"data":[{"b64_json":"x"}],"usage":{"input_tokens":50,"output_tokens":4160,"total_tokens":4210}}"#;
        assert_eq!(
            response_usage(Metering::Images, image),
            Some(PassthroughUsage {
                upstream_total_tokens: Some(4210),
                ..usage_dims(50, 4160)
            })
        );
        // Behind the bare request envelope those bodies are identified as,
        // the identified protocol's parser cannot read them: no usage, as on
        // that typed endpoint, rather than a reading by field name.
        assert_eq!(
            usage_for(PassthroughProtocol::OpenaiCompletions, None, image),
            None
        );
        let relayed = br#"{"object":"chat.completion","choices":[],"usage":{"input_tokens":9,"output_tokens":4}}"#;
        assert_eq!(
            usage_for(PassthroughProtocol::OpenaiChat, None, relayed),
            None
        );
    }

    #[test]
    fn the_path_identifies_embeddings_and_image_surfaces() {
        let m = |p, path| metering_protocol(p, None, path);
        assert_eq!(
            m(
                PassthroughProtocol::OpenaiResponses,
                "/openai/v1/embeddings"
            ),
            Metering::Embeddings
        );
        assert_eq!(
            m(
                PassthroughProtocol::OpenaiCompletions,
                "/v1/images/generations"
            ),
            Metering::Images
        );
        // A multipart edit is no JSON envelope at all.
        assert_eq!(
            m(PassthroughProtocol::Raw, "/v1/images/edits/"),
            Metering::Images
        );
        assert_eq!(
            m(PassthroughProtocol::OpenaiResponses, "/v1/responses"),
            Metering::Responses
        );
        assert_eq!(
            m(PassthroughProtocol::Raw, "/api/agent/v3/x"),
            Metering::Opaque
        );
        assert!(!Metering::Opaque.llm_tier());
        assert!(!Metering::OpaqueJson.llm_tier());
        assert!(!Metering::DashscopeNative.llm_tier());
        assert!(Metering::Rerank.llm_tier() && Metering::Images.llm_tier());
    }

    /// A frame carries usage only in the shape its identified protocol's
    /// stream reports it; a surface whose typed endpoint has no streaming
    /// parser records none.
    #[test]
    fn a_stream_frame_is_read_only_by_its_identified_protocol() {
        let image_done = br#"data: {"type":"image_generation.completed","usage":{"input_tokens":50,"output_tokens":4160,"total_tokens":4210}}

"#;
        let (_, usage) = frame_parts(
            PassthroughProtocol::OpenaiCompletions,
            Metering::Images,
            image_done,
        );
        assert_eq!(usage, None);
        // A non-terminal Responses event with a root usage object is not a
        // Responses usage report.
        let provisional = br#"data: {"type":"response.in_progress","usage":{"input_tokens":999,"output_tokens":999}}

"#;
        assert_eq!(
            frame_delta(PassthroughProtocol::OpenaiResponses, provisional).1,
            None
        );
    }

    #[test]
    fn anthropic_messages_is_recognised_from_its_path_or_version_header() {
        let mut headers = HeaderMap::new();
        let chat = PassthroughProtocol::OpenaiChat;
        assert_eq!(
            refine_request_protocol(chat, "/anthropic/v1/messages", &headers),
            PassthroughProtocol::AnthropicMessages
        );
        assert_eq!(
            refine_request_protocol(chat, "/llm/v1/chat/completions", &headers),
            chat
        );
        headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        assert_eq!(
            refine_request_protocol(chat, "/llm/v1/messages/count_tokens", &headers),
            PassthroughProtocol::AnthropicMessages
        );
        // Only the `messages` envelope is split.
        assert_eq!(
            refine_request_protocol(PassthroughProtocol::Raw, "/v1/messages", &headers),
            PassthroughProtocol::Raw
        );
    }

    #[test]
    fn raw_usage_shapes_are_claimed_only_from_raw_bodies() {
        let shape = |b: &[u8]| detect_raw_usage_shape(detect_protocol(b), b);
        // The LLM envelopes keep their classification.
        let responses = br#"{"model":"m","input":"hi","documents":[],"query":"q"}"#;
        assert_eq!(
            detect_protocol(responses),
            PassthroughProtocol::OpenaiResponses
        );
        assert_eq!(shape(responses), None);
        let chat = br#"{"model":"m","messages":[],"input":{"x":1}}"#;
        assert_eq!(shape(chat), None);
        // Newly recognised among Raw bodies.
        let rerank = br#"{"model":"m","query":"q","documents":["a"]}"#;
        assert_eq!(shape(rerank), Some(RawUsageShape::Rerank));
        let one = br#"{"model":"m","query":"q","documents":"a"}"#;
        assert_eq!(shape(one), Some(RawUsageShape::Rerank));
        let nvidia = br#"{"model":"m","query":{"text":"q"},"passages":[{"text":"a"}]}"#;
        assert_eq!(shape(nvidia), Some(RawUsageShape::Rerank));
        let native = br#"{"model":"m","input":{"contents":[{"text":"hi"}]}}"#;
        assert_eq!(shape(native), Some(RawUsageShape::DashscopeNative));
        // Still opaque.
        for unidentified in [
            &br#"{"model":"m","config_name":"x"}"#[..],
            br#"{"model":"m","passages":[{"text":"a"}]}"#,
            br#"{"jsonrpc":"2.0","method":"m","params":{"input":{}}}"#,
            b"[1]",
        ] {
            assert_eq!(shape(unidentified), Some(RawUsageShape::Json));
        }
        for not_json in [&b""[..], b"model=m", b"12"] {
            assert_eq!(shape(not_json), None);
        }
    }

    #[test]
    fn dashscope_native_usage_counts_image_tokens_once() {
        let usage = |b: &[u8]| {
            usage_for(
                PassthroughProtocol::Raw,
                Some(RawUsageShape::DashscopeNative),
                b,
            )
        };
        // A reported total is recorded verbatim beside the derived prompt.
        let totalled = |prompt, completion, total| PassthroughUsage {
            upstream_total_tokens: Some(total),
            ..usage_dims(prompt, completion)
        };
        // Embedding: flat image tokens beside the text count, total reported.
        let flat = br#"{"usage":{"input_tokens":44,"image_tokens":64,"total_tokens":108}}"#;
        assert_eq!(usage(flat), Some(totalled(108, 0, 108)));
        // Generation: flat image tokens already inside input_tokens.
        let generation = br#"{"usage":{"input_tokens":79,"image_tokens":66,"input_tokens_details":{"image_tokens":66,"text_tokens":13},"output_tokens":14,"total_tokens":93}}"#;
        assert_eq!(usage(generation), Some(totalled(79, 14, 93)));
        let nested = br#"{"usage":{"input_tokens":903,"input_tokens_details":{"image_tokens":896,"text_tokens":7},"output_tokens":3,"total_tokens":906}}"#;
        assert_eq!(usage(nested), Some(totalled(903, 3, 906)));
        // No total: images counted beside the text.
        let no_total =
            br#"{"usage":{"duration":0,"image_count":1,"image_tokens":128,"input_tokens":5}}"#;
        assert_eq!(usage(no_total), Some(usage_dims(133, 0)));
        // No total on a generation answer: images are inside the input.
        let generated =
            br#"{"usage":{"input_tokens":1271,"image_tokens":1247,"output_tokens":55}}"#;
        assert_eq!(usage(generated), Some(usage_dims(1271, 55)));
        let total_only = br#"{"output":{"results":[]},"usage":{"total_tokens":29}}"#;
        assert_eq!(usage(total_only), Some(totalled(29, 0, 29)));
        // The generic dimensions ride along.
        let cached = br#"{"usage":{"input_tokens":120,"output_tokens":30,"total_tokens":150,"prompt_tokens_details":{"cached_tokens":100},"output_tokens_details":{"reasoning_tokens":20}}}"#;
        assert_eq!(
            usage(cached),
            Some(PassthroughUsage {
                cached_prompt_tokens: 100,
                reasoning_tokens: 20,
                ..totalled(120, 30, 150)
            })
        );
        // A zeroed detail under one name does not mask the count under the other.
        let both = br#"{"usage":{"input_tokens":100,"output_tokens":1,"prompt_tokens_details":{"cached_tokens":0},"input_tokens_details":{"cached_tokens":80}}}"#;
        assert_eq!(usage(both).unwrap().cached_prompt_tokens, 80);
        assert_eq!(usage(br#"{"code":"InvalidParameter","message":"x"}"#), None);
    }

    /// A `gateway_key` route reads the credential exactly as `/v1/*` does:
    /// the first credential header present decides, an empty or unusable
    /// one is a 401 naming it, and the Bearer scheme is case-insensitive.
    #[tokio::test]
    async fn gateway_key_route_reads_the_credential_like_v1() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .and(wm_path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&upstream)
            .await;
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry("http://unused"));
        snap.apikeys.insert(apikey_entry("sk-caller", Some(&["*"])));
        snap.passthrough_routes
            .insert(inject_route(&upstream.uri()));
        let app = build_app(snap);

        let send = |pairs: &'static [(&'static str, &'static str)]| {
            let app = app.clone();
            async move {
                let mut req = Request::builder()
                    .method("GET")
                    .uri("/passthrough/openai/v1/models");
                for (name, value) in pairs {
                    req = req.header(*name, *value);
                }
                let resp = app
                    .oneshot(req.body(axum::body::Body::empty()).unwrap())
                    .await
                    .unwrap();
                let status = resp.status();
                let body: serde_json::Value =
                    serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap())
                        .unwrap_or_default();
                (
                    status,
                    body["error"]["message"].as_str().unwrap_or("").to_string(),
                )
            }
        };

        assert_eq!(send(&[("x-api-key", "sk-caller")]).await.0, StatusCode::OK);
        // Only the scheme is case-insensitive.
        for pairs in [
            &[("authorization", "bearer sk-caller")],
            &[("authorization", "BEARER sk-caller")],
        ] {
            assert_eq!(send(pairs).await.0, StatusCode::OK, "{pairs:?}");
        }
        assert_eq!(
            send(&[("authorization", "Bearer SK-CALLER")]).await.0,
            StatusCode::UNAUTHORIZED
        );
        // A present but unusable Authorization never falls through either.
        for pairs in [
            &[
                ("authorization", "Basic dXNlcjpwdw=="),
                ("x-api-key", "sk-caller"),
            ],
            &[("authorization", "Bearer "), ("x-api-key", "sk-caller")],
        ] {
            assert_eq!(
                send(pairs).await,
                (
                    StatusCode::UNAUTHORIZED,
                    "missing or malformed Authorization header".to_string()
                ),
                "{pairs:?}"
            );
        }
        assert_eq!(
            send(&[("authorization", ""), ("x-api-key", "sk-caller")]).await,
            (
                StatusCode::UNAUTHORIZED,
                "missing or malformed Authorization header".to_string()
            )
        );
        assert_eq!(
            send(&[("x-api-key", "  ")]).await,
            (
                StatusCode::UNAUTHORIZED,
                "missing or malformed x-api-key header".to_string()
            )
        );
        assert_eq!(
            send(&[
                ("x-aisix-api-key", ""),
                ("authorization", "Bearer sk-caller")
            ])
            .await,
            (
                StatusCode::UNAUTHORIZED,
                "missing or malformed x-aisix-api-key header".to_string()
            )
        );
    }

    #[tokio::test]
    async fn inject_strips_caller_credentials_even_with_empty_strip_headers() {
        // A ProviderKey whose strip_headers is explicitly EMPTY: the
        // legacy tunnel documented that as "forward the caller's
        // credential beside the injected one"; routes never double-send —
        // forward_client is the explicit BYO mode.
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .and(wm_path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        let pk_json = r#"{"display_name":"openai-up","api_key":"sk-upstream","api_base":"http://unused",
                 "provider":"openai","adapter":"openai","strip_headers":[]}"#;
        let pk: ProviderKey = serde_json::from_str(pk_json).unwrap();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        snap.apikeys.insert(apikey_entry("sk-caller", Some(&["*"])));
        snap.passthrough_routes
            .insert(inject_route(&upstream.uri()));
        let app = build_app(snap);

        let req = Request::builder()
            .method("GET")
            .uri("/passthrough/openai/v1/models")
            .header("authorization", "Bearer sk-caller")
            .header("x-api-key", "caller-alt-cred")
            .header("x-aisix-request-id", "caller-forged-id")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let received = &upstream.received_requests().await.unwrap()[0];
        let auths: Vec<_> = received.headers.get_all("authorization").iter().collect();
        assert_eq!(auths.len(), 1, "exactly one Authorization on the wire");
        assert_eq!(auths[0], "Bearer sk-upstream");
        assert!(received.headers.get("x-api-key").is_none());
        // Exactly one correlation id on the wire: the inbound copy is
        // stripped and the dispatch sets the request's resolved id (which
        // `ensure_request_id` may legitimately adopt from the caller) —
        // pre-fix the upstream saw BOTH values as duplicates.
        let rid: Vec<_> = received
            .headers
            .get_all("x-aisix-request-id")
            .iter()
            .collect();
        assert_eq!(rid.len(), 1);
    }

    /// A `header_key` route names the slot its gateway credential
    /// arrives in, and the route schema forbids every name on the shared
    /// credential list — so the shared list can never cover it. A glob
    /// must not sweep it upstream, where the caller's AISIX key would be
    /// replayable against this gateway.
    #[tokio::test]
    async fn a_glob_never_sweeps_the_route_s_own_auth_header() {
        let (upstream, snap) = slot_route_fixture(serde_json::json!({
            "auth_mode": "header_key",
            "auth_header_name": "x-gw-key",
            "forward_client_headers": ["x-*"]
        }))
        .await;

        let resp = build_app(snap)
            .oneshot(slot_request(&[("x-gw-key", "sk-caller")]))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let received = &upstream.received_requests().await.unwrap()[0];
        assert!(
            received.headers.get("x-gw-key").is_none(),
            "`x-*` must not relay the slot this route authenticated the caller with"
        );
        // The SAME `x-*` recovers a stripped header that is not a slot,
        // so the assertion above is the rule firing rather than a pattern
        // that was never asked.
        assert_eq!(
            received.headers.get("x-stripped-control").unwrap(),
            "recovered"
        );
    }

    /// Naming it in full is still consent — the rule narrows how a slot
    /// is reached, never whether it can be.
    #[tokio::test]
    async fn the_route_s_own_auth_header_forwards_when_named_in_full() {
        let (upstream, snap) = slot_route_fixture(serde_json::json!({
            "auth_mode": "header_key",
            "auth_header_name": "x-gw-key",
            "forward_client_headers": ["x-gw-key"]
        }))
        .await;

        let resp = build_app(snap)
            .oneshot(slot_request(&[("x-gw-key", "sk-caller")]))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let received = &upstream.received_requests().await.unwrap()[0];
        assert_eq!(received.headers.get("x-gw-key").unwrap(), "sk-caller");
    }

    /// `identity_header`'s whole contract is that its value is recorded
    /// on the usage event and stripped before forwarding — a glob that
    /// put it back would make the promise false.
    #[tokio::test]
    async fn a_glob_never_sweeps_the_route_s_identity_header() {
        let (upstream, snap) = slot_route_fixture(serde_json::json!({
            "identity_header": "x-end-user",
            "forward_client_headers": ["x-*"]
        }))
        .await;

        let resp = build_app(snap)
            .oneshot(slot_request(&[
                ("authorization", "Bearer sk-caller"),
                ("x-end-user", "alice@example.com"),
            ]))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let received = &upstream.received_requests().await.unwrap()[0];
        assert!(received.headers.get("x-end-user").is_none());
        assert_eq!(
            received.headers.get("x-stripped-control").unwrap(),
            "recovered"
        );
    }

    #[tokio::test]
    async fn the_route_s_identity_header_forwards_when_named_in_full() {
        let (upstream, snap) = slot_route_fixture(serde_json::json!({
            "identity_header": "x-end-user",
            "forward_client_headers": ["x-end-user"]
        }))
        .await;

        let resp = build_app(snap)
            .oneshot(slot_request(&[
                ("authorization", "Bearer sk-caller"),
                ("x-end-user", "alice@example.com"),
            ]))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let received = &upstream.received_requests().await.unwrap()[0];
        assert_eq!(
            received.headers.get("x-end-user").unwrap(),
            "alice@example.com"
        );
    }

    /// `gateway_key` names no slot of its own — the schema forbids
    /// `auth_header_name` outside `header_key` — so nothing joins the
    /// exact-name set and a glob keeps meaning exactly what it did.
    /// (`anonymous` is the same shape and is covered end-to-end, where a
    /// real peer address can satisfy its `source_cidrs` gate.)
    #[tokio::test]
    async fn a_gateway_key_route_keeps_the_shared_rule_and_nothing_more() {
        let (upstream, snap) = slot_route_fixture(serde_json::json!({
            "auth_mode": "gateway_key",
            "forward_client_headers": ["x-*"]
        }))
        .await;

        let resp = build_app(snap)
            .oneshot(slot_request(&[
                ("authorization", "Bearer sk-caller"),
                ("x-gw-key", "not-a-slot-here"),
            ]))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let received = &upstream.received_requests().await.unwrap()[0];
        assert_eq!(
            received.headers.get("x-stripped-control").unwrap(),
            "recovered"
        );
        // `x-gw-key` is in this ProviderKey's strip set, so `forwards()`
        // IS asked about it here — and answers yes, because THIS route
        // declared no slot. That is what makes the narrowing per route
        // rather than a name added to the shared list: widen it to a
        // global and this assertion fails.
        assert_eq!(received.headers.get("x-gw-key").unwrap(), "not-a-slot-here");
        // And the shared rule is untouched: `x-*` never reached
        // `authorization`, so the ProviderKey's credential still rides
        // alone.
        let auths: Vec<_> = received.headers.get_all("authorization").iter().collect();
        assert_eq!(auths.len(), 1);
        assert_eq!(auths[0], "Bearer sk-upstream");
    }

    /// `passthrough_route` is the one surface that relays EVERY value of
    /// a repeated header — the other three collapse to the first — and
    /// its field description now promises that to users. The only thing
    /// keeping the promise is that this path walks the inbound map per
    /// value instead of per name, so collapsing it must go red here.
    #[tokio::test]
    async fn a_repeated_header_forwards_every_value() {
        let (upstream, snap) = slot_route_fixture(serde_json::json!({
            "forward_client_headers": ["x-*"]
        }))
        .await;

        // `x-stripped-control` is in the ProviderKey's strip set and
        // [`slot_request`] always sends one, so the second copy makes
        // this the STRIP-OVERRIDE path rather than the default-forward
        // one — the branch where a per-name decision would be easiest to
        // write and would silently drop a value.
        let resp = build_app(snap)
            .oneshot(slot_request(&[
                ("authorization", "Bearer sk-caller"),
                ("x-stripped-control", "second"),
            ]))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let received = &upstream.received_requests().await.unwrap()[0];
        let got: Vec<_> = received
            .headers
            .get_all("x-stripped-control")
            .iter()
            .map(|v| v.to_str().unwrap())
            .collect();
        assert_eq!(got, vec!["recovered", "second"]);
    }

    /// An `inject` route with the given overrides merged onto it. The
    /// upstream always answers `/v1/models`, and every request through
    /// [`slot_request`] carries an ordinary `x-other`, so each test above
    /// can tell "the rule fired" from "the pattern never matched".
    async fn slot_route_fixture(overrides: serde_json::Value) -> (MockServer, AisixSnapshot) {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("GET"))
            .and(wm_path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&upstream)
            .await;

        let mut json = serde_json::json!({
            "name": "slot-route",
            "path_prefix": "/passthrough/openai",
            "target_url": upstream.uri(),
            "provider_key_id": PK_ID
        });
        let map = json.as_object_mut().unwrap();
        for (k, v) in overrides.as_object().unwrap() {
            map.insert(k.clone(), v.clone());
        }

        // `strip_headers` names three `x-` headers, so `x-*` is asked
        // about all three and the CONTROL below is a real observation of
        // the glob firing. Without one in the strip set, a passthrough
        // route forwards it by default whatever the patterns say — an
        // assertion that proves nothing about this rule.
        let pk_json = r#"{"display_name":"openai-up","api_key":"sk-upstream",
             "api_base":"http://unused","provider":"openai","adapter":"openai",
             "strip_headers":["authorization","x-api-key","x-gw-key","x-end-user",
                              "x-stripped-control"]}"#;
        let pk: ProviderKey = serde_json::from_str(pk_json).unwrap();

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(ResourceEntry::new(PK_ID, pk, 1));
        snap.apikeys.insert(apikey_entry("sk-caller", Some(&["*"])));
        snap.passthrough_routes
            .insert(route_entry("route-slot", json));
        (upstream, snap)
    }

    /// A caller request carrying `headers` plus the control header — an
    /// `x-` name the ProviderKey strips, so only a live `x-*` pattern
    /// puts it back on the wire.
    fn slot_request(headers: &[(&str, &str)]) -> Request<axum::body::Body> {
        let mut b = Request::builder()
            .method("GET")
            .uri("/passthrough/openai/v1/models")
            .header("x-stripped-control", "recovered");
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        b.body(axum::body::Body::empty()).unwrap()
    }

    #[test]
    fn copy_safe_headers_preserves_repeated_values() {
        let mut src = HeaderMap::new();
        src.append("set-cookie", HeaderValue::from_static("a=1"));
        src.append("set-cookie", HeaderValue::from_static("b=2"));
        src.append("vary", HeaderValue::from_static("accept"));
        src.append("trailer", HeaderValue::from_static("x-upstream-checksum"));
        let mut dst = HeaderMap::new();
        copy_safe_headers(&src, &mut dst);
        let cookies: Vec<_> = dst.get_all("set-cookie").iter().collect();
        assert_eq!(cookies.len(), 2, "both Set-Cookie values must relay");
        assert!(
            dst.get("trailer").is_none(),
            "a relay that does not forward trailers must not advertise them"
        );
    }

    #[test]
    fn sse_splitter_bounds_an_unterminated_frame() {
        let mut s = SseFrameSplitter::with_max_frame_bytes(TEST_FRAME_BYTES);
        // Feed > TEST_FRAME_BYTES without a frame terminator: the
        // splitter must hand the oversized run on instead of buffering
        // without bound.
        let chunk = vec![b'x'; 256 * 1024];
        let mut emitted = 0usize;
        for _ in 0..8 {
            emitted += s
                .push(&chunk)
                .iter()
                .map(|frame| frame.bytes.len())
                .sum::<usize>();
        }
        assert!(
            emitted >= TEST_FRAME_BYTES,
            "oversized unterminated run must be flushed ({emitted} emitted)"
        );
        assert!(s.take_rest().len() <= TEST_FRAME_BYTES);
    }

    #[test]
    fn sse_splitter_honors_a_route_specific_frame_cap() {
        let mut s = SseFrameSplitter::with_max_frame_bytes(4);
        let frames = s.push(b"12345");
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].bytes, b"12345");
        assert!(frames[0].overflowed);
        assert!(s.take_rest().is_empty());
    }

    #[test]
    fn only_a_standard_media_answer_is_excused_from_the_text_scan() {
        let vector =
            serde_json::json!({"object": "embedding", "index": 0, "embedding": [0.1, -2e-3]});
        let image = serde_json::json!({"b64_json": "iVBORw0KGgo="});
        let with = |mut item: serde_json::Value, key: &str, value: serde_json::Value| {
            item[key] = value;
            serde_json::json!({"data": [item]})
        };
        let text = |v: &serde_json::Value| media_answer_text(v.to_string().as_bytes());
        for standard in [
            serde_json::json!({"object": "list", "model": "text-embedding-3", "data": [vector],
                "usage": {"prompt_tokens": 3, "prompt_tokens_details": {"cached_tokens": 1}}}),
            with(vector.clone(), "embedding", "zczMPQ==".into()),
            serde_json::json!({"created": 1, "size": "1024x1024", "quality": "high", "data": [image]}),
            with(
                image.clone(),
                "url",
                "https://img.test/a.png?sig=a%2Bb".into(),
            ),
            with(image.clone(), "revised_prompt", serde_json::Value::Null),
            with(image.clone(), "url", "".into()),
            with(image.clone(), "media_type", "image/png".into()),
        ] {
            assert_eq!(text(&standard).as_deref(), Some(""), "{standard}");
        }
        let nested = || serde_json::json!({"text": "a secret"});
        for hiding in [
            with(image.clone(), "b64_json", nested()),
            with(image.clone(), "b64_json", "a secret".into()),
            with(image.clone(), "url", nested()),
            with(image.clone(), "url", "a secret".into()),
            with(image.clone(), "size", nested()),
            with(image.clone(), "revised_prompt", nested()),
            with(image.clone(), "content_filter_results", nested()),
            with(vector.clone(), "embedding", nested()),
            with(vector.clone(), "embedding", serde_json::json!(["secret"])),
            with(vector.clone(), "index", "a secret".into()),
            serde_json::json!({"data": [image], "usage": {"text": "secret"}}),
            serde_json::json!({"data": [image], "model": "a secret"}),
            serde_json::json!({"data": [image], "id": {"text": "secret"}}),
        ] {
            assert_eq!(text(&hiding), None, "{hiding}");
        }
        let named = serde_json::json!({"provider": "Several Words", "data": [vector]});
        assert_eq!(text(&named).as_deref(), Some("Several Words"));
        let event = |b64: serde_json::Value| {
            let event = serde_json::json!({"type": "image_generation.completed", "b64_json": b64});
            image_event_has_no_text(event.to_string().as_bytes())
        };
        assert!(event("iVBORw0KGgo=".into()));
        assert!(!event(nested()));
    }

    /// An error frame spends no estimate, whatever envelope it comes in, and
    /// a `usage` without a count is no report.
    #[tokio::test]
    async fn an_error_or_an_empty_usage_in_a_chunk_records_no_answer() {
        let request = Bytes::from_static(br#"{"messages":[{"role":"user","content":"hi"}]}"#);
        for metering in [Metering::Chat, Metering::Completions] {
            let mut record = StreamRecord::new(metering, "m", &request).unwrap();
            record.observe(&serde_json::json!({
                "id": "x", "choices": [], "error": {"code": 502, "message": "overloaded"}
            }));
            assert!(!record.estimable());
            for usage in [
                serde_json::json!({}),
                serde_json::json!({"input_tokens": 5}),
            ] {
                record.observe(&serde_json::json!({"id": "x", "choices": [], "usage": usage}));
                assert!(!record.reader.reported());
            }
            assert!(record.estimable());
        }
    }

    /// A stream that reached nobody bills its prompt alone.
    #[tokio::test]
    async fn an_undelivered_completions_stream_bills_no_completion() {
        let request = Bytes::from_static(br#"{"prompt":"hi"}"#);
        for (delivered, completion) in [(false, 0), (true, 100)] {
            let mut record = StreamRecord::new(Metering::Completions, "m", &request).unwrap();
            record.observe(&serde_json::json!({
                "choices": [{"text": "an answer"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 100, "total_tokens": 107}
            }));
            let record = record.reader.settle(delivered, true);
            assert_eq!(record.usage.prompt_tokens, 7);
            assert_eq!(record.usage.completion_tokens, completion);
            assert_eq!(record.charged_tokens, u64::from(7 + completion));
            assert!(!record.usage_estimated);
        }
    }

    #[tokio::test]
    async fn speech_sse_passthrough_records_usage_without_charging_tpm() {
        let req = Bytes::from_static(
            br#"{"model":"gpt-4o-mini-tts","input":"hello","voice":"alloy","stream_format":"sse"}"#,
        );
        let metering = metering_protocol(detect_protocol(&req), None, "/v1/audio/speech");
        assert_eq!(metering, Metering::Speech);

        let mut record = StreamRecord::new(metering, "gpt-4o-mini-tts", &req).unwrap();
        record.observe(&serde_json::json!({
            "type": "speech.audio.delta",
            "audio": "AAAA"
        }));
        assert!(!record.reader.reported());
        assert!(!record.ended);

        record.observe(&serde_json::json!({
            "type": "speech.audio.done",
            "usage": {"input_tokens": 3, "output_tokens": 38, "total_tokens": 41}
        }));
        assert!(record.reader.reported());
        assert!(record.ended);

        let settled = record.reader.settle(true, true);
        assert_eq!(settled.usage.prompt_tokens, 3);
        assert_eq!(settled.usage.completion_tokens, 38);
        assert_eq!(settled.usage.upstream_total_tokens, 41);
        assert_eq!(settled.usage.modality.completion_audio_tokens, Some(38));
        assert_eq!(settled.charged_tokens, 0);
        assert!(!settled.usage_estimated);
        assert_eq!(
            PassthroughUsage::from_stats(&settled.usage).charged_tokens(Metering::Speech),
            0
        );

        // Binary buffered speech response carries no usage.
        assert_eq!(response_usage(Metering::Speech, b"ID3\x03\x00"), None);
    }

    #[test]
    fn forwarded_speech_overrides_inbound_embeddings_and_images() {
        for body in [SPEECH_TYPED_REQUEST, SPEECH_RAW_REQUEST] {
            let request = Bytes::from_static(body.as_bytes());
            let protocol = detect_protocol(&request);
            let raw_shape = detect_raw_usage_shape(protocol, &request);
            for (inbound, expected) in [
                ("/voice/embeddings", Metering::Embeddings),
                ("/voice/images/generations", Metering::Images),
                ("/voice/images/edits", Metering::Images),
            ] {
                let metering = forwarded_metering_protocol(
                    protocol,
                    raw_shape,
                    inbound,
                    "https://upstream.example/v1/audio/speech/?trace=1",
                );
                assert_eq!(metering, Metering::Speech, "{inbound}");
                let mut record = StreamRecord::new(metering, "m", &request)
                    .expect("forwarded speech must have a usage reader");
                let done = SPEECH_DONE.as_bytes();
                let event = frame_event(protocol, metering, done);
                read_frame(protocol, metering, done, event.as_ref(), Some(&mut record));
                assert!(record.reader.reported());
                let settled = record.reader.settle(true, true);
                assert_eq!(settled.usage.prompt_tokens, 3);
                assert_eq!(settled.usage.completion_tokens, 38);
                assert_eq!(settled.usage.upstream_total_tokens, 41);
                assert_eq!(settled.charged_tokens, 0);

                for upstream in [
                    "https://upstream.example/v1/embeddings",
                    "https://upstream.example/v1/images/generations",
                    "https://upstream.example/v1/chat/completions?target=/v1/audio/speech",
                    "not a url",
                ] {
                    let metering =
                        forwarded_metering_protocol(protocol, raw_shape, inbound, upstream);
                    assert_eq!(metering, expected, "{inbound} -> {upstream}");
                    assert!(StreamRecord::new(metering, "m", &request).is_none());
                }
            }
        }
    }

    const SPEECH_DELTA: &str =
        "event: speech.audio.delta\ndata: {\"type\":\"speech.audio.delta\",\"audio\":\"AAAA\"}\n\n";
    const SPEECH_DONE: &str = concat!(
        "event: speech.audio.done\n",
        "data: {\"type\":\"speech.audio.done\",\"usage\":{\"input_tokens\":3,\"output_tokens\":38,\"total_tokens\":41}}\n\n",
    );
    const SPEECH_TYPED_REQUEST: &str =
        r#"{"model":"gpt-4o-mini-tts","input":"hello","voice":"alloy","stream_format":"sse"}"#;
    const SPEECH_RAW_REQUEST: &str =
        r#"{"model":"gpt-4o-mini-tts","text":"hello","voice":"alloy","stream_format":"sse"}"#;
    const SPEECH_CHAT_REQUEST: &str =
        r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hello"}]}"#;

    #[tokio::test]
    async fn speech_terminal_event_ends_only_speech_streams() {
        let done = serde_json::json!({
            "type": "speech.audio.done",
            "usage": {"input_tokens": 3, "output_tokens": 38, "total_tokens": 41}
        });
        let request = Bytes::from_static(b"{}");
        for metering in [
            Metering::Speech,
            Metering::Chat,
            Metering::Anthropic,
            Metering::Responses,
            Metering::Completions,
        ] {
            let mut record = StreamRecord::new(metering, "m", &request).unwrap();
            record.observe(&done);
            assert_eq!(record.ended, metering == Metering::Speech, "{metering:?}");
            assert_eq!(
                record.complete(),
                metering == Metering::Speech,
                "{metering:?}"
            );
        }

        let mut chat = StreamRecord::new(Metering::Chat, "m", &request).unwrap();
        chat.observe(&serde_json::json!({"type": "message_stop"}));
        assert!(chat.complete());

        let frame = b"data: [DONE]\n\n";
        let mut chat = StreamRecord::new(Metering::Chat, "m", &request).unwrap();
        let event = frame_event(PassthroughProtocol::OpenaiChat, Metering::Chat, frame);
        read_frame(
            PassthroughProtocol::OpenaiChat,
            Metering::Chat,
            frame,
            event.as_ref(),
            Some(&mut chat),
        );
        assert!(chat.complete());
    }

    #[tokio::test]
    async fn raw_and_typed_speech_frames_record_usage_and_end_the_stream() {
        for body in [SPEECH_TYPED_REQUEST, SPEECH_RAW_REQUEST] {
            let request = Bytes::from_static(body.as_bytes());
            let protocol = detect_protocol(&request);
            let raw_shape = detect_raw_usage_shape(protocol, &request);
            let metering = metering_protocol(protocol, raw_shape, "/v1/audio/speech");
            assert_eq!(metering, Metering::Speech);

            let mut record = StreamRecord::new(metering, "gpt-4o-mini-tts", &request).unwrap();
            let delta = SPEECH_DELTA.as_bytes();
            let event = frame_event(protocol, metering, delta);
            let (parts, _, _) =
                read_frame(protocol, metering, delta, event.as_ref(), Some(&mut record));
            assert!(!record.ended);
            assert!(!record.reader.reported());
            if protocol == PassthroughProtocol::Raw {
                assert_eq!(parts.scan, "speech.audio.delta\nAAAA");
            }

            let done = SPEECH_DONE.as_bytes();
            let event = frame_event(protocol, metering, done);
            assert!(event.is_some(), "{protocol:?}");
            read_frame(protocol, metering, done, event.as_ref(), Some(&mut record));
            assert!(record.ended, "{protocol:?}");
            assert!(record.reader.reported(), "{protocol:?}");
            let settled = record.reader.settle(true, true);
            assert_eq!(settled.usage.prompt_tokens, 3);
            assert_eq!(settled.usage.completion_tokens, 38);
            assert_eq!(settled.charged_tokens, 0);
        }
        assert_eq!(
            detect_protocol(SPEECH_RAW_REQUEST.as_bytes()),
            PassthroughProtocol::Raw
        );
        assert_eq!(
            detect_protocol(SPEECH_TYPED_REQUEST.as_bytes()),
            PassthroughProtocol::OpenaiResponses
        );
        // Other raw streams still parse only labelled usage frames.
        assert!(frame_event(
            PassthroughProtocol::Raw,
            Metering::Opaque,
            SPEECH_DONE.as_bytes()
        )
        .is_none());
    }

    struct SpeechRouteFixture {
        state: crate::ProxyState,
        app: axum::Router,
        rx: tokio::sync::mpsc::Receiver<aisix_obs::UsageEvent>,
    }

    impl SpeechRouteFixture {
        fn new(upstream: &str) -> Self {
            use aisix_obs::UsageSink;

            let snap = AisixSnapshot::new();
            snap.provider_keys
                .insert(provider_key_entry("http://unused"));
            let mut key = apikey_entry("sk-caller", Some(&["*"]));
            key.value.rate_limit = Some(aisix_core::RateLimit {
                tpm: Some(1000),
                ..Default::default()
            });
            snap.apikeys.insert(key);
            snap.passthrough_routes.insert(inject_route(upstream));
            for (id, prefix, target) in [
                (
                    "route-rewritten-chat",
                    "/audio/speech",
                    "/v1/chat/completions",
                ),
                ("route-rewritten-speech", "/tts", "/v1/audio/speech"),
            ] {
                snap.passthrough_routes.insert(route_entry(
                    id,
                    serde_json::json!({
                        "name": id,
                        "path_prefix": prefix,
                        "target_url": format!("{upstream}{target}"),
                        "provider_key_id": PK_ID
                    }),
                ));
            }
            let (tx, rx) = tokio::sync::mpsc::channel(8);
            let state =
                crate::ProxyState::new(SnapshotHandle::new(snap), Arc::new(Hub::new()), &cfg())
                    .without_cache()
                    .with_usage_sink(UsageSink::new(tx));
            let app = crate::build_router(state.clone());
            Self { state, app, rx }
        }

        async fn send(
            &mut self,
            uri: &str,
            body: &'static str,
        ) -> (Result<Bytes, axum::Error>, aisix_obs::UsageEvent) {
            let req = Request::builder()
                .method("POST")
                .uri(uri)
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(axum::body::Body::from(body))
                .unwrap();
            let resp = self.app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{uri}");
            let bytes = to_bytes(resp.into_body(), 1 << 20).await;
            let event = tokio::time::timeout(std::time::Duration::from_secs(2), self.rx.recv())
                .await
                .expect("usage event was never emitted")
                .expect("usage_sink sender dropped");
            (bytes, event)
        }

        async fn tpm_used(&self) -> u64 {
            let limits = aisix_core::RateLimit {
                tpm: Some(1000),
                ..Default::default()
            };
            self.state
                .limiter
                .peek("k-1", &limits)
                .await
                .expect("the caller has a TPM limit")
                .tpm_used
        }
    }

    const SPEECH_CHAT_SSE: &str = concat!(
        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",",
        "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",",
        "\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":7,\"total_tokens\":12}}\n\n",
        "data: [DONE]\n\n",
    );

    #[tokio::test]
    async fn http_passthrough_speech_sse_emits_usage_without_consuming_tpm() {
        let sse = format!("{SPEECH_DELTA}{SPEECH_DONE}");
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/v1/audio/speech"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse.clone(), "text/event-stream"))
            .mount(&upstream)
            .await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(SPEECH_CHAT_SSE, "text/event-stream"),
            )
            .mount(&upstream)
            .await;
        let mut fixture = SpeechRouteFixture::new(&upstream.uri());

        for (uri, body) in [
            (
                "/passthrough/openai/v1/audio/speech?trace=1",
                SPEECH_TYPED_REQUEST,
            ),
            ("/passthrough/openai/v1/audio/speech", SPEECH_RAW_REQUEST),
            ("/tts", SPEECH_TYPED_REQUEST),
        ] {
            let (bytes, event) = fixture.send(uri, body).await;
            assert_eq!(bytes.unwrap().as_ref(), sse.as_bytes());
            assert_eq!(event.status_code, 200, "{uri}: {event:?}");
            assert_eq!(event.prompt_tokens, 3, "{uri}: {event:?}");
            assert_eq!(event.completion_tokens, 38, "{uri}: {event:?}");
            assert_eq!(event.total_tokens, 41, "{uri}: {event:?}");
            assert_eq!(event.modality_tokens.completion_audio_tokens, Some(38));
            assert!(!event.usage_estimated, "{uri}: {event:?}");
            assert_eq!(fixture.tpm_used().await, 0, "{uri}");
        }

        // The same limiter does charge a chat stream, so the zero above is
        // the speech exemption and not an unobserved limiter bucket.
        let (_, chat) = fixture
            .send(
                "/passthrough/openai/v1/chat/completions",
                SPEECH_CHAT_REQUEST,
            )
            .await;
        assert_eq!(chat.prompt_tokens, 5, "{chat:?}");
        assert_eq!(chat.completion_tokens, 7, "{chat:?}");
        assert_eq!(fixture.tpm_used().await, 12);
    }

    #[tokio::test]
    async fn rewritten_speech_path_to_chat_is_metered_and_charged_as_chat() {
        for streamed in [false, true] {
            let upstream = MockServer::builder().start().await;
            let response = if streamed {
                ResponseTemplate::new(200).set_body_raw(SPEECH_CHAT_SSE, "text/event-stream")
            } else {
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "id": "c1",
                    "object": "chat.completion",
                    "model": "gpt-4o",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "hi"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}
                }))
            };
            Mock::given(wm_method("POST"))
                .and(wm_path("/v1/chat/completions"))
                .respond_with(response)
                .expect(1)
                .mount(&upstream)
                .await;
            let mut fixture = SpeechRouteFixture::new(&upstream.uri());
            let (bytes, event) = fixture
                .send("/audio/speech?target=/v1/audio/speech", SPEECH_CHAT_REQUEST)
                .await;
            assert!(bytes.is_ok());
            assert_eq!(event.prompt_tokens, 5, "streamed={streamed}: {event:?}");
            assert_eq!(event.completion_tokens, 7, "streamed={streamed}: {event:?}");
            assert_eq!(fixture.tpm_used().await, 12, "streamed={streamed}");
        }
    }

    #[tokio::test]
    async fn failure_after_speech_done_is_reported_unless_the_stream_is_speech() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        for (uri, body, speech) in [
            (
                "/passthrough/openai/v1/audio/speech",
                SPEECH_TYPED_REQUEST,
                true,
            ),
            (
                "/passthrough/openai/v1/audio/speech",
                SPEECH_RAW_REQUEST,
                true,
            ),
            (
                "/passthrough/openai/v1/chat/completions",
                SPEECH_CHAT_REQUEST,
                false,
            ),
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                // Read the request before answering and closing the connection.
                let mut request = Vec::new();
                let mut buf = [0u8; 1024];
                loop {
                    let n = socket.read(&mut buf).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    request.extend_from_slice(&buf[..n]);
                    if let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n") {
                        if request.len() >= end + 4 + body.len() {
                            break;
                        }
                    }
                }
                let frames = if speech {
                    format!("{SPEECH_DELTA}{SPEECH_DONE}")
                } else {
                    format!(
                        "data: {{\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"hi\"}},\"finish_reason\":null}}]}}\n\n{SPEECH_DONE}"
                    )
                };
                let chunk = format!("{:x}\r\n{frames}\r\n", frames.len());
                socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n",
                    )
                    .await
                    .unwrap();
                socket.write_all(chunk.as_bytes()).await.unwrap();
                socket.flush().await.unwrap();
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                // Dropping the socket before the final chunk breaks the stream.
            });

            let mut fixture = SpeechRouteFixture::new(&format!("http://{addr}"));
            let (bytes, event) = fixture.send(uri, body).await;
            server.await.unwrap();
            if speech {
                assert!(bytes.is_ok(), "{uri}: {bytes:?}");
                assert_eq!(event.status_code, 200, "{event:?}");
                assert_eq!(event.prompt_tokens, 3, "{event:?}");
                assert_eq!(event.completion_tokens, 38, "{event:?}");
            } else {
                assert!(bytes.is_err(), "the caller must see the upstream failure");
                assert_ne!(event.status_code, 200, "{event:?}");
            }
        }
    }

    /// A null `id` or `model` costs only that field.
    #[tokio::test]
    async fn an_unnamed_chat_chunk_still_counts_its_text() {
        let request = Bytes::from_static(br#"{"messages":[{"role":"user","content":"hi"}]}"#);
        for unnamed in [
            serde_json::json!({"id": null, "model": null}),
            serde_json::json!({"model": "served"}),
        ] {
            let mut chunk = unnamed.clone();
            chunk["choices"] = serde_json::json!([{"index": 0, "delta": {"content": "an answer"}}]);
            let mut record = StreamRecord::new(Metering::Chat, "m", &request).unwrap();
            record.observe(&chunk);
            let record = record.reader.settle(true, true);
            assert!(record.usage.completion_tokens > 0, "{chunk}");

            let mut answer = unnamed;
            answer["choices"] = serde_json::json!([{"index": 0, "message": {"content": "an answer"}, "finish_reason": "stop"}]);
            answer["usage"] = serde_json::json!({"prompt_tokens": 1, "completion_tokens": 2});
            let record = crate::chat::read_relayed_answer(&answer, None).await;
            assert_eq!(record.finish_reason, "stop", "{answer}");
        }
    }

    #[test]
    fn captured_image_answers_carry_no_b64_json() {
        let body = br#"{"created":1,"data":[{"b64_json":"QUJD","revised_prompt":"a cat"}]}"#;
        for protocol in [
            PassthroughProtocol::Raw,
            PassthroughProtocol::OpenaiChat,
            PassthroughProtocol::OpenaiResponses,
        ] {
            let captured = response_capture_text(protocol, body, usize::MAX);
            assert!(!captured.contains("QUJD"), "{captured}");
            assert!(captured.contains("a cat"), "{captured}");
        }
        let replay = br#"{"output":[{"type":"image_generation_call","result":"QUJD"}]}"#;
        let captured =
            response_capture_text(PassthroughProtocol::OpenaiResponses, replay, usize::MAX);
        assert!(!captured.contains("QUJD"), "{captured}");
        // A model's answer is text, whatever it looks like.
        let answer = br#"{"choices":[{"message":{"content":"{\"b64_json\":\"QUJD\"}"}}]}"#;
        let captured = response_capture_text(PassthroughProtocol::OpenaiChat, answer, usize::MAX);
        assert!(captured.contains("QUJD"), "{captured}");
        let frame = b"data: {\"type\":\"image_generation.completed\",\"b64_json\":\"QUJD\"}\n\n";
        let captured = frame_capture_text(PassthroughProtocol::Raw, frame, "");
        assert!(captured.contains("omitted"), "{captured}");
        assert!(!captured.contains("QUJD"), "{captured}");
        let cut = b"data: {\"type\":\"image_generation.completed\",\"b64_json\":\"QUJD";
        for protocol in [
            PassthroughProtocol::Raw,
            PassthroughProtocol::OpenaiCompletions,
        ] {
            let captured = frame_capture_text(protocol, cut, "QUJD");
            assert!(captured.contains("omitted"), "{captured}");
            assert!(!captured.contains("QUJD"), "{captured}");
        }
    }

    #[test]
    fn push_capped_respects_byte_cap_on_char_boundaries() {
        let mut buf = String::new();
        push_capped(&mut buf, "héllo", Some(3));
        assert!(buf.len() <= 3);
        assert!(buf.starts_with('h'));
        push_capped(&mut buf, "more", None);
        assert!(buf.len() <= 3);
    }

    /// AISIX-Cloud#1330 / #1024: an input-guardrail block on a
    /// passthrough route leaves through `RouteError`, and the terminal
    /// event is built by the handler's failure branch — the only place a
    /// refused passthrough request appears in Logs at all.
    #[tokio::test]
    async fn blocked_request_names_the_policy_on_the_usage_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({})))
            .expect(0)
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry("http://unused"));
        snap.apikeys.insert(apikey_entry("sk-caller", Some(&["*"])));
        snap.passthrough_routes
            .insert(inject_route(&upstream.uri()));
        let g: aisix_core::Guardrail = serde_json::from_str(
            r#"{"name":"test-block","enabled":true,"hook_point":"input","fail_open":false,"kind":"keyword","patterns":[{"kind":"literal","value":"BLOCKME"}]}"#,
        )
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-1", g, 1));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        let handle = SnapshotHandle::new(snap);
        let app = crate::build_router(
            crate::ProxyState::new(handle, hub, &cfg())
                .without_cache()
                .with_usage_sink(UsageSink::new(tx)),
        );

        let req = Request::builder()
            .method("POST")
            .uri("/passthrough/openai/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                serde_json::json!({"model": "x", "messages": [{"role": "user", "content": "please BLOCKME"}]})
                    .to_string(),
            ))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("UsageEvent must be emitted for the refusal")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.guardrail_enforced_hits.len(), 1, "{ev:?}");
        assert_eq!(ev.guardrail_enforced_hits[0].guardrail_name, "test-block");
        assert_eq!(ev.guardrail_enforced_hits[0].hook, "input");
        assert_eq!(ev.guardrail_enforced_hits[0].action, "blocked");
        let wire = serde_json::to_string(&ev).unwrap();
        assert!(!wire.contains("BLOCKME"), "{wire}");
    }

    /// Every protocol's stream frame yields its text and tool-call
    /// arguments for the scan, and its reasoning only for the cap (#513).
    #[test]
    fn frame_parts_split_scan_text_from_reasoning_per_protocol() {
        let parts = |p, f: &str| frame_parts(p, metering_protocol(p, None, ""), f.as_bytes()).0;
        let a = parts(
            PassthroughProtocol::OpenaiChat,
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
        );
        assert_eq!((a.scan.as_str(), a.reasoning), ("hi", 0));
        let a = parts(
            PassthroughProtocol::OpenaiChat,
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"q\\\"\"}}\n\n",
        );
        assert_eq!(a.scan, "{\"q\"");
        let a = parts(
            PassthroughProtocol::OpenaiChat,
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"hmm\"}}\n\n",
        );
        assert_eq!((a.scan.as_str(), a.reasoning), ("", 3));
        let c = parts(
            PassthroughProtocol::OpenaiChat,
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"why\",\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{}\"}}]}}]}\n\n",
        );
        assert_eq!((c.scan.as_str(), c.reasoning), ("{}", 3));
        let r = parts(
            PassthroughProtocol::OpenaiResponses,
            "data: {\"type\":\"response.function_call_arguments.delta\",\"delta\":\"{\\\"a\\\":1}\"}\n\n",
        );
        assert_eq!(r.scan, "{\"a\":1}");
        let r = parts(
            PassthroughProtocol::OpenaiResponses,
            "data: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"plan\"}\n\n",
        );
        assert_eq!((r.scan.as_str(), r.reasoning), ("", 4));
        // A Raw payload without strings falls back to its full source text.
        let raw = parts(PassthroughProtocol::Raw, "data: {\"x\":1}\n\n");
        assert_eq!((raw.scan.as_str(), raw.held()), ("{\"x\":1}", 7));
        let frame = b"data: {\"state\":\"\\u0042LOCKME\",\"state\":\"clean\"}\n\n";
        let raw = frame_parts(PassthroughProtocol::Raw, Metering::Opaque, frame).0;
        assert_eq!(raw.scan, "BLOCKME\nclean");
        assert_eq!(
            frame_capture_text(PassthroughProtocol::Raw, frame, &raw.scan),
            r#"{"state":"\u0042LOCKME","state":"clean"}"#
        );
        let deep = deeply_nested_escaped_block_json();
        let frame = format!("data: {}\n\n", String::from_utf8_lossy(&deep));
        assert!(
            frame_parts(PassthroughProtocol::Raw, Metering::Opaque, frame.as_bytes())
                .0
                .scan
                .contains("BLOCKME"),
            "a valid deep Raw SSE payload must not fall back to escaped source"
        );
    }

    /// An Anthropic Messages body on the chat envelope is scanned in every
    /// slot the typed `/v1/messages` route scans.
    #[test]
    fn anthropic_request_blocks_and_system_are_request_scan_text() {
        let body = serde_json::json!({
            "model": "claude",
            "system": [{"type": "text", "text": "SYS"}],
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "THINK", "signature": "s"},
                    {"type": "tool_use", "id": "t", "name": "f", "input": {"q": "ARGS"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "text", "text": "RESULT"}]}
                ]}
            ]
        })
        .to_string();
        let text = request_guardrail_text(PassthroughProtocol::OpenaiChat, body.as_bytes());
        for slot in ["SYS", "THINK", "ARGS", "RESULT"] {
            assert!(text.contains(slot), "{slot} missing from {text}");
        }
    }

    #[test]
    fn nested_anthropic_tool_result_content_keeps_duplicate_source_order() {
        let body = br#"{"model":"claude","messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[{"type":"text","text":"FIRST"}],"content":[{"type":"text","text":"SECOND"}]}]}]}"#;
        let text = request_guardrail_text(PassthroughProtocol::OpenaiChat, body);
        let first = text.find("FIRST").expect("first content field is scanned");
        let second = text
            .find("SECOND")
            .expect("second content field is scanned");
        assert!(first < second, "{text}");
    }

    #[test]
    fn nested_anthropic_tool_result_content_within_work_cap_is_scanned() {
        let body = nested_anthropic_tool_result_request(32, "BLOCKME");
        let text = try_request_guardrail_text(PassthroughProtocol::OpenaiChat, &body)
            .expect("nested tool results within the structural-work cap remain evaluable");
        assert!(text.contains("BLOCKME"), "{text}");
    }

    #[test]
    fn nested_anthropic_tool_result_content_beyond_work_cap_is_unevaluable() {
        let body = nested_anthropic_tool_result_request(crate::json_splice::MAX_JSON_DEPTH, "safe");
        let error = try_request_guardrail_text(PassthroughProtocol::OpenaiChat, &body)
            .expect_err("nested tool results beyond the structural-work cap must not recurse");
        assert!(error.is_unevaluable(), "{error}");
    }

    #[test]
    fn over_depth_chat_messages_payload_is_unevaluable_before_source_selection() {
        let body = nested_chat_messages_payload(crate::json_splice::MAX_JSON_DEPTH + 1);
        assert_eq!(detect_protocol(&body), PassthroughProtocol::OpenaiChat);
        let error = try_request_guardrail_text(PassthroughProtocol::OpenaiChat, &body)
            .expect_err("a messages payload beyond the shared depth cap must not be selected");
        assert!(error.is_depth_exceeded(), "{error}");
    }

    #[test]
    fn malformed_chat_carriers_are_unevaluable_without_raw_fallback() {
        let cases: [&[u8]; 2] = [
            br#"{"messages":["forbidden"]}"#,
            br#"{"messages":[{"role":"user","content":["forbidden"]}]}"#,
        ];
        for body in cases {
            let error = try_request_guardrail_text(PassthroughProtocol::OpenaiChat, body)
                .expect_err("a malformed Chat carrier must not be treated as an empty scan");
            assert!(error.is_unevaluable(), "{error}");
            assert!(!error.is_depth_exceeded(), "{error}");
            assert!(
                !request_guardrail_text(PassthroughProtocol::OpenaiChat, body)
                    .contains("forbidden"),
                "opaque carrier source must not become guardrail text"
            );
        }
    }

    #[test]
    fn shallow_source_selector_makes_mismatched_or_invalid_json_unevaluable() {
        let cases: [&[u8]; 2] = [br#"{"messages":[}]"#, br#"{"messages":[forbidden]}"#];
        for body in cases {
            let error = try_request_guardrail_text(PassthroughProtocol::OpenaiChat, body)
                .expect_err("a malformed source selector must not produce an empty scan");
            assert!(error.is_unevaluable(), "{error}");
        }
    }

    #[test]
    fn shallow_selector_accepts_valid_large_json_numbers() {
        let body = br#"{"messages":[{"role":"user","content":"clean"}],"metadata":1e400}"#;
        assert_eq!(detect_protocol(body), PassthroughProtocol::OpenaiChat);
        assert!(try_request_guardrail_text(PassthroughProtocol::OpenaiChat, body).is_ok());
    }

    #[test]
    fn malformed_json_like_raw_probe_cannot_fallback_after_typed_media() {
        let malformed = br#"{"messages":[{"role":"user","content":[{"type":"image","source":{"data":"BLOCKME"}}]}],"broken":"#;
        assert_eq!(detect_protocol(malformed), PassthroughProtocol::Raw);
        let JsonProbe::Unevaluable(error) = probe_json(malformed) else {
            panic!("a malformed JSON-like root must retain its unsafe selector state");
        };
        assert!(error.is_unevaluable(), "{error}");
        assert!(
            try_request_guardrail_text(PassthroughProtocol::Raw, malformed)
                .expect_err("a malformed JSON-like Raw body cannot be source-scanned")
                .is_unevaluable()
        );

        let plain = b"plain raw BLOCKME";
        assert!(matches!(probe_json(plain), JsonProbe::Raw));
        let error = try_request_guardrail_text(PassthroughProtocol::Raw, plain)
            .expect_err("plain text is not JSON");
        assert!(!error.is_unevaluable(), "{error}");
        assert!(
            request_guardrail_text(PassthroughProtocol::Raw, plain).contains("BLOCKME"),
            "ordinary non-JSON Raw bodies retain their text fallback"
        );
    }

    /// A coding agent's long conversation, or one long document, is read whole.
    #[test]
    fn large_and_wide_bodies_are_read_whole() {
        let wide = |item: &str, last: &str| format!("{item},").repeat(5_000) + last;
        let message = r#"{"role":"user","content":"safe"}"#;
        let part = r#"{"type":"text","text":"safe"}"#;
        let long = "x".repeat(LARGE_TEXT_BYTES);
        for messages in [
            wide(message, r#"{"role":"user","content":"LAST"}"#),
            format!(
                r#"{{"role":"user","content":[{}]}}"#,
                wide(part, r#"{"type":"text","text":"LAST"}"#)
            ),
            format!(
                r#"{{"role":"user","content":[{{"type":"tool_result","content":[{}]}}]}}"#,
                wide(part, r#"{"type":"text","text":"LAST"}"#)
            ),
            format!(r#"{{"role":"user","content":"{long}LAST"}}"#),
        ] {
            let body = format!(r#"{{"messages":[{messages}]}}"#);
            assert_eq!(
                detect_protocol(body.as_bytes()),
                PassthroughProtocol::OpenaiChat
            );
            let scanned = request_guardrail_text(PassthroughProtocol::OpenaiChat, body.as_bytes());
            assert!(scanned.ends_with("LAST"));
        }

        for (protocol, body) in [
            (
                PassthroughProtocol::Raw,
                format!(r#"{{"state":"{long}LAST"}}"#),
            ),
            (
                PassthroughProtocol::OpenaiChat,
                format!(
                    r#"{{"choices":[{}]}}"#,
                    wide(
                        r#"{"message":{"content":"safe"}}"#,
                        r#"{"message":{"content":"LAST"}}"#
                    )
                ),
            ),
            (
                PassthroughProtocol::OpenaiResponses,
                format!(
                    r#"{{"output":[{}]}}"#,
                    wide(
                        r#"{"type":"message","content":"safe"}"#,
                        r#"{"type":"message","content":"LAST"}"#
                    )
                ),
            ),
        ] {
            let scanned = response_guardrail_text(protocol, body.as_bytes());
            assert!(scanned.ends_with("LAST"), "{protocol:?}");
        }
    }

    /// Buffered Anthropic and Responses replies are read slot by slot:
    /// text and tool input in, generated reasoning out.
    #[test]
    fn buffered_tool_calls_are_response_scan_text_and_reasoning_is_not() {
        let anthropic = serde_json::json!({
            "type": "message", "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "THINK"},
                {"type": "text", "text": "TEXT"},
                {"type": "tool_use", "id": "t", "name": "f", "input": {"q": "ARGS"}}
            ]
        })
        .to_string();
        let text = response_guardrail_text(PassthroughProtocol::OpenaiChat, anthropic.as_bytes());
        assert!(text.contains("TEXT") && text.contains("ARGS"));
        assert!(!text.contains("THINK"));
        let responses = serde_json::json!({
            "output": [{"type": "function_call", "name": "f", "arguments": "{\"q\":\"ARGS\"}"}]
        })
        .to_string();
        let text =
            response_guardrail_text(PassthroughProtocol::OpenaiResponses, responses.as_bytes());
        assert!(text.contains("ARGS"));
        let request = serde_json::json!({
            "input": [{"type": "function_call", "name": "f", "arguments": "{\"q\":\"ARGS\"}"}]
        })
        .to_string();
        let text = request_guardrail_text(PassthroughProtocol::OpenaiResponses, request.as_bytes());
        assert!(text.contains("ARGS"));
    }

    /// Relay `sse` through a passthrough route governed by `guardrail`, and
    /// return the `data:` payload of the refusal frame that ends it.
    async fn relayed_refusal_frame(sse: &str, guardrail: &str) -> serde_json::Value {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(sse.to_owned(), "text/event-stream"),
            )
            .mount(&upstream)
            .await;
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry("http://unused"));
        snap.apikeys.insert(apikey_entry("sk-caller", Some(&["*"])));
        snap.passthrough_routes
            .insert(inject_route(&upstream.uri()));
        let g: aisix_core::Guardrail = serde_json::from_str(guardrail).unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-1", g, 1));
        let req = Request::builder()
            .method("POST")
            .uri("/passthrough/openai/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                serde_json::json!({"model": "x", "stream": true, "max_tokens": 64,
                    "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
            ))
            .unwrap();
        let resp = build_app(snap).oneshot(req).await.unwrap();
        let status = resp.status();
        let wire = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&wire));
        let wire = String::from_utf8_lossy(&wire).into_owned();
        let frame = wire
            .split("\n\n")
            .find(|f| f.starts_with("event: error\n"))
            .unwrap_or_else(|| panic!("no refusal frame on the wire: {wire}"));
        assert!(!wire.contains("FORBIDDEN"), "held content leaked: {wire}");
        serde_json::from_str(frame.trim_start_matches("event: error\ndata: ")).unwrap()
    }

    const OUTPUT_KEYWORD_BLOCK: &str = r#"{"name":"out-block","enabled":true,"hook_point":"output","kind":"keyword","patterns":[{"kind":"literal","value":"FORBIDDEN"}]}"#;
    const OUTPUT_CAP_FAIL_CLOSED: &str = r#"{"name":"out-cap","enabled":true,"hook_point":"output","kind":"azure_content_safety_text_moderation","endpoint":"http://127.0.0.1:1","api_key":"k","stream_processing_mode":"buffer_full","max_buffer_bytes":4,"on_buffer_exceeded":"fail_closed"}"#;
    const OUTPUT_FAIL_OPEN: &str = r#"{"name":"out-open","enabled":true,"hook_point":"output","kind":"openai_moderation","endpoint":"http://127.0.0.1:1","api_key":"k","output_fail_open":true}"#;

    const ANTHROPIC_SSE: &str = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude\",\"usage\":{\"input_tokens\":3,\"output_tokens\":0}}}\n\n\
event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"say FORBIDDEN now\"}}\n\n\
event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":3}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

    const OPENAI_SSE: &str = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"say FORBIDDEN now\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";

    const MALFORMED_SUPPLEMENTAL_SSE: &str = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"input\":\"clean\",\"name\":1}}\n\n";

    /// A refusal ending a relayed Anthropic Messages stream is the frame
    /// `/v1/messages` emits for it: an SDK-legal `error.type` and the
    /// refusal named on `error.code`.
    #[tokio::test]
    async fn a_relayed_anthropic_stream_is_refused_in_the_anthropic_shape() {
        let v = relayed_refusal_frame(ANTHROPIC_SSE, OUTPUT_KEYWORD_BLOCK).await;
        assert_eq!(v["type"], "error", "{v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
        assert_eq!(v["error"]["code"], "content_filter", "{v}");
        assert!(v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("out-block"));

        let v = relayed_refusal_frame(ANTHROPIC_SSE, OUTPUT_CAP_FAIL_CLOSED).await;
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
        assert_eq!(v["error"]["code"], "guardrail_unavailable", "{v}");
    }

    /// On an OpenAI chat stream the refusal frame is the buffered 422 body:
    /// `guardrail_unavailable` on a fail-closed refusal, no code on a policy
    /// block.
    #[tokio::test]
    async fn a_relayed_openai_stream_is_refused_in_the_openai_shape() {
        let v = relayed_refusal_frame(OPENAI_SSE, OUTPUT_KEYWORD_BLOCK).await;
        assert_eq!(v["error"]["type"], "content_filter", "{v}");
        assert!(v["error"].get("code").is_none(), "{v}");
        assert!(v.get("type").is_none(), "{v}");

        let v = relayed_refusal_frame(OPENAI_SSE, OUTPUT_CAP_FAIL_CLOSED).await;
        assert_eq!(v["error"]["type"], "content_filter", "{v}");
        assert_eq!(v["error"]["code"], "guardrail_unavailable", "{v}");
    }

    #[tokio::test]
    async fn a_malformed_supplemental_stream_selector_ignores_output_fail_open() {
        let v = relayed_refusal_frame(MALFORMED_SUPPLEMENTAL_SSE, OUTPUT_FAIL_OPEN).await;
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
        assert_eq!(v["error"]["code"], "guardrail_unavailable", "{v}");
    }

    /// A chat stream over an `openai_chat` passthrough route under a `pii`
    /// row in `window` mode: what the caller reads and the usage event.
    async fn route_window_case(parts: &[&str]) -> (StatusCode, String, aisix_obs::UsageEvent) {
        use aisix_obs::UsageSink;
        let mut sse = String::new();
        for c in parts {
            sse.push_str(&format!(
                "data: {}\n\n",
                serde_json::json!({"id": "c1", "object": "chat.completion.chunk", "model": "gpt-4o-mini",
                    "choices": [{"index": 0, "delta": {"content": c}, "finish_reason": null}]})
            ));
        }
        sse.push_str("data: [DONE]\n\n");
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .mount(&upstream)
            .await;
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry("http://unused"));
        snap.apikeys.insert(apikey_entry("sk-caller", Some(&["*"])));
        snap.passthrough_routes.insert(route_entry(
            "route-1",
            serde_json::json!({
                "name": "openai-tunnel",
                "path_prefix": "/passthrough/openai",
                "target_url": upstream.uri(),
                "provider_key_id": PK_ID,
                "protocol": "openai_chat",
            }),
        ));
        let g: aisix_core::Guardrail = serde_json::from_value(serde_json::json!({
            "name": "window-row", "enabled": true, "hook_point": "output", "kind": "pii",
            "detectors": [{"type": "jwt", "action": "block"}],
            "stream_processing_mode": "window", "window_size": 24, "window_overlap_size": 4,
        }))
        .unwrap();
        crate::seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-1", g, 1));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = crate::build_router(
            crate::ProxyState::new(SnapshotHandle::new(snap), Arc::new(Hub::new()), &cfg())
                .without_cache()
                .with_usage_sink(UsageSink::new(tx)),
        );
        let req = Request::builder()
            .method("POST")
            .uri("/passthrough/openai/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                serde_json::json!({"model": "x", "stream": true, "messages": [{"role": "user", "content": "hi"}]})
                    .to_string(),
            ))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        let status = resp.status();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
        let ev = tokio::time::timeout(std::time::Duration::from_millis(2000), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage_sink sender dropped");
        (status, body, ev)
    }

    const ROUTE_WINDOW_TEXT: [&str; 6] = [
        "The quick brown fox ",
        "jumps over the dog. ",
        "More filler text to ",
        "fill the windows. ",
        "And then some more. ",
        "The end. ",
    ];

    #[tokio::test]
    async fn route_window_releases_a_clean_stream_whole() {
        let (status, body, ev) = route_window_case(&ROUTE_WINDOW_TEXT).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        for part in ROUTE_WINDOW_TEXT {
            assert!(body.contains(part), "{part} missing: {body}");
        }
        assert!(body.contains("[DONE]"), "{body}");
        assert!(!ev.guardrail_blocked);
    }

    #[tokio::test]
    async fn route_window_block_keeps_earlier_windows_and_withholds_the_blocking_one() {
        const JWT: &str = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
        let mut parts = ROUTE_WINDOW_TEXT.to_vec();
        parts.insert(4, JWT);
        parts.insert(5, " after. ");
        let (status, body, ev) = route_window_case(&parts).await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains("The quick brown fox "), "{body}");
        assert!(!body.contains(JWT), "{body}");
        assert!(!body.contains("The end. "), "{body}");
        assert!(ev.guardrail_blocked);
    }

    /// The abandoned stream's counts, per protocol: what was reported stands
    /// (a `message_start` output count is a placeholder), the rest is counted
    /// from the request and what was generated.
    #[test]
    fn an_abandoned_stream_estimates_only_what_was_not_reported() {
        let request = Bytes::from(
            serde_json::json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hello there"}],
                "input": "hello there",
            })
            .to_string(),
        );
        let text = "The regional sales team grew revenue in every month.";
        let output = u64::from(crate::token_estimate::count_text("m", text));
        let charge = |metering, events: &[serde_json::Value], delivered| {
            let mut record = StreamRecord::new(metering, "m", &request);
            for event in events {
                let frame = format!("data: {event}\n\n");
                let protocol = match metering {
                    Metering::Responses => PassthroughProtocol::OpenaiResponses,
                    Metering::Anthropic => PassthroughProtocol::AnthropicMessages,
                    _ => PassthroughProtocol::OpenaiChat,
                };
                read_frame(
                    protocol,
                    metering,
                    frame.as_bytes(),
                    Some(event),
                    record.as_mut(),
                );
            }
            let record = record.unwrap();
            assert!(record.estimable());
            let settled = record.reader.settle(delivered, true);
            aisix_ratelimit::TokenCharge::new(settled.charged_tokens, settled.usage_estimated)
        };

        let start = serde_json::json!({"type": "message_start", "message": {"usage": {
            "input_tokens": 100, "output_tokens": 1, "cache_read_input_tokens": 50}}});
        let block = serde_json::json!({"type": "content_block_delta", "index": 0,
            "delta": {"type": "text_delta", "text": text}});
        let end = serde_json::json!({"type": "message_delta", "usage": {"output_tokens": 7}});
        // The same stream behind an Anthropic- and a chat-identified request.
        for metering in [Metering::Anthropic, Metering::Chat] {
            let cut = charge(metering, &[start.clone(), block.clone()], true);
            assert_eq!((cut.tokens, cut.estimated), (150 + output, true));
            let undelivered = charge(metering, &[start.clone(), block.clone()], false);
            assert_eq!((undelivered.tokens, undelivered.estimated), (150, false));
            let whole = charge(metering, &[start.clone(), block.clone(), end.clone()], true);
            assert_eq!((whole.tokens, whole.estimated), (157, false));
        }

        let delta = serde_json::json!({"type": "response.output_text.delta", "delta": text});
        let zeros = serde_json::json!({"type": "response.in_progress",
            "response": {"usage": {"input_tokens": 0, "output_tokens": 0}}});
        for events in [&[delta.clone()][..], &[zeros, delta]] {
            let cut = charge(Metering::Responses, events, true);
            assert!(cut.estimated && cut.tokens > output, "{cut:?}");
        }
        let chat = serde_json::json!({"choices": [{"index": 0, "delta": {"content": text}}]});
        let cut = charge(Metering::Chat, &[chat], true);
        assert!(cut.estimated && cut.tokens > output, "{cut:?}");
    }

    /// The upstream answered without usage, and the caller hung up while the
    /// gateway was still counting the answer: the one row filed bills what
    /// was counted, to the route's key.
    #[tokio::test]
    async fn an_answer_abandoned_while_it_is_counted_is_still_billed() {
        let upstream = MockServer::builder().start().await;
        Mock::given(wm_method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "c", "object": "chat.completion", "model": "served",
                "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "word ".repeat(5_000)}}],
            })))
            .mount(&upstream)
            .await;
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(provider_key_entry("http://unused"));
        snap.apikeys.insert(apikey_entry("sk-caller", Some(&["*"])));
        snap.passthrough_routes.insert(route_entry(
            "route-1",
            serde_json::json!({
                "name": "openai-tunnel",
                "path_prefix": "/passthrough/openai",
                "target_url": upstream.uri(),
                "provider_key_id": PK_ID,
            }),
        ));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = crate::build_router(
            crate::ProxyState::new(SnapshotHandle::new(snap), Arc::new(Hub::new()), &cfg())
                .without_cache()
                .with_usage_sink(aisix_obs::UsageSink::new(tx)),
        );
        let req = Request::builder()
            .method("POST")
            .uri("/passthrough/openai/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                r#"{"model": "x", "messages": [{"role": "user", "content": "hi"}]}"#,
            ))
            .unwrap();

        let held = crate::estimate_pool::hold_every_slot().await;
        let outcome =
            tokio::time::timeout(std::time::Duration::from_millis(500), app.oneshot(req)).await;
        // The pool is shared with every other test in this binary.
        drop(held);
        assert!(outcome.is_err(), "the count never waited for the pool");

        let ev = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("usage_sink sender dropped");
        assert_eq!(ev.status_code, crate::CLIENT_CLOSED_REQUEST, "{ev:?}");
        assert!(ev.completion_tokens >= 4_900, "{ev:?}");
        assert!(ev.usage_estimated, "{ev:?}");
        assert_eq!(ev.requested_model, "x");
        assert_eq!(ev.provider_key_id, PK_ID);
        assert_eq!(ev.passthrough_route_name, "openai-tunnel");
        assert!(rx.try_recv().is_err(), "one call, one row");
    }
}
