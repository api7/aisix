//! aisix-proxy — client-facing proxy router (`:3000`).
//!
//! Mounts the OpenAI-compatible surface:
//! - `GET  /livez`
//! - `POST /v1/chat/completions` (streaming + non-streaming)
//!
//! Handlers run behind the [`AuthenticatedKey`] extractor which reads
//! the Bearer token (or `x-api-key` fallback) and looks the key up in
//! the current [`AisixSnapshot`]. Model authorisation is enforced per
//! request against `ApiKey::allowed_models`. Upstream calls are
//! dispatched through the [`aisix_gateway::Hub`] to the registered
//! `Bridge` for the Model's provider.
//!
//! Errors surface as OpenAI-style envelopes:
//!
//! ```json
//! {"error":{"message":"…","type":"…"}}
//! ```
//!
//! Status codes follow [`crate::error::ProxyError::status`] — spec §3 auth
//! rules (401/403), `Bridge` mapping preserves upstream 4xx and collapses
//! upstream 5xx to 502.

#![forbid(unsafe_code)]
#![deny(rust_2018_idioms)]

mod a2a;
mod a2a_output;
mod answer_finish;
mod answer_json;
mod attempt;
mod attribution;
mod audio;
mod auth;
pub mod background;
mod batch_lines;
pub mod budget;
mod cancel;
mod chat;
mod chunk_window;
mod client_ip;
mod completions;
mod context_pin;
pub(crate) mod cooldown;
mod count_tokens;
mod decisions;
mod decisions_convert;
mod dispatch;
mod dispatch_plan;
mod ebml;
mod effort_mapping;
mod embeddings;
mod ensemble;
mod error;
mod error_translate;
mod estimate_pool;
mod form_body;
pub use estimate_pool::configure as configure_estimate_pool;
mod gemini;
#[cfg(test)]
mod guardrail_blocked_telemetry;
#[cfg(test)]
mod guardrail_coverage;
mod guardrail_embedder;
mod guardrail_stream;
mod headroom;
pub mod health;
mod held_content;
mod host;
mod hosted_tools;
mod http_client;
mod images;
mod images_edits;
mod job_ids;
mod jobs;
mod json;
mod json_splice;
mod jwt;
mod jwt_index;
mod layers;
mod mcp;
mod mcp_auth;
mod mcp_oauth;
mod mcp_oauth_login;
mod messages;
mod model_echo;
mod model_resolve;
mod models;
mod nvidia_rerank;
mod operation;
mod passthrough_route;
mod policy_index;
mod quota;
mod realtime;
mod redact;
mod reject;
mod render;
mod request_body;
mod request_body_account;
mod request_body_stall;
mod request_file_ids;
mod request_id;
mod request_metrics;
mod rerank;
mod responses;
mod responses_affinity;
mod responses_bridge;
mod responses_upstream;
mod rewrite;
mod routing;
mod semantic;
mod session_affinity;
mod session_id;
mod span_facts;
mod sse_diagnostics;
pub mod sse_keepalive;
mod sse_window;
mod state;
mod stream_tail;
mod stream_timeout;
mod stream_window;
#[cfg(test)]
mod test_log;
mod token_estimate;
mod transcript_words;
mod unsized_audio;
mod usage_attr;
/// The `model` metric label for a request that resolved no model. Exported
/// because the retirement sweep's liveness predicate lives in the server
/// crate and must recognise it as a placeholder — spelling it there as a
/// literal would let this constant change underneath it and start retiring
/// live series.
pub use usage_attr::UNRESOLVED_MODEL_LABEL;
mod util;
mod videos;

pub use aisix_obs::DownstreamTlsInfo;
pub use auth::AuthenticatedKey;
pub use error::{ErrorEnvelope, ProxyError};
pub use health::{
    HealthTracker, LivezState, ModelRuntimeStatusTracker, RuntimeStatus, RuntimeStatusSnapshot,
};
pub use held_content::holdback_bytes;
pub use request_body_account::in_flight_request_bodies;
pub use request_id::DownstreamScheme;
pub use state::{CacheBackends, ProxyState, SemanticRedisCell};

use std::future::Future;

use aisix_obs::{AccessLog, CancelledLabels};
use axum::extract::State;
use axum::http::{header, HeaderValue, Request};
use axum::middleware;
use axum::response::Response;
use axum::routing::{any, get, post};
use axum::Router;
use tower::ServiceBuilder;
use tower_http::set_header::SetResponseHeaderLayer;

/// Product token emitted in the `Server` response header. Format follows
/// RFC 9110 §10.2.4 (`product/version`) and matches the convention used
/// by adjacent gateways (APISIX, nginx, kong). Version is
/// [`aisix_core::BUILD_VERSION`]: the release tag on release builds,
/// `dev+sha-<sha>` or `dev` otherwise.
static SERVER_HEADER_VALUE: std::sync::LazyLock<HeaderValue> = std::sync::LazyLock::new(|| {
    HeaderValue::from_str(&format!("AISIX/{}", &*aisix_core::BUILD_VERSION))
        .expect("build version must be a valid ASCII header value")
});

/// Build the proxy router. Mounts `/livez` plus the
/// OpenAI-compatible proxy surface.
pub fn build_router(state: ProxyState) -> Router {
    let body_limit = state.request_body_limit_bytes;
    let router = Router::new()
        .route("/livez", get(livez))
        .route("/readyz", get(readyz))
        .route("/v1/models", get(models::list_models))
        .route("/v1beta/models/*model_action", any(gemini::entry))
        .route("/v1/models/*model_action", any(gemini::entry))
        .route("/v1beta1/projects/:project/locations/:location/publishers/google/models/*model_action", any(gemini::entry))
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route("/v1/completions", post(completions::completions))
        .route("/v1/embeddings", post(embeddings::embeddings))
        .route("/v1/images/generations", post(images::image_generations))
        .route("/v1/images/edits", post(images_edits::image_edits))
        .route("/v1/messages", post(messages::messages))
        .route(
            "/v1/messages/count_tokens",
            post(count_tokens::count_tokens),
        )
        .route("/v1/rerank", post(rerank::rerank))
        .route("/v1/systemone", post(decisions::systemone))
        .route("/v1/decisions", post(decisions::decisions))
        .route("/v1/responses", post(responses::responses))
        .route(
            "/v1/responses/input_tokens",
            post(count_tokens::input_tokens),
        )
        .route("/v1/audio/transcriptions", post(audio::transcriptions))
        .route("/v1/audio/translations", post(audio::translations))
        .route("/v1/audio/speech", post(audio::speech))
        // Unified video-generation surface (AISIX-Cloud#1118 Phase 1):
        // submit → poll → fetch. Auth/ACL/quota enforced inside the
        // handlers; the GET routes are exempt from model-level rate
        // limits by design (see videos.rs).
        .route("/v1/videos", post(videos::create_video))
        .route("/v1/videos/:id", get(videos::get_video))
        .route("/v1/videos/:id/content", get(videos::video_content))
        // OpenAI Realtime WebSocket relay (#721). Auth/ACL/quota are
        // enforced pre-upgrade inside the handler.
        .route("/v1/realtime", get(realtime::realtime))
        .route("/api-ws/v1/inference", get(realtime::fun_asr::inference))
        // Files / Batches / Fine-tuning jobs surface (#720). Provider
        // routing rides the gateway-encoded resource ids; see jobs.rs.
        .route(
            "/v1/files",
            post(jobs::create_file).get(jobs::list_files),
        )
        .route(
            "/v1/files/:id",
            get(jobs::get_file).delete(jobs::delete_file),
        )
        .route("/v1/files/:id/content", get(jobs::file_content))
        .route(
            "/v1/batches",
            post(jobs::create_batch).get(jobs::list_batches),
        )
        .route("/v1/batches/:id", get(jobs::get_batch))
        .route("/v1/batches/:id/cancel", post(jobs::cancel_batch))
        .route(
            "/v1/fine_tuning/jobs",
            post(jobs::create_ft_job).get(jobs::list_ft_jobs),
        )
        .route("/v1/fine_tuning/jobs/:id", get(jobs::get_ft_job))
        .route(
            "/v1/fine_tuning/jobs/:id/cancel",
            post(jobs::cancel_ft_job),
        )
        // RFC 9728 Protected Resource Metadata for the /mcp OAuth surface
        // (AISIX-Cloud#1143). Unauthenticated by design — discovery must
        // precede auth; 404 while the surface is dormant. Both the root
        // and the path-insertion form are served: spec-strict clients
        // resolve the latter, while several mainstream clients ignore
        // path segments and fetch the former. `any(...)` — not `get` —
        // so a dormant environment keeps answering the bare 404 axum's
        // fallback produced before these routes existed, for every
        // method; the handler does the GET/HEAD gate itself.
        .route(
            "/.well-known/oauth-protected-resource",
            any(mcp_auth::protected_resource_metadata),
        )
        .route(
            "/.well-known/oauth-protected-resource/mcp",
            any(mcp_auth::protected_resource_metadata),
        )
        // Sign-in surface of `oauth2_authorization_code` MCP servers. Outside
        // the challenge middleware below: a refused credential here answers
        // as an OAuth client error, and points at nothing else to discover.
        .route(
            "/.well-known/oauth-protected-resource/mcp/:server",
            get(mcp_oauth::protected_resource),
        )
        .route(
            "/.well-known/oauth-authorization-server/mcp/:server",
            get(mcp_oauth::authorization_server),
        )
        .route(
            "/mcp/:server/.well-known/openid-configuration",
            get(mcp_oauth::authorization_server),
        )
        .route("/mcp/:server/.well-known/jwks.json", get(mcp_oauth::jwks))
        .route("/mcp/:server/oauth/register", post(mcp_oauth::register))
        .route("/mcp/:server/oauth/authorize", get(mcp_oauth::authorize))
        .route("/mcp/:server/oauth/token", post(mcp_oauth::token))
        .route(
            "/mcp/:server/oauth/credential",
            axum::routing::delete(mcp_oauth::delete_credential),
        )
        .route("/mcp-oauth/callback", get(mcp_oauth_login::callback))
        .route(
            "/mcp-oauth/login/callback",
            get(mcp_oauth_login::login_callback),
        )
        .route("/mcp-oauth/consent", post(mcp_oauth_login::consent))
        // Downstream-facing MCP gateway. Authentication (AISIX API key or,
        // with trust providers configured, an IdP-issued JWT) is enforced
        // inside the handler via the `AuthenticatedKey` extractor.
        // `/mcp/{server}` is the single-server variant (original tool names);
        // the static `/mcp/` route wins over the param route for that path.
        // The nested router scopes the OAuth challenge middleware to the
        // whole /mcp surface — scoped endpoint included, since a standard
        // client may connect straight to `/mcp/{server}` and needs the same
        // `WWW-Authenticate` discovery hint from its 401 (AISIX-Cloud#1143).
        .merge(
            Router::new()
                .route("/mcp", any(mcp::mcp_endpoint))
                .route("/mcp/", any(mcp::mcp_endpoint))
                .route("/mcp/:server", any(mcp::mcp_scoped_endpoint))
                .route_layer(middleware::from_fn_with_state(
                    state.clone(),
                    mcp_auth::challenge_middleware,
                )),
        )
        // Downstream-facing A2A gateway. One route per registered agent; the
        // agent's card (with the service URL rewritten to the gateway) is served
        // at the RFC 8615 well-known path under it. Authentication (AISIX API
        // key) is enforced inside the handlers via `AuthenticatedKey`.
        .route("/a2a/:agent", post(a2a::a2a_endpoint))
        .route(
            "/a2a/:agent/.well-known/agent-card.json",
            get(a2a::a2a_agent_card),
        )
        // Path-prefix passthrough routes match here, AFTER every typed
        // route has had its chance — a route can never shadow the
        // gateway's own API. No-match requests keep the plain 404 inside
        // the handler.
        // Registered before the layers so fallback traffic gets the same
        // body-limit / telemetry / Server-header treatment as the routes.
        .fallback(passthrough_route::entry)
        // After every route is added: it applies only to the routes that
        // exist when it is called.
        .method_not_allowed_fallback(reject::method_not_allowed);
    let router = apply_shared_proxy_layers(router, &state, body_limit).with_state(state.clone());

    // The host-dispatch target: the same fallback handler behind the SAME
    // shared layer stack, so a foreign-host request keeps the body-limit
    // fast path, the in-flight/cancel telemetry, and the Server-header
    // override — dispatching to the bare handler would silently shed all
    // three (and let an upstream Server header leak through).
    let host_entry_stack = apply_shared_proxy_layers(
        Router::new().fallback(passthrough_route::entry),
        &state,
        body_limit,
    )
    .with_state(state.clone());

    // Host-based passthrough-route dispatch. A request whose `Host`
    // matches an enabled route's `hosts` was never addressed to this
    // gateway's own API (forward-proxy traffic delivered with the
    // original host), so it must not fall into a typed route that
    // happens to share the path. URL rewriting runs before this dispatch,
    // so both host and path routes see the rewritten URI.
    //
    // `Router::layer` middleware runs AFTER route matching, so a URI
    // rewritten there could never change which route matches. Serving the
    // whole router as the fallback of an outer router — whose "routing"
    // trivially resolves to that fallback — gives everything that comes
    // before routing a genuine seat in front of it.
    Router::new().fallback_service(layers::BeforeRouting::new(state, router, host_entry_stack))
}

/// The per-request layers every proxy-listener path shares, applied to the
/// main route stack AND the host-dispatch entry stack so the two cannot
/// drift (a layer added to one but not the other silently exempts
/// foreign-host traffic from it). Innermost→outermost:
///
/// - `DefaultBodyLimit`: wire the configured cap into axum's request-body
///   extractor chain (`Json<T>` defers to `Bytes`, which honors this
///   layer). Without it, axum 0.7 falls back to its built-in 2 MiB
///   default, which silently rejects bodies in the 2 MiB-to-cap band with
///   a stock `BytesRejection` (NOT the OpenAI envelope). `0` = no cap —
///   `disable()` rather than omitting the layer, because omitting it
///   would fall back to axum's 2 MiB, not to "unlimited".
/// - `enforce_request_body_limit`: short-circuits the Content-Length-known
///   oversize case ahead of the extractors; the extractor-chain layer
///   above catches chunked / size-mismatched bodies.
/// - `record_request_telemetry`: one layer for both per-request telemetry
///   guards — the in-flight gauge and the client-cancel recorder. Sits
///   outside the body-limit layers so a hang-up during body upload is
///   captured too, and inside `ensure_request_id` so the emitted line
///   carries the same request id the caller was handed.
/// - `SetResponseHeaderLayer(Server)`: identify the data plane on every
///   response, including error envelopes and short-circuited responses.
///   `overriding` (vs `if_not_present`) ensures the gateway's identity is
///   authoritative — any Server header set by inner handlers or proxied
///   from an upstream is replaced, so client-visible Server never leaks
///   provider identity.
fn apply_shared_proxy_layers(
    router: Router<ProxyState>,
    state: &ProxyState,
    body_limit: usize,
) -> Router<ProxyState> {
    // One `layer` call for all: each one boxes the service and its future
    // once more. A `ServiceBuilder` lists them outermost first.
    router.layer(
        ServiceBuilder::new()
            .layer(SetResponseHeaderLayer::overriding(
                header::SERVER,
                SERVER_HEADER_VALUE.clone(),
            ))
            // `record_request_telemetry` around `enforce_request_body_limit`.
            .layer(layers::RequestLayers::layer(state.clone()))
            .layer(if body_limit > 0 {
                axum::extract::DefaultBodyLimit::max(body_limit)
            } else {
                axum::extract::DefaultBodyLimit::disable()
            }),
    )
}

/// Collapse a raw request path to a fixed route template so metric labels
/// stay bounded regardless of caller-supplied path segments. Keep this
/// allowlist in sync with the routes registered in `build_router`; any
/// unrecognized path (including unmatched 404s) maps to `"other"`.
fn normalize_endpoint_label(path: &str) -> &'static str {
    if let Some((_, action)) = gemini::path(path) {
        return gemini::endpoint(action);
    }
    match path {
        "/v1beta/models/*model_action"
        | "/v1/models/*model_action"
        | "/v1beta1/projects/:project/locations/:location/publishers/google/models/*model_action" => {
            gemini::ENDPOINT
        }
        "/livez" => "/livez",
        "/readyz" => "/readyz",
        "/v1/models" => "/v1/models",
        "/.well-known/oauth-protected-resource" => "/.well-known/oauth-protected-resource",
        "/.well-known/oauth-protected-resource/mcp" => "/.well-known/oauth-protected-resource/mcp",
        "/v1/chat/completions" => "/v1/chat/completions",
        "/v1/completions" => "/v1/completions",
        "/v1/embeddings" => "/v1/embeddings",
        "/v1/images/generations" => "/v1/images/generations",
        "/v1/images/edits" => "/v1/images/edits",
        "/v1/messages" => "/v1/messages",
        "/v1/messages/count_tokens" => "/v1/messages/count_tokens",
        "/v1/rerank" => "/v1/rerank",
        "/v1/systemone" => "/v1/systemone",
        "/v1/decisions" => "/v1/decisions",
        "/v1/responses" => "/v1/responses",
        "/v1/responses/input_tokens" => "/v1/responses/input_tokens",
        "/v1/audio/transcriptions" => "/v1/audio/transcriptions",
        "/v1/audio/translations" => "/v1/audio/translations",
        "/v1/audio/speech" => "/v1/audio/speech",
        "/v1/videos" => "/v1/videos",
        "/mcp" | "/mcp/" => "/mcp",
        "/v1/realtime" => "/v1/realtime",
        "/api-ws/v1/inference" => "/api-ws/v1/inference",
        "/v1/files" => "/v1/files",
        "/v1/batches" => "/v1/batches",
        "/v1/fine_tuning/jobs" => "/v1/fine_tuning/jobs",
        // `/v1/videos/:id` and `/v1/videos/:id/content` collapse together:
        // the id is the only thing that varies and neither is worth its own
        // series.
        _ if path.starts_with("/v1/videos/") => "/v1/videos/:id",
        _ if path.starts_with("/v1/files/") => "/v1/files/:id",
        _ if path.starts_with("/v1/batches/") => "/v1/batches/:id",
        _ if path.starts_with("/v1/fine_tuning/jobs/") => "/v1/fine_tuning/jobs/:id",
        _ if path.starts_with("/.well-known/oauth-protected-resource/mcp/") => {
            "/.well-known/oauth-protected-resource/mcp/{server}"
        }
        _ if path.starts_with("/.well-known/oauth-authorization-server/mcp/") => {
            "/.well-known/oauth-authorization-server/mcp/{server}"
        }
        "/mcp-oauth/callback" => "/mcp-oauth/callback",
        "/mcp-oauth/login/callback" => "/mcp-oauth/login/callback",
        "/mcp-oauth/consent" => "/mcp-oauth/consent",
        _ if path.starts_with("/mcp/") => match path.split('/').nth(3) {
            None => "/mcp/{server}",
            Some(".well-known") if path.ends_with("/.well-known/openid-configuration") => {
                "/mcp/{server}/.well-known/openid-configuration"
            }
            Some(".well-known") if path.ends_with("/.well-known/jwks.json") => {
                "/mcp/{server}/.well-known/jwks.json"
            }
            Some("oauth") => match path.rsplit('/').next() {
                Some("register") => "/mcp/{server}/oauth/register",
                Some("authorize") => "/mcp/{server}/oauth/authorize",
                Some("token") => "/mcp/{server}/oauth/token",
                Some("credential") => "/mcp/{server}/oauth/credential",
                _ => "other",
            },
            Some(_) => "other",
        },
        // The agent card is discovery, not an agent call: its own series,
        // so card fetches do not count as (or time) `/a2a` traffic.
        _ if path.starts_with("/a2a/") && path.ends_with("/.well-known/agent-card.json") => {
            "/a2a/{agent}/.well-known/agent-card.json"
        }
        _ if path.starts_with("/a2a/") => "/a2a",
        // Any path-prefix route an operator claims under this namespace
        // labels as the passthrough_route family; unclaimed paths reach
        // the router's miss path and are labelled here only by the
        // pre-routing in-flight gauge, which must stay bounded (#451).
        // The label itself reads as itself, for a caller that already has it.
        "/passthrough_route" => "/passthrough_route",
        _ if path.starts_with("/passthrough/") => "/passthrough_route",
        _ => "other",
    }
}

/// The endpoint label of a request: the passthrough family's when a route
/// claimed it before routing, whatever typed route its path looks like.
fn request_endpoint_label<B>(request: &Request<B>) -> &'static str {
    if is_passthrough_dispatch(request) {
        "/passthrough_route"
    } else {
        normalize_endpoint_label(request.uri().path())
    }
}

fn is_passthrough_dispatch<B>(request: &Request<B>) -> bool {
    request
        .extensions()
        .get::<passthrough_route::PassthroughDispatch>()
        .is_some()
}

/// Protocol family a route speaks, keyed off the normalized endpoint label.
/// Shared by the in-flight gauge and the detailed request families
/// (`request_metrics`) so the two can't disagree.
fn inbound_protocol_for_endpoint(endpoint: &str) -> &'static str {
    if matches!(
        endpoint,
        gemini::ENDPOINT | gemini::STREAM_ENDPOINT | gemini::COUNT_ENDPOINT
    ) {
        "gemini"
    } else if endpoint == "/v1/messages" || endpoint == "/v1/messages/count_tokens" {
        "anthropic"
    } else if endpoint == "/mcp"
        || endpoint.starts_with("/mcp/")
        || endpoint.starts_with("/mcp-oauth/")
        // Every root-level OAuth discovery document the gateway serves is the
        // MCP surface's.
        || endpoint.starts_with("/.well-known/oauth-")
    {
        "mcp"
    } else if endpoint == "/a2a" || endpoint == "/a2a/{agent}/.well-known/agent-card.json" {
        "a2a"
    } else if endpoint == "/api-ws/v1/inference" {
        "dashscope"
    } else if endpoint == "/v1/realtime" {
        "realtime"
    } else if endpoint == "/passthrough_route" {
        // Whatever API a route relays, it is not the gateway's own OpenAI
        // surface — and the usage event already tags these rows
        // `passthrough`, so labelling the metric `openai` put the two
        // halves of one request on different protocols.
        "passthrough"
    } else {
        "openai"
    }
}

/// Counts one request in `aisix_proxy_in_flight_requests`, until its response
/// body is done with (a stream is still in flight after its handler returned).
struct InFlightGuard {
    metrics: std::sync::Arc<aisix_obs::Metrics>,
    /// Bounded route template + protocol family — both `'static` by
    /// construction (`normalize_endpoint_label` /
    /// `inbound_protocol_for_endpoint`), so the guard owns no
    /// allocations.
    endpoint: &'static str,
    inbound_protocol: &'static str,
}

impl InFlightGuard {
    fn new(
        metrics: std::sync::Arc<aisix_obs::Metrics>,
        endpoint: &'static str,
        inbound_protocol: &'static str,
    ) -> Self {
        metrics.increment_proxy_in_flight(endpoint, inbound_protocol);
        Self {
            metrics,
            endpoint,
            inbound_protocol,
        }
    }
}

/// Holds the process-wide drain count up for one request.
///
/// It spans the response body: a streaming body is polled after the
/// middleware returns, so a guard released there would read zero while SSE
/// bytes are still flowing and let the shutdown coordinator close the
/// listener under exactly the traffic the drain window exists to protect.
/// Unlike [`InFlightGuard`] a WebSocket session holds one too.
pub(crate) struct DrainGuard {
    livez: std::sync::Arc<health::LivezState>,
}

impl DrainGuard {
    pub(crate) fn new(livez: std::sync::Arc<health::LivezState>) -> Self {
        livez.enter();
        Self { livez }
    }
}

impl Drop for DrainGuard {
    fn drop(&mut self) {
        self.livez.leave();
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.metrics
            .decrement_proxy_in_flight(self.endpoint, self.inbound_protocol);
    }
}

/// nginx's non-standard "client closed request" status, used here purely
/// as a recorded outcome — nothing is ever sent to a caller that already
/// hung up. LiteLLM reports the same event as 499, so an operator running
/// both reads one number.
pub(crate) const CLIENT_CLOSED_REQUEST: u16 = 499;

/// `error_class` for an abandoned request, mirroring LiteLLM's
/// `ClientDisconnected` error class.
const CLIENT_DISCONNECTED_KIND: &str = "client_disconnected";

/// One middleware for both per-request telemetry guards: the in-flight
/// gauge and the client-cancel recorder. The two used to be separate
/// layers; they sit at the same position in the stack with nothing
/// between them, so a single layer arms both and the per-request boxed
/// service hop (and one of two route-normalize calls) disappears.
///
/// In-flight gauge: incremented before the inner service runs,
/// decremented on guard drop — once the response body is done with, or on
/// cancellation.
///
/// Client-cancel: records a request whose caller hung up before the
/// response head was written. Every endpoint logs, meters and emits its
/// usage events at the end of its own handler — 29 `emit_access_log`
/// call sites across 12 modules. When the client disconnects first,
/// axum drops the handler future and *none* of that code runs: the
/// request leaves no access-log line, no usage event and no metric. It
/// is invisible exactly where an operator most needs it, because the
/// usual reason a caller gives up is a long time-to-first-token.
///
/// So the guard writes all three: the line, the metric, and the
/// request's usage events (`crate::cancel`) — the attempts that had
/// already failed, then a terminal `499`. Everything it needs comes off
/// the request's attribution cell, which the handlers fill at
/// chokepoints they already pass through. The LINE is written only when
/// no response head went out at all; past that point the handler has
/// written the request's line already, and the guard adds the row alone.
///
/// A cancelled future is only observable from `Drop`, so arm a guard,
/// disarm it once the inner service yields a response, and emit from
/// `Drop` when it is still armed. Doing it in one layer rather than in
/// each handler also keeps the endpoint family from drifting the way the
/// request-id header did before `ensure_request_id` (see request_id.rs).
/// On cancellation the in-flight guard (declared later) drops first,
/// then the cancel guard emits.
///
/// This is NOT the streaming-disconnect path: once SSE bytes flow the
/// response head is already committed, so the handler has logged and the
/// per-stream `Drop` guard emits the usage event (see
/// `chat::build_sse_stream`). Response bodies are polled after this
/// middleware has returned, so a mid-stream hang-up finds the guard in
/// its body phase, sees the body was polled, and is not double-counted
/// here.
///
/// What the guard does still owe after the head is the window before
/// that first poll: those stream guards are built INSIDE the stream's
/// generator, which first runs on the first poll, so a body dropped
/// before it emits nothing anywhere. The guard rides the body precisely
/// to cover that window — see `GuardPhase` and `TelemetryBody`.
///
/// All three shapes report `499` with `error_class =
/// "client_disconnected"`; only the message says where the caller left.
/// The LINE says the same, because a streaming handler does not write it
/// at all: it parks it on the request's cell
/// (`attribution::PendingAccessLog`) and whichever terminal emitter ends
/// the request completes it, with that emitter's status and message. One
/// line per request, in every ending.
///
/// The layer also counts the request and response body bytes the access
/// log reports (`RequestBodyCounter`, `TelemetryBody::poll_frame`), and the
/// guard is what WRITES the request's line: every emitter leaves it on the
/// cell (`attribution::emit_access_log`), and the guard writes it when it
/// drops — the body fully handed to the server or dropped, or no head at
/// all — which is the first moment both sizes are final.
async fn record_request_telemetry<F: Future<Output = Response>>(
    state: &ProxyState,
    request: Request<axum::body::Body>,
    next: impl FnOnce(Request<axum::body::Body>) -> F,
) -> Response {
    // Normalize to a bounded route template BEFORE using the path as a
    // metric label. This middleware runs before authentication and before
    // route matching, so the raw `request.uri().path()` is fully
    // attacker-controlled — the `/passthrough/:provider/*rest` wildcard
    // suffix (or any 404 path) would otherwise let an unauthenticated
    // caller mint unbounded Prometheus time series (#451).
    let endpoint = request_endpoint_label(&request);
    // A streamed answer's wire follows the path, whoever claimed it.
    let output_endpoint = normalize_endpoint_label(request.uri().path());
    let version = request.version();
    let expects_continue = request.headers().contains_key(header::EXPECT);
    // The cell the handler fills in as it resolves the model and picks a
    // target, so this layer can attribute a cancelled request to them
    // (AISIX-Cloud#1317). Installed here because a cancelled handler
    // future never gets to hand anything back.
    let snapshot = state.snapshot.load();
    let user_agent = std::sync::Arc::new(client_ip::InboundUserAgent::from_headers(
        request.headers(),
        &state.client_classifier,
    ));
    let request_id = request
        .extensions()
        .get::<request_id::RequestId>()
        .map(|r| r.0.clone())
        .unwrap_or_default();
    let started = std::time::Instant::now();
    let surface = operation::surface_for_endpoint(endpoint);
    // Which exporters record the request is settled here, once: everything
    // that only an exporter reads asks this decision before it is collected.
    let trace = request
        .extensions()
        .get::<std::sync::Arc<aisix_obs::RequestTraceBundle>>()
        .cloned();
    let sampling = usage_attr::decide_sampling(&snapshot, &request_id, trace.as_deref());
    let sse = sse_diagnostics::SseRequest::new(
        state,
        sampling.as_ref(),
        surface,
        &request_id,
        request.headers(),
        request.uri(),
        started,
    );
    let downstream_tls = request
        .extensions()
        .get::<aisix_obs::DownstreamTlsInfo>()
        .copied();
    let attribution = std::sync::Arc::new(
        attribution::RequestAttribution::new(
            user_agent,
            client_ip::exported_header_names(&snapshot, true),
            usage_attr::content_cap_for(&snapshot, sampling.as_deref()),
            request_id.clone(),
        )
        .started_at(started)
        .with_sse(sse)
        .with_sampling(sampling)
        .with_downstream_tls(downstream_tls),
    );
    // The access-log line is held on the cell until the guard below finishes
    // the request, which is when both body sizes are known. Written in the
    // request span this middleware runs in, since the guard writes it from
    // `Drop`.
    attribution.track(tracing::Span::current());
    let declared_length = request
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok());
    let (abandoned_tx, abandoned) = tokio::sync::oneshot::channel();
    let request = request.map(|body| {
        axum::body::Body::new(RequestBodyCounter {
            inner: body,
            cell: attribution.clone(),
            begun: false,
            declared_length,
            received: 0,
            abandoned: Some(abandoned_tx),
        })
    });
    let mut guard = ClientCancelGuard {
        phase: GuardPhase::Head,
        state: state.clone(),
        attribution: attribution.clone(),
        endpoint,
        method: request.method().clone(),
        uri: request.uri().clone(),
        request_id,
        // Read here rather than off the `ClientContext`, which `/mcp` and
        // `/a2a` never build — a cancelled request on those routes would
        // otherwise be the only one of its family with no trace.
        trace,
        started,
    };
    let in_flight = InFlightGuard::new(
        state.metrics.clone(),
        endpoint,
        inbound_protocol_for_endpoint(endpoint),
    );
    let drain = DrainGuard::new(state.livez.clone());
    // Arrival is only logged while draining, where it is the one window in
    // which a request can leave no trace at all: everything else this
    // gateway writes about a request is written when the request ENDS, and
    // a request still running when the platform's grace period expires
    // never gets there. Its `peer` and ids come from the request span
    // (see request_id.rs), which is what makes the line joinable to the
    // fronting proxy's record of the same request. No line is added to
    // steady-state logging.
    //
    // The health endpoints are excluded because they are served on THIS
    // listener and the platform keeps probing them right through the
    // drain — the shipped chart every 3s and 10s — so including them would
    // bury the handful of real arrivals under a probe every few seconds.
    // A probe always reaches its completion line anyway, which is the
    // reason this line exists for anything else.
    //
    // `path` is caller-controlled, so it is recorded as a string: that
    // renders it quoted and escaped, the same way the access log writes
    // it, rather than raw into a space-delimited line.
    if state.livez.is_shutting_down() && !matches!(endpoint, "/livez" | "/readyz") {
        tracing::info!(
            method = %request.method(),
            path = request.uri().path(),
            "request arrived while draining"
        );
    }
    let handled = tokio::select! {
        biased;
        response = attribution::scope(attribution, next(request)) => Some(response),
        // Drops the handler, as hyper does when the caller leaves later.
        Ok(()) = abandoned => None,
    };
    let Some(mut response) = handled else {
        drop(guard);
        return axum::response::IntoResponse::into_response(axum::http::StatusCode::BAD_REQUEST);
    };
    // The head exists; from here the guard rides the body (see `GuardPhase`).
    if let Some(unread) = guard.attribution.handler_returned() {
        let discarded = guard.attribution.request_body_discarded();
        settle_unread_body(
            &version,
            expects_continue,
            discarded,
            declared_length,
            unread,
            &mut response,
        );
    }
    guard.attribution.release_latency_probe();
    if response.status() == axum::http::StatusCode::TOO_MANY_REQUESTS {
        guard.attribution.count_target_refusal(&state.metrics);
    }
    guard.attribution.note_head_written();
    capture_streamed_output(state, output_endpoint, &response, &guard.attribution);
    guard.attribution.sse_response_head(&response);
    guard.phase = GuardPhase::Body {
        owed: response.status().is_success()
            && http_body::Body::size_hint(response.body())
                .exact()
                .is_none(),
        polled: false,
    };
    // Sampled AFTER the handler, not before: a request that arrived just
    // ahead of the signal and finished inside the window is riding one of
    // the pooled connections that most needs retiring.
    if state.livez.is_shutting_down() {
        retire_connection(&version, &mut response);
    }
    hold_until_body_done(response, in_flight, drain, guard)
}

/// Arm the structured output capture of a streamed model response (see
/// `aisix_obs::output`): the frames are read as the caller receives them,
/// which is after every output guardrail has masked them, and the request's
/// terminal usage event takes the result (`usage_attr::emit_usage`). Keyed
/// on the route rather than on each handler, so the native and the bridged
/// branches of a family cannot differ in what they capture.
fn capture_streamed_output(
    state: &ProxyState,
    endpoint: &str,
    response: &Response,
    cell: &attribution::RequestAttribution,
) {
    let wire = match endpoint {
        gemini::ENDPOINT | gemini::STREAM_ENDPOINT => aisix_obs::OutputWire::Gemini,
        "/v1/chat/completions" => aisix_obs::OutputWire::OpenAiChat,
        "/v1/messages" => aisix_obs::OutputWire::AnthropicMessages,
        "/v1/responses" => aisix_obs::OutputWire::OpenAiResponses,
        _ => return,
    };
    let is_sse = response
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("text/event-stream"));
    if !is_sse || !response.status().is_success() {
        return;
    }
    if wire == aisix_obs::OutputWire::OpenAiResponses {
        cell.observe_responses_finish();
    }
    let cap = usage_attr::content_cap_for(&state.snapshot.load(), cell.sampling.as_deref());
    if let Some(cap) = cap {
        cell.capture_stream_output(aisix_obs::OutputCollector::new(wire, cap as usize));
    }
}

/// Move the two counts and the cancel guard into the response body, so the
/// counts stay raised until the body is fully written — or dropped, when
/// the client hangs up — and so the guard can see whether the body was ever
/// read (see `GuardPhase::Body`).
fn hold_until_body_done(
    response: Response,
    in_flight: InFlightGuard,
    drain: DrainGuard,
    guard: ClientCancelGuard,
) -> Response {
    let (parts, body) = response.into_parts();
    let body = axum::body::Body::new(TelemetryBody {
        inner: Some(body),
        _in_flight: in_flight,
        _drain: drain,
        guard,
    });
    Response::from_parts(parts, body)
}

/// The response body with the request's lifetime-scoped telemetry guards
/// attached.
///
/// It exists for the one thing a mapped body cannot observe: whether the
/// body was ever POLLED. A streaming family emits its usage event from a
/// `Drop` guard built inside the stream's own generator, and that generator
/// first runs on the body's first poll — so a body dropped before it
/// (the client went away between the head being handed to hyper and hyper
/// asking for the first frame) emitted nothing at all, and the request left
/// a `200` access-log line and no usage row (AISIX-Cloud#1571). One poll,
/// even one that returns `Pending`, means the generator exists and owns the
/// emission; no poll means the guard does.
struct TelemetryBody {
    /// `None` only inside [`Drop`], which takes the body out to drop it
    /// inside the request's attribution scope.
    inner: Option<axum::body::Body>,
    _in_flight: InFlightGuard,
    _drain: DrainGuard,
    guard: ClientCancelGuard,
}

impl Drop for TelemetryBody {
    fn drop(&mut self) {
        // Drop the inner body FIRST, and inside the request's own
        // attribution cell. Two families (`/a2a` streaming, passthrough)
        // build their stream's terminal emitter outside the generator, so
        // it fires even on a body nobody polled — and running that drop in
        // scope is what lets it say so (`attribution::note_usage_emitted`),
        // which the guard below reads before deciding it owes a row. The
        // guard is a field, so it drops after this runs.
        if let Some(inner) = self.inner.take() {
            attribution::sync_scope(&self.guard.attribution, move || drop(inner));
        }
        if let Some(sse) = &self.guard.attribution.sse {
            sse.end(aisix_gateway::sse_observe::SseEnd::Dropped);
        }
    }
}

impl axum::body::HttpBody for TelemetryBody {
    type Data = axum::body::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        let this = &mut *self;
        if let GuardPhase::Body { polled, .. } = &mut this.guard.phase {
            *polled = true;
        }
        // Poll the stream inside the request's own attribution cell. The
        // body is driven by the server long after the middleware returned,
        // so without this the generator's end-of-stream emitter — which is
        // where a streamed request's terminal usage event AND its
        // access-log line go out (AISIX-Cloud#1571) — would run with no
        // cell to read the parked line from, and a delivered stream would
        // log nothing at all. `Drop` covers the abandoned endings; this
        // covers the delivered one.
        let cell = &this.guard.attribution;
        let polled = match this.inner.as_mut() {
            Some(inner) => {
                attribution::sync_scope(cell, || std::pin::Pin::new(inner).poll_frame(cx))
            }
            None => std::task::Poll::Ready(None),
        };
        // The access log's `response_body_bytes`: counted here, outside every
        // wrapper a handler puts on its body, so SSE framing and keep-alive
        // heartbeats are in it — it is what the server was handed.
        if let std::task::Poll::Ready(Some(Ok(frame))) = &polled {
            if let Some(data) = frame.data_ref() {
                cell.add_response_bytes(data.len() as u64);
                cell.observe_response_output(data);
                if let Some(sse) = &cell.sse {
                    sse.response_bytes(data);
                }
            }
        }
        if let Some(sse) = &cell.sse {
            use aisix_gateway::sse_observe::SseEnd;
            match &polled {
                std::task::Poll::Ready(Some(Err(_))) => sse.end(SseEnd::BodyError),
                std::task::Poll::Ready(None) => sse.end(SseEnd::Eof),
                std::task::Poll::Ready(Some(Ok(_)))
                    if this.inner.as_ref().is_some_and(|b| b.is_end_stream()) =>
                {
                    sse.end(SseEnd::Eof);
                }
                _ => {}
            }
        }
        polled
    }

    // `size_hint` is deliberately NOT forwarded, matching the `map_frame`
    // wrapper this replaces: `MapFrame` does not override it either, so every
    // response leaving this middleware has always had an unknown size and
    // been framed chunked unless its handler set `Content-Length` itself.
    // Forwarding it here would change the framing of every response on the
    // listener — a wire-visible change that has nothing to do with
    // telemetry. (`owed` reads the hint off the INNER body, before the
    // wrap, so it is unaffected.)

    fn is_end_stream(&self) -> bool {
        self.inner.as_ref().is_none_or(|b| b.is_end_stream())
    }
}

/// The request body, counting what the gateway reads of it for the access
/// log's `request_body_bytes`. Wrapped outermost, so the count is the bytes
/// taken off the wire whatever reads them — an extractor, a relay to the
/// upstream, or a drain.
struct RequestBodyCounter {
    inner: axum::body::Body,
    cell: std::sync::Arc<attribution::RequestAttribution>,
    begun: bool,
    declared_length: Option<u64>,
    received: u64,
    /// Told when the caller goes away part-way through the body. hyper drops
    /// the handler only for a caller that leaves later; here it fails the
    /// read, or over HTTP/2 ends the body short of its declared length.
    abandoned: Option<tokio::sync::oneshot::Sender<()>>,
}

impl RequestBodyCounter {
    /// Whether `polled` says the caller is gone, and the middleware was there
    /// to be told. A body read only to be discarded keeps its own verdict.
    fn report_abandoned(
        &mut self,
        polled: &std::task::Poll<Option<Result<http_body::Frame<axum::body::Bytes>, axum::Error>>>,
    ) -> bool {
        let gone = match polled {
            std::task::Poll::Ready(Some(Err(e))) => is_connection_loss(e),
            std::task::Poll::Ready(None) => self
                .declared_length
                .is_some_and(|declared| self.received < declared),
            _ => false,
        };
        gone && !self.cell.request_body_discarded()
            && self.abandoned.take().is_some_and(|tx| tx.send(()).is_ok())
    }
}

/// Whether reading a request body failed because the connection ended, as
/// opposed to the caller having framed it wrongly.
fn is_connection_loss(error: &axum::Error) -> bool {
    use std::error::Error;
    use std::io::ErrorKind;
    let mut source: Option<&(dyn Error + 'static)> = Some(error);
    while let Some(e) = source {
        if let Some(io) = e.downcast_ref::<std::io::Error>() {
            return matches!(
                io.kind(),
                ErrorKind::UnexpectedEof
                    | ErrorKind::ConnectionReset
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::BrokenPipe
            );
        }
        source = e.source();
    }
    false
}

impl axum::body::HttpBody for RequestBodyCounter {
    type Data = axum::body::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        let this = &mut *self;
        this.begun = true;
        let polled = std::pin::Pin::new(&mut this.inner).poll_frame(cx);
        if this.report_abandoned(&polled) {
            return std::task::Poll::Pending;
        }
        match &polled {
            std::task::Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    this.received += data.len() as u64;
                    this.cell.add_request_bytes(data.len() as u64);
                }
                if this.inner.is_end_stream() {
                    this.cell.note_request_complete();
                }
            }
            std::task::Poll::Ready(None) => this.cell.note_request_complete(),
            _ => {}
        }
        polled
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}

impl Drop for RequestBodyCounter {
    /// See [`settle_unread_body`].
    fn drop(&mut self) {
        if !axum::body::HttpBody::is_end_stream(&self.inner) {
            self.cell.leave_unread(attribution::UnreadRequestBody {
                body: std::mem::take(&mut self.inner),
                begun: self.begun,
            });
        }
    }
}

/// Deal with a request body the handler answered without reading to its
/// end: a refused credential, an unknown path, an upload that stalled.
///
/// hyper closes an HTTP/1.1 connection whose request body is dropped
/// unread, without having said so in the response. A proxy in front takes
/// the connection for reusable and loses the next request it sends on it,
/// and a client still sending may take the failed write as fatal and never
/// read the answer. So what is left of the body is read and discarded behind
/// the answer, in the bounds of [`drain_body`], which keeps the connection.
/// It is not counted: the gateway holds none of it. Where the rest is known
/// not to be read to its end, the response says `Connection: close`.
///
/// HTTP/2 needs none of this: a stream reset tells the client to stop
/// sending.
fn settle_unread_body(
    version: &axum::http::Version,
    expects_continue: bool,
    already_drained: bool,
    declared_length: Option<u64>,
    unread: attribution::UnreadRequestBody,
    response: &mut Response,
) {
    if *version >= axum::http::Version::HTTP_2 {
        return;
    }
    let attribution::UnreadRequestBody { body, begun } = unread;
    // Reading would invite a client that has not started to start.
    let uninvited = expects_continue && !begun;
    if uninvited
        || already_drained
        || response.status() == axum::http::StatusCode::REQUEST_TIMEOUT
        || declared_length.is_some_and(|declared| declared >= DRAIN_CAP as u64)
    {
        retire_connection(version, response);
    }
    if !uninvited && !already_drained {
        tokio::spawn(drain_body(body));
    }
}

/// Ask an HTTP/1.1 client to retire this connection once the response is
/// read, by answering `Connection: close`.
///
/// The gateway keeps accepting through the drain window, so a client that
/// pools connections would otherwise hold idle ones open right up to the
/// moment the listener closes — and a request dispatched onto one of those
/// in that instant dies with no response, which is how a graceful shutdown
/// still surfaces as a 502/503 upstream-reset at the caller. Retiring them
/// as they are used means there is nothing idle left to lose.
///
/// It cannot retire a stream that was ALREADY RUNNING when the signal
/// landed, and no change to this function can. This mutates a response
/// the middleware still holds, so a streamed response whose handler
/// returns DURING the drain does get the header like any other; what it
/// cannot reach is a head that already went out. A stream is where that
/// matters, because its connection then stays busy for minutes while the
/// drain runs, whereas a buffered response's connection comes back for
/// the next request and is retired on that one (AISIX-Cloud#1394).
/// Retiring the still-running ones is the listener's shutdown to do, not
/// this header's.
///
/// HTTP/2 forbids this header (RFC 9113 §8.2.2 — it is connection-specific)
/// and has no header in its place, so nothing added to the response here
/// can reach an h2 peer. Its retirement signal is GOAWAY, a
/// connection-level frame, and the listener sends it when the drain
/// starts — see `serve_connection` in the aisix-server binary
/// (AISIX-Cloud#1395).
///
/// A 101 is left alone: its `Connection: upgrade` is what completes the
/// handshake (RFC 6455 §4.1), and the upgraded connection is no longer
/// HTTP, so there is nothing left for `close` to retire.
fn retire_connection(version: &axum::http::Version, response: &mut Response) {
    if *version == axum::http::Version::HTTP_2
        || *version == axum::http::Version::HTTP_3
        || response.status() == axum::http::StatusCode::SWITCHING_PROTOCOLS
    {
        return;
    }
    response
        .headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("close"));
}

/// How far the request had got when the guard was dropped — which is what
/// decides whether the guard owes it a record, and which of the two
/// caller-walked-away shapes that record describes.
enum GuardPhase {
    /// The handler future is still running. A drop here is the head-phase
    /// cancel: no response head was ever produced, so nothing else wrote
    /// anything about this request at all.
    Head,
    /// The handler produced a response and the guard now rides its body.
    ///
    /// `owed` says whether the request can still owe a record at all. Only
    /// an open-ended body can: one whose length was already known when the
    /// head went out was produced in full by a handler that therefore also
    /// finished its telemetry, and a response that FAILED wrote its own
    /// record on the way out. Neither is made any less complete by a caller
    /// that never reads it — a `HEAD` request and a discarded response both
    /// land here on every route.
    ///
    /// `polled` is the interlock. A body that was polled at least once has
    /// started its own stream generator, whose `Drop` emitter owns the
    /// request's terminal event from then on (that is the mid-stream
    /// shape); a body dropped without a single poll started nothing, so
    /// the guard is again the only thing that can speak for the request.
    Body { owed: bool, polled: bool },
}

struct ClientCancelGuard {
    /// See [`GuardPhase`]. Advanced from `Head` to `Body` the moment the
    /// inner service returns.
    phase: GuardPhase,
    /// Held for the metrics sink AND the snapshot the attribution labels
    /// are resolved against at drop time.
    state: ProxyState,
    /// What the cancelled request had resolved before the caller hung up.
    attribution: std::sync::Arc<attribution::RequestAttribution>,
    /// Bounded route template — safe as a metric label (#451).
    endpoint: &'static str,
    method: axum::http::Method,
    /// `Uri` clones are reference-counted internally; the path is only
    /// read on the cancel path, so the happy path pays no formatting.
    uri: axum::http::Uri,
    request_id: String,
    /// The request's trace bundle, so the guard's own events land under the
    /// trace the rest of the request reports.
    trace: Option<std::sync::Arc<aisix_obs::RequestTraceBundle>>,
    started: std::time::Instant,
}

impl Drop for ClientCancelGuard {
    fn drop(&mut self) {
        // A panicking handler also leaves the guard armed — its future is
        // dropped mid-unwind exactly like a cancelled one. Attributing that
        // to the caller would be wrong twice over: it fabricates a client
        // disconnect that never happened, and it buries the panic under a
        // benign-looking 499. A panic has its own signal (tokio surfaces the
        // task failure and hyper drops the connection), so stay silent and
        // let that stand. Emitting here would also risk a double panic,
        // which aborts the process.
        //
        // A line the handler already produced before panicking is still
        // written, as it was when handlers wrote their lines themselves.
        if !std::thread::panicking() {
            self.record_cancel();
        }
        // The request is over — its body fully handed to the server or
        // dropped, or no head at all — so the body sizes are final: write
        // the line every path above left on the cell.
        self.attribution.finish();
    }
}

impl ClientCancelGuard {
    /// What a request the caller walked away from owes, if anything — see
    /// [`GuardPhase`].
    fn record_cancel(&mut self) {
        let phase = match self.phase {
            GuardPhase::Head => cancel::Phase::BeforeHead,
            // The body was read: whatever the response owed, its own
            // stream guard owns (the mid-stream shape). Not this guard's.
            GuardPhase::Body { polled: true, .. } => return,
            GuardPhase::Body { owed: false, .. } => return,
            // A `HEAD` response carries no body BY PROTOCOL: hyper drops it
            // without a poll on every such request, whatever the handler
            // built. That is the protocol working, not a caller walking
            // away — and on a route that relays an open-ended body there is
            // nothing else to tell the two apart, so a client sizing a
            // download before fetching it would raise the cancel counter on
            // every probe.
            GuardPhase::Body { .. } if self.method == axum::http::Method::HEAD => return,
            // …and nothing at all on a route that files no usage row, where
            // the line and the counter would be its whole record — one an
            // operator cannot find in the usage log by its `request_id`,
            // which is the shape this change exists to remove. The HEAD
            // phase keeps its line on such a route, because there the
            // request produced no record anywhere else either.
            // (`/v1/videos/:id/content` is the live case: it relays an
            // open-ended body and was metered by the submission.)
            GuardPhase::Body { .. }
                if crate::operation::surface_for_endpoint(self.endpoint).is_none() =>
            {
                return
            }
            GuardPhase::Body { .. } => cancel::Phase::BeforeBody,
        };
        let latency = self.started.elapsed();
        let resolved = self.attribution.get();
        let cancel_ctx = self.attribution.take_cancel_context();
        let passthrough = !cancel_ctx.route.passthrough_route.is_empty();
        // A response whose handler already wrote the request's terminal
        // event is complete; a caller that never reads it has not made it
        // any less complete. `cancel::emit` refuses to double the EVENT on
        // its own, but the line and the counter below have no such check —
        // and an open-ended body does not tell the two apart, because a
        // family may relay one while metering at its own tail, before the
        // bytes flow.
        // The same goes for one whose handler was still awaiting something
        // after it.
        if cancel_ctx.emitted_terminal {
            return;
        }
        // The head phase builds its OWN line, because the handler normally
        // never reached the tail that would have parked one. The body phase
        // does not: a streamed response left its line on the cell, and that
        // line rides the terminal usage event below, carrying the same
        // `499` and the same message. Building a second one here would make
        // one request read as two.
        //
        // "Normally" is why the head phase asks as well. A streaming family
        // parks its line at its tail and can still be cancelled at the next
        // await — chat peeks the rate limiter there, to fill the
        // `x-ratelimit-*` headers — which lands here with the line already
        // parked. That line is the fuller one (it names the model, the
        // target and the routing counts) and `cancel::emit` below writes it
        // under this same `499`, so this one stands down. It cannot fall
        // between the two: a parked line means the request authenticated on
        // a metering surface, which is exactly the gate `cancel::emit`
        // applies before it emits the terminal event that carries the line.
        if matches!(phase, cancel::Phase::BeforeHead) && !self.attribution.has_pending_access_log()
        {
            let target = attribution::AccessLogTarget::from_resolved(resolved.clone());
            let line = AccessLog {
                method: self.method.as_str(),
                path: self.uri.path(),
                status: CLIENT_CLOSED_REQUEST,
                latency,
                // Nothing was ever delivered, so what the caller waited for
                // IS how long the request ran.
                duration: latency,
                // The log line takes the RAW names: it is bounded by request
                // volume, not by label cardinality, so it can say exactly
                // which target the abandoned request was waiting on.
                provider: (!resolved.provider.is_empty()).then_some(resolved.provider.as_str()),
                model: (!resolved.requested_model.is_empty())
                    .then_some(resolved.requested_model.as_str()),
                upstream_model: target.upstream_model(),
                provider_key_id: target.provider_key_id(),
                api_key_id: (!cancel_ctx.api_key_id.is_empty())
                    .then_some(cancel_ctx.api_key_id.as_str()),
                prompt_tokens: None,
                completion_tokens: None,
                total_tokens: None,
                request_id: &self.request_id,
                provider_request_id: None,
                served_by_model: None,
                routing_attempt_count: None,
                routing_fallback_count: None,
                error_kind: Some(CLIENT_DISCONNECTED_KIND),
                error: Some(phase.message()),
                mcp: None,
                cache: None,
                // Both filled when the request is finished below: the
                // request size if the body had been read before the caller
                // left, and no response size, since no head was written.
                request_body_bytes: None,
                response_body_bytes: None,
            };
            self.attribution.park_access_log(&line, None);
        }
        // The usage events the dropped handler never got to write
        // (AISIX-Cloud#1571) — and, on the body phase, the request's parked
        // access-log line, which goes out of the same chokepoint as the
        // terminal event so the two agree on the outcome. `Drop` runs
        // outside every scope, so the cell has to be installed for the call
        // or the chokepoint has nothing to take the line from.
        attribution::sync_scope(&self.attribution, || {
            cancel::emit(
                &self.state,
                self.endpoint,
                &self.request_id,
                &resolved,
                cancel_ctx,
                phase,
                self.trace.as_ref(),
            )
        });
        // Bound the labels the same way every other emit does: the model
        // through the configured set, the ProviderKey name off the row its
        // id names — a cancelled request must not be able to mint series
        // (#451), and its samples must land on the SAME label values the
        // request families use for the same target.
        let snap = self.state.snapshot.load();
        let model = if passthrough {
            std::borrow::Cow::Borrowed(passthrough_route::PASSTHROUGH_MODEL_LABEL)
        } else if resolved.requested_model.is_empty() {
            std::borrow::Cow::Borrowed("unknown")
        } else {
            usage_attr::metric_model_label(&snap, &resolved.requested_model)
        };
        let resolved_pk = usage_attr::ResolvedPk::resolve(&snap, &resolved.provider_key_id);
        let pk = if resolved.provider_key_id.is_empty() {
            usage_attr::PkLabels::default()
        } else {
            resolved_pk.labels()
        };
        self.state.metrics.record_client_cancelled(CancelledLabels {
            endpoint: if passthrough {
                "/passthrough_route"
            } else {
                self.endpoint
            },
            model: model.as_ref(),
            provider_key_id: pk.id(),
            provider_key_name: pk.name(),
        });
    }
}

/// Per RFC 9110 §15.5.14, a request body that exceeds the gateway's
/// configured `request_body_limit_bytes` must surface as a clean
/// `413 Content Too Large` response — NOT an `ECONNRESET` from a
/// mid-write socket close. This middleware inspects the inbound
/// `Content-Length` header before any handler runs and short-circuits
/// with the OpenAI-shape error envelope when the declared size
/// exceeds the cap.
///
/// Bodies sent with chunked transfer encoding (no Content-Length)
/// fall through to handler-level body extraction, which still
/// enforces the limit but with the slower fail mode (the read errors
/// once the cap is hit). Catching the Content-Length-known case here
/// is the load-bearing user-visible win: the OpenAI Node SDK and
/// `fetch` both set Content-Length for non-streamed POSTs, and
/// without this middleware they see ECONNRESET (indistinguishable
/// from a network failure or a gateway crash) instead of 413.
///
/// Both short-circuits answer through [`crate::reject`], so a request
/// refused here still produces the access-log line and request metrics
/// every other terminal path emits — the handler it never reached can't
/// do it. The logged latency spans the body drain below, which is what
/// an oversize request actually costs the gateway.
async fn enforce_request_body_limit<F: Future<Output = Response>>(
    state: &ProxyState,
    request: Request<axum::body::Body>,
    next: impl FnOnce(Request<axum::body::Body>) -> F,
) -> Response {
    let started = std::time::Instant::now();
    // /v1/messages must emit the Anthropic-shape error envelope
    // (closes #336). The middleware runs BEFORE the handler so the
    // handler's `into_anthropic_response()` would never see the
    // rejection — capture the inbound path here and use it to pick
    // the envelope shape on the reject paths below. Captured as
    // `bool` rather than holding a borrow into `request`, so the
    // `request.into_body()` move on the drain path doesn't conflict
    // with the captured value (audit HIGH-3 follow-up).
    //
    // Audit LOW-A (3rd audit): `/v1/messages/` (trailing slash) also
    // routes to the Anthropic handler via axum's path normalization,
    // but an exact-match check would miss it. The official Anthropic
    // SDK never appends a trailing slash so real-world exposure is
    // near-zero, but non-SDK callers (curl, custom clients) could
    // hit it. Accept both forms.
    let path = request.uri().path();
    let is_anthropic_path =
        path == "/v1/messages" || path == "/v1/messages/" || path == "/v1/messages/count_tokens";
    // Passthrough mounts enter through a fallback router without a MatchedPath.
    let typed_gemini = request.method() == axum::http::Method::POST
        && gemini::path(path).is_some()
        && request
            .extensions()
            .get::<axum::extract::MatchedPath>()
            .is_some();
    let envelope = if typed_gemini {
        reject::Envelope::Gemini
    } else if is_anthropic_path {
        reject::Envelope::Anthropic
    } else {
        reject::Envelope::OpenAi
    };
    // RFC 9110 §8.6 — a server SHOULD reject a request that carries
    // duplicate or conflicting `Content-Length` values rather than
    // act on the first one (which is a request-smuggling vector).
    let mut content_lengths = request
        .headers()
        .get_all(axum::http::header::CONTENT_LENGTH)
        .iter();
    // The access log takes the bounded route template, not the raw path.
    // This is the one logging site that runs before authentication AND
    // before route matching, so the raw path is unvalidated
    // caller-controlled text — the same reason the metric labels are
    // collapsed (#451).
    let endpoint = request_endpoint_label(&request);
    let first = content_lengths.next();
    if content_lengths.next().is_some() {
        return reject::reject_before_dispatch(
            state,
            request.method().as_str(),
            endpoint,
            &request_id_of(&request),
            None,
            started,
            envelope,
            ProxyError::InvalidRequest("conflicting Content-Length headers".into()),
        );
    }
    // `0` = the cap is disabled; the duplicate-Content-Length rejection
    // above still applies — that one is request-smuggling hygiene, not a
    // size limit.
    if let Some(declared) = first
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<usize>().ok())
    {
        if state.request_body_limit_bytes > 0 && declared > state.request_body_limit_bytes {
            // Capture what the logs need before the body move below
            // consumes the request.
            let method = request.method().clone();
            let request_id = request_id_of(&request);
            // Drain the inbound body so hyper can flush the 413 response
            // on the same HTTP/1.1 connection. Without this, hyper closes
            // the socket while the client is still writing, and the client
            // sees EPIPE/ECONNRESET instead of the 413.
            //
            // The refusal was decided before the body was read, so the line
            // reports no request size even though the drain reads it.
            attribution::note_request_body_discarded();
            // A client waiting for `100 Continue` has sent nothing yet, and
            // reading is what would tell it to start.
            let drain = if request.headers().contains_key(header::EXPECT) {
                Drain {
                    bytes: 0,
                    outcome: DrainOutcome::Skipped,
                }
            } else {
                drain_body(request.into_body()).await
            };
            record_body_limit_rejection(
                state,
                endpoint,
                method.as_str(),
                &request_id,
                declared,
                &drain,
                started,
            );
            return reject::reject_before_dispatch(
                state,
                method.as_str(),
                endpoint,
                &request_id,
                None,
                started,
                envelope,
                ProxyError::RequestTooLarge {
                    limit_bytes: state.request_body_limit_bytes,
                },
            );
        }
    }
    let method = request.method().clone();
    let request_id = request_id_of(&request);
    let (mut parts, body) = request.into_parts();
    let stall_timeout = state
        .request_body_stall_timeout
        .filter(|_| !axum::body::HttpBody::is_end_stream(&body));
    let (body, stalled) = match stall_timeout {
        Some(limit) => {
            let (body, stalled) = request_body_stall::watched(body, limit);
            (body, Some((limit, stalled)))
        }
        None => (body, None),
    };
    let (body, account) = request_body_account::counted(body);
    parts.extensions.insert(account);
    let handled = next(Request::from_parts(parts, body));
    let Some((limit, stalled)) = stalled else {
        return handled.await;
    };
    tokio::select! {
        biased;
        response = handled => response,
        // Drops the handler, which is waiting for a body that is not coming.
        () = stalled => reject::reject_before_dispatch(
            state,
            method.as_str(),
            endpoint,
            &request_id,
            None,
            started,
            envelope,
            ProxyError::RequestBodyStalled {
                timeout_secs: limit.as_secs(),
            },
        ),
    }
}

/// The id `ensure_request_id` (the outermost layer) minted for this
/// request, so a rejection logged here joins the `x-aisix-request-id` the
/// caller was handed. The fallback only covers a router assembled without
/// that layer — every shipped path has it.
fn request_id_of(request: &Request<axum::body::Body>) -> String {
    request
        .extensions()
        .get::<request_id::RequestId>()
        .map(|r| r.0.clone())
        .unwrap_or_else(request_id::new_request_id)
}

/// How the drain of a refused body ended. A fixed vocabulary: it is both
/// a metric label and a log field, and `completed` vs the rest is what
/// tells an operator whether the caller could still read the 413.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrainOutcome {
    /// The caller finished sending. The connection is clean, so the 413
    /// reaches it.
    Completed,
    /// The byte cap was hit first. The rest of the body is never read, so
    /// the caller may see a reset instead of the 413.
    CapReached,
    /// The time budget expired with the caller still sending — same
    /// visible result as `CapReached`, different cause (a slow or
    /// dribbling client rather than a huge one).
    Timeout,
    /// The caller's stream errored mid-drain: it went away on its own.
    ClientReadError,
    /// The caller asked before sending (`Expect: 100-continue`), so there
    /// was nothing to drain.
    Skipped,
}

impl DrainOutcome {
    fn as_str(self) -> &'static str {
        match self {
            DrainOutcome::Completed => "completed",
            DrainOutcome::CapReached => "cap_reached",
            DrainOutcome::Timeout => "timeout",
            DrainOutcome::ClientReadError => "client_read_error",
            DrainOutcome::Skipped => "skipped",
        }
    }
}

/// What a drain cost and how it ended.
struct Drain {
    bytes: usize,
    outcome: DrainOutcome,
}

const REJECTED_BODY_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

const DRAIN_CAP: usize = 32 * 1024 * 1024;

/// Read and discard the inbound body, bounded by both bytes and time.
///
/// Byte cap (32 MiB) prevents a huge `Content-Length` from consuming
/// unbounded memory.  Time cap (5 s) prevents a slowloris-style
/// client from holding the task indefinitely by dribbling data.
///
/// Returns how it ended, because those two bounds are exactly the cases
/// where the caller gets a connection reset instead of the 413 the drain
/// exists to deliver — and a discarded result made a reset caused here
/// indistinguishable from one caused anywhere else.
async fn drain_body(body: axum::body::Body) -> Drain {
    use http_body_util::BodyExt;

    let mut drained = 0usize;
    // Bound the future to its own statement: holding it in the `match`
    // scrutinee would keep `drained` mutably borrowed through the arms.
    let ended = tokio::time::timeout(REJECTED_BODY_READ_TIMEOUT, async {
        let mut body = body;
        loop {
            match body.frame().await {
                Some(Ok(frame)) => {
                    if let Some(data) = frame.data_ref() {
                        drained += data.len();
                        if drained >= DRAIN_CAP {
                            return DrainOutcome::CapReached;
                        }
                    }
                }
                // Distinguishing this from the clean end below is the
                // point: `while let Some(Ok(_))` folded a client that
                // vanished mid-body into "drained fine".
                Some(Err(_)) => return DrainOutcome::ClientReadError,
                None => return DrainOutcome::Completed,
            }
        }
    })
    .await;
    Drain {
        // On timeout the inner future is dropped mid-poll, so this is
        // what had been absorbed by then — the useful number.
        bytes: drained,
        outcome: ended.unwrap_or(DrainOutcome::Timeout),
    }
}

/// Emit the body-limit diagnostic for a refused request: what the caller
/// declared, what the cap was, how much of the body the gateway absorbed
/// and how that drain ended. Joined to the access log by `request_id`.
///
/// Level follows the outcome. A clean drain is routine and stays `info`;
/// a cap hit, a timeout or a mid-drain read error all mean the gateway
/// stopped reading while the caller was still writing — the case where
/// the caller sees a reset rather than the 413 — so those warn. The warn
/// is rate limited per outcome so a flood of oversize requests can't
/// amplify into a log flood; the counter above it is unconditional and
/// keeps the true volume regardless of what the limiter drops.
fn record_body_limit_rejection(
    state: &ProxyState,
    endpoint: &'static str,
    method: &str,
    request_id: &str,
    declared_content_length: usize,
    drain: &Drain,
    started: std::time::Instant,
) {
    let inbound_protocol = inbound_protocol_for_endpoint(endpoint);
    state
        .metrics
        .record_body_limit_rejection(endpoint, inbound_protocol, drain.outcome.as_str());

    let elapsed_ms = started.elapsed().as_millis() as u64;
    if matches!(
        drain.outcome,
        DrainOutcome::Completed | DrainOutcome::Skipped
    ) {
        tracing::info!(
            target: "aisix::body_limit",
            request_id,
            endpoint,
            method,
            status = 413,
            declared_content_length,
            configured_limit_bytes = state.request_body_limit_bytes,
            drained_bytes = drain.bytes,
            drain_outcome = drain.outcome.as_str(),
            elapsed_ms,
            "request body exceeded the configured limit",
        );
    } else if warn_allowed(drain.outcome) {
        tracing::warn!(
            target: "aisix::body_limit",
            request_id,
            endpoint,
            method,
            status = 413,
            declared_content_length,
            configured_limit_bytes = state.request_body_limit_bytes,
            drained_bytes = drain.bytes,
            drain_outcome = drain.outcome.as_str(),
            elapsed_ms,
            "request body exceeded the configured limit and the drain did not finish",
        );
    }
}

/// At most one warn per abnormal outcome per second. Per outcome rather
/// than global so a steady stream of one kind can't mask the first of
/// another. Races between threads at the boundary can let a second line
/// through; that is cheaper than the synchronisation to prevent it, and
/// the counter is the source of truth for volume anyway.
fn warn_allowed(outcome: DrainOutcome) -> bool {
    use std::sync::atomic::{AtomicU64, Ordering};

    const WARN_INTERVAL_MS: u64 = 1_000;
    // `0` = never warned. Elapsed millis are clamped to >= 1 on store so
    // the sentinel can't collide with a warn in the first millisecond.
    static LAST_WARN_MS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    static PROCESS_START: std::sync::LazyLock<std::time::Instant> =
        std::sync::LazyLock::new(std::time::Instant::now);

    let slot = match outcome {
        DrainOutcome::CapReached => 0,
        DrainOutcome::Timeout => 1,
        DrainOutcome::ClientReadError => 2,
        DrainOutcome::Completed | DrainOutcome::Skipped => return false,
    };
    let now = (PROCESS_START.elapsed().as_millis() as u64).max(1);
    let last = LAST_WARN_MS[slot].load(Ordering::Relaxed);
    if last != 0 && now.saturating_sub(last) < WARN_INTERVAL_MS {
        return false;
    }
    LAST_WARN_MS[slot].store(now, Ordering::Relaxed);
    true
}

/// Whether the process should be restarted. See
/// [`crate::health::livez_response`].
async fn livez(
    axum::extract::Query(params): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Response {
    crate::health::livez_response(params.contains_key("verbose"))
}

async fn readyz(
    State(state): State<ProxyState>,
    axum::extract::Query(params): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Response {
    let config_block = crate::health::config_readiness_block(
        state.config_apply_age.as_ref().and_then(|probe| probe()),
    );
    crate::health::readyz_response(&state.livez, config_block, params.contains_key("verbose"))
}

/// Inserts a guardrail together with the env-scoped attachment that puts it
/// in force.
///
/// A guardrail's scope is its attachments and nothing else — an unattached
/// guardrail governs nothing (AISIX-Cloud#1450 retired the fallback that
/// applied a zero-attachment guardrail to the whole environment). Tests that
/// want a guardrail to fire on the request under test go through here rather
/// than inserting into `snap.guardrails` alone; a test about scoping writes
/// the attachment it means instead.
#[cfg(test)]
pub(crate) fn seed_env_scoped_guardrail(
    snap: &aisix_core::AisixSnapshot,
    guardrail: aisix_core::ResourceEntry<aisix_core::Guardrail>,
) {
    let attachment: aisix_core::models::GuardrailAttachment = serde_json::from_str(&format!(
        r#"{{"guardrail_id": "{}", "scope_type": "env", "priority": 100}}"#,
        guardrail.id
    ))
    .expect("env attachment must parse");
    snap.guardrail_attachments
        .insert(aisix_core::ResourceEntry::new(
            format!("att-{}", guardrail.id),
            attachment,
            1,
        ));
    snap.guardrails.insert(guardrail);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_label_is_bounded_for_arbitrary_paths() {
        // Known routes pass through unchanged.
        assert_eq!(
            normalize_endpoint_label("/v1/chat/completions"),
            "/v1/chat/completions"
        );
        assert_eq!(normalize_endpoint_label("/v1/messages"), "/v1/messages");
        // Passthrough collapses regardless of provider/suffix — this is the
        // unbounded-cardinality vector from #451.
        assert_eq!(
            normalize_endpoint_label("/passthrough/openai/anything/unique-123"),
            "/passthrough_route"
        );
        assert_eq!(
            normalize_endpoint_label("/passthrough/openai/other-unique-456"),
            "/passthrough_route"
        );
        // Arbitrary unauthenticated paths bucket to a single label.
        assert_eq!(normalize_endpoint_label("/random/x"), "other");
        assert_eq!(normalize_endpoint_label("/random/y"), "other");
        // The scoped MCP endpoint collapses to one label regardless of the
        // server segment; the aggregated endpoint (with and without the
        // trailing slash) keeps its own — the exact `"/mcp/"` arm must stay
        // ahead of the `/mcp/` prefix arm.
        assert_eq!(normalize_endpoint_label("/mcp/alpha"), "/mcp/{server}");
        for (path, label) in [
            ("/mcp/alpha/oauth/register", "/mcp/{server}/oauth/register"),
            (
                "/mcp/alpha/oauth/authorize",
                "/mcp/{server}/oauth/authorize",
            ),
            ("/mcp/alpha/oauth/token", "/mcp/{server}/oauth/token"),
            (
                "/mcp/alpha/oauth/credential",
                "/mcp/{server}/oauth/credential",
            ),
            (
                "/mcp/alpha/.well-known/openid-configuration",
                "/mcp/{server}/.well-known/openid-configuration",
            ),
            (
                "/mcp/alpha/.well-known/jwks.json",
                "/mcp/{server}/.well-known/jwks.json",
            ),
            (
                "/.well-known/oauth-protected-resource/mcp/alpha",
                "/.well-known/oauth-protected-resource/mcp/{server}",
            ),
            (
                "/.well-known/oauth-authorization-server/mcp/alpha",
                "/.well-known/oauth-authorization-server/mcp/{server}",
            ),
            ("/mcp-oauth/callback", "/mcp-oauth/callback"),
            ("/mcp-oauth/login/callback", "/mcp-oauth/login/callback"),
            ("/mcp-oauth/consent", "/mcp-oauth/consent"),
            // A path no route serves stays out of the server's series.
            ("/mcp/alpha/oauth/nope", "other"),
            ("/mcp/alpha/anything", "other"),
        ] {
            assert_eq!(normalize_endpoint_label(path), label, "{path}");
        }
        assert_eq!(normalize_endpoint_label("/mcp/unique-xyz"), "/mcp/{server}");
        assert_eq!(normalize_endpoint_label("/mcp"), "/mcp");
        assert_eq!(normalize_endpoint_label("/mcp/"), "/mcp");
    }

    use aisix_core::resource::ResourceEntry;
    use aisix_core::snapshot::SnapshotHandle;
    use aisix_core::{AisixSnapshot, ApiKey, Model, ProxyConfig};
    use aisix_gateway::{Hub, SseDecoder, SseEvent};
    use aisix_provider_openai::OpenAiBridge;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use futures::StreamExt;
    use reqwest::Client;
    use std::sync::Arc;
    use tower::ServiceExt;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    /// Each request allocates the state of its handler and moves it several
    /// times. The state is as large as its largest branch, so one that few
    /// requests take belongs in a box when a limit is passed here.
    #[test]
    fn the_state_of_a_handler_stays_small() {
        fn size<A, B, C, D, F>(_: impl Fn(A, B, C, D) -> F) -> usize {
            std::mem::size_of::<F>()
        }
        for (handler, size, limit) in [
            ("chat", size(crate::chat::chat_completions), 12_000),
            ("messages", size(crate::messages::messages), 9_000),
            ("responses", size(crate::responses::responses), 17_000),
        ] {
            assert!(size <= limit, "{handler}: {size} bytes, at most {limit}");
        }
    }

    fn cfg() -> ProxyConfig {
        ProxyConfig {
            addr: "127.0.0.1:0".into(),
            request_body_limit_bytes: 1_048_576,
            real_ip: Default::default(),
            request_id: Default::default(),
            url_rewrites: Vec::new(),
            // The cache tests below read `x-aisix-cache*` off the response.
            expose_debug_headers: true,
            tls: None,
            listeners: Vec::new(),
            workers: None,
            max_connections_per_worker: 2048,
        }
    }

    fn openai_test_bridge() -> OpenAiBridge {
        let client = Client::builder()
            .user_agent("aisix-test/0.1")
            .no_proxy()
            .build()
            .unwrap();
        OpenAiBridge::with_client(client)
    }

    /// State used by the *existing* tests — cache disabled so the
    /// rate-limit / wiremock cases still see every request reach the
    /// upstream. Cache-specific tests build state with the default
    /// constructor (which keeps caching on) instead.
    fn build_state(snapshot: AisixSnapshot, hub: Arc<Hub>) -> ProxyState {
        let handle = SnapshotHandle::new(snapshot);
        ProxyState::new(handle, hub, &cfg()).without_cache()
    }

    fn build_state_with_cache(snapshot: AisixSnapshot, hub: Arc<Hub>) -> ProxyState {
        let handle = SnapshotHandle::new(snapshot);
        ProxyState::new(handle, hub, &cfg())
    }

    const PK_ID: &str = "11111111-1111-1111-1111-111111111111";

    fn model_entry(name: &str) -> ResourceEntry<Model> {
        let cfg = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "openai",
                "model_name": "gpt-4o",
                "provider_key_id": "{PK_ID}"
            }}"#
        );
        let model: Model = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new("model-id-1", model, 1)
    }

    fn provider_key_entry(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let cfg = format!(
            r#"{{"display_name":"openai-up","api_key":"sk-upstream","api_base":"{api_base}","provider":"openai","adapter":"openai"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new(PK_ID, pk, 1)
    }

    fn new_snap(api_base: &str) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(provider_key_entry(api_base));
        snap
    }

    /// An enabled inject-mode PassthroughRoute at `/passthrough/openai`,
    /// carrying the shared PK — the explicit-route successor of the
    /// removed implicit tunnel, so the ported #1116 semantics tests keep
    /// their original request shapes.
    fn passthrough_route_entry(target_url: &str) -> ResourceEntry<aisix_core::PassthroughRoute> {
        let cfg = format!(
            r#"{{
                "name": "openai-tunnel",
                "path_prefix": "/passthrough/openai",
                "target_url": "{target_url}",
                "provider_key_id": "{PK_ID}"
            }}"#
        );
        let route: aisix_core::PassthroughRoute = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new("route-id-1", route, 1)
    }

    fn apikey_entry(key: &str, allowed: &[&str]) -> ResourceEntry<ApiKey> {
        apikey_entry_with_limits(key, allowed, None)
    }

    fn apikey_entry_with_limits(
        key: &str,
        allowed: &[&str],
        rate_limit: Option<serde_json::Value>,
    ) -> ResourceEntry<ApiKey> {
        let allowed_json = serde_json::to_string(&allowed).unwrap();
        let rl_tail = match rate_limit {
            Some(v) => format!(", \"rate_limit\": {v}"),
            None => String::new(),
        };
        // Tests pass the plaintext bearer here (e.g. "sk-caller"); the
        // wire schema stores its SHA-256 (§9A.7B.4). Hash via the
        // canonical helper so request-side `Bearer <plaintext>` lookups
        // line up. `allowed_routes: ["*"]` keeps the passthrough-route
        // tests on the same shared key fixture (typed endpoints never
        // read it).
        let key_hash = ApiKey::hash_bearer(key);
        let cfg = format!(
            r#"{{"key_hash": "{key_hash}", "allowed_models": {allowed_json}, "allowed_routes": ["*"]{rl_tail}}}"#
        );
        let apikey: ApiKey = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new("key-id-1", apikey, 1)
    }

    fn seed_snapshot(model: &str, allowed: &[&str], api_base: &str) -> AisixSnapshot {
        let snap = new_snap(api_base);
        snap.models.insert(model_entry(model));
        snap.apikeys.insert(apikey_entry("sk-caller", allowed));
        snap
    }

    /// Seed an env-scope keyword guardrail into a live snapshot handle.
    ///
    /// Publishes through `handle.rcu()`, which rebuilds the guardrail index of
    /// a state already built on this handle, so it may be called before or
    /// after `build_state`.
    ///
    /// `guardrail_json` must be a valid inline `Guardrail` JSON payload
    /// (same wire shape as `/aisix/<env>/guardrails/<uuid>`).
    /// A single env-scope attachment is inserted alongside it so the
    /// guardrail fires on every request.
    fn seed_guardrail(
        handle: &SnapshotHandle<AisixSnapshot>,
        guardrail_id: &str,
        guardrail_json: &str,
    ) {
        use aisix_core::models::{Guardrail as DomainGuardrail, GuardrailAttachment};
        let gid = guardrail_id.to_string();
        let row: DomainGuardrail = serde_json::from_str(guardrail_json).unwrap();
        let att: GuardrailAttachment = serde_json::from_str(&format!(
            r#"{{"guardrail_id": "{gid}", "scope_type": "env", "priority": 50}}"#
        ))
        .unwrap();
        // rcu: load current snapshot → clone it → insert guardrail entries →
        // store the new snapshot and bump the version. The closure is
        // idempotent: re-inserting the same id merely overwrites with
        // identical data, so retries under contention are safe.
        handle.rcu(|snap| {
            let mut new_snap = snap.clone();
            Arc::make_mut(&mut new_snap.guardrails).insert(ResourceEntry::new(
                gid.clone(),
                row.clone(),
                1,
            ));
            Arc::make_mut(&mut new_snap.guardrail_attachments).insert(ResourceEntry::new(
                format!("att-{gid}"),
                att.clone(),
                1,
            ));
            new_snap
        });
    }

    /// Insert a default-enabled cache policy on the snapshot so the
    /// proxy's cache gate (chat::dispatch) opens the lookup path.
    /// Stage 2 honors existence + `enabled`; Stage 3 honors
    /// `applies_to`. The default `applies_to=all` (set by serde
    /// when omitted) matches every request, so existing tests that
    /// seed a bare policy keep passing.
    fn seed_cache_policy(snap: &AisixSnapshot, name: &str) {
        seed_cache_policy_with_applies_to(snap, name, "all");
    }

    /// Like `seed_cache_policy` but with a specific `applies_to`
    /// clause — used by the Stage 3 tests that pin the matcher's
    /// behaviour on `model:<name>` / `api_key:<id>`.
    fn seed_cache_policy_with_applies_to(snap: &AisixSnapshot, name: &str, applies_to: &str) {
        let cfg =
            format!(r#"{{"name": "{name}", "backend": "memory", "applies_to": "{applies_to}"}}"#,);
        let policy: aisix_core::models::CachePolicy = serde_json::from_str(&cfg).unwrap();
        snap.cache_policies
            .insert(ResourceEntry::new(format!("cp-id-{name}"), policy, 1));
    }

    /// Disabled-policy seeder for #154 regression coverage. Posts a
    /// `CachePolicy{enabled: false, applies_to: "all"}` so the
    /// cache-gate predicate at chat.rs (`entry.value.enabled && ...`)
    /// must skip it.
    fn seed_cache_policy_disabled(snap: &AisixSnapshot, name: &str) {
        let cfg = format!(
            r#"{{"name": "{name}", "backend": "memory", "applies_to": "all", "enabled": false}}"#,
        );
        let policy: aisix_core::models::CachePolicy = serde_json::from_str(&cfg).unwrap();
        snap.cache_policies
            .insert(ResourceEntry::new(format!("cp-id-{name}"), policy, 1));
    }

    /// Policy seeder with an explicit `backend` — used by the #519
    /// B.8 tests that pin per-policy backend dispatch.
    fn seed_cache_policy_with_backend(snap: &AisixSnapshot, name: &str, backend: &str) {
        let cfg = format!(r#"{{"name": "{name}", "backend": "{backend}", "applies_to": "all"}}"#);
        let policy: aisix_core::models::CachePolicy = serde_json::from_str(&cfg).unwrap();
        snap.cache_policies
            .insert(ResourceEntry::new(format!("cp-id-{name}"), policy, 1));
    }

    fn seed_snapshot_with_limits(
        model: &str,
        allowed: &[&str],
        api_base: &str,
        rate_limit: serde_json::Value,
    ) -> AisixSnapshot {
        let snap = new_snap(api_base);
        snap.models.insert(model_entry(model));
        snap.apikeys.insert(apikey_entry_with_limits(
            "sk-caller",
            allowed,
            Some(rate_limit),
        ));
        snap
    }

    async fn run(app: Router, req: Request<Body>) -> axum::http::Response<Body> {
        app.oneshot(req).await.unwrap()
    }

    #[tokio::test]
    async fn non_streaming_happy_path_returns_openai_shaped_json() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-upstream",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "hi"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hello"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["choices"][0]["message"]["content"], "hi");
        assert_eq!(v["usage"]["total_tokens"], 3);
    }

    #[tokio::test]
    async fn missing_authorization_returns_401_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"my-gpt4","messages":[]}"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_api_key");
    }

    // ─── /mcp OAuth discovery surface (AISIX-Cloud#1143) ─────────────

    /// Activate the discovery surface on a snapshot: a valid
    /// mcp_auth_settings row plus one enabled trust provider.
    fn seed_oauth_discovery(snap: &AisixSnapshot) {
        let settings: aisix_core::models::McpAuthSettings =
            serde_json::from_str(r#"{"resource_url": "https://gw.example.com/mcp"}"#).unwrap();
        snap.mcp_auth_settings
            .insert(ResourceEntry::new("env-1", settings, 1));
        let provider: aisix_core::models::OidcProvider = serde_json::from_str(
            r#"{"name":"corp","issuer":"https://sso.example.com/realms/agents",
                "audiences":["https://gw.example.com/mcp"],
                "required_scopes":["mcp:tools"]}"#,
        )
        .unwrap();
        snap.oidc_providers
            .insert(ResourceEntry::new("op-1", provider, 1));
    }

    #[tokio::test]
    async fn prm_endpoints_serve_the_document_when_active() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        seed_oauth_discovery(&snap);
        let app = build_router(build_state(snap, hub));

        for path in [
            "/.well-known/oauth-protected-resource",
            "/.well-known/oauth-protected-resource/mcp",
        ] {
            let req = Request::builder()
                .method("GET")
                .uri(path)
                .body(Body::empty())
                .unwrap();
            let resp = run(app.clone(), req).await;
            assert_eq!(resp.status(), StatusCode::OK, "{path}");
            let bytes = to_bytes(resp.into_body(), 4096).await.unwrap();
            let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(v["resource"], "https://gw.example.com/mcp", "{path}");
            assert_eq!(
                v["authorization_servers"],
                serde_json::json!(["https://sso.example.com/realms/agents"]),
                "{path}"
            );
            assert_eq!(v["scopes_supported"], serde_json::json!(["mcp:tools"]));
        }
    }

    #[tokio::test]
    async fn prm_head_carries_the_get_headers_and_no_body() {
        // RFC 9110 §9.3.2. The routes are `any(...)`, so none of axum's
        // `get()` body stripping applies and the handler owns this.
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        seed_oauth_discovery(&snap);
        let app = build_router(build_state(snap, hub));

        for path in [
            "/.well-known/oauth-protected-resource",
            "/.well-known/oauth-protected-resource/mcp",
        ] {
            let get = run(
                app.clone(),
                Request::builder()
                    .method("GET")
                    .uri(path)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            let get_length = get
                .headers()
                .get("content-length")
                .expect("GET reports a length")
                .clone();

            let head = run(
                app.clone(),
                Request::builder()
                    .method("HEAD")
                    .uri(path)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            assert_eq!(head.status(), StatusCode::OK, "{path}");
            assert_eq!(
                head.headers().get("content-length"),
                Some(&get_length),
                "{path}: HEAD reports the length GET would send"
            );
            assert_eq!(
                head.headers().get("content-type").map(|v| v.as_bytes()),
                Some(&b"application/json"[..]),
                "{path}"
            );
            let body = to_bytes(head.into_body(), 4096).await.unwrap();
            assert!(body.is_empty(), "{path}: HEAD must send no content");
        }
    }

    #[tokio::test]
    async fn prm_endpoints_404_while_dormant() {
        let hub = Arc::new(Hub::new());
        // No mcp_auth_settings row: pre-#1143 state, byte-identical.
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        for path in [
            "/.well-known/oauth-protected-resource",
            "/.well-known/oauth-protected-resource/mcp",
        ] {
            // Every method — not just GET — must keep answering the bare
            // 404 the axum fallback produced before these routes existed.
            for method in ["GET", "POST", "PUT", "DELETE"] {
                let req = Request::builder()
                    .method(method)
                    .uri(path)
                    .body(Body::empty())
                    .unwrap();
                let resp = run(app.clone(), req).await;
                assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{method} {path}");
            }
        }
    }

    #[tokio::test]
    async fn prm_endpoints_reject_non_get_methods_when_active() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        seed_oauth_discovery(&snap);
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/.well-known/oauth-protected-resource")
            .body(Body::empty())
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(
            resp.headers().get("allow").and_then(|v| v.to_str().ok()),
            Some("GET, HEAD")
        );
    }

    #[tokio::test]
    async fn mcp_auth_failures_carry_the_challenge_when_active() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        seed_oauth_discovery(&snap);
        let app = build_router(build_state(snap, hub));

        // No credentials: bare resource_metadata.
        let req = Request::builder()
            .method("POST")
            .uri("/mcp")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
            ))
            .unwrap();
        let resp = run(app.clone(), req).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        let challenge = resp
            .headers()
            .get("www-authenticate")
            .expect("401 on active /mcp must carry WWW-Authenticate")
            .to_str()
            .unwrap()
            .to_string();
        assert_eq!(
            challenge,
            "Bearer resource_metadata=\
             \"https://gw.example.com/.well-known/oauth-protected-resource/mcp\""
        );

        // A presented-but-unknown credential adds error="invalid_token".
        let req = Request::builder()
            .method("POST")
            .uri("/mcp")
            .header("authorization", "Bearer sk-wrong")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        let challenge = resp
            .headers()
            .get("www-authenticate")
            .expect("rejected credential must carry WWW-Authenticate")
            .to_str()
            .unwrap()
            .to_string();
        assert!(challenge.contains("error=\"invalid_token\""), "{challenge}");
        assert!(challenge.contains("resource_metadata="), "{challenge}");
    }

    #[tokio::test]
    async fn mcp_401_has_no_challenge_while_dormant() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/mcp")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        assert!(
            resp.headers().get("www-authenticate").is_none(),
            "dormant /mcp must stay byte-identical to pre-#1143"
        );
    }

    #[tokio::test]
    async fn v1_auth_failures_never_carry_the_challenge() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        seed_oauth_discovery(&snap);
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"my-gpt4","messages":[]}"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        assert!(
            resp.headers().get("www-authenticate").is_none(),
            "the challenge is scoped to /mcp; /v1 is unchanged"
        );
    }

    #[tokio::test]
    async fn livez_reports_plain_ok_by_default() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("GET")
            .uri("/livez")
            .body(Body::empty())
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        assert_eq!(std::str::from_utf8(&bytes).unwrap(), "ok");
    }

    /// Every response — including success bodies, error envelopes, and
    /// short-circuited middleware rejections — must carry the gateway's
    /// `Server` product token (`AISIX/<version>`) so clients can identify
    /// the data plane without round-tripping to a status endpoint.
    #[tokio::test]
    async fn server_header_identifies_the_data_plane() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        // Success path — plain handler response.
        let ok_req = Request::builder()
            .method("GET")
            .uri("/livez")
            .body(Body::empty())
            .unwrap();
        let ok_resp = run(app.clone(), ok_req).await;
        let ok_server = ok_resp
            .headers()
            .get(axum::http::header::SERVER)
            .expect("success response must carry Server header")
            .to_str()
            .unwrap()
            .to_string();
        assert!(
            ok_server.starts_with("AISIX/") && ok_server.len() > "AISIX/".len(),
            "expected `AISIX/<version>`, got {ok_server:?}"
        );

        // Error path — auth failure envelope. Same Server header must
        // appear so error responses don't accidentally hide the gateway's
        // identity (and don't leak any upstream Server token).
        let unauth_req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"my-gpt4","messages":[]}"#))
            .unwrap();
        let unauth_resp = run(app, unauth_req).await;
        assert_eq!(unauth_resp.status(), StatusCode::UNAUTHORIZED);
        let err_server = unauth_resp
            .headers()
            .get(axum::http::header::SERVER)
            .expect("error response must carry Server header")
            .to_str()
            .unwrap();
        assert_eq!(err_server, ok_server);
    }

    /// The 413 short-circuit runs INSIDE `SetResponseHeaderLayer` —
    /// `enforce_request_body_limit` rejects the request before any
    /// handler executes. This pins layer ordering: a regression that
    /// moves `SetResponseHeaderLayer` inside the body-limit middleware
    /// (or anywhere "below" it in the stack) would silently strip the
    /// Server header from 413 responses while every existing test
    /// still passed.
    #[tokio::test]
    async fn server_header_present_on_413_short_circuit() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let oversized = 2 * 1024 * 1024; // 2 MiB > 1 MiB cap from cfg()
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", oversized.to_string())
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let server = resp
            .headers()
            .get(axum::http::header::SERVER)
            .expect("413 short-circuit must carry Server header")
            .to_str()
            .unwrap();
        assert!(
            server.starts_with("AISIX/"),
            "expected `AISIX/<version>`, got {server:?}"
        );
    }

    /// Security contract: the gateway must NEVER leak an upstream
    /// provider's `Server` token to the client. The passthrough handler
    /// copies upstream response headers wholesale (minus hop-by-hop),
    /// so an upstream like Cloudflare/nginx/gunicorn would surface its
    /// own Server unless `overriding` actually replaces it. A regression
    /// that swapped `overriding` → `if_not_present` would be a silent
    /// information-disclosure bug (provider fingerprinting via error
    /// envelopes) — this test locks the no-leak property.
    #[tokio::test]
    async fn server_header_overrides_upstream_provider_token_no_leak() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    // Upstream's identity — MUST NOT survive the round-trip.
                    .insert_header("server", "cloudflare-nginx/3.7-leakthis")
                    .set_body_json(serde_json::json!({
                        "id": "cmpl-upstream",
                        "model": "gpt-4o",
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "x"},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                    })),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Exactly one Server value — `overriding` replaces, doesn't append.
        let all: Vec<_> = resp
            .headers()
            .get_all(axum::http::header::SERVER)
            .iter()
            .collect();
        assert_eq!(
            all.len(),
            1,
            "exactly one Server value expected; got {all:?}"
        );

        let server = all[0].to_str().unwrap();
        assert!(
            server.starts_with("AISIX/"),
            "Server must be the gateway identity; got {server:?}"
        );
        assert!(
            !server.contains("cloudflare") && !server.contains("nginx"),
            "Upstream Server token leaked through; got {server:?}"
        );
    }

    #[tokio::test]
    async fn livez_rejects_non_get_requests() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/livez")
            .body(Body::empty())
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
    }

    #[tokio::test]
    async fn livez_stays_200_when_shutting_down() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let state = build_state(snap, hub);
        state.livez.mark_shutting_down();
        let app = build_router(state);

        let req = Request::builder()
            .method("GET")
            .uri("/livez")
            .body(Body::empty())
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "a draining process is healthy; failing liveness asks the platform \
             to restart it, which kills the requests the drain is finishing",
        );
    }

    #[tokio::test]
    async fn readyz_503s_when_the_config_probe_reports_no_apply_yet() {
        // Pins the config_apply_age plumbing through the router: a wired
        // probe reporting "no apply yet" must gate readiness with a 503.
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let state = build_state(snap, hub).with_config_apply_age(Arc::new(|| None));
        let app = build_router(state);

        let req = Request::builder()
            .method("GET")
            .uri("/readyz?verbose")
            .body(Body::empty())
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        assert!(text.contains("[-]config failed: not ready"));
    }

    #[tokio::test]
    async fn readyz_defaults_to_fail_closed_and_allows_always_fresh_opt_out() {
        async fn get_readyz(state: ProxyState) -> (StatusCode, String) {
            let req = Request::builder()
                .method("GET")
                .uri("/readyz?verbose")
                .body(Body::empty())
                .unwrap();
            let resp = run(build_router(state), req).await;
            let status = resp.status();
            let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
            (status, String::from_utf8(bytes.to_vec()).unwrap())
        }

        let metrics = Arc::new(aisix_obs::Metrics::new(false));
        let states = [
            build_state(AisixSnapshot::new(), Arc::new(Hub::new())),
            ProxyState::with_components(
                SnapshotHandle::new(AisixSnapshot::new()),
                Arc::new(Hub::new()),
                Arc::new(aisix_ratelimit::Limiter::new()),
                metrics,
                None,
                &cfg(),
                |dispatcher| {
                    aisix_guardrails::LiveGuardrailIndex::new_with_sink(
                        SnapshotHandle::new(AisixSnapshot::new()),
                        None,
                        None,
                        dispatcher,
                    )
                },
            ),
        ];

        for state in states {
            let (status, body) = get_readyz(state.clone()).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            assert!(body.contains("[-]config failed: not ready"));

            let fresh = state.with_config_always_fresh();
            let (status, body) = get_readyz(fresh.clone()).await;
            assert_eq!(status, StatusCode::OK);
            assert!(body.contains("[+]config ok"));

            fresh.livez.mark_shutting_down();
            let (status, body) = get_readyz(fresh).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            assert!(body.contains("[-]shutdown failed: draining"));
        }
    }

    #[tokio::test]
    async fn readyz_stays_200_when_no_config_event_has_arrived_in_hours() {
        // A gateway whose environment is not changing receives no config
        // events, so the apply age grows without bound while the gateway is
        // perfectly healthy. Readiness must not read that as a fault: it
        // used to 503 past five minutes, which emptied the Kubernetes
        // Service of every replica once a deployment went idle.
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let state = build_state(snap, hub)
            .with_config_apply_age(Arc::new(|| Some(std::time::Duration::from_secs(7200))));
        let app = build_router(state);

        let req = Request::builder()
            .method("GET")
            .uri("/readyz?verbose")
            .body(Body::empty())
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        assert!(text.contains("[+]config ok"));
    }

    #[tokio::test]
    async fn health_route_is_not_found() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("GET")
            .uri("/health")
            .body(Body::empty())
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn unknown_api_key_returns_401() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-does-not-exist")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"my-gpt4","messages":[]}"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn model_not_in_allowed_list_returns_403() {
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        // ApiKey allows only "other-model", the caller asks for "my-gpt4".
        let snap = seed_snapshot("my-gpt4", &["other-model"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "permission_denied");
    }

    #[tokio::test]
    async fn unknown_model_returns_404_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["*"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"no-such-model","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "model_not_found");
    }

    #[tokio::test]
    async fn empty_messages_returns_400() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"my-gpt4","messages":[]}"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    /// Issue #324: missing required field on the chat-completion
    /// request body must surface as **400 Bad Request** per OpenAI's
    /// wire contract, not 422 Unprocessable Entity. SDKs branching
    /// on the status code see different semantics depending on
    /// which proxy they sit behind; a customer migrating between
    /// OpenAI direct and a gateway-fronted deployment needs the
    /// 400-vs-422 distinction to be wire-stable.
    ///
    /// Pre-fix: axum's `Json<ChatFormat>` extractor returned
    /// `JsonRejection::JsonDataError` → 422.
    /// Post-fix: the handler intercepts the JsonRejection and maps
    /// to `ProxyError::InvalidRequest` → 400.
    #[tokio::test]
    async fn missing_model_field_returns_400_not_422() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        // Valid JSON, valid `messages` field, but `model` omitted —
        // the OpenAI ChatCompletion contract requires it.
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "missing model field must surface as 400 per OpenAI wire contract — #324",
        );
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// Companion case: missing `messages` field must also surface
    /// as 400. Same OpenAI wire contract — `messages` is required.
    #[tokio::test]
    async fn missing_messages_field_returns_400_not_422() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"my-gpt4"}"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "missing messages field must surface as 400 per OpenAI wire contract — #324",
        );
        // Pin the envelope shape too — a future regression that
        // returned 400 with a non-OpenAI envelope (or empty body)
        // would otherwise pass on status alone. Per audit MEDIUM on
        // PR #400.
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// Companion case: malformed JSON (syntax error) also must
    /// surface as 400, not 422. Same handler path as #324 — the
    /// JsonRejection variants for syntax vs data error both map
    /// to InvalidRequest.
    #[tokio::test]
    async fn malformed_json_returns_400() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(r#"{not even valid json"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "malformed JSON must surface as 400, not 422",
        );
        // Envelope-shape pin matching the sibling missing-field
        // tests — same JsonRejection → InvalidRequest path; the
        // envelope must stay OpenAI-shape on every variant.
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// Issue #159: a request body whose declared `Content-Length`
    /// exceeds the configured cap must surface as `413 Content Too
    /// Large` per RFC 9110 §15.5.14, NOT as `ECONNRESET` from a
    /// mid-write socket close. Regression: the handler-level body
    /// extractor's overflow path was racing the client write,
    /// surfacing as a network failure indistinguishable from a
    /// gateway crash. The new middleware short-circuits on the
    /// declared size before any handler runs.
    #[tokio::test]
    async fn oversize_body_returns_413_envelope_with_content_length_check() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        // Declare a Content-Length well over the test cfg's 1 MiB cap
        // but ship a tiny actual body — the middleware MUST reject
        // based on the declared size alone, before reading the body.
        // (A real caller's `JSON.stringify` would set Content-Length
        // matching the body size; the assertion is "we trust the
        // declared header for the early reject".)
        let oversized = 2 * 1024 * 1024; // 2 MiB > 1 MiB cap
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", oversized.to_string())
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        // OpenAI-shape envelope per docs/api-proxy.md §3:
        // `{ "error": { "message": ..., "type": "..." } }`
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let message = v["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("limit"),
            "413 message should reference the limit; got {message:?}"
        );
    }

    /// Audit HIGH-3 (#343): the body-limit middleware runs BEFORE
    /// the `/v1/messages` handler, so its rejection path must emit
    /// the Anthropic-shape envelope rather than the OpenAI-shape
    /// envelope — otherwise the Claude SDK's strict parser falls
    /// through to a generic exception. Same contract as the handler-
    /// side `into_anthropic_response()` for #336.
    #[tokio::test]
    async fn oversize_body_on_v1_messages_returns_anthropic_envelope_request_too_large() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let oversized = 2 * 1024 * 1024;
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", oversized.to_string())
            .body(Body::from(
                r#"{"model":"my-gpt4","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        // Anthropic-shape envelope per docs.anthropic.com/en/api/errors:
        // `{ "type": "error", "error": { "type": "...", "message": "..." } }`.
        assert_eq!(v["type"], "error", "Anthropic top-level discriminator");
        assert_eq!(
            v["error"]["type"], "request_too_large",
            "413 → Anthropic-canonical request_too_large per status-to-type mapping",
        );
        // OpenAI-only fields must be absent.
        assert!(v["error"].get("code").is_none());
        assert!(v["error"].get("param").is_none());
    }

    /// Audit MEDIUM-A (3rd audit) on #343: when the caller streams an
    /// oversize body without a declared Content-Length, the
    /// `enforce_request_body_limit` middleware skips its early reject
    /// (no length to compare), and the `Json<Value>` extractor's
    /// `DefaultBodyLimit` cap fires during read. That produces a
    /// `JsonRejection::BytesRejection`, which the handler MUST map
    /// to `RequestTooLarge` (413 + `error.type=="request_too_large"`)
    /// rather than `InvalidRequest` (400 + `"invalid_request_error"`)
    /// — the Claude SDK branches on `error.type=="request_too_large"`
    /// to mark requests as "non-retriable cap exceeded"; folding it
    /// into 400 breaks the retry-policy signal.
    #[tokio::test]
    async fn streaming_oversize_body_on_v1_messages_returns_413_request_too_large() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        // Build a streaming body that yields > 1 MiB chunk-by-chunk
        // with NO upstream-set Content-Length. The middleware can't
        // decide on size and will pass through; the per-extractor
        // `DefaultBodyLimit` cap (set to `request_body_limit_bytes`
        // in `build_router`) fires on the read, surfacing as
        // `JsonRejection::BytesRejection`.
        let chunk = vec![b'x'; 200 * 1024]; // 200 KiB per chunk
        let stream =
            futures::stream::iter((0..10).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let body = Body::from_stream(stream);
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            // Intentionally NO Content-Length.
            .body(body)
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "streaming-oversize must surface as 413 request_too_large, NOT 400 invalid_request_error",
        );
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(
            v["error"]["type"], "request_too_large",
            "Anthropic-canonical 413 → request_too_large; mistakenly folding into invalid_request_error \
             breaks the Claude SDK's retry-policy branch",
        );
    }

    /// Audit LOW-A (3rd audit) on #343: the path-match guard in
    /// `enforce_request_body_limit` must accept both `/v1/messages`
    /// and `/v1/messages/` (trailing slash) — axum's path
    /// normalization routes both to the Anthropic handler, but a
    /// strict `==` check on the bare form would miss the trailing-
    /// slash variant. SDKs don't add the slash; non-SDK callers
    /// (curl, custom clients) might.
    #[tokio::test]
    async fn oversize_body_on_v1_messages_trailing_slash_still_anthropic_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let oversized = 2 * 1024 * 1024;
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages/")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", oversized.to_string())
            .body(Body::from(
                r#"{"model":"my-gpt4","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            v["type"], "error",
            "trailing-slash /v1/messages/ must still emit Anthropic envelope",
        );
        assert_eq!(v["error"]["type"], "request_too_large");
    }

    /// Companion to the above: duplicate Content-Length on /v1/messages
    /// also emits Anthropic envelope. Smuggling-rejection path runs
    /// in the same middleware as the body-limit reject.
    #[tokio::test]
    async fn duplicate_content_length_on_v1_messages_returns_anthropic_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let body =
            r#"{"model":"my-gpt4","max_tokens":10,"messages":[{"role":"user","content":"hi"}]}"#;
        let mut req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        req.headers_mut().append(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from(body.len()),
        );
        req.headers_mut().append(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from(body.len() + 1),
        );
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// Issue #159 audit MEDIUM-3: duplicate `Content-Length` headers
    /// are a classic request-smuggling vector — a server that acts on
    /// the first value while a downstream peer acts on the second can
    /// be tricked into framing the body wrongly. Per RFC 9110 §8.6 a
    /// server SHOULD reject the request rather than disambiguate.
    #[tokio::test]
    async fn duplicate_content_length_headers_return_400_invalid_request() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let body = r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#;
        let mut req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        // Inject TWO Content-Length headers (simulating a smuggling
        // attempt). axum's HeaderMap supports `append` for duplicate
        // names; the middleware must reject rather than read the
        // first value.
        req.headers_mut().append(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from(body.len()),
        );
        req.headers_mut().append(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from(body.len() + 1),
        );

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let message = v["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("Content-Length"),
            "smuggling-rejection message should mention Content-Length; got {message:?}"
        );
    }

    fn build_state_with_limit(snapshot: AisixSnapshot, hub: Arc<Hub>, limit: usize) -> ProxyState {
        let handle = SnapshotHandle::new(snapshot);
        let cfg = ProxyConfig {
            addr: "127.0.0.1:0".into(),
            request_body_limit_bytes: limit,
            real_ip: Default::default(),
            request_id: Default::default(),
            url_rewrites: Vec::new(),
            expose_debug_headers: false,
            tls: None,
            listeners: Vec::new(),
            workers: None,
            max_connections_per_worker: 2048,
        };
        ProxyState::new(handle, hub, &cfg).without_cache()
    }

    /// `request_body_limit_bytes: 0` (the default) disables the cap
    /// entirely. The load-bearing detail is axum's BUILT-IN 2 MiB
    /// `DefaultBodyLimit`: merely skipping our `max(limit)` layer would
    /// still reject bodies over 2 MiB with a stock rejection, so the
    /// router must install `DefaultBodyLimit::disable()`. A 2.5 MiB body
    /// — over axum's built-in cap — must reach the handler on both the
    /// declared-Content-Length path and the chunked path.
    #[tokio::test]
    async fn zero_limit_admits_bodies_over_axums_builtin_cap() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state_with_limit(snap, hub, 0));

        let filler = "x".repeat(2 * 1024 * 1024 + 512 * 1024); // 2.5 MiB
        let body =
            format!(r#"{{"model":"my-gpt4","messages":[{{"role":"user","content":"{filler}"}}]}}"#);

        // Declared Content-Length path (the middleware's early check).
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", body.len().to_string())
            .body(Body::from(body.clone()))
            .unwrap();
        let resp = run(app.clone(), req).await;
        assert_ne!(
            resp.status(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "limit 0 must not reject on declared size"
        );
        // The body parsed and dispatch ran (and failed on the unusable
        // upstream) — proving the request got PAST the extractor.
        assert!(
            resp.status().is_server_error(),
            "expected an upstream dispatch failure, got {}",
            resp.status()
        );

        // Chunked path (no Content-Length): this is the one axum's
        // built-in 2 MiB default would kill without `disable()`.
        let chunks: Vec<_> = body
            .into_bytes()
            .chunks(200 * 1024)
            .map(|c| c.to_vec())
            .collect();
        let stream = futures::stream::iter(chunks.into_iter().map(Ok::<_, std::io::Error>));
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from_stream(stream))
            .unwrap();
        let resp = run(app, req).await;
        assert_ne!(
            resp.status(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "limit 0 must not cap a chunked body at axum's 2 MiB default"
        );
        assert!(resp.status().is_server_error());
    }

    /// A caller that sends everything it declared leaves the connection
    /// clean, so it can actually read the 413 the drain exists to
    /// deliver. This is the only outcome that is not a warning.
    #[tokio::test]
    async fn drain_reports_a_body_the_client_finished_sending() {
        let drain = drain_body(Body::from(vec![b'x'; 4096])).await;
        assert_eq!(drain.outcome, DrainOutcome::Completed);
        assert_eq!(drain.bytes, 4096);
    }

    /// Past the byte cap the rest of the body is never read, so the
    /// caller is likely to see a reset instead of the 413 — an operator
    /// has to be able to tell that apart from a clean drain.
    #[tokio::test]
    async fn drain_reports_hitting_the_byte_cap() {
        // One MiB over the 32 MiB cap, in chunks so nothing holds the
        // whole body at once.
        let chunk = vec![b'x'; 1024 * 1024];
        let stream =
            futures::stream::iter((0..33).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let drain = drain_body(Body::from_stream(stream)).await;
        assert_eq!(drain.outcome, DrainOutcome::CapReached);
        assert_eq!(drain.bytes, 32 * 1024 * 1024);
    }

    /// A client that dribbles (or stops) holds the drain until the time
    /// budget expires. `start_paused` advances the clock as soon as the
    /// runtime idles, so this costs no wall-clock time.
    #[tokio::test(start_paused = true)]
    async fn drain_reports_the_time_budget_expiring() {
        let head = futures::stream::iter([Ok::<_, std::io::Error>(vec![b'x'; 512])]);
        let never_ends = head.chain(futures::stream::pending());
        let drain = drain_body(Body::from_stream(never_ends)).await;
        assert_eq!(drain.outcome, DrainOutcome::Timeout);
        // What had been absorbed when the budget ran out, not zero.
        assert_eq!(drain.bytes, 512);
    }

    /// The client going away mid-body used to be folded into "drained
    /// fine" by a `while let Some(Ok(_))` loop, which is exactly the case
    /// an operator is trying to explain when a caller reports a reset.
    #[tokio::test]
    async fn drain_reports_the_client_vanishing_mid_body() {
        let stream = futures::stream::iter([
            Ok(vec![b'x'; 256]),
            Err(std::io::Error::other("connection reset")),
        ]);
        let drain = drain_body(Body::from_stream(stream)).await;
        assert_eq!(drain.outcome, DrainOutcome::ClientReadError);
        assert_eq!(drain.bytes, 256);
    }

    /// The rate limiter must never swallow the FIRST warning of a kind —
    /// that is the one an operator needs — and must not let one noisy
    /// outcome mask another's first occurrence.
    #[test]
    fn the_first_warning_of_each_abnormal_outcome_survives_the_rate_limit() {
        assert!(warn_allowed(DrainOutcome::Timeout));
        assert!(!warn_allowed(DrainOutcome::Timeout), "second within 1s");
        assert!(
            warn_allowed(DrainOutcome::ClientReadError),
            "a different outcome keeps its own budget"
        );
        assert!(
            !warn_allowed(DrainOutcome::Completed),
            "a clean drain is not a warning"
        );
    }

    /// A body-cap rejection short-circuits BEFORE any handler runs, and
    /// both the access log and the request metrics are emitted BY the
    /// handlers — so pre-fix a caller got a 413 the gateway kept no
    /// record of: nothing in the log, no `aisix_requests_total` sample.
    /// "Client reports 413, gateway shows nothing" was indistinguishable
    /// from the request never arriving.
    ///
    /// The metric is what this asserts, because it is per-`ProxyState`
    /// and so unaffected by whatever else the suite is doing; the log
    /// line — process-global tracing state, not safely assertable from a
    /// parallel unit test — is pinned end-to-end in the `body-edges` E2E.
    #[tokio::test]
    async fn body_cap_short_circuit_is_counted_like_any_other_terminal_path() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let state = build_state(snap, hub); // 1 MiB cap from cfg()
        let app = build_router(state.clone());

        let oversized = 2 * 1024 * 1024;
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", oversized.to_string())
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let scrape = state.metrics.render();
        assert!(
            scrape.contains("aisix_requests_total") && scrape.contains(r#"status="413""#),
            "the 413 must be counted, got: {scrape}"
        );
    }

    /// The refusal is counted with the outcome of its drain, and both
    /// labels stay bounded: `endpoint` collapses to a route template even
    /// when the caller invents the path. This surface answers before
    /// authentication, so an unbounded label here would let anyone mint
    /// series at will (#451).
    #[tokio::test]
    async fn body_cap_rejection_is_counted_with_a_bounded_endpoint_and_its_outcome() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let state = build_state(snap, hub); // 1 MiB cap from cfg()
        let app = build_router(state.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/passthrough/openai/caller-invented-path-9d3f")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", (2 * 1024 * 1024).to_string())
            .body(Body::from("{}"))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let scrape = state.metrics.render();
        let sample = scrape
            .lines()
            .find(|l| l.starts_with("aisix_proxy_request_body_limit_rejections_total{"))
            .unwrap_or_else(|| panic!("the refusal must be counted, got: {scrape}"));
        assert!(
            sample.contains(r#"endpoint="/passthrough_route""#),
            "the caller's path must not reach the label: {sample}"
        );
        assert!(sample.contains(r#"outcome="completed""#), "{sample}");
        // A relayed API is not the gateway's own OpenAI surface, and the
        // usage event already tags these rows `passthrough` — the two must
        // not put one request on different protocols.
        assert!(
            sample.contains(r#"inbound_protocol="passthrough""#),
            "{sample}"
        );
    }

    /// The chunked path reaches the handler, which rejects at its body
    /// extractor and returns before the dispatch tail — silent for the
    /// same reason, one layer further in. Locks the handler-side half.
    #[tokio::test]
    async fn chunked_oversize_rejection_is_counted_like_any_other_terminal_path() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let state = build_state(snap, hub);
        let app = build_router(state.clone());

        let chunk = vec![b'x'; 200 * 1024];
        let stream =
            futures::stream::iter((0..10).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let req = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from_stream(stream))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let scrape = state.metrics.render();
        assert!(
            scrape.contains(r#"status="413""#),
            "the 413 must be counted, got: {scrape}"
        );
    }

    /// The duplicate-Content-Length rejection is smuggling hygiene, not
    /// a size limit — it must keep firing when the cap is disabled.
    #[tokio::test]
    async fn zero_limit_still_rejects_duplicate_content_length() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state_with_limit(snap, hub, 0));

        let body = r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#;
        let mut req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        req.headers_mut().append(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from(body.len()),
        );
        req.headers_mut().append(
            axum::http::header::CONTENT_LENGTH,
            axum::http::HeaderValue::from(body.len() + 1),
        );
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    /// Chunked oversize on a handler that used to take a bare
    /// `Json<Value>` extractor: the rejection must be the OpenAI
    /// envelope, not axum's stock `text/plain` 413. (The
    /// Content-Length path was already correct via the middleware;
    /// the chunked path leaked the stock rejection.)
    #[tokio::test]
    async fn chunked_oversize_on_v1_completions_returns_openai_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let chunk = vec![b'x'; 200 * 1024];
        let stream =
            futures::stream::iter((0..10).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let req = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from_stream(stream))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes)
            .expect("413 must carry the JSON envelope, not axum's text/plain rejection");
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// Same contract for the raw-`Bytes` handlers (batches /
    /// fine-tuning).
    #[tokio::test]
    async fn chunked_oversize_on_v1_batches_returns_openai_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let chunk = vec![b'x'; 200 * 1024];
        let stream =
            futures::stream::iter((0..10).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let req = Request::builder()
            .method("POST")
            .uri("/v1/batches")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from_stream(stream))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes)
            .expect("413 must carry the JSON envelope, not axum's text/plain rejection");
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// Chunked oversize multipart upload: axum's `MultipartError`
    /// classifies the cap hit as 413, and the handlers must preserve
    /// that instead of folding every multipart error into 400.
    #[tokio::test]
    async fn chunked_oversize_multipart_returns_413_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let boundary = "aisix-test-boundary-413";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
                 filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend(vec![b'x'; 2 * 1024 * 1024]); // over the 1 MiB test cap
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let chunks: Vec<_> = body.chunks(200 * 1024).map(|c| c.to_vec()).collect();
        let stream = futures::stream::iter(chunks.into_iter().map(Ok::<_, std::io::Error>));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("authorization", "Bearer sk-caller")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(Body::from_stream(stream))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let message = v["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("limit"),
            "413 message should reference the limit; got {message:?}"
        );
    }

    /// The passthrough tunnel reads its body manually (`to_bytes`), so
    /// the `0` sentinel has to be widened there too — this is the site
    /// the first audit round caught unconverted, where every POST got
    /// `413 request body exceeds 0-byte limit` on the new default.
    #[tokio::test]
    async fn zero_limit_passthrough_post_is_not_rejected() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        snap.passthrough_routes
            .insert(passthrough_route_entry("http://unused"));
        let app = build_router(build_state_with_limit(snap, hub, 0));

        let req = Request::builder()
            .method("POST")
            .uri("/passthrough/openai/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"model":"gpt-4o","input":"hi"}"#))
            .unwrap();
        let resp = run(app, req).await;
        assert_ne!(
            resp.status(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "limit 0 must not reject the passthrough body"
        );
        // Past the body read; the dispatch then failed on the unusable
        // upstream.
        assert!(
            resp.status().is_server_error(),
            "expected an upstream dispatch failure, got {}",
            resp.status()
        );
    }

    /// With a configured cap, a chunked over-limit passthrough body is
    /// a 413 in the envelope — and a transport fault stays a 400, no
    /// longer mislabelled as `RequestTooLarge`.
    #[tokio::test]
    async fn chunked_oversize_on_passthrough_returns_openai_envelope() {
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        snap.passthrough_routes
            .insert(passthrough_route_entry("http://unused"));
        let app = build_router(build_state(snap, hub));

        let chunk = vec![b'x'; 200 * 1024];
        let stream =
            futures::stream::iter((0..10).map(move |_| Ok::<_, std::io::Error>(chunk.clone())));
        let req = Request::builder()
            .method("POST")
            .uri("/passthrough/openai/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from_stream(stream))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value =
            serde_json::from_slice(&bytes).expect("413 must carry the JSON envelope");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let message = v["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("limit"),
            "413 message should reference the limit; got {message:?}"
        );
    }

    /// Issue #159 companion: a body within the cap must NOT be
    /// rejected — the middleware short-circuits ONLY when the
    /// Content-Length exceeds the cap, leaving normal traffic
    /// untouched. Without this guard, a regression that always-
    /// rejected (e.g. comparing the wrong field) would be invisible
    /// since most existing tests don't set Content-Length.
    #[tokio::test]
    async fn within_limit_body_is_not_rejected_by_middleware() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-ok",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let body = r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#;
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("content-length", body.len().to_string())
            .body(Body::from(body))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn upstream_429_passes_through_with_openai_envelope() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(429).set_body_string("rate limited"))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "upstream_error");
    }

    /// Issues #322 + #327: when an OpenAI upstream returns a coded
    /// 4xx with the standard `{error:{message,type,code,param}}`
    /// envelope, the gateway:
    /// - preserves `message`, `code`, and `param` verbatim so SDK
    ///   retry logic that branches on `error.code` keeps working;
    /// - normalises `error.type` to the DP-stable token
    ///   `"upstream_error"`, hiding the upstream's private taxonomy
    ///   from the customer (the upstream `type` here —
    ///   `"upstream_test_fixture"` — is mock-llm's internal label
    ///   and must not bleed through).
    #[tokio::test]
    async fn upstream_openai_4xx_forwards_code_and_param_but_normalises_type_per_issue_327() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(429).set_body_raw(
                br#"{"error":{"message":"upstream forced 429","type":"upstream_test_fixture","code":"forced_429","param":"model"}}"#.as_slice(),
                "application/json",
            ))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        let bytes = to_bytes(resp.into_body(), 2048).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["message"], "upstream forced 429");
        // Per #327: `error.type` is the DP-stable taxonomy, NOT the
        // upstream's `type`. The upstream's `upstream_test_fixture`
        // token must NOT leak to the customer envelope.
        assert_eq!(v["error"]["type"], "upstream_error");
        // Per #322: `error.code` and `error.param` ARE preserved so
        // SDK retry logic can branch on the granular code.
        assert_eq!(v["error"]["code"], "forced_429");
        assert_eq!(v["error"]["param"], "model");
    }

    /// Issue #322 fallback contract: when the upstream body is not a
    /// recognisable JSON envelope (HTML error page, garbled text), the
    /// gateway must NOT crash or surface raw bytes; it falls back to
    /// the generic `upstream_error` envelope with the truncated body
    /// as `message`. This pins the content-type guard.
    #[tokio::test]
    async fn upstream_4xx_non_json_body_falls_back_to_generic_envelope() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_raw(
                b"<html><body>403 Forbidden by WAF</body></html>".as_slice(),
                "text/html",
            ))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(resp.into_body(), 2048).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        // Generic envelope: type=upstream_error, message contains the
        // truncated raw body (no JSON parse attempted on text/html).
        assert_eq!(v["error"]["type"], "upstream_error");
        assert!(v["error"].get("code").is_none() || v["error"]["code"].is_null());
    }

    /// Issue #322 sanity check on the 5xx branch: upstream 5xx still
    /// collapses to 502 with the generic envelope, carrying the
    /// upstream's own `error.message`.
    #[tokio::test]
    async fn upstream_openai_5xx_with_json_envelope_collapses_and_keeps_the_message() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(503).set_body_raw(
                br#"{"error":{"message":"engine offline shard 47","type":"server_error","code":"engine_overloaded"}}"#.as_slice(),
                "application/json",
            ))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        let bytes = to_bytes(resp.into_body(), 2048).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "upstream_error");
        assert_eq!(v["error"]["message"], "engine offline shard 47");
        // Upstream `code` (engine_overloaded) must also not pass
        // through on 5xx.
        assert!(
            v["error"].get("code").is_none() || v["error"]["code"].is_null(),
            "upstream 5xx `error.code` must not pass through; got code={:?}",
            v["error"]["code"]
        );
    }

    /// Cross-provider contract: Anthropic upstream 5xx → client sees an
    /// OpenAI-shape envelope `{error:{type:"upstream_error",...}}` with
    /// status 502 (collapsed per `BridgeError::http_status`, see
    /// crates/aisix-gateway/src/bridge.rs).
    #[tokio::test]
    async fn upstream_anthropic_5xx_collapses_to_502_with_openai_envelope() {
        use aisix_provider_anthropic::AnthropicBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(503).set_body_string(
                r#"{"type":"error","error":{"type":"overloaded_error","message":"upstream busy"}}"#,
            ))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(matrix_anthropic_pk(&upstream.uri()));
        snap.models.insert(anthropic_model_entry("my-claude"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-claude"]));
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-claude",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1024).await.unwrap()).unwrap();
        // Anthropic-shape leaks must not bleed through to the client.
        assert_eq!(v["error"]["type"], "upstream_error");
        assert!(v["error"]["message"].is_string());
    }

    /// Cross-provider 4xx forwarding (issue #327): Anthropic upstream
    /// 400 reaches the OpenAI-client side with `error.type` normalised
    /// to the DP-stable `"upstream_error"` token — Anthropic's private
    /// taxonomy (`invalid_request_error`, `authentication_error`, etc.)
    /// must not bleed through.
    #[tokio::test]
    async fn upstream_anthropic_400_normalises_type_to_upstream_error() {
        use aisix_provider_anthropic::AnthropicBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_raw(
                br#"{"type":"error","error":{"type":"invalid_request_error","message":"bad input"}}"#.as_slice(),
                "application/json",
            ))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(matrix_anthropic_pk(&upstream.uri()));
        snap.models.insert(anthropic_model_entry("my-claude"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-claude"]));
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-claude",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1024).await.unwrap()).unwrap();
        assert_eq!(v["error"]["type"], "upstream_error");
        assert_eq!(v["error"]["message"], "bad input");
        // Anthropic `invalid_request_error` doesn't derive an OpenAI
        // string code — translation table emits `code: null`.
        assert!(v["error"].get("code").is_none() || v["error"]["code"].is_null());
    }

    /// Issue #322 + #327 cross-wire contract: Anthropic upstream
    /// `rate_limit_error` must derive OpenAI `error.code =
    /// rate_limit_exceeded` (so SDK retry logic that switches on
    /// `error.code` recognises the rate-limit failure regardless of
    /// upstream), while `error.type` stays as the DP-stable
    /// `"upstream_error"` (per #327, Anthropic's `rate_limit_error`
    /// token must not bleed through).
    #[tokio::test]
    async fn upstream_anthropic_rate_limit_derives_openai_rate_limit_exceeded_code() {
        use aisix_provider_anthropic::AnthropicBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(429).set_body_raw(
                br#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#.as_slice(),
                "application/json",
            ))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(matrix_anthropic_pk(&upstream.uri()));
        snap.models.insert(anthropic_model_entry("my-claude"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-claude"]));
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-claude",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1024).await.unwrap()).unwrap();
        // Per #327: `error.type` is the DP-stable token, never the
        // upstream's. Per #322: `error.code` is the derived OpenAI
        // string code so SDK retry logic fires correctly.
        assert_eq!(v["error"]["type"], "upstream_error");
        assert_eq!(v["error"]["code"], "rate_limit_exceeded");
        assert_eq!(v["error"]["message"], "slow down");
    }

    /// Garbage upstream body (200 + non-JSON) must surface as 502 with
    /// `error.type = "upstream_decode_error"` — distinct from the 4xx/5xx
    /// `upstream_error` token so dashboards can tell parsing failures
    /// apart from upstream errors.
    #[tokio::test]
    async fn upstream_unparseable_body_returns_502_decode_error_envelope() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string("{not valid json"))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1024).await.unwrap()).unwrap();
        assert_eq!(v["error"]["type"], "upstream_decode_error");
    }

    #[tokio::test]
    async fn provider_without_registered_bridge_returns_503() {
        // Snapshot has a Model targeting openai, but the Hub is empty.
        let hub = Arc::new(Hub::new());
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let app = build_router(build_state(snap, hub));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-gpt4","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn streaming_response_emits_sse_then_done_sentinel() {
        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .contains("text/event-stream"));

        // Drain the body, decode SSE events, assert we got at least one
        // delta chunk plus the terminating [DONE].
        let mut body_stream = resp.into_body().into_data_stream();
        let mut decoder = SseDecoder::new();
        let mut events = Vec::new();
        while let Some(chunk) = body_stream.next().await {
            let bytes = chunk.unwrap();
            events.extend(decoder.feed(bytes.as_ref()).unwrap());
        }
        assert!(events.contains(&SseEvent::Done), "missing [DONE] sentinel");
        let data_count = events
            .iter()
            .filter(|e| matches!(e, SseEvent::Data(_)))
            .count();
        assert!(
            data_count >= 2,
            "expected at least two chat chunks, got {data_count}"
        );
    }

    /// Issue #177: per docs/api-proxy.md §5, abnormal upstream
    /// stream termination must close the response WITHOUT `[DONE]`
    /// — SDK consumers that key off `[DONE]` for clean-completion
    /// signal need to detect truncation. The previous behavior
    /// emitted `[DONE]` after the SSE error event, masking
    /// truncated responses as complete.
    #[tokio::test]
    async fn streaming_response_omits_done_when_upstream_returns_invalid_json_mid_stream() {
        let upstream = MockServer::builder().start().await;
        // Upstream emits two valid SSE chunks then a malformed JSON
        // payload. The malformed payload triggers `serde_json::from_str`
        // to fail in the bridge's `build_chunk_stream`, surfacing as
        // `BridgeError::UpstreamDecode` to `build_sse_stream`, which
        // emits an SSE `event: error` frame. After that frame the
        // proxy MUST NOT emit `[DONE]`.
        let sse = "\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial \"},\"finish_reason\":null}]}\n\n\
data: <not valid json>\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Drain the wire bytes — at this layer we want byte-level
        // assertions, not just decoded SSE events, because the
        // contract being verified is "did `[DONE]` appear at all
        // on the wire".
        let mut body_stream = resp.into_body().into_data_stream();
        let mut wire = Vec::new();
        while let Some(chunk) = body_stream.next().await {
            wire.extend_from_slice(chunk.unwrap().as_ref());
        }
        let wire_str = String::from_utf8(wire).expect("SSE bytes are utf8");

        // Per docs §5: NO `[DONE]` after abnormal termination.
        assert!(
            !wire_str.contains("data: [DONE]"),
            "abnormal termination MUST close without [DONE]; got wire:\n{wire_str}"
        );
        // The error event MUST be emitted so SDK consumers see a
        // failure signal.
        assert!(
            wire_str.contains("event: error"),
            "abnormal termination MUST emit `event: error`; got wire:\n{wire_str}"
        );
        // The error payload MUST be valid OpenAI-envelope JSON
        // (the SDK does `JSON.parse(sse.data)` BEFORE checking
        // event type, so plain-string payloads yield a SyntaxError
        // instead of the typed APIError callers expect).
        let err_event_idx = wire_str.find("event: error\n").unwrap();
        let after_err = &wire_str[err_event_idx + "event: error\n".len()..];
        let data_line = after_err
            .lines()
            .find(|l| l.starts_with("data: "))
            .expect("error event followed by a data line");
        let json_payload = &data_line["data: ".len()..];
        let parsed: serde_json::Value = serde_json::from_str(json_payload)
            .expect("error frame data must be valid OpenAI-envelope JSON");
        assert!(
            parsed.get("error").is_some(),
            "error frame data must be `{{\"error\": {{...}}}}` shape; got {json_payload}"
        );
    }

    /// Issue #204: streaming responses MUST run output guardrails — pre-fix
    /// the streaming path skipped them, so a `kind: "keyword"` deny-list was
    /// bypassable by setting `stream: true`.
    ///
    /// Issue #466: output guardrails must also HOLD content back while
    /// streaming. `keyword` now inherits the default hold-back policy
    /// ([`StreamOutputPolicy::BufferFull`], fail-closed), so a blocked
    /// streaming response NEVER puts the forbidden content on the wire.
    /// This test pins:
    ///
    ///   - 200 OK + SSE wire shape (the request itself is well-formed)
    ///   - upstream IS hit (output guardrails run AFTER the upstream call)
    ///   - an SSE `event: error` frame with the OpenAI `content_filter` envelope
    ///   - NO terminal `[DONE]` (a guardrail block is an abnormal termination)
    ///   - the matched literal "secret-string" does NOT appear ANYWHERE on
    ///     the wire — the hold-back means the offending content is never
    ///     emitted (the #466 fix; previously the live-forwarded chunks
    ///     leaked it before the end-of-stream check).
    #[tokio::test]
    async fn streaming_output_guardrail_blocks_with_sse_error_event_and_no_done() {
        let upstream = MockServer::builder().start().await;
        // Upstream emits 3 SSE chunks: role, then content containing
        // the forbidden literal, then the terminal stop. The full
        // assistant content the guardrail evaluates is "leak: secret-string"
        // which the keyword guardrail at "secret-string" must block.
        let sse = "\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"leak: secret-string\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        seed_guardrail(
            &state.snapshot,
            "g-stream-output",
            r#"{"name":"stream-output-guard","kind":"keyword","hook_point":"output","patterns":[{"kind":"literal","value":"secret-string"}]}"#,
        );
        let app = build_router(state);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let mut body_stream = resp.into_body().into_data_stream();
        let mut wire = Vec::new();
        while let Some(chunk) = body_stream.next().await {
            wire.extend_from_slice(chunk.unwrap().as_ref());
        }
        let wire_str = String::from_utf8(wire).expect("SSE bytes are utf8");

        // #466: the default hold-back policy means the forbidden content is
        // never forwarded — the matched literal appears NOWHERE on the wire
        // (pre-fix the live-forwarded chunks leaked it before the check).
        assert!(
            !wire_str.contains("secret-string"),
            "hold-back guardrail leaked the matched content onto the wire; got:\n{wire_str}"
        );

        // Per docs §5 abnormal-termination contract (the guardrail
        // block is the streaming-equivalent of an abnormal close):
        // NO `[DONE]` after the error event. SDK consumers that key
        // off `[DONE]` need to detect the truncation.
        assert!(
            !wire_str.contains("data: [DONE]"),
            "blocked stream MUST close without [DONE]; got wire:\n{wire_str}"
        );
        // SSE `event: error` frame MUST appear so SDK consumers see
        // a failure signal.
        assert!(
            wire_str.contains("event: error"),
            "blocked stream MUST emit `event: error`; got wire:\n{wire_str}"
        );
        // The error frame's data MUST be valid OpenAI-envelope JSON
        // with `error.type: "content_filter"` (parallel to #153's
        // non-streaming contract).
        let err_event_idx = wire_str.find("event: error\n").unwrap();
        let after_err = &wire_str[err_event_idx + "event: error\n".len()..];
        let data_line = after_err
            .lines()
            .find(|l| l.starts_with("data: "))
            .expect("error event followed by a data line");
        let json_payload = &data_line["data: ".len()..];
        let parsed: serde_json::Value = serde_json::from_str(json_payload)
            .expect("error frame data must be valid OpenAI-envelope JSON");
        assert_eq!(
            parsed["error"]["type"], "content_filter",
            "error.type must mark the guardrail block; got {json_payload}"
        );
        // Per #153: the matched literal MUST NOT appear inside the
        // error frame envelope (the *error*, not the pre-emitted
        // chunks — those carry the partial content that buffer-
        // then-check accepts as a known trade-off).
        let error_message = parsed["error"]["message"].as_str().unwrap();
        assert!(
            !error_message.contains("secret-string"),
            "guardrail leaked the matched literal in the error envelope; got {error_message:?}"
        );
        assert_eq!(
            error_message, "response blocked by content policy (guardrail 'stream-output-guard')",
            "wire-level message stays redacted per #153 but names the guardrail per #519 B.4b"
        );
    }

    /// #448 parity (streaming): the chat streaming output guardrail buffered
    /// only `delta.content`, so a blocked literal in a tool-call's `arguments`
    /// leaked (chat non-streaming + /v1/messages streaming already scan tool
    /// calls). With the fix, tool-call name + arguments are scanned at
    /// end-of-stream; a blocked literal blocks the stream (error frame) and is
    /// held back (never on the wire) under the default BufferFull policy.
    #[tokio::test]
    async fn streaming_output_guardrail_blocks_tool_call_arguments() {
        let upstream = MockServer::builder().start().await;
        let c1 = serde_json::json!({"id":"up-1","model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]});
        // Tool-call delta carrying the forbidden literal in `arguments` — the
        // pre-fix path never scanned this.
        let c2 = serde_json::json!({"id":"up-1","model":"gpt-4o","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"secret-string\"}"}}]},"finish_reason":null}]});
        let c3 = serde_json::json!({"id":"up-1","model":"gpt-4o","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]});
        let sse = format!("data: {c1}\n\ndata: {c2}\n\ndata: {c3}\n\ndata: [DONE]\n\n");
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        seed_guardrail(
            &state.snapshot,
            "g-stream-tc",
            r#"{"name":"stream-tc-guard","kind":"keyword","hook_point":"output","patterns":[{"kind":"literal","value":"secret-string"}]}"#,
        );
        let app = build_router(state);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let mut body_stream = resp.into_body().into_data_stream();
        let mut wire = Vec::new();
        while let Some(chunk) = body_stream.next().await {
            wire.extend_from_slice(chunk.unwrap().as_ref());
        }
        let wire_str = String::from_utf8(wire).expect("SSE bytes are utf8");

        assert!(
            !wire_str.contains("secret-string"),
            "tool-call arguments leaked despite output block; got:\n{wire_str}"
        );
        assert!(
            wire_str.contains("event: error"),
            "blocked stream must emit `event: error`; got:\n{wire_str}"
        );
        let idx = wire_str
            .find("event: error\n")
            .expect("error event present");
        let data_line = wire_str[idx..]
            .lines()
            .find(|l| l.starts_with("data: "))
            .expect("error event followed by a data line");
        let parsed: serde_json::Value =
            serde_json::from_str(&data_line["data: ".len()..]).expect("valid error envelope");
        assert_eq!(parsed["error"]["type"], "content_filter");
    }

    /// P2 (#379): like the keyword guardrail above (which now holds back by
    /// default, #466), `azure_content_safety_text_moderation` keeps offending
    /// content off the wire — here via the configurable `Window` policy
    /// rather than the default `BufferFull`. A blocked streaming response
    /// NEVER puts the offending content on the wire.
    #[tokio::test]
    async fn streaming_text_moderation_blocks_and_holds_content_back_no_leak() {
        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"this is harmful text\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        // Azure Content Safety mock returns high severity → block.
        let acs = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/contentsafety/text:analyze"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "categoriesAnalysis": [{"category": "Hate", "severity": 6}],
                "blocklistsMatch": []
            })))
            .mount(&acs)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        seed_guardrail(
            &state.snapshot,
            "g-textmod-output",
            &format!(
                r#"{{"name":"textmod","kind":"azure_content_safety_text_moderation","hook_point":"output","endpoint":"{}","api_key":"k"}}"#,
                acs.uri()
            ),
        );
        let app = build_router(state);

        let body = serde_json::json!({"model":"my-gpt4","messages":[{"role":"user","content":"hi"}],"stream":true});
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let mut body_stream = resp.into_body().into_data_stream();
        let mut wire = Vec::new();
        while let Some(chunk) = body_stream.next().await {
            wire.extend_from_slice(chunk.unwrap().as_ref());
        }
        let wire_str = String::from_utf8(wire).expect("SSE bytes are utf8");

        // The hold-back guarantee: the harmful content NEVER reached the
        // wire (held in `pending`, dropped on block).
        assert!(
            !wire_str.contains("harmful text"),
            "hold-back must keep blocked content off the wire; got:\n{wire_str}"
        );
        assert!(
            wire_str.contains("event: error"),
            "blocked stream must emit `event: error`; got:\n{wire_str}"
        );
        assert!(
            !wire_str.contains("data: [DONE]"),
            "blocked stream must omit [DONE]; got:\n{wire_str}"
        );
        let idx = wire_str.find("event: error\n").unwrap();
        let data_line = wire_str[idx..]
            .lines()
            .find(|l| l.starts_with("data: "))
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&data_line["data: ".len()..]).unwrap();
        assert_eq!(parsed["error"]["type"], "content_filter");
    }

    /// Clean content is held back, scanned, then released in full + [DONE].
    #[tokio::test]
    async fn streaming_text_moderation_releases_clean_content() {
        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"perfectly fine answer\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;
        let acs = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/contentsafety/text:analyze"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "categoriesAnalysis": [{"category": "Hate", "severity": 0}],
                "blocklistsMatch": []
            })))
            .mount(&acs)
            .await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        seed_guardrail(
            &state.snapshot,
            "g-textmod-clean",
            &format!(
                r#"{{"name":"textmod","kind":"azure_content_safety_text_moderation","hook_point":"output","endpoint":"{}","api_key":"k"}}"#,
                acs.uri()
            ),
        );
        let app = build_router(state);
        let body = serde_json::json!({"model":"my-gpt4","messages":[{"role":"user","content":"hi"}],"stream":true});
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let mut body_stream = resp.into_body().into_data_stream();
        let mut wire = Vec::new();
        while let Some(c) = body_stream.next().await {
            wire.extend_from_slice(c.unwrap().as_ref());
        }
        let wire_str = String::from_utf8(wire).expect("utf8");
        assert!(
            wire_str.contains("perfectly fine answer"),
            "clean content must be released after the scan; got:\n{wire_str}"
        );
        assert!(
            wire_str.contains("data: [DONE]"),
            "clean stream must end with [DONE]; got:\n{wire_str}"
        );
        assert!(
            !wire_str.contains("event: error"),
            "clean stream must not emit an error frame; got:\n{wire_str}"
        );
    }

    /// Drive a streaming chat through a seeded text-moderation guardrail
    /// and return the raw SSE wire bytes. `guardrail_cfg` is the full
    /// guardrail JSON (with the ACS mock endpoint already substituted).
    async fn run_textmod_stream(guardrail_cfg: &str, upstream_sse: &str) -> String {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(upstream_sse.to_owned()),
            )
            .mount(&upstream)
            .await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        seed_guardrail(&state.snapshot, "g-tm", guardrail_cfg);
        let app = build_router(state);
        let body = serde_json::json!({"model":"my-gpt4","messages":[{"role":"user","content":"hi"}],"stream":true});
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let mut body_stream = resp.into_body().into_data_stream();
        let mut wire = Vec::new();
        while let Some(c) = body_stream.next().await {
            wire.extend_from_slice(c.unwrap().as_ref());
        }
        String::from_utf8(wire).expect("utf8")
    }

    async fn acs_mock(severity: u8) -> MockServer {
        let acs = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/contentsafety/text:analyze"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "categoriesAnalysis": [{"category": "Hate", "severity": severity}],
                "blocklistsMatch": []
            })))
            .mount(&acs)
            .await;
        acs
    }

    fn two_content_chunks(a: &str, b: &str) -> String {
        format!(
            "data: {{\"id\":\"u\",\"model\":\"gpt-4o\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{a}\"}},\"finish_reason\":null}}]}}\n\n\
data: {{\"id\":\"u\",\"model\":\"gpt-4o\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{b}\"}},\"finish_reason\":null}}]}}\n\n\
data: {{\"id\":\"u\",\"model\":\"gpt-4o\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n\
data: [DONE]\n\n"
        )
    }

    /// H1: Window mode blocks MID-STREAM (small window so the first window
    /// trips before end-of-stream) and leaks nothing.
    #[tokio::test]
    async fn streaming_text_moderation_window_blocks_mid_stream() {
        let acs = acs_mock(6).await;
        let cfg = format!(
            r#"{{"name":"tm","kind":"azure_content_safety_text_moderation","hook_point":"output","endpoint":"{}","api_key":"k","stream_processing_mode":"window","window_size":5,"window_overlap_size":1}}"#,
            acs.uri()
        );
        let wire = run_textmod_stream(&cfg, &two_content_chunks("hello ", "world!")).await;
        assert!(
            !wire.contains("hello"),
            "mid-stream block must not leak window content; got:\n{wire}"
        );
        assert!(
            !wire.contains("world"),
            "mid-stream block must not leak later content; got:\n{wire}"
        );
        assert!(
            wire.contains("event: error"),
            "expected content_filter frame; got:\n{wire}"
        );
        assert!(
            !wire.contains("data: [DONE]"),
            "blocked stream omits [DONE]; got:\n{wire}"
        );
    }

    /// H1: Window mode releases multiple clean windows (exercises the
    /// mid-stream flush + overlap retention), ending with [DONE].
    #[tokio::test]
    async fn streaming_text_moderation_window_releases_clean_multiwindow() {
        let acs = acs_mock(0).await;
        let cfg = format!(
            r#"{{"name":"tm","kind":"azure_content_safety_text_moderation","hook_point":"output","endpoint":"{}","api_key":"k","stream_processing_mode":"window","window_size":5,"window_overlap_size":2}}"#,
            acs.uri()
        );
        let wire = run_textmod_stream(&cfg, &two_content_chunks("hello ", "world!")).await;
        assert!(
            wire.contains("hello"),
            "clean windows must be released; got:\n{wire}"
        );
        assert!(
            wire.contains("world"),
            "all clean content must be released; got:\n{wire}"
        );
        assert!(
            wire.contains("data: [DONE]"),
            "clean stream ends with [DONE]; got:\n{wire}"
        );
        assert!(
            !wire.contains("event: error"),
            "clean stream emits no error; got:\n{wire}"
        );
    }

    /// H1: BufferFull cap exceeded with fail_closed → block, no leak.
    #[tokio::test]
    async fn streaming_text_moderation_buffer_full_cap_fail_closed_blocks() {
        let acs = acs_mock(0).await; // severity irrelevant — the cap trips first
        let cfg = format!(
            r#"{{"name":"tm","kind":"azure_content_safety_text_moderation","hook_point":"output","endpoint":"{}","api_key":"k","stream_processing_mode":"buffer_full","max_buffer_bytes":4,"on_buffer_exceeded":"fail_closed"}}"#,
            acs.uri()
        );
        let wire = run_textmod_stream(&cfg, &two_content_chunks("abcd", "efghij")).await;
        assert!(
            !wire.contains("abcd"),
            "fail-closed cap must not leak buffered content; got:\n{wire}"
        );
        assert!(
            wire.contains("event: error"),
            "cap fail-closed must emit content_filter; got:\n{wire}"
        );
        assert!(
            !wire.contains("data: [DONE]"),
            "cap-blocked stream omits [DONE]; got:\n{wire}"
        );
    }

    /// H1: BufferFull cap exceeded with fail_open → release held + forward
    /// the rest live, ending with [DONE].
    #[tokio::test]
    async fn streaming_text_moderation_buffer_full_cap_fail_open_releases() {
        let acs = acs_mock(0).await;
        let cfg = format!(
            r#"{{"name":"tm","kind":"azure_content_safety_text_moderation","hook_point":"output","endpoint":"{}","api_key":"k","stream_processing_mode":"buffer_full","max_buffer_bytes":4,"on_buffer_exceeded":"fail_open"}}"#,
            acs.uri()
        );
        let wire = run_textmod_stream(&cfg, &two_content_chunks("abcd", "efghij")).await;
        assert!(
            wire.contains("abcd"),
            "fail-open cap must release held content; got:\n{wire}"
        );
        assert!(
            wire.contains("data: [DONE]"),
            "fail-open released stream ends with [DONE]; got:\n{wire}"
        );
        assert!(
            !wire.contains("event: error"),
            "fail-open release emits no error; got:\n{wire}"
        );
    }

    /// The `data:` payload of the refusal frame on a streamed chat wire.
    fn refusal_frame(wire: &str) -> serde_json::Value {
        let frame = wire
            .split("\n\n")
            .find_map(|f| f.strip_prefix("event: error\ndata: "))
            .unwrap_or_else(|| panic!("no refusal frame on the wire: {wire}"));
        serde_json::from_str(frame).unwrap()
    }

    /// The streamed refusal carries the same `error.code` the buffered 422
    /// body carries for it: `guardrail_unavailable` whenever the guardrail
    /// could not evaluate the response — a held stream outgrowing its cap, a
    /// screening service down in window or whole-response mode — and no
    /// code for a policy block.
    #[tokio::test]
    async fn streamed_guardrail_refusals_carry_the_buffered_error_code() {
        let acs_down = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/contentsafety/text:analyze"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&acs_down)
            .await;
        let acs_hit = acs_mock(6).await;
        let row = |endpoint: &str, mode: &str| {
            format!(
                r#"{{"name":"tm","kind":"azure_content_safety_text_moderation","hook_point":"output","endpoint":"{endpoint}","api_key":"k","stream_processing_mode":"{mode}","window_size":5,"window_overlap_size":1}}"#
            )
        };
        let cap = format!(
            r#"{{"name":"tm","kind":"azure_content_safety_text_moderation","hook_point":"output","endpoint":"{}","api_key":"k","stream_processing_mode":"buffer_full","max_buffer_bytes":4,"on_buffer_exceeded":"fail_closed"}}"#,
            acs_hit.uri()
        );
        let chunks = two_content_chunks("hello ", "world!");
        for (cfg, code) in [
            (cap, Some("guardrail_unavailable")),
            (
                row(&acs_down.uri(), "window"),
                Some("guardrail_unavailable"),
            ),
            (
                row(&acs_down.uri(), "buffer_full"),
                Some("guardrail_unavailable"),
            ),
            (row(&acs_hit.uri(), "window"), None),
            (row(&acs_hit.uri(), "buffer_full"), None),
        ] {
            let v = refusal_frame(&run_textmod_stream(&cfg, &chunks).await);
            assert_eq!(v["error"]["type"], "content_filter", "{cfg}: {v}");
            assert_eq!(v["error"]["code"].as_str(), code, "{cfg}: {v}");
        }
    }

    // ---- regression coverage for issue #107 -------------------------
    // Pre-fix only /v1/chat/completions enforced rate-limit / budget;
    // every other LLM endpoint silently bypassed both. The test below
    // pins /v1/embeddings — representative of the class — to ensure
    // the gate fires after this PR. Adding the same coverage to every
    // endpoint would multiply the test surface without buying signal,
    // since the gate is centralised in `crate::quota::enforce`. If
    // any individual handler ever stops calling it, that handler's
    // own tests would still catch the breakage on the budget path
    // (BudgetExceeded surfaces as a 4xx the existing tests assert on).

    #[tokio::test]
    async fn rate_limit_rpm_applies_to_embeddings_endpoint_issue_107() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "list",
                "model": "text-embedding-3-small",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "usage": {"prompt_tokens": 5, "total_tokens": 5}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot_with_limits(
            "my-gpt4",
            &["my-gpt4"],
            &upstream.uri(),
            serde_json::json!({"rpm": 1}),
        );
        let state = build_state(snap, hub);
        let body = serde_json::json!({"model": "my-gpt4", "input": "hello"});
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/embeddings")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        // First request consumes the only RPM slot.
        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Pre-fix: this would also return 200 (the gate didn't run on
        // /v1/embeddings). Post-fix: 429 because the rpm=1 cap is now
        // enforced uniformly via crate::quota::enforce.
        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(
            resp.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "/v1/embeddings must enforce rate limits (issue #107); pre-fix it bypassed",
        );
        let body_bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(v["error"]["type"], "rate_limit_exceeded");
    }

    // ---- regression coverage for api7/AISIX-Cloud#1116 --------------
    // Pre-fix the passthrough tunnel passed `None` to quota::enforce, so
    // a Model's inline rate_limit (and model-scope policies) never
    // applied to passthrough traffic — for provider endpoints with no
    // typed surface (e.g. video generation) the model limit was
    // unenforceable everywhere. Post-fix the top-level `model` field of
    // a JSON passthrough body is matched against the addressed
    // provider's configured Models and its limits reserved like the
    // typed endpoints.

    fn model_entry_with_rate_limit(
        name: &str,
        rate_limit: serde_json::Value,
    ) -> ResourceEntry<Model> {
        model_entry_named(name, "gpt-4o", rate_limit)
    }

    fn model_entry_named(
        display_name: &str,
        model_name: &str,
        rate_limit: serde_json::Value,
    ) -> ResourceEntry<Model> {
        let cfg = format!(
            r#"{{
                "display_name": "{display_name}",
                "provider": "openai",
                "model_name": "{model_name}",
                "provider_key_id": "{PK_ID}",
                "rate_limit": {rate_limit}
            }}"#
        );
        let model: Model = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new("model-id-1", model, 1)
    }

    /// A request that failed OPEN and then died before any attempt still
    /// has to report the bypass.
    ///
    /// This is `chat.rs`'s `routing.attempts.is_empty()` terminal arm, and
    /// it is not reachable from the router-derived census in
    /// `guardrail_coverage`: that fixture's upstream refuses the
    /// connection, so an attempt is always recorded and the failed-attempt
    /// emitter runs instead. The arm is live in production — a quota
    /// refusal, a budget refusal, or a pre-dispatch resolution failure all
    /// land here — and the guardrail chain has already run and already
    /// failed open by then.
    ///
    /// Driven with `rpm: 1`: the first request goes upstream unscreened,
    /// the second is refused before dispatch. Both events must name the
    /// bypass; the refusal is not what stopped the FIRST one from leaving.
    #[tokio::test]
    async fn a_pre_dispatch_failure_after_a_fail_open_still_reports_the_bypass() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-1",
                "object": "chat.completion",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry_with_rate_limit(
            "rl-open",
            serde_json::json!({"rpm": 1}),
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["rl-open"]));
        // Faults instead of deciding. Input hook only: `custom` reads its
        // output policy from `output_fail_open`, which fails CLOSED by
        // default, and a refused response would not be a bypass.
        let row: aisix_core::Guardrail = serde_json::from_value(serde_json::json!({
            "name": "rl-fail-open",
            "enabled": true,
            "kind": "custom",
            "hook_point": "input",
            "fail_open": true,
            "script": "export function checkInput() { throw new Error('x'); }",
            "timeout_ms": 5000,
        }))
        .unwrap();
        seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-rl-open", row, 1));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));

        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"rl-open","messages":[{"role":"user","content":"go"}]}"#,
                ))
                .unwrap()
        };

        let first = run(build_router(state.clone()), make_req()).await;
        assert_eq!(
            first.status(),
            StatusCode::OK,
            "premise: a fail-open row must not refuse",
        );
        let second = run(build_router(state.clone()), make_req()).await;
        assert_eq!(
            second.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "premise: the second request must die BEFORE any attempt",
        );

        let mut events = Vec::new();
        while let Ok(Some(event)) =
            tokio::time::timeout(std::time::Duration::from_millis(300), rx.recv()).await
        {
            events.push(event);
        }
        assert_eq!(events.len(), 2, "{events:?}");
        for event in &events {
            assert_eq!(
                event.guardrail_bypassed_reason, "custom_script_error",
                "{event:?}",
            );
        }
        // The one that pins the arm: the refused request recorded no
        // attempt, so its event came from the pre-dispatch emitter.
        let refused = events
            .iter()
            .find(|e| e.status_code == 429)
            .expect("the refusal must emit its own event");
        assert_eq!(refused.attempt_kind, "initial", "{refused:?}");
    }

    #[tokio::test]
    async fn passthrough_enforces_model_rate_limit_from_body_model_field() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path(
                "/api/v1/services/aigc/video-generation/video-synthesis",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "output": {"task_id": "t-1", "task_status": "PENDING"}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        snap.passthrough_routes
            .insert(passthrough_route_entry(&upstream.uri()));
        snap.models.insert(model_entry_with_rate_limit(
            "my-video-model",
            serde_json::json!({"rpm": 1}),
        ));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-video-model"]));
        let state = build_state(snap, hub);

        let body = serde_json::json!({
            "model": "my-video-model",
            "input": {"prompt": "a cardboard city at night"},
            "parameters": {"resolution": "720P"}
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/passthrough/openai/api/v1/services/aigc/video-generation/video-synthesis")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        // First request consumes the model's only RPM slot.
        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Pre-fix: 200 again (model layer skipped on passthrough).
        // Post-fix: 429 — the body's `model` resolved the configured
        // Model and its rpm=1 cap now gates the tunnel.
        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(
            resp.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "passthrough must enforce the body model's rate limit (api7/AISIX-Cloud#1116)",
        );
        let body_bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(v["error"]["type"], "rate_limit_exceeded");
    }

    #[tokio::test]
    async fn passthrough_unregistered_or_absent_body_model_keeps_key_layer_only() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/anything"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        // Model has rpm=1, but requests below never name it — its bucket
        // must stay untouched. The API key carries rpm=2 to pin that the
        // key layer still gates the tunnel (and 429s on the 3rd call).
        let snap = new_snap(&upstream.uri());
        snap.passthrough_routes
            .insert(passthrough_route_entry(&upstream.uri()));
        snap.models.insert(model_entry_with_rate_limit(
            "my-video-model",
            serde_json::json!({"rpm": 1}),
        ));
        snap.apikeys.insert(apikey_entry_with_limits(
            "sk-caller",
            &["my-video-model"],
            Some(serde_json::json!({"rpm": 2})),
        ));
        let state = build_state(snap, hub);

        let make_req = |body: &'static str| {
            Request::builder()
                .method("POST")
                .uri("/passthrough/openai/anything")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap()
        };

        // Unregistered model name → no model-layer reservation, passes.
        let resp = run(
            build_router(state.clone()),
            make_req(r#"{"model":"not-a-configured-model","input":"x"}"#),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Non-JSON body → tolerated, no model-layer reservation.
        let resp = run(build_router(state.clone()), make_req("plain text body")).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Third call trips the KEY-level rpm=2 — the request-level
        // layers keep gating the tunnel exactly as before the fix.
        let resp = run(
            build_router(state.clone()),
            make_req(r#"{"model":"not-a-configured-model","input":"x"}"#),
        )
        .await;
        assert_eq!(
            resp.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "key-level rate limit must keep applying to passthrough",
        );
    }

    /// A `model`-scope RateLimitPolicy row (no inline rate_limit on the
    /// Model) must gate the tunnel too — the policy path matches by the
    /// resolved entry id, which is only exercised when the body model
    /// lookup propagates it.
    #[tokio::test]
    async fn passthrough_enforces_model_scope_policy_from_body_model_field() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/anything"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        snap.passthrough_routes
            .insert(passthrough_route_entry(&upstream.uri()));
        snap.models.insert(model_entry("my-video-model"));
        snap.rate_limit_policies.insert(ResourceEntry::new(
            "pol-1",
            serde_json::from_value(serde_json::json!({
                "name": "video-cap",
                "scope": "model",
                "scope_ref": "model-id-1",
                "window": "minute",
                "max_requests": 1
            }))
            .unwrap(),
            1,
        ));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-video-model"]));
        let state = build_state(snap, hub);

        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/passthrough/openai/anything")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"model":"my-video-model","input":"x"}"#))
                .unwrap()
        };

        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(
            resp.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "model-scope policy must gate passthrough via the body model",
        );
    }

    /// A schedule window that always matches "now" (every weekday, all
    /// day) so suspension is deterministic under the system clock.
    fn always_on_schedule() -> serde_json::Value {
        serde_json::json!([{
            "timezone": "UTC",
            "days_of_week": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
            "start_time": "00:00",
            "end_time": "24:00"
        }])
    }

    /// A schedule window that can never match (a fixed past date).
    fn never_on_schedule() -> serde_json::Value {
        serde_json::json!([{
            "timezone": "UTC",
            "dates": ["2000-01-01"],
            "start_time": "00:00",
            "end_time": "24:00"
        }])
    }

    /// While inside a scheduled suspension window the policy reserves
    /// nothing; once the schedule no longer matches, enforcement resumes
    /// on the unchanged bucket (AISIX-Cloud#1104).
    #[tokio::test]
    async fn scheduled_suspension_pauses_policy_until_window_closes() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/anything"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        snap.passthrough_routes
            .insert(passthrough_route_entry(&upstream.uri()));
        snap.models.insert(model_entry("my-video-model"));
        let policy_json = |schedules: serde_json::Value| {
            serde_json::json!({
                "name": "video-cap",
                "scope": "model",
                "scope_ref": "model-id-1",
                "window": "minute",
                "max_requests": 1,
                "schedules": schedules
            })
        };
        snap.rate_limit_policies.insert(ResourceEntry::new(
            "pol-1",
            serde_json::from_value(policy_json(always_on_schedule())).unwrap(),
            1,
        ));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-video-model"]));
        let state = build_state(snap, hub);

        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/passthrough/openai/anything")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"model":"my-video-model","input":"x"}"#))
                .unwrap()
        };

        // Suspended: max_requests=1 would reject the second call — both pass.
        for _ in 0..2 {
            let resp = run(build_router(state.clone()), make_req()).await;
            assert_eq!(
                resp.status(),
                StatusCode::OK,
                "suspended policy must not gate requests",
            );
        }

        // Swap in a schedule that no longer matches (as the loader does
        // when the window closes relative to a fresh evaluation).
        state
            .snapshot
            .load()
            .rate_limit_policies
            .insert(ResourceEntry::new(
                "pol-1",
                serde_json::from_value(policy_json(never_on_schedule())).unwrap(),
                2,
            ));

        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(
            resp.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "policy must enforce again outside its suspension windows",
        );
    }

    /// The routing/ensemble per-target path (`reserve_model_only`)
    /// iterates the policy table independently of `reserve_layers`, so
    /// it must honor scheduled suspensions too (AISIX-Cloud#1104).
    #[tokio::test]
    async fn reserve_model_only_honors_scheduled_suspension() {
        let hub = Arc::new(Hub::new());
        let snap = new_snap("http://127.0.0.1:1");
        let model = model_entry("mg-member");
        let target = model.value.clone();
        snap.models.insert(model);
        let policy_json = |schedules: serde_json::Value| {
            serde_json::json!({
                "name": "member-cap",
                "scope": "model",
                "scope_ref": "model-id-1",
                "window": "minute",
                "max_requests": 1,
                "schedules": schedules
            })
        };
        snap.rate_limit_policies.insert(ResourceEntry::new(
            "pol-1",
            serde_json::from_value(policy_json(always_on_schedule())).unwrap(),
            1,
        ));
        let state = build_state(snap, hub);
        let auth = AuthenticatedKey {
            anonymous: false,
            entry: Arc::new(ResourceEntry::new(
                "key-entry-1",
                serde_json::from_value::<aisix_core::ApiKey>(serde_json::json!({
                    "key_hash": "h",
                    "allowed_models": [],
                }))
                .unwrap(),
                1,
            )),
            jwt: None,
            owner: Default::default(),
            tags: Default::default(),
        };

        let target = ResourceEntry::new("model-id-1", target, 1);

        // Suspended: max_requests=1 would deny the second reservation
        // (pre_commit counts stick even when the reservation drops
        // uncommitted) — both succeed because nothing is reserved.
        let model_rl = quota::ModelRateLimit::from_model("mg-member", &target.id, &target.value);
        for _ in 0..2 {
            let r = quota::reserve_ensemble(
                &state,
                &state.snapshot.load(),
                &auth,
                &model_rl,
                None,
                None,
                quota::EnsembleQuota::Subcall,
            )
            .await;
            assert!(r.is_ok(), "suspended policy must reserve nothing");
        }

        state
            .snapshot
            .load()
            .rate_limit_policies
            .insert(ResourceEntry::new(
                "pol-1",
                serde_json::from_value(policy_json(never_on_schedule())).unwrap(),
                2,
            ));

        assert!(quota::reserve_ensemble(
            &state,
            &state.snapshot.load(),
            &auth,
            &model_rl,
            None,
            None,
            quota::EnsembleQuota::Subcall,
        )
        .await
        .is_ok());
        assert!(
            quota::reserve_ensemble(
                &state,
                &state.snapshot.load(),
                &auth,
                &model_rl,
                None,
                None,
                quota::EnsembleQuota::Subcall,
            )
            .await
            .is_err(),
            "policy outside its windows must throttle the second reservation",
        );
    }

    /// The tunnel forwards bodies verbatim, so callers typically name the
    /// provider-native id (`model_name`), not the gateway alias
    /// (`display_name`). The limit must bind either way, and the bucket is
    /// keyed by the alias so tunnel and typed traffic share one budget.
    #[tokio::test]
    async fn passthrough_matches_provider_native_model_name_for_rate_limit() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/anything"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        snap.passthrough_routes
            .insert(passthrough_route_entry(&upstream.uri()));
        snap.models.insert(model_entry_named(
            "ali-video-alias",
            "happyhorse-1.1-t2v",
            serde_json::json!({"rpm": 1}),
        ));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["ali-video-alias"]));
        let state = build_state(snap, hub);

        // Caller names the upstream id, not the alias — the alias's cap
        // must still bind.
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/passthrough/openai/anything")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"model":"happyhorse-1.1-t2v","input":"x"}"#))
                .unwrap()
        };

        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(
            resp.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "provider-native model_name must resolve the Model's rate limit",
        );
    }

    /// A same-named Model registered under a DIFFERENT provider must not
    /// be charged for this tunnel's traffic: the body name only matches
    /// within the addressed provider.
    #[tokio::test]
    async fn passthrough_same_named_model_of_other_provider_is_not_limited() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/anything"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        snap.passthrough_routes
            .insert(passthrough_route_entry(&upstream.uri()));
        // Credential-lending model for the addressed provider — unlimited.
        snap.models.insert(model_entry("openai-lender"));
        // Same body-name model under another provider, rpm=1. Its bucket
        // must stay untouched by /passthrough/openai traffic.
        let cross: Model = serde_json::from_str(&format!(
            r#"{{
                "display_name": "cross-model",
                "provider": "anthropic",
                "model_name": "cross-model",
                "provider_key_id": "{PK_ID}",
                "rate_limit": {{"rpm": 1}}
            }}"#
        ))
        .unwrap();
        snap.models
            .insert(ResourceEntry::new("model-id-cross", cross, 1));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["openai-lender", "cross-model"]));
        let state = build_state(snap, hub);

        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/passthrough/openai/anything")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"model":"cross-model","input":"x"}"#))
                .unwrap()
        };

        // Both calls pass: the anthropic model's rpm=1 bucket is never
        // drawn from by the openai tunnel.
        for _ in 0..2 {
            let resp = run(build_router(state.clone()), make_req()).await;
            assert_eq!(
                resp.status(),
                StatusCode::OK,
                "cross-provider same-named model must not gate this tunnel",
            );
        }
    }

    /// Regression for issue #108: streaming chat used to commit
    /// `0` tokens up front and never look at the upstream's terminal
    /// usage frame. TPM caps were silently bypassed for all streaming
    /// traffic. The fix: build_sse_stream now passes the largest
    /// `total_tokens` seen on any chunk to a callback that calls
    /// `Limiter::add_tokens_post_stream`, after the SSE stream
    /// completes. This test exercises that path end-to-end:
    ///
    /// 1. Issue one streaming request whose terminal SSE chunk
    ///    carries `usage.total_tokens = 1500`. Pre-fix this would
    ///    leave TPM at 0; post-fix TPM should be 1500.
    /// 2. Issue a second streaming request with the same key.
    ///    With TPM cap at 1000, this must 429 (not 200) — the
    ///    pre-emptive `tpm.is_exceeded` check on pre_commit catches
    ///    the over-shoot left by the previous request.
    #[tokio::test]
    async fn streaming_chat_tpm_cap_enforced_after_post_stream_commit_issue_108() {
        let upstream = MockServer::builder().start().await;
        // Final SSE chunk carries usage attached to the stop chunk —
        // some OpenAI-compatible servers do this instead of OpenAI's
        // separate usage-only terminal frame. The bridge parses
        // `usage` off any chunk that has one, so both shapes commit
        // tokens (the separate-frame shape is covered by the #790
        // tests below).
        let sse = "\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":500,\"completion_tokens\":1000,\"total_tokens\":1500}}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot_with_limits(
            "my-gpt4",
            &["my-gpt4"],
            &upstream.uri(),
            serde_json::json!({"tpm": 1000}),
        );
        let state = build_state(snap, hub);
        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        // First streaming request succeeds. Drive the body to
        // completion so build_sse_stream's on_complete fires.
        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let mut body_stream = resp.into_body().into_data_stream();
        while let Some(chunk) = body_stream.next().await {
            let _ = chunk.unwrap();
        }

        // Second request must 429 — TPM is now over-shot at 1500/1000.
        // Pre-fix TPM stayed at 0 and this would have been a 200.
        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(
            resp.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "streaming chat must commit upstream tokens to TPM (issue #108); \
             pre-fix this returned 200 and the cap was bypassed",
        );
        let body_bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(v["error"]["type"], "rate_limit_exceeded");
    }

    /// #790 (AISIX-Cloud): every OpenAI-protocol streaming leg now asks
    /// the upstream for the terminal usage frame by injecting
    /// `stream_options: {"include_usage": true}` when the client didn't
    /// set stream_options itself. Token telemetry used to record 0 for
    /// every streaming request whose client didn't ask. Three contracts,
    /// one mock (OpenAI's real include_usage shape — stop chunk without
    /// usage, then a usage-only frame with empty `choices`):
    ///  1. the outbound upstream body carries the injected stream_options;
    ///  2. the usage frame feeds the UsageEvent (500/1000, not 0/0);
    ///  3. the usage-only frame is stripped from the client-visible
    ///     stream — the client never asked for usage.
    #[tokio::test]
    async fn streaming_chat_injects_include_usage_and_strips_usage_frame_issue_790() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"up-790\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-790\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-790\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: {\"id\":\"up-790\",\"model\":\"gpt-4o\",\"choices\":[],\"usage\":{\"prompt_tokens\":500,\"completion_tokens\":1000,\"total_tokens\":1500}}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(build_router(state), req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let mut body_stream = resp.into_body().into_data_stream();
        let mut client_bytes = Vec::new();
        while let Some(chunk) = body_stream.next().await {
            client_bytes.extend_from_slice(&chunk.unwrap());
        }
        let client_body = String::from_utf8(client_bytes).unwrap();

        // (3) Content reaches the client; the unrequested usage frame
        // does not.
        assert!(client_body.contains("hi"));
        assert!(
            !client_body.contains("\"usage\""),
            "usage-only frame must be stripped when the client didn't \
             request stream_options.include_usage; got:\n{client_body}"
        );

        // (2) Telemetry carries the upstream-billed counts.
        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("sender dropped without sending");
        assert_eq!(event.prompt_tokens, 500);
        assert_eq!(event.completion_tokens, 1000);

        // (1) The outbound request asked for the usage frame.
        let reqs = upstream.received_requests().await.unwrap();
        let sent: serde_json::Value = serde_json::from_slice(&reqs[0].body).unwrap();
        assert_eq!(
            sent["stream_options"],
            serde_json::json!({"include_usage": true}),
            "streaming leg must inject stream_options.include_usage (#790)"
        );
    }

    /// Companion to the #790 test above: a client that asked for usage
    /// itself still receives the usage frame, and its stream_options
    /// passes through verbatim (no duplicate injection).
    #[tokio::test]
    async fn streaming_chat_forwards_usage_frame_when_client_asked_issue_790() {
        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"up-790b\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-790b\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: {\"id\":\"up-790b\",\"model\":\"gpt-4o\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":7,\"total_tokens\":12}}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": {"include_usage": true}
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(build_router(state), req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let mut body_stream = resp.into_body().into_data_stream();
        let mut client_bytes = Vec::new();
        while let Some(chunk) = body_stream.next().await {
            client_bytes.extend_from_slice(&chunk.unwrap());
        }
        let client_body = String::from_utf8(client_bytes).unwrap();
        assert!(
            client_body.contains("\"prompt_tokens\":5"),
            "client asked for usage — the frame must be forwarded; got:\n{client_body}"
        );

        let reqs = upstream.received_requests().await.unwrap();
        let raw = String::from_utf8(reqs[0].body.clone()).unwrap();
        assert_eq!(
            raw.matches("stream_options").count(),
            1,
            "client-supplied stream_options must pass through exactly once"
        );
    }

    #[tokio::test]
    async fn rate_limit_rpm_returns_429_with_retry_after_header() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot_with_limits(
            "my-gpt4",
            &["my-gpt4"],
            &upstream.uri(),
            serde_json::json!({"rpm": 1}),
        );
        let state = build_state(snap, hub);
        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        // First request succeeds.
        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Second request within the same minute trips rpm=1 → 429.
        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        let retry = resp
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .expect("missing or malformed retry-after header");
        assert!(retry >= 1);
        let body_bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(v["error"]["type"], "rate_limit_exceeded");
    }

    #[tokio::test]
    async fn rate_limit_tpm_blocks_after_token_commit_exhausts_window() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "hi"},
                    "finish_reason": "stop"
                }],
                // Deliberately overshoot the TPM cap so the next
                // pre_commit observes an exhausted window.
                "usage": {"prompt_tokens": 10_000, "completion_tokens": 10_000, "total_tokens": 20_000}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot_with_limits(
            "my-gpt4",
            &["my-gpt4"],
            &upstream.uri(),
            serde_json::json!({"tpm": 1_000}),
        );
        let state = build_state(snap, hub);
        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        // First request goes through (pre-commit TPM is unchecked for an
        // empty bucket); usage counted at post-deduct overshoots the cap.
        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Second request sees TPM > 1000 and rejects.
        let resp = run(build_router(state), make_req()).await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        let body_bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(v["error"]["type"], "rate_limit_exceeded");
    }

    /// The upstream answered with no usage, and the caller hung up while the
    /// gateway counted the estimate on the pool. The handler never reached
    /// its own commit, so the cancel guard must charge the counted tokens to
    /// TPM; otherwise every such hang-up spends tokens the limit never sees.
    #[tokio::test]
    async fn a_caller_leaving_during_a_pooled_estimate_still_counts_against_tpm() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }]
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot_with_limits(
            "my-gpt4",
            &["my-gpt4"],
            &upstream.uri(),
            serde_json::json!({"tpm": 1_000}),
        );
        let state = build_state(snap, hub);
        let make_req = |content: &str| {
            let body = serde_json::json!({
                "model": "my-gpt4",
                "messages": [{"role": "user", "content": content}]
            });
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        // About 5000 prompt tokens, past the 16 KiB counted inline.
        let held = crate::estimate_pool::hold_every_slot().await;
        let abandoned = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            run(
                build_router(state.clone()),
                make_req(&"word ".repeat(5_000)),
            ),
        )
        .await;
        drop(held);
        assert!(
            abandoned.is_err(),
            "the request finished — its estimate never waited for the pool",
        );

        // Those tokens are over the 1000 TPM, so the next request is refused.
        let resp = run(build_router(state), make_req("hi")).await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    }

    /// A `/v1/messages` or `/v1/responses` call whose caller hangs up while
    /// the output guardrail is still checking the answer. The
    /// upstream already spent the tokens, so they must count against TPM
    /// like chat's do: the attempt commits before the check, not after it.
    async fn assert_hangup_during_output_check_counts_against_tpm(
        snap: AisixSnapshot,
        hub: Arc<Hub>,
        model: &str,
        uri: &str,
        body: serde_json::Value,
    ) {
        let scanner = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_secs(30))
                    .set_body_json(serde_json::json!({})),
            )
            .mount(&scanner)
            .await;
        snap.apikeys.insert(apikey_entry_with_limits(
            "sk-caller",
            &[model],
            Some(serde_json::json!({"tpm": 1_000})),
        ));
        let state = build_state(snap, hub);
        seed_guardrail(
            &state.snapshot,
            "g-slow-output",
            &format!(
                r#"{{"name":"slow-output","kind":"azure_content_safety_text_moderation","hook_point":"output","endpoint":"{}","api_key":"k"}}"#,
                scanner.uri()
            ),
        );
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        // A stream released window by window answers at once and waits on
        // the check in its body, so the caller hangs up while reading it.
        let abandoned = tokio::time::timeout(std::time::Duration::from_millis(500), async {
            let resp = run(build_router(state.clone()), make_req()).await;
            to_bytes(resp.into_body(), usize::MAX).await.unwrap()
        })
        .await;
        assert!(
            abandoned.is_err(),
            "{uri} finished — it never waited on the output guardrail",
        );

        // 20000 tokens are over the 1000 TPM, so the next request is refused
        // before it reaches the upstream (and the slow guardrail).
        let next = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            run(build_router(state), make_req()),
        )
        .await
        .unwrap_or_else(|_| panic!("{uri}: the abandoned call's tokens were never counted"));
        assert_eq!(next.status(), StatusCode::TOO_MANY_REQUESTS, "{uri}");
    }

    fn anthropic_message_body() -> serde_json::Value {
        serde_json::json!({
            "id": "msg_up",
            "type": "message",
            "role": "assistant",
            "model": "claude-3-5-haiku-20241022",
            "content": [{"type": "text", "text": "hello"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10_000, "output_tokens": 10_000}
        })
    }

    fn anthropic_snapshot(api_base: &str) -> (AisixSnapshot, Arc<Hub>) {
        use aisix_provider_anthropic::AnthropicBridge;
        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(matrix_anthropic_pk(api_base));
        snap.models.insert(anthropic_model_entry("my-claude"));
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        (snap, hub)
    }

    #[tokio::test]
    async fn messages_passthrough_hangup_during_output_check_counts_against_tpm() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_message_body()))
            .mount(&upstream)
            .await;
        let (snap, hub) = anthropic_snapshot(&upstream.uri());
        assert_hangup_during_output_check_counts_against_tpm(
            snap,
            hub,
            "my-claude",
            "/v1/messages",
            serde_json::json!({
                "model": "my-claude",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await;
    }

    #[tokio::test]
    async fn messages_bridged_hangup_during_output_check_counts_against_tpm() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 10_000, "completion_tokens": 10_000, "total_tokens": 20_000}
            })))
            .mount(&upstream)
            .await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &[], &upstream.uri());
        assert_hangup_during_output_check_counts_against_tpm(
            snap,
            hub,
            "my-gpt4",
            "/v1/messages",
            serde_json::json!({
                "model": "my-gpt4",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await;
    }

    /// An answer the output guardrail refuses was still generated and billed
    /// upstream, so its tokens count against TPM, as chat's do.
    #[tokio::test]
    async fn messages_output_blocked_answer_counts_against_tpm() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_message_body()))
            .mount(&upstream)
            .await;
        let (snap, hub) = anthropic_snapshot(&upstream.uri());
        snap.apikeys.insert(apikey_entry_with_limits(
            "sk-caller",
            &["my-claude"],
            Some(serde_json::json!({"tpm": 1_000})),
        ));
        let state = build_state(snap, hub);
        seed_guardrail(
            &state.snapshot,
            "g-block-output",
            r#"{"name":"block-output","kind":"keyword","hook_point":"output","patterns":[{"kind":"literal","value":"hello"}]}"#,
        );
        let make_req = || {
            let body = serde_json::json!({
                "model": "my-claude",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}]
            });
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        let blocked = run(build_router(state.clone()), make_req()).await;
        assert_eq!(blocked.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let next = run(build_router(state), make_req()).await;
        assert_eq!(next.status(), StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn responses_passthrough_hangup_during_output_check_counts_against_tpm() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp-up",
                "object": "response",
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hello"}]
                }],
                "usage": {"input_tokens": 10_000, "output_tokens": 10_000}
            })))
            .mount(&upstream)
            .await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &[], &upstream.uri());
        assert_hangup_during_output_check_counts_against_tpm(
            snap,
            hub,
            "my-gpt4",
            "/v1/responses",
            serde_json::json!({"model": "my-gpt4", "input": "hi"}),
        )
        .await;
    }

    /// `stream: true` with a block-capable output guardrail holds the
    /// response back until it scans clean — a reply shorter than the
    /// guardrail's window is held to the end-of-stream scan.
    #[tokio::test]
    async fn responses_held_back_stream_hangup_during_output_check_counts_against_tpm() {
        let completed = serde_json::json!({
            "type": "response.completed",
            "response": {
                "id": "resp-up",
                "object": "response",
                "status": "completed",
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hello"}]
                }],
                "usage": {"input_tokens": 10_000, "output_tokens": 10_000}
            }
        });
        let sse = format!(
            "event: response.output_text.delta\ndata: {}\n\nevent: response.completed\ndata: {completed}\n\n",
            serde_json::json!({"type": "response.output_text.delta", "delta": "hello"}),
        );
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &[], &upstream.uri());
        assert_hangup_during_output_check_counts_against_tpm(
            snap,
            hub,
            "my-gpt4",
            "/v1/responses",
            serde_json::json!({"model": "my-gpt4", "input": "hi", "stream": true}),
        )
        .await;
    }

    #[tokio::test]
    async fn responses_bridged_hangup_during_output_check_counts_against_tpm() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_message_body()))
            .mount(&upstream)
            .await;
        let (snap, hub) = anthropic_snapshot(&upstream.uri());
        assert_hangup_during_output_check_counts_against_tpm(
            snap,
            hub,
            "my-claude",
            "/v1/responses",
            serde_json::json!({"model": "my-claude", "input": "hi"}),
        )
        .await;
    }

    #[tokio::test]
    async fn request_lifecycle_increments_metrics_counters() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());

        let state = build_state(snap, hub);
        let metrics = state.metrics.clone();
        let app = build_router(state);

        // Pre-flight: counter family is absent until something writes.
        assert!(!metrics.render().contains("aisix_requests_total"));

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let rendered = metrics.render();
        assert!(rendered.contains("aisix_requests_total"));
        assert!(rendered.contains("provider=\"openai\""));
        assert!(rendered.contains("outcome=\"success\""));
        assert!(rendered.contains("aisix_tokens_consumed_total"));
        // 7 tokens were committed.
        assert!(
            rendered.contains("7"),
            "expected tokens counter at 7:\n{rendered}"
        );
    }

    #[tokio::test]
    async fn ratelimit_rejection_increments_ratelimit_counter() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot_with_limits(
            "my-gpt4",
            &["my-gpt4"],
            &upstream.uri(),
            serde_json::json!({"rpm": 1}),
        );
        let state = build_state(snap, hub);
        let metrics = state.metrics.clone();
        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        let _ = run(build_router(state.clone()), make_req()).await;
        let resp = run(build_router(state), make_req()).await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);

        let rendered = metrics.render();
        assert!(rendered.contains("aisix_ratelimit_rejections_total"));
        assert!(rendered.contains("scope=\"requests\""));
    }

    #[tokio::test]
    async fn cache_hit_short_circuits_upstream_and_sets_header() {
        // Wiremock that *only* satisfies one upstream call. If the cache
        // ever lets a second request through, the test fails with a 500.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "cached"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1) // hard expectation: exactly one upstream hit
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        // Cache gate opens only when an enabled policy exists in
        // snapshot. Without this seed step the test would 200 but
        // the cache header would be absent (policy-disabled path).
        seed_cache_policy(&snap, "test-cache");
        // Cache enabled — uses the default constructor.
        let state = build_state_with_cache(snap, hub);
        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        // First request — miss.
        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("x-aisix-cache")
                .and_then(|v| v.to_str().ok()),
            Some("miss"),
        );

        // Second identical request — hit.
        let resp = run(build_router(state), make_req()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("x-aisix-cache")
                .and_then(|v| v.to_str().ok()),
            Some("hit"),
        );
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "cached");
    }

    /// Regression for #88. On a cache hit the DP must surface the
    /// cached response's prompt + completion tokens on a dedicated
    /// `cache_hit_saved_*` pair so cp-api can multiply by its pricing
    /// catalog server-side and report the saved cost on `/usage`.
    /// Miss rows must keep the saved counters at zero.
    #[tokio::test]
    async fn cache_hit_emits_saved_token_counters_on_telemetry_event() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "cached"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 7, "completion_tokens": 11, "total_tokens": 18}
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        seed_cache_policy(&snap, "test-cache");
        let state = build_state_with_cache(snap, hub).with_usage_sink(UsageSink::new(tx));

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        // Miss: saved counters must be zero (the request paid the upstream).
        let _ = run(build_router(state.clone()), make_req()).await;
        let miss_event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("miss event was never emitted")
            .expect("sender dropped");
        assert_eq!(miss_event.cache_status, "miss");
        assert_eq!(miss_event.cache_hit_saved_input_tokens, 0);
        assert_eq!(miss_event.cache_hit_saved_output_tokens, 0);

        // Hit: saved counters must mirror the cached response's usage.
        let _ = run(build_router(state), make_req()).await;
        let hit_event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("hit event was never emitted")
            .expect("sender dropped");
        assert_eq!(hit_event.cache_status, "hit");
        assert_eq!(hit_event.cache_hit_saved_input_tokens, 7);
        assert_eq!(hit_event.cache_hit_saved_output_tokens, 11);
        // `prompt_tokens` keeps mirroring the cached usage too — the
        // existing dashboard rollups stay correct. The new field is
        // additive, not a substitute.
        assert_eq!(hit_event.prompt_tokens, 7);
        assert_eq!(hit_event.completion_tokens, 11);
    }

    #[tokio::test]
    async fn cache_hit_preserves_the_anthropic_cache_creation_split() {
        use aisix_obs::UsageSink;
        use aisix_provider_anthropic::AnthropicBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_cached",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "cached"}],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 7,
                    "output_tokens": 11,
                    "cache_creation_input_tokens": 300,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 0,
                        "ephemeral_1h_input_tokens": 300
                    }
                }
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(matrix_anthropic_pk(&upstream.uri()));
        snap.models.insert(anthropic_model_entry("my-claude"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-claude"]));
        seed_cache_policy(&snap, "ttl-cache");
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let state = build_state_with_cache(snap, hub).with_usage_sink(UsageSink::new(tx));

        let body = serde_json::json!({
            "model": "my-claude",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        let _ = run(build_router(state.clone()), make_req()).await;
        let miss = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("event was never emitted")
            .expect("sender dropped");
        assert_eq!(miss.cache_status, "miss");
        assert_eq!(miss.cache_creation_ttl.cache_creation_5m_tokens, Some(0));
        assert_eq!(miss.cache_creation_ttl.cache_creation_1h_tokens, Some(300));

        let _ = run(build_router(state), make_req()).await;
        let hit = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("event was never emitted")
            .expect("sender dropped");
        assert_eq!(hit.cache_status, "hit");
        assert_eq!(hit.cache_creation_tokens, 300);
        assert_eq!(hit.cache_creation_ttl, miss.cache_creation_ttl);
    }

    /// AISIX-Cloud#1571: a cache hit answers "which model produced the body
    /// you were served". That is the only thing on a hit row that names the
    /// producer at all — a Model Group's hit reports no target, because
    /// which of its targets wrote the entry is recorded nowhere else.
    ///
    /// The upstream below reports a model the Model row does NOT carry
    /// (`model_name` is `gpt-4o`), so a passing assertion can only have
    /// read it off the STORED response. `provider_request_id` stays empty
    /// on the hit for the opposite reason: it is an identifier something
    /// reconciles against, and this request never reached the upstream.
    #[tokio::test]
    async fn cache_hit_reports_the_model_that_produced_the_stored_response() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-producer",
                "model": "gpt-4o-2026-09-16",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "cached"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 7, "completion_tokens": 11, "total_tokens": 18}
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        seed_cache_policy(&snap, "producer-cache");
        let state = build_state_with_cache(snap, hub).with_usage_sink(UsageSink::new(tx));

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        let _ = run(build_router(state.clone()), make_req()).await;
        let miss = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("miss event was never emitted")
            .expect("sender dropped");
        assert_eq!(miss.cache_status, "miss");
        assert_eq!(miss.provider_model_version, "gpt-4o-2026-09-16");
        assert_eq!(miss.provider_request_id, "cmpl-producer");

        let _ = run(build_router(state), make_req()).await;
        let hit = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("hit event was never emitted")
            .expect("sender dropped");
        assert_eq!(hit.cache_status, "hit");
        // A direct model's hit still names the model.
        assert_eq!(hit.model_id, "model-id-1");
        // Same producer as the row for the original call — not the Model
        // row's own `model_name`, and not empty.
        assert_eq!(hit.provider_model_version, miss.provider_model_version);
        assert_eq!(
            hit.provider_request_id, "",
            "a hit must not replay the provider's response id",
        );
    }

    /// A routing group answered from the response cache selected no
    /// target, so its hit names no `model_id` — the group's own id prices
    /// nothing and stays in `requested_model_id` — while the miss that
    /// filled the cache names the target that served it.
    #[tokio::test]
    async fn a_group_cache_hit_names_no_model_id() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-producer",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "cached"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 7, "completion_tokens": 11, "total_tokens": 18}
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_routing_group("smart", &[("m-primary", "primary", &upstream.uri())]);
        seed_cache_policy(&snap, "group-cache");
        let state = build_state_with_cache(snap, hub).with_usage_sink(UsageSink::new(tx));

        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        let _ = run(build_router(state.clone()), make_req()).await;
        let miss = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("miss event was never emitted")
            .expect("sender dropped");
        assert_eq!(miss.cache_status, "miss");
        assert_eq!(miss.model_id, "m-primary");

        let _ = run(build_router(state), make_req()).await;
        let hit = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("hit event was never emitted")
            .expect("sender dropped");
        assert_eq!(hit.cache_status, "hit");
        assert_eq!(hit.model_id, "", "{hit:?}");
        assert_eq!(hit.requested_model_id, "router-smart");
    }

    #[tokio::test]
    async fn cache_miss_when_request_payload_differs() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            // Two distinct payloads → expect exactly two upstream calls.
            .expect(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        seed_cache_policy(&snap, "test-cache");
        let state = build_state_with_cache(snap, hub);

        let body_a = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "first"}]
        });
        let body_b = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "second"}]
        });
        let mk = |body: &serde_json::Value| {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        let r1 = run(build_router(state.clone()), mk(&body_a)).await;
        let r2 = run(build_router(state), mk(&body_b)).await;
        for r in [r1, r2] {
            assert_eq!(r.status(), StatusCode::OK);
            assert_eq!(
                r.headers()
                    .get("x-aisix-cache")
                    .and_then(|v| v.to_str().ok()),
                Some("miss"),
            );
        }
    }

    #[tokio::test]
    async fn applies_to_model_does_not_cache_unmatched_model() {
        // Stage 3 contract: a `cache_policy` with
        // `applies_to = "model:<other>"` must NOT enable the cache for
        // requests targeting a different model. Three identical
        // requests should hit the upstream three times — none of them
        // gets cached.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "always-fresh"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(3) // each call must reach the upstream
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        // The api key + model are named "my-gpt4"; the policy below
        // pins applies_to to a different model name so no request in
        // this test matches.
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        seed_cache_policy_with_applies_to(&snap, "scoped", "model:not-my-gpt4");
        let state = build_state_with_cache(snap, hub);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        // All three calls: 200, no `x-aisix-cache` header (policy gate
        // closed for this model). The wiremock `.expect(3)` above is
        // the load-bearing assertion — it fails the test at server
        // teardown if any call short-circuited via the cache.
        for _ in 0..3 {
            let resp = run(build_router(state.clone()), make_req()).await;
            assert_eq!(resp.status(), StatusCode::OK);
            assert!(
                resp.headers().get("x-aisix-cache").is_none(),
                "policy-gate-closed responses must not carry x-aisix-cache",
            );
        }
    }

    /// Issue #154 regression: a CachePolicy with `enabled: false`
    /// must NOT cache. The disabled policy must be filtered out by
    /// the find-first-enabled predicate at the chat.rs cache gate;
    /// every identical request must reach the upstream and the
    /// response must NOT carry an `x-aisix-cache` header (per the
    /// "policy-gate-closed = no header" contract pinned by the
    /// `applies_to_filters_out_unmatched_model` test above).
    #[tokio::test]
    async fn disabled_cache_policy_does_not_cache_and_emits_no_header() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-uncached",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "always-fresh"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(3) // each call must reach the upstream
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        // The disabled policy applies_to="all" (would match every
        // request), but `enabled: false` MUST cause the find-first-
        // enabled predicate to skip it.
        seed_cache_policy_disabled(&snap, "off-policy");
        let state = build_state_with_cache(snap, hub);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        // All three calls: 200, no `x-aisix-cache` header (policy
        // is disabled). wiremock's `.expect(3)` fails the test if
        // any call short-circuited via cache (= the disable flag
        // wasn't honored).
        for _ in 0..3 {
            let resp = run(build_router(state.clone()), make_req()).await;
            assert_eq!(resp.status(), StatusCode::OK);
            assert!(
                resp.headers().get("x-aisix-cache").is_none(),
                "disabled cache_policy must not emit x-aisix-cache header"
            );
        }
    }

    /// #519 B.8: a `backend: "redis"` policy on a DP without a redis
    /// cache must DISABLE caching for matching requests — both
    /// identical calls reach the upstream, neither carries an
    /// `x-aisix-cache` header, and telemetry reports
    /// `cache_status = "disabled"`. The pre-fix behavior (silent
    /// fallback to the node-local memory cache) would serve the
    /// second call from cache and fail wiremock's `.expect(2)`.
    #[tokio::test]
    async fn redis_backend_policy_without_redis_disables_caching() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "fresh"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(2) // hard expectation: BOTH calls must pay the upstream
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        seed_cache_policy_with_backend(&snap, "redis-cache", "redis");
        // Default test state ships a memory cache but NO redis
        // instance — exactly the deployment the policy mismatches.
        let state = build_state_with_cache(snap, hub).with_usage_sink(UsageSink::new(tx));

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        for _ in 0..2 {
            let resp = run(build_router(state.clone()), make_req()).await;
            assert_eq!(resp.status(), StatusCode::OK);
            assert!(
                resp.headers().get("x-aisix-cache").is_none(),
                "redis policy without a redis backend must not emit x-aisix-cache",
            );
            let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
                .await
                .expect("usage event was never emitted")
                .expect("sender dropped");
            assert_eq!(
                event.cache_status, "disabled",
                "unavailable backend must surface as cache_status=disabled",
            );
        }
    }

    /// #519 B.8 positive path: when the DP HAS a redis instance, a
    /// `backend: "redis"` policy must dispatch to it — not to the
    /// memory instance. A second MemoryCache stands in for redis
    /// (instance dispatch is under test, not the redis wire
    /// protocol): the second identical call is a cache hit, the
    /// entry lives in the redis instance, and the memory instance
    /// never saw the key.
    #[tokio::test]
    async fn redis_backend_policy_dispatches_to_redis_instance() {
        use aisix_cache::{Cache, CacheKey, MemoryCache};

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "via-redis"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1) // second call must be served from the redis instance
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        seed_cache_policy_with_backend(&snap, "redis-cache", "redis");

        let memory: Arc<dyn Cache> = Arc::new(MemoryCache::with_defaults());
        let redis_standin: Arc<dyn Cache> = Arc::new(MemoryCache::with_defaults());
        let mut state = build_state_with_cache(snap, hub);
        state.cache = Some(CacheBackends::new(
            memory.clone(),
            Some(redis_standin.clone()),
        ));

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        let resp = run(build_router(state.clone()), make_req()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("x-aisix-cache")
                .and_then(|v| v.to_str().ok()),
            Some("miss"),
        );

        let resp = run(build_router(state), make_req()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("x-aisix-cache")
                .and_then(|v| v.to_str().ok()),
            Some("hit"),
        );

        // The entry must live in the redis instance and ONLY there —
        // a dispatch bug that wrote to the memory instance would
        // still produce a "hit" above, so pin the instance directly.
        // The stored key carries the gate's scope: policy id, purge
        // generation 0, and (scope defaults to `api_key`) the caller.
        let req: aisix_gateway::ChatFormat = serde_json::from_value(body).unwrap();
        let key = CacheKey::from_request(&req)
            .with_scope("cp-id-redis-cache", 0, Some("key-id-1"))
            .fingerprint();
        assert!(
            redis_standin.get(&key).await.unwrap().is_some(),
            "cache entry must be written to the policy's redis backend",
        );
        assert!(
            memory.get(&key).await.unwrap().is_none(),
            "memory instance must not be touched by a redis-backend policy",
        );
    }

    #[tokio::test]
    async fn applies_to_model_caches_matched_model() {
        // Counterpart to the negative test above: when the policy
        // `applies_to` matches the request's model, the cache gate
        // opens and the second identical request hits.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "matched"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1) // only one upstream hit; second call must come from cache
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        seed_cache_policy_with_applies_to(&snap, "scoped", "model:my-gpt4");
        let state = build_state_with_cache(snap, hub);
        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let make_req = || {
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };

        let r1 = run(build_router(state.clone()), make_req()).await;
        assert_eq!(r1.status(), StatusCode::OK);
        assert_eq!(
            r1.headers()
                .get("x-aisix-cache")
                .and_then(|v| v.to_str().ok()),
            Some("miss"),
        );

        let r2 = run(build_router(state), make_req()).await;
        assert_eq!(r2.status(), StatusCode::OK);
        assert_eq!(
            r2.headers()
                .get("x-aisix-cache")
                .and_then(|v| v.to_str().ok()),
            Some("hit"),
        );
    }

    /// Build a `ResourceEntry<Model>` with a non-default id so the test
    /// can mount multiple Models in one snapshot. `pk_id` lets each
    /// model point at its own ProviderKey row — useful for routing
    /// tests that use multiple upstream MockServers.
    fn model_entry_with_limits(
        id: &str,
        name: &str,
        pk_id: &str,
        rate_limit: serde_json::Value,
    ) -> ResourceEntry<Model> {
        let cfg = serde_json::json!({
            "display_name": name,
            "provider": "openai",
            "model_name": "gpt-4o",
            "provider_key_id": pk_id,
            "rate_limit": rate_limit,
        });
        let model: Model = serde_json::from_value(cfg).unwrap();
        ResourceEntry::new(id, model, 1)
    }

    fn model_entry_with_id(id: &str, name: &str, pk_id: &str) -> ResourceEntry<Model> {
        let cfg = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "openai",
                "model_name": "gpt-4o",
                "provider_key_id": "{pk_id}"
            }}"#
        );
        let model: Model = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new(id, model, 1)
    }

    fn pk_entry_with_id(pk_id: &str, api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        let cfg = format!(
            r#"{{"display_name":"openai-{pk_id}","api_key":"sk-upstream","api_base":"{api_base}","provider":"openai","adapter":"openai"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new(pk_id, pk, 1)
    }

    /// Build a virtual routing Model that points at `targets` (other
    /// Model.display_name values) using the given strategy.
    /// A routing group whose every target is over its own model limit
    /// is still THIS gateway refusing the request, so its 429 must carry
    /// the same headers a direct model's refusal does.
    ///
    /// The dispatch loop turns a per-target quota rejection into a
    /// failed attempt and keeps going; when nothing is left, whatever
    /// the loop kept is what the caller sees. Wrapping that in a
    /// `Bridge` error — the shape an UPSTREAM 429 takes — would strip
    /// the headers and tell the caller the provider refused them.
    #[tokio::test]
    async fn exhausted_routing_group_429_still_carries_the_rate_limit_headers() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-1", &upstream.uri()));
        // The group's only target carries an INLINE model limit — the
        // layer that used to be flattened away. A policy-layer rejection
        // was already surfaced un-flattened.
        snap.models.insert(model_entry_with_limits(
            "m-1",
            "primary",
            "pk-1",
            serde_json::json!({"rpm": 1}),
        ));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary"],
            None,
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let app = build_router(build_state(snap, hub));
        // The streaming and non-streaming dispatch loops are separate
        // copies of the same logic and drifted apart once already, so
        // both are exercised here against the one shared bucket.
        let call = |stream: bool| {
            let app = app.clone();
            async move {
                let body = serde_json::json!({
                    "model": "smart",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": stream,
                });
                let req = Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer sk-caller")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap();
                run(app, req).await
            }
        };

        fn assert_headers(resp: axum::http::Response<Body>, which: &str) {
            assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS, "{which}");
            let headers = resp.headers();
            assert_eq!(
                headers
                    .get("x-ratelimit-scope")
                    .and_then(|v| v.to_str().ok()),
                Some("rpm"),
                "{which}: an exhausted group must report the target limit that refused it",
            );
            assert_eq!(
                headers
                    .get("x-ratelimit-limit")
                    .and_then(|v| v.to_str().ok()),
                Some("1"),
                "{which}",
            );
            assert_eq!(
                headers
                    .get("x-ratelimit-remaining")
                    .and_then(|v| v.to_str().ok()),
                Some("0"),
                "{which}",
            );
            assert!(headers.contains_key("x-ratelimit-reset"), "{which}");
            assert!(headers.contains_key("retry-after"), "{which}");
        }

        // Non-streaming: the first call burns the target's only slot.
        assert_eq!(call(false).await.status(), StatusCode::OK);
        assert_headers(call(false).await, "non-streaming");

        // Streaming runs the second copy of the loop against the same,
        // now-exhausted bucket.
        assert_headers(call(true).await, "streaming");
    }

    fn routing_entry(
        name: &str,
        strategy: &str,
        targets: &[&str],
        retries: Option<u32>,
        max_fallbacks: Option<u32>,
        retry_on_429: Option<bool>,
    ) -> ResourceEntry<Model> {
        let target_objs: Vec<serde_json::Value> = targets
            .iter()
            .map(|t| serde_json::json!({"model": t}))
            .collect();
        let cfg = serde_json::json!({
            "display_name": name,
            "routing": {
                "strategy": strategy,
                "targets": target_objs,
                "retries": retries,
                "max_fallbacks": max_fallbacks,
                "retry_on_429": retry_on_429,
            }
        });
        let model: Model = serde_json::from_value(cfg).unwrap();
        ResourceEntry::new(format!("router-{name}"), model, 1)
    }

    #[tokio::test]
    async fn routing_failover_retries_to_second_target_when_first_5xxs() {
        let bad_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(502).set_body_string("upstream down"))
            .mount(&bad_upstream)
            .await;

        let good_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-good",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "fallback worked"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(&good_upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-bad", &bad_upstream.uri()));
        snap.provider_keys
            .insert(pk_entry_with_id("pk-good", &good_upstream.uri()));
        snap.models
            .insert(model_entry_with_id("m-bad", "primary", "pk-bad"));
        snap.models
            .insert(model_entry_with_id("m-good", "secondary", "pk-good"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary", "secondary"],
            None,
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let app = build_router(build_state(snap, hub));
        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "fallback worked");
    }

    #[tokio::test]
    async fn routing_propagates_4xx_without_attempting_fallback() {
        // First target returns 400 — caller mistake, no point trying
        // the second target. We assert the request fails 400 *and* the
        // second wiremock never sees a request.
        let bad_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_string("invalid_request"))
            .expect(1)
            .mount(&bad_upstream)
            .await;

        let standby_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            // Should never be hit; expect(0) enforces it on Drop.
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&standby_upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-bad", &bad_upstream.uri()));
        snap.provider_keys
            .insert(pk_entry_with_id("pk-standby", &standby_upstream.uri()));
        snap.models
            .insert(model_entry_with_id("m-bad", "primary", "pk-bad"));
        snap.models
            .insert(model_entry_with_id("m-standby", "secondary", "pk-standby"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary", "secondary"],
            None,
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let app = build_router(build_state(snap, hub));
        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
    }

    /// A direct (non-group) model retries a transient upstream failure.
    ///
    /// The retry budget used to live only on `routing`, so a model without a
    /// model group was pinned at zero attempts-after-the-first: a single 502
    /// went straight back to the caller with no second try, no matter what
    /// the operator configured. Nothing could be configured — there was no
    /// field to set.
    #[tokio::test]
    async fn direct_model_retries_a_transient_failure_then_succeeds() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(502).set_body_string("upstream down"))
            .up_to_n_times(1)
            .with_priority(1)
            .expect(1)
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-ok",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "recovered"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .with_priority(2)
            .expect(1)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        snap.models
            .insert(direct_model_entry("m-solo", "solo", "gpt-4o"));
        snap.apikeys.insert(apikey_entry("sk-caller", &["solo"]));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "solo",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "the retry must recover the request: {}",
            String::from_utf8_lossy(&bytes)
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "recovered");
        // The `.expect(1)` on both mocks asserts exactly two upstream calls.
    }

    /// `Model.retries` overrides the group budget for that target only.
    /// `Some(0)` is an explicit opt-out and must not fall through to the
    /// group's larger budget.
    #[tokio::test]
    async fn model_retries_overrides_the_group_budget() {
        let bad_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(502).set_body_string("upstream down"))
            // Exactly one attempt on this target despite `routing.retries: 5`.
            .expect(1)
            .mount(&bad_upstream)
            .await;

        let good_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-good",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "fallback worked"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1)
            .mount(&good_upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-bad", &bad_upstream.uri()));
        snap.provider_keys
            .insert(pk_entry_with_id("pk-good", &good_upstream.uri()));
        let mut no_retry: Model = serde_json::from_str(
            r#"{"display_name":"primary","provider":"openai","model_name":"gpt-4o",
                "provider_key_id":"pk-bad","retries":0}"#,
        )
        .unwrap();
        no_retry.retries = Some(0);
        snap.models.insert(ResourceEntry::new("m-bad", no_retry, 1));
        snap.models
            .insert(model_entry_with_id("m-good", "secondary", "pk-good"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary", "secondary"],
            Some(5),
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        // The `.expect(1)` on the bad upstream is the real assertion: the
        // target's own `retries: 0` beat the group's `retries: 5`.
    }

    #[tokio::test]
    async fn routing_retries_current_target_before_failover() {
        use aisix_obs::UsageSink;

        let flaky_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(502).set_body_string("try again"))
            .expect(2)
            .mount(&flaky_upstream)
            .await;

        let good_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-good",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "after retries"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1)
            .mount(&good_upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-flaky", &flaky_upstream.uri()));
        snap.provider_keys
            .insert(pk_entry_with_id("pk-good", &good_upstream.uri()));
        snap.models
            .insert(model_entry_with_id("m-flaky", "primary", "pk-flaky"));
        snap.models
            .insert(model_entry_with_id("m-good", "secondary", "pk-good"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary", "secondary"],
            Some(1),
            Some(1),
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_router(build_state(snap, hub).with_usage_sink(UsageSink::new(tx)));
        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "after retries");

        // Per #655 each upstream attempt emits its own UsageEvent, all
        // sharing `request_id`. Here: primary fails (initial), primary
        // fails again (retry), secondary succeeds (fallback) — 3 events.
        let mut events = Vec::new();
        for _ in 0..3 {
            let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
                .await
                .expect("usage event was never emitted")
                .expect("sender dropped");
            events.push(ev);
        }
        events.sort_by_key(|e| e.attempt_index);
        let rid = events[0].request_id.clone();
        assert!(
            !rid.is_empty() && events.iter().all(|e| e.request_id == rid),
            "all attempts share the request_id (trace key)"
        );

        // AISIX-Cloud#790: every attempt carries the requested group
        // alias — model_id points at the per-attempt TARGET, so without
        // this the group name would appear nowhere.
        assert!(
            events.iter().all(|e| e.requested_model == "smart"),
            "every attempt records the requested group alias"
        );
        assert!(
            events
                .iter()
                .all(|e| e.requested_model_id == "router-smart"),
            "every attempt records the requested group's id beside the target's"
        );

        // initial attempt on `primary` failed with the upstream's 502
        assert_eq!(events[0].attempt_index, 0);
        assert_eq!(events[0].attempt_kind, "initial");
        assert_eq!(events[0].attempt_model, "primary");
        assert_eq!(
            events[0].model_id, "m-flaky",
            "failed attempt carries the TARGET's id"
        );
        assert_eq!(events[0].status_code, 502);
        assert_eq!(events[0].error_class, "upstream_status");
        assert_eq!(events[0].prompt_tokens, 0);
        assert_eq!(events[0].completion_tokens, 0);

        // retry on the SAME target, also failed
        assert_eq!(events[1].attempt_index, 1);
        assert_eq!(events[1].attempt_kind, "retry");
        assert_eq!(events[1].attempt_model, "primary");
        assert_eq!(events[1].model_id, "m-flaky");
        assert_eq!(events[1].status_code, 502);
        assert!(!events[1].error_class.is_empty());

        // fallback to `secondary` succeeded and carries the real tokens
        assert_eq!(events[2].attempt_index, 2);
        assert_eq!(events[2].attempt_kind, "fallback");
        assert_eq!(events[2].attempt_model, "secondary");
        // AISIX-Cloud#790: the winner records the TARGET's id, not the
        // group's — cp-api prices via model_id and group ids have no
        // pricing rows.
        assert_eq!(events[2].model_id, "m-good");
        assert_eq!(events[2].status_code, 200);
        assert_eq!(events[2].error_class, "");
        assert_eq!(events[2].prompt_tokens, 1);
        assert_eq!(events[2].completion_tokens, 1);
    }

    #[tokio::test]
    async fn streaming_routing_records_failed_initial_attempt() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(502).set_body_string("stream unavailable"))
            .expect(1)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-primary", &upstream.uri()));
        snap.models
            .insert(model_entry_with_id("m-primary", "primary", "pk-primary"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary"],
            // Single-target group: there is nothing to fall over to, so the
            // default budget WOULD apply here. Pin it off — this test asserts
            // the attempt record for one failed try, not the retry policy.
            Some(0),
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_router(build_state(snap, hub).with_usage_sink(UsageSink::new(tx)));
        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        // Single target, `retries` unset (defaults to 0): exactly one
        // attempt, emitted as one per-attempt event (#655).
        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("sender dropped");
        assert_eq!(event.attempt_index, 0);
        assert_eq!(event.attempt_kind, "initial");
        assert_eq!(event.attempt_model, "primary");
        // AISIX-Cloud#790: failed streaming attempt carries the
        // TARGET's id + the requested group alias.
        assert_eq!(event.model_id, "m-primary");
        assert_eq!(event.requested_model, "smart");
        assert_eq!(event.status_code, 502);
        assert_eq!(event.error_class, "upstream_status");
        assert_eq!(event.prompt_tokens, 0);
        // No further events for this single-attempt request.
        if let Ok(Some(extra)) =
            tokio::time::timeout(std::time::Duration::from_millis(100), rx.recv()).await
        {
            panic!(
                "unexpected 2nd event: idx={} kind={} model={} status={} err={}",
                extra.attempt_index,
                extra.attempt_kind,
                extra.attempt_model,
                extra.status_code,
                extra.error_class
            );
        }
    }

    /// AISIX-Cloud#1119: the streaming path must honour `routing.retries`
    /// exactly like the non-streaming one. Before the fix the streaming
    /// loop walked targets once and never re-hit the same target, so a
    /// retryable failure fell straight over — the operator saw
    /// `initial → fallback` with the configured `retry #1` missing.
    /// `retries=1` on an always-502 primary must make TWO attempts on it
    /// before the secondary is tried.
    #[tokio::test]
    async fn streaming_routing_honors_same_target_retries() {
        use aisix_obs::UsageSink;

        let flaky_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(502).set_body_string("try again"))
            // initial + one same-target retry. Pre-fix this was 1.
            .expect(2)
            .mount(&flaky_upstream)
            .await;

        let good_upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"after retries\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"up-1\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .expect(1)
            .mount(&good_upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-flaky", &flaky_upstream.uri()));
        snap.provider_keys
            .insert(pk_entry_with_id("pk-good", &good_upstream.uri()));
        snap.models
            .insert(model_entry_with_id("m-flaky", "primary", "pk-flaky"));
        snap.models
            .insert(model_entry_with_id("m-good", "secondary", "pk-good"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary", "secondary"],
            Some(1),
            Some(1),
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_router(build_state(snap, hub).with_usage_sink(UsageSink::new(tx)));
        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Drain the stream — the winning attempt's UsageEvent is emitted
        // by the end-of-stream Drop guard, so it isn't observable until
        // the body is fully consumed.
        let mut body_stream = resp.into_body().into_data_stream();
        let mut decoder = SseDecoder::new();
        let mut sse_events = Vec::new();
        while let Some(chunk) = body_stream.next().await {
            sse_events.extend(decoder.feed(chunk.unwrap().as_ref()).unwrap());
        }
        assert!(sse_events.contains(&SseEvent::Done), "missing [DONE]");

        // initial (primary 502) → retry (primary 502) → fallback (secondary 200)
        let mut events = Vec::new();
        for _ in 0..3 {
            let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
                .await
                .expect("usage event was never emitted")
                .expect("sender dropped");
            events.push(ev);
        }
        events.sort_by_key(|e| e.attempt_index);

        assert_eq!(events[0].attempt_kind, "initial");
        assert_eq!(events[0].attempt_model, "primary");
        assert_eq!(events[0].status_code, 502);

        // The attempt the operator reported missing in #1119.
        assert_eq!(
            events[1].attempt_kind, "retry",
            "same-target retry must precede fail-over"
        );
        assert_eq!(events[1].attempt_model, "primary");
        assert_eq!(events[1].model_id, "m-flaky");
        assert_eq!(events[1].status_code, 502);

        assert_eq!(events[2].attempt_kind, "fallback");
        assert_eq!(events[2].attempt_model, "secondary");
        assert_eq!(events[2].status_code, 200);
    }

    /// AISIX-Cloud#1119 / #1122: with a SINGLE target there is nothing to
    /// fail over to, so `routing.retries` is the only thing standing
    /// between a transient upstream blip and a failed request. The
    /// streaming path used to attempt once and give up.
    #[tokio::test]
    async fn streaming_routing_retries_single_target_before_failing() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(502).set_body_string("transient"))
            // initial + two same-target retries. Pre-fix this was 1.
            .expect(3)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-only", &upstream.uri()));
        snap.models
            .insert(model_entry_with_id("m-only", "primary", "pk-only"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary"],
            Some(2),
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_router(build_state(snap, hub).with_usage_sink(UsageSink::new(tx)));
        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        let mut events = Vec::new();
        for _ in 0..3 {
            let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
                .await
                .expect("usage event was never emitted")
                .expect("sender dropped");
            events.push(ev);
        }
        events.sort_by_key(|e| e.attempt_index);
        assert_eq!(events[0].attempt_kind, "initial");
        assert_eq!(events[1].attempt_kind, "retry");
        assert_eq!(events[2].attempt_kind, "retry");
        assert!(
            events.iter().all(|e| e.attempt_model == "primary"),
            "all attempts stay on the single configured target"
        );
    }

    #[tokio::test]
    async fn messages_routing_emits_per_attempt_events() {
        // Per #655 the /v1/messages family must emit one UsageEvent per
        // upstream attempt, just like /v1/chat/completions. A Model Group
        // whose primary 502s and secondary succeeds emits 2 events sharing
        // request_id, tagged inbound_protocol="anthropic".
        use aisix_obs::UsageSink;

        let bad_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(502).set_body_string("upstream down"))
            .expect(1)
            .mount(&bad_upstream)
            .await;

        let good_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-good",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "fallback worked"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1)
            .mount(&good_upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-bad", &bad_upstream.uri()));
        snap.provider_keys
            .insert(pk_entry_with_id("pk-good", &good_upstream.uri()));
        snap.models
            .insert(model_entry_with_id("m-bad", "primary", "pk-bad"));
        snap.models
            .insert(model_entry_with_id("m-good", "secondary", "pk-good"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary", "secondary"],
            // Unset on purpose: with a fallback target queued, the default
            // budget defers to it, so the sequence is initial -> fallback
            // with no same-target grinding in between.
            None,
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_router(build_state(snap, hub).with_usage_sink(UsageSink::new(tx)));
        let body = serde_json::json!({
            "model": "smart",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );

        let mut events = Vec::new();
        for _ in 0..2 {
            let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
                .await
                .expect("usage event was never emitted")
                .expect("sender dropped");
            events.push(ev);
        }
        events.sort_by_key(|e| e.attempt_index);
        let rid = events[0].request_id.clone();
        assert!(
            !rid.is_empty() && events.iter().all(|e| e.request_id == rid),
            "all attempts share the request_id (trace key)"
        );
        assert!(
            events.iter().all(|e| e.inbound_protocol == "anthropic"),
            "/v1/messages tags inbound_protocol=anthropic on every attempt"
        );
        // AISIX-Cloud#790: every attempt carries the requested group alias.
        assert!(
            events.iter().all(|e| e.requested_model == "smart"),
            "every attempt records the requested group alias"
        );
        assert!(
            events
                .iter()
                .all(|e| e.requested_model_id == "router-smart"),
            "every attempt records the requested group's id beside the target's"
        );

        // initial attempt on `primary` failed with the upstream's 502
        assert_eq!(events[0].attempt_index, 0);
        assert_eq!(events[0].attempt_kind, "initial");
        assert_eq!(events[0].attempt_model, "primary");
        assert_eq!(
            events[0].model_id, "m-bad",
            "failed attempt carries the TARGET's id"
        );
        assert_eq!(events[0].status_code, 502);
        assert_eq!(events[0].error_class, "upstream_status");
        assert_eq!(events[0].prompt_tokens, 0);
        assert_eq!(events[0].completion_tokens, 0);

        // fallback to `secondary` succeeded with real tokens
        assert_eq!(events[1].attempt_index, 1);
        assert_eq!(events[1].attempt_kind, "fallback");
        assert_eq!(events[1].attempt_model, "secondary");
        // AISIX-Cloud#790: the winner records the TARGET's id (pricing
        // resolves against it), not the group's.
        assert_eq!(events[1].model_id, "m-good");
        assert_eq!(events[1].status_code, 200);
        assert_eq!(events[1].error_class, "");
        assert_eq!(events[1].prompt_tokens, 1);
        assert_eq!(events[1].completion_tokens, 1);
    }

    #[tokio::test]
    async fn responses_routing_emits_per_attempt_events() {
        // Per #655 the /v1/responses family must emit one UsageEvent per
        // upstream attempt. A Model Group whose primary 502s and secondary
        // succeeds emits 2 events sharing request_id, inbound_protocol="openai".
        use aisix_obs::UsageSink;

        let bad_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(502).set_body_string("upstream down"))
            .expect(1)
            .mount(&bad_upstream)
            .await;

        let good_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp-good",
                "object": "response",
                "output": [],
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&good_upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-bad", &bad_upstream.uri()));
        snap.provider_keys
            .insert(pk_entry_with_id("pk-good", &good_upstream.uri()));
        snap.models
            .insert(model_entry_with_id("m-bad", "primary", "pk-bad"));
        snap.models
            .insert(model_entry_with_id("m-good", "secondary", "pk-good"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary", "secondary"],
            // Unset on purpose: with a fallback target queued, the default
            // budget defers to it, so the sequence is initial -> fallback
            // with no same-target grinding in between.
            None,
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_router(build_state(snap, hub).with_usage_sink(UsageSink::new(tx)));
        let body = serde_json::json!({
            "model": "smart",
            "input": "hi"
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/responses")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );

        let mut events = Vec::new();
        for _ in 0..2 {
            let ev = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
                .await
                .expect("usage event was never emitted")
                .expect("sender dropped");
            events.push(ev);
        }
        events.sort_by_key(|e| e.attempt_index);
        let rid = events[0].request_id.clone();
        assert!(
            !rid.is_empty() && events.iter().all(|e| e.request_id == rid),
            "all attempts share the request_id (trace key)"
        );
        assert!(
            events.iter().all(|e| e.inbound_protocol == "openai"),
            "/v1/responses tags inbound_protocol=openai on every attempt"
        );
        // AISIX-Cloud#790: every attempt carries the requested group alias.
        assert!(
            events.iter().all(|e| e.requested_model == "smart"),
            "every attempt records the requested group alias"
        );
        assert!(
            events
                .iter()
                .all(|e| e.requested_model_id == "router-smart"),
            "every attempt records the requested group's id beside the target's"
        );

        // initial attempt on `primary` failed with the upstream's 502
        assert_eq!(events[0].attempt_index, 0);
        assert_eq!(events[0].attempt_kind, "initial");
        assert_eq!(events[0].attempt_model, "primary");
        assert_eq!(
            events[0].model_id, "m-bad",
            "failed attempt carries the TARGET's id"
        );
        assert_eq!(events[0].status_code, 502);
        assert_eq!(events[0].error_class, "upstream_status");
        assert_eq!(events[0].prompt_tokens, 0);

        // fallback to `secondary` succeeded with real tokens
        assert_eq!(events[1].attempt_index, 1);
        assert_eq!(events[1].attempt_kind, "fallback");
        assert_eq!(events[1].attempt_model, "secondary");
        // AISIX-Cloud#790: the winner records the TARGET's id (pricing
        // resolves against it), not the group's.
        assert_eq!(events[1].model_id, "m-good");
        assert_eq!(events[1].status_code, 200);
        assert_eq!(events[1].error_class, "");
        assert_eq!(events[1].prompt_tokens, 1);
        assert_eq!(events[1].completion_tokens, 1);
    }

    /// #641 parity: `/v1/messages` must honor `routing.retries` — re-hitting
    /// the SAME target before failing over, like chat.rs. A single-target group
    /// with `retries=1` and an always-502 target makes TWO attempts (initial +
    /// one same-target retry), classified `initial` then `retry`. Before the fix
    /// `/v1/messages` ignored `retries` and made only one attempt (so the
    /// upstream `.expect(2)` and the second event would never arrive).
    #[tokio::test]
    async fn messages_routing_honors_same_target_retries() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(502).set_body_string("upstream down"))
            .expect(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-bad", &upstream.uri()));
        snap.models
            .insert(model_entry_with_id("m-bad", "primary", "pk-bad"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary"],
            Some(1),
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_router(build_state(snap, hub).with_usage_sink(UsageSink::new(tx)));
        let body = serde_json::json!({
            "model": "smart",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        let mut events = Vec::new();
        for _ in 0..2 {
            let ev = tokio::time::timeout(std::time::Duration::from_millis(3000), rx.recv())
                .await
                .expect("two attempts (initial + retry) must each emit an event")
                .expect("sender dropped");
            events.push(ev);
        }
        events.sort_by_key(|e| e.attempt_index);
        assert_eq!(events[0].attempt_kind, "initial");
        assert_eq!(
            events[1].attempt_kind, "retry",
            "the same-target second attempt must be classified as a retry"
        );
        assert!(
            events.iter().all(|e| e.attempt_model == "primary"),
            "both attempts hit the SAME target (retry, not fallover)"
        );
        assert!(events.iter().all(|e| e.model_id == "m-bad"));
        assert!(events.iter().all(|e| e.status_code == 502));
        // upstream `.expect(2)` asserts exactly two upstream calls on Drop.
    }

    /// #641 parity for `/v1/responses` (Codex): same-target `routing.retries`
    /// before fail-over. Single-target group, `retries=1`, always-502 →
    /// initial + one retry, both hitting the same target.
    #[tokio::test]
    async fn responses_routing_honors_same_target_retries() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(502).set_body_string("upstream down"))
            .expect(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-bad", &upstream.uri()));
        snap.models
            .insert(model_entry_with_id("m-bad", "primary", "pk-bad"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary"],
            Some(1),
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_router(build_state(snap, hub).with_usage_sink(UsageSink::new(tx)));
        let body = serde_json::json!({"model": "smart", "input": "hi"});
        let req = Request::builder()
            .method("POST")
            .uri("/v1/responses")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        let mut events = Vec::new();
        for _ in 0..2 {
            let ev = tokio::time::timeout(std::time::Duration::from_millis(3000), rx.recv())
                .await
                .expect("two attempts (initial + retry) must each emit an event")
                .expect("sender dropped");
            events.push(ev);
        }
        events.sort_by_key(|e| e.attempt_index);
        assert_eq!(events[0].attempt_kind, "initial");
        assert_eq!(
            events[1].attempt_kind, "retry",
            "the same-target second attempt must be classified as a retry"
        );
        assert!(
            events.iter().all(|e| e.attempt_model == "primary"),
            "both attempts hit the SAME target (retry, not fallover)"
        );
        assert!(events.iter().all(|e| e.status_code == 502));
    }

    /// AISIX-Cloud#790: a plain direct-model request (no routing group)
    /// records the client-sent name in `requested_model` and keeps the
    /// direct model's own id in `model_id` — on both the OpenAI and the
    /// Anthropic inbound protocols.
    #[tokio::test]
    async fn direct_model_requests_record_requested_model() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-direct",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "hi there"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));

        // OpenAI protocol: /v1/chat/completions.
        let chat_req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "model": "my-gpt4",
                    "messages": [{"role": "user", "content": "hi"}]
                })
                .to_string(),
            ))
            .unwrap();
        let resp = run(build_router(state.clone()), chat_req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("chat usage event was never emitted")
            .expect("sender dropped");
        assert_eq!(event.requested_model, "my-gpt4");
        // Direct request: target == requested entry, id unchanged.
        assert_eq!(event.model_id, "model-id-1");
        assert_eq!(event.requested_model_id, "model-id-1");

        // Anthropic protocol: /v1/messages (cross-provider dispatch to
        // the same OpenAI upstream).
        let messages_req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "model": "my-gpt4",
                    "max_tokens": 100,
                    "messages": [{"role": "user", "content": "hi"}]
                })
                .to_string(),
            ))
            .unwrap();
        let resp = run(build_router(state), messages_req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("messages usage event was never emitted")
            .expect("sender dropped");
        assert_eq!(event.requested_model, "my-gpt4");
        assert_eq!(event.model_id, "model-id-1");
        assert_eq!(event.inbound_protocol, "anthropic");
        assert_eq!(event.requested_model_id, "model-id-1");
    }

    #[tokio::test]
    async fn routing_can_retry_and_failover_on_429_when_enabled() {
        let ratelimited_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(429).set_body_string("slow down"))
            .expect(2)
            .mount(&ratelimited_upstream)
            .await;

        let good_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-good",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "429 fallback worked"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1)
            .mount(&good_upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-429", &ratelimited_upstream.uri()));
        snap.provider_keys
            .insert(pk_entry_with_id("pk-good", &good_upstream.uri()));
        snap.models
            .insert(model_entry_with_id("m-429", "primary", "pk-429"));
        snap.models
            .insert(model_entry_with_id("m-good", "secondary", "pk-good"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary", "secondary"],
            Some(1),
            Some(1),
            Some(true),
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let app = build_router(build_state(snap, hub));
        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "429 fallback worked");
    }

    #[tokio::test]
    async fn routing_skips_target_in_runtime_cooldown() {
        let cooled_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-cooled",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "should not be called"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(0)
            .mount(&cooled_upstream)
            .await;

        let good_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-good",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "cooldown skipped"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1)
            .mount(&good_upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-cooled", &cooled_upstream.uri()));
        snap.provider_keys
            .insert(pk_entry_with_id("pk-good", &good_upstream.uri()));
        snap.models
            .insert(model_entry_with_id("m-cooled", "primary", "pk-cooled"));
        snap.models
            .insert(model_entry_with_id("m-good", "secondary", "pk-good"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary", "secondary"],
            None,
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let state = build_state(snap, hub);
        state.runtime_status.mark_cooldown(
            "m-cooled",
            std::time::Duration::from_secs(30),
            "retryable_failure",
        );
        let app = build_router(state);
        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "cooldown skipped");
    }

    #[tokio::test]
    async fn routing_ignores_cooldown_when_it_would_empty_all_candidates() {
        let primary_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-primary",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "cooldown fallback"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1)
            .mount(&primary_upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-primary", &primary_upstream.uri()));
        snap.models
            .insert(model_entry_with_id("m-primary", "primary", "pk-primary"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary"],
            None,
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let state = build_state(snap, hub);
        state.runtime_status.mark_cooldown(
            "m-primary",
            std::time::Duration::from_secs(30),
            "retryable_failure",
        );
        let app = build_router(state);
        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "cooldown fallback");
    }

    #[tokio::test]
    async fn routing_retryable_failure_puts_target_into_cooldown_for_next_request() {
        let flaky_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(502).set_body_string("temporary upstream failure"))
            .expect(1)
            .mount(&flaky_upstream)
            .await;

        let stable_upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-stable",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "stable fallback"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(2)
            .mount(&stable_upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-flaky", &flaky_upstream.uri()));
        snap.provider_keys
            .insert(pk_entry_with_id("pk-stable", &stable_upstream.uri()));
        // Cooldown is opt-in (AISIX-Cloud#1499): the primary has to ask
        // to be taken out of rotation. The subject is that a retryable
        // failure on request 1 keeps it out on request 2.
        let mut flaky = model_entry_with_id("m-flaky", "primary", "pk-flaky");
        flaky.value.cooldown = Some(aisix_core::CooldownConfig {
            enabled: Some(true),
            ..Default::default()
        });
        snap.models.insert(flaky);
        snap.models
            .insert(model_entry_with_id("m-stable", "secondary", "pk-stable"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary", "secondary"],
            Some(0),
            Some(1),
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));

        let state = build_state(snap, hub);
        let app = build_router(state.clone());
        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "first"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            state.runtime_status.status("m-flaky").status,
            RuntimeStatus::Cooldown
        );

        let app = build_router(state);
        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "second"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "stable fallback");
    }

    #[tokio::test]
    async fn routing_to_only_a_missing_target_is_a_configuration_error() {
        // The group's only target isn't in the snapshot, which the caller
        // can do nothing about.
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = AisixSnapshot::new();
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["nonexistent"],
            None,
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));
        // No upstream provider_key needed — the routing target itself
        // is missing so dispatch fails before any provider lookup.

        let app = build_router(build_state(snap, hub));
        let body = serde_json::json!({
            "model": "smart",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[tokio::test]
    async fn ratelimit_response_headers_are_injected_on_success() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot_with_limits(
            "my-gpt4",
            &["my-gpt4"],
            &upstream.uri(),
            serde_json::json!({"rpm": 100, "tpm": 50000}),
        );
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let headers = resp.headers();
        assert!(
            headers.contains_key("x-ratelimit-limit-requests"),
            "missing x-ratelimit-limit-requests"
        );
        assert_eq!(
            headers
                .get("x-ratelimit-limit-requests")
                .and_then(|v| v.to_str().ok()),
            Some("100"),
        );
        assert!(
            headers.contains_key("x-ratelimit-limit-tokens"),
            "missing x-ratelimit-limit-tokens"
        );
        assert_eq!(
            headers
                .get("x-ratelimit-limit-tokens")
                .and_then(|v| v.to_str().ok()),
            Some("50000"),
        );
        // Remaining should be limit - 1 (one request consumed).
        assert_eq!(
            headers
                .get("x-ratelimit-remaining-requests")
                .and_then(|v| v.to_str().ok()),
            Some("99"),
        );
    }

    /// The 429 the customer's client actually receives, through the
    /// whole router rather than the renderer alone: the quota gate's
    /// rejection has to reach `IntoResponse` with its dimension intact.
    /// A unit test on the renderer would still pass if the gate lost
    /// the detail on the way out.
    #[tokio::test]
    async fn ratelimit_429_carries_the_standard_headers_end_to_end() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot_with_limits(
            "my-gpt4",
            &["my-gpt4"],
            &upstream.uri(),
            serde_json::json!({"rpm": 1}),
        );
        let app = build_router(build_state(snap, hub));

        let call = || {
            let app = app.clone();
            async move {
                let body = serde_json::json!({
                    "model": "my-gpt4",
                    "messages": [{"role": "user", "content": "hi"}]
                });
                let req = Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer sk-caller")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap();
                run(app, req).await
            }
        };

        assert_eq!(call().await.status(), StatusCode::OK);

        let resp = call().await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        let headers = resp.headers();
        assert_eq!(
            headers
                .get("x-ratelimit-limit")
                .and_then(|v| v.to_str().ok()),
            Some("1"),
        );
        assert_eq!(
            headers
                .get("x-ratelimit-remaining")
                .and_then(|v| v.to_str().ok()),
            Some("0"),
        );
        assert_eq!(
            headers
                .get("x-ratelimit-scope")
                .and_then(|v| v.to_str().ok()),
            Some("rpm"),
        );
        // Reset and Retry-After are the same delta-seconds count down to
        // the minute boundary, so a client may read either one.
        let reset = headers
            .get("x-ratelimit-reset")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
            .expect("x-ratelimit-reset present and numeric");
        let retry_after = headers
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
            .expect("retry-after present and numeric");
        assert_eq!(reset, retry_after);
        assert!(
            (1..=60).contains(&reset),
            "an rpm window resets within the minute, got {reset}",
        );
    }

    #[tokio::test]
    async fn input_guardrail_block_returns_422_and_skips_upstream() {
        // wiremock that fails the test if it's hit at all.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0) // hard expectation — guardrail must short-circuit
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        seed_guardrail(
            &state.snapshot,
            "g-input-block",
            r#"{"name":"input-guard","kind":"keyword","patterns":[{"kind":"literal","value":"forbidden-token"}]}"#,
        );
        let app = build_router(state);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "say the forbidden-token please"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
        // Per #153, the wire-level `error.message` MUST NOT carry
        // the matched-pattern detail. The previous assertion
        // `.contains("forbidden-token")` pinned the leaky behavior
        // (the literal value of the forbidden pattern showing up
        // in the caller-visible message). Redaction keeps the
        // matched literal in operator logs (`tracing`) only.
        // Per #519 B.4b the message DOES name the guardrail that
        // fired — operator-assigned metadata, not matched content.
        let message = v["error"]["message"].as_str().unwrap();
        assert!(
            !message.contains("forbidden-token"),
            "wire-level error.message must not leak the matched literal; got {message:?}"
        );
        assert_eq!(
            message,
            "request blocked by content policy (guardrail 'input-guard')"
        );
    }

    /// Regression: a guardrail-blocked request must record the resolved
    /// model_id on its telemetry event. Earlier the error path hard-coded
    /// model_id="" for every failure, which left the dashboard /logs
    /// "Guardrail blocks" tab showing an empty model column.
    #[tokio::test]
    async fn input_guardrail_block_records_resolved_model_id_in_telemetry() {
        use aisix_obs::UsageSink;

        // Capturing usage sink — we read the emitted event off the
        // receiver to assert telemetry shape, not just the HTTP response.
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        seed_guardrail(
            &state.snapshot,
            "g-input-block",
            r#"{"name":"input-guard","kind":"keyword","patterns":[{"kind":"literal","value":"forbidden-token"}]}"#,
        );
        let state = state.with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "say the forbidden-token please"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

        // The seeded model_entry uses the literal id "model-id-1"
        // (see lib.rs::model_entry). Pinning the exact value catches
        // regressions where the id silently becomes empty.
        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("sender dropped without sending");
        assert_eq!(event.model_id, "model-id-1");
        assert_eq!(event.status_code, 422);
        assert!(event.guardrail_blocked);
    }

    #[tokio::test]
    async fn output_guardrail_block_returns_422_after_upstream_runs() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-up",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "here is your secret-string"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1) // upstream IS called; guardrail blocks the response
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        seed_guardrail(
            &state.snapshot,
            "g-output-block",
            r#"{"name":"output-guard","kind":"keyword","hook_point":"output","patterns":[{"kind":"literal","value":"secret-string"}]}"#,
        );
        let app = build_router(state);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "anything"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");
        // Per #153, the matched literal from the model's response
        // ("secret-string" — what the upstream returned and the
        // guardrail matched) MUST NOT appear in the caller-visible
        // error envelope. Echoing it would defeat the entire point
        // of an output guardrail: anyone who can trigger the rule
        // could extract the model's forbidden output via the error
        // message. This is the most security-critical assertion
        // for the whole guardrail surface.
        let message = v["error"]["message"].as_str().unwrap();
        assert!(
            !message.contains("secret-string"),
            "output guardrail leaked the matched literal back to the caller; got {message:?}"
        );
        // The full error envelope (any field) must also be clean —
        // future regressions might leak via a different field
        // (param/code) so check the whole serialized blob.
        let blob = serde_json::to_string(&v).unwrap();
        assert!(
            !blob.contains("secret-string"),
            "output guardrail leaked the matched literal in the envelope; got {blob}"
        );
        // #519 B.4b: the redacted message names the guardrail that fired.
        assert_eq!(
            message,
            "response blocked by content policy (guardrail 'output-guard')"
        );
    }

    /// Regression for #226: when an output-content-filter blocks a
    /// response that the upstream already produced, the telemetry event
    /// MUST carry the upstream-billed `prompt_tokens` /
    /// `completion_tokens` instead of zeroing them. Pre-fix the error
    /// path uniformly emitted zeros for every error variant — the
    /// "request never reached the upstream" assumption baked into the
    /// failure-path comment was wrong for the output-block case where
    /// the upstream HAS run and the provider has already charged.
    #[tokio::test]
    async fn output_guardrail_block_records_upstream_usage_in_telemetry() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-blocked-1",
                "model": "gpt-4o-2024-08-06",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "leak the secret-string"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        seed_guardrail(
            &state.snapshot,
            "g-output-block",
            r#"{"name":"output-guard","kind":"keyword","hook_point":"output","patterns":[{"kind":"literal","value":"secret-string"}]}"#,
        );
        let state = state.with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "anything"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("sender dropped without sending");
        // The customer paid the provider for these tokens — telemetry
        // must reflect that, not silently drop them to 0.
        assert_eq!(
            event.prompt_tokens, 11,
            "output-block must preserve the upstream's prompt_tokens"
        );
        assert_eq!(
            event.completion_tokens, 7,
            "output-block must preserve the upstream's completion_tokens"
        );
        assert!(event.guardrail_blocked);
        assert_eq!(event.status_code, 422);
        assert_eq!(event.provider_request_id, "cmpl-blocked-1");
        assert_eq!(event.provider_model_version, "gpt-4o-2024-08-06");
        assert_eq!(event.finish_reason, "stop");
        // cache_status reflects the per-policy gate the request went
        // through; "disabled" here because the test seeds no
        // cache_policy. A regression that drops cache_status on the
        // output-block path would surface as empty-string here.
        assert_eq!(event.cache_status, "disabled");
    }

    /// Regression for ai-gateway#196 audit HIGH-1: streaming chat
    /// telemetry must fire even when the client disconnects mid-
    /// stream. Pre-fix, on_complete lived in a `yield`-following
    /// branch of the async_stream! body that only ran when the
    /// consumer pulled — a dropped consumer (axum aborting the
    /// response future) skipped it entirely, so the customer's
    /// upstream call billed but the gateway recorded zero events.
    /// Post-fix, on_complete fires from a Drop guard so cancellation
    /// still produces a usage_event (with whatever counts were
    /// captured up to disconnect, typically 0 if disconnect beat
    /// the upstream's `usage` chunk).
    #[tokio::test]
    async fn streaming_chat_telemetry_fires_on_client_disconnect() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // Use a slow drip so we can disconnect before [DONE] arrives.
        let sse = "\
data: {\"id\":\"cmpl-cancel-1\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-cancel-1\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-cancel-1\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Read ONE chunk then drop the response body — simulates a
        // client that hung up before the upstream's terminal chunk.
        // The Drop guard inside build_sse_stream must still fire
        // on_complete for this disconnected request.
        let mut body_stream = resp.into_body().into_data_stream();
        let _first = body_stream.next().await;
        drop(body_stream);

        let event = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("usage event was never emitted (Drop guard regression)")
            .expect("sender dropped without sending");
        // The exact token counts depend on how many chunks reached
        // the guard before disconnect — could be 0 (disconnect beat
        // the upstream emission entirely) or more. The contract is
        // simply that an event fires; counts are best-effort. Pin
        // the structural fields to confirm we didn't grab some
        // unrelated event.
        assert_eq!(
            event.status_code, CLIENT_CLOSED_REQUEST,
            "an abandoned stream must be recorded as a client cancel, not as a success"
        );
        // One vocabulary for both shapes of a caller walking away
        // (AISIX-Cloud#1571): the status alone left `error_class` empty
        // here, so a mid-stream abandonment was the only 499 an operator
        // could not filter for by class. The message is what distinguishes
        // it from the head-phase shape.
        assert_eq!(event.error_class, CLIENT_DISCONNECTED_KIND);
        assert_eq!(event.error_message, cancel::CANCELLED_MID_STREAM);
        assert!(!event.guardrail_blocked);
        // And exactly one row. The request-level guard rides the response
        // body to cover the window BEFORE its first poll, where this
        // stream's own guard does not exist yet; one poll is what hands
        // ownership over, so a stream that was read must not be reported
        // twice under two different messages (AISIX-Cloud#1571).
        assert!(
            rx.try_recv().is_err(),
            "the stream's own guard already filed this request — a second row would contradict it",
        );
    }

    /// The counterpart to the test above: a stream the consumer reads to
    /// completion must stay `200`. Without this, the `reached_end` flag
    /// could be wired to something that is never set and every streamed
    /// request would silently be reported as abandoned.
    #[tokio::test]
    async fn streaming_chat_telemetry_reports_200_when_fully_consumed() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"cmpl-full\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-full\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-full\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Drain to the end, the way a client that wants the whole answer does.
        let mut body_stream = resp.into_body().into_data_stream();
        while body_stream.next().await.is_some() {}

        let event = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("sender dropped without sending");
        assert_eq!(
            event.status_code, 200,
            "a fully consumed stream must not be reported as a client cancel"
        );
        // And it is the request's ONLY row. The request-level cancel guard
        // rides the response body to cover the window before its first poll
        // (AISIX-Cloud#1571); a guard that did not stand down once the body
        // was read would file a second, `499` row behind every successful
        // stream — where nothing else about the request looks wrong.
        assert!(
            rx.try_recv().is_err(),
            "a delivered stream filed a second row",
        );
    }

    /// Same contract, but with an output guardrail attached — the shape that
    /// puts an awaiting end-of-stream scan between the upstream's last chunk
    /// and `[DONE]`, and holds the answer back until it passes. A caller that
    /// leaves during that scan is covered by `stream-end-check-disconnect-e2e`.
    #[tokio::test]
    async fn streaming_chat_with_output_guardrail_reports_200_when_fully_consumed() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"cmpl-guard\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-guard\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"all clear\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-guard\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        // The literal never appears in the response above, so the scan runs
        // to completion and allows — the stream is delivered in full.
        seed_guardrail(
            &state.snapshot,
            "g-eos-scan",
            r#"{"name":"eos-scan-guard","kind":"keyword","hook_point":"output","patterns":[{"kind":"literal","value":"never-present-literal"}]}"#,
        );
        let app = build_router(state);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let mut body_stream = resp.into_body().into_data_stream();
        while body_stream.next().await.is_some() {}

        let event = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("sender dropped without sending");
        assert_eq!(
            event.status_code, 200,
            "a fully consumed stream with an output guardrail must not be reported as a cancel"
        );
    }

    const CANCEL_METRIC: &str = "aisix_proxy_client_cancelled_requests_total";

    /// A caller that hangs up before the response head exists must still
    /// leave a trace. Every endpoint logs and meters from the tail of its
    /// own handler, which a cancelled future never reaches — so such a
    /// request used to be absent from the access log, the usage events
    /// AND the metrics simultaneously. That made "the client says it sent
    /// N requests but the gateway only logged M" unaccountable, and it
    /// hid exactly the case operators care about: a caller giving up
    /// during a long time-to-first-token.
    #[tokio::test]
    async fn client_cancel_before_response_head_is_recorded() {
        let upstream = MockServer::builder().start().await;
        // Outlives the patience window below, so the handler is still
        // awaiting the upstream when its future is dropped.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_secs(30))
                    .set_body_json(serde_json::json!({
                        "id": "cmpl-never",
                        "model": "gpt-4o",
                        "choices": []
                    })),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        let metrics = state.metrics.clone();
        let app = build_router(state);

        assert!(!metrics.render().contains(CANCEL_METRIC));

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        // Dropping the in-flight future is precisely what axum does when
        // the client's connection goes away before the handler produced a
        // response head.
        let outcome =
            tokio::time::timeout(std::time::Duration::from_millis(300), app.oneshot(req)).await;
        assert!(
            outcome.is_err(),
            "upstream answered too fast to model a cancel"
        );

        let rendered = metrics.render();
        assert!(
            rendered.contains(CANCEL_METRIC),
            "cancelled request left no metric: {rendered}"
        );
        assert!(
            rendered.contains("endpoint=\"/v1/chat/completions\""),
            "cancel metric lost its endpoint label: {rendered}"
        );
    }

    /// A `499` snapshot the cancel tests below assert against: the caller
    /// walked away, so there are no tokens and no cost, and the vocabulary
    /// is the same one the mid-stream shape uses.
    fn assert_head_phase_cancel(event: &aisix_obs::UsageEvent) {
        assert_eq!(event.status_code, CLIENT_CLOSED_REQUEST, "{event:?}");
        assert_eq!(event.error_class, CLIENT_DISCONNECTED_KIND, "{event:?}");
        assert_eq!(
            event.error_message,
            cancel::CANCELLED_BEFORE_HEAD,
            "{event:?}"
        );
        assert_eq!(event.prompt_tokens, 0);
        assert_eq!(event.completion_tokens, 0);
        // Attributable, or the control plane has nowhere to file the row.
        assert_eq!(event.api_key_id, "key-id-1", "{event:?}");
    }

    /// A routing group pointing at `targets`, keyed so the tests can assert
    /// on the TARGET's Model uuid rather than the group's.
    fn seed_routing_group(group: &str, targets: &[(&str, &str, &str)]) -> AisixSnapshot {
        let snap = AisixSnapshot::new();
        for (model_id, name, api_base) in targets {
            let pk_id = format!("pk-{model_id}");
            snap.provider_keys
                .insert(pk_entry_with_id(&pk_id, api_base));
            snap.models
                .insert(model_entry_with_id(model_id, name, &pk_id));
        }
        let names: Vec<&str> = targets.iter().map(|(_, name, _)| *name).collect();
        snap.models
            .insert(routing_entry(group, "failover", &names, None, None, None));
        snap.apikeys.insert(apikey_entry("sk-caller", &[group]));
        snap
    }

    fn cancellable_chat_request(model: &str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "model": model,
                    "messages": [{"role": "user", "content": "hi"}]
                })
                .to_string(),
            ))
            .unwrap()
    }

    /// Drive `req` and drop the in-flight future part-way — precisely what
    /// axum does when the client's connection goes away before the handler
    /// produced a response head.
    async fn cancel_in_flight(app: Router, req: Request<Body>) {
        let outcome =
            tokio::time::timeout(std::time::Duration::from_millis(400), app.oneshot(req)).await;
        assert!(
            outcome.is_err(),
            "the request completed on its own — this is not modelling a cancel"
        );
    }

    /// The control plane counts a request by its one `attempt_index = 0`
    /// row, so one request's rows, in emission order, must start at 0 and
    /// never repeat or go back.
    fn assert_attempt_indices_increase(events: &[aisix_obs::UsageEvent]) {
        let indices: Vec<u32> = events.iter().map(|e| e.attempt_index).collect();
        assert_eq!(indices.first(), Some(&0), "{indices:?}");
        assert!(
            indices.windows(2).all(|w| w[0] < w[1]),
            "attempt indices must be distinct and increasing: {indices:?}",
        );
        assert!(
            events
                .iter()
                .all(|e| e.attempt_kind != "initial" || e.attempt_index == 0),
            "only the index-0 row may be labelled initial: {events:?}",
        );
    }

    /// An ensemble failure exit's own terminal row follows the panel (and
    /// judge) rows and, speaking for no attempt, names no kind.
    fn assert_ensemble_terminal_row_names_no_kind(events: &[aisix_obs::UsageEvent]) {
        let terminal: Vec<_> = events
            .iter()
            .filter(|e| e.attempt_kind != "panel" && e.attempt_kind != "judge")
            .collect();
        assert_eq!(terminal.len(), 1, "{events:?}");
        assert_eq!(terminal[0].attempt_kind, "", "{events:?}");
        assert_ne!(terminal[0].attempt_index, 0, "{events:?}");
    }

    /// The judge of the two-member council failed upstream: its own
    /// zero-token row, at the panel size, names the judge model and the error.
    fn assert_failed_judge_row(events: &[aisix_obs::UsageEvent]) {
        let judge: Vec<_> = events
            .iter()
            .filter(|e| e.attempt_kind == "judge")
            .collect();
        assert_eq!(judge.len(), 1, "{events:?}");
        let judge = judge[0];
        assert_eq!(judge.attempt_index, 2);
        assert_eq!(judge.attempt_model, "judge-m");
        assert_eq!(judge.model_id, "m-judge");
        assert_eq!(judge.requested_model, "council");
        assert_eq!(judge.status_code, 502);
        assert_eq!(judge.error_class, "upstream_status");
        assert!(
            judge.error_message.contains("judge upstream exploded"),
            "{}",
            judge.error_message
        );
        assert_eq!((judge.prompt_tokens, judge.completion_tokens), (0, 0));
        let terminal = events.last().unwrap();
        assert_eq!(terminal.attempt_index, 3, "{events:?}");
    }

    async fn next_event(
        rx: &mut tokio::sync::mpsc::Receiver<aisix_obs::UsageEvent>,
    ) -> aisix_obs::UsageEvent {
        tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("a cancelled request emitted no usage event")
            .expect("sender dropped without sending")
    }

    /// A cancel that lands BEFORE any target was picked — here during the
    /// input guardrail scan, which runs after the model resolves and before
    /// the dispatch loop.
    ///
    /// The group is what the caller addressed, so it is what
    /// `requested_model` says; `model_id` stays EMPTY, because a routing
    /// group's own uuid prices nothing and writing it there would attribute
    /// spend to a row that has no pricing (the AISIX-Cloud#790 class).
    #[tokio::test]
    async fn head_phase_cancel_before_dispatch_reports_the_group_and_no_model_id() {
        use aisix_obs::UsageSink;

        // The upstream is never reached; the guardrail endpoint is what the
        // request is still waiting on when the caller goes away.
        let upstream = MockServer::builder().start().await;
        let scanner = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_secs(30))
                    .set_body_json(serde_json::json!({})),
            )
            .mount(&scanner)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_routing_group("smart", &[("m-primary", "primary", &upstream.uri())]);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        seed_guardrail(
            &state.snapshot,
            "g-slow-input",
            &format!(
                r#"{{"name":"slow-input","kind":"azure_content_safety_text_moderation","hook_point":"input","endpoint":"{}","api_key":"k"}}"#,
                scanner.uri()
            ),
        );
        let app = build_router(state);

        cancel_in_flight(app, cancellable_chat_request("smart")).await;

        let event = next_event(&mut rx).await;
        assert_head_phase_cancel(&event);
        assert_eq!(event.requested_model, "smart");
        assert_eq!(
            event.model_id, "",
            "the group the caller addressed must never be reported as the model that served",
        );
        assert_eq!(
            event.requested_model_id, "router-smart",
            "the group is still the entry the caller addressed",
        );
        assert_eq!(event.attempt_model, "", "no attempt had begun");
        assert_eq!(event.attempt_kind, "");
        assert_eq!(event.operation, "chat");
        assert!(event.provider_key_id.is_empty());
        assert!(
            rx.try_recv().is_err(),
            "a cancel with no attempts must emit exactly one event",
        );
    }

    /// The same cancel one step later: an attempt is in flight, so the
    /// event names the TARGET it was waiting on — the identity the access
    /// log's `model=` (the group) cannot give, and which is not reachable
    /// by request id anywhere else.
    #[tokio::test]
    async fn head_phase_cancel_mid_attempt_reports_the_target_in_flight() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_secs(30))
                    .set_body_json(serde_json::json!({
                        "id": "cmpl-never", "model": "gpt-4o", "choices": []
                    })),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_routing_group("smart", &[("m-primary", "primary", &upstream.uri())]);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        cancel_in_flight(app, cancellable_chat_request("smart")).await;

        let event = next_event(&mut rx).await;
        assert_head_phase_cancel(&event);
        assert_eq!(event.requested_model, "smart");
        assert_eq!(
            event.model_id, "m-primary",
            "the event must price against the TARGET, not the group",
        );
        assert_eq!(event.attempt_model, "primary");
        assert_eq!(event.attempt_index, 0);
        assert_eq!(event.attempt_kind, "initial");
        assert!(rx.try_recv().is_err(), "one attempt, one event");
    }

    /// A cancel in the middle of a fallback chain. The attempts that had
    /// already failed are the ones `emit_failed_attempts` would have
    /// written — on this path the handler never reaches it, so the guard
    /// does, and the request's whole history survives rather than only its
    /// last moment.
    #[tokio::test]
    async fn head_phase_cancel_keeps_the_attempts_that_already_failed() {
        use aisix_obs::UsageSink;

        let bad = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(502).set_body_string("upstream down"))
            .mount(&bad)
            .await;
        let slow = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_secs(30))
                    .set_body_json(serde_json::json!({
                        "id": "cmpl-never", "model": "gpt-4o", "choices": []
                    })),
            )
            .mount(&slow)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_routing_group(
            "smart",
            &[
                ("m-primary", "primary", &bad.uri()),
                ("m-secondary", "secondary", &slow.uri()),
            ],
        );
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        cancel_in_flight(app, cancellable_chat_request("smart")).await;

        // The failed attempt first, then the request's terminal event —
        // the order the handler's own emitters produce.
        let failed = next_event(&mut rx).await;
        assert_eq!(failed.status_code, 502, "{failed:?}");
        assert_eq!(failed.attempt_index, 0);
        assert_eq!(failed.attempt_kind, "initial");
        assert_eq!(failed.attempt_model, "primary");
        assert_eq!(failed.model_id, "m-primary");
        assert_eq!(failed.error_class, "upstream_status");
        assert_eq!(failed.provider_key_id, "pk-m-primary");

        let terminal = next_event(&mut rx).await;
        assert_head_phase_cancel(&terminal);
        assert_eq!(terminal.attempt_index, 1);
        assert_eq!(terminal.attempt_kind, "fallback");
        assert_eq!(terminal.attempt_model, "secondary");
        assert_eq!(terminal.model_id, "m-secondary");
        assert_eq!(terminal.requested_model, "smart");
        assert!(rx.try_recv().is_err(), "two attempts, two events");
    }

    /// A cancel in the retry backoff between two attempts on the same
    /// target: nothing is in flight and nothing has won, so the terminal
    /// event speaks for no attempt of its own. It must still not repeat
    /// index 0 — the control plane counts a request by its one
    /// `attempt_index = 0` row, and the replayed failed attempt already is
    /// that row.
    #[tokio::test]
    async fn head_phase_cancel_in_retry_backoff_keeps_one_index_zero_row() {
        use aisix_obs::UsageSink;

        let flaky = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(503)
                    // Honoured as the backoff, which outlives the caller.
                    .insert_header("retry-after", "5")
                    .set_body_string("overloaded"),
            )
            .mount(&flaky)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(pk_entry_with_id("pk-m-primary", &flaky.uri()));
        snap.models
            .insert(model_entry_with_id("m-primary", "primary", "pk-m-primary"));
        snap.models.insert(routing_entry(
            "smart",
            "failover",
            &["primary"],
            Some(1),
            None,
            None,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["smart"]));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        cancel_in_flight(app, cancellable_chat_request("smart")).await;

        let failed = next_event(&mut rx).await;
        assert_eq!(failed.error_class, "upstream_status", "{failed:?}");
        assert_eq!(failed.attempt_index, 0);
        assert_eq!(failed.attempt_kind, "initial");

        let terminal = next_event(&mut rx).await;
        assert_head_phase_cancel(&terminal);
        assert_eq!(
            terminal.attempt_index, 1,
            "the terminal event follows the attempt rows already emitted",
        );
        assert_eq!(terminal.model_id, "m-primary");
        assert!(terminal.provider_key_id.is_empty());
        assert!(
            rx.try_recv().is_err(),
            "one attempt plus the terminal event"
        );
    }

    /// A cancel does not only land INSIDE an attempt. Here the winning
    /// attempt has already settled and the handler is in its post-dispatch
    /// work — an output guardrail scan — when the caller goes away.
    ///
    /// There is no attempt to name at that point, but there is very much a
    /// target: the access-log line names it, and so must the row. Clearing
    /// the in-flight marker on settle without keeping the target's identity
    /// put a routing request right back to reporting a `499` that names no
    /// model at all.
    #[tokio::test]
    async fn head_phase_cancel_after_the_winner_settled_still_names_the_target() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-won",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "answered"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(&upstream)
            .await;
        // The upstream answers at once; the OUTPUT scan is what the request
        // is still waiting on when the caller hangs up.
        let scanner = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_secs(30))
                    .set_body_json(serde_json::json!({})),
            )
            .mount(&scanner)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_routing_group("smart", &[("m-primary", "primary", &upstream.uri())]);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        seed_guardrail(
            &state.snapshot,
            "g-slow-output",
            &format!(
                r#"{{"name":"slow-output","kind":"azure_content_safety_text_moderation","hook_point":"output","endpoint":"{}","api_key":"k"}}"#,
                scanner.uri()
            ),
        );
        let app = build_router(state);

        cancel_in_flight(app, cancellable_chat_request("smart")).await;

        let event = next_event(&mut rx).await;
        assert_head_phase_cancel(&event);
        assert_eq!(event.requested_model, "smart");
        assert_eq!(
            event.model_id, "m-primary",
            "a target HAD been selected — the row must not report the request as \
             having reached nothing",
        );
        // The winner's own event is the one the handler never got to write,
        // so nothing of this request carries its index yet and the terminal
        // event can name it in full.
        assert_eq!(event.attempt_model, "primary");
        assert_eq!(event.attempt_index, 0);
        assert_eq!(event.attempt_kind, "initial");
        assert_eq!(event.provider_key_id, "pk-m-primary");
        assert!(
            rx.try_recv().is_err(),
            "the winner succeeded, so it is the only row"
        );
    }

    /// A `499` snapshot for the body phase: the head went out, the caller
    /// never read a byte of it, and the row must still price against the
    /// target that had already answered.
    fn assert_body_phase_cancel(event: &aisix_obs::UsageEvent) {
        assert_eq!(event.status_code, CLIENT_CLOSED_REQUEST, "{event:?}");
        assert_eq!(event.error_class, CLIENT_DISCONNECTED_KIND, "{event:?}");
        assert_eq!(
            event.error_message,
            cancel::CANCELLED_BEFORE_BODY,
            "{event:?}"
        );
        assert_eq!(event.prompt_tokens, 0, "nothing was delivered");
        assert_eq!(event.completion_tokens, 0);
        assert_eq!(event.api_key_id, "key-id-1", "{event:?}");
    }

    /// Hand the response's body straight to `Drop` without polling it once.
    ///
    /// That is what hyper does when the connection goes away between the
    /// head being handed over and the first frame being asked for — the one
    /// window neither the handler (already returned) nor the stream's own
    /// Drop emitter (built on first poll, so not yet in existence) can see.
    /// Driven directly rather than by timing, because the window is
    /// microseconds wide on a real connection.
    fn drop_body_unpolled(response: Response) {
        let (_parts, body) = response.into_parts();
        drop(body);
    }

    /// An SSE upstream that answers at once, for the body-phase tests: the
    /// gateway must reach the point of handing a streaming response back.
    fn sse_chat_response() -> ResponseTemplate {
        ResponseTemplate::new(200)
            .insert_header("content-type", "text/event-stream")
            .set_body_string(
                "\
data: {\"id\":\"cmpl-body\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n\
data: [DONE]\n\n",
            )
    }

    /// The stream a ROUTING group answered with, dropped before its first
    /// poll. Nothing else speaks for this request: the handler returned, so
    /// its own emitters are done, and the stream's `CompleteOnDrop` is
    /// built inside the generator and therefore does not exist yet.
    ///
    /// The row must still name the target that answered — an upstream had
    /// produced a head, so the winner is known and its id is what the
    /// control plane prices against.
    #[tokio::test]
    async fn a_stream_dropped_before_its_first_poll_reports_the_winner() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(sse_chat_response())
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_routing_group("smart", &[("m-primary", "primary", &upstream.uri())]);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        let mut req = cancellable_chat_request("smart");
        *req.body_mut() = Body::from(
            serde_json::json!({
                "model": "smart",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            })
            .to_string(),
        );
        let response = app.oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK, "the head must exist");

        drop_body_unpolled(response);

        let event = next_event(&mut rx).await;
        assert_body_phase_cancel(&event);
        assert_eq!(event.requested_model, "smart");
        assert_eq!(
            event.model_id, "m-primary",
            "the upstream had answered, so the row must name the target it answered from",
        );
        assert_eq!(event.attempt_model, "primary");
        assert_eq!(event.attempt_index, 0);
        assert_eq!(event.attempt_kind, "initial");
        assert_eq!(event.operation, "chat");
        assert!(rx.try_recv().is_err(), "one request, one row");
    }

    /// The request families of a stream dropped before its first poll are
    /// recorded from the cancel guard's `Drop`, outside the request's own
    /// task — and the end-to-end latency rides that same emit. Both of its
    /// sides must survive it: `downstream` for the request, and `upstream`
    /// for the attempt that had already answered, which the guard's
    /// terminal event reports as dispatched.
    #[tokio::test]
    async fn a_stream_dropped_before_its_first_poll_records_both_e2e_sides() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(sse_chat_response())
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_routing_group("smart", &[("m-primary", "primary", &upstream.uri())]);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let metrics = state.metrics.clone();
        let app = build_router(state);

        let mut req = cancellable_chat_request("smart");
        *req.body_mut() = Body::from(
            serde_json::json!({
                "model": "smart",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            })
            .to_string(),
        );
        let response = app.oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        drop_body_unpolled(response);
        assert_body_phase_cancel(&next_event(&mut rx).await);

        let rendered = metrics.render();
        for side in ["downstream", "upstream"] {
            assert!(
                rendered.lines().any(|l| {
                    l.starts_with("aisix_request_e2e_latency_seconds_count{")
                        && l.contains("endpoint=\"/v1/chat/completions\"")
                        && l.contains(&format!("side=\"{side}\""))
                        && l.contains("status_class=\"4xx\"")
                }),
                "no {side} e2e sample for the abandoned stream:\n{rendered}"
            );
        }
    }

    /// The same window on a second family, reached through a different
    /// bridge and a different stream builder: `/v1/messages`. The mechanism
    /// is in the middleware, so every streaming family inherits it — this is
    /// what proves it is not chat-shaped.
    #[tokio::test]
    async fn a_messages_stream_dropped_before_its_first_poll_is_reported_too() {
        use aisix_obs::UsageSink;
        use aisix_provider_anthropic::AnthropicBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(
                        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_01\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-3-5-haiku-20241022\",\"stop_reason\":null,\"usage\":{\"input_tokens\":5,\"output_tokens\":0}}}\n\n",
                    ),
            )
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(matrix_anthropic_pk(&upstream.uri()));
        snap.models.insert(anthropic_model_entry("my-claude"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-claude"]));
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        let req = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "model": "my-claude",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": true
                })
                .to_string(),
            ))
            .unwrap();
        let response = app.oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        drop_body_unpolled(response);

        let event = next_event(&mut rx).await;
        assert_body_phase_cancel(&event);
        assert_eq!(event.requested_model, "my-claude");
        assert_eq!(event.model_id, "model-anthropic-1");
        assert_eq!(event.operation, "messages");
        assert!(rx.try_recv().is_err(), "one request, one row");
    }

    /// A passthrough route relaying an SSE upstream, seeded so the two
    /// tests below can drive the same response two ways.
    async fn passthrough_sse_app() -> (
        Router,
        tokio::sync::mpsc::Receiver<aisix_obs::UsageEvent>,
        MockServer,
        std::sync::Arc<aisix_obs::Metrics>,
    ) {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                "data: {\"hello\":\"world\"}\n\ndata: [DONE]\n\n",
                "text/event-stream",
            ))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        snap.passthrough_routes
            .insert(passthrough_route_entry(&upstream.uri()));
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let metrics = state.metrics.clone();
        (build_router(state), rx, upstream, metrics)
    }

    fn passthrough_sse_request() -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/passthrough/openai/v1/anything")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from("{}"))
            .unwrap()
    }

    /// A relayed stream read to the end files exactly one row, and it is the
    /// route's own `200`.
    ///
    /// This family emits at the stream's natural end — from INSIDE the
    /// generator, on a poll, where the request-level guard cannot see it.
    /// So the guard has to stand down on the fact that the body was read at
    /// all; without that, every delivered passthrough stream would carry a
    /// second `499` row behind it (AISIX-Cloud#1571).
    #[tokio::test]
    async fn a_delivered_relay_stream_files_one_row() {
        let (app, mut rx, _upstream, _metrics) = passthrough_sse_app().await;

        let response = app.oneshot(passthrough_sse_request()).await.unwrap();
        assert_eq!(
            response
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok()),
            Some("text/event-stream"),
            "premise: the relay must be streaming, not buffered",
        );
        let _ = to_bytes(response.into_body(), 65536).await.unwrap();

        let event = next_event(&mut rx).await;
        assert_eq!(event.status_code, 200, "{event:?}");
        assert_eq!(event.operation, "passthrough");
        assert!(
            rx.try_recv().is_err(),
            "a delivered relay stream filed a second row",
        );
    }

    /// The same stream dropped before its first poll. This family builds its
    /// telemetry guard OUTSIDE the generator, so that guard fires here on
    /// its own — and the request-level guard must not add a second row.
    ///
    /// The interlock is `TelemetryBody` dropping the body inside the
    /// request's own attribution cell: that is the only reason an emission
    /// running after the handler, on no task of its own, is visible to the
    /// guard that drops a moment later.
    #[tokio::test]
    async fn an_unpolled_relay_stream_is_filed_once_by_the_route_itself() {
        let (app, mut rx, _upstream, metrics) = passthrough_sse_app().await;

        let response = app.oneshot(passthrough_sse_request()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        drop_body_unpolled(response);

        let event = next_event(&mut rx).await;
        assert_eq!(event.status_code, CLIENT_CLOSED_REQUEST, "{event:?}");
        assert_eq!(event.operation, "passthrough");
        assert!(
            rx.try_recv().is_err(),
            "the route's own stream guard already filed this request — a second row would \
             contradict it",
        );
        // The cancel counter and its line share the guard's branch, so the
        // route's own filing must keep the guard from counting it again.
        assert!(
            !metrics.render().contains(CANCEL_METRIC),
            "a request the route already filed was counted again as a client cancel",
        );
    }

    /// A HOST-matched passthrough route, whose caller keeps the upstream's
    /// own path space — the forward-proxy shape.
    fn host_matched_route_entry(target_url: &str) -> ResourceEntry<aisix_core::PassthroughRoute> {
        let cfg = format!(
            r#"{{
                "name": "forwarded-openai",
                "hosts": ["api.openai.example"],
                "target_url": "{target_url}",
                "provider_key_id": "{PK_ID}"
            }}"#
        );
        let route: aisix_core::PassthroughRoute = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new("route-id-host", route, 1)
    }

    /// A cancelled request on a passthrough route the PATH cannot identify.
    ///
    /// A host-matched route relays the upstream's own path space, so the
    /// caller's path is `/v1/chat/completions` — which normalizes to the
    /// chat label. Reading the surface off that label files the row as an
    /// abandoned chat call carrying no model, under an `operation` a
    /// per-operation figure counts as chat traffic. The route the request
    /// actually matched is what decides, and it says `passthrough` on both
    /// fields, exactly as this family's completed rows do.
    #[tokio::test]
    async fn a_cancelled_host_matched_relay_is_filed_as_passthrough() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_secs(30))
                    .set_body_json(serde_json::json!({})),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        snap.passthrough_routes
            .insert(host_matched_route_entry(&upstream.uri()));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        let req = Request::builder()
            .method("POST")
            // The gateway's own chat path, on someone else's host.
            .uri("/v1/chat/completions")
            .header("host", "api.openai.example")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({"model": "gpt-4o", "messages": []}).to_string(),
            ))
            .unwrap();
        cancel_in_flight(app, req).await;

        let event = next_event(&mut rx).await;
        assert_head_phase_cancel(&event);
        assert_eq!(
            event.operation, "passthrough",
            "the route it matched decides, not the path it arrived on",
        );
        assert_eq!(event.inbound_protocol, "passthrough");
        assert_eq!(event.passthrough_route_name, "forwarded-openai");
        assert_eq!(event.requested_model, "", "this family names no model");
        assert_eq!(event.model_id, "");
    }

    /// The upstream's share of a cancelled relay ends with its body: what an
    /// output guardrail took after that is not the upstream's.
    #[tokio::test]
    async fn a_relay_cancelled_during_its_output_guardrail_times_only_the_upstream() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(path("/v1/things"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"text": "hello"})),
            )
            .mount(&upstream)
            .await;
        Mock::given(path("/moderations"))
            .respond_with(ResponseTemplate::new(200).set_delay(std::time::Duration::from_secs(5)))
            .mount(&upstream)
            .await;
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        snap.passthrough_routes
            .insert(host_matched_route_entry(&upstream.uri()));
        let row: aisix_core::Guardrail = serde_json::from_value(serde_json::json!({
            "name": "slow-output-check",
            "enabled": true,
            "kind": "openai_moderation",
            "hook_point": "output",
            "endpoint": upstream.uri(),
            "api_key": "k",
        }))
        .unwrap();
        seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-slow-output", row, 1));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, Arc::new(Hub::new())).with_usage_sink(UsageSink::new(tx));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/things")
            .header("host", "api.openai.example")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from("{}"))
            .unwrap();
        cancel_in_flight(build_router(state), req).await;

        let event = next_event(&mut rx).await;
        assert_eq!(event.status_code, CLIENT_CLOSED_REQUEST);
        assert!(
            (1..300).contains(&event.upstream_latency_ms),
            "{} ms",
            event.upstream_latency_ms
        );
    }

    /// What only an exporter reads is collected for a request that one of
    /// them records, and for no other.
    #[tokio::test]
    async fn an_unsampled_request_collects_nothing_for_an_exporter() {
        use axum::extract::FromRequestParts as _;

        async fn collected(more: serde_json::Value) -> (bool, Option<u32>, String, bool) {
            let mut row = serde_json::json!({
                "name": "e", "kind": "otlp_http", "endpoint": "http://127.0.0.1:9",
                "content_mode": "full", "content_max_bytes": 4096,
            });
            for (key, value) in more.as_object().unwrap() {
                row[key] = value.clone();
            }
            let snap = AisixSnapshot::new();
            let row = serde_json::from_value(row).unwrap();
            snap.observability_exporters
                .insert(ResourceEntry::new("e", row, 1));
            let state = &build_state(snap, Arc::new(Hub::new()));
            let (seen, found) = tokio::sync::oneshot::channel();
            let handler = |request: Request<Body>| async move {
                let (mut parts, _) = request.into_parts();
                let client = client_ip::ClientContext::from_request_parts(&mut parts, state)
                    .await
                    .unwrap();
                span_facts::note_request(&client, true, || {
                    Some(aisix_obs::GenAiRequestParams {
                        stream: true,
                        seed: Some(7),
                        ..Default::default()
                    })
                });
                let request = client.trace.unwrap().span_facts(None).request.unwrap();
                let _ = seen.send((
                    attribution::sse_request().is_some(),
                    usage_attr::content_cap(&state.snapshot.load()),
                    format!("stream {} seed {:?}", request.stream, request.seed),
                    attribution::handle().unwrap(),
                ));
                Response::builder()
                    .header("content-type", "text/event-stream")
                    .body(Body::empty())
                    .unwrap()
            };
            let request = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .body(Body::empty())
                .unwrap();
            request_id::ensure_request_id(state, request, |request| {
                record_request_telemetry(state, request, handler)
            })
            .await;
            let (sse, cap, request, cell) = found.await.unwrap();
            (sse, cap, request, cell.captures_stream_output())
        }

        let everything = (
            true,
            Some(4096),
            "stream true seed Some(7)".to_owned(),
            true,
        );
        let nothing = (false, None, "stream true seed None".to_owned(), false);
        let debug_until = |expires_at: chrono::DateTime<chrono::Utc>| {
            serde_json::json!({"sample_rate": 0, "sse_debug": {
                "expires_at": expires_at, "conditions": [], "sample_rate": 1,
                "max_requests": 1, "max_bytes": 1024,
            }})
        };
        let (now, hour) = (chrono::Utc::now(), chrono::TimeDelta::hours(1));
        for (exporter, expected) in [
            (serde_json::json!({}), &everything),
            (serde_json::json!({"sample_rate": 1}), &everything),
            (serde_json::json!({"sample_rate": 0}), &nothing),
            (debug_until(now + hour), &everything),
            (debug_until(now - hour), &nothing),
        ] {
            assert_eq!(&collected(exporter.clone()).await, expected, "{exporter}");
        }
    }

    /// Build a guard in its body phase, as the middleware leaves one when a
    /// handler has returned an open-ended body nobody has read yet.
    ///
    /// Driven directly, the way `cancel_guard_stays_silent_during_unwind`
    /// is: both arms below are decisions the guard makes from values no
    /// route in the tree currently combines, and a router-level test would
    /// be answered by one of the other interlocks before reaching them.
    fn body_phase_guard(
        state: &ProxyState,
        method: axum::http::Method,
        endpoint: &'static str,
    ) -> ClientCancelGuard {
        ClientCancelGuard {
            phase: GuardPhase::Body {
                owed: true,
                polled: false,
            },
            state: state.clone(),
            attribution: std::sync::Arc::new(attribution::RequestAttribution::default()),
            endpoint,
            method,
            uri: endpoint.parse().unwrap(),
            request_id: "req-body-phase".to_string(),
            trace: None,
            started: std::time::Instant::now(),
        }
    }

    /// A `HEAD` response's body is dropped unpolled on every such request —
    /// hyper never writes one, whatever the handler built. Counting that as
    /// a client cancel would make the signal fire on a download route's
    /// ordinary size probes, which is what an operator alerts on.
    #[test]
    fn a_head_response_is_never_a_client_cancel() {
        let state = build_state(AisixSnapshot::new(), Arc::new(Hub::new()));
        let probe = state.metrics.clone();

        drop(body_phase_guard(
            &state,
            axum::http::Method::HEAD,
            "/v1/files/:id",
        ));

        assert!(
            !probe.render().contains(CANCEL_METRIC),
            "a HEAD probe was counted as a client cancel: {}",
            probe.render(),
        );
    }

    /// …and a route that files no usage row writes nothing in the body
    /// phase either.
    ///
    /// The line and the counter would be the request's whole record, and it
    /// would be one an operator cannot find in the usage log by its
    /// `request_id` — the exact shape this change exists to remove.
    /// `/v1/videos/:id/content` is the live case: it relays an open-ended
    /// body and was metered by the submission instead.
    #[test]
    fn the_body_phase_is_silent_on_a_route_that_files_no_row() {
        let state = build_state(AisixSnapshot::new(), Arc::new(Hub::new()));
        let probe = state.metrics.clone();

        drop(body_phase_guard(
            &state,
            axum::http::Method::GET,
            "/v1/videos/:id",
        ));

        assert!(
            !probe.render().contains(CANCEL_METRIC),
            "a route with no usage row still reported a cancel: {}",
            probe.render(),
        );

        // Not vacuous: the same guard on a metering route DOES report one.
        drop(body_phase_guard(
            &state,
            axum::http::Method::GET,
            "/v1/files/:id",
        ));
        assert!(
            probe.render().contains(CANCEL_METRIC),
            "the probe cannot detect a cancel at all: {}",
            probe.render(),
        );
    }

    /// One request, one access-log line — on all three ways a streamed
    /// response can end.
    ///
    /// The line and the usage event are meant to give the same picture of a
    /// request, which they cannot do if one request writes two lines under
    /// two statuses. This counts them; what each line SAYS is a separate
    /// question (a streamed request's line is written when the head goes
    /// out, so its status is `200` and its latency is time-to-first-token —
    /// see the `access_log` module docs and AISIX-Cloud#1394).
    #[tokio::test]
    async fn a_streamed_request_writes_exactly_one_access_log_line() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(sse_chat_response())
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_routing_group("smart", &[("m-primary", "primary", &upstream.uri())]);
        let (tx, mut rx) = tokio::sync::mpsc::channel(32);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let metrics = state.metrics.clone();
        let app = build_router(state);

        let streaming_request = || {
            let mut req = cancellable_chat_request("smart");
            *req.body_mut() = Body::from(
                serde_json::json!({
                    "model": "smart",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": true
                })
                .to_string(),
            );
            req
        };

        let endings = crate::test_log::three_stream_endings(app.clone(), streaming_request).await;
        crate::test_log::assert_one_line_per_ending(&endings, "/v1/chat/completions", "key-id-1");
        crate::test_log::assert_latency_is_time_to_first_token(&endings);
        crate::test_log::assert_request_families_follow_the_endings(
            &metrics,
            "/v1/chat/completions",
            true,
        );

        // The line and the row are ONE record of ONE request, so they agree
        // on the outcome down to the sentence. They can only disagree if the
        // line is written somewhere other than the terminal emit — which is
        // exactly what writing it at the handler tail was.
        for (what, line) in [
            ("a delivered stream", &endings.delivered),
            ("a stream abandoned mid-flight", &endings.abandoned),
            ("a stream dropped before its first poll", &endings.unread),
        ] {
            let event = next_event(&mut rx).await;
            assert_eq!(
                u64::from(event.status_code),
                line.status(),
                "{what}: the line and the usage event disagree on the status",
            );
            assert_eq!(
                line.field("error").unwrap_or_default(),
                event.error_message,
                "{what}: the line and the usage event disagree on why",
            );
            assert_eq!(
                line.field("error_class").unwrap_or_default(),
                event.error_class,
                "{what}: the line and the usage event disagree on the class",
            );
        }

        // The two abandoned endings are different phases and say so — the
        // one message an operator reads to tell "left while it was
        // streaming" from "never read a byte of it" apart.
        assert_eq!(
            endings.abandoned.field("error").as_deref(),
            Some(cancel::CANCELLED_MID_STREAM),
        );
        assert_eq!(
            endings.unread.field("error").as_deref(),
            Some(cancel::CANCELLED_BEFORE_BODY),
        );

        // The delivered line carries what only the stream's END knows: the
        // upstream's response id and the token counts. At head time neither
        // existed, which is why the old line had to leave them out.
        assert_eq!(
            endings.delivered.field("provider_request_id").as_deref(),
            Some("cmpl-body"),
        );
        assert!(
            endings.delivered.num("total_tokens").is_some(),
            "a delivered stream's line must carry the counts its event billed",
        );
        // And the target it dispatched to, on every ending — a routing
        // group's own name answers "which member served this" nowhere.
        for (what, line) in [
            ("a delivered stream", &endings.delivered),
            ("a stream abandoned mid-flight", &endings.abandoned),
            ("a stream dropped before its first poll", &endings.unread),
        ] {
            assert_eq!(
                line.field("requested_model").as_deref(),
                Some("smart"),
                "{what}"
            );
            assert_eq!(
                line.field("upstream_model").as_deref(),
                Some("gpt-4o"),
                "{what}: the dispatched target is missing",
            );
            assert!(
                line.field("provider_key_id").is_some(),
                "{what}: the ProviderKey that served is missing",
            );
        }
    }

    /// A relayed speech body the caller never reads. `/v1/audio/speech`
    /// files its usage when the audio ends, from a guard built inside the
    /// relay, so a body dropped before its first poll is the same window
    /// every streaming family has: the request's cancel guard files it,
    /// once, as a body-phase cancel.
    #[tokio::test]
    async fn a_speech_body_left_unread_is_filed_once_as_a_body_phase_cancel() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "audio/mpeg")
                    .set_body_bytes(b"ID3\x03\x00\x00\x00".to_vec()),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-tts", &["my-tts"], &upstream.uri());
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let metrics = state.metrics.clone();
        let app = build_router(state);

        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"my-tts","input":"Hello","voice":"alloy"}"#,
            ))
            .unwrap();
        let response = app.oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            rx.try_recv().is_err(),
            "the handler no longer meters: the audio has not streamed yet",
        );

        drop_body_unpolled(response);

        let event = next_event(&mut rx).await;
        assert_body_phase_cancel(&event);
        assert_eq!(event.operation, "speech");
        assert!(rx.try_recv().is_err(), "one request, one row");
        // The request families count it once, under the same 499: it had a
        // response head, so it is a request — one the caller never read.
        let rendered = metrics.render();
        for family in ["aisix_proxy_requests_total", "aisix_llm_requests_total"] {
            assert_eq!(
                crate::test_log::samples_by_status(&rendered, family, "/v1/audio/speech"),
                std::collections::BTreeMap::from([(CLIENT_CLOSED_REQUEST, 1.0)]),
                "{family}\n{rendered}",
            );
        }
    }

    /// A COMPLETED response whose buffered body the caller never read is
    /// not a cancel: the handler ran to the end and wrote its own row, and
    /// a second `499` beside it would contradict it. (`HEAD` on any
    /// metering GET route takes exactly this path — axum drops the body
    /// unpolled — so this is routine traffic, not an edge case.)
    #[tokio::test]
    async fn an_unread_buffered_response_is_not_reported_as_a_cancel() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string("data: {\"hello\":\"world\"}\n\n"),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        snap.passthrough_routes
            .insert(passthrough_route_entry(&upstream.uri()));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        let req = Request::builder()
            .method("POST")
            .uri("/passthrough/openai/v1/anything")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .header("accept", "text/event-stream")
            .body(Body::from("{}"))
            .unwrap();
        let response = app.oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_ne!(
            response
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok()),
            Some("text/event-stream"),
            "premise: this relay must be BUFFERED — a streamed one takes the other branch",
        );
        drop_body_unpolled(response);

        let event = next_event(&mut rx).await;
        assert_eq!(
            event.status_code, 200,
            "the handler completed — its own row is the request's row",
        );
        assert_eq!(event.operation, "passthrough");
        assert!(
            rx.try_recv().is_err(),
            "the handler already wrote this request's terminal row — the guard must not add a \
             second, contradicting one",
        );
    }

    /// A body that never finishes uploading, so the request is cancelled
    /// before it names a model at all.
    ///
    /// It still files a row. The gate is ATTRIBUTABILITY, not a model: the
    /// `auth` extractor runs before the body one, so the api_key is known,
    /// and the guard writes a `499` access-log line for this request either
    /// way — a line with no row to join it to is the gap AISIX-Cloud#1571
    /// exists to close. The model fields are simply empty, the same shape
    /// the model-less families report.
    #[tokio::test]
    async fn a_cancel_before_the_model_is_named_files_an_attributable_row() {
        use aisix_obs::UsageSink;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://127.0.0.1:1");
        let state = build_state(snap, Arc::new(Hub::new())).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        cancel_in_flight(app, unfinished_upload("Bearer sk-caller")).await;

        let event = next_event(&mut rx).await;
        assert_head_phase_cancel(&event);
        assert_eq!(event.requested_model, "", "no model was ever named");
        assert_eq!(event.model_id, "");
        assert_eq!(event.attempt_model, "");
        assert_eq!(event.operation, "chat");
        assert!(rx.try_recv().is_err(), "one request, one row");
    }

    /// A cancelled request that never authenticated files nothing: there is
    /// no api_key to attribute the row to, and an unauthenticated caller
    /// must not be able to mint usage rows at all. This is the line the
    /// pre-dispatch rejections in `reject.rs` already sit on, and it is now
    /// the only thing the gate checks besides the route — driven directly,
    /// because every unauthenticated route answers before there is anything
    /// to cancel.
    #[tokio::test]
    async fn a_cancel_with_nothing_to_attribute_emits_nothing() {
        use aisix_obs::UsageSink;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://127.0.0.1:1");
        let state = build_state(snap, Arc::new(Hub::new())).with_usage_sink(UsageSink::new(tx));

        cancel::emit(
            &state,
            "/v1/chat/completions",
            "req-anon",
            &attribution::Resolved::default(),
            attribution::CancelContext::default(),
            cancel::Phase::BeforeHead,
            None,
        );

        assert!(
            rx.try_recv().is_err(),
            "an unauthenticated request has nothing to attribute a row to",
        );
    }

    /// A request whose body starts as valid JSON and never finishes, so the
    /// `Json` extractor is still awaiting bytes when the future is dropped.
    fn unfinished_upload(authorization: &str) -> Request<Body> {
        let body = Body::from_stream(async_stream::stream! {
            yield Ok::<_, std::io::Error>(axum::body::Bytes::from_static(b"{\"model\":\"my-"));
            std::future::pending::<()>().await;
            yield Ok(axum::body::Bytes::new());
        });
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", authorization)
            .header("content-type", "application/json")
            .body(body)
            .unwrap()
    }

    /// The single-target families have no attempt loop, so their cancel
    /// event takes its `model_id` from the entry the caller addressed —
    /// which for them IS the target. Embeddings stands for the family;
    /// `surface_for_endpoint`'s census is what keeps the rest in step.
    #[tokio::test]
    async fn head_phase_cancel_on_a_single_target_family_reports_its_model() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_secs(30))
                    .set_body_json(serde_json::json!({"data": [], "model": "gpt-4o"})),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        let req = Request::builder()
            .method("POST")
            .uri("/v1/embeddings")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({"model": "my-gpt4", "input": "hello"}).to_string(),
            ))
            .unwrap();
        cancel_in_flight(app, req).await;

        let event = next_event(&mut rx).await;
        assert_head_phase_cancel(&event);
        assert_eq!(event.requested_model, "my-gpt4");
        assert_eq!(event.model_id, "model-id-1");
        assert_eq!(event.operation, "embeddings");
    }

    /// A passthrough route names no model at all, so the row a cancelled one
    /// files is attributed by the ROUTE. Without that the request appears in
    /// the usage log as an anonymous `499` an operator cannot trace back to
    /// anything they configured.
    #[tokio::test]
    async fn head_phase_cancel_on_a_passthrough_route_reports_the_route() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(std::time::Duration::from_secs(30))
                    .set_body_json(serde_json::json!({})),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        snap.passthrough_routes
            .insert(passthrough_route_entry(&upstream.uri()));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        let req = Request::builder()
            .method("POST")
            .uri("/passthrough/openai/v1/anything")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from("{}"))
            .unwrap();
        cancel_in_flight(app, req).await;

        let event = next_event(&mut rx).await;
        assert_head_phase_cancel(&event);
        assert_eq!(event.operation, "passthrough");
        assert_eq!(
            event.passthrough_route_name, "openai-tunnel",
            "the route is this family's whole attribution",
        );
        assert_eq!(event.requested_model, "", "this family names no model");
        assert_eq!(event.model_id, "");
        assert_eq!(event.attempt_model, "");
        assert!(rx.try_recv().is_err(), "one request, one row");
    }

    /// The guard must stay silent on the happy path. A completed request
    /// is already logged and metered by its own handler; counting it as a
    /// client cancel too would make the new series useless for alerting.
    #[tokio::test]
    async fn completed_request_is_not_counted_as_client_cancel() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-ok",
                "model": "gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        let metrics = state.metrics.clone();
        let app = build_router(state);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let rendered = metrics.render();
        assert!(
            !rendered.contains(CANCEL_METRIC),
            "a completed request was miscounted as a client cancel: {rendered}"
        );
    }

    /// A cancel that lands AFTER the handler parked this request's line but
    /// before it returned writes that line — not a second one beside it.
    ///
    /// The window is real rather than theoretical: a streaming family parks
    /// its line at its tail and chat then awaits once more, peeking the rate
    /// limiter to fill the `x-ratelimit-*` headers. A caller that hangs up
    /// there leaves the guard in its HEAD phase with the line already on the
    /// cell, and both emitters would speak — under the same `499`, with the
    /// same message, so one request would read as two identical ones and a
    /// count of `499` lines would double.
    #[tokio::test]
    async fn a_head_phase_cancel_writes_the_parked_line_instead_of_a_second_one() {
        use aisix_obs::UsageSink;

        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], "http://unused");
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let state = build_state(snap, Arc::new(Hub::new())).with_usage_sink(UsageSink::new(tx));
        let cell = std::sync::Arc::new(attribution::RequestAttribution::default());
        // Tracked, as the telemetry middleware tracks every request: only a
        // tracked cell knows whether its response head went out.
        cell.track(tracing::Span::none());

        // What a streaming handler leaves behind on its way out: the caller
        // it authenticated, its line, and its request-metric samples.
        attribution::sync_scope(&cell, || {
            attribution::note_client(&crate::client_ip::ClientContext::default(), "key-id-1");
            attribution::defer_access_log(
                attribution::PendingAccessLog::new(
                    "POST",
                    "/v1/chat/completions",
                    "req-parked",
                    "key-id-1",
                    std::time::Instant::now(),
                )
                .with_model("openai", "my-gpt4"),
                crate::request_metrics::PendingRequestMetrics::at_stream_end(
                    &state,
                    "/v1/chat/completions",
                    crate::request_metrics::Caller::unattributed(Some("key-id-1")),
                    crate::request_metrics::Upstream::default(),
                    std::time::Instant::now(),
                ),
            );
        });

        let capture = crate::test_log::Capture::install();
        drop(ClientCancelGuard {
            phase: GuardPhase::Head,
            state: state.clone(),
            attribution: cell,
            endpoint: "/v1/chat/completions",
            method: axum::http::Method::POST,
            uri: "/v1/chat/completions".parse().unwrap(),
            request_id: "req-parked".to_string(),
            trace: None,
            started: std::time::Instant::now(),
        });

        let line = capture.only("a head-phase cancel with a parked line");
        assert_eq!(line.status(), u64::from(CLIENT_CLOSED_REQUEST));
        assert_eq!(
            line.field("error_class").as_deref(),
            Some(CLIENT_DISCONNECTED_KIND),
        );
        // The PARKED line is the one that went out — the guard's own names
        // no model, because nothing resolved one into the cell here.
        assert_eq!(
            line.field("requested_model").as_deref(),
            Some("my-gpt4"),
            "the guard wrote its own, thinner line instead of the parked one",
        );
        let event = next_event(&mut rx).await;
        assert_eq!(event.status_code, CLIENT_CLOSED_REQUEST);
        assert_eq!(
            u64::from(event.status_code),
            line.status(),
            "one record, one outcome",
        );
        // No response head went out, so this is a head-phase cancel: the
        // cancel counter speaks for it, the request families do not.
        let rendered = state.metrics.render();
        assert!(
            rendered.contains(CANCEL_METRIC),
            "the cancel counter must count it: {rendered}"
        );
        assert!(
            !rendered.contains("aisix_proxy_requests_total{"),
            "a head-phase cancel reached the request families: {rendered}"
        );
    }

    /// A panicking handler drops the guard mid-unwind still in its head
    /// phase, which looks identical to a cancel from `Drop`'s point of view.
    /// Recording it would invent a client disconnect that never happened and
    /// bury the panic under a benign 499, so the guard must stay silent and
    /// let the panic's own signal stand.
    #[test]
    fn cancel_guard_stays_silent_during_unwind() {
        let state = build_state(AisixSnapshot::new(), Arc::new(Hub::new()));
        let probe = state.metrics.clone();

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = ClientCancelGuard {
                phase: GuardPhase::Head,
                state: state.clone(),
                attribution: std::sync::Arc::new(attribution::RequestAttribution::default()),
                endpoint: "/v1/chat/completions",
                method: axum::http::Method::POST,
                uri: "/v1/chat/completions".parse().unwrap(),
                request_id: "req-unwind".to_string(),
                trace: None,
                started: std::time::Instant::now(),
            };
            panic!("handler blew up");
        }));

        assert!(result.is_err(), "the test's own panic must have unwound");
        assert!(
            !probe.render().contains(CANCEL_METRIC),
            "a panicking handler was miscounted as a client cancel: {}",
            probe.render()
        );
    }

    /// The same through the layers themselves: the panic reaches the server,
    /// and the request is neither left in flight nor counted as a cancel.
    #[tokio::test]
    async fn a_panicking_handler_unwinds_through_the_layers() {
        async fn blow_up() -> &'static str {
            panic!("handler blew up")
        }
        let state = build_state(AisixSnapshot::new(), Arc::new(Hub::new()));
        let routes = Router::new().route("/v1/chat/completions", post(blow_up));
        let router = apply_shared_proxy_layers(routes, &state, 1024).with_state(state.clone());
        let request = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .body(Body::empty())
            .unwrap();

        let result = tokio::spawn(run(router, request)).await;

        assert!(result.is_err_and(|error| error.is_panic()));
        let rendered = state.metrics.render();
        let in_flight: Vec<_> = rendered
            .lines()
            .filter(|line| line.starts_with("aisix_proxy_in_flight_requests{"))
            .collect();
        assert!(
            matches!(in_flight[..], [line] if line.ends_with(" 0")),
            "{in_flight:?}"
        );
        assert!(!rendered.contains(CANCEL_METRIC), "{rendered}");
    }

    /// A mid-stream hang-up is NOT a head-phase cancel. By the time SSE
    /// bytes flow the response head is committed, the handler has already
    /// written its access log, and the per-stream Drop guard emits the
    /// usage event (see `streaming_chat_telemetry_fires_on_client_disconnect`).
    /// Counting it here as well would report one disconnect twice under
    /// two different outcomes.
    #[tokio::test]
    async fn mid_stream_disconnect_is_not_counted_as_head_phase_cancel() {
        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"cmpl-mid\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-mid\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        let metrics = state.metrics.clone();
        let app = build_router(state);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Read one chunk, then hang up mid-stream.
        let mut body_stream = resp.into_body().into_data_stream();
        let _first = body_stream.next().await;
        drop(body_stream);

        let rendered = metrics.render();
        assert!(
            !rendered.contains(CANCEL_METRIC),
            "mid-stream disconnect was double-counted as a head-phase cancel: {rendered}"
        );
    }

    /// Regression for #225: streaming chat must read the terminal SSE
    /// chunk's `usage` block and forward those counts into the
    /// telemetry event. Pre-fix the streaming path captured only
    /// `total_tokens` (for rate-limit accounting) and dropped
    /// `prompt_tokens` / `completion_tokens` — telemetry recorded zero
    /// for every streamed request even though the DP had the real
    /// counts in hand.
    #[tokio::test]
    async fn streaming_chat_telemetry_records_usage_from_terminal_chunk() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        // OpenAI's stream_options.include_usage=true shape: the final
        // delta chunk before [DONE] carries a `usage` block.
        let sse = "\
data: {\"id\":\"cmpl-stream-1\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-stream-1\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-stream-1\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":13,\"completion_tokens\":4,\"total_tokens\":17}}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state);

        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": {"include_usage": true}
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Drain the SSE body so build_sse_stream's on_complete fires.
        // Telemetry emission is wired to that callback; the channel
        // stays empty until the full stream has been consumed.
        let mut body_stream = resp.into_body().into_data_stream();
        while let Some(chunk) = body_stream.next().await {
            let _ = chunk.unwrap();
        }

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("sender dropped without sending");
        assert_eq!(
            event.prompt_tokens, 13,
            "streaming telemetry must capture prompt_tokens from the terminal chunk's usage block"
        );
        assert_eq!(
            event.completion_tokens, 4,
            "streaming telemetry must capture completion_tokens from the terminal chunk"
        );
        assert_eq!(event.status_code, 200);
        assert!(!event.guardrail_blocked);
        assert_eq!(event.provider_request_id, "cmpl-stream-1");
        assert_eq!(event.provider_model_version, "gpt-4o-2024-08-06");
        assert_eq!(event.finish_reason, "stop");
    }

    #[tokio::test]
    async fn budget_exceeded_returns_429() {
        // Upstream chat endpoint must NOT be hit — the budget check
        // fires before dispatch.
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let budget: aisix_core::models::Budget = serde_json::from_value(serde_json::json!({
            "scope": "api_key",
            "scope_ref": "key-id-1",
            "period": "month",
            "exhausted": {"reason": {
                "message": "monthly cap exceeded",
                "scope": "api_key",
                "scope_ref": "key-id-1",
                "limit": "10.00",
                "spent": "10.50",
                "period": "month"
            }}
        }))
        .unwrap();
        snap.budgets.insert(ResourceEntry::new("b-1", budget, 1));
        let state = build_state(snap, hub);

        let app = build_router(state);
        let body = serde_json::json!({
            "model": "my-gpt4",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();

        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        let bytes = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "billing_error");
        assert_eq!(v["error"]["code"], "budget_exceeded");
    }

    // ─── Cross-protocol × upstream matrix ─────────────────────────
    //
    // Closes the gap noted in earlier review: the per-bridge wiremock
    // tests prove each Bridge translates ChatFormat ↔ its wire shape,
    // and the proxy lib tests above prove `/v1/chat/completions` end-
    // to-end against an OpenAi upstream — but the *integration* of an
    // OpenAI-protocol inbound request hitting an Anthropic / Gemini /
    // DeepSeek upstream had zero coverage. These tests pin the full
    // path: client body parser → Hub.get(provider) → Bridge.chat[_stream]
    // → upstream → Bridge response decoder → renderer → wire bytes.

    const MATRIX_ANTHROPIC_PK_ID: &str = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa";
    const MATRIX_GOOGLE_PK_ID: &str = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb";
    const MATRIX_DEEPSEEK_PK_ID: &str = "cccccccc-cccc-cccc-cccc-cccccccccccc";
    const MATRIX_COHERE_PK_ID: &str = "dddddddd-dddd-dddd-dddd-dddddddddddd";

    fn anthropic_model_entry(name: &str) -> ResourceEntry<Model> {
        let cfg = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "anthropic",
                "model_name": "claude-3-5-haiku-20241022",
                "provider_key_id": "{MATRIX_ANTHROPIC_PK_ID}"
            }}"#
        );
        ResourceEntry::new("model-anthropic-1", serde_json::from_str(&cfg).unwrap(), 1)
    }

    fn gemini_model_entry(name: &str) -> ResourceEntry<Model> {
        let cfg = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "google",
                "model_name": "gemini-2.0-flash",
                "provider_key_id": "{MATRIX_GOOGLE_PK_ID}"
            }}"#
        );
        ResourceEntry::new("model-gemini-1", serde_json::from_str(&cfg).unwrap(), 1)
    }

    fn deepseek_model_entry(name: &str) -> ResourceEntry<Model> {
        let cfg = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "deepseek",
                "model_name": "deepseek-chat",
                "provider_key_id": "{MATRIX_DEEPSEEK_PK_ID}"
            }}"#
        );
        ResourceEntry::new("model-deepseek-1", serde_json::from_str(&cfg).unwrap(), 1)
    }

    fn cohere_model_entry(name: &str) -> ResourceEntry<Model> {
        let cfg = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "cohere",
                "model_name": "command-r",
                "provider_key_id": "{MATRIX_COHERE_PK_ID}"
            }}"#
        );
        ResourceEntry::new("model-cohere-1", serde_json::from_str(&cfg).unwrap(), 1)
    }

    fn matrix_pk_entry(
        id: &'static str,
        secret: &str,
        api_base: &str,
        provider: &str,
        adapter: &str,
    ) -> ResourceEntry<aisix_core::ProviderKey> {
        let cfg = format!(
            r#"{{"display_name":"matrix-up","api_key":"{secret}","api_base":"{api_base}","provider":"{provider}","adapter":"{adapter}"}}"#
        );
        let pk: aisix_core::ProviderKey = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new(id, pk, 1)
    }

    fn matrix_anthropic_pk(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        matrix_pk_entry(
            MATRIX_ANTHROPIC_PK_ID,
            "sk-ant-test",
            api_base,
            "anthropic",
            "anthropic",
        )
    }

    fn matrix_gemini_pk(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        matrix_pk_entry(
            MATRIX_GOOGLE_PK_ID,
            "ya29-test",
            api_base,
            "google",
            "openai",
        )
    }

    fn matrix_deepseek_pk(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        matrix_pk_entry(
            MATRIX_DEEPSEEK_PK_ID,
            "sk-deepseek",
            api_base,
            "deepseek",
            "openai",
        )
    }

    fn matrix_cohere_pk(api_base: &str) -> ResourceEntry<aisix_core::ProviderKey> {
        matrix_pk_entry(
            MATRIX_COHERE_PK_ID,
            "cohere-key",
            api_base,
            "cohere",
            "openai",
        )
    }

    /// (OpenAI inbound) × (Anthropic upstream) × (non-streaming).
    /// The most valuable cross-protocol cell — exercises real wire-shape
    /// translation in both directions inside `AnthropicBridge::chat`.
    #[tokio::test]
    async fn matrix_openai_in_anthropic_upstream_non_streaming() {
        use aisix_provider_anthropic::AnthropicBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "sk-ant-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_01",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello from Claude!"}],
                "model": "claude-3-5-haiku-20241022",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 5, "output_tokens": 4}
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(matrix_anthropic_pk(&upstream.uri()));
        snap.models.insert(anthropic_model_entry("my-claude"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-claude"]));
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-claude",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        // OpenAI-shape wire on the way out.
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["choices"][0]["message"]["role"], "assistant");
        assert_eq!(v["choices"][0]["message"]["content"], "Hello from Claude!");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["usage"]["prompt_tokens"], 5);
        assert_eq!(v["usage"]["completion_tokens"], 4);
    }

    /// (OpenAI inbound) × (Anthropic upstream) × (streaming).
    /// Pin the SSE event-stream translation: AnthropicBridge ingests
    /// typed Anthropic events (message_start / content_block_delta /
    /// message_delta / message_stop) and emits flat OpenAI deltas.
    #[tokio::test]
    async fn matrix_openai_in_anthropic_upstream_streaming() {
        use aisix_provider_anthropic::AnthropicBridge;

        let upstream = MockServer::builder().start().await;
        let sse = "\
event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_01\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-3-5-haiku-20241022\",\"stop_reason\":null,\"usage\":{\"input_tokens\":5,\"output_tokens\":0}}}\n\n\
event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hel\"}}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}\n\n\
event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":2}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(matrix_anthropic_pk(&upstream.uri()));
        snap.models.insert(anthropic_model_entry("my-claude"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-claude"]));
        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-claude",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(axum::http::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("text/event-stream"),
        );
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        // OpenAI-shape SSE deltas on the way out.
        assert!(
            body.contains("\"object\":\"chat.completion.chunk\""),
            "missing OpenAI chunk envelope in:\n{body}"
        );
        assert!(body.contains("\"content\":\"hel\""));
        assert!(body.contains("\"content\":\"lo\""));
        assert!(body.contains("\"finish_reason\":\"stop\""));
        assert!(body.contains("data: [DONE]"));
    }

    /// (OpenAI inbound) × (Gemini upstream). Gemini is served by the
    /// `Adapter::Openai` family bridge — cp-api stores the Gemini PK
    /// with `adapter: "openai"` and `api_base` pointing at Google's
    /// `/v1beta/openai` compat endpoint. The integration test pins
    /// that an inbound OpenAI request resolves through the family
    /// bridge and round-trips Gemini's OpenAI-shape response.
    #[tokio::test]
    async fn matrix_openai_in_gemini_upstream_non_streaming() {
        use aisix_core::Adapter;
        use aisix_provider_openai::OpenAiBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-gemini",
                "model": "gemini-2.0-flash",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello from Gemini!"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9}
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(matrix_gemini_pk(&upstream.uri()));
        snap.models.insert(gemini_model_entry("my-gemini"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-gemini"]));
        let hub = Arc::new(Hub::new());
        hub.register_family(Adapter::Openai, Arc::new(OpenAiBridge::new()));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-gemini",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "Hello from Gemini!");
        assert_eq!(v["usage"]["total_tokens"], 9);
    }

    /// (OpenAI inbound) × (DeepSeek upstream). DeepSeek is served by
    /// the `Adapter::Openai` family bridge — cp-api stores the
    /// DeepSeek PK with `adapter: "openai"` and `api_base` pointing
    /// at `https://api.deepseek.com`. The integration test pins
    /// that an inbound OpenAI request resolves through the family
    /// bridge, maps the unsupported `developer` role to `system`,
    /// and round-trips DeepSeek's OpenAI-shape response. DeepSeek's
    /// Chat Completions schema documents system/user/assistant/tool.
    #[tokio::test]
    async fn matrix_openai_in_deepseek_upstream_maps_developer_to_system() {
        use aisix_core::Adapter;
        use aisix_provider_openai::OpenAiBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer sk-deepseek"))
            .and(wiremock::matchers::body_partial_json(serde_json::json!({
                "messages": [
                    {"role": "system", "content": "Follow application instructions"},
                    {"role": "user", "content": "hi"}
                ]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-deepseek",
                "model": "deepseek-chat",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello from DeepSeek!"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 6, "completion_tokens": 7, "total_tokens": 13}
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        snap.provider_keys
            .insert(matrix_deepseek_pk(&upstream.uri()));
        snap.models.insert(deepseek_model_entry("my-deepseek"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-deepseek"]));
        let hub = Arc::new(Hub::new());
        hub.register_family(Adapter::Openai, Arc::new(OpenAiBridge::new()));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-deepseek",
            "messages": [
                {"role": "developer", "content": "Follow application instructions"},
                {"role": "user", "content": "hi"}
            ]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(
            v["choices"][0]["message"]["content"],
            "Hello from DeepSeek!"
        );
        assert_eq!(v["usage"]["total_tokens"], 13);
    }

    /// (OpenAI inbound) × (Cohere chat-compat upstream). Cohere serves
    /// an OpenAI-shape envelope at `/compatibility/v1/chat/completions`
    /// per <https://docs.cohere.com/reference/chat>; cp-api stores the
    /// Cohere PK with `adapter: "openai"` and `api_base` pointing at
    /// `https://api.cohere.com/compatibility/v1`. The integration test
    /// pins that an inbound OpenAI request resolves through the
    /// `Adapter::Openai` family bridge (no specialized "cohere"
    /// registration in this Hub) and round-trips Cohere's OpenAI-shape
    /// response.
    ///
    /// Backfills coverage lost when the #379 clean cut deleted the
    /// `cohere_chat_compat_round_trips_openai_envelope` unit test
    /// (which exercised `OpenAiBridge::with_name("cohere")`, a code
    /// path that no longer exists).
    #[tokio::test]
    async fn matrix_openai_in_cohere_chat_compat_non_streaming() {
        use aisix_core::Adapter;
        use aisix_provider_openai::OpenAiBridge;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/compatibility/v1/chat/completions"))
            .and(header("authorization", "Bearer cohere-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-cohere",
                "model": "command-r",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello from Cohere!"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
            })))
            .mount(&upstream)
            .await;

        let snap = AisixSnapshot::new();
        // PK `api_base` points at the wiremock root the way cp-api's
        // adapter_map points real Cohere PKs at `…/compatibility/v1`.
        snap.provider_keys.insert(matrix_cohere_pk(&upstream.uri()));
        snap.models.insert(cohere_model_entry("my-cohere"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-cohere"]));
        let hub = Arc::new(Hub::new());
        // Family-only registration — NO `register_specialized("cohere", …)`.
        // The whole point of the test is to prove the family bridge
        // serves Cohere chat-compat without a vendor-specific entry.
        hub.register_family(Adapter::Openai, Arc::new(OpenAiBridge::new()));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "my-cohere",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "Hello from Cohere!");
        assert_eq!(v["usage"]["total_tokens"], 7);
    }

    // ---------------------------------------------------------------
    // Ensemble dispatch glue (feat/ensemble-model).
    //
    // The pure fan-out / synthesis logic is covered by the unit tests
    // in `ensemble.rs` with a mock caller. This e2e test exercises the
    // chat.rs wiring end-to-end through the real HTTP handler +
    // ProxyModelCaller + bridge: an ensemble model fans out to two
    // panel members and a judge over real (wiremock) upstreams, and the
    // client receives the judge's synthesized answer rendered under the
    // requested ensemble model name.
    // ---------------------------------------------------------------

    /// A direct OpenAI model with a caller-chosen id + upstream model
    /// name, sharing the single test ProviderKey. Distinct `model_name`
    /// values let the wiremock body-matchers tell panel calls from the
    /// judge call apart.
    fn direct_model_entry(id: &str, name: &str, upstream_model: &str) -> ResourceEntry<Model> {
        let cfg = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "openai",
                "model_name": "{upstream_model}",
                "provider_key_id": "{PK_ID}"
            }}"#
        );
        let model: Model = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new(id, model, 1)
    }

    /// An ensemble model referencing `panel` display names + a `judge`
    /// display name. Carries no provider/model_name of its own.
    fn ensemble_model_entry(
        id: &str,
        name: &str,
        panel: &[&str],
        judge: &str,
    ) -> ResourceEntry<Model> {
        let panel_json = panel
            .iter()
            .map(|m| format!(r#"{{"model":"{m}"}}"#))
            .collect::<Vec<_>>()
            .join(",");
        let cfg = format!(
            r#"{{
                "display_name": "{name}",
                "ensemble": {{
                    "panel": [{panel_json}],
                    "judge": {{"model": "{judge}"}}
                }}
            }}"#
        );
        let model: Model = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new(id, model, 1)
    }

    fn direct_model_entry_rl(
        id: &str,
        name: &str,
        upstream_model: &str,
        rate_limit: serde_json::Value,
    ) -> ResourceEntry<Model> {
        // `retries: 0` — the rate-limit tests that use this helper assert on
        // reservation accounting, and want one upstream call per dispatch.
        // Under the default budget a single mocked failure would be retried
        // into a success and the assertion would test nothing.
        let cfg = format!(
            r#"{{
                "display_name": "{name}",
                "provider": "openai",
                "model_name": "{upstream_model}",
                "provider_key_id": "{PK_ID}",
                "retries": 0,
                "rate_limit": {rate_limit}
            }}"#
        );
        let model: Model = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new(id, model, 1)
    }

    /// #620: a panel member must reserve its OWN model rate limit during
    /// fan-out. A self-ensemble of two copies of a model capped at
    /// `concurrency: 1` can only run one copy at a time, so the second is
    /// dropped and the panel falls below `min_responses` (which defaults to 2
    /// for a two-member panel) → 502. Before the per-target reservation both
    /// copies ran and the request returned 200.
    #[tokio::test]
    async fn ensemble_panel_member_concurrency_limit_enforced_per_target() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = new_snap(&upstream.uri());
        // Panel member capped at one concurrent call.
        snap.models.insert(direct_model_entry_rl(
            "m-capped",
            "capped",
            "panel-upstream",
            serde_json::json!({ "concurrency": 1 }),
        ));
        snap.models
            .insert(direct_model_entry("m-judge", "judge-m", "judge-upstream"));
        // Self-ensemble: the SAME capped model twice → two concurrent calls
        // contend for one concurrency:1 bucket. Default min_responses = 2.
        snap.models.insert(ensemble_model_entry(
            "m-council",
            "council",
            &["capped", "capped"],
            "judge-m",
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app =
            build_router(build_state(snap, hub).with_usage_sink(aisix_obs::UsageSink::new(tx)));

        let body = serde_json::json!({
            "model": "council",
            "messages": [{"role": "user", "content": "what is the best answer?"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        // Only one copy acquires the concurrency:1 slot; the other is dropped,
        // leaving one panel response < min_responses(2) → insufficient panel.
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        // The refused copy's row says the gateway's own limit refused it
        // before any upstream call, as a refused routing attempt's does.
        let events = collect_events(&mut rx).await;
        let refused: Vec<_> = events
            .iter()
            .filter(|e| e.attempt_kind == "panel" && e.status_code != 200)
            .collect();
        assert_eq!(refused.len(), 1, "{events:?}");
        assert_eq!(refused[0].status_code, 429);
        assert_eq!(refused[0].error_class, "rate_limit_exceeded");
        assert_eq!(refused[0].model_id, "m-capped");
        assert_attempt_indices_increase(&events);
    }

    /// #620: the per-member reservation must RELEASE on success (commit), not
    /// leak the slot. Two sequential requests through a single-member panel
    /// whose model is capped at `concurrency: 1` must BOTH succeed — if the
    /// first request leaked the slot, the second would be starved (502).
    #[tokio::test]
    async fn ensemble_panel_member_concurrency_slot_released_after_success() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-judge",
                "model": "judge-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "synthesized final answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37}
            })))
            .with_priority(1)
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = new_snap(&upstream.uri());
        snap.models.insert(direct_model_entry_rl(
            "m-capped",
            "capped",
            "panel-upstream",
            serde_json::json!({ "concurrency": 1 }),
        ));
        snap.models
            .insert(direct_model_entry("m-judge", "judge-m", "judge-upstream"));
        // Single-member panel → min_responses defaults to 1.
        snap.models.insert(ensemble_model_entry(
            "m-council",
            "council",
            &["capped"],
            "judge-m",
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));
        let app = build_router(build_state(snap, hub));

        let make_req = || {
            let body = serde_json::json!({
                "model": "council",
                "messages": [{"role": "user", "content": "what is the best answer?"}]
            });
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        // First request acquires + releases the capped model's only slot.
        assert_eq!(run(app.clone(), make_req()).await.status(), StatusCode::OK);
        // Second request must find the slot free (released on commit).
        assert_eq!(run(app, make_req()).await.status(), StatusCode::OK);
    }

    /// #620: the STREAMING judge bypasses `ProxyModelCaller::call` (it streams
    /// via `build_sse_stream`), so its own rate limit must be reserved on the
    /// streaming path too. With the judge capped at `rpm: 1`, the first streamed
    /// ensemble request consumes the judge's only request slot (200); the second
    /// finds it exhausted and fails before opening the stream (429).
    #[tokio::test]
    async fn ensemble_streaming_judge_rate_limit_enforced() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        let judge_sse = "\
data: {\"id\":\"cmpl-judge\",\"model\":\"judge-upstream\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"final\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-judge\",\"model\":\"judge-upstream\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":7,\"total_tokens\":37}}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(judge_sse),
            )
            .with_priority(1)
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        snap.models
            .insert(direct_model_entry("m-panel-a", "panel-a", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-panel-b", "panel-b", "panel-upstream"));
        let mut judge_key = pk_entry_with_id("pk-judge-limited", &upstream.uri());
        judge_key.value.telemetry_tags.pk_label = Some("judge-credential".into());
        snap.provider_keys.insert(judge_key);
        // Judge capped at one request per minute.
        let mut judge = direct_model_entry_rl(
            "m-judge",
            "judge-m",
            "judge-upstream",
            serde_json::json!({ "rpm": 1 }),
        );
        judge.value.provider_key_id = Some("pk-judge-limited".into());
        snap.models.insert(judge);
        snap.models.insert(ensemble_model_entry(
            "m-council",
            "council",
            &["panel-a", "panel-b"],
            "judge-m",
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        let state = build_state(snap, hub);
        let sink = UsageSink::new(tx).with_metrics((*state.metrics).clone());
        let state = state.with_usage_sink(sink);
        let app = build_router(state.clone());

        let make_req = || {
            let body = serde_json::json!({
                "model": "council",
                "messages": [{"role": "user", "content": "what is the best answer?"}],
                "stream": true
            });
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        // First streamed request consumes the judge's only rpm slot.
        assert_eq!(run(app.clone(), make_req()).await.status(), StatusCode::OK);
        // Second finds the judge rpm exhausted → 429 before the stream opens.
        assert_eq!(
            run(app, make_req()).await.status(),
            StatusCode::TOO_MANY_REQUESTS
        );
        let refused = std::iter::from_fn(|| rx.try_recv().ok())
            .find(|e| e.attempt_kind == "judge" && e.status_code == 429)
            .expect("a local judge refusal row");
        assert_eq!(refused.pk_label, "judge-credential");
        assert!(refused.provider_key_id.is_empty());
        assert!(state.metrics.render().lines().any(|line| {
            line.starts_with("aisix_usage_events_emitted_total{")
                && line.contains("provider_key_id=\"pk-judge-limited\"")
                && line.contains("status=\"429\"")
        }));
    }

    /// #620 (audit M-1): the per-member `commit_tokens` must accrue to the
    /// member's OWN `model:` TPM bucket. Panel member capped at tpm:10 returns
    /// 16 tokens: request 1 succeeds and commits 16 (overshoot allowed for the
    /// in-flight call); request 2's pre-commit sees tpm 16 ≥ 10 and refuses, so
    /// the single-member panel falls below min_responses → 502. If the member's
    /// tokens were never committed (or committed to the wrong bucket), tpm would
    /// stay 0 and request 2 would also succeed.
    #[tokio::test]
    async fn ensemble_panel_member_token_commit_accrues_to_model_bucket() {
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-judge",
                "model": "judge-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "synthesized final answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37}
            })))
            .with_priority(1)
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        // Member's TPM cap (10) is below its per-call token cost (16).
        snap.models.insert(direct_model_entry_rl(
            "m-capped",
            "capped",
            "panel-upstream",
            serde_json::json!({ "tpm": 10 }),
        ));
        snap.models
            .insert(direct_model_entry("m-judge", "judge-m", "judge-upstream"));
        // Single-member panel → min_responses defaults to 1.
        snap.models.insert(ensemble_model_entry(
            "m-council",
            "council",
            &["capped"],
            "judge-m",
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));
        let app = build_router(build_state(snap, hub));

        let make_req = || {
            let body = serde_json::json!({
                "model": "council",
                "messages": [{"role": "user", "content": "what is the best answer?"}]
            });
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        // First request commits the member's 16 tokens to its model: TPM bucket.
        assert_eq!(run(app.clone(), make_req()).await.status(), StatusCode::OK);
        // Second request: the committed 16 now exceeds tpm:10 → member refused →
        // panel below min_responses → 502.
        assert_eq!(run(app, make_req()).await.status(), StatusCode::BAD_GATEWAY);
    }

    /// #620 (audit M-2): a panel member's reservation must RELEASE on a bridge
    /// ERROR (not just on commit). The member is capped at concurrency:1 and the
    /// upstream 503s on the first call: request 1's member fails (panel < min →
    /// 502), and its reservation must drop, freeing the slot. Request 2 (upstream
    /// 200) must then acquire the slot and succeed. A leaked slot would starve
    /// request 2 → 502.
    #[tokio::test]
    async fn ensemble_panel_member_reservation_released_on_bridge_error() {
        let upstream = MockServer::builder().start().await;
        // First panel call fails (503), one time only.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(503))
            .up_to_n_times(1)
            .with_priority(1)
            .mount(&upstream)
            .await;
        // Judge synthesis (only reached on the successful second request).
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-judge",
                "model": "judge-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "synthesized final answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37}
            })))
            .with_priority(2)
            .mount(&upstream)
            .await;
        // Panel candidate (the second request's panel call, after the 503 is spent).
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(3)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        snap.models.insert(direct_model_entry_rl(
            "m-capped",
            "capped",
            "panel-upstream",
            serde_json::json!({ "concurrency": 1 }),
        ));
        snap.models
            .insert(direct_model_entry("m-judge", "judge-m", "judge-upstream"));
        snap.models.insert(ensemble_model_entry(
            "m-council",
            "council",
            &["capped"],
            "judge-m",
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));
        let app = build_router(build_state(snap, hub));

        let make_req = || {
            let body = serde_json::json!({
                "model": "council",
                "messages": [{"role": "user", "content": "what is the best answer?"}]
            });
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        // Request 1: the member's upstream 503s → member fails → panel below
        // min_responses → 502. Its concurrency:1 slot must be released on drop.
        assert_eq!(
            run(app.clone(), make_req()).await.status(),
            StatusCode::BAD_GATEWAY
        );
        // Request 2: upstream now 200. The slot is free (released on the prior
        // error), so the member succeeds and the ensemble synthesizes → 200.
        assert_eq!(run(app, make_req()).await.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn ensemble_fans_out_to_panel_and_returns_judge_synthesis() {
        let upstream = MockServer::builder().start().await;
        // Judge synthesis call — its prompt embeds the neutrally-labeled
        // candidate answers ("Answer 1:"). Highest priority so it wins
        // over the catch-all panel mock for the judge request only.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-judge",
                "model": "judge-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "synthesized final answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37}
            })))
            .with_priority(1)
            .mount(&upstream)
            .await;
        // Panel members — catch-all for any chat call that isn't the judge.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = new_snap(&upstream.uri());
        snap.models
            .insert(direct_model_entry("m-panel-a", "panel-a", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-panel-b", "panel-b", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-judge", "judge-m", "judge-upstream"));
        snap.models.insert(ensemble_model_entry(
            "m-council",
            "council",
            &["panel-a", "panel-b"],
            "judge-m",
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "council",
            "messages": [{"role": "user", "content": "what is the best answer?"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        // The client sees the JUDGE's synthesized answer, not a panel one.
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(
            v["choices"][0]["message"]["content"],
            "synthesized final answer"
        );
        // Rendered under the requested ensemble model name — never the
        // judge's upstream model id (no provider/model leakage).
        assert_eq!(v["model"], "council");
        // #614: client-facing usage is the AGGREGATE of every panel member
        // plus the judge, not the judge's alone — so the caller sees the full
        // fan-out cost. Here: two panel members at total_tokens=16 each (32)
        // plus the judge's 37 = 69.
        assert_eq!(v["usage"]["total_tokens"], 69);
    }

    /// Tool-using requests can't be fanned out coherently across a panel,
    /// so the ensemble path rejects them with a 400 before any upstream
    /// call. `tools` is a flattened key in the request body.
    #[tokio::test]
    async fn ensemble_rejects_tool_requests_with_400() {
        let upstream = MockServer::builder().start().await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = new_snap(&upstream.uri());
        snap.models
            .insert(direct_model_entry("m-panel-a", "panel-a", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-judge", "judge-m", "judge-upstream"));
        snap.models.insert(ensemble_model_entry(
            "m-council",
            "council",
            &["panel-a"],
            "judge-m",
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "council",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "type": "function",
                "function": {"name": "get_weather", "parameters": {}}
            }]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// Streaming ensemble (OPTION A): the panel runs non-streaming (buffered
    /// to synthesize) and ONLY the judge's tokens are streamed back as SSE.
    /// The client must receive the judge's synthesized content + a `[DONE]`
    /// sentinel, every chunk re-stamped under the requested ensemble model
    /// name ("council") — never an upstream id. Telemetry must emit one event
    /// per panel member + one judge event, all sharing the same request_id.
    #[tokio::test]
    async fn ensemble_streams_judge_synthesis() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        // Judge synthesis call (matched by its "Answer 1:" prompt) streams its
        // answer back as SSE — this is the leg the gateway now streams to the
        // client. The terminal chunk carries the judge's usage block.
        let judge_sse = "\
data: {\"id\":\"cmpl-judge\",\"model\":\"judge-upstream\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-judge\",\"model\":\"judge-upstream\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"synthesized final answer\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-judge\",\"model\":\"judge-upstream\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":7,\"total_tokens\":37}}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(judge_sse),
            )
            .with_priority(1)
            .mount(&upstream)
            .await;
        // Panel members — catch-all, NON-streaming JSON (the executor buffers
        // these to build the judge prompt).
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = new_snap(&upstream.uri());
        snap.models
            .insert(direct_model_entry("m-panel-a", "panel-a", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-panel-b", "panel-b", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-judge", "judge-m", "judge-upstream"));
        snap.models.insert(ensemble_model_entry(
            "m-council",
            "council",
            &["panel-a", "panel-b"],
            "judge-m",
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_router(build_state(snap, hub).with_usage_sink(UsageSink::new(tx)));

        let body = serde_json::json!({
            "model": "council",
            "messages": [{"role": "user", "content": "what is the best answer?"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .contains("text/event-stream"));

        // Drain + decode the SSE body. Assert the judge's content streamed
        // through, a [DONE] sentinel terminates it, and every data chunk is
        // re-stamped under "council" (no upstream id leakage).
        let mut body_stream = resp.into_body().into_data_stream();
        let mut decoder = SseDecoder::new();
        let mut events = Vec::new();
        while let Some(chunk) = body_stream.next().await {
            events.extend(decoder.feed(chunk.unwrap().as_ref()).unwrap());
        }
        assert!(events.contains(&SseEvent::Done), "missing [DONE] sentinel");
        let data: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                SseEvent::Data(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let joined = data.join("\n");
        assert!(
            joined.contains("synthesized final answer"),
            "client must receive the judge's synthesized content; got: {joined}"
        );
        // Every chunk's `model` is the ensemble alias, never the judge upstream.
        for d in &data {
            let v: serde_json::Value = serde_json::from_str(d).unwrap();
            assert_eq!(
                v["model"], "council",
                "streamed chunk must be re-stamped under the ensemble model name"
            );
            assert_ne!(v["model"], "judge-upstream");
        }

        // Telemetry (emitted from on_complete once the stream is drained):
        // two panel events + one judge event, all sharing one request_id.
        let mut usage = Vec::new();
        while let Ok(Some(ev)) =
            tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv()).await
        {
            usage.push(ev);
            if usage.len() == 3 {
                break;
            }
        }
        assert_eq!(
            usage.len(),
            3,
            "expected 3 usage events (2 panel + 1 judge); got {}",
            usage.len()
        );
        let panel_events: Vec<_> = usage.iter().filter(|e| e.attempt_kind == "panel").collect();
        let judge_events: Vec<_> = usage.iter().filter(|e| e.attempt_kind == "judge").collect();
        assert_eq!(panel_events.len(), 2, "both panel members must emit");
        assert_eq!(judge_events.len(), 1, "the judge must emit one event");
        let rid = usage[0].request_id.clone();
        assert!(
            !rid.is_empty() && usage.iter().all(|e| e.request_id == rid),
            "all sub-call events share the request_id (trace key)"
        );
        // The judge event carries the streamed terminal-chunk usage.
        assert_eq!(judge_events[0].prompt_tokens, 30);
        assert_eq!(judge_events[0].completion_tokens, 7);
    }

    /// #614: a STREAMING ensemble's client-facing terminal usage frame (sent
    /// when the client asked for `stream_options.include_usage`) is the
    /// panel+judge AGGREGATE, not the judge's alone — matching the
    /// non-streaming path. Here: two panel members at total_tokens=16 each
    /// (prompt 5 / completion 11) + the judge's streamed 37 (prompt 30 /
    /// completion 7) ⇒ total 69, prompt 40, completion 29.
    #[tokio::test]
    async fn ensemble_streaming_usage_frame_is_panel_judge_aggregate() {
        let upstream = MockServer::builder().start().await;
        let judge_sse = "\
data: {\"id\":\"cmpl-judge\",\"model\":\"judge-upstream\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"synthesized final answer\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-judge\",\"model\":\"judge-upstream\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":7,\"total_tokens\":37}}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(judge_sse),
            )
            .with_priority(1)
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        snap.models
            .insert(direct_model_entry("m-panel-a", "panel-a", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-panel-b", "panel-b", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-judge", "judge-m", "judge-upstream"));
        snap.models.insert(ensemble_model_entry(
            "m-council",
            "council",
            &["panel-a", "panel-b"],
            "judge-m",
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "council",
            "messages": [{"role": "user", "content": "what is the best answer?"}],
            "stream": true,
            "stream_options": {"include_usage": true}
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let mut body_stream = resp.into_body().into_data_stream();
        let mut decoder = SseDecoder::new();
        let mut events = Vec::new();
        while let Some(chunk) = body_stream.next().await {
            events.extend(decoder.feed(chunk.unwrap().as_ref()).unwrap());
        }
        // The client asked for usage, so exactly one terminal usage-bearing
        // frame must reach it — carrying the aggregate, re-stamped under the
        // ensemble alias (never the judge upstream id).
        // Collect ALL usage-bearing frames: the client must receive EXACTLY
        // one (the panel sum is folded once). More than one would mean the
        // base_usage fold ran per-chunk against a multi-emit judge (#617).
        let usage_frames: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                SseEvent::Data(s) => serde_json::from_str::<serde_json::Value>(s).ok(),
                _ => None,
            })
            .filter(|v| !v["usage"].is_null())
            .collect();
        assert_eq!(
            usage_frames.len(),
            1,
            "client must receive exactly one usage frame (panel sum folded once)"
        );
        let usage_frame = &usage_frames[0];
        assert_eq!(
            usage_frame["usage"]["total_tokens"], 69,
            "aggregate total = 2*16 panel + 37 judge"
        );
        assert_eq!(
            usage_frame["usage"]["prompt_tokens"], 40,
            "aggregate prompt = 5 + 5 + 30"
        );
        assert_eq!(
            usage_frame["usage"]["completion_tokens"], 29,
            "aggregate completion = 11 + 11 + 7"
        );
        assert_eq!(usage_frame["model"], "council");
    }

    /// Streaming ensemble, judge connect failure: the panel members all
    /// succeed (and are billed) but the judge upstream returns a hard error
    /// on the streaming connect. The panel's usage events must STILL fire —
    /// every panel member round-tripped an upstream, exactly like the
    /// non-streaming judge-failure path.
    #[tokio::test]
    async fn ensemble_streaming_judge_connect_failure_still_bills_panel() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        // Judge synthesis call (matched by "Answer 1:") → 500 on connect. A
        // non-2xx upstream status surfaces as a connect-time error from
        // `chat_stream`, so the gateway never commits a 200 to the client.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(ResponseTemplate::new(500).set_body_json(serde_json::json!({
                "error": {"message": "judge upstream exploded", "type": "server_error"}
            })))
            .with_priority(1)
            .mount(&upstream)
            .await;
        // Panel members → 200 (catch-all). Both survive, so min_responses is
        // met and the run proceeds to the (failing) judge connect.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        seed_two_member_council(&snap);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_router(build_state(snap, hub).with_usage_sink(UsageSink::new(tx)));

        let body = serde_json::json!({
            "model": "council",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        // Judge 5xx collapses to 502 for the client (connect failed before any
        // SSE byte was committed).
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        // Both panel members already hit upstream and were billed, so their
        // usage events must still fire. The judge produced no response → no
        // judge event.
        let mut events = Vec::new();
        while let Ok(Some(ev)) =
            tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv()).await
        {
            events.push(ev);
        }
        let panel_events: Vec<_> = events
            .iter()
            .filter(|e| e.attempt_kind == "panel")
            .collect();
        assert_eq!(
            panel_events.len(),
            2,
            "both billed panel members must emit a usage event; got {} events total",
            events.len()
        );
        assert!(
            panel_events
                .iter()
                .all(|e| e.prompt_tokens == 5 && e.completion_tokens == 11),
            "panel events must carry the panel call's own tokens"
        );
        // The failed judge connect is a sub-call of its own.
        assert_failed_judge_row(&events);
        assert_attempt_indices_increase(&events);
        assert_ensemble_terminal_row_names_no_kind(&events);
    }

    /// A streaming ensemble whose body is dropped before its first poll: the
    /// panel had already round-tripped its upstreams, so its rows are owed
    /// beside the 499 row, which follows them.
    #[tokio::test]
    async fn ensemble_stream_dropped_before_its_first_poll_still_emits_the_panel() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        let judge_sse = "\
data: {\"id\":\"cmpl-judge\",\"model\":\"judge-upstream\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"synthesized final answer\"},\"finish_reason\":null}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(judge_sse),
            )
            .with_priority(1)
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        seed_council_with_a_tpm_cap(&snap);
        snap.provider_keys
            .insert(pk_entry_with_id("pk-stream-judge", &upstream.uri()));
        let mut judge = direct_model_entry("m-judge", "judge-m", "judge-upstream");
        judge.value.provider_key_id = Some("pk-stream-judge".into());
        snap.models.insert(judge);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "model": "council",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": true
                })
                .to_string(),
            ))
            .unwrap();
        let response = app.clone().oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK, "the head must exist");
        drop_body_unpolled(response);

        let mut events = Vec::new();
        while let Ok(Some(ev)) =
            tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv()).await
        {
            events.push(ev);
        }
        assert_eq!(
            events.len(),
            3,
            "two panel rows and the 499 row: {events:?}"
        );
        assert!(
            events[..2].iter().all(|e| e.attempt_kind == "panel"
                && e.prompt_tokens == 5
                && e.completion_tokens == 11),
            "{events:?}"
        );
        assert_eq!(events[2].status_code, CLIENT_CLOSED_REQUEST, "{events:?}");
        assert_eq!(events[2].error_message, cancel::CANCELLED_BEFORE_BODY);
        assert_eq!(events[2].attempt_kind, "", "{events:?}");
        assert_eq!(events[2].provider_key_id, "pk-stream-judge");
        assert_attempt_indices_increase(&events);
        assert_council_charged(&state, app, 32).await;
    }

    /// A streaming ensemble cancelled while its judge connects: the panel had
    /// already round-tripped its upstreams, so its rows are owed beside the
    /// 499 row, which follows them.
    #[tokio::test]
    async fn ensemble_stream_cancelled_while_the_judge_connects_still_emits_the_panel() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string("data: [DONE]\n\n")
                    .set_delay(std::time::Duration::from_secs(5)),
            )
            .with_priority(1)
            .mount(&upstream)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        seed_council_with_a_tpm_cap(&snap);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state.clone());

        let mut req = cancellable_chat_request("council");
        *req.body_mut() = Body::from(
            serde_json::json!({
                "model": "council",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            })
            .to_string(),
        );
        cancel_in_flight(app.clone(), req).await;

        let mut events = Vec::new();
        while let Ok(Some(ev)) =
            tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv()).await
        {
            events.push(ev);
        }
        assert_eq!(
            events.len(),
            3,
            "two panel rows and the 499 row: {events:?}"
        );
        assert!(
            events[..2].iter().all(|e| e.attempt_kind == "panel"
                && e.prompt_tokens == 5
                && e.completion_tokens == 11),
            "{events:?}"
        );
        assert_eq!(events[2].status_code, CLIENT_CLOSED_REQUEST, "{events:?}");
        assert_eq!(events[2].error_message, cancel::CANCELLED_BEFORE_HEAD);
        assert_eq!(events[2].attempt_kind, "", "{events:?}");
        assert_attempt_indices_increase(&events);
        assert_council_charged(&state, app, 32).await;
    }

    /// A 2-member council whose caller key is capped at 10 tokens a minute,
    /// below what one panel member costs (16), so whether an abandoned
    /// request charged the key shows in the next request's admission.
    fn seed_council_with_a_tpm_cap(snap: &AisixSnapshot) {
        seed_two_member_council(snap);
        snap.apikeys.insert(apikey_entry_with_limits(
            "sk-caller",
            &["council"],
            Some(serde_json::json!({"tpm": 10})),
        ));
    }

    /// An abandoned council request charged its returned sub-calls'
    /// `tokens`: to the caller key's rate limit (the next request is refused
    /// at admission) and to the request-level token families under the
    /// ensemble alias.
    async fn assert_council_charged(state: &ProxyState, app: Router, tokens: u64) {
        let scrape = state.metrics.render();
        let consumed = scrape
            .lines()
            .find(|l| {
                l.starts_with("aisix_tokens_consumed_total{")
                    && l.contains(r#"provider="ensemble""#)
                    && l.contains(r#"model="council""#)
            })
            .and_then(|l| l.rsplit(' ').next())
            .and_then(|v| v.parse::<u64>().ok());
        assert_eq!(consumed, Some(tokens), "{scrape}");
        let next = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            app.oneshot(cancellable_chat_request("council")),
        )
        .await
        .expect("the next request must be refused at admission, not dispatched")
        .unwrap();
        assert_eq!(next.status(), StatusCode::TOO_MANY_REQUESTS);
    }

    /// Mount a council upstream whose judge never answers in time (and,
    /// with `slow_panel_b`, whose second panel member does not either), so a
    /// request can be cancelled with only part of the ensemble returned.
    async fn mount_council_with_a_slow_tail(upstream: &MockServer, slow_panel_b: bool) {
        let slow = ResponseTemplate::new(200)
            .set_body_json(serde_json::json!({
                "id": "cmpl-slow",
                "model": "judge-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "too late"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37}
            }))
            .set_delay(std::time::Duration::from_secs(5));
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(slow.clone())
            .with_priority(1)
            .mount(upstream)
            .await;
        if slow_panel_b {
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .and(wiremock::matchers::body_string_contains("slow-upstream"))
                .respond_with(slow)
                .with_priority(1)
                .mount(upstream)
                .await;
        }
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(upstream)
            .await;
    }

    async fn collect_events(
        rx: &mut tokio::sync::mpsc::Receiver<aisix_obs::UsageEvent>,
    ) -> Vec<aisix_obs::UsageEvent> {
        let mut events = Vec::new();
        while let Ok(Some(ev)) =
            tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv()).await
        {
            events.push(ev);
        }
        events
    }

    #[tokio::test]
    async fn ensemble_buffered_timeouts_keep_each_responding_provider_key() {
        use axum::response::IntoResponse;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_url = format!("http://{}", listener.local_addr().unwrap());
        let (judge_auth_tx, mut judge_auth_rx) = tokio::sync::mpsc::unbounded_channel();
        let upstream = Router::new().route(
            "/chat/completions",
            axum::routing::post(
                move |headers: axum::http::HeaderMap, axum::Json(body): axum::Json<serde_json::Value>| {
                    let judge_auth_tx = judge_auth_tx.clone();
                    async move {
                        match body["model"].as_str().unwrap() {
                            "pending-panel" => std::future::pending().await,
                            "stalled-panel" | "judge" => {
                                if body["model"] == "judge" {
                                    judge_auth_tx.send(headers["authorization"].clone()).unwrap();
                                }
                                let first_chunk = Ok::<_, std::convert::Infallible>(
                                    bytes::Bytes::from_static(b"{"),
                                );
                                let partial_body = futures::stream::iter([first_chunk])
                                    .chain(futures::stream::pending());
                                (
                                    [("content-type", "application/json")],
                                    Body::from_stream(partial_body),
                                ).into_response()
                            }
                            "answered-panel" => axum::Json(serde_json::json!({
                                "id": "cmpl-panel",
                                "model": "answered-panel",
                                "choices": [{
                                    "index": 0,
                                    "message": {"role": "assistant", "content": "candidate answer"},
                                    "finish_reason": "stop"
                                }],
                                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
                            })).into_response(),
                            model => panic!("unexpected upstream model: {model}"),
                        }
                    }
                },
            ),
        );
        let upstream = tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = AisixSnapshot::new();
        for model in ["answered-panel", "stalled-panel", "pending-panel", "judge"] {
            let key_id = format!("pk-{model}");
            let mut key = pk_entry_with_id(&key_id, &upstream_url);
            key.value.telemetry_tags.pk_label = Some(model.into());
            if model == "judge" {
                key.value.request = Some(
                    serde_json::from_value(serde_json::json!({
                        "forward_client_headers": ["authorization"]
                    }))
                    .unwrap(),
                );
            }
            snap.provider_keys.insert(key);
            let mut entry = direct_model_entry(model, model, model);
            entry.value.provider_key_id = Some(key_id);
            snap.models.insert(entry);
        }
        let mut council = ensemble_model_entry_min(
            "m-council",
            "council",
            &["answered-panel", "stalled-panel", "pending-panel"],
            "judge",
            1,
        );
        council.value.ensemble.as_mut().unwrap().timeout_ms = Some(500);
        snap.models.insert(council);
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app =
            build_router(build_state(snap, hub).with_usage_sink(aisix_obs::UsageSink::new(tx)));

        for (caller_auth, expected_auth, judge_key_id) in [
            (None, "Bearer sk-upstream", "pk-judge"),
            (Some("Bearer caller-upstream"), "Bearer caller-upstream", ""),
        ] {
            let mut req = cancellable_chat_request("council");
            let headers = req.headers_mut();
            headers.insert("x-aisix-api-key", "sk-caller".parse().unwrap());
            headers.remove("authorization");
            if let Some(caller_auth) = caller_auth {
                headers.insert("authorization", caller_auth.parse().unwrap());
            }
            let response = run(app.clone(), req).await;
            assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
            assert_eq!(judge_auth_rx.try_recv().unwrap(), expected_auth);
            let events: Vec<_> = std::iter::from_fn(|| rx.try_recv().ok()).collect();
            let timeouts: Vec<_> = events
                .iter()
                .filter(|e| {
                    matches!(e.attempt_kind.as_str(), "panel" | "judge")
                        && e.error_class == "timeout"
                })
                .map(|e| {
                    (
                        e.attempt_model.as_str(),
                        e.status_code,
                        e.pk_label.as_str(),
                        e.provider_key_id.as_str(),
                    )
                })
                .collect();
            assert_eq!(
                timeouts,
                [
                    ("stalled-panel", 504, "stalled-panel", "pk-stalled-panel"),
                    ("pending-panel", 504, "pending-panel", ""),
                    ("judge", 504, "judge", judge_key_id),
                ]
            );
        }
        upstream.abort();
    }

    /// A non-streaming ensemble cancelled while its judge runs: both panel
    /// members had answered, so their rows are owed ahead of the 499 row and
    /// their tokens are charged as the completed run would have charged them.
    #[tokio::test]
    async fn ensemble_cancelled_while_the_judge_runs_emits_and_charges_the_panel() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        mount_council_with_a_slow_tail(&upstream, false).await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        seed_council_with_a_tpm_cap(&snap);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state.clone());

        cancel_in_flight(app.clone(), cancellable_chat_request("council")).await;

        let events = collect_events(&mut rx).await;
        assert_eq!(
            events.len(),
            3,
            "two panel rows and the 499 row: {events:?}"
        );
        assert!(
            events[..2].iter().all(|e| e.attempt_kind == "panel"
                && e.status_code == 200
                && e.prompt_tokens == 5
                && e.completion_tokens == 11),
            "{events:?}"
        );
        assert_eq!(events[2].status_code, CLIENT_CLOSED_REQUEST, "{events:?}");
        assert_eq!(events[2].error_message, cancel::CANCELLED_BEFORE_HEAD);
        assert_attempt_indices_increase(&events);
        assert_council_charged(&state, app, 32).await;
    }

    /// A non-streaming ensemble cancelled while one panel member is still
    /// out: the member that already answered is owed its row and its charge.
    #[tokio::test]
    async fn ensemble_cancelled_during_the_panel_emits_and_charges_the_finished_member() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        mount_council_with_a_slow_tail(&upstream, true).await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        seed_council_with_a_tpm_cap(&snap);
        snap.models
            .insert(direct_model_entry("m-panel-b", "panel-b", "slow-upstream"));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state.clone());

        cancel_in_flight(app.clone(), cancellable_chat_request("council")).await;

        let events = collect_events(&mut rx).await;
        assert_eq!(events.len(), 2, "one panel row and the 499 row: {events:?}");
        assert_eq!(events[0].attempt_kind, "panel", "{events:?}");
        assert_eq!(events[0].attempt_model, "panel-a", "{events:?}");
        assert_eq!(events[0].prompt_tokens, 5, "{events:?}");
        assert_eq!(events[1].status_code, CLIENT_CLOSED_REQUEST, "{events:?}");
        assert_eq!(events[1].error_message, cancel::CANCELLED_BEFORE_HEAD);
        assert_attempt_indices_increase(&events);
        assert_council_charged(&state, app, 16).await;
    }

    /// A non-streaming ensemble cancelled while its judge runs, after one
    /// panel member had failed: the failed member returned too, so its
    /// zero-token row is owed beside the answered member's, in slot order and
    /// ahead of the 499 row, and only the answered member's tokens are charged.
    #[tokio::test]
    async fn ensemble_cancelled_after_a_member_failed_emits_its_failed_row() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("fail-upstream"))
            .respond_with(ResponseTemplate::new(500).set_body_json(serde_json::json!({
                "error": {"message": "panel upstream exploded", "type": "server_error"}
            })))
            .with_priority(1)
            .mount(&upstream)
            .await;
        mount_council_with_a_slow_tail(&upstream, false).await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        seed_council_with_a_tpm_cap(&snap);
        snap.models
            .insert(direct_model_entry("m-panel-a", "panel-a", "fail-upstream"));
        snap.models.insert(ensemble_model_entry_min(
            "m-council",
            "council",
            &["panel-a", "panel-b"],
            "judge-m",
            1,
        ));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        // No retries, so the failed member has returned well before the
        // cancel.
        let state = build_state(snap, hub)
            .with_default_retries(0)
            .with_usage_sink(UsageSink::new(tx));
        let app = build_router(state.clone());

        cancel_in_flight(app.clone(), cancellable_chat_request("council")).await;

        let events = collect_events(&mut rx).await;
        assert_eq!(
            events.len(),
            3,
            "two panel rows and the 499 row: {events:?}"
        );
        let failed = &events[0];
        assert_eq!(failed.attempt_kind, "panel", "{events:?}");
        assert_eq!(failed.attempt_model, "panel-a", "{events:?}");
        assert_eq!(failed.model_id, "m-panel-a", "{events:?}");
        assert_eq!(failed.status_code, 502, "{events:?}");
        assert_eq!(failed.error_class, "upstream_status", "{events:?}");
        assert_eq!((failed.prompt_tokens, failed.completion_tokens), (0, 0));
        assert_eq!(events[1].attempt_model, "panel-b", "{events:?}");
        assert_eq!(events[1].status_code, 200, "{events:?}");
        assert_eq!(events[1].prompt_tokens, 5, "{events:?}");
        assert_eq!(events[2].status_code, CLIENT_CLOSED_REQUEST, "{events:?}");
        assert_attempt_indices_increase(&events);
        assert_council_charged(&state, app, 16).await;
    }

    /// A non-streaming ensemble cancelled while its output guardrail checks
    /// the synthesized answer: the whole ensemble had returned, so every
    /// sub-call's row is owed ahead of the 499 row, and the request-level
    /// token families are owed what the handler would have recorded.
    #[tokio::test]
    async fn ensemble_cancelled_during_the_output_guardrail_emits_every_subcall() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        mount_panel_and_judge(&upstream).await;
        Mock::given(method("POST"))
            .and(path("/moderations"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"results": [{"flagged": false}]}))
                    .set_delay(std::time::Duration::from_secs(5)),
            )
            .mount(&upstream)
            .await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        seed_council_with_a_tpm_cap(&snap);
        let row: aisix_core::Guardrail = serde_json::from_value(serde_json::json!({
            "name": "slow-output-check",
            "enabled": true,
            "kind": "openai_moderation",
            "hook_point": "output",
            "endpoint": upstream.uri(),
            "api_key": "k",
        }))
        .unwrap();
        seed_env_scoped_guardrail(&snap, ResourceEntry::new("g-slow-output", row, 1));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state.clone());

        cancel_in_flight(app.clone(), cancellable_chat_request("council")).await;

        let events = collect_events(&mut rx).await;
        let kinds: Vec<&str> = events.iter().map(|e| e.attempt_kind.as_str()).collect();
        assert_eq!(kinds, ["panel", "panel", "judge", ""], "{events:?}");
        assert_eq!(events[2].prompt_tokens, 30, "{events:?}");
        assert_eq!(events[2].provider_request_id, "cmpl-judge", "{events:?}");
        assert_eq!(events[3].status_code, CLIENT_CLOSED_REQUEST, "{events:?}");
        assert_attempt_indices_increase(&events);
        assert_council_charged(&state, app, 69).await;
    }

    /// The streaming sibling: cancelled while one panel member is still out,
    /// before any stream exists.
    #[tokio::test]
    async fn ensemble_stream_cancelled_during_the_panel_emits_and_charges_the_finished_member() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        mount_council_with_a_slow_tail(&upstream, true).await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        seed_council_with_a_tpm_cap(&snap);
        snap.models
            .insert(direct_model_entry("m-panel-b", "panel-b", "slow-upstream"));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        let app = build_router(state.clone());

        let mut req = cancellable_chat_request("council");
        *req.body_mut() = Body::from(
            serde_json::json!({
                "model": "council",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            })
            .to_string(),
        );
        cancel_in_flight(app.clone(), req).await;

        let events = collect_events(&mut rx).await;
        assert_eq!(events.len(), 2, "one panel row and the 499 row: {events:?}");
        assert_eq!(events[0].attempt_kind, "panel", "{events:?}");
        assert_eq!(events[0].attempt_model, "panel-a", "{events:?}");
        assert_eq!(events[1].status_code, CLIENT_CLOSED_REQUEST, "{events:?}");
        assert_eq!(events[1].error_message, cancel::CANCELLED_BEFORE_HEAD);
        assert_attempt_indices_increase(&events);
        assert_council_charged(&state, app, 16).await;
    }

    /// Like `ensemble_model_entry` but with an explicit `min_responses`.
    fn ensemble_model_entry_min(
        id: &str,
        name: &str,
        panel: &[&str],
        judge: &str,
        min_responses: u32,
    ) -> ResourceEntry<Model> {
        let panel_json = panel
            .iter()
            .map(|m| format!(r#"{{"model":"{m}"}}"#))
            .collect::<Vec<_>>()
            .join(",");
        let cfg = format!(
            r#"{{
                "display_name": "{name}",
                "ensemble": {{
                    "panel": [{panel_json}],
                    "judge": {{"model": "{judge}"}},
                    "min_responses": {min_responses}
                }}
            }}"#
        );
        let model: Model = serde_json::from_str(&cfg).unwrap();
        ResourceEntry::new(id, model, 1)
    }

    /// Output-guardrail block path — the case FIX 1 (billing) targets. The
    /// judge's synthesized answer trips an output keyword guardrail. The
    /// client must get the content-filtered status, AND every per-sub-call
    /// usage event (panel members + judge) must still fire with
    /// `guardrail_blocked == true` — the panel tokens are already committed,
    /// so dropping these events would under-report panel usage to cp-api.
    #[tokio::test]
    async fn ensemble_output_block_still_emits_panel_and_judge_usage() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        // Judge synthesis call returns content that the output guardrail
        // blocks ("secret-string"). Highest priority for the judge request.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-judge",
                "model": "judge-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "here is the secret-string"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37}
            })))
            .with_priority(1)
            .mount(&upstream)
            .await;
        // Panel members — catch-all, benign content.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = new_snap(&upstream.uri());
        snap.models
            .insert(direct_model_entry("m-panel-a", "panel-a", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-panel-b", "panel-b", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-judge", "judge-m", "judge-upstream"));
        snap.models.insert(ensemble_model_entry(
            "m-council",
            "council",
            &["panel-a", "panel-b"],
            "judge-m",
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let state = build_state(snap, hub).with_usage_sink(UsageSink::new(tx));
        // Output keyword guardrail blocking the judge's synthesized answer.
        seed_guardrail(
            &state.snapshot,
            "g-ensemble-out",
            r#"{"name":"ens-out-guard","kind":"keyword","hook_point":"output","patterns":[{"kind":"literal","value":"secret-string"}]}"#,
        );
        let app = build_router(state);

        let body = serde_json::json!({
            "model": "council",
            "messages": [{"role": "user", "content": "what is the answer?"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        // Content-filtered status reaches the client (ProxyError::ContentFiltered).
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(v["error"]["type"], "content_filter");

        // Drain the usage sink: the two panel members + the judge must all
        // have emitted, each flagged guardrail_blocked (FIX 1 — the panel
        // bill is not lost on a block).
        let mut events = Vec::new();
        while let Ok(Some(ev)) =
            tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv()).await
        {
            events.push(ev);
        }
        assert_eq!(
            events.len(),
            4,
            "expected 2 panel + judge + the request's terminal event on the block path; got {}",
            events.len()
        );
        let panel_events: Vec<_> = events
            .iter()
            .filter(|e| e.attempt_kind == "panel")
            .collect();
        let judge_events: Vec<_> = events
            .iter()
            .filter(|e| e.attempt_kind == "judge")
            .collect();
        assert_eq!(panel_events.len(), 2, "both panel members must emit");
        assert_eq!(judge_events.len(), 1, "the judge must emit");
        assert!(panel_events.iter().all(|e| e.provider_key_id == PK_ID));
        assert_eq!(judge_events[0].provider_key_id, PK_ID);
        assert!(events.last().unwrap().provider_key_id.is_empty());
        assert!(
            events.iter().all(|e| e.guardrail_blocked),
            "every sub-call event on the block path must be guardrail_blocked"
        );
        // Panel token counts survive (the bug under-reported these).
        assert!(
            panel_events
                .iter()
                .all(|e| e.prompt_tokens == 5 && e.completion_tokens == 11),
            "panel usage must carry the panel call's own tokens"
        );
        assert_eq!(judge_events[0].prompt_tokens, 30);
        assert_eq!(judge_events[0].completion_tokens, 7);
        // Members and judge each name their own target, and every one of
        // them names the ensemble the caller addressed.
        assert!(
            events.iter().all(|e| e.requested_model_id == "m-council"),
            "every sub-call event carries the ensemble's id"
        );
        assert!(panel_events.iter().all(|e| e.model_id != "m-council"));
        assert_attempt_indices_increase(&events);
        assert_ensemble_terminal_row_names_no_kind(&events);
    }

    /// A panel that can't reach `min_responses` (one member 503s, min=2 on a
    /// 2-member panel) surfaces as a 502 to the client — the executor's
    /// `InsufficientPanel` maps to an upstream-fault status. The SURVIVING
    /// member already hit upstream and was billed, so its usage event must
    /// still fire (FIX C — billed panel work is not lost on the 502 path).
    #[tokio::test]
    async fn ensemble_insufficient_panel_returns_502() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        // The failing panel member (distinct upstream model name) → 503.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains(
                "panel-fail-upstream",
            ))
            .respond_with(ResponseTemplate::new(503).set_body_json(serde_json::json!({
                "error": {"message": "upstream busy", "type": "server_error"}
            })))
            .with_priority(1)
            .mount(&upstream)
            .await;
        // Everything else (the surviving panel member) → 200. The judge is
        // never reached because min_responses isn't met.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-ok-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "only survivor"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = new_snap(&upstream.uri());
        snap.models.insert(direct_model_entry(
            "m-panel-ok",
            "panel-ok",
            "panel-ok-upstream",
        ));
        snap.models.insert(direct_model_entry(
            "m-panel-fail",
            "panel-fail",
            "panel-fail-upstream",
        ));
        snap.models
            .insert(direct_model_entry("m-judge", "judge-m", "judge-upstream"));
        snap.models.insert(ensemble_model_entry_min(
            "m-council",
            "council",
            &["panel-ok", "panel-fail"],
            "judge-m",
            2,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_router(build_state(snap, hub).with_usage_sink(UsageSink::new(tx)));

        let body = serde_json::json!({
            "model": "council",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        // The surviving panel member's usage event must still fire (FIX C):
        // it hit upstream and was billed even though the request 502'd. The
        // failed member gets a zero-token row of its own at its slot; the
        // never-run judge emits nothing.
        let mut events = Vec::new();
        while let Ok(Some(ev)) =
            tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv()).await
        {
            events.push(ev);
        }
        let panel_events: Vec<_> = events
            .iter()
            .filter(|e| e.attempt_kind == "panel" && e.status_code == 200)
            .collect();
        assert_eq!(
            panel_events.len(),
            1,
            "exactly the one surviving panel member must emit a usage event; got {} events total",
            events.len()
        );
        assert_eq!(panel_events[0].attempt_index, 0);
        let failed: Vec<_> = events
            .iter()
            .filter(|e| e.attempt_kind == "panel" && e.status_code != 200)
            .collect();
        assert_eq!(failed.len(), 1, "{events:?}");
        assert_eq!(failed[0].attempt_index, 1);
        assert_eq!(failed[0].attempt_model, "panel-fail");
        assert_eq!(failed[0].model_id, "m-panel-fail");
        assert_eq!(failed[0].status_code, 502);
        assert_eq!(failed[0].error_class, "upstream_status");
        assert!(failed[0].error_message.contains("upstream busy"));
        assert_eq!(
            (failed[0].prompt_tokens, failed[0].completion_tokens),
            (0, 0)
        );
        assert_eq!(events.last().unwrap().attempt_index, 2, "{events:?}");
        assert_eq!(panel_events[0].prompt_tokens, 5);
        assert_eq!(panel_events[0].completion_tokens, 11);
        assert!(
            !panel_events[0].guardrail_blocked,
            "the survivor's event is a normal (non-blocked) bill"
        );
        assert!(
            events.iter().all(|e| e.attempt_kind != "judge"),
            "the judge never ran, so no judge usage event"
        );
        assert_attempt_indices_increase(&events);
        assert_ensemble_terminal_row_names_no_kind(&events);
    }

    /// Mount the standard panel + judge upstreams (judge matched by its
    /// "Answer 1:" synthesis prompt; everything else is a panel member).
    async fn mount_panel_and_judge(upstream: &MockServer) {
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-judge",
                "model": "judge-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "synthesized final answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37}
            })))
            .with_priority(1)
            .mount(upstream)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(upstream)
            .await;
    }

    /// Seed a 2-member council (panel-a, panel-b → judge-m) + the api key.
    fn seed_two_member_council(snap: &AisixSnapshot) {
        snap.models
            .insert(direct_model_entry("m-panel-a", "panel-a", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-panel-b", "panel-b", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-judge", "judge-m", "judge-upstream"));
        snap.models.insert(ensemble_model_entry(
            "m-council",
            "council",
            &["panel-a", "panel-b"],
            "judge-m",
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));
    }

    /// FIX D: an empty `tools: []` (which many SDKs always send) means "no
    /// tools" and must still fan out — NOT a 400.
    #[tokio::test]
    async fn ensemble_allows_empty_tools_array() {
        let upstream = MockServer::builder().start().await;
        mount_panel_and_judge(&upstream).await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        seed_two_member_council(&snap);
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "council",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": []
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "empty tools:[] must fan out, not 400"
        );
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(
            v["choices"][0]["message"]["content"],
            "synthesized final answer"
        );
    }

    /// FIX D: `tool_choice: "none"` does not force a tool call, so it must
    /// still fan out.
    #[tokio::test]
    async fn ensemble_allows_tool_choice_none() {
        let upstream = MockServer::builder().start().await;
        mount_panel_and_judge(&upstream).await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        seed_two_member_council(&snap);
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "council",
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": "none"
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "tool_choice:\"none\" must fan out, not 400"
        );
    }

    /// FIX D: a forcing `tool_choice` (object form selecting a function) still
    /// 400s — the ensemble can't honour a forced tool call.
    #[tokio::test]
    async fn ensemble_rejects_forcing_tool_choice_with_400() {
        let upstream = MockServer::builder().start().await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        seed_two_member_council(&snap);
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "council",
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// FIX A leak probe: a misconfigured JUDGE (its `provider_key_id` points
    /// at a non-existent PK) surfaces an error to the client, but the
    /// envelope `error.message` must contain NEITHER the judge display_name
    /// NOR the dangling pk id — both are operator-internal config.
    #[tokio::test]
    async fn ensemble_misconfigured_judge_does_not_leak_internal_config() {
        let upstream = MockServer::builder().start().await;
        // Panel members succeed so the run reaches the judge.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = new_snap(&upstream.uri());
        snap.models
            .insert(direct_model_entry("m-panel-a", "panel-a", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-panel-b", "panel-b", "panel-upstream"));
        // The judge references a provider_key_id that is NOT in the snapshot.
        let secret_judge_name = "secret-judge-name";
        let dangling_pk = "99999999-9999-9999-9999-999999999999";
        let judge_cfg = format!(
            r#"{{"display_name":"{secret_judge_name}","provider":"openai","model_name":"judge-upstream","provider_key_id":"{dangling_pk}"}}"#
        );
        let judge_model: Model = serde_json::from_str(&judge_cfg).unwrap();
        snap.models
            .insert(ResourceEntry::new("m-judge-bad", judge_model, 1));
        snap.models.insert(ensemble_model_entry(
            "m-council",
            "council",
            &["panel-a", "panel-b"],
            secret_judge_name,
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "council",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        // The judge can't be dispatched → an error reaches the client.
        assert!(
            resp.status().is_client_error() || resp.status().is_server_error(),
            "misconfigured judge must surface an error; got {}",
            resp.status()
        );
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 4096).await.unwrap()).unwrap();
        let message = v["error"]["message"].as_str().unwrap_or_default();
        assert!(
            !message.contains(secret_judge_name),
            "envelope must not leak the judge display_name; got: {message:?}"
        );
        assert!(
            !message.contains(dangling_pk),
            "envelope must not leak the provider_key_id; got: {message:?}"
        );
    }

    /// FIX E: a non-chat endpoint must reject an ensemble model with an
    /// explicit, accurate message (not the misleading "routing models"
    /// branch). /v1/embeddings is the probe.
    #[tokio::test]
    async fn ensemble_model_on_embeddings_returns_400_with_explicit_message() {
        let upstream = MockServer::builder().start().await;
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        snap.models
            .insert(direct_model_entry("m-panel-a", "panel-a", "panel-upstream"));
        snap.models
            .insert(direct_model_entry("m-judge", "judge-m", "judge-upstream"));
        snap.models.insert(ensemble_model_entry(
            "m-council",
            "council",
            &["panel-a"],
            "judge-m",
        ));
        snap.apikeys.insert(apikey_entry("sk-caller", &["council"]));
        let app = build_router(build_state(snap, hub));

        let body = serde_json::json!({
            "model": "council",
            "input": "embed me"
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/embeddings")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let message = v["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains("ensemble model") && message.contains("/v1/chat/completions"),
            "non-chat endpoint must name the ensemble + chat-only constraint; got: {message:?}"
        );
        // Must NOT mislead by calling it a routing model.
        assert!(
            !message.contains("routing"),
            "ensemble rejection must not say 'routing'; got: {message:?}"
        );
    }

    /// FIX G: the full panel succeeds and is billed, then the judge upstream
    /// 500s. The client gets a 502 (judge 5xx collapses), and the panel
    /// members' usage events must STILL fire (they hit upstream) — with zero
    /// judge events, since the judge produced no response.
    #[tokio::test]
    async fn ensemble_judge_failure_still_bills_panel() {
        use aisix_obs::UsageSink;
        let upstream = MockServer::builder().start().await;
        // Judge synthesis call (matched by its "Answer 1:" prompt) → 500.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_string_contains("Answer 1:"))
            .respond_with(ResponseTemplate::new(500).set_body_json(serde_json::json!({
                "error": {"message": "judge upstream exploded", "type": "server_error"}
            })))
            .with_priority(1)
            .mount(&upstream)
            .await;
        // Panel members → 200 (catch-all). Both survive, so min_responses is
        // met and the run proceeds to the (failing) judge.
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-panel",
                "model": "panel-upstream",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "a panel candidate answer"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}
            })))
            .with_priority(2)
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));
        let snap = new_snap(&upstream.uri());
        seed_two_member_council(&snap);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_router(build_state(snap, hub).with_usage_sink(UsageSink::new(tx)));

        let body = serde_json::json!({
            "model": "council",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = run(app, req).await;
        // Judge 5xx collapses to 502 for the client.
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        // Both panel members already hit upstream and were billed, so their
        // usage events must still fire (FIX G). The judge produced no
        // response → no judge event.
        let mut events = Vec::new();
        while let Ok(Some(ev)) =
            tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv()).await
        {
            events.push(ev);
        }
        let panel_events: Vec<_> = events
            .iter()
            .filter(|e| e.attempt_kind == "panel")
            .collect();
        assert_eq!(
            panel_events.len(),
            2,
            "both billed panel members must emit a usage event; got {} events total",
            events.len()
        );
        assert!(
            panel_events
                .iter()
                .all(|e| e.prompt_tokens == 5 && e.completion_tokens == 11),
            "panel events must carry the panel call's own tokens"
        );
        assert!(
            panel_events.iter().all(|e| !e.guardrail_blocked),
            "the judge-failure panel bill is not a guardrail block"
        );
        // The failed judge call is a sub-call of its own.
        assert_failed_judge_row(&events);
        assert_attempt_indices_increase(&events);
        assert_ensemble_terminal_row_names_no_kind(&events);
    }

    // ─────────────────────────────────────────────────────────────────
    // AISIX-Cloud#1330 / #1024 — enforced guardrail hits on the LLM
    // handler family's usage events.
    //
    // The gap these cover is SILENT: nothing errors and no metric goes to
    // zero when the drain is missing, so the only signal is a /logs row
    // that reads exactly like "no guardrail acted". `guardrail_blocked`
    // covers the refusal case loudly enough; an enforced MASK on a
    // non-`/mcp` endpoint was invisible end to end.
    // ─────────────────────────────────────────────────────────────────

    /// A `kind: "pii"` row whose one custom pattern masks a version
    /// string on both hooks — the in-process mask the audit chain exists
    /// for, and the shape the POC deployment actually runs.
    const MASKING_GUARDRAIL: &str = r#"{
        "name": "eda-mask",
        "kind": "pii",
        "hook_point": "both",
        "detectors": [],
        "custom_patterns": [
            {"name": "eda_version", "regex": "version\\s*:\\s*(\\d+(?:\\.\\d+)+)", "action": "mask", "replacement": "***"}
        ]
    }"#;

    /// The enforced-hit entry a chain produces for [`MASKING_GUARDRAIL`],
    /// asserted the same way on every endpoint so a family member that
    /// drifts is obvious in the diff.
    #[track_caller]
    fn assert_masked_by_eda(event: &aisix_obs::UsageEvent, hook: &str) {
        let hits = &event.guardrail_enforced_hits;
        assert!(
            !hits.is_empty(),
            "the enforcing mask left no audit trail on the usage event: {event:?}",
        );
        let hit = hits
            .iter()
            .find(|h| h.hook == hook)
            .unwrap_or_else(|| panic!("no `{hook}`-hook enforced hit in {hits:?}"));
        assert_eq!(hit.guardrail_name, "eda-mask");
        assert_eq!(hit.action, "masked");
        assert_eq!(hit.counts.get("eda_version").copied(), Some(1));
        // #153: names and counts only — never the value that was masked.
        let wire = serde_json::to_string(event).expect("event serialises");
        assert!(
            !wire.contains("9.9.9"),
            "masked value reached the event: {wire}"
        );
    }

    fn chat_request(model: &str, streaming: bool) -> Request<Body> {
        let body = serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": streaming,
        });
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    /// Non-streaming `/v1/chat/completions`: an output-hook mask names the
    /// row that rewrote the response on the terminal usage event.
    #[tokio::test]
    async fn chat_usage_event_carries_the_enforced_mask() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "cmpl-mask-1",
                "model": "gpt-4o-2024-08-06",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "the version: 9.9.9 build"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10}
            })))
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        seed_guardrail(&state.snapshot, "g-mask", MASKING_GUARDRAIL);
        let app = build_router(state.with_usage_sink(UsageSink::new(tx)));

        let resp = run(app, chat_request("my-gpt4", false)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(body.contains("***"), "the response was not masked: {body}");

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("sender dropped without sending");
        assert_masked_by_eda(&event, "output");
    }

    /// Streaming `/v1/chat/completions` — pitfall (1) of #1024. The
    /// end-of-stream event is built inside a `move` closure that runs from
    /// a Drop guard after the handler frame is gone, so the chain is not
    /// in scope there; the audit handle has to be cloned beside
    /// `applied_guardrails` and read in the closure. A drain that only
    /// covers the non-streaming branch leaves streamed traffic — which is
    /// most Claude-Code / Codex traffic — silently unattributed.
    #[tokio::test]
    async fn streaming_chat_usage_event_carries_the_enforced_mask() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let sse = "\
data: {\"id\":\"cmpl-mask-2\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-mask-2\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"the version: 9.9.9 build\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"cmpl-mask-2\",\"model\":\"gpt-4o-2024-08-06\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse),
            )
            .mount(&upstream)
            .await;

        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        seed_guardrail(&state.snapshot, "g-mask", MASKING_GUARDRAIL);
        let app = build_router(state.with_usage_sink(UsageSink::new(tx)));

        let resp = run(app, chat_request("my-gpt4", true)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(body.contains("***"), "the stream was not masked: {body}");
        assert!(
            !body.contains("9.9.9"),
            "the stream leaked the value: {body}"
        );

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("sender dropped without sending");
        assert_masked_by_eda(&event, "output");
    }

    /// The refusal path: a guardrail BLOCK leaves through `Err`, so the
    /// terminal event is built by the failure branch. That branch is the
    /// one an auditor reads — "which policy refused this request" — and
    /// the one a drain wired only into the success path silently misses.
    #[tokio::test]
    async fn chat_usage_event_names_the_policy_that_blocked() {
        use aisix_obs::UsageSink;

        let upstream = MockServer::builder().start().await;
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(OpenAiBridge::new()));
        let snap = seed_snapshot("my-gpt4", &["my-gpt4"], &upstream.uri());
        let state = build_state(snap, hub);
        seed_guardrail(
            &state.snapshot,
            "g-deny",
            r#"{"name":"deny-secrets","kind":"keyword","hook_point":"input","patterns":[{"kind":"literal","value":"hello"}]}"#,
        );
        let app = build_router(state.with_usage_sink(UsageSink::new(tx)));

        let resp = run(app, chat_request("my-gpt4", false)).await;
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let event = tokio::time::timeout(std::time::Duration::from_millis(500), rx.recv())
            .await
            .expect("usage event was never emitted")
            .expect("sender dropped without sending");
        assert!(event.guardrail_blocked);
        assert_eq!(event.guardrail_enforced_hits.len(), 1, "{event:?}");
        let hit = &event.guardrail_enforced_hits[0];
        assert_eq!(hit.guardrail_name, "deny-secrets");
        assert_eq!(hit.hook, "input");
        // A policy decision, not an outage — AISIX-Cloud#1365 keeps the
        // two apart, and a bare `blocked` is what "content violated the
        // policy" must continue to mean.
        assert_eq!(hit.action, "blocked");
        assert!(hit.error_type.is_empty());
    }

    // ─── Usage accounting across the protocol-conversion matrix ────
    //
    // AISIX-Cloud#1447. `UsageStats` stores whichever accounting shape
    // the UPSTREAM used; the client must be answered in ITS OWN
    // protocol's shape. That makes six cells, three of which convert:
    //
    //   client            upstream shape   conversion?
    //   /v1/chat/…        OpenAI           no  (identity)
    //   /v1/chat/…        Anthropic        YES
    //   /v1/responses     OpenAI           no  (verbatim passthrough)
    //   /v1/responses     Anthropic        YES
    //   /v1/messages      OpenAI           YES
    //   /v1/messages      Anthropic        no  (verbatim passthrough)
    //
    // …times streaming/non-streaming. Every cell is walked below, and
    // each is checked on BOTH exits: the bytes the client reads, and the
    // UsageEvent that drives Logs/billing. The two answer different
    // questions and must not be conflated — the event keeps the
    // upstream's raw counters so a call bills identically whichever
    // protocol addressed it, while the client sees its own protocol's
    // accounting.
    //
    // One call, described by both upstreams: 40 uncached input tokens,
    // a 30-token cache write, a 70-token cache read, 10 output. The
    // model read 140 input tokens and 150 in total, and no client may be
    // told otherwise.
    const UM_UNCACHED_IN: u32 = 40;
    const UM_CACHE_WRITE: u32 = 30;
    const UM_CACHE_READ: u32 = 70;
    const UM_OUT: u32 = 10;
    const UM_TOTAL_IN: u32 = UM_UNCACHED_IN + UM_CACHE_WRITE + UM_CACHE_READ; // 140
    const UM_TOTAL: u32 = UM_TOTAL_IN + UM_OUT; // 150

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum UmClient {
        Chat,
        Responses,
        Messages,
    }

    /// Which accounting shape the upstream reports in. Not "which
    /// vendor" — bedrock reports in the Anthropic shape, and every
    /// OpenAI-compatible provider (deepseek, gemini, azure, …) in the
    /// OpenAI one, so these two exhaust the axis.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum UmUpstream {
        OpenAiShape,
        AnthropicShape,
    }

    /// The OpenAI-shape upstream's account of the call: one `prompt_tokens`
    /// that already contains the cache read. OpenAI has no cache-WRITE
    /// bucket, so those 30 tokens are simply part of the prompt here.
    fn um_openai_usage_json() -> serde_json::Value {
        serde_json::json!({
            "prompt_tokens": UM_TOTAL_IN,
            "completion_tokens": UM_OUT,
            "total_tokens": UM_TOTAL,
            "prompt_tokens_details": {"cached_tokens": UM_CACHE_READ},
        })
    }

    /// The same call as the Anthropic-shape upstream reports it: cache
    /// counters BESIDE a non-cached `input_tokens`.
    fn um_anthropic_usage_json() -> serde_json::Value {
        serde_json::json!({
            "input_tokens": UM_UNCACHED_IN,
            "output_tokens": UM_OUT,
            "cache_creation_input_tokens": UM_CACHE_WRITE,
            "cache_read_input_tokens": UM_CACHE_READ,
        })
    }

    async fn um_mount_upstream(mock: &MockServer, upstream: UmUpstream, streaming: bool) {
        match (upstream, streaming) {
            (UmUpstream::OpenAiShape, false) => {
                let body = serde_json::json!({
                    "id": "chatcmpl-um",
                    "model": "gpt-4o",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop"
                    }],
                    "usage": um_openai_usage_json(),
                });
                Mock::given(method("POST"))
                    .and(path("/chat/completions"))
                    .respond_with(ResponseTemplate::new(200).set_body_json(body))
                    .mount(mock)
                    .await;
            }
            (UmUpstream::OpenAiShape, true) => {
                let sse = format!(
                    "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                    serde_json::json!({
                        "id": "chatcmpl-um",
                        "model": "gpt-4o",
                        "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]
                    }),
                    serde_json::json!({
                        "id": "chatcmpl-um",
                        "model": "gpt-4o",
                        "choices": [],
                        "usage": um_openai_usage_json(),
                    }),
                );
                Mock::given(method("POST"))
                    .and(path("/chat/completions"))
                    .respond_with(
                        ResponseTemplate::new(200)
                            .insert_header("content-type", "text/event-stream")
                            .set_body_raw(sse.into_bytes(), "text/event-stream"),
                    )
                    .mount(mock)
                    .await;
            }
            (UmUpstream::AnthropicShape, false) => {
                let body = serde_json::json!({
                    "id": "msg_um",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-3-5-haiku-20241022",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "usage": um_anthropic_usage_json(),
                });
                Mock::given(method("POST"))
                    .and(path("/v1/messages"))
                    .respond_with(ResponseTemplate::new(200).set_body_json(body))
                    .mount(mock)
                    .await;
            }
            (UmUpstream::AnthropicShape, true) => {
                // `message_start` carries the input side (including both
                // cache counters); `message_delta` closes with the output
                // side. That split is Anthropic's, not ours.
                let sse = format!(
                    "event: message_start\ndata: {}\n\n\
event: content_block_delta\ndata: {}\n\n\
event: message_delta\ndata: {}\n\n\
event: message_stop\ndata: {}\n\n",
                    serde_json::json!({
                        "type": "message_start",
                        "message": {
                            "id": "msg_um",
                            "role": "assistant",
                            "content": [],
                            "model": "claude-3-5-haiku-20241022",
                            "stop_reason": null,
                            "usage": {
                                "input_tokens": UM_UNCACHED_IN,
                                "cache_creation_input_tokens": UM_CACHE_WRITE,
                                "cache_read_input_tokens": UM_CACHE_READ,
                                "output_tokens": 1
                            }
                        }
                    }),
                    serde_json::json!({
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "ok"}
                    }),
                    serde_json::json!({
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": UM_OUT}
                    }),
                    serde_json::json!({"type": "message_stop"}),
                );
                Mock::given(method("POST"))
                    .and(path("/v1/messages"))
                    .respond_with(
                        ResponseTemplate::new(200)
                            .insert_header("content-type", "text/event-stream")
                            .set_body_raw(sse.into_bytes(), "text/event-stream"),
                    )
                    .mount(mock)
                    .await;
            }
        }
    }

    /// The `/v1/responses` OpenAI target takes the verbatim passthrough
    /// rather than the bridge, so that cell needs the upstream to speak
    /// Responses too.
    async fn um_mount_responses_upstream(mock: &MockServer, streaming: bool) {
        let usage = serde_json::json!({
            "input_tokens": UM_TOTAL_IN,
            "input_tokens_details": {"cached_tokens": UM_CACHE_READ},
            "output_tokens": UM_OUT,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": UM_TOTAL,
        });
        let completed = serde_json::json!({
            "id": "resp_um",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "gpt-4o",
            "output": [{
                "type": "message",
                "id": "msg_um",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}]
            }],
            "usage": usage,
        });
        let template = if streaming {
            let sse = format!(
                "event: response.completed\ndata: {}\n\n",
                serde_json::json!({
                    "type": "response.completed",
                    "sequence_number": 1,
                    "response": completed,
                }),
            );
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(sse.into_bytes(), "text/event-stream")
        } else {
            ResponseTemplate::new(200).set_body_json(completed)
        };
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(template)
            .mount(mock)
            .await;
    }

    /// Drive one matrix cell and return `(client-facing usage, UsageEvent)`.
    async fn um_call(
        client: UmClient,
        upstream: UmUpstream,
        streaming: bool,
    ) -> (serde_json::Value, aisix_obs::UsageEvent) {
        use aisix_obs::UsageSink;
        use aisix_provider_anthropic::AnthropicBridge;
        use aisix_provider_openai::OpenAiBridge;

        let mock = MockServer::builder().start().await;
        let responses_verbatim =
            client == UmClient::Responses && upstream == UmUpstream::OpenAiShape;
        if responses_verbatim {
            um_mount_responses_upstream(&mock, streaming).await;
        } else {
            um_mount_upstream(&mock, upstream, streaming).await;
        }

        let snap = AisixSnapshot::new();
        let model_name = match upstream {
            UmUpstream::OpenAiShape => {
                snap.provider_keys.insert(provider_key_entry(&mock.uri()));
                snap.models.insert(model_entry("um-model"));
                "um-model"
            }
            UmUpstream::AnthropicShape => {
                snap.provider_keys.insert(matrix_anthropic_pk(&mock.uri()));
                snap.models.insert(anthropic_model_entry("um-model"));
                "um-model"
            }
        };
        snap.apikeys
            .insert(apikey_entry("sk-caller", &[model_name]));

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        hub.register_family(
            aisix_core::Adapter::Anthropic,
            Arc::new(AnthropicBridge::new()),
        );
        hub.register_family(aisix_core::Adapter::Openai, Arc::new(OpenAiBridge::new()));
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let app = build_router(build_state(snap, hub).with_usage_sink(UsageSink::new(tx)));

        let (uri, body) = match client {
            UmClient::Chat => (
                "/v1/chat/completions",
                serde_json::json!({
                    "model": model_name,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": streaming,
                    "stream_options": {"include_usage": true},
                }),
            ),
            UmClient::Responses => (
                "/v1/responses",
                serde_json::json!({"model": model_name, "input": "hi", "stream": streaming}),
            ),
            UmClient::Messages => (
                "/v1/messages",
                serde_json::json!({
                    "model": model_name,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 100,
                    "stream": streaming,
                }),
            ),
        };
        let mut builder = Request::builder()
            .method("POST")
            .uri(uri)
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json");
        if !streaming {
            builder = builder.header("accept", "application/json");
        }
        let req = builder.body(Body::from(body.to_string())).unwrap();

        let resp = run(app, req).await;
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "{client:?}/{upstream:?}/stream={streaming}"
        );
        let raw = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        let text = String::from_utf8(raw.to_vec()).unwrap();

        let usage = if streaming {
            um_usage_from_sse(client, &text)
        } else {
            serde_json::from_str::<serde_json::Value>(&text).unwrap()["usage"].clone()
        };
        assert!(
            usage.is_object(),
            "{client:?}/{upstream:?}/stream={streaming} produced no client usage; body: {text}"
        );
        // Take the SERVED attempt's event, not simply the first one.
        // Every attempt emits its own (#655), so a connection hiccup
        // against the mock puts a failed attempt's zeroed event on the
        // channel ahead of the real one — which is how this read failed
        // intermittently under CI load while passing locally.
        //
        // The sender lives in the router this function still owns, so
        // the channel never closes on its own: a cell that stops
        // emitting would hang here and surface as the suite timeout
        // rather than naming itself.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let event = loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            let next = tokio::time::timeout(remaining, rx.recv())
                .await
                .unwrap_or_else(|_| {
                    panic!("{client:?}/{upstream:?}/stream={streaming}: no served UsageEvent")
                })
                .unwrap_or_else(|| {
                    panic!("{client:?}/{upstream:?}/stream={streaming}: usage sink closed")
                });
            if next.status_code == 200 {
                break next;
            }
        };
        (usage, event)
    }

    /// Pull the client-facing usage out of a streamed body.
    ///
    /// Chat and Responses each put a COMPLETE usage block on one
    /// terminal frame, so the last one wins. Anthropic deliberately
    /// splits it: `message_start` carries the input side (and the cache
    /// counters), `message_delta` the output side — so a `/v1/messages`
    /// client accumulates across frames, and this reader must too.
    /// Merging field-wise by max also covers the translated stream,
    /// where the input side is only known once the upstream's usage
    /// frame lands and therefore rides the closing `message_delta`.
    fn um_usage_from_sse(client: UmClient, body: &str) -> serde_json::Value {
        let mut merged = serde_json::Map::new();
        let mut last = serde_json::Value::Null;
        for line in body.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data.trim() == "[DONE]" {
                continue;
            }
            let Ok(v) = serde_json::from_str::<serde_json::Value>(data) else {
                continue;
            };
            let candidate = match client {
                UmClient::Chat => v.get("usage").cloned(),
                // `message_start` nests it under `message`; `message_delta`
                // puts it at the top level. Both are Anthropic's shape.
                UmClient::Messages => v
                    .get("usage")
                    .or_else(|| v.get("message").and_then(|m| m.get("usage")))
                    .cloned(),
                UmClient::Responses => v.get("response").and_then(|r| r.get("usage")).cloned(),
            };
            let Some(c) = candidate.filter(serde_json::Value::is_object) else {
                continue;
            };
            last = c.clone();
            for (k, val) in c.as_object().unwrap() {
                let keep = match (
                    merged.get(k).and_then(serde_json::Value::as_u64),
                    val.as_u64(),
                ) {
                    (Some(prev), Some(next)) => serde_json::json!(prev.max(next)),
                    _ => val.clone(),
                };
                merged.insert(k.clone(), keep);
            }
        }
        match client {
            UmClient::Messages => serde_json::Value::Object(merged),
            _ => last,
        }
    }

    /// Every cell, regardless of conversion: the event carries the
    /// UPSTREAM's own counters, so the same call bills identically no
    /// matter which client protocol addressed it.
    fn um_assert_event_keeps_upstream_shape(
        event: &aisix_obs::UsageEvent,
        upstream: UmUpstream,
        label: &str,
    ) {
        assert_eq!(event.completion_tokens, UM_OUT, "{label}: completion");
        match upstream {
            UmUpstream::AnthropicShape => {
                assert_eq!(event.prompt_tokens, UM_UNCACHED_IN, "{label}: prompt");
                assert_eq!(event.cached_prompt_tokens, 0, "{label}: cached_prompt");
                assert_eq!(
                    event.cache_creation_tokens, UM_CACHE_WRITE,
                    "{label}: cache_creation"
                );
                assert_eq!(
                    event.cache_read_tokens, UM_CACHE_READ,
                    "{label}: cache_read"
                );
            }
            UmUpstream::OpenAiShape => {
                assert_eq!(event.prompt_tokens, UM_TOTAL_IN, "{label}: prompt");
                assert_eq!(
                    event.cached_prompt_tokens, UM_CACHE_READ,
                    "{label}: cached_prompt"
                );
                assert_eq!(event.cache_creation_tokens, 0, "{label}: cache_creation");
                assert_eq!(event.cache_read_tokens, 0, "{label}: cache_read");
            }
        }
    }

    /// A semantic-cache hit replays the stored `UsageStats`, so it must
    /// travel the same projection as the original call. Serving the hit
    /// from a path that copies the stored fields would report a
    /// different `prompt_tokens` for the same answer depending on
    /// whether it came from cache — with only the Anthropic-upstream
    /// numbers ever wrong, which is the hardest kind of drift to notice.
    #[tokio::test]
    async fn usage_matrix_cache_hit_replays_the_same_client_facing_usage() {
        use aisix_provider_anthropic::AnthropicBridge;

        let mock = MockServer::builder().start().await;
        um_mount_upstream(&mock, UmUpstream::AnthropicShape, false).await;

        let snap = AisixSnapshot::new();
        snap.provider_keys.insert(matrix_anthropic_pk(&mock.uri()));
        snap.models.insert(anthropic_model_entry("um-model"));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["um-model"]));
        seed_cache_policy(&snap, "usage-matrix-cache");

        let hub = Arc::new(Hub::new());
        hub.register_specialized("anthropic", Arc::new(AnthropicBridge::new()));
        hub.register_family(
            aisix_core::Adapter::Anthropic,
            Arc::new(AnthropicBridge::new()),
        );
        let state = build_state_with_cache(snap, hub);

        let mut seen = Vec::new();
        for expect_cache in ["miss", "hit"] {
            let resp = run(
                build_router(state.clone()),
                r1447_style_req(serde_json::json!({
                    "model": "um-model",
                    "messages": [{"role": "user", "content": "hi"}]
                })),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(
                resp.headers()
                    .get("x-aisix-cache")
                    .and_then(|v| v.to_str().ok()),
                Some(expect_cache),
            );
            let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
            let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            seen.push(v["usage"].clone());
        }

        assert_eq!(seen[0]["prompt_tokens"], UM_TOTAL_IN);
        assert_eq!(seen[0]["total_tokens"], UM_TOTAL);
        assert_eq!(
            seen[0], seen[1],
            "a cache hit must report the same usage as the call it replays"
        );
    }

    fn r1447_style_req(body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer sk-caller")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    /// An OpenAI client reads the SAME numbers whichever upstream served
    /// it — that equality is the whole contract, and pre-fix an Anthropic
    /// upstream broke every field of it.
    #[tokio::test]
    async fn usage_matrix_openai_client_is_upstream_agnostic() {
        for streaming in [false, true] {
            for upstream in [UmUpstream::OpenAiShape, UmUpstream::AnthropicShape] {
                let label = format!("chat/{upstream:?}/stream={streaming}");
                let (usage, event) = um_call(UmClient::Chat, upstream, streaming).await;
                assert_eq!(
                    usage["prompt_tokens"], UM_TOTAL_IN,
                    "{label}: prompt_tokens"
                );
                assert_eq!(usage["completion_tokens"], UM_OUT, "{label}: completion");
                assert_eq!(usage["total_tokens"], UM_TOTAL, "{label}: total");
                assert_eq!(
                    usage["prompt_tokens_details"]["cached_tokens"], UM_CACHE_READ,
                    "{label}: cached_tokens"
                );
                assert_eq!(
                    usage["prompt_tokens"].as_u64().unwrap()
                        + usage["completion_tokens"].as_u64().unwrap(),
                    usage["total_tokens"].as_u64().unwrap(),
                    "{label}: total must decompose"
                );
                um_assert_event_keeps_upstream_shape(&event, upstream, &label);
            }
        }
    }

    /// Same contract on the Responses surface, where the pre-fix bug was
    /// louder still: `cached_tokens` could exceed `input_tokens`.
    #[tokio::test]
    async fn usage_matrix_responses_client_is_upstream_agnostic() {
        for streaming in [false, true] {
            for upstream in [UmUpstream::OpenAiShape, UmUpstream::AnthropicShape] {
                let label = format!("responses/{upstream:?}/stream={streaming}");
                let (usage, event) = um_call(UmClient::Responses, upstream, streaming).await;
                assert_eq!(usage["input_tokens"], UM_TOTAL_IN, "{label}: input_tokens");
                assert_eq!(usage["output_tokens"], UM_OUT, "{label}: output_tokens");
                assert_eq!(usage["total_tokens"], UM_TOTAL, "{label}: total");
                assert_eq!(
                    usage["input_tokens_details"]["cached_tokens"], UM_CACHE_READ,
                    "{label}: cached_tokens"
                );
                assert!(
                    usage["input_tokens_details"]["cached_tokens"]
                        .as_u64()
                        .unwrap()
                        <= usage["input_tokens"].as_u64().unwrap(),
                    "{label}: cached_tokens must stay a subset of input_tokens"
                );
                um_assert_event_keeps_upstream_shape(&event, upstream, &label);
            }
        }
    }

    /// The Anthropic client's three input counters must always sum to
    /// the 140 tokens the model read. They do NOT split it identically
    /// across upstreams, and correctly so: an OpenAI-shape upstream has
    /// no cache-write bucket to report, so its non-hit input is all
    /// plain `input_tokens`. Fabricating a `cache_creation_input_tokens`
    /// to make the two look alike would invent a number no upstream sent.
    #[tokio::test]
    async fn usage_matrix_messages_client_conserves_total_input() {
        for streaming in [false, true] {
            for upstream in [UmUpstream::OpenAiShape, UmUpstream::AnthropicShape] {
                let label = format!("messages/{upstream:?}/stream={streaming}");
                let (usage, event) = um_call(UmClient::Messages, upstream, streaming).await;
                let get = |k: &str| usage.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
                assert_eq!(get("output_tokens"), u64::from(UM_OUT), "{label}: output");
                assert_eq!(
                    get("input_tokens")
                        + get("cache_creation_input_tokens")
                        + get("cache_read_input_tokens"),
                    u64::from(UM_TOTAL_IN),
                    "{label}: the three input counters must sum to the real input"
                );
                assert_eq!(
                    get("cache_read_input_tokens"),
                    u64::from(UM_CACHE_READ),
                    "{label}: cache read is reportable by both shapes"
                );
                match upstream {
                    UmUpstream::AnthropicShape => {
                        assert_eq!(get("input_tokens"), u64::from(UM_UNCACHED_IN), "{label}");
                        assert_eq!(
                            get("cache_creation_input_tokens"),
                            u64::from(UM_CACHE_WRITE),
                            "{label}"
                        );
                    }
                    UmUpstream::OpenAiShape => {
                        assert_eq!(
                            get("input_tokens"),
                            u64::from(UM_UNCACHED_IN + UM_CACHE_WRITE),
                            "{label}: OpenAI has no cache-write bucket"
                        );
                        assert!(
                            usage.get("cache_creation_input_tokens").is_none(),
                            "{label}: never fabricate a cache write the upstream never reported"
                        );
                    }
                }
                um_assert_event_keeps_upstream_shape(&event, upstream, &label);
            }
        }
    }

    #[tokio::test]
    async fn oversized_refresh_blocks_late_semantic_backfill_and_skips_embed_while_preserving_other_policy(
    ) {
        use aisix_cache::{
            Cache, CacheError, CacheKey, MemoryCache, MemorySemanticCache, SemanticCacheStore,
            SemanticHit,
        };
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use tokio::sync::Notify;

        struct PausingSemanticStore {
            inner: Arc<MemorySemanticCache>,
            pause_next_hit: AtomicBool,
            hit_paused: Notify,
            resume_hit: Notify,
        }

        #[async_trait::async_trait]
        impl SemanticCacheStore for PausingSemanticStore {
            async fn lookup(
                &self,
                policy_id: &str,
                generation: u32,
                scope_fp: &str,
                embedding: &[f32],
                threshold: f32,
            ) -> Result<Option<SemanticHit>, CacheError> {
                let hit = self
                    .inner
                    .lookup(policy_id, generation, scope_fp, embedding, threshold)
                    .await?;
                if hit.is_some() && self.pause_next_hit.swap(false, Ordering::SeqCst) {
                    self.hit_paused.notify_one();
                    self.resume_hit.notified().await;
                }
                Ok(hit)
            }

            async fn store(
                &self,
                policy_id: &str,
                generation: u32,
                scope_fp: &str,
                exact_key: &str,
                embedding: Vec<f32>,
                response: aisix_gateway::ChatResponse,
                ttl: std::time::Duration,
                max_entries: u32,
            ) -> Result<(), CacheError> {
                self.inner
                    .store(
                        policy_id,
                        generation,
                        scope_fp,
                        exact_key,
                        embedding,
                        response,
                        ttl,
                        max_entries,
                    )
                    .await
            }

            fn accepts_entry(
                &self,
                scope_fp: &str,
                exact_key: &str,
                response: &aisix_gateway::ChatResponse,
                max_entries: u32,
            ) -> bool {
                self.inner
                    .accepts_entry(scope_fp, exact_key, response, max_entries)
            }

            async fn invalidate_exact(
                &self,
                policy_id: &str,
                generation: u32,
                scope_fp: &str,
                exact_key: &str,
            ) -> Result<(), CacheError> {
                self.inner
                    .invalidate_exact(policy_id, generation, scope_fp, exact_key)
                    .await
            }

            fn local_entry_count(&self) -> Option<u64> {
                self.inner.local_entry_count()
            }
        }

        let upstream = MockServer::builder().start().await;
        let embed_calls = Arc::new(AtomicUsize::new(0));
        let embed_counter = Arc::clone(&embed_calls);
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(move |_req: &wiremock::Request| {
                embed_counter.fetch_add(1, Ordering::SeqCst);
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "object": "list",
                    "model": "text-embedding-3-small",
                    "data": [{ "object": "embedding", "index": 0, "embedding": [1.0, 0.0] }],
                    "usage": { "prompt_tokens": 2, "total_tokens": 2 }
                }))
            })
            .mount(&upstream)
            .await;

        let chat_calls = Arc::new(AtomicUsize::new(0));
        let chat_counter = Arc::clone(&chat_calls);
        let oversize_text = "x".repeat(4 * 1024 * 1024 + 65_536);
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(move |_req: &wiremock::Request| {
                let n = chat_counter.fetch_add(1, Ordering::SeqCst);
                let content = match n {
                    0 => "v1".to_string(),
                    1 => "other-v1".to_string(),
                    2 => oversize_text.clone(),
                    _ => "v3".to_string(),
                };
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "id": format!("cmpl-{n}"),
                    "model": "gpt-4o",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": content },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5 }
                }))
            })
            .mount(&upstream)
            .await;

        let hub = Arc::new(Hub::new());
        hub.register_specialized("openai", Arc::new(openai_test_bridge()));

        let snap = new_snap(&upstream.uri());
        snap.models.insert(model_entry("my-gpt4"));
        let other_model: Model = serde_json::from_str(&format!(
            r#"{{
                "display_name": "other-gpt4",
                "provider": "openai",
                "model_name": "gpt-4o",
                "provider_key_id": "{PK_ID}"
            }}"#
        ))
        .unwrap();
        snap.models
            .insert(ResourceEntry::new("model-id-2", other_model, 1));
        let embed_model: Model = serde_json::from_str(&format!(
            r#"{{
                "display_name": "embed-cache",
                "provider": "openai",
                "model_name": "text-embedding-3-small",
                "provider_key_id": "{PK_ID}",
                "embedding": {{ "dimensions": 2 }}
            }}"#
        ))
        .unwrap();
        snap.models
            .insert(ResourceEntry::new("embed-id-1", embed_model, 1));
        snap.apikeys
            .insert(apikey_entry("sk-caller", &["my-gpt4", "other-gpt4"]));

        let pol_main: aisix_core::models::CachePolicy = serde_json::from_str(
            r#"{
                "name": "sem-main",
                "backend": "memory",
                "applies_to": "model:my-gpt4",
                "ttl_seconds": 300,
                "semantic": { "embedding_model": "embed-cache", "threshold": 0.85 }
            }"#,
        )
        .unwrap();
        snap.cache_policies
            .insert(ResourceEntry::new("pol-main", pol_main, 1));
        let pol_other: aisix_core::models::CachePolicy = serde_json::from_str(
            r#"{
                "name": "sem-other",
                "backend": "memory",
                "applies_to": "model:other-gpt4",
                "ttl_seconds": 300,
                "semantic": { "embedding_model": "embed-cache", "threshold": 0.85 }
            }"#,
        )
        .unwrap();
        snap.cache_policies
            .insert(ResourceEntry::new("pol-other", pol_other, 1));

        let memory = Arc::new(MemoryCache::with_defaults());
        let sem_inner = Arc::new(MemorySemanticCache::new());
        let pausing_sem = Arc::new(PausingSemanticStore {
            inner: Arc::clone(&sem_inner),
            pause_next_hit: AtomicBool::new(false),
            hit_paused: Notify::new(),
            resume_hit: Notify::new(),
        });

        let mut state = build_state_with_cache(snap, hub);
        state.expose_debug_headers = true;
        state.cache = Some(CacheBackends::with_stores(
            memory.clone(),
            pausing_sem.clone(),
            None,
        ));

        let make_req = |model: &str, prompt: &str, no_cache: bool| {
            let body = serde_json::json!({
                "model": model,
                "messages": [{ "role": "user", "content": prompt }]
            });
            let mut b = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer sk-caller")
                .header("content-type", "application/json");
            if no_cache {
                b = b.header("cache-control", "no-cache");
            }
            b.body(Body::from(body.to_string())).unwrap()
        };

        // 1. Seed `v1` in main policy (L1 + L2) and `other-v1` in sibling policy.
        let r0 = run(
            build_router(state.clone()),
            make_req("my-gpt4", "hi", false),
        )
        .await;
        assert_eq!(r0.status(), StatusCode::OK);
        assert_eq!(r0.headers().get("x-aisix-cache").unwrap(), "miss");

        let r_other = run(
            build_router(state.clone()),
            make_req("other-gpt4", "hello other", false),
        )
        .await;
        assert_eq!(r_other.status(), StatusCode::OK);
        assert_eq!(r_other.headers().get("x-aisix-cache").unwrap(), "miss");

        // 2. Evict L1 for `"hi"` (leaving L2 holding `"v1"`), arm the L2 hit
        //    barrier, and launch Request B so it reads `"v1"` from L2 and
        //    pauses immediately before attempting its L1 backfill.
        let req_fmt: aisix_gateway::ChatFormat = serde_json::from_value(serde_json::json!({
            "model": "my-gpt4",
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .unwrap();
        let exact_key = CacheKey::from_request(&req_fmt)
            .with_scope("pol-main", 0, Some("key-id-1"))
            .fingerprint();
        memory.invalidate(&exact_key).await.unwrap();
        assert!(memory.get(&exact_key).await.unwrap().is_none());

        pausing_sem.pause_next_hit.store(true, Ordering::SeqCst);
        let paused_waiter = pausing_sem.hit_paused.notified();
        let state_b = state.clone();
        let req_b = tokio::spawn(async move {
            run(build_router(state_b), make_req("my-gpt4", "hi", false)).await
        });
        paused_waiter.await;
        let embeds_before_refresh = embed_calls.load(Ordering::SeqCst);

        // 3. While Request B holds stale `"v1"` from L2 prior to backfill,
        //    Request A executes an oversized (> 4 MiB) `no-cache` refresh.
        let r_refresh = run(build_router(state.clone()), make_req("my-gpt4", "hi", true)).await;
        assert_eq!(r_refresh.status(), StatusCode::OK);
        assert_eq!(r_refresh.headers().get("x-aisix-cache").unwrap(), "bypass");
        assert_eq!(
            embed_calls.load(Ordering::SeqCst),
            embeds_before_refresh,
            "oversized no-cache refresh must invalidate L2 without paying an embedding call"
        );

        // 4. Release Request B: its stale L2->L1 backfill must be rejected by
        //    the write-epoch coordinator so L1 remains empty.
        pausing_sem.resume_hit.notify_one();
        let rb = req_b.await.unwrap();
        assert_eq!(rb.status(), StatusCode::OK);
        assert!(
            memory.get(&exact_key).await.unwrap().is_none(),
            "late L2->L1 backfill must not resurrect stale v1 after oversized refresh"
        );

        // 5. Follow-up request on `"hi"` must MISS both L1 and L2 (fetching `v3`),
        //    while sibling policy `"other-gpt4"` remains warm (`hit` / `exact`).
        let r_after = run(
            build_router(state.clone()),
            make_req("my-gpt4", "hi", false),
        )
        .await;
        assert_eq!(r_after.status(), StatusCode::OK);
        assert_eq!(r_after.headers().get("x-aisix-cache").unwrap(), "miss");
        let after_bytes = axum::body::to_bytes(r_after.into_body(), usize::MAX)
            .await
            .unwrap();
        let after_json: serde_json::Value = serde_json::from_slice(&after_bytes).unwrap();
        assert_eq!(after_json["choices"][0]["message"]["content"], "v3");

        let r_other_hit = run(
            build_router(state),
            make_req("other-gpt4", "hello other", false),
        )
        .await;
        assert_eq!(r_other_hit.status(), StatusCode::OK);
        assert_eq!(r_other_hit.headers().get("x-aisix-cache").unwrap(), "hit");
        assert_eq!(
            r_other_hit.headers().get("x-aisix-cache-layer").unwrap(),
            "exact"
        );
    }
}
