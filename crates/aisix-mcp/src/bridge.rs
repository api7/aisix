//! The upstream MCP client, behind the [`McpBridge`] trait.
//!
//! A bridge owns one live MCP session to a single upstream server (Streamable
//! HTTP transport) and exposes just the two operations the gateway needs in
//! this first cut: enumerate the server's tools, and invoke one. Aggregating
//! many bridges into the downstream-facing `/mcp` endpoint, tool namespacing,
//! and wiring into the shared guardrail/quota pipeline come in later steps —
//! this layer only proves a governed tunnel to one real upstream.
//!
//! All `rmcp` types are converted to this crate's own DTOs at the boundary so
//! the rest of the data plane never depends on the SDK directly. That keeps
//! rmcp's still-moving API contained to this file.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use aisix_core::error_redaction::{redact_url_query, ErrorRedactor};
use aisix_core::{McpAuthType, McpServer, McpTokenEndpointAuthMethod};
use async_trait::async_trait;
use futures::future::{BoxFuture, FutureExt};
use http::{HeaderName, HeaderValue};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, ClientConfig, ErrorCode, ErrorData, Icon, MetaObject,
    PaginatedRequestParams, ProtocolVersion, ToolAnnotations,
};
use rmcp::service::{ClientInitializeError, RoleClient, RunningService, ServiceError};
use rmcp::transport::streamable_http_client::{
    SseError, StreamableHttpClientTransportConfig, StreamableHttpError,
};
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::ClientCacheConfig;
use rmcp::{ClientLifecycleMode, ClientServiceExt};

use crate::error::{McpError, ToolCallFailure};
use crate::token_exchange::{SubjectToken, TokenExchangeAuth, TokenExchangeConfig};
use crate::upstream_client::{SessionGuard, SessionHttpClient};
use crate::user_oauth::{UserOAuthManager, UserOAuthServer, UserSubject};

/// Default deadline for a single upstream operation (connect / list / call).
/// rmcp's high-level client sets no request timeout and reqwest has no default
/// one, so without this a hung or slow upstream pins the gateway request task
/// indefinitely. Overridable per upstream via [`McpUpstream::with_timeout`].
pub const DEFAULT_UPSTREAM_TIMEOUT: Duration = Duration::from_secs(30);

/// Shared HTTP client for every rmcp streamable-http transport, with the
/// deployment's `upstream.*` connection settings applied.
///
/// rmcp pins its own reqwest line (0.13 — see Cargo.toml), so the shared
/// `aisix_gateway::client_builder()` (workspace reqwest) cannot be handed
/// to it directly; this is the sanctioned second construction site that
/// applies the SAME `upstream_http::config()` values to rmcp's reqwest.
///
/// What this changes vs rmcp's `default_http_client()`:
/// - a connect timeout exists at all (rmcp sets none, so a black-holed
///   upstream was bounded only by the coarse per-operation deadline —
///   the actual bug this fixes);
/// - connection POOLING turns ON. rmcp deliberately disables idle
///   pooling (`pool_max_idle_per_host(0)`) to dodge ~40 ms delayed-ACK
///   stalls on reused connections; here reuse wins — every other
///   outbound path pools under `upstream.*` management, and per-call
///   TCP+TLS handshakes to a remote MCP server cost far more than the
///   stall rmcp avoids. An operator can restore rmcp's behaviour with
///   `upstream.pool_max_idle_per_host: 0`;
/// - the TCP keepalive triple moves from reqwest's default 15 s/15 s/3
///   to the deployment's 60 s/30 s/5;
/// - the deployment's `upstream.tls` trust decision applies here too. An
///   MCP server behind an enterprise CA is exactly as common as a model
///   endpoint behind one, and the PEM has to be re-parsed rather than
///   reused because rmcp's `Certificate` is a different crate version's
///   type than the one `upstream_tls` caches for the workspace line;
/// - redirects follow [`redirect_policy`].
///
/// One client for all MCP upstreams = one shared pool, matching how the
/// provider bridges share theirs (auth is injected per-request by the
/// transport, never client-wide).
pub(crate) fn build_http_client_for(
    cfg: &aisix_gateway::upstream_http::UpstreamHttpConfig,
) -> Result<rmcp_reqwest::Client, String> {
    let mut b = client_defaults()
        // rmcp pins its own reqwest major, so this client cannot
        // be built from `client_builder()` — but it resolves
        // through the same process-wide cache, via that crate
        // version's own resolver trait.
        .dns_resolver(std::sync::Arc::new(CachedResolver))
        .pool_idle_timeout(cfg.pool_idle_timeout)
        .tcp_keepalive(cfg.tcp_keepalive)
        // Any of the three turns keepalive on, so an idle time of `None`
        // has to clear the other two as well.
        .tcp_keepalive_interval(cfg.tcp_keepalive_interval.filter(|_| cfg.tcp_keepalive.is_some()))
        .tcp_keepalive_retries(cfg.tcp_keepalive_retries.filter(|_| cfg.tcp_keepalive.is_some()));
    if let Some(d) = cfg.connect_timeout {
        b = b.connect_timeout(d);
    }
    if let Some(n) = cfg.pool_max_idle_per_host {
        b = b.pool_max_idle_per_host(n);
    }
    if !cfg.tls.uses_library_handshake() {
        // `tls_backend_preconfigured` bypasses `add_root_certificate`,
        // `identity`, and `danger_accept_invalid_certs`, so all trust
        // roots, optional mTLS identity, verification policy, and ALPN
        // are assembled inside the preconfigured `rustls::ClientConfig`.
        // Never fall back to PQC-enabled default TLS or `Client::new()`.
        let rustls_cfg = if std::ptr::eq(&cfg.tls, &aisix_gateway::upstream_http::config().tls) {
            if let Some(cached) =
                &aisix_gateway::upstream_tls::reqwest_material().policy_mcp_client_config
            {
                cached.clone()
            } else {
                aisix_gateway::upstream_tls::build_rustls_client_config_for(
                    &cfg.tls,
                    None,
                    cfg.tls.verify,
                    cfg.tls.post_quantum_key_exchange,
                    true,
                    vec![b"h2".to_vec(), b"http/1.1".to_vec()],
                )?
            }
        } else {
            aisix_gateway::upstream_tls::build_rustls_client_config_for(
                &cfg.tls,
                None,
                cfg.tls.verify,
                cfg.tls.post_quantum_key_exchange,
                true,
                vec![b"h2".to_vec(), b"http/1.1".to_vec()],
            )?
        };
        b = b.tls_backend_preconfigured(rustls_cfg);
        return b.build().map_err(|e| aisix_gateway::error_with_causes(&e));
    }

    // This client trusts the platform store only (`SSL_CERT_FILE` replaces
    // it); the bundled Mozilla set keeps it trusting what the gateway's other
    // clients trust.
    for root in webpki_root_certs::TLS_SERVER_ROOT_CERTS
        .iter()
        .filter_map(|der| rmcp_reqwest::Certificate::from_der(der).ok())
    {
        b = b.add_root_certificate(root);
    }
    if let Some(pem) = &cfg.tls.extra_ca_pem {
        // Already validated at boot by `TlsSettings::load`; a
        // failure here would mean rmcp's reqwest disagrees with
        // ours about the same bytes, which is worth a loud line
        // rather than a silently untrusting client.
        match rmcp_reqwest::Certificate::from_pem_bundle(pem) {
            Ok(roots) => {
                for root in roots {
                    b = b.add_root_certificate(root);
                }
            }
            Err(e) => tracing::error!(
                error = %aisix_gateway::error_with_causes(&e),
                "upstream.tls.ca_file not applied to MCP upstream connections"
            ),
        }
    }
    if let Some(configured) = &cfg.tls.client_identity {
        match rmcp_reqwest::Identity::from_pem(&configured.joined()) {
            Ok(identity) => b = b.identity(identity),
            Err(e) => tracing::error!(
                error = %aisix_gateway::error_with_causes(&e),
                "upstream.tls client identity not applied to MCP upstream connections"
            ),
        }
    }
    if !cfg.tls.verify {
        b = b.danger_accept_invalid_certs(true);
    }
    b.build().map_err(|e| aisix_gateway::error_with_causes(&e))
}

fn shared_http_client() -> rmcp_reqwest::Client {
    static CLIENT: std::sync::OnceLock<rmcp_reqwest::Client> = std::sync::OnceLock::new();
    CLIENT
        .get_or_init(|| {
            let cfg = aisix_gateway::upstream_http::config();
            if !cfg.tls.uses_library_handshake() {
                build_http_client_for(cfg).expect("configured MCP HTTP client builds")
            } else {
                build_http_client_for(cfg)
                    .unwrap_or_else(|_| client_defaults().build().expect("plain HTTP client"))
            }
        })
        .clone()
}

fn client_defaults() -> rmcp_reqwest::ClientBuilder {
    rmcp_reqwest::Client::builder()
        .user_agent(format!("aisix/{}", &*aisix_core::BUILD_VERSION))
        .redirect(redirect_policy())
        .referer(false)
}

/// Follow a 307 or 308 on the configured host, as a server that answers `/mcp`
/// from `/mcp/`, or `http` from `https`, sends. Any other redirect is the
/// upstream's answer: a 301, 302 or 303 would lose the message, and another
/// host would be handed the credential headers and the tool arguments.
fn redirect_policy() -> rmcp_reqwest::redirect::Policy {
    rmcp_reqwest::redirect::Policy::custom(|attempt| {
        let keeps_body = matches!(attempt.status().as_u16(), 307 | 308);
        let on_host = attempt.previous().last().is_some_and(|from| {
            let to = attempt.url();
            from.origin() == to.origin()
                || (from.scheme() == "http"
                    && to.scheme() == "https"
                    && from.host_str() == to.host_str())
        });
        if !keeps_body || !on_host {
            attempt.stop()
        } else if attempt.previous().len() > 10 {
            attempt.error("too many redirects")
        } else {
            attempt.follow()
        }
    })
}

/// The workspace DNS cache, behind rmcp's reqwest major's resolver trait.
struct CachedResolver;

impl rmcp_reqwest::dns::Resolve for CachedResolver {
    fn resolve(&self, name: rmcp_reqwest::dns::Name) -> rmcp_reqwest::dns::Resolving {
        let cache = aisix_gateway::dns_cache::shared();
        Box::pin(async move {
            let addrs = cache.addresses(name.as_str()).await?;
            Ok(Box::new(addrs.into_iter()) as rmcp_reqwest::dns::Addrs)
        })
    }
}

/// Header carrying the gateway-held key for `api_key` upstream auth.
const API_KEY_HEADER: &str = "x-api-key";

/// How the gateway authenticates to an upstream MCP server. Every variant but
/// [`McpAuth::Delegate`] is a gateway-held credential — a Bearer, an API key,
/// or an OAuth token the gateway mints or exchanges itself — and none of them
/// is ever exposed to the calling agent.
///
/// Relaying the CALLER's own credentials is a separate, opt-in mechanism
/// ([`McpUpstream::forwarded_client_headers`], from the server's
/// `forward_client_headers`), never a property of this enum. The normative
/// rule it has to respect is the audience one — a server "MUST only accept
/// tokens specifically intended for themselves" (MCP authorization,
/// 2025-06-18 and later) — so relaying is for an internal server that reads
/// the claims of a token its own identity provider issued, not for one that
/// validates `aud` against itself. There is no normative prohibition on the
/// relay itself; the "token passthrough is forbidden" wording lives in a
/// non-normative security best-practices guide.
#[derive(Clone)]
pub enum McpAuth {
    /// No upstream auth — the server is reachable as-is.
    None,
    /// Send `Authorization: Bearer <token>` on every upstream request. The
    /// token is the raw value, without the `Bearer ` prefix.
    Bearer(String),
    /// Send `x-api-key: <key>` on every upstream request.
    ApiKey(String),
    /// OAuth 2.0 client credentials (RFC 6749 §4.4): mint an access token at
    /// the configured token endpoint and send it as `Authorization: Bearer
    /// <access_token>`. The token is gateway-minted and gateway-held — never
    /// the caller's credential (see [`crate::oauth`]).
    OAuth2(OAuthClientConfig),
    /// Relay the caller's own `Authorization` value unchanged — the one the
    /// caller did NOT authenticate to the gateway with. `None` reaches the
    /// upstream without credentials.
    Delegate(Option<HeaderValue>),
    /// Exchange the caller's verified token for an upstream access token and
    /// send it as `Authorization: Bearer <access_token>` (see
    /// [`crate::token_exchange`]).
    TokenExchange(TokenExchangeAuth),
    /// Send the access token the caller obtained by signing in to this server
    /// as `Authorization: Bearer <access_token>` (see [`crate::user_oauth`]).
    UserOAuth(UserOAuthAuth),
    /// The gateway-held credential could not be read from its secret store.
    Unresolved {
        reason: String,
        /// Whether it is what the gateway exchanges the caller's token with.
        /// That exchange yields only to a forward of its own slot.
        exchanges: bool,
    },
}

/// The per-request halves of [`McpAuth::UserOAuth`].
#[derive(Clone)]
pub struct UserOAuthAuth {
    pub(crate) server: UserOAuthServer,
    pub(crate) caller: Option<UserOAuthCaller>,
}

/// What a request contributes to [`McpAuth::UserOAuth`]: where tokens are
/// kept, and whose to use. A caller the gateway could not name a user for has
/// no `subject`.
#[derive(Clone)]
pub struct UserOAuthCaller {
    pub manager: Arc<UserOAuthManager>,
    pub subject: Option<UserSubject>,
}

impl UserOAuthAuth {
    fn resolved(&self) -> Result<(&Arc<UserOAuthManager>, &UserSubject), McpError> {
        let caller = self.caller.as_ref();
        let subject = caller.and_then(|c| c.subject.as_ref());
        match (caller, subject) {
            (Some(caller), Some(subject)) => Ok((&caller.manager, subject)),
            _ => Err(crate::error::UserOAuthFailure::NoSubject.into()),
        }
    }

    pub(crate) async fn token(&self) -> Result<String, McpError> {
        let (manager, subject) = self.resolved()?;
        manager
            .access_token_with_diagnostic(&self.server, subject)
            .await
            .map_err(McpError::UserOAuth)
    }
}

/// The calling agent's own credentials, resolved per request by the proxy,
/// for the auth types that act for the caller rather than with a
/// gateway-held credential.
#[derive(Clone, Default)]
pub struct CallerCredentials {
    /// The caller's `Authorization` header when it was not what the gateway
    /// admitted the request with — the upstream token an `oauth_delegate`
    /// server receives.
    pub delegated_authorization: Option<HeaderValue>,
    /// The bearer token the gateway verified through a JWT trust provider on
    /// this request — the only token an `oauth2_token_exchange` server
    /// exchanges.
    pub subject_token: Option<Arc<str>>,
    /// The token store and the signed-in user an
    /// `oauth2_authorization_code` server is called as.
    pub user_oauth: Option<UserOAuthCaller>,
}

impl std::fmt::Debug for CallerCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CallerCredentials")
            .field(
                "delegated_authorization",
                &self
                    .delegated_authorization
                    .as_ref()
                    .map(|_| "***redacted***"),
            )
            .field(
                "subject_token",
                &self.subject_token.as_ref().map(|_| "***redacted***"),
            )
            .field(
                "user_oauth_subject",
                &self
                    .user_oauth
                    .as_ref()
                    .and_then(|c| c.subject.as_ref())
                    .map(UserSubject::id),
            )
            .finish()
    }
}

/// Client-credentials parameters for [`McpAuth::OAuth2`].
#[derive(Clone)]
pub struct OAuthClientConfig {
    /// OAuth client identifier (non-secret).
    pub client_id: String,
    /// OAuth client secret. Redacted from `Debug` like every other
    /// gateway-held credential in this module.
    pub client_secret: String,
    /// Token endpoint URL the credentials are exchanged at (non-secret).
    pub token_url: String,
    /// Authentication method at the token endpoint.
    pub token_endpoint_auth_method: McpTokenEndpointAuthMethod,
    /// Scopes to request, joined with spaces into the `scope` parameter.
    pub scopes: Vec<String>,
}

impl OAuthClientConfig {
    pub(crate) fn from_mcp_server(server: &McpServer) -> Self {
        Self {
            client_id: server.client_id.clone().unwrap_or_default(),
            client_secret: server.secret.clone().unwrap_or_default(),
            token_url: server.token_url.clone().unwrap_or_default(),
            token_endpoint_auth_method: server.token_endpoint_auth_method.unwrap_or_default(),
            scopes: server.scopes.clone().unwrap_or_default(),
        }
    }
}

// Hand-written for the same reason as `McpAuth`'s: the client secret must
// never land in logs via `{:?}`. The non-secret fields stay visible — they
// are what an operator needs to identify the token exchange being logged.
impl std::fmt::Debug for OAuthClientConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OAuthClientConfig")
            .field("client_id", &self.client_id)
            .field("client_secret", &"***redacted***")
            .field("token_url", &self.token_url)
            .field(
                "token_endpoint_auth_method",
                &self.token_endpoint_auth_method,
            )
            .field("scopes", &self.scopes)
            .finish()
    }
}

// Hand-written so the gateway-held token never lands in logs via `{:?}`. This
// crate is the credential holder; a derived `Debug` would print the bearer in
// plaintext the moment any caller logs an upstream.
impl std::fmt::Debug for McpAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            McpAuth::None => f.write_str("None"),
            McpAuth::Bearer(_) => f.write_str("Bearer(***redacted***)"),
            McpAuth::ApiKey(_) => f.write_str("ApiKey(***redacted***)"),
            McpAuth::Unresolved { reason, .. } => {
                f.debug_tuple("Unresolved").field(reason).finish()
            }
            // Delegates to the redacting `OAuthClientConfig` impl above.
            McpAuth::OAuth2(cfg) => f.debug_tuple("OAuth2").field(cfg).finish(),
            McpAuth::Delegate(value) => f
                .debug_tuple("Delegate")
                .field(&value.as_ref().map(|_| "***redacted***"))
                .finish(),
            McpAuth::TokenExchange(auth) => f.debug_tuple("TokenExchange").field(auth).finish(),
            McpAuth::UserOAuth(auth) => {
                f.debug_tuple("UserOAuth").field(&auth.server.name).finish()
            }
        }
    }
}

/// The MCP protocol revision the bridge opens an upstream session with.
///
/// Explicit, never probed: a server that does not speak the configured
/// revision produces a visible connect failure instead of a silent
/// cross-generation downgrade. (Automatic fallback is how version and
/// session context ends up crossing the protocol boundary — the bug class
/// sibling gateways are currently working through.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum McpProtocol {
    /// Open with the `initialize` handshake and negotiate among the
    /// pre-2026 protocol revisions. Works with every legacy server and with
    /// `2026-07-28` servers that keep backward compatibility.
    #[default]
    LegacyHandshake,
    /// The stateless MCP `2026-07-28` revision: handshake-free
    /// `server/discover` startup, self-contained per-request metadata.
    /// Required for servers that no longer answer `initialize`.
    V20260728,
}

/// Connection parameters for a single upstream MCP server.
#[derive(Clone)]
pub struct McpUpstream {
    /// The server's Streamable HTTP MCP endpoint, e.g.
    /// `https://api.example.com/mcp`.
    pub url: String,
    /// Upstream authentication, held gateway-side.
    pub auth: McpAuth,
    /// Per-operation deadline. Defaults to [`DEFAULT_UPSTREAM_TIMEOUT`].
    pub timeout: Duration,
    /// Protocol revision the session is opened with. Defaults to the
    /// legacy `initialize` handshake.
    pub protocol: McpProtocol,
    /// Inbound client headers this server's `forward_client_headers`
    /// admits, resolved per request against the calling agent's own
    /// request. Empty when the server configures none, or when nothing the
    /// agent sent matched.
    ///
    /// Independent of `auth`, which stays the gateway's own credential —
    /// except when both name the same header, where the forwarded value
    /// wins and the gateway's is not sent at all.
    pub forwarded_client_headers: Vec<(HeaderName, HeaderValue)>,
}

// Manual so a `Bearer` token cannot leak through `McpUpstream`'s `Debug`
// (delegates to the redacting `McpAuth` impl above).
impl std::fmt::Debug for McpUpstream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpUpstream")
            .field("url", &redact_url_query(&self.url))
            .field("auth", &self.auth)
            .field("timeout", &self.timeout)
            .field("protocol", &self.protocol)
            .field(
                // Names only: a forwarded header may be the caller's own
                // credential.
                "forwarded_client_headers",
                &self
                    .forwarded_client_headers
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl McpUpstream {
    /// Whether a forwarded client header takes the place of the credential the
    /// gateway would present in `authorization`.
    fn forwards_authorization(&self) -> bool {
        self.forwarded_client_headers
            .iter()
            .any(|(name, _)| name == http::header::AUTHORIZATION)
    }

    /// Drop the cached token the upstream just rejected. `false` when the
    /// credential it saw is not one the gateway can obtain afresh.
    fn discard_token(&self) -> bool {
        match &self.auth {
            McpAuth::OAuth2(cfg)
                if !aisix_core::brings_api_credential(&self.forwarded_client_headers) =>
            {
                crate::oauth::invalidate(cfg)
            }
            McpAuth::TokenExchange(auth) if !self.forwards_authorization() => auth.invalidate(),
            _ => return false,
        }
        true
    }

    /// Build an unauthenticated upstream with the default timeout.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            auth: McpAuth::None,
            timeout: DEFAULT_UPSTREAM_TIMEOUT,
            protocol: McpProtocol::default(),
            forwarded_client_headers: Vec::new(),
        }
    }

    /// Deliver the client headers this server forwards, as already
    /// resolved against the inbound request.
    pub fn with_forwarded_client_headers(
        mut self,
        forwarded: Vec<(HeaderName, HeaderValue)>,
    ) -> Self {
        self.forwarded_client_headers = forwarded;
        self
    }

    /// Select the protocol revision the session is opened with.
    pub fn with_protocol(mut self, protocol: McpProtocol) -> Self {
        self.protocol = protocol;
        self
    }

    /// Set Bearer auth (raw token, no `Bearer ` prefix).
    pub fn with_bearer(mut self, token: impl Into<String>) -> Self {
        self.auth = McpAuth::Bearer(token.into());
        self
    }

    /// Set API-key auth (sent as `x-api-key: <key>`).
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.auth = McpAuth::ApiKey(key.into());
        self
    }

    /// Set OAuth 2.0 client-credentials auth.
    pub fn with_oauth2(mut self, config: OAuthClientConfig) -> Self {
        self.auth = McpAuth::OAuth2(config);
        self
    }

    /// Fill the caller-held halves of [`McpAuth::Delegate`] and
    /// [`McpAuth::TokenExchange`] from this request's caller. Other auth
    /// types are gateway-held and unaffected.
    pub fn with_caller_credentials(mut self, caller: &CallerCredentials) -> Self {
        match &mut self.auth {
            McpAuth::Delegate(value) => *value = caller.delegated_authorization.clone(),
            McpAuth::TokenExchange(auth) => {
                auth.subject = caller.subject_token.clone().map(SubjectToken);
            }
            McpAuth::UserOAuth(auth) => auth.caller = caller.user_oauth.clone(),
            _ => {}
        }
        self
    }

    /// Override the per-operation deadline.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

/// One tool advertised by an upstream server.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct McpTool {
    /// The tool's name, as the upstream advertises it (no gateway prefix yet).
    pub name: String,
    /// Human-readable description, if the server provides one.
    pub description: Option<String>,
    /// JSON Schema for the tool's arguments.
    pub input_schema: Arc<serde_json::Map<String, serde_json::Value>>,
    /// The rest is what clients show the user and check results with. The
    /// gateway reads none of it.
    pub title: Option<String>,
    pub output_schema: Option<Arc<serde_json::Map<String, serde_json::Value>>>,
    pub annotations: Option<ToolAnnotations>,
    pub icons: Option<Vec<Icon>>,
    pub meta: Option<MetaObject>,
}

/// The outcome of a `tools/call`, normalised off the wire shape.
#[derive(Debug, Clone, PartialEq)]
pub struct McpToolResult {
    /// The content blocks the tool returned, as a JSON array (text, images,
    /// resource links, …). Left as raw JSON here; the downstream endpoint
    /// shapes it for the agent.
    pub content: serde_json::Value,
    /// The tool's structured result, when it returns one (MCP `structuredContent`).
    /// A tool may return only structured content with an empty `content` array.
    pub structured_content: Option<serde_json::Value>,
    /// Whether the upstream flagged this result as a tool-level error.
    pub is_error: bool,
    /// The HTTP status an error result stands for, when the gateway rendered
    /// an upstream's non-2xx answer as a tool-level error.
    pub upstream_status: Option<u16>,
}

/// The gateway's view of one upstream MCP server. Implemented by
/// [`RmcpBridge`]; kept as a trait so the rest of the data plane depends on
/// this surface rather than on `rmcp`, and so the upstream can be stubbed in
/// higher-layer tests.
#[async_trait]
pub trait McpBridge: Send + Sync {
    /// List the tools the upstream currently exposes.
    async fn list_tools(&self) -> Result<Vec<McpTool>, McpError>;

    /// Invoke a tool by name with the given JSON arguments. `arguments` must
    /// be a JSON object or `null` (no arguments); anything else is rejected.
    async fn call_tool(
        &self,
        name: &str,
        arguments: serde_json::Value,
    ) -> Result<McpToolResult, McpError>;

    /// Obtain, without running any MCP operation, the upstream credential an
    /// `oauth2_token_exchange` server needs for the current caller (see
    /// `McpGateway::preflight_upstream_auth`). Every other bridge has nothing
    /// to check.
    async fn preflight_auth(&self) -> Result<(), McpError> {
        Ok(())
    }
}

/// `rmcp`-backed [`McpBridge`]: holds one running client session to the
/// upstream. Dropping it tears the session down.
pub struct RmcpBridge {
    running: RunningService<RoleClient, ClientConfig>,
    timeout: Duration,
    protocol: McpProtocol,
    redactor: ErrorRedactor,
    /// After `running`, so the session is closed before its requests are ended.
    _requests: SessionGuard,
}

/// Base transport configuration for one upstream connection.
///
/// `reinit_on_expired_session = false` overrides the rmcp default to keep
/// "one inbound call = one upstream execution" true. On a session-expired 404
/// the SDK default transparently re-runs `initialize` and RE-SENDS the
/// in-flight request — for `tools/call` that is a silent second execution of
/// a possibly side-effectful tool, outside quota and budget accounting (the
/// session-layer sibling of the MRTR auto-retry disabled in
/// [`McpBridge::call_tool`]). The gateway surfaces the failure instead;
/// [`EphemeralBridge`] opens a fresh session on the next operation anyway.
///
/// One upstream message (a JSON response body or a single SSE event) is
/// capped at [`MAX_UPSTREAM_MESSAGE_BYTES`] whichever framing it arrives in.
fn transport_config(url: &str) -> StreamableHttpClientTransportConfig {
    let mut config = StreamableHttpClientTransportConfig::with_uri(url.to_string());
    config.reinit_on_expired_session = false;
    config.max_json_response_size = MAX_UPSTREAM_MESSAGE_BYTES;
    config.max_sse_event_size = MAX_UPSTREAM_MESSAGE_BYTES;
    config
}

fn transport_error_redactor(
    url: &str,
    bearer_token: Option<&str>,
    headers: &HashMap<HeaderName, HeaderValue>,
) -> ErrorRedactor {
    headers
        .iter()
        .filter_map(|(name, value)| Some((name, std::str::from_utf8(value.as_bytes()).ok()?)))
        .fold(
            ErrorRedactor::default()
                .url_query(url)
                .secret(bearer_token.unwrap_or_default()),
            |redactor, (name, value)| {
                if name == http::header::AUTHORIZATION {
                    if let Some((_, token)) = value
                        .trim_ascii()
                        .split_once([' ', '\t'])
                        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
                    {
                        return redactor.secret(value).secret(token.trim_ascii());
                    }
                }
                redactor.header_value(value)
            },
        )
}

/// Bounds the memory one upstream message can take against a hostile or
/// broken upstream. Kept well above what MCP clients themselves accept
/// (Claude Code already fails at 16 MiB), so a result a client could use is
/// never the one the gateway refuses.
pub(crate) const MAX_UPSTREAM_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

impl RmcpBridge {
    /// Open a session to `upstream`: build the Streamable HTTP transport
    /// (injecting gateway-held auth — for `oauth2` this mints or reuses a
    /// cached access token first) and run the startup lifecycle selected by
    /// [`McpUpstream::protocol`] — the `initialize` handshake by default,
    /// or handshake-free `server/discover` for `2026-07-28` upstreams. The
    /// whole sequence, token minting included, is bounded by the upstream's
    /// timeout.
    ///
    /// An upstream `401` drops a cached minted or exchanged token and the
    /// connect is retried once with a fresh one.
    pub async fn connect(upstream: &McpUpstream) -> Result<Self, McpError> {
        with_fresh_token_on_401(upstream, || {
            Self::connect_once(upstream, tokio::time::Instant::now() + upstream.timeout)
        })
        .await
    }

    async fn connect_once(
        upstream: &McpUpstream,
        deadline: tokio::time::Instant,
    ) -> Result<Self, ConnectFailure> {
        // One deadline for the whole sequence. The upstream credential is
        // obtained outside `establish` so that a token exchange running out
        // of it is reported as the identity provider being unavailable, not
        // as the upstream failing to connect.
        // Gateway credential and forwarded client headers are
        // resolved into one header set rather than one arm each,
        // because they can name the same slot: an operator who lists
        // `authorization` in `forward_client_headers` is choosing the
        // caller's own credential over the gateway's, and the upstream
        // must receive exactly one of them.
        //
        // The claimed set is read before anything fills a slot, so
        // suppressing the gateway credential and delivering the
        // forwarded value cannot disagree.
        let forwarded = &upstream.forwarded_client_headers;
        let claims = |name: &str| forwarded.iter().any(|(n, _)| n.as_str() == name);
        // A credential the gateway holds is not sent beside one of the
        // caller's, whichever slot either is in. One that is itself the
        // caller's yields only to a forward of its own slot.
        let replaced = aisix_core::brings_api_credential(forwarded);
        let mut custom: HashMap<HeaderName, HeaderValue> = HashMap::new();
        let mut auth_header: Option<String> = None;
        match &upstream.auth {
            McpAuth::None => {}
            McpAuth::Bearer(token) => {
                if !replaced {
                    auth_header = Some(token.clone());
                }
            }
            McpAuth::ApiKey(key) => {
                if !replaced {
                    // A key with non-header-safe bytes is a clean config error,
                    // not a panic — and the key itself never enters the message.
                    let mut value = HeaderValue::from_str(key).map_err(|_| {
                        McpError::credential_failure(
                            "upstream API key is not a valid HTTP header value",
                        )
                    })?;
                    // Marks the value opaque to `Debug` formatting of the
                    // header map, mirroring this module's redaction posture.
                    value.set_sensitive(true);
                    custom.insert(HeaderName::from_static(API_KEY_HEADER), value);
                }
            }
            McpAuth::Unresolved { reason, exchanges } => {
                let replaced = if *exchanges {
                    claims("authorization")
                } else {
                    replaced
                };
                if !replaced {
                    return Err(McpError::UnresolvedSecret(reason.clone()).into());
                }
            }
            McpAuth::OAuth2(cfg) => {
                // Minted only when it will actually be sent: a token a
                // forwarded header is about to displace is a round trip
                // to the identity provider whose only possible effect is
                // failing a request that did not need it.
                if !replaced {
                    auth_header = Some(crate::oauth::token(cfg, deadline).await?);
                }
            }
            McpAuth::Delegate(value) => {
                // Relayed as the caller sent it, scheme included.
                if let (false, Some(value)) = (claims("authorization"), value) {
                    let mut value = value.clone();
                    value.set_sensitive(true);
                    custom.insert(http::header::AUTHORIZATION, value);
                }
            }
            McpAuth::TokenExchange(auth) => {
                if !claims("authorization") {
                    auth_header = Some(auth.token(deadline).await?);
                }
            }
            McpAuth::UserOAuth(auth) => {
                auth_header = Some(
                    tokio::time::timeout_at(deadline, auth.token())
                        .await
                        .map_err(|_| {
                            McpError::credential_failure(
                                "fetching the upstream MCP credential timed out",
                            )
                        })??,
                );
            }
        }
        for (name, value) in forwarded {
            custom.insert(name.clone(), value.clone());
        }
        let redactor = transport_error_redactor(&upstream.url, auth_header.as_deref(), &custom);
        // Dropped on every way out of here but success, which ends whatever the
        // transport still has in flight.
        let (client, requests) = SessionHttpClient::new(shared_http_client());
        let establish = async {
            // Through `with_client(client, ..)` so the
            // transport inherits the deployment's `upstream.*` connection
            // settings — `from_uri`/`from_config` would build rmcp's own
            // default client with none of them — and through
            // `transport_config` for the pinned transport defaults.
            let mut config = transport_config(&upstream.url);
            if let Some(token) = auth_header {
                config = config.auth_header(token);
            }
            if !custom.is_empty() {
                config = config.custom_headers(custom);
            }
            let transport = StreamableHttpClientTransport::with_client(client, config);
            // Lifecycle follows the configured protocol revision; the same
            // handler serves both paths. Its version is pinned, not the
            // SDK default: that is the newest revision rmcp knows, which has
            // no `initialize` handshake, so the legacy path would ask every
            // upstream for it. The Discover path takes its version from
            // `preferred_versions` instead.
            let lifecycle = match upstream.protocol {
                McpProtocol::LegacyHandshake => ClientLifecycleMode::Initialize,
                // Discover, NOT Auto: a server that answers `server/discover`
                // with an error must fail the connect visibly. `Auto` would
                // silently retry the legacy handshake, hiding real
                // misconfiguration and version drift.
                McpProtocol::V20260728 => ClientLifecycleMode::Discover {
                    preferred_versions: vec![ProtocolVersion::V_2026_07_28],
                },
            };
            crate::gateway::note_tool_dispatch();
            ClientConfig::default()
                .with_protocol_version(ProtocolVersion::V_2025_11_25)
                .serve_with_lifecycle(transport, lifecycle)
                .await
                .map_err(|error| init_error(error, &redactor))
        };
        let running = tokio::time::timeout_at(deadline, establish)
            .await
            .map_err(|_| connect_timed_out())??;
        // rmcp 3.x ships a client response cache that is ENABLED by default
        // (`ClientCacheConfig::default()`), keyed per peer and honoring the
        // server's `ttlMs`/`cacheScope` hints. A pooled or persistent bridge
        // is shared across every AISIX caller that reaches the same
        // upstream, so a cached upstream response would be served across
        // principals — a cross-tenant leak the SDK's own migration guide
        // warns about (`private_partition`). Today's production path
        // (`EphemeralBridge`) reconnects per operation, so this pins the
        // posture BEFORE the "connection pooling is a later optimization"
        // note above ever lands. The gateway's caching story is a wire-level
        // hint only (no cache engine), so the cache is disabled outright
        // rather than partitioned. Do not re-enable without keying the
        // partition to the calling principal.
        running
            .peer()
            .set_response_cache_config(ClientCacheConfig::disabled())
            .await;
        Ok(Self {
            running,
            timeout: upstream.timeout,
            protocol: upstream.protocol,
            redactor,
            _requests: requests,
        })
    }
}

/// Run `attempt`; if the upstream answers `401` to a token the gateway minted
/// or exchanged, drop that token and run it once more with a fresh one. A
/// token revoked before its reported expiry would otherwise fail every
/// operation until then. A fresh token rejected too is not kept either.
///
/// The retry cannot repeat a tool's side effects: a server that answered `401`
/// did not run it.
async fn with_fresh_token_on_401<T, F>(
    upstream: &McpUpstream,
    attempt: impl Fn() -> F,
) -> Result<T, McpError>
where
    F: std::future::Future<Output = Result<T, ConnectFailure>>,
{
    match attempt().await {
        Err(ConnectFailure::Unauthorized(_)) if upstream.discard_token() => {}
        other => return other.map_err(ConnectFailure::into_error),
    }
    attempt().await.map_err(|failure| {
        if matches!(failure, ConnectFailure::Unauthorized(_)) {
            upstream.discard_token();
        }
        failure.into_error()
    })
}

impl RmcpBridge {
    /// The tools of every page that could be read, and what ended the list
    /// before its last one.
    async fn list_pages(&self, deadline: tokio::time::Instant) -> (Vec<McpTool>, Option<McpError>) {
        let mut tools = Vec::new();
        let mut names = HashSet::new();
        let mut asked: HashSet<String> = HashSet::new();
        let mut cursor: Option<String> = None;
        loop {
            let params = cursor
                .take()
                .map(|cursor| PaginatedRequestParams::default().with_cursor(Some(cursor)));
            let page = tokio::time::timeout_at(deadline, self.running.list_tools(params))
                .await
                .map_err(|_| McpError::Request("upstream tools/list timed out".to_string()))
                .and_then(|page| {
                    page.map_err(|error| request_error(error, "tools/list", &self.redactor))
                });
            let page = match page {
                Ok(page) => page,
                Err(error) => return (tools, Some(error)),
            };
            // A server that ignores the cursor sends the same page again.
            tools.extend(
                page.tools
                    .into_iter()
                    .filter(|tool| names.insert(tool.name.clone()))
                    .map(into_mcp_tool),
            );
            match page.next_cursor {
                // A server that hands out a cursor twice would never end, and
                // some end their list with an empty one.
                Some(next) if !next.is_empty() && asked.insert(next.clone()) => cursor = Some(next),
                _ => return (tools, None),
            }
        }
    }
}

/// Whether only the caller can settle `error`, by signing in again or by what
/// the identity provider asks of them. They have to be told.
fn asks_the_caller(error: &McpError) -> bool {
    use crate::error::{TokenExchangeFailure, UserOAuthFailure};
    match error {
        McpError::UserOAuth(error) => error.failure == UserOAuthFailure::AuthorizationRequired,
        McpError::TokenExchange(error) => {
            matches!(error.failure, TokenExchangeFailure::SubjectRejected { .. })
        }
        _ => false,
    }
}

/// The pages before the one that failed hold tools that can be used.
fn keep_listed((tools, error): (Vec<McpTool>, Option<McpError>)) -> Result<Vec<McpTool>, McpError> {
    match error {
        Some(error) if tools.is_empty() => Err(error),
        Some(error) => {
            tracing::warn!(
                error = %error,
                listed = tools.len(),
                "upstream tools/list stopped before its last page",
            );
            Ok(tools)
        }
        None => Ok(tools),
    }
}

fn connect_timed_out() -> McpError {
    McpError::Upstream {
        failure: ToolCallFailure::Timeout("upstream MCP session startup timed out".to_string()),
        detail: "failed to connect to upstream MCP server: upstream MCP connect timed out"
            .to_string(),
    }
}

/// A failed attempt at an upstream, with a `401` kept apart so that
/// [`with_fresh_token_on_401`] can act on it.
enum ConnectFailure {
    Unauthorized(McpError),
    Other(McpError),
}

impl ConnectFailure {
    fn into_error(self) -> McpError {
        match self {
            ConnectFailure::Unauthorized(error) | ConnectFailure::Other(error) => error,
        }
    }
}

impl From<McpError> for ConnectFailure {
    fn from(error: McpError) -> Self {
        match error {
            McpError::Unauthorized(_) => ConnectFailure::Unauthorized(error),
            other => ConnectFailure::Other(other),
        }
    }
}

/// Bound an upstream-derived error message for logging: control characters
/// (log-injection vectors) are stripped and the text is truncated, since a
/// bare non-success response embeds the upstream's body verbatim.
pub(crate) fn sanitize_error_message(message: &str) -> String {
    const MAX_LEN: usize = 256;
    let cleaned: String = message
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    if cleaned.chars().count() <= MAX_LEN {
        cleaned
    } else {
        let truncated: String = cleaned.chars().take(MAX_LEN).collect();
        format!("{truncated}…")
    }
}

/// Whether a failed `initialize` handshake was an upstream `401 Unauthorized`.
///
/// The reqwest transport surfaces a 401 in one of two stable shapes (rmcp is
/// pinned exactly, so these cannot drift silently): a 401 carrying a
/// `WWW-Authenticate` header becomes `StreamableHttpError::AuthRequired`, and
/// one without becomes `UnexpectedServerResponse("HTTP 401 …")` — its body
/// is never parsed as JSON-RPC, so a revoked token is always recognized
/// here, whatever the upstream put in the body. Both arrive here inside
/// `ClientInitializeError::TransportError` as the type-erased transport error;
/// the downcast names rmcp's own reqwest (`rmcp_reqwest`, the 0.13 line — not
/// the workspace 0.12) so the types match. An upstream that lets the handshake
/// through and rejects the request after it is recognized by [`request_error`].
fn init_error_is_unauthorized(error: &ClientInitializeError) -> bool {
    let ClientInitializeError::TransportError { error, .. } = error else {
        return false;
    };
    transport_error_is_unauthorized(error)
}

fn init_error(error: ClientInitializeError, redactor: &ErrorRedactor) -> ConnectFailure {
    let failure = init_failure(&error);
    let detail = match &error {
        ClientInitializeError::TransportError { error, context } => {
            format!("{context}: {}", transport_error_detail(error, redactor))
        }
        ClientInitializeError::JsonRpcError(data) => match discover_rejection_status(data) {
            Some(status) => format!("server/discover rejected with HTTP {status}"),
            None => rpc_error_detail(data, redactor),
        },
        ClientInitializeError::ExpectedInitResponse(_)
        | ClientInitializeError::ExpectedInitResult(_) => {
            "unexpected response during upstream MCP session startup".to_string()
        }
        _ => log_detail(&error.to_string(), redactor),
    };
    let unauthorized = init_error_is_unauthorized(&error);
    let error = match failure {
        Some(failure) => McpError::Upstream {
            failure,
            detail: format!("failed to connect to upstream MCP server: {detail}"),
        },
        None => McpError::Connect(detail),
    };
    if unauthorized {
        ConnectFailure::Unauthorized(error)
    } else {
        ConnectFailure::Other(error)
    }
}

fn request_error(error: rmcp::ServiceError, operation: &str, redactor: &ErrorRedactor) -> McpError {
    let detail = match &error {
        rmcp::ServiceError::TransportSend(transport) => {
            let detail = transport_error_detail(transport, redactor);
            if transport_error_is_unauthorized(transport) {
                return McpError::Unauthorized(format!("{operation}: {detail}"));
            }
            detail
        }
        rmcp::ServiceError::McpError(data) => rpc_error_detail(data, redactor),
        _ => log_detail(&error.to_string(), redactor),
    };
    let detail = format!("{operation}: {detail}");
    match service_failure(&error, operation) {
        Some(failure) => McpError::Upstream {
            failure,
            detail: format!("upstream MCP request failed: {detail}"),
        },
        None => McpError::Request(detail),
    }
}

fn log_detail(text: &str, redactor: &ErrorRedactor) -> String {
    sanitize_error_message(&redactor.redact(text))
}

fn rpc_error_detail(data: &ErrorData, redactor: &ErrorRedactor) -> String {
    format!(
        "JSON-RPC error {}: {}",
        data.code.0,
        log_detail(&data.message, redactor)
    )
}

fn service_failure(error: &rmcp::ServiceError, operation: &str) -> Option<ToolCallFailure> {
    let phase = format!("upstream MCP {operation}");
    match error {
        rmcp::ServiceError::McpError(data) => Some(ToolCallFailure::JsonRpc(data.code.0)),
        rmcp::ServiceError::TransportSend(transport) => transport_failure(transport, &phase),
        rmcp::ServiceError::TransportClosed => Some(ToolCallFailure::Transport(format!(
            "{phase} failed: connection closed"
        ))),
        rmcp::ServiceError::Timeout { .. } => {
            Some(ToolCallFailure::Timeout(format!("{phase} timed out")))
        }
        rmcp::ServiceError::UnexpectedResponse => Some(ToolCallFailure::Undecodable(format!(
            "{phase} returned an undecodable response"
        ))),
        _ => None,
    }
}

fn init_failure(error: &ClientInitializeError) -> Option<ToolCallFailure> {
    match error {
        ClientInitializeError::TransportError { error, .. } => {
            transport_failure(error, "upstream MCP session startup")
        }
        ClientInitializeError::JsonRpcError(data) => Some(discover_rejection_status(data).map_or(
            ToolCallFailure::JsonRpc(data.code.0),
            ToolCallFailure::UpstreamStatus,
        )),
        ClientInitializeError::ConnectionClosed(_) => Some(ToolCallFailure::Transport(
            "upstream MCP session startup failed: connection closed".to_string(),
        )),
        ClientInitializeError::NoCompatibleProtocolVersion { .. } => {
            Some(ToolCallFailure::Undecodable(
                "upstream MCP session startup found no compatible protocol version".to_string(),
            ))
        }
        ClientInitializeError::ExpectedInitResponse(_)
        | ClientInitializeError::ExpectedInitResult(_)
        | ClientInitializeError::ConflictInitResponseId(_, _) => {
            Some(ToolCallFailure::Undecodable(
                "upstream MCP session startup returned an undecodable response".to_string(),
            ))
        }
        _ => None,
    }
}

/// The HTTP status of a 4xx answer to `server/discover`. rmcp hands such an
/// answer to the lifecycle as a JSON-RPC `invalid_request` it synthesizes,
/// `server/discover rejected with HTTP <status>: <body>`, rather than as a
/// transport error, so the status is read back out of that text.
fn discover_rejection_status(data: &ErrorData) -> Option<u16> {
    if data.code != ErrorCode::INVALID_REQUEST {
        return None;
    }
    http_status_of(
        data.message
            .strip_prefix("server/discover rejected with ")?,
    )
}

/// What a failed send says about the upstream. The shapes left over are the
/// gateway's own transport plumbing, which say nothing about it.
fn transport_failure(
    error: &rmcp::transport::DynamicTransportError,
    phase: &str,
) -> Option<ToolCallFailure> {
    let error = error
        .error
        .downcast_ref::<StreamableHttpError<rmcp_reqwest::Error>>()?;
    let undecodable =
        |reason: &str| Some(ToolCallFailure::Undecodable(format!("{phase} {reason}")));
    match error {
        StreamableHttpError::AuthRequired(_) => Some(ToolCallFailure::UpstreamStatus(401)),
        StreamableHttpError::InsufficientScope(_) => Some(ToolCallFailure::UpstreamStatus(403)),
        StreamableHttpError::SessionExpired => Some(ToolCallFailure::UpstreamStatus(404)),
        StreamableHttpError::UnexpectedServerResponse(message) => {
            Some(http_status_of(message).map_or_else(
                || {
                    ToolCallFailure::Undecodable(format!(
                        "{phase} returned an undecodable response"
                    ))
                },
                ToolCallFailure::UpstreamStatus,
            ))
        }
        StreamableHttpError::HttpStatus(status) => {
            Some(ToolCallFailure::UpstreamStatus(status.status))
        }
        StreamableHttpError::Client(client) if client.is_timeout() => {
            Some(ToolCallFailure::Timeout(format!("{phase} timed out")))
        }
        StreamableHttpError::ControlRequestTimeout => {
            Some(ToolCallFailure::Timeout(format!("{phase} timed out")))
        }
        StreamableHttpError::Client(client) => Some(ToolCallFailure::transport(
            &format!("{phase} failed"),
            client,
        )),
        StreamableHttpError::Io(error) => Some(ToolCallFailure::transport(
            &format!("{phase} failed"),
            error,
        )),
        StreamableHttpError::Sse(SseError::Body(error)) => Some(ToolCallFailure::transport(
            &format!("{phase} failed while reading the response"),
            error.as_ref(),
        )),
        StreamableHttpError::ResponseBodyTooLarge { .. } => Some(ToolCallFailure::Transport(
            format!("{phase} response exceeded the size limit"),
        )),
        StreamableHttpError::Sse(_) => undecodable("returned an invalid event stream"),
        StreamableHttpError::UnexpectedEndOfStream => {
            undecodable("response ended before the JSON-RPC result")
        }
        StreamableHttpError::UnexpectedContentType(_) => {
            undecodable("returned an unsupported response content type")
        }
        StreamableHttpError::Deserialize(_) => undecodable("returned malformed JSON"),
        StreamableHttpError::MissingSessionIdInResponse => {
            undecodable("response did not include a session ID")
        }
        _ => None,
    }
}

/// The status in rmcp's `HTTP <status>: <body>` text. Anchored to the prefix,
/// so an upstream body cannot supply one.
fn http_status_of(message: &str) -> Option<u16> {
    let rest = message.strip_prefix("HTTP ")?;
    rest.get(..3)?.parse().ok()
}

fn transport_error_detail(
    error: &rmcp::transport::DynamicTransportError,
    redactor: &ErrorRedactor,
) -> String {
    use std::error::Error as _;
    let transport = error
        .error
        .downcast_ref::<StreamableHttpError<rmcp_reqwest::Error>>();
    let (client, cause) = match transport {
        // These variants can contain the upstream's raw response preview.
        Some(StreamableHttpError::UnexpectedServerResponse(message)) => {
            return http_status_of(message).map_or_else(
                || "upstream returned an undecodable response".to_string(),
                |status| format!("upstream returned HTTP {status}"),
            );
        }
        Some(StreamableHttpError::AuthRequired(_)) => {
            return "HTTP 401: authentication required".into()
        }
        Some(StreamableHttpError::InsufficientScope(_)) => {
            return "HTTP 403: insufficient scope".into()
        }
        Some(StreamableHttpError::Client(client)) => (Some(client), client.source()),
        Some(StreamableHttpError::Sse(SseError::Body(body))) => {
            (body.downcast_ref::<rmcp_reqwest::Error>(), body.source())
        }
        Some(StreamableHttpError::Deserialize(_)) => {
            return "upstream returned malformed JSON".into()
        }
        _ => (None, None),
    };
    // The rmcp wrapper hides the reqwest source chain. Keep its cause even
    // if a long URL fills the bound on the top-level detail.
    let url = client.and_then(|client| client.url());
    let log = |text: String| match url {
        Some(url) => log_detail(
            &text.replace(url.as_str(), &aisix_gateway::redact_url(url)),
            redactor,
        ),
        None => log_detail(&text, redactor),
    };
    let mut detail = log(error.to_string());
    if let Some(cause) = cause {
        detail.push_str(": ");
        detail.push_str(&log(aisix_gateway::error_with_causes(cause)));
    }
    detail
}

fn transport_error_is_unauthorized(error: &rmcp::transport::DynamicTransportError) -> bool {
    match error
        .error
        .downcast_ref::<StreamableHttpError<rmcp_reqwest::Error>>()
    {
        Some(StreamableHttpError::AuthRequired(_)) => true,
        Some(StreamableHttpError::UnexpectedServerResponse(message)) => {
            // Anchored to the prefix: the format is `HTTP <status>: <body>`,
            // so an upstream body can never fake a 401 here.
            message.starts_with("HTTP 401")
        }
        _ => false,
    }
}

#[async_trait]
impl McpBridge for RmcpBridge {
    async fn list_tools(&self) -> Result<Vec<McpTool>, McpError> {
        let deadline = tokio::time::Instant::now() + self.timeout;
        keep_listed(self.list_pages(deadline).await)
    }

    async fn call_tool(
        &self,
        name: &str,
        arguments: serde_json::Value,
    ) -> Result<McpToolResult, McpError> {
        let mut params = CallToolRequestParams::new(name.to_string());
        params = match arguments {
            serde_json::Value::Null => params,
            serde_json::Value::Object(map) => params.with_arguments(map),
            _ => {
                return Err(McpError::Request(
                    "tool arguments must be a JSON object or null".to_string(),
                ))
            }
        };
        // `call_tool_once`, NOT `call_tool`: the 3.x high-level helper drives
        // MRTR (SEP-2322) automatically — on an `input_required` result it
        // re-sends the request with client-fulfilled inputs, up to
        // `DEFAULT_MRTR_MAX_ROUNDS` (10) upstream round trips for ONE inbound
        // call. That would silently multiply upstream cost and defeat every
        // per-call quota, budget, and timeout assumption in the gateway. The
        // `_once` variant sends exactly one request; a non-final response is
        // surfaced as a clean tool failure instead of a hidden retry loop.
        let deadline = tokio::time::Instant::now() + self.timeout;
        // From 2026-07-28 on a tool's schema can ask for arguments to be
        // repeated in headers. rmcp does so for the tools it has seen listed
        // in this session, and without them the server refuses the call before
        // running the tool: list, then send it once more.
        let again = (self.protocol == McpProtocol::V20260728).then(|| params.clone());
        let response = tokio::time::timeout_at(deadline, async {
            crate::gateway::note_tool_dispatch();
            let response = self.running.call_tool_once(params).await;
            let response = match (response, again) {
                (Err(ServiceError::McpError(refused)), Some(params))
                    if refused.code == ErrorCode::HEADER_MISMATCH =>
                {
                    match self.list_pages(deadline).await {
                        // No tool has run, so the call can start over with a
                        // fresh token.
                        (_, Some(error @ McpError::Unauthorized(_))) => return Err(error),
                        (tools, Some(_)) if tools.is_empty() => {
                            Err(ServiceError::McpError(refused))
                        }
                        _ => self.running.call_tool_once(params).await,
                    }
                }
                (response, _) => response,
            };
            response.map_err(|error| request_error(error, "tools/call", &self.redactor))
        })
        .await
        .map_err(|_| McpError::Upstream {
            failure: ToolCallFailure::Timeout("upstream MCP tools/call timed out".to_string()),
            detail: "upstream MCP request failed: upstream tools/call timed out".to_string(),
        })??;
        let result = match response {
            CallToolResponse::Complete(result) => result,
            CallToolResponse::InputRequired(_) => {
                return Err(McpError::reported(ToolCallFailure::Undecodable(
                    "upstream tool requires additional interactive input (MRTR), which the \
                     gateway does not relay"
                        .to_string(),
                )))
            }
            CallToolResponse::Task(_) => {
                return Err(McpError::reported(ToolCallFailure::Undecodable(
                    "upstream tool deferred to an asynchronous task, which the gateway does \
                     not support"
                        .to_string(),
                )))
            }
            _ => {
                return Err(McpError::reported(ToolCallFailure::Undecodable(
                    "upstream returned an unsupported tools/call response kind".to_string(),
                )))
            }
        };
        let content = serde_json::to_value(&result.content)
            .map_err(|e| McpError::Request(format!("failed to encode tool result: {e}")))?;
        Ok(McpToolResult {
            content,
            structured_content: result.structured_content,
            is_error: result.is_error.unwrap_or(false),
            upstream_status: None,
        })
    }
}

/// Normalise an `rmcp` `Tool` into our [`McpTool`] DTO.
fn into_mcp_tool(tool: rmcp::model::Tool) -> McpTool {
    McpTool {
        name: tool.name.into_owned(),
        description: tool.description.map(|d| d.into_owned()),
        input_schema: tool.input_schema,
        title: tool.title,
        output_schema: tool.output_schema,
        annotations: tool.annotations,
        icons: tool.icons,
        meta: tool.meta,
    }
}

/// Build the connection parameters for an upstream from its registered
/// [`McpServer`] resource: maps `auth_type` and its credential fields to
/// [`McpAuth`] and `timeout_ms` to the per-operation deadline.
///
/// Stays permissive on purpose: fields a mis-configured resource left unset
/// map to empty strings rather than erroring here. The credential exchange
/// then fails cleanly at connect time and that server degrades like any
/// unreachable upstream (its tools drop out of `tools/list`, the failure is
/// logged), instead of one bad row poisoning snapshot loading.
/// Whether a URL sends its traffic over cleartext HTTP. Matches how the
/// HTTP stack will actually treat it (the URL parser lowercases the scheme
/// and strips leading whitespace), so `HTTP://` and `" http://"` are
/// flagged too; `https://` never is.
fn is_cleartext(url: &str) -> bool {
    let trimmed = url.trim_start();
    trimmed
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"))
}

/// The cleartext-credential findings for a registered server: which
/// gateway-held secret travels over plain HTTP, and to which URL. Applies
/// to every credentialed auth type against an `http://` server URL —
/// `type: mcp` and `type: openapi` rows share these fields — plus, for
/// `oauth2`, a cleartext `token_url` (it carries the client secret; a
/// distinct finding even when `token_url` equals `url`). Pure, so tests
/// pin the selection.
pub(crate) fn cleartext_findings(server: &McpServer) -> Vec<(&'static str, String)> {
    let mut findings = Vec::new();
    match server.auth_type {
        McpAuthType::None => {}
        McpAuthType::OauthDelegate => {
            if is_cleartext(&server.url) {
                findings.push(("the caller's relayed upstream token", server.url.clone()));
            }
        }
        _ => {
            if is_cleartext(&server.url) {
                findings.push(("the gateway-held upstream credential", server.url.clone()));
            }
        }
    }
    let token_url = server.token_url.as_deref().unwrap_or_default();
    match server.auth_type {
        McpAuthType::OAuth2 if is_cleartext(token_url) => {
            findings.push(("the OAuth client secret", token_url.to_string()));
        }
        McpAuthType::OAuth2TokenExchange if is_cleartext(token_url) => {
            findings.push((
                "the OAuth client secret and the caller's token",
                token_url.to_string(),
            ));
        }
        McpAuthType::OAuth2AuthorizationCode if is_cleartext(token_url) => {
            findings.push(("the users' upstream OAuth tokens", token_url.to_string()));
        }
        _ => {}
    }
    findings
}

/// Warn — once per distinct finding per process — that a credential travels
/// unencrypted. Deliberately a warning, not a rejection: plain-HTTP
/// upstreams inside a private network are a lawful, common deployment, and
/// request behavior (including redirect handling) stays aligned with the
/// reference SDK baseline (#879). Deduped on the (server, finding, url)
/// tuple because the gateway is rebuilt from the snapshot on every request
/// — an undeduped warn would log per call.
pub(crate) fn warn_cleartext_credential(server: &McpServer) {
    use std::sync::{Mutex, OnceLock};
    type Warned = std::collections::HashSet<(String, &'static str, String)>;
    static WARNED: OnceLock<Mutex<Warned>> = OnceLock::new();
    for (what, url) in cleartext_findings(server) {
        let mut warned = WARNED
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if warned.insert((server.name.clone(), what, url.clone())) {
            tracing::warn!(
                server = %server.name,
                url = %redact_url_query(&url),
                "{what} is sent over cleartext http; anyone on the network path can read \
                 it — serve this upstream over https"
            );
        }
    }
}

/// Header slots the MCP transport itself owns on this hop.
///
/// `mcp-session-id`, `mcp-protocol-version` and `last-event-id` name the
/// session the CALLER holds with this gateway, not the one the gateway
/// opens upstream, so a relayed copy identifies a session the upstream
/// never issued. rmcp refuses a custom `mcp-session-id` / `last-event-id`
/// outright — the connection then fails rather than degrades — and while
/// it does let `mcp-protocol-version` through, that one selects the
/// revision the session is opened at, which is the transport's decision
/// and not the caller's.
pub const MCP_PROTOCOL_HEADERS: &[&str] =
    &["last-event-id", "mcp-protocol-version", "mcp-session-id"];

/// The inbound client headers `server` forwards out of `client_headers`.
///
/// `None` — a gateway built from the snapshot alone, with no request
/// behind it — forwards nothing.
pub fn forwarded_client_headers(
    server: &McpServer,
    client_headers: Option<&http::HeaderMap>,
) -> Vec<(HeaderName, HeaderValue)> {
    let Some(client) = client_headers else {
        return Vec::new();
    };
    aisix_core::resolve_forwarded_client_headers(
        &server.forward_client_headers,
        client,
        MCP_PROTOCOL_HEADERS,
    )
}

/// Why the gateway cannot use `server`'s credential, empty when it can.
pub(crate) fn unresolved_secret(server: &McpServer) -> String {
    let unresolved = server.unresolved_secret.as_ref();
    unresolved.map_or_else(String::new, |unresolved| format!("MCP server {unresolved}"))
}

pub fn upstream_from_mcp_server(server: &McpServer) -> McpUpstream {
    let auth = match server.auth_type {
        McpAuthType::None => McpAuth::None,
        // Holds nothing of the gateway's.
        McpAuthType::OauthDelegate => McpAuth::Delegate(None),
        // The stored server id and the caller are filled per request
        // (`McpGateway`'s `bridge_for`). A token a user already holds needs no
        // client secret, so what does need one refuses for itself.
        McpAuthType::OAuth2AuthorizationCode => McpAuth::UserOAuth(UserOAuthAuth {
            server: UserOAuthServer::new("", server),
            caller: None,
        }),
        _ if server.unresolved_secret.is_some() => McpAuth::Unresolved {
            reason: unresolved_secret(server),
            exchanges: server.auth_type == McpAuthType::OAuth2TokenExchange,
        },
        McpAuthType::Bearer => McpAuth::Bearer(server.secret.clone().unwrap_or_default()),
        McpAuthType::ApiKey => McpAuth::ApiKey(server.secret.clone().unwrap_or_default()),
        McpAuthType::OAuth2 => McpAuth::OAuth2(OAuthClientConfig::from_mcp_server(server)),
        // The caller-held halves are filled per request
        // (`McpUpstream::with_caller_credentials`).
        McpAuthType::OAuth2TokenExchange => McpAuth::TokenExchange(TokenExchangeAuth {
            config: token_exchange_config(server),
            subject: None,
        }),
    };
    let timeout = server
        .timeout_ms
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_UPSTREAM_TIMEOUT);
    // Dated spec revisions map one-to-one onto session lifecycles; absent
    // means the legacy handshake (which negotiates among the pre-2026
    // revisions on its own).
    let protocol = match server.protocol_version {
        None => McpProtocol::LegacyHandshake,
        Some(aisix_core::McpProtocolVersion::V20260728) => McpProtocol::V20260728,
    };
    McpUpstream {
        url: server.url.clone(),
        auth,
        timeout,
        protocol,
        // Per-request, so it is attached by the gateway that holds the
        // inbound headers (`McpGateway::from_snapshot_for_request`), not
        // derived from the stored server row here.
        forwarded_client_headers: Vec::new(),
    }
}

/// The exchange parameters of an `oauth2_token_exchange` server. A row
/// missing any of them fails at exchange time, like every other incomplete
/// credential set.
pub(crate) fn token_exchange_config(server: &McpServer) -> TokenExchangeConfig {
    TokenExchangeConfig {
        profile: server.token_exchange_profile,
        token_url: server.token_url.clone().unwrap_or_default(),
        client_id: server.client_id.clone().unwrap_or_default(),
        client_secret: server.secret.clone().unwrap_or_default(),
        scopes: server.scopes.clone().unwrap_or_default(),
        server: server.name.clone(),
        server_url: server.url.clone(),
    }
}

/// An [`McpBridge`] that opens a fresh upstream session for each operation and
/// drops it when done.
///
/// The downstream `/mcp` endpoint is stateless, so the gateway holds no
/// long-lived upstream connections: every `tools/list` / `tools/call` connects,
/// runs, and disconnects. Connection pooling is a later optimization; this keeps
/// the snapshot-sourced gateway free of connection-lifecycle state, so a
/// configuration change is picked up on the next request with nothing to
/// reconcile.
pub struct EphemeralBridge {
    upstream: McpUpstream,
}

/// What an [`EphemeralBridge`] does with a session once it is open.
trait Operation<'a, T>:
    Fn(RmcpBridge, tokio::time::Instant) -> BoxFuture<'a, Result<T, McpError>>
{
}

impl<'a, T, F> Operation<'a, T> for F where
    F: Fn(RmcpBridge, tokio::time::Instant) -> BoxFuture<'a, Result<T, McpError>>
{
}

impl EphemeralBridge {
    pub fn new(upstream: McpUpstream) -> Self {
        Self { upstream }
    }
}

#[async_trait]
impl McpBridge for EphemeralBridge {
    /// The connect and the listing share one deadline: `tools/list` on the
    /// aggregated endpoint waits for its slowest server.
    async fn list_tools(&self) -> Result<Vec<McpTool>, McpError> {
        // A refused token is replaced and the list asked for again. What was
        // listed before the refusal is for when that does not help.
        let refused = Arc::new(Mutex::new(Vec::new()));
        let listed = self
            .run(|bridge, deadline| {
                let refused = refused.clone();
                async move {
                    match bridge.list_pages(deadline).await {
                        (tools, Some(error @ McpError::Unauthorized(_))) => {
                            let mut refused = refused.lock().unwrap_or_else(|p| p.into_inner());
                            if tools.len() > refused.len() {
                                *refused = tools;
                            }
                            Err(error)
                        }
                        listed => keep_listed(listed),
                    }
                }
                .boxed()
            })
            .await;
        match listed {
            Err(error) if asks_the_caller(&error) => Err(error),
            Err(error) => {
                let tools = std::mem::take(&mut *refused.lock().unwrap_or_else(|p| p.into_inner()));
                keep_listed((tools, Some(error)))
            }
            Ok(tools) => Ok(tools),
        }
    }

    async fn call_tool(
        &self,
        name: &str,
        arguments: serde_json::Value,
    ) -> Result<McpToolResult, McpError> {
        self.run(|bridge, _| {
            let arguments = arguments.clone();
            async move { bridge.call_tool(name, arguments).await }.boxed()
        })
        .await
    }

    async fn preflight_auth(&self) -> Result<(), McpError> {
        match &self.upstream.auth {
            McpAuth::TokenExchange(auth) if !self.upstream.forwards_authorization() => auth
                .token(tokio::time::Instant::now() + self.upstream.timeout)
                .await
                .map(drop),
            McpAuth::UserOAuth(auth) => auth.token().await.map(drop),
            _ => Ok(()),
        }
    }
}

impl EphemeralBridge {
    async fn run<'a, T>(&'a self, operation: impl Operation<'a, T>) -> Result<T, McpError> {
        if let McpAuth::UserOAuth(auth) = &self.upstream.auth {
            return self.as_signed_in_user(auth, operation).await;
        }
        with_fresh_token_on_401(&self.upstream, || Self::attempt(&self.upstream, &operation)).await
    }

    /// Connect and run `operation`, which is handed the connect's deadline.
    async fn attempt<'a, T>(
        upstream: &McpUpstream,
        operation: &impl Operation<'a, T>,
    ) -> Result<T, ConnectFailure> {
        let deadline = tokio::time::Instant::now() + upstream.timeout;
        let bridge = RmcpBridge::connect_once(upstream, deadline).await?;
        Ok(operation(bridge, deadline).await?)
    }

    /// Run `operation` with the caller's token. A `401` on an apparently
    /// valid token earns one forced refresh and one more try; that one being
    /// refused as well means the token endpoint and the server disagree, and
    /// only a new sign-in can settle it.
    async fn as_signed_in_user<'a, T>(
        &'a self,
        auth: &'a UserOAuthAuth,
        operation: impl Operation<'a, T>,
    ) -> Result<T, McpError> {
        let (manager, subject) = auth.resolved()?;
        let token = auth.token().await?;
        let attempt = |token: String| {
            let upstream = McpUpstream {
                auth: McpAuth::Bearer(token),
                ..self.upstream.clone()
            };
            let operation = &operation;
            async move { Self::attempt(&upstream, operation).await }
        };
        match attempt(token.clone()).await {
            Err(ConnectFailure::Unauthorized(_)) => {}
            other => return other.map_err(ConnectFailure::into_error),
        }
        let fresh = manager
            .refresh_rejected_with_diagnostic(&auth.server, subject, &token)
            .await
            .map_err(McpError::UserOAuth)?;
        match attempt(fresh.clone()).await {
            Err(ConnectFailure::Unauthorized(_)) => {
                manager
                    .discard_rejected(&auth.server, subject, &fresh)
                    .await;
                Err(McpError::UserOAuth(
                    crate::error::UserOAuthError::with_diagnostic(
                        crate::error::UserOAuthFailure::AuthorizationRequired,
                        "upstream MCP server rejected the refreshed OAuth token with HTTP 401",
                    ),
                ))
            }
            other => other.map_err(ConnectFailure::into_error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_refusal_the_caller_can_settle_is_put_before_the_tools_already_listed() {
        use crate::error::{TokenExchangeFailure, UserOAuthFailure};
        for (error, asks) in [
            (UserOAuthFailure::AuthorizationRequired.into(), true),
            (UserOAuthFailure::Unavailable.into(), false),
            (UserOAuthFailure::Misconfigured.into(), false),
            (
                TokenExchangeFailure::SubjectRejected { claims: None }.into(),
                true,
            ),
            (TokenExchangeFailure::Unavailable.into(), false),
            (TokenExchangeFailure::Misconfigured.into(), false),
            (McpError::Unauthorized("401".to_string()), false),
        ] {
            assert_eq!(asks_the_caller(&error), asks, "{error}");
        }
    }

    fn unread(auth_type: &str) -> McpServer {
        let mut server: McpServer = serde_json::from_value(serde_json::json!({
            "name": "s",
            "url": "http://127.0.0.1:1/mcp",
            "auth_type": auth_type,
            "client_id": "c",
            "token_url": "http://127.0.0.1:1/token",
            "authorization_url": "http://127.0.0.1:1/authorize",
        }))
        .expect("valid server");
        server.unresolved_secret = Some(aisix_core::models::UnresolvedSecret {
            store: "vault".into(),
            field: "secret".into(),
            class: None,
        });
        server
    }

    /// Only a call that would use the credential fails for the lack of it.
    #[tokio::test]
    async fn a_missing_credential_yields_to_the_callers_as_a_present_one_does() {
        let key = || {
            vec![(
                HeaderName::from_static("x-api-key"),
                HeaderValue::from_static("k"),
            )]
        };
        for (auth_type, forwarded, refused) in [
            ("none", vec![], false),
            ("oauth_delegate", vec![], false),
            ("bearer", vec![], true),
            ("api_key", vec![], true),
            ("oauth2", vec![], true),
            ("oauth2_token_exchange", vec![], true),
            ("bearer", key(), false),
            ("api_key", key(), false),
            ("oauth2", key(), false),
            ("oauth2_token_exchange", key(), true),
        ] {
            let case = format!("{auth_type} {forwarded:?}");
            let upstream = upstream_from_mcp_server(&unread(auth_type))
                .with_forwarded_client_headers(forwarded);
            let Err(error) = RmcpBridge::connect(&upstream).await else {
                panic!("{case}: nothing listens there");
            };
            assert_eq!(
                matches!(error, McpError::UnresolvedSecret(_)),
                refused,
                "{case}: {error}"
            );
        }
    }

    #[test]
    fn a_user_can_be_called_for_while_the_client_secret_is_missing() {
        let upstream = upstream_from_mcp_server(&unread("oauth2_authorization_code"));
        assert!(matches!(upstream.auth, McpAuth::UserOAuth(_)));
    }

    #[test]
    fn cleartext_credential_detection() {
        let server = |auth_type: &str, url: &str, token_url: Option<&str>| -> McpServer {
            serde_json::from_value(serde_json::json!({
                "name": "s",
                "url": url,
                "auth_type": auth_type,
                "secret": "k",
                "client_id": "c",
                "token_url": token_url,
            }))
            .expect("valid server")
        };

        // A credentialed http:// URL is flagged; https and credential-less
        // http are not (https also starts with "http", so the scheme match
        // must include the separator). The URL parser lowercases the scheme
        // and strips leading whitespace, so those shapes flag too.
        for auth in ["bearer", "api_key"] {
            assert_eq!(
                cleartext_findings(&server(auth, "http://mcp.internal/mcp", None)).len(),
                1,
                "{auth} over http must be flagged"
            );
        }
        assert!(cleartext_findings(&server("bearer", "https://mcp.internal/mcp", None)).is_empty());
        assert!(cleartext_findings(&server("none", "http://mcp.internal/mcp", None)).is_empty());
        assert!(cleartext_findings(&server("bearer", "", None)).is_empty());
        assert_eq!(
            cleartext_findings(&server("bearer", "HTTP://mcp.internal/mcp", None)).len(),
            1
        );
        assert_eq!(
            cleartext_findings(&server("bearer", " http://mcp.internal/mcp", None)).len(),
            1
        );

        // oauth2: the server URL carries the minted token, the token URL the
        // client secret — two distinct findings, even at the same URL.
        let both = cleartext_findings(&server("oauth2", "http://x/mcp", Some("http://x/mcp")));
        assert_eq!(both.len(), 2, "token_url == url must still flag twice");
        let token_only = cleartext_findings(&server(
            "oauth2",
            "https://x/mcp",
            Some("http://idp.internal/token"),
        ));
        assert_eq!(token_only.len(), 1);
        assert_eq!(token_only[0].0, "the OAuth client secret");
    }

    /// The dial to an upstream that swallows SYNs must be cut by the
    /// shared client's `upstream.connect_timeout_ms` (default 5 s) —
    /// before the transport ran on rmcp's default reqwest, which has no
    /// connect timeout, so the dial hung until the OUTER
    /// `upstream.timeout` (12 s here; kernel SYN retries run ≈127 s).
    /// 203.0.113.1 (TEST-NET-3) is reserved and unrouted, the standard
    /// black-hole address; on networks that answer with an immediate
    /// "unreachable" the call fails fast either way — the assertion is
    /// the upper bound, which only the connect timeout guarantees.
    #[tokio::test]
    async fn connect_timeout_bounds_an_unreachable_upstream() {
        let mut upstream = McpUpstream::new("http://203.0.113.1:81/mcp");
        upstream.timeout = Duration::from_secs(12);
        let started = std::time::Instant::now();
        let err = RmcpBridge::connect(&upstream)
            .await
            .err()
            .expect("dial to a black-holed upstream must fail");
        assert!(
            started.elapsed() < Duration::from_secs(8),
            "dial was not bounded by connect_timeout: took {:?} ({err})",
            started.elapsed()
        );
    }

    /// The hand-written Debug impls are the only guard between a credential
    /// and the logs; pin them so a `#[derive(Debug)]` regression fails loudly
    /// for every secret-bearing variant.
    #[test]
    fn debug_redacts_every_credential_variant() {
        let oauth = McpAuth::OAuth2(OAuthClientConfig {
            client_id: "cid".into(),
            client_secret: "cs-LEAK".into(),
            token_url: "https://cid:basic@idp.example.com/token".into(),
            token_endpoint_auth_method: McpTokenEndpointAuthMethod::ClientSecretBasic,
            scopes: vec!["read".into()],
        });
        let upstream = McpUpstream {
            url: "https://svc:pw@mcp.example.com/mcp".into(),
            auth: McpAuth::None,
            timeout: Duration::from_secs(1),
            protocol: McpProtocol::default(),
            forwarded_client_headers: Vec::new(),
        };
        let exchange = McpAuth::TokenExchange(TokenExchangeAuth {
            config: TokenExchangeConfig {
                profile: Some(aisix_core::McpTokenExchangeProfile::EntraObo),
                token_url: "https://login.example.com/token".into(),
                client_id: "cid".into(),
                client_secret: "obo-secret-LEAK".into(),
                scopes: vec!["api://x/.default".into()],
                server: "s".into(),
                server_url: "https://upstream.example/mcp?api_key=url-LEAK".into(),
            },
            subject: Some(SubjectToken("subject-LEAK".into())),
        });
        let caller = CallerCredentials {
            delegated_authorization: Some(HeaderValue::from_static("Bearer user-LEAK")),
            subject_token: Some("jwt-LEAK".into()),
            user_oauth: None,
        };
        let rendered = format!(
            "{oauth:?} {:?} {:?} {upstream:?} {exchange:?} {caller:?} {:?}",
            McpAuth::ApiKey("key-LEAK".into()),
            McpAuth::Bearer("tok-LEAK".into()),
            McpAuth::Delegate(Some(HeaderValue::from_static("Bearer user-LEAK"))),
        );
        assert!(
            !rendered.contains("LEAK"),
            "credential leaked into Debug output: {rendered}"
        );
        // The non-secret fields stay visible for operability.
        // A configured URL renders as configured, userinfo included.
        assert!(rendered.contains("https://cid:basic@idp.example.com/token"));
        assert!(rendered.contains("https://svc:pw@mcp.example.com/mcp"));
        assert!(rendered.contains("cid"));
    }

    #[test]
    fn sanitize_error_message_strips_controls_and_truncates() {
        let injected = "HTTP 401: bad\r\n[FAKE LOG LINE] evil";
        let cleaned = sanitize_error_message(injected);
        assert!(
            !cleaned.contains('\n') && !cleaned.contains('\r'),
            "{cleaned}"
        );
        assert!(cleaned.starts_with("HTTP 401"));

        let long = format!("HTTP 502: {}", "x".repeat(1000));
        let truncated = sanitize_error_message(&long);
        assert!(truncated.chars().count() <= 257, "bounded output");
        assert!(truncated.ends_with('…'));
    }

    /// A token endpoint that never answers is the identity provider's failure,
    /// not the MCP server's, which was never contacted.
    #[tokio::test]
    async fn a_hung_token_endpoint_is_a_credential_failure() {
        let token_endpoint = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = token_endpoint.local_addr().unwrap();
        let mut upstream =
            McpUpstream::new("http://127.0.0.1:9/mcp").with_timeout(Duration::from_millis(200));
        upstream.auth = McpAuth::OAuth2(OAuthClientConfig {
            client_id: "id".to_string(),
            client_secret: "secret".to_string(),
            token_url: format!("http://{addr}/token"),
            token_endpoint_auth_method: McpTokenEndpointAuthMethod::default(),
            scopes: Vec::new(),
        });
        let err = RmcpBridge::connect(&upstream)
            .await
            .err()
            .expect("the token endpoint hangs");
        assert!(err.to_string().contains("timed out"), "{err}");
        assert_eq!(
            err.tool_call_failure(),
            Some(ToolCallFailure::CredentialUnavailable(
                "upstream OAuth token request timed out".to_string()
            ))
        );
    }

    /// rmcp's text ends at reqwest's "error sending request"; the failed session
    /// has to reach the gateway's warn line with what actually went wrong.
    #[tokio::test]
    async fn a_failed_connect_names_its_cause() {
        let upstream = McpUpstream::new("http://127.0.0.1:1/mcp");
        let err = RmcpBridge::connect(&upstream)
            .await
            .err()
            .expect("nothing listens");
        let text = err.to_string();
        assert!(text.to_lowercase().contains("refused"), "{text}");
    }

    /// After the session opened, a dead connection arrives two ways: the POST
    /// failing, and the response's event stream failing mid-body.
    #[tokio::test]
    async fn a_failed_request_names_its_cause() {
        let send = || async {
            rmcp_reqwest::get("http://127.0.0.1:1/mcp")
                .await
                .expect_err("nothing listens")
        };
        let client = StreamableHttpError::<rmcp_reqwest::Error>::Client(send().await);
        let body =
            StreamableHttpError::<rmcp_reqwest::Error>::Sse(SseError::Body(Box::new(send().await)));
        for failure in [client, body] {
            let transport = rmcp::transport::DynamicTransportError::from_parts(
                "test",
                std::any::TypeId::of::<()>(),
                Box::new(failure),
            );
            let text = request_error(
                rmcp::ServiceError::TransportSend(transport),
                "tools/call",
                &ErrorRedactor::default(),
            )
            .to_string();
            assert!(text.to_lowercase().contains("refused"), "{text}");
        }
    }

    #[test]
    fn bare_auth_rejections_keep_the_operation_and_status_without_the_body() {
        for status in [401, 403] {
            let rejected = || {
                rmcp::transport::DynamicTransportError::from_parts(
                    "test",
                    std::any::TypeId::of::<()>(),
                    Box::new(
                        StreamableHttpError::<rmcp_reqwest::Error>::UnexpectedServerResponse(
                            format!("HTTP {status}: raw-response-marker").into(),
                        ),
                    ),
                )
            };
            let redactor = ErrorRedactor::default();
            let connect = init_error(
                ClientInitializeError::TransportError {
                    error: rejected(),
                    context: "sending initialize".into(),
                },
                &redactor,
            );
            assert_eq!(
                matches!(connect, ConnectFailure::Unauthorized(_)),
                status == 401
            );
            let connect = connect.into_error();
            let request = request_error(
                rmcp::ServiceError::TransportSend(rejected()),
                "tools/call",
                &redactor,
            );
            for (error, operation) in [(connect, "initialize"), (request, "tools/call")] {
                assert_eq!(
                    error.tool_call_failure(),
                    Some(ToolCallFailure::UpstreamStatus(status))
                );
                let detail = error.to_string();
                assert!(
                    detail.contains(operation) && detail.contains(&format!("HTTP {status}")),
                    "{detail}"
                );
                assert!(!detail.contains("raw-response-marker"), "{detail}");
            }
        }
    }

    #[test]
    fn deferred_error_logs_mask_known_credentials_and_keep_the_rpc_error() {
        let headers = HashMap::from([
            (
                http::header::AUTHORIZATION,
                HeaderValue::from_static("Bearer dummy-header-credential"),
            ),
            (
                HeaderName::from_static(API_KEY_HEADER),
                HeaderValue::from_str("dummy-凭据").unwrap(),
            ),
        ]);
        let redactor = transport_error_redactor(
            "https://example.invalid/mcp?access_token=dummy%2Bquery",
            None,
            &headers,
        );
        let data = ErrorData::new(
            ErrorCode::INTERNAL_ERROR,
            "configuration rejected dummy-header-credential, dummy-凭据, or dummy+query",
            None,
        );
        let error = request_error(rmcp::ServiceError::McpError(data), "tools/call", &redactor);
        assert_eq!(
            error.tool_call_failure(),
            Some(ToolCallFailure::JsonRpc(-32603))
        );
        assert_eq!(
            error.to_string(),
            "upstream MCP request failed: tools/call: JSON-RPC error -32603: configuration rejected ***, ***, or ***",
        );
    }

    #[test]
    fn deferred_error_logs_mask_a_short_bearer_token() {
        let headers = HashMap::from([
            (
                http::header::AUTHORIZATION,
                HeaderValue::from_static("bEaReR  z0"),
            ),
            (
                HeaderName::from_static("x-fixture-team"),
                HeaderValue::from_static("team q7"),
            ),
        ]);
        let redactor = transport_error_redactor("https://example.invalid/mcp", None, &headers);
        let data = ErrorData::new(
            ErrorCode::INTERNAL_ERROR,
            "credential z0 rejected for route q7",
            None,
        );
        let error = request_error(rmcp::ServiceError::McpError(data), "tools/call", &redactor);
        assert_eq!(
            error.to_string(),
            "upstream MCP request failed: tools/call: JSON-RPC error -32603: credential *** rejected for route q7",
        );
    }

    #[test]
    fn a_negotiation_mismatch_has_a_typed_usage_failure() {
        let failure = init_error(
            ClientInitializeError::NoCompatibleProtocolVersion {
                client_supported: vec![ProtocolVersion::V_2026_07_28],
                server_supported: vec![ProtocolVersion::V_2025_11_25],
            },
            &ErrorRedactor::default(),
        )
        .into_error();
        let usage = failure
            .tool_call_failure()
            .expect("negotiation failure is recorded");
        assert_eq!(usage.error_class(), "upstream_decode");
        assert_eq!(
            usage.error_message(),
            "upstream MCP session startup found no compatible protocol version"
        );
        assert!(
            failure
                .to_string()
                .contains("client: [ProtocolVersion(\"2026-07-28\")]"),
            "{failure}"
        );
    }

    #[tokio::test]
    async fn rmcp_reqwest_preconfigured_classical_tls_negotiates_x25519() {
        use std::sync::{Arc, Mutex};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        let ca_kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
        let ca_cert = ca_params.self_signed(&ca_kp).unwrap();

        let mut leaf_params = rcgen::CertificateParams::new(vec!["localhost".to_string()]).unwrap();
        leaf_params
            .subject_alt_names
            .push(rcgen::SanType::IpAddress(std::net::IpAddr::V4(
                std::net::Ipv4Addr::LOCALHOST,
            )));
        let leaf_kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
        let leaf_cert = leaf_params.signed_by(&leaf_kp, &ca_cert, &ca_kp).unwrap();

        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let mut server_cfg = rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(
                vec![rustls::pki_types::CertificateDer::from(
                    leaf_cert.der().to_vec(),
                )],
                rustls::pki_types::PrivateKeyDer::Pkcs8(
                    rustls::pki_types::PrivatePkcs8KeyDer::from(leaf_kp.serialize_der()),
                ),
            )
            .unwrap();
        server_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(server_cfg));

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_bg = recorded.clone();
        let server_task = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            let mut tls = acceptor.accept(tcp).await.unwrap();
            if let Some(group) = tls.get_ref().1.negotiated_key_exchange_group() {
                recorded_bg.lock().unwrap().push(group.name());
            }
            let mut buf = [0u8; 1024];
            let _ = tls.read(&mut buf).await;
            let _ = tls
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                .await;
            let _ = tls.shutdown().await;
        });

        let tls = aisix_gateway::TlsSettings {
            extra_ca_pem: Some(Arc::new(ca_cert.pem().into_bytes())),
            post_quantum_key_exchange: false,
            ..Default::default()
        };
        let rustls_cfg = aisix_gateway::upstream_tls::build_rustls_client_config_for(
            &tls,
            None,
            true,
            false,
            true,
            vec![b"h2".to_vec(), b"http/1.1".to_vec()],
        )
        .expect("classical rustls ClientConfig builds");
        let client = rmcp_reqwest::Client::builder()
            .no_proxy()
            .tls_backend_preconfigured(rustls_cfg)
            .build()
            .expect("rmcp-reqwest 0.13 accepts workspace rustls::ClientConfig");

        let resp = client
            .get(format!("https://localhost:{}/mcp", addr.port()))
            .send()
            .await
            .expect("classical rmcp-reqwest handshake succeeds");
        assert_eq!(resp.status(), 200);
        server_task
            .await
            .expect("TLS test server task must not panic");
        assert_eq!(
            *recorded.lock().unwrap(),
            vec![rustls::NamedGroup::X25519],
            "rmcp-reqwest with post_quantum_key_exchange=false must negotiate classical X25519"
        );
    }

    #[test]
    fn build_http_client_for_fails_closed_when_classical_tls_material_is_malformed() {
        let bad_ca_cfg = aisix_gateway::upstream_http::UpstreamHttpConfig {
            tls: aisix_gateway::TlsSettings {
                extra_ca_pem: Some(Arc::new(
                    b"-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n".to_vec(),
                )),
                client_identity: None,
                verify: true,
                post_quantum_key_exchange: false,
                policy: Default::default(),
            },
            ..Default::default()
        };
        let err = build_http_client_for(&bad_ca_cfg).expect_err(
            "malformed ca_file with PQC disabled must fail closed instead of building a PQC client",
        );
        assert!(err.contains("upstream.tls.ca_file"), "{err}");

        let bad_identity_cfg = aisix_gateway::upstream_http::UpstreamHttpConfig {
            tls: aisix_gateway::TlsSettings {
                extra_ca_pem: None,
                client_identity: Some(Arc::new(aisix_gateway::upstream_tls::ClientIdentityPem {
                    key: b"not a key".to_vec(),
                    cert: b"not a cert".to_vec(),
                })),
                verify: true,
                post_quantum_key_exchange: false,
                policy: Default::default(),
            },
            ..Default::default()
        };
        let err = build_http_client_for(&bad_identity_cfg)
            .expect_err("malformed client_identity with PQC disabled must fail closed");
        assert!(err.contains("upstream.tls.client_cert_file"), "{err}");
    }
}
