//! Typed errors for the MCP upstream client.
//!
//! These are deliberately coarse for the first cut: the gateway only needs to
//! distinguish "could not establish the session" from "the session is up but
//! the RPC failed" so the proxy layer can pick a client-visible status. Finer
//! mapping (per-JSON-RPC-error-code) lands when the `/mcp` endpoint wires MCP
//! traffic into the shared error-translation path.

/// Error surfaced by an [`crate::McpBridge`].
#[derive(Debug, thiserror::Error)]
pub enum McpError {
    /// The upstream MCP session could not be established — DNS/TCP/TLS
    /// failure, the `initialize` handshake was rejected, or the URL/auth is
    /// wrong. Non-retryable without operator action.
    #[error("failed to connect to upstream MCP server: {0}")]
    Connect(String),

    /// The session is established but an MCP request (`tools/list`,
    /// `tools/call`) failed at the protocol layer.
    #[error("upstream MCP request failed: {0}")]
    Request(String),

    /// An `oauth2_token_exchange` server could not obtain an upstream token
    /// for the caller.
    #[error("upstream token exchange failed: {0}")]
    TokenExchange(TokenExchangeError),

    /// An `oauth2_authorization_code` server has no usable token for the
    /// caller.
    #[error("upstream user authorization failed: {0}")]
    UserOAuth(UserOAuthError),

    /// As [`McpError::Request`], for an upstream that answered `401` after the
    /// session opened, which is worth telling apart when the caller's token
    /// can be refreshed.
    #[error("upstream MCP request failed: {0}")]
    Unauthorized(String),

    /// An upstream failure with a known cause, reported on the request's
    /// telemetry as a [`ToolCallFailure`]. `detail` holds the whole text for
    /// the gateway's logs and stays there.
    #[error("{detail}")]
    Upstream {
        failure: ToolCallFailure,
        detail: String,
    },
}

/// Why a `tools/call` failed upstream, as the request's telemetry reports it.
/// Use gateway-generated reasons and typed protocol codes. Tool output
/// belongs to the captured result governed by guardrails and content mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolCallFailure {
    /// The tool answered with `isError: true`.
    ToolError,
    /// The upstream answered with this HTTP status.
    UpstreamStatus(u16),
    Timeout(String),
    /// The upstream could not be reached, or dropped the connection.
    Transport(String),
    /// The upstream answered with this JSON-RPC error code. The MCP client drops
    /// the HTTP status of such an answer, so a non-2xx one reads the same way.
    JsonRpc(i32),
    /// The upstream answered with something the MCP client could not read.
    Undecodable(String),
    /// The gateway-generated reason the upstream credential is unusable.
    CredentialUnavailable(String),
    /// The caller's tool name did not resolve to a server on this endpoint.
    InvalidRequest(&'static str),
    /// The caller's MCP access rules do not permit the tool.
    PermissionDenied,
    /// The server does not have the tool.
    ToolNotFound,
}

impl ToolCallFailure {
    pub fn error_class(&self) -> &'static str {
        match self {
            Self::ToolError => "tool_error",
            Self::UpstreamStatus(_) => "upstream_status",
            Self::Timeout(_) => "timeout",
            Self::Transport(_) => "transport",
            Self::JsonRpc(_) => "upstream_in_band",
            Self::Undecodable(_) => "upstream_decode",
            Self::CredentialUnavailable(_) => "credential_error",
            Self::InvalidRequest(_) => "invalid_request_error",
            Self::PermissionDenied => "permission_denied",
            Self::ToolNotFound => "tool_not_found",
        }
    }

    pub fn error_message(&self) -> String {
        match self {
            Self::ToolError => "MCP tool returned isError".to_string(),
            Self::UpstreamStatus(status) => {
                format!("upstream MCP server returned HTTP {status}")
            }
            Self::JsonRpc(code) => {
                format!("upstream MCP server returned JSON-RPC error {code}")
            }
            Self::Timeout(reason)
            | Self::Transport(reason)
            | Self::Undecodable(reason)
            | Self::CredentialUnavailable(reason) => reason.clone(),
            Self::InvalidRequest(reason) => reason.to_string(),
            Self::PermissionDenied => "MCP tool access denied".to_string(),
            Self::ToolNotFound => "MCP tool not found".to_string(),
        }
    }

    pub(crate) fn transport(context: &str, err: &(dyn std::error::Error + 'static)) -> Self {
        Self::Transport(
            aisix_gateway::upstream_http::transport_diagnostic(err).map_or_else(
                || context.to_string(),
                |cause| format!("{context}: {cause}"),
            ),
        )
    }
}

impl From<UserOAuthFailure> for McpError {
    fn from(failure: UserOAuthFailure) -> Self {
        McpError::UserOAuth(failure.into())
    }
}

impl From<TokenExchangeFailure> for McpError {
    fn from(failure: TokenExchangeFailure) -> Self {
        McpError::TokenExchange(failure.into())
    }
}

impl McpError {
    /// The telemetry cause of this failure, when it has a known one.
    pub fn tool_call_failure(&self) -> Option<ToolCallFailure> {
        match self {
            McpError::Upstream { failure, .. } => Some(failure.clone()),
            McpError::Unauthorized(_) => Some(ToolCallFailure::UpstreamStatus(401)),
            McpError::TokenExchange(error) => Some(ToolCallFailure::CredentialUnavailable(
                error
                    .diagnostic
                    .clone()
                    .unwrap_or_else(|| error.failure.to_string()),
            )),
            McpError::UserOAuth(error) => Some(ToolCallFailure::CredentialUnavailable(
                error
                    .diagnostic
                    .clone()
                    .unwrap_or_else(|| error.failure.to_string()),
            )),
            _ => None,
        }
    }

    /// Use the known failure reason for diagnostics and for gateway logs.
    pub(crate) fn reported(failure: ToolCallFailure) -> Self {
        Self::Upstream {
            detail: failure.error_message(),
            failure,
        }
    }

    pub(crate) fn credential_failure(reason: impl Into<String>) -> Self {
        Self::reported(ToolCallFailure::CredentialUnavailable(reason.into()))
    }

    /// Mark a token-exchange failure as one that followed upstream contact:
    /// the upstream rejected the previous token with a `401` and it was the
    /// re-exchange that failed.
    pub(crate) fn after_upstream_contact(self) -> Self {
        match self {
            McpError::TokenExchange(error) => McpError::TokenExchange(TokenExchangeError {
                reached_upstream: true,
                ..error
            }),
            other => other,
        }
    }
}

/// A failed token exchange and whether the operation that hit it had
/// already contacted the upstream server.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{failure}")]
pub struct TokenExchangeError {
    pub failure: TokenExchangeFailure,
    pub reached_upstream: bool,
    diagnostic: Option<String>,
}

impl From<TokenExchangeFailure> for TokenExchangeError {
    fn from(failure: TokenExchangeFailure) -> Self {
        Self {
            failure,
            reached_upstream: false,
            diagnostic: None,
        }
    }
}

impl TokenExchangeError {
    pub(crate) fn with_diagnostic(
        failure: TokenExchangeFailure,
        diagnostic: impl Into<String>,
    ) -> Self {
        Self {
            diagnostic: Some(diagnostic.into()),
            ..failure.into()
        }
    }
}

/// Why an on-behalf-of token exchange produced no upstream token. Each
/// kind maps to one client-visible status on the single-server endpoint.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TokenExchangeFailure {
    /// The caller was not authenticated with a token the gateway verified
    /// through a JWT trust provider, so there is nothing to exchange.
    #[error("the caller presented no verified token to exchange")]
    NoSubject,
    /// The identity provider refused the caller's token. `claims` is the
    /// provider's step-up challenge when it sent one: what the caller must
    /// satisfy at the provider before retrying.
    #[error("the identity provider rejected the caller's token")]
    SubjectRejected { claims: Option<String> },
    /// The identity provider refused the gateway's own client registration
    /// or requested scope, or the server's exchange settings are incomplete.
    #[error("the gateway's token exchange configuration was not accepted")]
    Misconfigured,
    /// The identity provider could not be reached, failed, throttled or
    /// timed out the request, or answered without a usable access token.
    #[error("the identity provider did not return a usable token")]
    Unavailable,
}

/// A failed attempt to use a caller's stored upstream token, and whether the
/// operation that hit it had already contacted the upstream server.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{failure}")]
pub struct UserOAuthError {
    pub failure: UserOAuthFailure,
    pub reached_upstream: bool,
    diagnostic: Option<String>,
}

impl From<UserOAuthFailure> for UserOAuthError {
    fn from(failure: UserOAuthFailure) -> Self {
        Self {
            failure,
            reached_upstream: false,
            diagnostic: None,
        }
    }
}

impl UserOAuthError {
    pub(crate) fn with_diagnostic(
        failure: UserOAuthFailure,
        diagnostic: impl Into<String>,
    ) -> Self {
        Self {
            diagnostic: Some(diagnostic.into()),
            ..failure.into()
        }
    }
}

/// Why an `oauth2_authorization_code` server cannot be called for a caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum UserOAuthFailure {
    /// The caller's credential names no user to keep a token for.
    #[error("the caller's credential has no user")]
    NoSubject,
    /// The caller has no usable token, and signing in would give it one.
    #[error("the caller has not signed in to this server")]
    AuthorizationRequired,
    /// The gateway cannot run the flow for this server as configured.
    #[error("the server's OAuth settings cannot be used")]
    Misconfigured,
    /// Storage or the upstream authorization server could not answer. The
    /// caller's connection, if it has one, is intact.
    #[error("the caller's upstream token is temporarily unavailable")]
    Unavailable,
}
