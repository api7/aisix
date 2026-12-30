//! Typed errors for the A2A upstream client.
//!
//! Deliberately coarse for the first cut: the gateway only needs to
//! distinguish "could not reach the upstream agent" from "the request reached
//! it but failed" so the proxy layer can pick a client-visible status. Finer
//! mapping (per-JSON-RPC-error-code) lands when the `/a2a` endpoint wires A2A
//! traffic into the shared error-translation path.

/// Error surfaced by an [`crate::A2aBridge`].
#[derive(Debug, thiserror::Error)]
pub enum A2aError {
    /// The upstream agent could not be reached — DNS/TCP/TLS failure, timeout,
    /// or a non-success HTTP status when fetching the agent card. Non-retryable
    /// without operator action.
    #[error("{0}")]
    Connect(A2aErrorDetail),

    /// The agent's credential could not be read from its secret store, so
    /// the agent was not contacted.
    #[error("{0}")]
    UnresolvedSecret(String),

    /// The upstream answered the JSON-RPC call with a non-success HTTP status.
    #[error("upstream A2A request failed: upstream returned HTTP {0}")]
    UpstreamStatus(u16),

    /// The upstream was reached but the response could not be used: a
    /// malformed or oversized body, or a read that failed.
    #[error("{0}")]
    Request(A2aErrorDetail),
}

/// A client message and an optional credential-redacted diagnostic.
#[derive(Debug)]
pub struct A2aErrorDetail {
    message: String,
    diagnostic: Option<String>,
    never_connected: bool,
}

impl A2aErrorDetail {
    pub(crate) fn with_diagnostic(message: String, diagnostic: String) -> Self {
        Self {
            message,
            diagnostic: Some(diagnostic),
            never_connected: false,
        }
    }

    pub(crate) fn never_connected(mut self, never_connected: bool) -> Self {
        self.never_connected = never_connected;
        self
    }
}

impl From<String> for A2aErrorDetail {
    fn from(message: String) -> Self {
        Self {
            message,
            diagnostic: None,
            never_connected: false,
        }
    }
}

impl From<&str> for A2aErrorDetail {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}

impl std::fmt::Display for A2aErrorDetail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl A2aError {
    pub fn client_message(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::Connect(detail) | Self::Request(detail) => detail.message.as_str().into(),
            Self::UnresolvedSecret(_) | Self::UpstreamStatus(_) => self.to_string().into(),
        }
    }

    /// No connection to the agent was made, so it received nothing.
    pub fn never_connected(&self) -> bool {
        matches!(self, Self::UnresolvedSecret(_))
            || matches!(self, Self::Connect(detail) if detail.never_connected)
    }

    pub fn diagnostic_message(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::Connect(detail) | Self::Request(detail) => detail
                .diagnostic
                .as_deref()
                .unwrap_or(&detail.message)
                .into(),
            Self::UnresolvedSecret(_) | Self::UpstreamStatus(_) => self.to_string().into(),
        }
    }
}
