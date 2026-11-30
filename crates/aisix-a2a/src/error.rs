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
    #[error("failed to reach upstream A2A agent: {0}")]
    Connect(A2aErrorDetail),

    /// The upstream answered the JSON-RPC call with a non-success HTTP status.
    #[error("upstream A2A request failed: upstream returned HTTP {0}")]
    UpstreamStatus(u16),

    /// The upstream was reached but the response could not be used: a
    /// malformed or oversized body, or a read that failed.
    #[error("upstream A2A request failed: {0}")]
    Request(A2aErrorDetail),
}

/// A client-facing error and its optional, gateway-generated diagnostic.
#[derive(Debug)]
pub struct A2aErrorDetail {
    client_message: String,
    diagnostic: Option<String>,
}

impl A2aErrorDetail {
    pub(crate) fn with_diagnostic(client_message: String, diagnostic: impl Into<String>) -> Self {
        Self {
            client_message,
            diagnostic: Some(diagnostic.into()),
        }
    }
}

impl From<String> for A2aErrorDetail {
    fn from(client_message: String) -> Self {
        Self {
            client_message,
            diagnostic: None,
        }
    }
}

impl From<&str> for A2aErrorDetail {
    fn from(client_message: &str) -> Self {
        client_message.to_string().into()
    }
}

impl std::fmt::Display for A2aErrorDetail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.client_message)
    }
}

impl A2aError {
    pub fn diagnostic_message(&self) -> std::borrow::Cow<'_, str> {
        let detail = match self {
            Self::Connect(detail) | Self::Request(detail) => Some(detail),
            Self::UpstreamStatus(_) => None,
        };
        detail
            .and_then(|d| d.diagnostic.as_deref())
            .map_or_else(|| self.to_string().into(), std::borrow::Cow::Borrowed)
    }
}
