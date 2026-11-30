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

    /// The upstream answered the JSON-RPC call with a non-success HTTP status.
    #[error("upstream A2A request failed: upstream returned HTTP {0}")]
    UpstreamStatus(u16),

    /// The upstream was reached but the response could not be used: a
    /// malformed or oversized body, or a read that failed.
    #[error("{0}")]
    Request(A2aErrorDetail),
}

/// A safe error message and an optional diagnostic for the gateway log.
#[derive(Debug)]
pub struct A2aErrorDetail {
    message: String,
    operator_detail: Option<String>,
}

impl A2aErrorDetail {
    pub(crate) fn with_operator_detail(message: String, operator_detail: String) -> Self {
        Self {
            message,
            operator_detail: Some(operator_detail),
        }
    }
}

impl From<String> for A2aErrorDetail {
    fn from(message: String) -> Self {
        Self {
            message,
            operator_detail: None,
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
    pub fn diagnostic_message(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::Connect(detail) | Self::Request(detail) => detail.message.as_str().into(),
            Self::UpstreamStatus(_) => self.to_string().into(),
        }
    }

    pub fn operator_message(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::Connect(detail) | Self::Request(detail) => detail
                .operator_detail
                .as_deref()
                .unwrap_or(&detail.message)
                .into(),
            Self::UpstreamStatus(_) => self.to_string().into(),
        }
    }
}
