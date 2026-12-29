//! The HTTP client handed to every rmcp transport: rmcp's own reqwest one,
//! tied to the lifetime of one upstream session.

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;

use futures::future::{FutureExt, Shared};
use futures::stream::{BoxStream, StreamExt};
use http::{HeaderName, HeaderValue};
use rmcp::model::ClientJsonRpcMessage;
use rmcp::transport::streamable_http_client::{
    SseError, StreamableHttpClient, StreamableHttpError, StreamableHttpPostResponse,
    StreamableHttpResponseLimits,
};
use sse_stream::Sse;
use tokio::sync::oneshot;

type ClientError = StreamableHttpError<rmcp_reqwest::Error>;

/// Keeps the requests of one [`SessionHttpClient`] running. Dropping it ends
/// the ones in flight and refuses later ones.
pub(crate) struct SessionGuard {
    _alive: oneshot::Sender<()>,
}

/// rmcp runs its transport in a task of its own, and that task does not notice
/// that the session it serves was abandoned while it waits on the upstream: a
/// connect that timed out would leave its request and connection open for as
/// long as the upstream holds them. Every request here ends with the session.
///
/// rmcp also logs a failed request's error itself, so the credential query
/// values of its URL are masked before rmcp sees it.
#[derive(Clone)]
pub(crate) struct SessionHttpClient {
    inner: rmcp_reqwest::Client,
    abandoned: Shared<oneshot::Receiver<()>>,
}

impl SessionHttpClient {
    pub(crate) fn new(inner: rmcp_reqwest::Client) -> (Self, SessionGuard) {
        let (alive, abandoned) = oneshot::channel();
        let client = Self {
            inner,
            abandoned: abandoned.shared(),
        };
        (client, SessionGuard { _alive: alive })
    }

    async fn while_alive<T>(
        &self,
        request: impl Future<Output = Result<T, ClientError>>,
    ) -> Result<T, ClientError> {
        tokio::select! {
            result = request => result.map_err(mask_url),
            _ = self.abandoned.clone() => Err(StreamableHttpError::TransportChannelClosed),
        }
    }

    fn stream_while_alive(
        &self,
        stream: BoxStream<'static, Result<Sse, SseError>>,
    ) -> BoxStream<'static, Result<Sse, SseError>> {
        stream.take_until(self.abandoned.clone()).boxed()
    }
}

fn mask_url(error: ClientError) -> ClientError {
    let StreamableHttpError::Client(mut error) = error else {
        return error;
    };
    if let Some(url) = error.url_mut() {
        match url::Url::parse(&aisix_gateway::redact_url(url)) {
            Ok(masked) => *url = masked,
            Err(_) => error = error.without_url(),
        }
    }
    StreamableHttpError::Client(error)
}

impl StreamableHttpClient for SessionHttpClient {
    type Error = rmcp_reqwest::Error;

    async fn post_message(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<StreamableHttpPostResponse, ClientError> {
        self.post_message_with_response_limits(
            uri,
            message,
            session_id,
            auth_header,
            custom_headers,
            StreamableHttpResponseLimits::default(),
        )
        .await
    }

    // The transport calls this one: the limits it carries are the ones
    // `transport_config` sets, and the trait's default would drop two of them.
    async fn post_message_with_response_limits(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        limits: StreamableHttpResponseLimits,
    ) -> Result<StreamableHttpPostResponse, ClientError> {
        let response = self
            .while_alive(self.inner.post_message_with_response_limits(
                uri,
                message,
                session_id,
                auth_header,
                custom_headers,
                limits,
            ))
            .await?;
        Ok(match response {
            StreamableHttpPostResponse::Sse(stream, session_id) => {
                StreamableHttpPostResponse::Sse(self.stream_while_alive(stream), session_id)
            }
            other => other,
        })
    }

    /// Sent after the session is over, so it outlives it. rmcp bounds it.
    async fn delete_session(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<(), ClientError> {
        self.inner
            .delete_session(uri, session_id, auth_header, custom_headers)
            .await
            .map_err(mask_url)
    }

    async fn get_stream(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<BoxStream<'static, Result<Sse, SseError>>, ClientError> {
        self.get_stream_with_max_sse_event_size(
            uri,
            session_id,
            last_event_id,
            auth_header,
            custom_headers,
            crate::bridge::MAX_UPSTREAM_MESSAGE_BYTES,
        )
        .await
    }

    async fn get_stream_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        max_sse_event_size: usize,
    ) -> Result<BoxStream<'static, Result<Sse, SseError>>, ClientError> {
        // Without an event to resume from, this is the stream for messages the
        // server starts on its own. A session here lasts one operation and
        // relays none of them, so opening it would only cost a request.
        if last_event_id.is_none() {
            return Err(StreamableHttpError::ServerDoesNotSupportSse);
        }
        let stream = self
            .while_alive(self.inner.get_stream_with_max_sse_event_size(
                uri,
                session_id,
                last_event_id,
                auth_header,
                custom_headers,
                max_sse_event_size,
            ))
            .await?;
        Ok(self.stream_while_alive(stream))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::io::AsyncReadExt;

    use crate::bridge::{McpUpstream, RmcpBridge};
    use crate::token_exchange::test_logs::capture_logs;

    #[tokio::test]
    async fn a_connect_that_timed_out_closes_its_request() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        // Takes the request and never answers.
        let closed = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            while !matches!(socket.read(&mut buf).await, Ok(0) | Err(_)) {}
        });
        let upstream =
            McpUpstream::new(format!("http://{addr}/mcp")).with_timeout(Duration::from_millis(300));

        assert!(RmcpBridge::connect(&upstream).await.is_err());

        tokio::time::timeout(Duration::from_secs(5), closed)
            .await
            .expect("the request is still open after the connect gave up")
            .unwrap();
    }

    #[tokio::test]
    async fn a_failed_request_logs_its_url_without_credentials() {
        // Port 1 refuses, so rmcp logs the failed request from its own task.
        let upstream = McpUpstream::new("http://127.0.0.1:1/mcp?api_key=url-LEAK");
        let (result, logged) = capture_logs(async {
            let result = RmcpBridge::connect(&upstream).await;
            tokio::time::sleep(Duration::from_millis(50)).await;
            result
        })
        .await;
        assert!(result.is_err());
        assert!(logged.contains("127.0.0.1:1/mcp"), "{logged}");
        assert!(!logged.contains("LEAK"), "{logged}");
    }
}
