//! A byte stream to an upstream for the outbound paths that do not ride
//! reqwest (the Realtime WebSocket), honouring the same proxy
//! environment as every reqwest upstream client.
//!
//! The proxy is chosen by the matcher reqwest itself uses: a `secure`
//! target reads `HTTPS_PROXY`, a plain one `HTTP_PROXY`, each falling
//! back to `ALL_PROXY`, and `NO_PROXY` exempts a host from both. A
//! proxied target is reached through an HTTP CONNECT tunnel carrying the
//! proxy URL's credentials as `Proxy-Authorization`; an `https://` proxy
//! is itself reached over TLS under `upstream.tls`. A SOCKS proxy is
//! refused rather than bypassed: reqwest is built without SOCKS support
//! here, so no upstream path can use one.

use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::OnceLock;
use std::task::{Context, Poll};
use std::time::Duration;

use http::Uri;
use hyper_util::client::legacy::connect::dns::{GaiResolver, Name};
use hyper_util::client::legacy::connect::proxy::Tunnel;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::proxy::matcher::Matcher;
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tower_service::Service;

pub trait Io: AsyncRead + AsyncWrite + Send + Unpin {}
impl<T: AsyncRead + AsyncWrite + Send + Unpin> Io for T {}

pub type UpstreamStream = Box<dyn Io>;

fn proxies() -> &'static Matcher {
    static PROXIES: OnceLock<Matcher> = OnceLock::new();
    PROXIES.get_or_init(Matcher::from_system)
}

/// Open a stream to `host:port`, directly or through the environment
/// proxy that takes it. The caller runs its own TLS over the result.
/// `host` is as an `http::Uri` spells it (an IPv6 literal in brackets).
pub async fn connect(host: &str, port: u16, secure: bool) -> io::Result<UpstreamStream> {
    let scheme = if secure { "https" } else { "http" };
    let target: Uri = format!("{scheme}://{host}:{port}/")
        .parse()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let Some(proxy) = proxies().intercept(&target) else {
        return Ok(Box::new(tcp(host, port).await?));
    };
    let mut tunnel = Tunnel::new(proxy.uri().clone(), ToProxy);
    if let Some(auth) = proxy.basic_auth() {
        tunnel = tunnel.with_auth(auth.clone());
    }
    let stream = tunnel.call(target).await.map_err(io::Error::other)?;
    Ok(stream.into_inner())
}

async fn tcp(host: &str, port: u16) -> io::Result<TcpStream> {
    let budget = crate::upstream_http::config().connect_timeout;
    tcp_resolved(GaiResolver::new(), budget, host, port).await
}

/// How long sent data may stay unacknowledged; reqwest's own default.
#[cfg(target_os = "linux")]
const UNACKNOWLEDGED_LIMIT: Duration = Duration::from_secs(30);

/// Connect the way the HTTP clients do: the IPv6 and IPv4 addresses of a name
/// race, and each address gets its share of `budget`, so one that never answers
/// leaves time for the others. The socket options are theirs too: small frames
/// go out at once, and sent data nobody acknowledges ends the connection.
async fn tcp_resolved<R, A>(
    resolver: R,
    budget: Option<Duration>,
    host: &str,
    port: u16,
) -> io::Result<TcpStream>
where
    R: Service<Name, Response = A> + Clone + Send + Sync + 'static,
    R::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
    R::Future: Send,
    A: Iterator<Item = std::net::SocketAddr>,
{
    let host = bare(host);
    let authority = if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let target: Uri = format!("http://{authority}/")
        .parse()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let mut connector = HttpConnector::new_with_resolver(resolver);
    connector.set_connect_timeout(budget);
    connector.set_nodelay(true);
    #[cfg(target_os = "linux")]
    connector.set_tcp_user_timeout(Some(UNACKNOWLEDGED_LIMIT));
    let stream = connector.call(target).await.map_err(|e| {
        let kind = std::error::Error::source(&e)
            .and_then(|cause| cause.downcast_ref::<io::Error>())
            .map_or(io::ErrorKind::Other, io::Error::kind);
        io::Error::new(kind, e)
    })?;
    Ok(stream.into_inner())
}

/// Run the deployment's outbound TLS over a stream from [`connect`]. `host` is
/// spelled as there.
pub async fn connect_tls(stream: UpstreamStream, host: &str) -> io::Result<UpstreamStream> {
    let name = rustls::pki_types::ServerName::try_from(bare(host).to_owned())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let tls = tokio_rustls::TlsConnector::from(crate::upstream_tls::rustls_client_config());
    Ok(Box::new(tls.connect(name, stream).await?))
}

/// An IPv6 literal without the brackets a URI puts around it.
fn bare(host: &str) -> &str {
    host.trim_start_matches('[').trim_end_matches(']')
}

/// The connector under the CONNECT tunnel: a stream to the proxy itself.
#[derive(Clone, Copy)]
struct ToProxy;

impl Service<Uri> for ToProxy {
    type Response = TokioIo<UpstreamStream>;
    type Error = io::Error;
    type Future = Pin<Box<dyn Future<Output = io::Result<Self::Response>> + Send>>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, proxy: Uri) -> Self::Future {
        Box::pin(async move {
            let host = bare(proxy.host().unwrap_or_default()).to_owned();
            let stream: UpstreamStream = match proxy.scheme_str() {
                Some("http") => Box::new(tcp(&host, proxy.port_u16().unwrap_or(80)).await?),
                Some("https") => {
                    let tcp = tcp(&host, proxy.port_u16().unwrap_or(443)).await?;
                    connect_tls(Box::new(tcp), &host).await?
                }
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        format!(
                            "proxy scheme {:?} is not supported; use an http:// or https:// proxy",
                            other.unwrap_or_default()
                        ),
                    ))
                }
            };
            Ok(TokioIo::new(stream))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;
    use tokio::net::{TcpListener, TcpSocket};

    #[derive(Clone)]
    struct Addresses(Vec<SocketAddr>);

    impl Service<Name> for Addresses {
        type Response = std::vec::IntoIter<SocketAddr>;
        type Error = io::Error;
        type Future = std::future::Ready<io::Result<Self::Response>>;

        fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }

        fn call(&mut self, _: Name) -> Self::Future {
            std::future::ready(Ok(self.0.clone().into_iter()))
        }
    }

    /// Linux drops the SYNs of a listener whose accept queue is full, which is
    /// what an address nothing answers on looks like.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn an_address_that_never_answers_leaves_time_for_the_next() {
        let answering = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let answering_addr = answering.local_addr().unwrap();
        let silent = TcpSocket::new_v4().unwrap();
        silent
            .bind(SocketAddr::new(
                [127, 0, 0, 2].into(),
                answering_addr.port(),
            ))
            .unwrap();
        let silent = silent.listen(0).unwrap();
        let silent_addr = silent.local_addr().unwrap();
        let _queued = std::net::TcpStream::connect(silent_addr).unwrap();
        let budget = Duration::from_millis(600);
        let probe = tokio::time::timeout(budget, TcpStream::connect(silent_addr)).await;
        assert!(probe.is_err(), "the silent address answered: {probe:?}");

        let addresses = Addresses(vec![silent_addr, answering_addr]);
        let connected = tokio::time::timeout(
            budget,
            tcp_resolved(
                addresses,
                Some(budget),
                "upstream.test",
                answering_addr.port(),
            ),
        )
        .await
        .expect("the second address was never tried")
        .unwrap();
        assert_eq!(connected.peer_addr().unwrap(), answering_addr);
        assert!(connected.nodelay().unwrap());
    }

    #[tokio::test]
    async fn a_failed_connect_keeps_the_kind_of_its_cause() {
        let port = {
            let closed = TcpListener::bind("127.0.0.1:0").await.unwrap();
            closed.local_addr().unwrap().port()
        };
        let error = tcp_resolved(GaiResolver::new(), None, "127.0.0.1", port)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::ConnectionRefused);
        assert_eq!(
            crate::upstream_http::transport_diagnostic(&error),
            Some("connection refused")
        );
    }
}
