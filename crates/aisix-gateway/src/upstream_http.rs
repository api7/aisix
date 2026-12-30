//! Connection-layer settings and error rendering for upstream HTTP calls.
//!
//! Every provider bridge talks to its upstream through a `reqwest::Client`.
//! Two things live here because they must be identical across all of them:
//!
//! - [`client_builder`] — a `ClientBuilder` pre-loaded with the process-wide
//!   connection settings ([`UpstreamHttpConfig`]). reqwest's own defaults
//!   leave TCP keepalive off, impose no connect timeout, and keep idle
//!   pooled connections for 90s — longer than the idle timeout of a typical
//!   LB/NAT/proxy hop in front of a provider, so a pooled connection can be
//!   reaped upstream and still be handed out here, failing the next request.
//! - [`transport_error_message`] — renders a `reqwest::Error` with its full
//!   `source()` chain. The top-level `Display` is only ever
//!   "error sending request for url (…)", which is the same string for a DNS
//!   failure, a TCP reset, a TLS handshake error, and a stale pooled
//!   connection. The chain is what tells them apart.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use aisix_core::error_redaction::redact_url_query;

use crate::bridge::BridgeError;
use crate::upstream_tls::TlsSettings;

/// Cap on how many `source()` links are walked. Real reqwest/hyper chains
/// are 3-5 deep; the bound just keeps a pathological cycle from running away.
const MAX_SOURCE_DEPTH: usize = 8;

/// Connection-layer settings shared by every upstream provider client.
///
/// Defaults follow the same reasoning LiteLLM applies to its own upstream
/// pool: bound the connect phase, keep the kernel probing so a NAT/LB hop
/// can't silently reap a connection while a slow model is still thinking,
/// and expire pooled connections well before a typical upstream idle
/// timeout would.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamHttpConfig {
    /// Max time for DNS + TCP + TLS before the attempt fails. Without it a
    /// black-holed upstream is only bounded by the model's overall timeout.
    /// The Realtime dial — the one outbound stack with no deadline of its
    /// own — spends it on the WebSocket handshake exchange too.
    pub connect_timeout: Option<Duration>,
    /// Idle time before the kernel sends the first TCP keepalive probe;
    /// `None` turns keepalive off, whatever the two fields below say.
    /// Keeps a long wait for a slow first token from being reaped by a NAT
    /// or LB idle timer.
    pub tcp_keepalive: Option<Duration>,
    /// Interval between subsequent keepalive probes; `None` is the
    /// kernel's own.
    pub tcp_keepalive_interval: Option<Duration>,
    /// Unacknowledged probes before the kernel drops the connection; `None`
    /// is the kernel's own.
    pub tcp_keepalive_retries: Option<u32>,
    /// How long an idle connection may sit in the pool before it is
    /// discarded. Must stay below the shortest idle timeout on the path to
    /// the provider, or the pool will hand out connections the far end has
    /// already closed.
    pub pool_idle_timeout: Option<Duration>,
    /// Cap on idle connections kept per upstream host. `None` leaves
    /// reqwest's default (unbounded).
    pub pool_max_idle_per_host: Option<usize>,
    /// Trust material for the TLS handshake — see [`TlsSettings`]. Lives
    /// here rather than beside each client so the private-CA / mTLS /
    /// verification decision is made once and reaches every outbound
    /// stack, not just the ones someone remembered to wire.
    pub tls: TlsSettings,
}

impl Default for UpstreamHttpConfig {
    fn default() -> Self {
        Self {
            connect_timeout: Some(Duration::from_secs(5)),
            tcp_keepalive: Some(Duration::from_secs(60)),
            tcp_keepalive_interval: Some(Duration::from_secs(30)),
            tcp_keepalive_retries: Some(5),
            pool_idle_timeout: Some(Duration::from_secs(30)),
            pool_max_idle_per_host: None,
            tls: TlsSettings::default(),
        }
    }
}

static CONFIG: OnceLock<UpstreamHttpConfig> = OnceLock::new();

/// Install the process-wide upstream connection settings. Called once
/// during boot, before any bridge builds its client. Later calls are
/// ignored — the pools are already built, so a second set would silently
/// not apply.
///
/// Fails when the configured TLS material does not parse, which is the
/// point at which a wrong `upstream.tls.ca_file` should stop the boot
/// rather than become a transport error on the first upstream call.
pub fn init(cfg: UpstreamHttpConfig) -> Result<(), String> {
    crate::upstream_tls::init_reqwest_material(&cfg.tls)?;
    let _ = CONFIG.set(cfg);
    Ok(())
}

/// The active settings, defaulting when [`init`] was never called (tests,
/// embedded uses).
pub fn config() -> &'static UpstreamHttpConfig {
    CONFIG.get_or_init(UpstreamHttpConfig::default)
}

/// A `reqwest::ClientBuilder` with the connection settings, deployment's
/// outbound TLS trust, and versioned `aisix` user agent applied.
pub fn client_builder() -> reqwest::ClientBuilder {
    let b = base_client_builder();
    apply_tls(b, &config().tls)
}

/// [`client_builder`] for a peer the caller, not the operator, chose (a
/// media URL): the same connection settings and certificate verification
/// (`upstream.tls.ca_file` and `verify`), but never the upstream mTLS
/// client identity, which only upstreams may be shown.
pub fn caller_chosen_peer_client_builder() -> reqwest::ClientBuilder {
    caller_chosen_peer_client_builder_for(&config().tls)
        .expect("validated upstream.tls builds classical caller-chosen TLS client")
}

/// Fallible core of [`caller_chosen_peer_client_builder`] accepting explicit
/// `TlsSettings`. Never falls back to PQC-enabled default TLS when
/// `tls` departs from the library's handshake defaults.
pub fn caller_chosen_peer_client_builder_for(
    tls: &TlsSettings,
) -> Result<reqwest::ClientBuilder, String> {
    let mut b = base_client_builder();
    if !tls.uses_library_handshake() {
        // Never send the upstream mTLS client identity to a caller-chosen peer.
        let rustls_cfg = if std::ptr::eq(tls, &config().tls) {
            if let Some(cfg) =
                &crate::upstream_tls::reqwest_material().policy_caller_chosen_client_config
            {
                cfg.clone()
            } else {
                crate::upstream_tls::build_rustls_client_config_for(
                    tls,
                    None,
                    tls.verify,
                    tls.post_quantum_key_exchange,
                    false,
                    vec![b"http/1.1".to_vec()],
                )?
            }
        } else {
            crate::upstream_tls::build_rustls_client_config_for(
                tls,
                None,
                tls.verify,
                tls.post_quantum_key_exchange,
                false,
                vec![b"http/1.1".to_vec()],
            )?
        };
        return Ok(b.use_preconfigured_tls(rustls_cfg));
    }
    if std::ptr::eq(tls, &config().tls) {
        for root in &crate::upstream_tls::reqwest_material().roots {
            b = b.add_root_certificate(root.clone());
        }
    } else if let Some(pem) = &tls.extra_ca_pem {
        let roots = reqwest::Certificate::from_pem_bundle(pem)
            .map_err(|e| format!("upstream.tls.ca_file: {}", error_with_causes(&e)))?;
        for root in roots {
            b = b.add_root_certificate(root);
        }
    }
    if !tls.verify {
        b = b.danger_accept_invalid_certs(true);
    }
    Ok(b)
}

pub(crate) fn base_client_builder() -> reqwest::ClientBuilder {
    let cfg = config();
    let b = reqwest::Client::builder()
        .user_agent(format!("aisix/{}", &*aisix_core::BUILD_VERSION))
        // Every client in the process resolves through the one cache, so
        // a burst of new connections to a host costs one lookup however
        // many clients it is spread over — including the per-ProviderKey
        // and per-guardrail ones rebuilt on each configuration snapshot.
        // Per-name overrides (`resolve_to_addrs`, the private-link
        // address pin) still apply on top and never reach it.
        .dns_resolver(crate::dns_cache::shared());
    connection_settings(b, cfg)
}

fn connection_settings(
    b: reqwest::ClientBuilder,
    cfg: &UpstreamHttpConfig,
) -> reqwest::ClientBuilder {
    // reqwest fills in 15 seconds and 3 probes for whatever is not passed,
    // and any one of the three turns keepalive on.
    let keepalive = cfg.tcp_keepalive.is_some();
    let mut b = b
        .pool_idle_timeout(cfg.pool_idle_timeout)
        .tcp_keepalive(cfg.tcp_keepalive)
        .tcp_keepalive_interval(cfg.tcp_keepalive_interval.filter(|_| keepalive))
        .tcp_keepalive_retries(cfg.tcp_keepalive_retries.filter(|_| keepalive));
    if let Some(d) = cfg.connect_timeout {
        b = b.connect_timeout(d);
    }
    if let Some(n) = cfg.pool_max_idle_per_host {
        b = b.pool_max_idle_per_host(n);
    }
    b
}

/// Layer the outbound trust decision onto a builder. Split out so the
/// per-ProviderKey clients get byte-for-byte the same treatment as the
/// shared one.
pub(crate) fn apply_tls(b: reqwest::ClientBuilder, tls: &TlsSettings) -> reqwest::ClientBuilder {
    apply_tls_checked(b, tls).expect("validated upstream.tls builds classical TLS client")
}

/// Fallible core of [`apply_tls`]. Never falls back to PQC-enabled default TLS
/// when `tls` departs from the library's handshake defaults.
pub fn apply_tls_checked(
    mut b: reqwest::ClientBuilder,
    tls: &TlsSettings,
) -> Result<reqwest::ClientBuilder, String> {
    if !tls.uses_library_handshake() {
        let rustls_cfg = if std::ptr::eq(tls, &config().tls) {
            if let Some(cfg) = &crate::upstream_tls::reqwest_material().policy_client_config {
                cfg.clone()
            } else {
                crate::upstream_tls::build_rustls_client_config_for(
                    tls,
                    None,
                    tls.verify,
                    tls.post_quantum_key_exchange,
                    true,
                    vec![b"http/1.1".to_vec()],
                )?
            }
        } else {
            crate::upstream_tls::build_rustls_client_config_for(
                tls,
                None,
                tls.verify,
                tls.post_quantum_key_exchange,
                true,
                vec![b"http/1.1".to_vec()],
            )?
        };
        return Ok(b.use_preconfigured_tls(rustls_cfg));
    }
    if std::ptr::eq(tls, &config().tls) {
        let material = crate::upstream_tls::reqwest_material();
        for root in &material.roots {
            b = b.add_root_certificate(root.clone());
        }
        if let Some(identity) = &material.identity {
            b = b.identity(identity.clone());
        }
    } else {
        if let Some(pem) = &tls.extra_ca_pem {
            let roots = reqwest::Certificate::from_pem_bundle(pem)
                .map_err(|e| format!("upstream.tls.ca_file: {}", error_with_causes(&e)))?;
            for root in roots {
                b = b.add_root_certificate(root);
            }
        }
        if let Some(id) = &tls.client_identity {
            let identity = reqwest::Identity::from_pem(&id.joined()).map_err(|e| {
                format!(
                    "upstream.tls.client_cert_file/client_key_file: {}",
                    error_with_causes(&e)
                )
            })?;
            b = b.identity(identity);
        }
    }
    if !tls.verify {
        b = b.danger_accept_invalid_certs(true);
    }
    Ok(b)
}

/// Render a `reqwest::Error` as a single diagnostic line: the top-level
/// message followed by every distinct `source()` cause, with credentials
/// stripped from any embedded URL.
///
/// reqwest's own `Display` stops at "error sending request for url (…)",
/// which is identical for a DNS failure, a refused connection, a TLS
/// handshake error, and a pooled connection the far end already closed.
/// The causes below it are what name the actual fault, e.g.
/// `… : client error (Connect): tcp connect error: Connection refused (os error 111)`.
pub fn transport_error_message(err: &reqwest::Error) -> String {
    let mut msg = error_with_causes(err);
    if let Some(url) = err.url() {
        let raw = url.as_str();
        if msg.contains(raw) {
            msg = msg.replace(raw, &redact_url(url));
        }
    }
    msg
}

/// A fixed diagnostic from the transport's typed causes, safe for metadata.
pub fn transport_diagnostic(err: &(dyn std::error::Error + 'static)) -> Option<&'static str> {
    use std::io::ErrorKind;

    for cause in transport_causes(err) {
        if let Some(tls) = cause.downcast_ref::<rustls::Error>() {
            return Some(match tls {
                rustls::Error::InvalidCertificate(cert) => certificate_failure(cert),
                rustls::Error::NoCertificatesPresented => {
                    "TLS certificate verification failed: the upstream presented no certificate"
                }
                _ => "TLS handshake failed",
            });
        }
        if let Some(io) = cause.downcast_ref::<std::io::Error>() {
            let reason = match io.kind() {
                ErrorKind::ConnectionRefused => Some("connection refused"),
                ErrorKind::ConnectionReset => Some("connection reset"),
                ErrorKind::ConnectionAborted => Some("connection aborted"),
                ErrorKind::BrokenPipe => Some("connection closed while writing"),
                ErrorKind::UnexpectedEof => Some("connection closed before the response finished"),
                ErrorKind::HostUnreachable | ErrorKind::NetworkUnreachable => {
                    Some("network unreachable")
                }
                _ => None,
            };
            if reason.is_some() {
                return reason;
            }
        }
    }
    None
}

/// Why the upstream's certificate was rejected, in words an operator can
/// act on. rustls reports some causes only as an opaque
/// `CertificateError::Other` wrapping the validator's own error.
fn certificate_failure(cert: &rustls::CertificateError) -> &'static str {
    use rustls::CertificateError as E;
    match cert {
        E::UnknownIssuer => {
            "TLS certificate verification failed: the upstream's certificate is not \
             issued by a trusted CA"
        }
        E::Expired | E::ExpiredContext { .. } => {
            "TLS certificate verification failed: the upstream's certificate has expired"
        }
        E::NotValidYet | E::NotValidYetContext { .. } => {
            "TLS certificate verification failed: the upstream's certificate is not valid yet"
        }
        E::NotValidForName | E::NotValidForNameContext { .. } => {
            "TLS certificate verification failed: the upstream's certificate is not valid \
             for the host name or IP address it was reached at"
        }
        E::Other(other)
            if matches!(
                other.0.downcast_ref::<webpki::Error>(),
                Some(webpki::Error::CaUsedAsEndEntity)
            ) =>
        {
            "TLS certificate verification failed: the upstream presented a CA certificate \
             as its server certificate; it needs a leaf certificate (CA:FALSE) signed by \
             that CA"
        }
        _ => "TLS certificate verification failed",
    }
}

pub(crate) fn transport_has_io_kind(
    err: &(dyn std::error::Error + 'static),
    kind: std::io::ErrorKind,
) -> bool {
    transport_causes(err).any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == kind)
    })
}

fn transport_causes<'a>(
    err: &'a (dyn std::error::Error + 'static),
) -> impl Iterator<Item = &'a (dyn std::error::Error + 'static)> {
    std::iter::successors(Some(err), |cause| {
        // io::Error::source() skips the wrapped error itself.
        cause
            .downcast_ref::<std::io::Error>()
            .and_then(|io| io.get_ref().map(|inner| inner as _))
            .or_else(|| cause.source())
    })
}

/// Classify a response read failure. The request's own deadline running out
/// is a [`BridgeError::Timeout`] counted from `started`, as it is before the
/// head arrives. Every other failure is [`upstream_body_lost`].
pub fn upstream_body_read_error(err: &reqwest::Error, started: Instant) -> BridgeError {
    // The kernel giving up on the connection reads as a timeout too.
    if err.is_timeout() && !transport_has_io_kind(err, std::io::ErrorKind::TimedOut) {
        log_body_read_causes(err);
        return BridgeError::Timeout {
            elapsed_ms: started.elapsed().as_millis() as u64,
            cause: String::new(),
        };
    }
    upstream_body_lost(err)
}

/// The failure of an answer that began and could not be read to its end,
/// which no other target is asked for. Carries the safe transport cause.
pub fn upstream_body_lost(err: &reqwest::Error) -> BridgeError {
    log_body_read_causes(err);
    let decode_error = "error decoding response body".to_string();
    let reason = if err.is_timeout() {
        Some("timed out while receiving the response body")
    } else {
        transport_diagnostic(err)
    };
    match reason {
        Some(reason) => BridgeError::UpstreamBodyUnread {
            status: None,
            decode_error,
            reason: reason.to_string(),
        },
        None => BridgeError::UpstreamDecode(decode_error),
    }
}

/// Log why a response body could not be read. `Response::json` reports a parse
/// failure through the same error type, and that source is a serde message that
/// can quote the body, a token included, so a parse failure logs nothing here.
pub fn log_body_read_causes(err: &reqwest::Error) {
    let mut source = std::error::Error::source(err);
    while let Some(cause) = source {
        if cause.is::<serde_json::Error>() {
            return;
        }
        source = cause.source();
    }
    tracing::warn!(
        error = %transport_error_message(err),
        "reading the upstream response body failed",
    );
}

/// Classify a `reqwest` **send** failure into its [`BridgeError`].
///
/// reqwest reports a *builder* error when the request could not even be
/// constructed. In practice that is an `api_base` that does not parse as a
/// URL: [`crate::url_cache::EndpointUrl::Unparsed`] deliberately hands the
/// raw string to the request builder so the message stays exactly what it
/// always was, and the parse failure then surfaces here at `send()` with
/// `is_builder()` set. Some builder failures carry the configured URL.
/// That URL belongs in diagnostics.
///
/// Nothing was sent, so this is customer-fixable upstream config — the same
/// class as a *missing* `api_base`, which already maps to
/// [`BridgeError::InvalidUpstreamConfig`] — rather than a transport failure.
/// Calling it `Transport` would report a 502 for an operator's typo, retry
/// a URL that can never parse, and (via
/// [`BridgeError::reached_upstream`]) count it against the target's
/// `aisix_deployment_*` health even though no provider was contacted.
///
/// A timeout (the connect timeout, or the request's own) is
/// [`BridgeError::Timeout`], `started` being when the request went out: the
/// default retries do not repeat a wait the caller already sat through.
///
/// Use at `send()` sites only. A failure reading an already-open response
/// body or stream is never a builder error and stays [`BridgeError::Transport`].
pub fn send_error(started: Instant) -> impl Fn(reqwest::Error) -> BridgeError {
    move |err| classify_send_error(&err, started)
}

/// [`send_error`] over a borrowed error.
pub fn classify_send_error(err: &reqwest::Error, started: Instant) -> BridgeError {
    if !err.is_builder() {
        return if err.is_timeout() {
            BridgeError::Timeout {
                elapsed_ms: started.elapsed().as_millis() as u64,
                cause: transport_error_message(err),
            }
        } else {
            BridgeError::http_transport(err)
        };
    }
    let diagnostic = transport_error_message(err);
    if err.url().is_some() {
        BridgeError::InvalidUpstreamEndpoint {
            message: "could not build the upstream request".into(),
            diagnostic,
        }
    } else {
        BridgeError::InvalidUpstreamConfig(diagnostic)
    }
}

/// Bound one upstream attempt, including credential work and body reads
/// when the caller includes them in the future.
pub async fn with_deadline<T>(
    deadline: Option<Duration>,
    started: Instant,
    attempt: impl std::future::Future<Output = Result<T, BridgeError>>,
) -> Result<T, BridgeError> {
    let Some(deadline) = deadline else {
        return attempt.await;
    };
    tokio::time::timeout_at((started + deadline).into(), attempt)
        .await
        .map_err(|_| BridgeError::Timeout {
            elapsed_ms: started.elapsed().as_millis() as u64,
            cause: String::new(),
        })?
}

/// Serialize an upstream request body into an exactly-sized buffer.
///
/// Send it with `.body(bytes)` instead of `RequestBuilder::json`, and build
/// it BEFORE the request future, so whatever it was built from — a
/// `serde_json::Value`, a translated wire struct — is dropped before the
/// upstream is awaited. reqwest keeps the body until the response head
/// arrives, which for a non-streaming call is the whole upstream wait, and
/// the handler still holds its parsed request for retry and fallback; every
/// other copy alive across that await is one more multiple of a request
/// that can carry tens of MB of base64 images. The text is written to a
/// buffer the thread keeps, unless it was a large one, and copied once.
pub fn json_body<T: serde::Serialize + ?Sized>(value: &T) -> serde_json::Result<bytes::Bytes> {
    const KEPT: usize = 64 * 1024;
    thread_local! {
        static BUF: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
    }
    let mut buf = BUF.take();
    buf.clear();
    let written = crate::json::append(&mut buf, value);
    if buf.capacity() > KEPT {
        written?;
        buf.shrink_to_fit();
        return Ok(bytes::Bytes::from(buf));
    }
    let body = written.map(|()| bytes::Bytes::copy_from_slice(&buf));
    BUF.set(buf);
    body
}

/// Same as [`transport_error_message`] for error types that aren't
/// `reqwest::Error` (websocket handshakes, SDK dispatch errors) — no URL
/// is available to redact, so only the cause chain is appended.
pub fn error_with_causes(err: &(dyn std::error::Error + 'static)) -> String {
    let mut msg = err.to_string();
    append_source_chain(&mut msg, err);
    msg
}

fn append_source_chain(msg: &mut String, err: &(dyn std::error::Error + 'static)) {
    let mut source = err.source();
    let mut depth = 0;
    while let Some(cause) = source {
        if depth >= MAX_SOURCE_DEPTH {
            break;
        }
        let text = cause.to_string();
        // hyper repeats the innermost message at several levels; only add
        // a cause that isn't already the tail of what we have.
        if !text.is_empty() && !msg.ends_with(&text) {
            msg.push_str(": ");
            msg.push_str(&text);
        }
        source = cause.source();
        depth += 1;
    }
}

/// Replace the values of credential-bearing query parameters with
/// `REDACTED`, leaving everything else (host, path, `api-version`, …)
/// intact for diagnosis.
pub fn redact_url(url: &reqwest::Url) -> String {
    redact_url_query(url.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_for_the_typed_io_cause_inside_wrapped_errors() {
        use std::io::{Error, ErrorKind};

        let eof = Error::other(Error::from(ErrorKind::UnexpectedEof));
        let reset = Error::other(Error::from(ErrorKind::ConnectionReset));
        assert!(transport_has_io_kind(&eof, ErrorKind::UnexpectedEof));
        assert!(!transport_has_io_kind(&reset, ErrorKind::UnexpectedEof));
    }

    #[test]
    fn json_body_is_the_serialization_in_a_buffer_of_exactly_its_length() {
        // Large enough that `to_vec`'s doubling leaves spare capacity.
        let value = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "x".repeat(300_000)}],
        });
        let body = json_body(&value).unwrap();
        assert_eq!(body, serde_json::to_vec(&value).unwrap());
        // Converting back hands over the buffer as it is held, capacity
        // included.
        let len = body.len();
        assert_eq!(Vec::from(body).capacity(), len);
    }

    #[test]
    fn json_body_carries_nothing_over_from_the_body_before_it() {
        struct Broken;
        impl serde::Serialize for Broken {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                use serde::ser::SerializeSeq;
                s.serialize_seq(None)?.serialize_element("written")?;
                Err(serde::ser::Error::custom("broken"))
            }
        }
        let long = serde_json::json!({"model": "m", "input": "x".repeat(1_000)});
        let short = serde_json::json!({"model": "m"});
        json_body(&long).unwrap();
        assert_eq!(json_body(&short).unwrap(), r#"{"model":"m"}"#);
        assert!(json_body(&Broken).is_err());
        assert_eq!(json_body(&short).unwrap(), r#"{"model":"m"}"#);
    }

    #[test]
    fn defaults_bound_connect_and_expire_idle_before_reqwest_would() {
        let cfg = UpstreamHttpConfig::default();
        assert!(cfg.connect_timeout.is_some(), "connect must be bounded");
        assert!(cfg.tcp_keepalive.is_some(), "keepalive must be on");
        // reqwest's own default is 90s; anything at or above that reopens
        // the stale-pooled-connection window this config exists to close.
        assert!(cfg.pool_idle_timeout.unwrap() < Duration::from_secs(90));
    }

    /// The keepalive timer of a pooled connection, as the kernel shows it.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn keepalive_is_on_by_default_and_a_zero_idle_time_turns_it_off() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        async fn keepalive_armed(cfg: &UpstreamHttpConfig) -> bool {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (mut sock, peer) = listener.accept().await.unwrap();
                let _ = sock.read(&mut [0; 1024]).await.unwrap();
                sock.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n")
                    .await
                    .unwrap();
                (sock, peer)
            });
            let client = connection_settings(reqwest::Client::builder().no_proxy(), cfg)
                .build()
                .unwrap();
            client.get(format!("http://{addr}/")).send().await.unwrap();
            let (_sock, peer) = server.await.unwrap();
            // The client end's line: its own port, the server's, and the
            // active timer (02 is keepalive).
            let local = format!("0100007F:{:04X}", peer.port());
            let table = std::fs::read_to_string("/proc/net/tcp").unwrap();
            let line = table
                .lines()
                .map(|l| l.split_whitespace().collect::<Vec<_>>())
                .find(|f| f.get(1) == Some(&local.as_str()))
                .expect("the pooled connection is open");
            line[5].starts_with("02:")
        }

        assert!(keepalive_armed(&UpstreamHttpConfig::default()).await);
        assert!(
            !keepalive_armed(&UpstreamHttpConfig {
                tcp_keepalive: None,
                ..UpstreamHttpConfig::default()
            })
            .await
        );
    }

    #[test]
    fn client_builder_applies_settings() {
        // Smoke: the builder must accept every configured knob.
        let client = client_builder().user_agent("aisix-test").build();
        assert!(client.is_ok(), "{:?}", client.err());
    }

    /// Every outbound HTTP client in the workspace must be built from
    /// [`client_builder`], or it silently keeps reqwest's defaults — no
    /// connect timeout, TCP keepalive off, and a 90s pooled-connection
    /// lifetime that outlives a typical hop's idle timeout. Nothing else
    /// catches that: such a client works fine until a load balancer
    /// starts reaping connections it still considers usable.
    ///
    /// The first pass of this (AISIX-Cloud#1122) converted the provider
    /// bridges only, leaving the guardrail, MCP, A2A, telemetry, and
    /// exporter clients on the defaults — which is what this test exists
    /// to stop repeating (AISIX-Cloud#1126).
    #[test]
    fn no_production_code_builds_a_bare_reqwest_client() {
        let crates_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
        let mut offenders = Vec::new();
        for file in rust_sources(crates_dir) {
            let src = std::fs::read_to_string(&file).expect("read source");
            // Tests build throwaway clients on purpose; only the
            // production half of each file is in scope.
            let production = production_half(&src);
            // `shared_http_client()` in aisix-mcp is the sanctioned
            // counterpart of `client_builder()` for rmcp's own reqwest
            // line (rmcp pins 0.13; it gets the same
            // `upstream_http::config()` values applied). The exemption is
            // scoped to that one file so a bare rmcp client anywhere else
            // still gets flagged.
            let sanctioned_rmcp_site = file.ends_with("aisix-mcp/src/bridge.rs");
            for (n, line) in production.lines().enumerate() {
                if sanctioned_rmcp_site && line.contains("rmcp_reqwest::Client::") {
                    continue;
                }
                if line.contains("reqwest::Client::builder()")
                    || line.contains("reqwest::Client::new()")
                {
                    offenders.push(format!("{}:{}", file.display(), n + 1));
                }
            }
        }
        // This module is where the shared builder is defined.
        offenders.retain(|o| !o.contains("upstream_http.rs"));
        assert!(
            offenders.is_empty(),
            "these build a reqwest client directly instead of \
             `aisix_gateway::client_builder()`:\n{}",
            offenders.join("\n"),
        );
    }

    /// The outbound stacks that are *not* reqwest each have exactly one
    /// sanctioned construction site, and each of those sites is the only
    /// thing standing between the `upstream` block and a client that
    /// quietly trusts the wrong set of roots or dials on a budget nobody
    /// configured.
    ///
    /// Nothing else catches a regression here: a client built without the
    /// shared material works perfectly against every public provider and
    /// fails only against the private CA the setting exists for, or only
    /// once a hop starts reaping connections — which is to say, only in
    /// the customer's environment.
    ///
    /// Each entry is (probe, what the file must also mention, why).
    #[test]
    fn every_non_reqwest_outbound_stack_applies_the_shared_upstream_settings() {
        const RULES: &[(&str, &str, &str)] = &[
            (
                // Catches a *new* WebSocket call site: `connect_async`
                // builds its own connector over webpki roots only.
                "tokio_tungstenite::connect_async(",
                "rustls_client_config",
                "the Realtime WebSocket must dial through the shared rustls config \
                 (`connect_async` builds its own connector over webpki roots only)",
            ),
            (
                // Catches the existing call site being weakened — passing
                // `Connector::Plain` or `None` still compiles and still
                // connects, just to a different set of roots.
                "connect_async_tls_with_config",
                "rustls_client_config",
                "the Realtime WebSocket connector must come from \
                 `upstream_tls::rustls_client_config()`",
            ),
            (
                // Both WebSocket probes again, for the other half of the
                // `upstream` block: the Realtime dial is the one upstream
                // path with no deadline of its own — the session's idle
                // cap only starts once the socket is up, so an unbounded
                // dial hangs the upgrade until the kernel exhausts its
                // SYN retries, minutes after every other route would have
                // failed at `upstream.connect_timeout`.
                "tokio_tungstenite::connect_async(",
                "upstream_http::config().connect_timeout",
                "the Realtime WebSocket dial must be bounded by \
                 `upstream.connect_timeout`",
            ),
            (
                "connect_async_tls_with_config",
                "upstream_http::config().connect_timeout",
                "the Realtime WebSocket dial must be bounded by \
                 `upstream.connect_timeout`",
            ),
            (
                // The proxy-aware dial: `client_async_tls_with_config`
                // takes whatever connector it is handed, `None` included.
                "client_async_tls_with_config",
                "rustls_client_config",
                "the Realtime WebSocket connector must come from \
                 `upstream_tls::rustls_client_config()`",
            ),
            (
                "client_async_tls_with_config",
                "upstream_http::config().connect_timeout",
                "the Realtime WebSocket dial must be bounded by \
                 `upstream.connect_timeout`",
            ),
            (
                // The proxy environment: a WebSocket dial that opens its
                // own socket reaches the upstream directly even where
                // every other upstream call goes through HTTPS_PROXY.
                "tokio_tungstenite::connect_async(",
                "upstream_dial::connect(",
                "the Realtime WebSocket must open its stream with `upstream_dial::connect` \
                 so it follows the proxy environment",
            ),
            (
                "connect_async_tls_with_config",
                "upstream_dial::connect(",
                "the Realtime WebSocket must open its stream with `upstream_dial::connect` \
                 so it follows the proxy environment",
            ),
            (
                "client_async_tls_with_config",
                "upstream_dial::connect(",
                "the Realtime WebSocket must open its stream with `upstream_dial::connect` \
                 so it follows the proxy environment",
            ),
            (
                "aws_config::SdkConfig::builder()",
                // Spelled in full: `build_aws_http_client()` contains
                // the bare name, and it is the un-memoized builder a
                // production call site must NOT reach.
                "upstream_tls::aws_http_client()",
                "Bedrock SDK clients must be built on `upstream_tls::aws_http_client()`",
            ),
            (
                // A `SdkConfig` without one does not fall back to the
                // shared settings: the SDK's own default plugins put
                // their 3.1s connect timeout back, so the operator's
                // `upstream.connect_timeout` reaches every outbound
                // client except this one.
                "aws_config::SdkConfig::builder()",
                "timeout_config",
                "Bedrock SDK clients must carry a `TimeoutConfig` built from \
                 `upstream_http::config()`",
            ),
            (
                // The STS / default-chain loader behind Bedrock credentials.
                "aws_config::defaults(",
                "upstream_tls::aws_http_client()",
                "AWS SDK configuration must be built on `upstream_tls::aws_http_client()`",
            ),
            (
                // A credential chain built by hand takes its HTTP client from
                // its `ProviderConfig`; without one it falls back to the
                // SDK's own connector, which carries neither the trust roots
                // nor the credential-endpoint routing.
                "DefaultCredentialsChain::builder()",
                "upstream_tls::aws_credential_chain_http_client()",
                "the AWS default credential chain must be built on \
                 `upstream_tls::aws_credential_chain_http_client()`",
            ),
            (
                "aws_config::imds::Client::builder()",
                "upstream_tls::aws_credential_endpoint_http_client()",
                "the instance-metadata client must be built on \
                 `upstream_tls::aws_credential_endpoint_http_client()`",
            ),
            (
                "aws_config::defaults(",
                "timeout_config",
                "AWS SDK configuration must carry a `TimeoutConfig` built from \
                 `upstream_http::config()`",
            ),
            (
                // `object_store`'s own `ClientOptions` defaults carry
                // neither the deployment's trust roots nor its pool and
                // dial budgets — it leaves `pool_idle_timeout` unset,
                // which is reqwest's 90s.
                "AmazonS3Builder::",
                "upstream_client_options",
                "object-store exporters must pass `upstream_client_options()` as client options",
            ),
            (
                "MicrosoftAzureBuilder::",
                "upstream_client_options",
                "object-store exporters must pass `upstream_client_options()` as client options",
            ),
            (
                "GoogleCloudStorageBuilder::",
                "upstream_client_options",
                "object-store exporters must pass `upstream_client_options()` as client options",
            ),
        ];

        let crates_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
        let mut offenders = Vec::new();
        for file in rust_sources(crates_dir) {
            let src = std::fs::read_to_string(&file).expect("read source");
            let production = production_half(&src);
            for (probe, required, why) in RULES {
                if production.contains(probe) && !production.contains(required) {
                    offenders.push(format!("{}: {}", file.display(), why));
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "these reach an external service without the deployment's outbound TLS \
             trust or its connection settings:\n{}",
            offenders.join("\n"),
        );
    }

    /// Request bodies bound for a model upstream go out as [`json_body`]
    /// bytes, never through `RequestBuilder::json`. The builder form keeps
    /// whatever it serialized from alive for as long as the call site
    /// does, which on these routes is the whole upstream wait, and it
    /// hands reqwest a buffer with doubling slack; either one multiplies
    /// what a request carrying tens of MB of images costs while it waits.
    #[test]
    fn upstream_request_bodies_are_sent_as_json_body_bytes() {
        let crates_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
        let mut offenders = Vec::new();
        for file in rust_sources(crates_dir) {
            let relative = file.strip_prefix(crates_dir).expect("under crates");
            let in_scope = relative.components().any(|c| {
                let c = c.as_os_str().to_string_lossy();
                c == "aisix-proxy" || c.starts_with("aisix-provider-")
            });
            if !in_scope {
                continue;
            }
            let src = std::fs::read_to_string(&file).expect("read source");
            let production = without_test_modules(&src);
            for (at, _) in production.match_indices(".json(") {
                let rest = production[at + ".json(".len()..].trim_start();
                // `resp.json()` decodes a response; only an argument sends one.
                if !rest.starts_with(')') {
                    let start = production[..at].rfind('\n').map_or(0, |i| i + 1);
                    let end = production[at..]
                        .find('\n')
                        .map_or(production.len(), |i| at + i);
                    offenders.push(format!(
                        "{}: {}",
                        file.display(),
                        production[start..end].trim()
                    ));
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "send upstream request bodies as `aisix_gateway::json_body` bytes built \
             before the request future, not with `RequestBuilder::json`:\n{}",
            offenders.join("\n"),
        );
    }

    /// A provider bridge that keeps the default `chat_cow` /
    /// `chat_stream_cow` borrows the request for the whole call, so a
    /// translated or rewritten request handed over by value stays alive
    /// through the upstream wait next to its wire body.
    #[test]
    fn provider_bridges_drop_an_owned_request_before_the_upstream_wait() {
        let crates_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
        let mut offenders = Vec::new();
        for file in rust_sources(crates_dir) {
            let in_provider = file.components().any(|c| {
                c.as_os_str()
                    .to_string_lossy()
                    .starts_with("aisix-provider-")
            });
            if !in_provider {
                continue;
            }
            let src = std::fs::read_to_string(&file).expect("read source");
            let production = without_test_modules(&src);
            if !production.contains("impl Bridge for ") {
                continue;
            }
            for method in ["async fn chat_cow(", "async fn chat_stream_cow("] {
                if !production.contains(method) {
                    offenders.push(format!("{}: {method}", file.display()));
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "provider bridges must override the owned-request entry points:\n{}",
            offenders.join("\n"),
        );
    }

    /// `src` with every `#[cfg(test)] mod … { … }` block removed, wherever
    /// it sits. [`production_half`] stops at the first test module, and a
    /// file can declare one (`#[cfg(test)] mod x;`) or nest one near the
    /// top with production code after it.
    fn without_test_modules(src: &str) -> String {
        const MARKER: &str = "#[cfg(test)]";
        let mut out = String::with_capacity(src.len());
        let mut rest = src;
        while let Some(at) = rest.find(MARKER) {
            let after = &rest[at + MARKER.len()..];
            let item = after.trim_start();
            let block = item.starts_with("mod ")
                && item
                    .find(['{', ';'])
                    .is_some_and(|i| item.as_bytes()[i] == b'{');
            if !block {
                out.push_str(&rest[..at + MARKER.len()]);
                rest = after;
                continue;
            }
            out.push_str(&rest[..at]);
            let open = rest.len() - item.len() + item.find('{').unwrap();
            let mut depth = 0usize;
            let mut end = rest.len();
            for (i, c) in rest[open..].char_indices() {
                match c {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            end = open + i + 1;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            rest = &rest[end..];
        }
        out.push_str(rest);
        out
    }

    /// A file-level scan cannot bind the rule above to the production
    /// call site: one qualified mention of `aws_http_client()` anywhere
    /// in the file would excuse a `cfg(not(test))` branch that reached
    /// the un-memoized builder instead. That branch would rebuild the
    /// connector, and re-read the platform trust store, on every Bedrock
    /// request — `build_client` runs per call. So every CALL of the
    /// builder must sit in a function the compiler drops from a release
    /// build.
    #[test]
    fn the_uncached_aws_client_is_only_called_under_cfg_test() {
        let crates_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
        let mut offenders = Vec::new();
        for file in rust_sources(crates_dir) {
            // This file names the probe in the scan's own source; the
            // builders it guards live in `upstream_tls`.
            if file.ends_with("aisix-gateway/src/upstream_http.rs") {
                continue;
            }
            let src = std::fs::read_to_string(&file).expect("read source");
            let lines: Vec<&str> = src.lines().collect();
            for (n, line) in lines.iter().enumerate() {
                let trimmed = line.trim();
                if !trimmed.contains("build_aws_http_client()")
                    // The declaration itself, and prose about it.
                    || trimmed.contains("fn build_aws_http_client()")
                    || trimmed.starts_with("//")
                {
                    continue;
                }
                if !cfg_test_gated(&lines, n) {
                    offenders.push(format!("{}:{}", file.display(), n + 1));
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "`build_aws_http_client()` is the un-memoized constructor and must only be \
             called from a `#[cfg(test)]` function; production calls \
             `upstream_tls::aws_http_client()`:\n{}",
            offenders.join("\n"),
        );
    }

    /// Whether the function containing line `n` is `#[cfg(test)]`:
    /// walk back to its signature, then over the attributes and doc
    /// comments stacked above it.
    fn cfg_test_gated(lines: &[&str], n: usize) -> bool {
        let Some(sig) = lines[..n].iter().rposition(|l| {
            l.trim_start().starts_with("fn ") || l.trim_start().starts_with("pub fn ")
        }) else {
            return false;
        };
        lines[..sig]
            .iter()
            .rev()
            .take_while(|l| {
                let t = l.trim();
                t.starts_with('#') || t.starts_with("///") || t.starts_with("//")
            })
            .any(|l| l.trim() == "#[cfg(test)]")
    }

    /// The part of a source file that is not the test module.
    ///
    /// Cuts at the top-level `#[cfg(test)] mod …` specifically, not at
    /// the first `#[cfg(test)]` anywhere: that attribute is also used on
    /// struct fields and match arms, several of which appear near the
    /// top of a file, and cutting there silently excused everything
    /// below from every scan in this module.
    fn production_half(src: &str) -> &str {
        ["\n#[cfg(test)]\nmod ", "\n#[cfg(test)]\npub(crate) mod "]
            .iter()
            .filter_map(|marker| src.find(marker))
            .min()
            .map_or(src, |i| &src[..i])
    }

    /// The scans above are only worth their runtime if they actually see
    /// the whole file — an early `#[cfg(test)]` field attribute used to
    /// hide every call site under it.
    #[test]
    fn production_half_cuts_at_the_test_module_not_a_field_attribute() {
        let src = "struct S {\n    #[cfg(test)]\n    probe: bool,\n}\nfn f() {}\n\
                   #[cfg(test)]\nmod tests {\n    fn t() {}\n}\n";
        let production = production_half(src);
        assert!(production.contains("fn f()"), "{production}");
        assert!(!production.contains("fn t()"), "{production}");
        let shared = "fn f() {}\n#[cfg(test)]\npub(crate) mod tests {\n    fn t() {}\n}\n";
        assert!(!production_half(shared).contains("fn t()"));
    }

    /// On a thread-per-core worker every dispatch runs on that worker's
    /// own pool, and that one pool stands in for all dispatch clients.
    /// They must inherit the same user agent from `client_builder`.
    ///
    /// That substitution is only invisible while the clients it replaces
    /// agree on the user agent. Give one bridge its own and the header
    /// it sends changes depending on which thread dispatched the
    /// request, which is not something an upstream-facing identity is
    /// allowed to do. Whoever wants a distinct user agent has to give
    /// that client a distinct pool as well.
    #[test]
    fn every_dispatch_client_presents_the_same_user_agent() {
        let crates_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
        let mut offenders = Vec::new();
        for file in rust_sources(crates_dir) {
            // These clients never reach the dispatch pools; their
            // existing control-plane/exporter identities are separate.
            if [
                "aisix-gateway/src/upstream_http.rs",
                "aisix-mcp/src/bridge.rs",
                "aisix-server/src/telemetry.rs",
                "aisix-server/src/heartbeat.rs",
                "aisix-obs/src/otlp_http_sink.rs",
            ]
            .iter()
            .any(|path| file.ends_with(path))
            {
                continue;
            }
            let src = std::fs::read_to_string(&file).expect("read source");
            for (n, line) in production_half(&src).lines().enumerate() {
                if line.contains(".user_agent(") {
                    offenders.push(format!("{}:{}", file.display(), n + 1));
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "these clients override the user agent inherited from \
             `client_builder`, which the per-worker pool also uses:\n{}",
            offenders.join("\n"),
        );
    }

    fn rust_sources(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        let Ok(entries) = std::fs::read_dir(dir) else {
            return out;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if path
                    .file_name()
                    .is_some_and(|n| n == "tests" || n == "target")
                {
                    continue;
                }
                out.extend(rust_sources(&path));
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
        out
    }

    #[test]
    fn redacts_credential_query_params_only() {
        let url = reqwest::Url::parse(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent\
             ?key=AIzaSy-super-secret&alt=sse",
        )
        .unwrap();
        let out = redact_url(&url);
        assert!(!out.contains("AIzaSy-super-secret"), "{out}");
        assert!(out.contains("key=REDACTED"), "{out}");
        // Non-credential params stay readable — they're the diagnostic bit.
        assert!(out.contains("alt=sse"), "{out}");
    }

    #[test]
    fn redacts_access_token_case_insensitively() {
        let url =
            reqwest::Url::parse("https://example.com/v1/chat?Access_Token=ya29.live&x=1").unwrap();
        let out = redact_url(&url);
        assert!(!out.contains("ya29.live"), "{out}");
        assert!(out.contains("x=1"), "{out}");
    }

    /// Suffix matching exists so vendor-prefixed and punctuation variants
    /// don't have to be enumerated one by one — each of these would have
    /// slipped through an exact-name denylist.
    #[test]
    fn redacts_credential_parameter_aliases() {
        for name in [
            "api-key",
            "api_key",
            "apiKey",
            "client_secret",
            "client-secret",
            "X-Amz-Signature",
            "X-Amz-Security-Token",
            "X-Amz-Credential",
            "SIG",
            "refresh_token",
            "subscription-key",
        ] {
            let url = reqwest::Url::parse(&format!("https://h/p?{name}=live-secret-value&keep=1"))
                .unwrap();
            let out = redact_url(&url);
            assert!(
                !out.contains("live-secret-value"),
                "{name} was not redacted: {out}"
            );
            assert!(out.contains("keep=1"), "{name} over-redacted: {out}");
        }
    }

    /// The flip side: parameters that merely look credential-ish must stay
    /// readable, since they are the diagnostic content of the URL.
    #[test]
    fn keeps_non_credential_parameters_readable() {
        let url = reqwest::Url::parse(
            "https://h/p?api-version=2024-10-21&alt=sse&keyword=hello&signature_version=4",
        )
        .unwrap();
        let out = redact_url(&url);
        assert!(out.contains("api-version=2024-10-21"), "{out}");
        assert!(out.contains("alt=sse"), "{out}");
        assert!(out.contains("keyword=hello"), "{out}");
        assert!(out.contains("signature_version=4"), "{out}");
    }

    #[test]
    fn url_without_query_is_untouched() {
        let url = reqwest::Url::parse("https://api.openai.com/v1/chat/completions").unwrap();
        assert_eq!(
            redact_url(&url),
            "https://api.openai.com/v1/chat/completions"
        );
    }

    #[derive(Debug)]
    struct Layer(&'static str, Option<Box<Layer>>);

    impl std::fmt::Display for Layer {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.0)
        }
    }

    impl std::error::Error for Layer {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            self.1
                .as_ref()
                .map(|b| b.as_ref() as &(dyn std::error::Error + 'static))
        }
    }

    #[test]
    fn cause_chain_is_flattened_into_one_line() {
        let err = Layer(
            "error sending request",
            Some(Box::new(Layer(
                "client error (Connect)",
                Some(Box::new(Layer("tcp connect error: refused", None))),
            ))),
        );
        assert_eq!(
            error_with_causes(&err),
            "error sending request: client error (Connect): tcp connect error: refused"
        );
    }

    #[test]
    fn repeated_tail_cause_is_not_duplicated() {
        // hyper commonly restates the innermost message one level up.
        let err = Layer("outer: refused", Some(Box::new(Layer("refused", None))));
        assert_eq!(error_with_causes(&err), "outer: refused");
    }

    /// The whole point of `transport_error_message`, against a real
    /// `reqwest::Error` rather than a hand-built chain: reqwest's own
    /// `Display` is "error sending request for url (…)" for a refused
    /// connection, a DNS failure, a TLS error, and a stale pooled
    /// connection alike. Operators can't tell those apart, which is what
    /// made AISIX-Cloud#1122 undiagnosable from the logs.
    #[tokio::test]
    async fn real_transport_error_names_the_root_cause() {
        let client = client_builder().build().expect("client builds");
        let err = client
            .get("http://127.0.0.1:1/v1/chat/completions")
            .send()
            .await
            .expect_err("nothing listens on port 1");

        let top_level = err.to_string();
        let with_causes = transport_error_message(&err);

        assert!(
            !top_level.to_lowercase().contains("refused"),
            "reqwest's Display is expected to hide the cause; got: {top_level}"
        );
        assert!(
            with_causes.to_lowercase().contains("refused"),
            "the cause chain must name the actual fault; got: {with_causes}"
        );
        assert!(
            with_causes.len() > top_level.len(),
            "causes must add information"
        );
    }

    /// The client's own timeout running out is the upstream not answering in
    /// time, not a broken connection.
    #[tokio::test]
    async fn a_send_that_times_out_is_a_timeout() {
        let silent = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", silent.local_addr().unwrap());
        let started = Instant::now();
        let err = client_builder()
            .timeout(Duration::from_millis(50))
            .build()
            .unwrap()
            .get(url)
            .send()
            .await
            .map_err(send_error(started))
            .expect_err("nothing answers");
        assert!(
            matches!(err, BridgeError::Timeout { elapsed_ms, .. } if elapsed_ms >= 50),
            "{err:?}"
        );
    }

    /// The distinction `send_error` exists to make. `EndpointUrl::Unparsed`
    /// hands a malformed `api_base` to the request builder verbatim, and
    /// reqwest reports the parse failure only here, at `send()`, as a
    /// builder error with no URL attached. Classifying it as `Transport`
    /// would 502 an operator's typo, retry a URL that can never parse, and
    /// count it against the target's upstream health.
    #[tokio::test]
    async fn builder_errors_are_upstream_config_not_transport() {
        let client = reqwest::Client::new();
        let builder_err = crate::url_cache::EndpointUrl::Unparsed("ht tp://not a url".to_string())
            .post_on(&client)
            .send()
            .await
            .expect_err("a malformed api_base cannot produce a response");
        assert!(builder_err.is_builder());
        assert!(matches!(
            send_error(Instant::now())(builder_err),
            BridgeError::InvalidUpstreamConfig(_)
        ));

        // A real connection attempt to a closed port stays transport: we
        // did try to reach the provider, and that is upstream health.
        let io_err = client
            .post("http://127.0.0.1:1/v1/chat/completions")
            .send()
            .await
            .expect_err("nothing listens on port 1");
        assert!(!io_err.is_builder());
        let error = send_error(Instant::now())(io_err);
        assert_eq!(error.http_status(), 502);
        assert_eq!(error.error_type(), "transport_error");
        assert!(error.reached_upstream());
    }

    #[test]
    fn builder_error_keeps_its_url_in_diagnostics() {
        let err = reqwest::Client::new()
            .get("file:///diagnostic-marker?key=query-value")
            .build()
            .unwrap_err();
        assert!(err.is_builder());
        assert!(err.url().is_some());
        let err = send_error(Instant::now())(err);
        assert_eq!(err.http_status(), 400);
        assert_eq!(err.error_type(), "invalid_request_error");
        assert!(!err.reached_upstream());
        assert_eq!(
            err.public_message(),
            "invalid upstream configuration: could not build the upstream request",
        );
        let diagnostic = err.to_string();
        assert!(diagnostic.contains("diagnostic-marker?key=REDACTED"));
        assert!(diagnostic.contains("URL scheme is not allowed"));
        assert!(!diagnostic.contains("query-value"));
    }

    /// Run `f` under a capturing subscriber; returns its result and what it logged.
    async fn capture_logs<T>(f: impl std::future::Future<Output = T>) -> (T, String) {
        #[derive(Clone, Default)]
        struct Buf(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Buf {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let buf = Buf::default();
        let writer = buf.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);
        // A callsite first hit where no subscriber was set has cached "disabled".
        tracing::callsite::rebuild_interest_cache();
        let out = f.await;
        let logged = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        (out, logged)
    }

    /// The diagnosis the OIDC discovery and JWKS logs depend on: against a real
    /// TLS handshake, reqwest's `Display` says only "error sending request",
    /// the certificate failure is in the chain, and the credential in the query
    /// stays out of it.
    #[tokio::test]
    async fn an_untrusted_certificate_is_named_and_the_query_credential_is_not() {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let cert = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
        let config = rustls::ServerConfig::builder()
            .with_no_client_auth()
            .with_single_cert(
                vec![cert.cert.der().clone()],
                rustls::pki_types::PrivateKeyDer::Pkcs8(cert.key_pair.serialize_der().into()),
            )
            .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(std::sync::Arc::new(config));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            while let Ok((sock, _)) = listener.accept().await {
                let acceptor = acceptor.clone();
                tokio::spawn(async move {
                    let _ = acceptor.accept(sock).await;
                });
            }
        });

        let err = client_builder()
            .build()
            .unwrap()
            .get(format!(
                "https://localhost:{port}/jwks?access_token=sk-live-1"
            ))
            .send()
            .await
            .expect_err("the certificate is not trusted");

        assert!(
            !err.to_string().to_lowercase().contains("certificate"),
            "reqwest's Display is expected to hide the cause: {err}"
        );
        let message = transport_error_message(&err);
        assert!(message.contains("certificate"), "{message}");
        assert!(!message.contains("sk-live-1"), "{message}");
    }

    /// A body that stops short of its `Content-Length`: the error's text, which
    /// reaches the usage event, stays reqwest's top-level message, and the cause
    /// goes to the log.
    #[tokio::test]
    async fn a_failed_body_read_logs_its_cause_and_keeps_its_text() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = sock.read(&mut request).await;
            sock.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 100\r\n\r\nshort")
                .await
                .unwrap();
        });

        let read_err = reqwest::get(format!("http://{addr}/"))
            .await
            .unwrap()
            .bytes()
            .await
            .expect_err("the body is cut short");
        let top_level = read_err.to_string();
        let cause = std::error::Error::source(&read_err)
            .expect("reqwest carries the cause in source()")
            .to_string();
        assert!(!top_level.contains(&cause), "{top_level}");

        let (err, logged) =
            capture_logs(async { upstream_body_read_error(&read_err, Instant::now()) }).await;
        assert!(
            matches!(
                &err,
                BridgeError::UpstreamBodyUnread {
                    status: None,
                    decode_error,
                    ..
                } if decode_error == "error decoding response body"
            ),
            "{err:?}"
        );
        assert_eq!(
            err.to_string(),
            "failed to read upstream response body: connection closed before the response finished",
        );
        assert!(logged.contains(&cause), "{logged}");
    }

    /// serde quotes what it could not parse, and this body may be a token response.
    #[tokio::test]
    async fn an_unparsable_body_logs_nothing_that_could_quote_it() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = sock.read(&mut request).await;
            let body = r#"{"access_token": 1, "x": "tok-LEAK"#;
            let head = format!("HTTP/1.1 200 OK\r\ncontent-length: {}\r\n\r\n", body.len());
            sock.write_all(head.as_bytes()).await.unwrap();
            sock.write_all(body.as_bytes()).await.unwrap();
        });

        let parse_err = reqwest::get(format!("http://{addr}/"))
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .expect_err("the body is not JSON");
        let (_, logged) = capture_logs(async { log_body_read_causes(&parse_err) }).await;
        assert!(logged.is_empty(), "{logged}");
    }

    #[test]
    fn classical_apply_tls_and_caller_chosen_fail_closed_on_malformed_material() {
        use std::sync::Arc;

        let bad_ca = TlsSettings {
            extra_ca_pem: Some(Arc::new(
                b"-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n".to_vec(),
            )),
            client_identity: None,
            verify: true,
            post_quantum_key_exchange: false,
            policy: Default::default(),
        };
        let err = apply_tls_checked(base_client_builder(), &bad_ca)
            .expect_err("malformed ca_file with PQC disabled must fail closed");
        assert!(err.contains("upstream.tls.ca_file"), "{err}");

        let err = caller_chosen_peer_client_builder_for(&bad_ca).expect_err(
            "caller-chosen builder with malformed ca_file and PQC disabled must fail closed",
        );
        assert!(err.contains("upstream.tls.ca_file"), "{err}");

        let bad_identity = TlsSettings {
            extra_ca_pem: None,
            client_identity: Some(Arc::new(crate::upstream_tls::ClientIdentityPem {
                key: b"not a key".to_vec(),
                cert: b"not a cert".to_vec(),
            })),
            verify: true,
            post_quantum_key_exchange: false,
            policy: Default::default(),
        };
        let err = apply_tls_checked(base_client_builder(), &bad_identity)
            .expect_err("malformed client_identity with PQC disabled must fail closed");
        assert!(err.contains("upstream.tls.client_cert_file"), "{err}");
    }
}
