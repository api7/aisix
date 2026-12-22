//! `upstream.tls.min_version` and `upstream.tls.key_exchange_groups` reach
//! every outbound client stack, each driven against real rustls servers:
//! one that speaks only the hybrid post-quantum group, one that speaks only
//! a classical group, and one that speaks only TLS 1.2.
//!
//! One binary, one process: the deployment settings and the process-default
//! crypto provider are installed once, the way `main` installs them, from
//! `upstream.tls: {min_version: TLSv1.3, key_exchange_groups:
//! [X25519MLKEM768]}`.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex, OnceLock};

use aisix_core::models::provider_key::{ProviderKeyTls, UpstreamConnection};
use aisix_gateway::upstream_http::{self, UpstreamHttpConfig};
use aisix_gateway::upstream_tls::{self, TlsSettings};
use rustls::NamedGroup;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;

struct Pki {
    _dir: tempfile::TempDir,
    ca_path: String,
    ca_pem: Vec<u8>,
    server_cert: rustls::pki_types::CertificateDer<'static>,
    server_key: Vec<u8>,
    client_cert_pem: Vec<u8>,
    client_key_pem: Vec<u8>,
}

fn pki() -> &'static Pki {
    static PKI: OnceLock<Pki> = OnceLock::new();
    PKI.get_or_init(|| {
        let mut ca = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
        ca.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        let ca_key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
        let ca_cert = ca.self_signed(&ca_key).unwrap();

        let leaf = rcgen::CertificateParams::new(vec!["localhost".to_string()]).unwrap();
        let leaf_key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
        let leaf_cert = leaf.signed_by(&leaf_key, &ca_cert, &ca_key).unwrap();

        let client = rcgen::CertificateParams::new(vec!["aisix-dp".to_string()]).unwrap();
        let client_key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
        let client_cert = client.signed_by(&client_key, &ca_cert, &ca_key).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let ca_path = dir.path().join("ca.pem");
        std::fs::write(&ca_path, ca_cert.pem()).unwrap();
        Pki {
            ca_path: ca_path.to_string_lossy().into_owned(),
            _dir: dir,
            ca_pem: ca_cert.pem().into_bytes(),
            server_cert: leaf_cert.der().clone(),
            server_key: leaf_key.serialize_der(),
            client_cert_pem: client_cert.pem().into_bytes(),
            client_key_pem: client_key.serialize_pem().into_bytes(),
        }
    })
}

/// Install the deployment's settings the way `main` does: the
/// process-default provider from the whole config, then the outbound
/// clients' settings from `upstream.tls`.
fn init() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        for key in [
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ] {
            std::env::remove_var(key);
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        std::fs::write(
            &path,
            format!(
                r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
proxy:
  addr: "127.0.0.1:0"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k"]
upstream:
  tls:
    ca_file: "{}"
    min_version: "TLSv1.3"
    key_exchange_groups: ["x25519mlkem768"]
"#,
                pki().ca_path
            ),
        )
        .unwrap();
        let cfg = aisix_core::Config::load_from_path(Some(&path)).unwrap();
        aisix_gateway::tls_policy::install_process_default(&cfg).unwrap();
        upstream_http::init(UpstreamHttpConfig {
            tls: TlsSettings::load_upstream(&cfg.upstream.tls).unwrap(),
            ..Default::default()
        })
        .unwrap();
    });
}

#[derive(Clone, Copy)]
enum Peer {
    /// TLS 1.3 with `X25519MLKEM768` only.
    PostQuantum,
    /// TLS 1.3 with `x25519` only.
    Classical,
    /// TLS 1.2 only, every default group.
    Tls12,
}

type Handshakes = Arc<Mutex<Vec<Result<NamedGroup, String>>>>;

/// A server that records every handshake — the negotiated group, or the
/// error — records each request and answers it with an HTTP/1.1 `200`
/// carrying an STS `GetCallerIdentity` result.
async fn spawn_peer(peer: Peer) -> (SocketAddr, Handshakes) {
    let mut provider = rustls::crypto::aws_lc_rs::default_provider();
    let versions: &[&rustls::SupportedProtocolVersion] = match peer {
        Peer::PostQuantum => {
            provider
                .kx_groups
                .retain(|g| g.name() == NamedGroup::X25519MLKEM768);
            &[&rustls::version::TLS13]
        }
        Peer::Classical => {
            provider
                .kx_groups
                .retain(|g| g.name() == NamedGroup::X25519);
            &[&rustls::version::TLS13]
        }
        Peer::Tls12 => &[&rustls::version::TLS12],
    };
    let mut cfg = rustls::ServerConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(versions)
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![pki().server_cert.clone()],
            rustls::pki_types::PrivateKeyDer::Pkcs8(pki().server_key.clone().into()),
        )
        .unwrap();
    cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    let acceptor = TlsAcceptor::from(Arc::new(cfg));
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handshakes: Handshakes = Arc::default();
    let recorded = handshakes.clone();
    tokio::spawn(async move {
        while let Ok((tcp, _)) = listener.accept().await {
            let acceptor = acceptor.clone();
            let recorded = recorded.clone();
            tokio::spawn(async move {
                let mut tls = match acceptor.accept(tcp).await {
                    Ok(tls) => tls,
                    Err(e) => {
                        recorded.lock().unwrap().push(Err(e.to_string()));
                        return;
                    }
                };
                let group = tls
                    .get_ref()
                    .1
                    .negotiated_key_exchange_group()
                    .map(|g| g.name());
                recorded
                    .lock()
                    .unwrap()
                    .push(group.ok_or_else(|| "no group".to_string()));
                let mut request = Vec::new();
                let mut buf = [0u8; 4096];
                while !request_complete(&request) {
                    match tls.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => request.extend_from_slice(&buf[..n]),
                    }
                }
                requests()
                    .lock()
                    .unwrap()
                    .push((addr, String::from_utf8_lossy(&request).into_owned()));
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{STS_IDENTITY}",
                    STS_IDENTITY.len()
                );
                let _ = tls.write_all(response.as_bytes()).await;
                let _ = tls.shutdown().await;
            });
        }
    });
    (addr, handshakes)
}

fn take(handshakes: &Handshakes) -> Vec<Result<NamedGroup, String>> {
    std::mem::take(&mut *handshakes.lock().unwrap())
}

/// Whatever the client did, the server side saw exactly one handshake and
/// it negotiated the post-quantum group.
fn assert_post_quantum(handshakes: &Handshakes, what: &str) {
    let seen = take(handshakes);
    assert!(
        !seen.is_empty() && seen.iter().all(|h| h == &Ok(NamedGroup::X25519MLKEM768)),
        "{what}: expected X25519MLKEM768 handshakes, got {seen:?}"
    );
}

/// The server side saw handshakes and refused every one of them.
fn assert_refused(handshakes: &Handshakes, what: &str) {
    let seen = take(handshakes);
    assert!(
        !seen.is_empty() && seen.iter().all(Result::is_err),
        "{what}: expected only refused handshakes, got {seen:?}"
    );
}

async fn get(client: &reqwest::Client, addr: SocketAddr) -> Result<u16, String> {
    client
        .get(format!("https://localhost:{}/", addr.port()))
        .send()
        .await
        .map(|r| r.status().as_u16())
        .map_err(|e| format!("{e:?}"))
}

#[tokio::test]
async fn the_shared_upstream_client_offers_only_the_configured_groups_and_version() {
    init();
    let client = upstream_http::client_builder().no_proxy().build().unwrap();

    let (pq, pq_seen) = spawn_peer(Peer::PostQuantum).await;
    assert_eq!(get(&client, pq).await, Ok(200));
    assert_post_quantum(&pq_seen, "post-quantum peer");

    let (classical, classical_seen) = spawn_peer(Peer::Classical).await;
    assert!(get(&client, classical).await.is_err());
    wait_for_handshake(&classical_seen).await;
    assert_refused(&classical_seen, "classical-only peer");

    let (tls12, tls12_seen) = spawn_peer(Peer::Tls12).await;
    assert!(get(&client, tls12).await.is_err());
    wait_for_handshake(&tls12_seen).await;
    assert_refused(&tls12_seen, "TLS 1.2-only peer");
}

/// A Provider Key's `post_quantum_key_exchange: false` would otherwise
/// build a classical-only client; with groups configured it is ignored.
#[tokio::test]
async fn a_provider_key_cannot_turn_the_configured_groups_off() {
    init();
    let conn = UpstreamConnection {
        tls: Some(ProviderKeyTls {
            ca_cert: None,
            verify: true,
            post_quantum_key_exchange: Some(false),
        }),
        resolve: Vec::new(),
    };
    let shared = upstream_http::client_builder().no_proxy().build().unwrap();
    let client = upstream_tls::client_for_provider_key(&shared, Some(&conn));

    let (pq, pq_seen) = spawn_peer(Peer::PostQuantum).await;
    assert_eq!(get(&client, pq).await, Ok(200));
    assert_post_quantum(&pq_seen, "post-quantum peer through a key override");

    let (classical, classical_seen) = spawn_peer(Peer::Classical).await;
    assert!(get(&client, classical).await.is_err());
    wait_for_handshake(&classical_seen).await;
    assert_refused(
        &classical_seen,
        "classical-only peer through a key override",
    );
}

/// redis-rs and tonic (etcd) build their rustls configuration with
/// `ClientConfig::builder()`, on the process-default provider.
#[tokio::test]
async fn clients_on_the_process_default_provider_follow_upstream_tls() {
    init();
    let mut roots = rustls::RootCertStore::empty();
    roots.add(pki_ca_der()).unwrap();
    let cfg = Arc::new(
        rustls::ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    let dial = |addr: SocketAddr| {
        let cfg = cfg.clone();
        async move {
            let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
            tokio_rustls::TlsConnector::from(cfg)
                .connect("localhost".try_into().unwrap(), tcp)
                .await
                .map(|_| ())
        }
    };

    let (pq, pq_seen) = spawn_peer(Peer::PostQuantum).await;
    dial(pq).await.unwrap();
    wait_for_handshake(&pq_seen).await;
    assert_post_quantum(&pq_seen, "post-quantum peer on the default provider");

    let (classical, classical_seen) = spawn_peer(Peer::Classical).await;
    assert!(dial(classical).await.is_err());
    wait_for_handshake(&classical_seen).await;
    assert_refused(
        &classical_seen,
        "classical-only peer on the default provider",
    );

    let (tls12, tls12_seen) = spawn_peer(Peer::Tls12).await;
    assert!(dial(tls12).await.is_err());
    wait_for_handshake(&tls12_seen).await;
    assert_refused(&tls12_seen, "TLS 1.2-only peer on the default provider");
}

/// The control-plane REST clients (heartbeat, telemetry, shared store).
#[tokio::test]
async fn the_control_plane_client_follows_upstream_tls() {
    init();
    let client = upstream_tls::client_builder_with_mtls_override(
        &[&pki().ca_pem],
        &pki().client_cert_pem,
        &pki().client_key_pem,
        vec![b"http/1.1".to_vec()],
    )
    .unwrap()
    .no_proxy()
    .http1_only()
    .build()
    .unwrap();

    let (pq, pq_seen) = spawn_peer(Peer::PostQuantum).await;
    assert_eq!(get(&client, pq).await, Ok(200));
    assert_post_quantum(&pq_seen, "post-quantum control plane");

    let (classical, classical_seen) = spawn_peer(Peer::Classical).await;
    assert!(get(&client, classical).await.is_err());
    wait_for_handshake(&classical_seen).await;
    assert_refused(&classical_seen, "classical-only control plane");
}

/// The Realtime WebSocket dial and the `https://` proxy hop.
#[tokio::test]
async fn the_raw_rustls_dialer_follows_upstream_tls() {
    init();
    let connector = tokio_rustls::TlsConnector::from(upstream_tls::rustls_client_config());
    let dial = |addr: SocketAddr| {
        let connector = connector.clone();
        async move {
            let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
            connector
                .connect("localhost".try_into().unwrap(), tcp)
                .await
                .map(|_| ())
        }
    };

    let (pq, pq_seen) = spawn_peer(Peer::PostQuantum).await;
    dial(pq).await.unwrap();
    wait_for_handshake(&pq_seen).await;
    assert_post_quantum(&pq_seen, "post-quantum WebSocket upstream");

    let (classical, classical_seen) = spawn_peer(Peer::Classical).await;
    assert!(dial(classical).await.is_err());
    wait_for_handshake(&classical_seen).await;
    assert_refused(&classical_seen, "classical-only WebSocket upstream");
}

/// The AWS SDK (Bedrock and its credential providers), driven through an
/// STS call: the signed request and its body reach the endpoint and the
/// response is parsed, over the configured group only.
#[tokio::test]
async fn the_aws_sdk_client_follows_upstream_tls() {
    init();
    let sts = |addr: SocketAddr| {
        let config = aws_sdk_sts::Config::builder()
            .behavior_version(aws_sdk_sts::config::BehaviorVersion::latest())
            .region(aws_sdk_sts::config::Region::new("us-east-1"))
            .credentials_provider(aws_credential_types::Credentials::new(
                "AKIDTEST", "secret", None, None, "test",
            ))
            .endpoint_url(format!("https://localhost:{}", addr.port()))
            .http_client(upstream_tls::build_aws_http_client())
            .retry_config(aws_sdk_sts::config::retry::RetryConfig::disabled())
            .build();
        aws_sdk_sts::Client::from_conf(config)
    };

    let (pq, pq_seen) = spawn_peer(Peer::PostQuantum).await;
    let identity = sts(pq).get_caller_identity().send().await.unwrap();
    assert_eq!(
        identity.arn(),
        Some("arn:aws:iam::123456789012:user/policy-test")
    );
    assert_post_quantum(&pq_seen, "post-quantum AWS endpoint");
    let sent = requests()
        .lock()
        .unwrap()
        .iter()
        .find(|(a, _)| *a == pq)
        .map(|(_, r)| r.clone())
        .unwrap();
    assert!(
        sent.starts_with("POST / HTTP/1.1\r\n"),
        "request line: {sent}"
    );
    assert!(
        sent.to_ascii_lowercase()
            .contains("authorization: aws4-hmac-sha256 credential=akidtest/"),
        "the signed request must reach the endpoint: {sent}"
    );
    assert!(
        sent.ends_with("Action=GetCallerIdentity&Version=2011-06-15"),
        "the request body must reach the endpoint intact: {sent}"
    );

    let (classical, classical_seen) = spawn_peer(Peer::Classical).await;
    let err = sts(classical)
        .get_caller_identity()
        .send()
        .await
        .unwrap_err();
    assert!(
        format!("{err:?}").contains("DispatchFailure"),
        "the classical-only endpoint must fail at dispatch: {err:?}"
    );
    wait_for_handshake(&classical_seen).await;
    assert_refused(&classical_seen, "classical-only AWS endpoint");
}

const STS_IDENTITY: &str = r#"<GetCallerIdentityResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><GetCallerIdentityResult><Arn>arn:aws:iam::123456789012:user/policy-test</Arn><UserId>AIDTEST</UserId><Account>123456789012</Account></GetCallerIdentityResult><ResponseMetadata><RequestId>r-1</RequestId></ResponseMetadata></GetCallerIdentityResponse>"#;

type Requests = Mutex<Vec<(SocketAddr, String)>>;

fn requests() -> &'static Requests {
    static REQUESTS: OnceLock<Requests> = OnceLock::new();
    REQUESTS.get_or_init(Requests::default)
}

/// Headers read and, when a `content-length` is given, that many body bytes.
fn request_complete(request: &[u8]) -> bool {
    let text = String::from_utf8_lossy(request);
    let Some(end) = text.find("\r\n\r\n") else {
        return false;
    };
    let length = text[..end]
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.eq_ignore_ascii_case("content-length")
                .then(|| v.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    request.len() >= end + 4 + length
}

fn pki_ca_der() -> rustls::pki_types::CertificateDer<'static> {
    rustls_pemfile::certs(&mut pki().ca_pem.as_slice())
        .next()
        .unwrap()
        .unwrap()
}

/// A client that fails its handshake returns before the server task has
/// recorded the failure.
async fn wait_for_handshake(handshakes: &Handshakes) {
    for _ in 0..200 {
        if !handshakes.lock().unwrap().is_empty() {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    panic!("the peer saw no handshake");
}
