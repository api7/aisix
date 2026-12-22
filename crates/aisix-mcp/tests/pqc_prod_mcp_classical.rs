//! Production-entrypoint TLS 1.3 handshake integration test for `aisix-mcp`'s
//! `shared_http_client()` when `upstream.tls.post_quantum_key_exchange = false`
//! (`api7/aisix#1497`).
//!
//! Runs in its own integration-test binary so `upstream_http::init(...)`
//! installs a fresh process-wide `OnceLock` configuration with classical-only
//! key exchange and a custom CA before `RmcpBridge::connect` builds the
//! production `shared_http_client()`.

use std::net::{IpAddr, Ipv4Addr};
use std::sync::{Arc, Mutex};

use aisix_gateway::upstream_http::{init, UpstreamHttpConfig};
use aisix_gateway::TlsSettings;
use aisix_mcp::{McpUpstream, RmcpBridge};
use rustls::NamedGroup;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;

#[tokio::test]
async fn production_mcp_shared_http_client_negotiates_classical_x25519() {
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
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();

    // Generate a private CA + server leaf certificate for localhost.
    let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
    ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    let ca_kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let ca_cert = ca_params.self_signed(&ca_kp).unwrap();

    let mut leaf_params = rcgen::CertificateParams::new(vec!["localhost".to_string()]).unwrap();
    leaf_params
        .subject_alt_names
        .push(rcgen::SanType::IpAddress(IpAddr::V4(Ipv4Addr::LOCALHOST)));
    let leaf_kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let leaf_cert = leaf_params.signed_by(&leaf_kp, &ca_cert, &ca_kp).unwrap();

    // Install deployment-wide classical TLS with the test CA before MCP initializes
    // its process-wide `shared_http_client()`.
    init(UpstreamHttpConfig {
        tls: TlsSettings {
            extra_ca_pem: Some(Arc::new(ca_cert.pem().into_bytes())),
            client_identity: None,
            verify: true,
            post_quantum_key_exchange: false,
            policy: Default::default(),
        },
        ..Default::default()
    })
    .expect("upstream_http::init with classical TLS succeeds");

    // PQ-capable TLS 1.3 server (supports X25519MLKEM768 + classical ECDHE).
    // Advertises HTTP/1.1 ALPN so the raw TLS test server can reply with a
    // clean HTTP/1.1 status without implementing binary HTTP/2 framing, while
    // `shared_http_client()` still offers `["h2", "http/1.1"]`.
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut server_cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![rustls::pki_types::CertificateDer::from(
                leaf_cert.der().to_vec(),
            )],
            rustls::pki_types::PrivateKeyDer::Pkcs8(rustls::pki_types::PrivatePkcs8KeyDer::from(
                leaf_kp.serialize_der(),
            )),
        )
        .unwrap();
    server_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    let acceptor = TlsAcceptor::from(Arc::new(server_cfg));

    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let recorded_bg = recorded.clone();

    let server_task = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let mut tls = acceptor.accept(tcp).await.unwrap();
        if let Some(group) = tls.get_ref().1.negotiated_key_exchange_group() {
            recorded_bg.lock().unwrap().push(group.name());
        }
        let mut buf = [0u8; 2048];
        let _ = tls.read(&mut buf).await;
        let _ = tls
            .write_all(
                b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .await;
        let _ = tls.shutdown().await;
    });

    // Exercise the real production MCP connect path (`RmcpBridge::connect` ->
    // `shared_http_client()`). The server returns HTTP 401 after completing
    // the TLS handshake, proving the request crossed TLS and reached HTTP.
    let upstream = McpUpstream::new(format!("https://localhost:{}/mcp", addr.port()));
    let err = RmcpBridge::connect(&upstream)
        .await
        .err()
        .expect("401 response terminates MCP initialize");
    assert!(
        err.to_string().contains("HTTP 401"),
        "expected HTTP 401 after successful classical TLS handshake, got: {err}"
    );

    server_task.await.unwrap();
    assert_eq!(
        *recorded.lock().unwrap(),
        vec![NamedGroup::X25519],
        "production MCP shared_http_client() with post_quantum_key_exchange=false must negotiate classical X25519"
    );
}
