//! Production-entrypoint TLS 1.3 handshake integration test for default
//! `upstream.tls.post_quantum_key_exchange = true`, plus Provider Key fallback
//! verification (`api7/aisix#1497`).
//!
//! Runs in its own integration-test binary so `upstream_http::init(...)`
//! installs a fresh process-wide `OnceLock` configuration with default PQC
//! enabled and a trusted test CA.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use aisix_core::config::OutboundTlsConfig;
use aisix_core::models::provider_key::{ProviderKeyTls, UpstreamConnection};
use aisix_gateway::upstream_http::{client_builder, init, UpstreamHttpConfig};
use aisix_gateway::upstream_tls::{client_for_provider_key, TlsSettings};
use rustls::NamedGroup;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;

struct ServerPki {
    ca_pem: String,
    server_cert_der: rustls::pki_types::CertificateDer<'static>,
    server_key_der: rustls::pki_types::PrivateKeyDer<'static>,
}

fn generate_server_pki() -> ServerPki {
    let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
    ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    let ca_kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let ca_cert = ca_params.self_signed(&ca_kp).unwrap();

    let mut leaf_params = rcgen::CertificateParams::new(vec![
        "localhost".to_string(),
        "pqc-fallback.invalid".to_string(),
    ])
    .unwrap();
    leaf_params
        .subject_alt_names
        .push(rcgen::SanType::IpAddress(IpAddr::V4(Ipv4Addr::LOCALHOST)));
    let leaf_kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let leaf_cert = leaf_params.signed_by(&leaf_kp, &ca_cert, &ca_kp).unwrap();

    ServerPki {
        ca_pem: ca_cert.pem(),
        server_cert_der: rustls::pki_types::CertificateDer::from(leaf_cert.der().to_vec()),
        server_key_der: rustls::pki_types::PrivateKeyDer::Pkcs8(
            rustls::pki_types::PrivatePkcs8KeyDer::from(leaf_kp.serialize_der()),
        ),
    }
}

async fn spawn_tls_recording_server(
    pki: &ServerPki,
) -> (SocketAddr, Arc<Mutex<Vec<NamedGroup>>>, Arc<AtomicUsize>) {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut server_cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![pki.server_cert_der.clone()],
            pki.server_key_der.clone_key(),
        )
        .unwrap();
    server_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    let acceptor = TlsAcceptor::from(Arc::new(server_cfg));

    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let tcp_accepts = Arc::new(AtomicUsize::new(0));
    let recorded_bg = recorded.clone();
    let tcp_accepts_bg = tcp_accepts.clone();

    tokio::spawn(async move {
        while let Ok((tcp, _)) = listener.accept().await {
            tcp_accepts_bg.fetch_add(1, Ordering::SeqCst);
            let acceptor = acceptor.clone();
            let recorded = recorded_bg.clone();
            tokio::spawn(async move {
                let Ok(mut tls) = acceptor.accept(tcp).await else {
                    return;
                };
                if let Some(group) = tls.get_ref().1.negotiated_key_exchange_group() {
                    recorded.lock().unwrap().push(group.name());
                }
                let mut buf = [0u8; 1024];
                let _ = tls.read(&mut buf).await;
                let _ = tls
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                    )
                    .await;
                let _ = tls.shutdown().await;
            });
        }
    });

    (addr, recorded, tcp_accepts)
}

#[tokio::test]
async fn production_default_client_negotiates_pqc_and_provider_key_fallback_preserves_classical_and_resolve(
) {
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

    let trusted_pki = generate_server_pki();
    let untrusted_pki = generate_server_pki();

    let dir = tempfile::tempdir().unwrap();
    let ca_path = dir.path().join("ca.pem");
    std::fs::write(&ca_path, &trusted_pki.ca_pem).unwrap();

    let tls = TlsSettings::load(
        "upstream.tls",
        &OutboundTlsConfig {
            ca_file: Some(ca_path.to_string_lossy().into_owned()),
            ..Default::default()
        },
    )
    .unwrap();
    init(UpstreamHttpConfig {
        tls,
        ..Default::default()
    })
    .expect("upstream_http::init with default PQC TLS succeeds");

    let (trusted_addr, trusted_recorded, _) = spawn_tls_recording_server(&trusted_pki).await;
    let (untrusted_addr, _, untrusted_tcp_accepts) =
        spawn_tls_recording_server(&untrusted_pki).await;

    // 1. Default production `client_builder()` negotiates X25519MLKEM768.
    let shared = client_builder().no_proxy().build().unwrap();
    let resp = shared
        .get(format!("https://localhost:{}/ping", trusted_addr.port()))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let groups = std::mem::take(&mut *trusted_recorded.lock().unwrap());
    assert_eq!(
        groups,
        vec![NamedGroup::X25519MLKEM768],
        "default production client_builder() must negotiate X25519MLKEM768"
    );

    // 2. Provider Key with malformed `ca_cert`, `verify: false`, and
    //    `post_quantum_key_exchange: false` (without `resolve_addresses`):
    //    - falls back to classical X25519 (does NOT drop PQC opt-out)
    //    - enforces verify=true (rejects untrusted server despite verify=false)
    let broken_no_resolve = UpstreamConnection {
        tls: Some(ProviderKeyTls {
            ca_cert: Some("not a cert".into()),
            verify: false,
            post_quantum_key_exchange: Some(false),
        }),
        resolve: Vec::new(),
    };
    let fallback_client = client_for_provider_key(&shared, Some(&broken_no_resolve));
    let resp = fallback_client
        .get(format!("https://localhost:{}/ping", trusted_addr.port()))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let groups = std::mem::take(&mut *trusted_recorded.lock().unwrap());
    assert_eq!(
        groups,
        vec![NamedGroup::X25519],
        "provider-key fallback must preserve post_quantum_key_exchange=false"
    );
    assert!(
        fallback_client
            .get(format!("https://localhost:{}/ping", untrusted_addr.port()))
            .send()
            .await
            .is_err(),
        "provider-key fallback must enforce verify=true even when provider_key.tls.verify=false"
    );

    // 3. Same broken Provider Key WITH `resolve_addresses`:
    //    - still honors `resolve_addresses` for `pqc-fallback.invalid`
    //    - still negotiates classical X25519
    //    - still enforces verify=true against untrusted server
    let broken_with_resolve = UpstreamConnection {
        tls: Some(ProviderKeyTls {
            ca_cert: Some("not a cert".into()),
            verify: false,
            post_quantum_key_exchange: Some(false),
        }),
        resolve: vec![(
            "pqc-fallback.invalid".to_string(),
            vec![IpAddr::V4(Ipv4Addr::LOCALHOST)],
        )],
    };
    let fallback_resolved_client = client_for_provider_key(&shared, Some(&broken_with_resolve));
    let resp = fallback_resolved_client
        .get(format!(
            "https://pqc-fallback.invalid:{}/ping",
            trusted_addr.port()
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let groups = std::mem::take(&mut *trusted_recorded.lock().unwrap());
    assert_eq!(
        groups,
        vec![NamedGroup::X25519],
        "provider-key fallback with resolve_addresses must preserve both resolve_addresses and X25519"
    );

    let before_accepts = untrusted_tcp_accepts.load(Ordering::SeqCst);
    assert!(
        fallback_resolved_client
            .get(format!(
                "https://pqc-fallback.invalid:{}/ping",
                untrusted_addr.port()
            ))
            .send()
            .await
            .is_err(),
        "provider-key fallback with resolve_addresses must still enforce verify=true"
    );
    assert!(
        untrusted_tcp_accepts.load(Ordering::SeqCst) > before_accepts,
        "provider-key fallback must route via resolve_addresses to the untrusted server before rejecting its cert"
    );
}
