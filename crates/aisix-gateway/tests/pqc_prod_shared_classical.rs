//! Production-entrypoint TLS 1.3 handshake integration test for
//! `upstream.tls.post_quantum_key_exchange = false` (`api7/aisix#1497`).
//!
//! Runs in its own integration-test binary so `upstream_http::init(...)`
//! installs a fresh process-wide `OnceLock` configuration with classical-only
//! key exchange, custom CA, and mTLS client identity.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use aisix_core::config::OutboundTlsConfig;
use aisix_gateway::upstream_http::{
    caller_chosen_peer_client_builder, client_builder, init, UpstreamHttpConfig,
};
use aisix_gateway::upstream_tls::TlsSettings;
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

    let mut leaf_params = rcgen::CertificateParams::new(vec!["localhost".to_string()]).unwrap();
    leaf_params
        .subject_alt_names
        .push(rcgen::SanType::IpAddress(std::net::IpAddr::V4(
            std::net::Ipv4Addr::LOCALHOST,
        )));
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

type HandshakeRecord = (Option<NamedGroup>, usize);

async fn spawn_mtls_recording_server(
    server_pki: &ServerPki,
    client_ca_der: Option<rustls::pki_types::CertificateDer<'static>>,
) -> (SocketAddr, Arc<Mutex<Vec<HandshakeRecord>>>) {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let builder = rustls::ServerConfig::builder_with_provider(provider.clone())
        .with_safe_default_protocol_versions()
        .unwrap();
    let mut server_cfg = if let Some(client_ca_der) = client_ca_der {
        let mut client_roots = rustls::RootCertStore::empty();
        client_roots.add(client_ca_der).unwrap();
        let verifier = rustls::server::WebPkiClientVerifier::builder_with_provider(
            Arc::new(client_roots),
            provider,
        )
        .allow_unauthenticated()
        .build()
        .unwrap();
        builder
            .with_client_cert_verifier(verifier)
            .with_single_cert(
                vec![server_pki.server_cert_der.clone()],
                server_pki.server_key_der.clone_key(),
            )
            .unwrap()
    } else {
        builder
            .with_no_client_auth()
            .with_single_cert(
                vec![server_pki.server_cert_der.clone()],
                server_pki.server_key_der.clone_key(),
            )
            .unwrap()
    };
    server_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    let acceptor = TlsAcceptor::from(Arc::new(server_cfg));

    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let recorded_bg = recorded.clone();

    tokio::spawn(async move {
        while let Ok((tcp, _)) = listener.accept().await {
            let acceptor = acceptor.clone();
            let recorded = recorded_bg.clone();
            tokio::spawn(async move {
                let Ok(mut tls) = acceptor.accept(tcp).await else {
                    return;
                };
                let conn = tls.get_ref().1;
                let group = conn.negotiated_key_exchange_group().map(|g| g.name());
                let peer_certs = conn.peer_certificates().map_or(0, |c| c.len());
                recorded.lock().unwrap().push((group, peer_certs));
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

    (addr, recorded)
}

#[tokio::test]
async fn production_client_builder_and_caller_chosen_builder_honor_classical_tls() {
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

    // Generate client CA + mTLS client identity.
    let mut client_ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
    client_ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    let client_ca_kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let client_ca_cert = client_ca_params.self_signed(&client_ca_kp).unwrap();

    let client_leaf_params = rcgen::CertificateParams::new(vec!["aisix-dp".to_string()]).unwrap();
    let client_leaf_kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let client_leaf_cert = client_leaf_params
        .signed_by(&client_leaf_kp, &client_ca_cert, &client_ca_kp)
        .unwrap();

    let dir = tempfile::tempdir().unwrap();
    let ca_path = dir.path().join("ca.pem");
    let client_cert_path = dir.path().join("client.crt");
    let client_key_path = dir.path().join("client.key");
    std::fs::write(&ca_path, &trusted_pki.ca_pem).unwrap();
    std::fs::write(&client_cert_path, client_leaf_cert.pem()).unwrap();
    std::fs::write(&client_key_path, client_leaf_kp.serialize_pem()).unwrap();

    let tls = TlsSettings::load(
        "upstream.tls",
        &OutboundTlsConfig {
            ca_file: Some(ca_path.to_string_lossy().into_owned()),
            client_cert_file: Some(client_cert_path.to_string_lossy().into_owned()),
            client_key_file: Some(client_key_path.to_string_lossy().into_owned()),
            verify: true,
            post_quantum_key_exchange: false,
        },
    )
    .unwrap();
    init(UpstreamHttpConfig {
        tls,
        ..Default::default()
    })
    .expect("upstream_http::init with classical TLS succeeds");

    let (trusted_addr, trusted_recorded) = spawn_mtls_recording_server(
        &trusted_pki,
        Some(rustls::pki_types::CertificateDer::from(
            client_ca_cert.der().to_vec(),
        )),
    )
    .await;
    let (untrusted_addr, _untrusted_recorded) =
        spawn_mtls_recording_server(&untrusted_pki, None).await;

    let trusted_url = format!("https://localhost:{}/ping", trusted_addr.port());
    let untrusted_url = format!("https://localhost:{}/ping", untrusted_addr.port());

    // 1. Production `client_builder()` -> negotiates X25519 AND presents mTLS client cert.
    let shared_client = client_builder().no_proxy().build().unwrap();
    let resp = shared_client.get(&trusted_url).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    let events = std::mem::take(&mut *trusted_recorded.lock().unwrap());
    assert_eq!(events.len(), 1);
    assert_eq!(
        events[0].0,
        Some(NamedGroup::X25519),
        "production client_builder() must negotiate classical X25519"
    );
    assert!(
        events[0].1 >= 1,
        "production client_builder() must present mTLS client cert, got {}",
        events[0].1
    );

    // 2. Production `caller_chosen_peer_client_builder()`:
    //    - against trusted server: negotiates X25519 AND presents 0 client certs.
    //    - against untrusted server: rejects certificate.
    let caller_client = caller_chosen_peer_client_builder()
        .no_proxy()
        .build()
        .unwrap();
    let resp = caller_client.get(&trusted_url).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    let events = std::mem::take(&mut *trusted_recorded.lock().unwrap());
    assert_eq!(
        events,
        vec![(Some(NamedGroup::X25519), 0)],
        "caller_chosen_peer_client_builder() must negotiate X25519 with 0 client certs"
    );

    assert!(
        caller_client.get(&untrusted_url).send().await.is_err(),
        "caller_chosen_peer_client_builder() must reject untrusted server"
    );
}
