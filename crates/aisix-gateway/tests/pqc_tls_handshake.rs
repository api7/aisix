//! End-to-end TLS 1.3 key-exchange handshake integration tests for outbound
//! post-quantum key-exchange opt-out (`api7/aisix#1495`).
//!
//! Runs in its own integration-test binary so `aws_lc_rs::default_provider()`
//! is installed as the process-wide default `CryptoProvider` (matching
//! `aisix-server/src/main.rs`) without racing unit tests that install `ring`.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use aisix_core::config::OutboundTlsConfig;
use aisix_core::models::provider_key::{ProviderKeyTls, UpstreamConnection};
use aisix_gateway::upstream_tls::{
    build_provider_key_client_with_tls, build_rustls_client_config_for, TlsSettings,
};
use rustls::NamedGroup;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;

struct TestPki {
    ca_pem: String,
    server_cert_der: rustls::pki_types::CertificateDer<'static>,
    server_key_der: rustls::pki_types::PrivateKeyDer<'static>,
}

fn generate_test_pki() -> TestPki {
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

    let server_cert_der = rustls::pki_types::CertificateDer::from(leaf_cert.der().to_vec());
    let server_key_der = rustls::pki_types::PrivateKeyDer::Pkcs8(
        rustls::pki_types::PrivatePkcs8KeyDer::from(leaf_kp.serialize_der()),
    );

    TestPki {
        ca_pem: ca_cert.pem(),
        server_cert_der,
        server_key_der,
    }
}

/// Real TLS 1.3 server backed by `aws-lc-rs::default_provider()` (which
/// supports both `X25519MLKEM768` and classical ECDHE groups). Records the
/// negotiated `NamedGroup` of every accepted TLS handshake and serves an
/// HTTP/1.1 `200 OK` response.
async fn spawn_tls_recording_server(pki: &TestPki) -> (SocketAddr, Arc<Mutex<Vec<NamedGroup>>>) {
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
    let recorded_bg = recorded.clone();

    tokio::spawn(async move {
        while let Ok((tcp, _)) = listener.accept().await {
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

    (addr, recorded)
}

fn ensure_aws_lc_default_provider() {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
}

fn write_temp_ca(ca_pem: &str) -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ca.pem");
    std::fs::write(&path, ca_pem).unwrap();
    (dir, path.to_string_lossy().into_owned())
}

#[tokio::test]
async fn outbound_tls_handshake_respects_global_and_per_provider_key_pqc_settings() {
    ensure_aws_lc_default_provider();
    let pki = generate_test_pki();
    let (addr, recorded) = spawn_tls_recording_server(&pki).await;
    let url = format!("https://localhost:{}/ping", addr.port());
    let (_ca_dir, ca_path) = write_temp_ca(&pki.ca_pem);

    // 1. Default upstream.tls (post_quantum_key_exchange = true) + custom ca_file
    //    -> negotiates hybrid PQ X25519MLKEM768.
    {
        let settings = TlsSettings::load(
            "upstream.tls",
            &OutboundTlsConfig {
                ca_file: Some(ca_path.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let conn = UpstreamConnection {
            tls: None,
            resolve: Vec::new(),
        };
        let client = build_provider_key_client_with_tls(&conn, &settings).unwrap();
        let resp = client.get(&url).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        let groups = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(
            groups,
            vec![NamedGroup::X25519MLKEM768],
            "default upstream.tls must negotiate X25519MLKEM768"
        );
    }

    // 2. upstream.tls.post_quantum_key_exchange = false + custom ca_file
    //    -> negotiates classical X25519 (NOT X25519MLKEM768) and verifies custom CA.
    {
        let settings = TlsSettings::load(
            "upstream.tls",
            &OutboundTlsConfig {
                ca_file: Some(ca_path.clone()),
                post_quantum_key_exchange: false,
                ..Default::default()
            },
        )
        .unwrap();
        let conn = UpstreamConnection {
            tls: None,
            resolve: Vec::new(),
        };
        let client = build_provider_key_client_with_tls(&conn, &settings).unwrap();
        let resp = client.get(&url).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        let groups = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(
            groups,
            vec![NamedGroup::X25519],
            "upstream.tls.post_quantum_key_exchange=false must negotiate classical X25519"
        );
    }

    // 3. upstream.tls.post_quantum_key_exchange = true (no ca_file)
    //    + provider_key.tls = { ca_cert, post_quantum_key_exchange: false }
    //    -> negotiates classical X25519 AND trusts custom ca_cert.
    {
        let settings = TlsSettings::load("upstream.tls", &OutboundTlsConfig::default()).unwrap();
        let conn = UpstreamConnection {
            tls: Some(ProviderKeyTls {
                ca_cert: Some(pki.ca_pem.clone()),
                verify: true,
                post_quantum_key_exchange: Some(false),
            }),
            resolve: Vec::new(),
        };
        let client = build_provider_key_client_with_tls(&conn, &settings).unwrap();
        let resp = client.get(&url).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        let groups = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(
            groups,
            vec![NamedGroup::X25519],
            "provider_key.tls.post_quantum_key_exchange=false must force classical X25519"
        );
    }

    // 4. upstream.tls.post_quantum_key_exchange = false (no ca_file)
    //    + provider_key.tls = { ca_cert, post_quantum_key_exchange: true }
    //    -> re-enables X25519MLKEM768 AND trusts custom ca_cert.
    {
        let settings = TlsSettings::load(
            "upstream.tls",
            &OutboundTlsConfig {
                post_quantum_key_exchange: false,
                ..Default::default()
            },
        )
        .unwrap();
        let conn = UpstreamConnection {
            tls: Some(ProviderKeyTls {
                ca_cert: Some(pki.ca_pem.clone()),
                verify: true,
                post_quantum_key_exchange: Some(true),
            }),
            resolve: Vec::new(),
        };
        let client = build_provider_key_client_with_tls(&conn, &settings).unwrap();
        let resp = client.get(&url).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        let groups = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(
            groups,
            vec![NamedGroup::X25519MLKEM768],
            "provider_key.tls.post_quantum_key_exchange=true must re-enable X25519MLKEM768"
        );
    }

    // 5. upstream.tls.post_quantum_key_exchange = false (no ca_file)
    //    + provider_key.tls = { ca_cert, post_quantum_key_exchange: None }
    //    -> inherits classical-only X25519 AND trusts custom ca_cert.
    {
        let settings = TlsSettings::load(
            "upstream.tls",
            &OutboundTlsConfig {
                post_quantum_key_exchange: false,
                ..Default::default()
            },
        )
        .unwrap();
        let conn = UpstreamConnection {
            tls: Some(ProviderKeyTls {
                ca_cert: Some(pki.ca_pem.clone()),
                verify: true,
                post_quantum_key_exchange: None,
            }),
            resolve: Vec::new(),
        };
        let client = build_provider_key_client_with_tls(&conn, &settings).unwrap();
        let resp = client.get(&url).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        let groups = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(
            groups,
            vec![NamedGroup::X25519],
            "provider_key.tls with omitted post_quantum_key_exchange must inherit classical X25519"
        );
    }

    // 6. Raw rustls dialer config (`build_rustls_client_config_for`) honors
    //    both `true` (X25519MLKEM768) and `false` (X25519).
    for (pq, expected_group) in [
        (true, NamedGroup::X25519MLKEM768),
        (false, NamedGroup::X25519),
    ] {
        let settings = TlsSettings::load(
            "upstream.tls",
            &OutboundTlsConfig {
                ca_file: Some(ca_path.clone()),
                post_quantum_key_exchange: pq,
                ..Default::default()
            },
        )
        .unwrap();
        let cfg = build_rustls_client_config_for(
            &settings,
            None,
            true,
            pq,
            false,
            vec![b"http/1.1".to_vec()],
        )
        .unwrap();
        let connector = tokio_rustls::TlsConnector::from(Arc::new(cfg));
        let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
        let server_name = rustls::pki_types::ServerName::try_from("localhost").unwrap();
        let mut tls = connector.connect(server_name, tcp).await.unwrap();
        tls.write_all(b"GET /ping HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut resp = Vec::new();
        let _ = tls.read_to_end(&mut resp).await;
        assert!(String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 200 OK"));
        let groups = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(groups, vec![expected_group], "raw rustls pq={pq}");
    }
}
