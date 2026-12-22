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
    build_provider_key_client_with_tls, build_rustls_client_config_for,
    client_builder_with_mtls_override_for, ClientIdentityPem, TlsSettings,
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
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        // Ensure ambient proxy variables never intercept loopback test handshakes.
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
    });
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

/// Real TLS 1.3 handshake tests covering mTLS client-certificate presentation,
/// caller-chosen-peer isolation (must NOT send mTLS client identity),
/// `client_builder_with_mtls_override_for` (used by heartbeat/telemetry), and
/// `verify=true` vs `verify=false` under `post_quantum_key_exchange = false`.
#[tokio::test]
async fn outbound_classical_tls_honors_mtls_isolation_override_and_verify() {
    ensure_aws_lc_default_provider();
    let pki = generate_test_pki();

    // Generate a client CA + client certificate for mTLS tests.
    let mut client_ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
    client_ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    let client_ca_kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let client_ca_cert = client_ca_params.self_signed(&client_ca_kp).unwrap();

    let client_leaf_params = rcgen::CertificateParams::new(vec!["dp-client".to_string()]).unwrap();
    let client_leaf_kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let client_leaf_cert = client_leaf_params
        .signed_by(&client_leaf_kp, &client_ca_cert, &client_ca_kp)
        .unwrap();

    let client_cert_pem = client_leaf_cert.pem().into_bytes();
    let client_key_pem = client_leaf_kp.serialize_pem().into_bytes();

    // Server accepting optional client certs signed by `client_ca_cert`,
    // recording `(negotiated_group, peer_cert_count)` per connection.
    let mut client_roots = rustls::RootCertStore::empty();
    client_roots
        .add(rustls::pki_types::CertificateDer::from(
            client_ca_cert.der().to_vec(),
        ))
        .unwrap();
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let client_verifier = rustls::server::WebPkiClientVerifier::builder_with_provider(
        Arc::new(client_roots),
        provider.clone(),
    )
    .allow_unauthenticated()
    .build()
    .unwrap();
    let mut server_cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_client_cert_verifier(client_verifier)
        .with_single_cert(
            vec![pki.server_cert_der.clone()],
            pki.server_key_der.clone_key(),
        )
        .unwrap();
    server_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    let acceptor = TlsAcceptor::from(Arc::new(server_cfg));

    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    type HandshakeRecord = (Option<NamedGroup>, usize);
    let recorded: Arc<Mutex<Vec<HandshakeRecord>>> = Arc::new(Mutex::new(Vec::new()));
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

    let url = format!("https://localhost:{}/mtls", addr.port());
    let settings_with_mtls = TlsSettings {
        extra_ca_pem: Some(Arc::new(pki.ca_pem.as_bytes().to_vec())),
        client_identity: Some(Arc::new(ClientIdentityPem {
            key: client_key_pem.clone(),
            cert: client_cert_pem.clone(),
        })),
        verify: true,
        post_quantum_key_exchange: false,
        policy: Default::default(),
    };

    // 1. include_client_identity = true -> negotiates X25519 AND presents client cert.
    {
        let cfg = build_rustls_client_config_for(
            &settings_with_mtls,
            None,
            true,
            false,
            true,
            vec![b"http/1.1".to_vec()],
        )
        .unwrap();
        let client = reqwest::Client::builder()
            .no_proxy()
            .use_preconfigured_tls(cfg)
            .build()
            .unwrap();
        let resp = client.get(&url).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        let events = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, Some(NamedGroup::X25519));
        assert!(
            events[0].1 >= 1,
            "mTLS upstream must receive client cert, got {}",
            events[0].1
        );
    }

    // 2. include_client_identity = false (caller-chosen peer path) -> negotiates
    //    X25519 AND sends ZERO client certificates.
    {
        let cfg = build_rustls_client_config_for(
            &settings_with_mtls,
            None,
            true,
            false,
            false,
            vec![b"http/1.1".to_vec()],
        )
        .unwrap();
        let client = reqwest::Client::builder()
            .no_proxy()
            .use_preconfigured_tls(cfg)
            .build()
            .unwrap();
        let resp = client.get(&url).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        let events = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(events, vec![(Some(NamedGroup::X25519), 0)]);
    }

    // 3. client_builder_with_mtls_override_for (heartbeat / telemetry path) under
    //    post_quantum_key_exchange = false -> negotiates X25519, trusts ca_pems,
    //    and presents the mTLS client certificate.
    {
        let global_classical = TlsSettings {
            extra_ca_pem: None,
            client_identity: None,
            verify: true,
            post_quantum_key_exchange: false,
            policy: Default::default(),
        };
        let client = client_builder_with_mtls_override_for(
            &global_classical,
            &[pki.ca_pem.as_bytes()],
            &client_cert_pem,
            &client_key_pem,
            vec![b"http/1.1".to_vec()],
        )
        .unwrap()
        .no_proxy()
        .http1_only()
        .build()
        .unwrap();
        let resp = client.get(&url).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        let events = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, Some(NamedGroup::X25519));
        assert!(
            events[0].1 >= 1,
            "client_builder_with_mtls_override_for must present client cert, got {}",
            events[0].1
        );

        // Under post_quantum_key_exchange = true, it negotiates X25519MLKEM768 and presents client cert.
        let global_pqc = TlsSettings {
            extra_ca_pem: None,
            client_identity: None,
            verify: true,
            post_quantum_key_exchange: true,
            policy: Default::default(),
        };
        let pqc_client = client_builder_with_mtls_override_for(
            &global_pqc,
            &[pki.ca_pem.as_bytes()],
            &client_cert_pem,
            &client_key_pem,
            vec![b"http/1.1".to_vec()],
        )
        .unwrap()
        .no_proxy()
        .http1_only()
        .build()
        .unwrap();
        let resp = pqc_client.get(&url).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        let events = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, Some(NamedGroup::X25519MLKEM768));
        assert!(
            events[0].1 >= 1,
            "client_builder_with_mtls_override_for (PQC) must present client cert, got {}",
            events[0].1
        );

        // Empty or malformed ca_pems entries must fail closed on BOTH PQC=false and PQC=true.
        for pq in [false, true] {
            let s = TlsSettings {
                extra_ca_pem: None,
                client_identity: None,
                verify: true,
                post_quantum_key_exchange: pq,
                policy: Default::default(),
            };
            assert!(
                client_builder_with_mtls_override_for(
                    &s,
                    &[b""],
                    &client_cert_pem,
                    &client_key_pem,
                    vec![b"http/1.1".to_vec()],
                )
                .is_err(),
                "empty ca_pems entry must be rejected when post_quantum_key_exchange={pq}"
            );
            assert!(
                client_builder_with_mtls_override_for(
                    &s,
                    &[pki.ca_pem.as_bytes(), b"not a pem"],
                    &client_cert_pem,
                    &client_key_pem,
                    vec![b"http/1.1".to_vec()],
                )
                .is_err(),
                "malformed second ca_pems entry must be rejected when post_quantum_key_exchange={pq}"
            );
            assert!(
                client_builder_with_mtls_override_for(
                    &s,
                    &[
                        pki.ca_pem.as_bytes(),
                        b"-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n",
                    ],
                    &client_cert_pem,
                    &client_key_pem,
                    vec![b"http/1.1".to_vec()],
                )
                .is_err(),
                "unusable DER second ca_pems entry must be rejected when post_quantum_key_exchange={pq}"
            );
        }

        // Regression test: managed DP->CP clients (heartbeat / telemetry) MUST
        // always verify the server certificate even when `settings.verify = false`,
        // under BOTH `post_quantum_key_exchange = false` and `true`.
        for pq in [false, true] {
            let verify_false_settings = TlsSettings {
                extra_ca_pem: None,
                client_identity: None,
                verify: false,
                post_quantum_key_exchange: pq,
                policy: Default::default(),
            };
            let client = client_builder_with_mtls_override_for(
                &verify_false_settings,
                &[],
                &client_cert_pem,
                &client_key_pem,
                vec![b"http/1.1".to_vec()],
            )
            .unwrap()
            .no_proxy()
            .http1_only()
            .build()
            .unwrap();
            assert!(
                client.get(&url).send().await.is_err(),
                "client_builder_with_mtls_override_for must always verify server cert even when settings.verify=false (pq={pq})"
            );
            let _ = std::mem::take(&mut *recorded.lock().unwrap());
        }
    }

    // 4. Untrusted server under post_quantum_key_exchange = false:
    //    verify = true rejects it; verify = false accepts it with X25519.
    {
        let no_ca_verify_true = TlsSettings {
            extra_ca_pem: None,
            client_identity: None,
            verify: true,
            post_quantum_key_exchange: false,
            policy: Default::default(),
        };
        let reject_cfg = build_rustls_client_config_for(
            &no_ca_verify_true,
            None,
            true,
            false,
            false,
            vec![b"http/1.1".to_vec()],
        )
        .unwrap();
        let reject_client = reqwest::Client::builder()
            .no_proxy()
            .use_preconfigured_tls(reject_cfg)
            .build()
            .unwrap();
        assert!(
            reject_client.get(&url).send().await.is_err(),
            "verify=true must reject untrusted server under post_quantum_key_exchange=false"
        );
        let _ = std::mem::take(&mut *recorded.lock().unwrap());

        let no_ca_verify_false = TlsSettings {
            extra_ca_pem: None,
            client_identity: None,
            verify: false,
            post_quantum_key_exchange: false,
            policy: Default::default(),
        };
        let accept_cfg = build_rustls_client_config_for(
            &no_ca_verify_false,
            None,
            false,
            false,
            false,
            vec![b"http/1.1".to_vec()],
        )
        .unwrap();
        let accept_client = reqwest::Client::builder()
            .no_proxy()
            .use_preconfigured_tls(accept_cfg)
            .build()
            .unwrap();
        let resp = accept_client.get(&url).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        let events = std::mem::take(&mut *recorded.lock().unwrap());
        assert_eq!(events, vec![(Some(NamedGroup::X25519), 0)]);
    }
}
