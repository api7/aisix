//! Requests to one AWS host do not share a connection: the client speaks
//! HTTP/1.1 even to an endpoint that prefers HTTP/2, so a response nobody is
//! reading holds up no other request.
//!
//! One binary, one process: the outbound settings are installed once.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use aisix_gateway::upstream_http::{self, UpstreamHttpConfig};
use aisix_gateway::upstream_tls::{self, TlsSettings};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const IDENTITY: &str = r#"<GetCallerIdentityResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><GetCallerIdentityResult><Arn>arn:aws:iam::123456789012:user/x</Arn><UserId>AIDX</UserId><Account>123456789012</Account></GetCallerIdentityResult><ResponseMetadata><RequestId>r-1</RequestId></ResponseMetadata></GetCallerIdentityResponse>"#;

#[tokio::test]
async fn a_request_does_not_wait_for_another_ones_response() {
    let ca_key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let mut ca = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
    ca.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    let ca = ca.self_signed(&ca_key).unwrap();
    let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let leaf = rcgen::CertificateParams::new(vec!["localhost".to_string()])
        .unwrap()
        .signed_by(&key, &ca, &ca_key)
        .unwrap();

    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    upstream_http::init(UpstreamHttpConfig {
        tls: TlsSettings {
            extra_ca_pem: Some(Arc::new(ca.pem().into_bytes())),
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap();

    let mut tls = rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(
            vec![leaf.der().clone()],
            rustls::pki_types::PrivateKeyDer::Pkcs8(key.serialize_der().into()),
        )
        .unwrap();
    tls.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(tls));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let protocols = Arc::new(Mutex::new(Vec::new()));
    let seen = protocols.clone();
    // The first connection never gets its answer.
    tokio::spawn(async move {
        for first in std::iter::once(true).chain(std::iter::repeat(false)) {
            let (tcp, _) = listener.accept().await.unwrap();
            let (acceptor, seen) = (acceptor.clone(), seen.clone());
            tokio::spawn(async move {
                let mut tls = acceptor.accept(tcp).await.unwrap();
                let protocol = tls.get_ref().1.alpn_protocol().map(<[u8]>::to_vec);
                seen.lock().unwrap().push(protocol);
                let mut buf = vec![0; 16 * 1024];
                let _ = tls.read(&mut buf).await;
                if first {
                    std::future::pending::<()>().await;
                }
                let head = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/xml\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    IDENTITY.len()
                );
                let _ = tls.write_all((head + IDENTITY).as_bytes()).await;
                let _ = tls.shutdown().await;
            });
        }
    });

    let sts = aws_sdk_sts::Client::from_conf(
        aws_sdk_sts::Config::builder()
            .behavior_version(aws_sdk_sts::config::BehaviorVersion::latest())
            .region(aws_sdk_sts::config::Region::new("us-east-1"))
            .credentials_provider(aws_credential_types::Credentials::new(
                "AKIDTEST", "secret", None, None, "test",
            ))
            .endpoint_url(format!("https://localhost:{port}"))
            .http_client(upstream_tls::build_aws_http_client())
            .retry_config(aws_sdk_sts::config::retry::RetryConfig::disabled())
            .build(),
    );
    let unanswered = tokio::spawn(sts.clone().get_caller_identity().send());
    while protocols.lock().unwrap().is_empty() {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let answered = tokio::time::timeout(Duration::from_secs(10), sts.get_caller_identity().send())
        .await
        .expect("the second request has a connection of its own");
    assert_eq!(
        answered.unwrap().arn(),
        Some("arn:aws:iam::123456789012:user/x")
    );
    assert!(!unanswered.is_finished());
    assert_eq!(
        *protocols.lock().unwrap(),
        vec![Some(b"http/1.1".to_vec()); 2]
    );
}
