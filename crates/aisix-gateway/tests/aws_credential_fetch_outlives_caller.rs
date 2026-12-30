//! Fetching credentials can take longer than the request that needs them may
//! wait. The fetch completes anyway, so a later request finds it done.
//!
//! In its own test binary: the STS endpoint comes from the environment.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use aisix_gateway::aws_auth::{self, AssumeRole, AwsAuth, AwsAuthMode, AwsAuthSpec};
use aws_credential_types::provider::ProvideCredentials as _;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

const ASSUMED: &str = r#"<AssumeRoleResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><AssumeRoleResult><Credentials><AccessKeyId>ASIAASSUMED</AccessKeyId><SecretAccessKey>s</SecretAccessKey><SessionToken>t</SessionToken><Expiration>2099-01-01T00:00:00Z</Expiration></Credentials></AssumeRoleResult></AssumeRoleResponse>"#;

/// Whether `request` has its headers and all of its body.
fn is_whole(request: &str) -> bool {
    let Some((head, body)) = request.split_once("\r\n\r\n") else {
        return false;
    };
    let length = head.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("content-length")
            .then(|| value.trim().parse::<usize>().ok())?
    });
    body.len() >= length.unwrap_or(0)
}

/// An STS that takes 400 ms over every answer; counts the AssumeRole calls.
async fn slow_sts() -> (String, Arc<AtomicUsize>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let assumed = Arc::new(AtomicUsize::new(0));
    let counter = assumed.clone();
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let counter = counter.clone();
            tokio::spawn(async move {
                let mut raw = Vec::new();
                let request = loop {
                    let mut buf = [0u8; 4096];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    raw.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&raw).into_owned();
                    if n == 0 || is_whole(&text) {
                        break text;
                    }
                };
                let (status, body) = if request.contains("Action=AssumeRole&") {
                    counter.fetch_add(1, Ordering::SeqCst);
                    ("200 OK", ASSUMED)
                } else {
                    ("403 Forbidden", "")
                };
                tokio::time::sleep(Duration::from_millis(400)).await;
                let _ = sock
                    .write_all(
                        format!(
                            "HTTP/1.1 {status}\r\ncontent-type: text/xml\r\n\
                             content-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                        .as_bytes(),
                    )
                    .await;
            });
        }
    });
    (url, assumed)
}

#[tokio::test]
async fn a_caller_that_gives_up_leaves_the_fetch_running() {
    let (sts, assumed) = slow_sts().await;
    std::env::set_var("AWS_ENDPOINT_URL_STS", sts);
    std::env::set_var("AWS_EC2_METADATA_DISABLED", "true");
    std::env::set_var("AWS_CONFIG_FILE", "/nonexistent/aisix-test-aws-config");
    let AwsAuth::SigV4(provider) = aws_auth::resolve(&AwsAuthSpec {
        mode: AwsAuthMode::AccessKey {
            access_key_id: "AKIDBASE".into(),
            secret_access_key: "secret".into(),
            session_token: None,
        },
        assume_role: Some(AssumeRole {
            role_arn: "arn:aws:iam::123456789012:role/screening".into(),
            external_id: None,
            role_session_name: None,
        }),
        region: "us-east-1".into(),
    }) else {
        panic!("an access key signs");
    };

    // Every caller waits less than one STS answer takes.
    let mut waited = 0;
    let credentials = loop {
        let budget = Duration::from_millis(200);
        match tokio::time::timeout(budget, provider.provide_credentials()).await {
            Ok(credentials) => break credentials.unwrap(),
            Err(_) => waited += 1,
        }
        assert!(waited < 50, "no caller ever got credentials");
    };
    assert!(waited > 0, "the first caller must time out");
    assert_eq!(credentials.access_key_id(), "ASIAASSUMED");
    assert_eq!(assumed.load(Ordering::SeqCst), 1);
}
