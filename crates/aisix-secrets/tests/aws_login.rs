//! How a store of type `aws` signs in with the gateway's own AWS
//! environment. In a test binary of its own, with one test: it sets the
//! environment.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use aisix_core::models::{ProviderKey, SecretStore};
use aisix_core::resource::ResourceEntry;
use aisix_core::snapshot::ResourceTable;
use aisix_core::{AisixSnapshot, SnapshotHandle};
use aisix_secrets::{SecretObserver, SecretResolver};
use serde_json::json;
use wiremock::matchers::{body_string_contains, header_regex, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

struct Silent;

impl SecretObserver for Silent {
    fn fetched(&self, _: &str, _: &'static str) {}
    fn failing(&self, _: &str, _: usize) {}
}

/// What `$secret://aws/openai` gives now, read every second.
struct Gateway(Arc<SecretResolver>);

impl Gateway {
    fn new(endpoint: &str, auth: serde_json::Value) -> Self {
        let store: SecretStore = serde_json::from_value(json!({
            "name": "aws", "type": "aws", "refresh_interval_seconds": 1,
            "aws": {"region": "us-west-2", "endpoint_url": endpoint, "auth": auth},
        }))
        .unwrap();
        let key: ProviderKey =
            serde_json::from_value(json!({"display_name": "k", "api_key": "$secret://aws/openai"}))
                .unwrap();
        let mut snapshot = AisixSnapshot::default();
        let stores = ResourceTable::new();
        stores.insert(ResourceEntry::new("s", store, 1));
        snapshot.secret_stores = Arc::new(stores);
        let keys = ResourceTable::new();
        keys.insert(ResourceEntry::new("k", key, 1));
        snapshot.provider_keys = Arc::new(keys);
        let source = SnapshotHandle::new(snapshot);
        let resolver = Arc::new(SecretResolver::new(source, None, Box::new(Silent)));
        tokio::spawn(Arc::clone(&resolver).run());
        resolver.source_changed();
        Self(resolver)
    }

    fn value(&self) -> String {
        let row = self.0.handle().load().provider_keys.get_by_id("k").unwrap();
        row.value.api_key.clone()
    }

    fn failing(&self) -> Option<&'static str> {
        Some(self.0.status().failing.first()?.class.as_str())
    }

    async fn until(&self, what: &str, holds: impl Fn(&Self) -> bool) {
        for _ in 0..200 {
            if holds(self) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("{what}: {} {:?}", self.value(), self.0.status());
    }
}

const ROLE: &str = "arn:aws:iam::1:role/reader";

fn expiry(seconds: i64) -> String {
    (chrono::Utc::now() + chrono::Duration::seconds(seconds))
        .to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

/// A role's credentials for six seconds, so renewed after four. `key` tells
/// which.
fn assumed(key: usize) -> String {
    format!(
        "<AssumeRoleResponse><AssumeRoleResult><Credentials>\
         <AccessKeyId>ROLE{key}</AccessKeyId><SecretAccessKey>s</SecretAccessKey>\
         <SessionToken>t</SessionToken><Expiration>{}</Expiration>\
         </Credentials></AssumeRoleResult></AssumeRoleResponse>",
        expiry(6)
    )
}

/// With a subscriber, as the gateway has: signing in must not raise
/// what the whole process logs.
#[tokio::test]
async fn the_environments_identity_assumes_the_role_and_renews_it() {
    use tracing::level_filters::LevelFilter;
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::ERROR)
        .init();
    let (sts, manager, container) = tokio::join!(
        MockServer::builder().start(),
        MockServer::builder().start(),
        MockServer::builder().start(),
    );
    for name in [
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_PROFILE",
        "AWS_ROLE_ARN",
    ] {
        std::env::remove_var(name);
    }
    for (name, value) in [
        ("AWS_CONFIG_FILE", "/dev/null"),
        ("AWS_SHARED_CREDENTIALS_FILE", "/dev/null"),
        ("AWS_ENDPOINT_URL_STS", &sts.uri()),
        ("AWS_CONTAINER_CREDENTIALS_FULL_URI", &container.uri()),
        ("NO_PROXY", "127.0.0.1"),
    ] {
        std::env::set_var(name, value);
    }
    Mock::given(path("/"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "AccessKeyId": "CONTAINER", "SecretAccessKey": "s", "Token": "t",
            "Expiration": expiry(3600),
        })))
        .mount(&container)
        .await;
    Mock::given(body_string_contains("Action=GetCallerIdentity"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "<GetCallerIdentityResponse><GetCallerIdentityResult>\
             <Arn>arn:aws:sts::1:assumed-role/task/x</Arn>\
             </GetCallerIdentityResult></GetCallerIdentityResponse>",
        ))
        .mount(&sts)
        .await;
    let logins = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&logins);
    Mock::given(body_string_contains("Action=AssumeRole"))
        .and(body_string_contains("ExternalId=ext-1"))
        .and(header_regex("authorization", "Credential=CONTAINER/"))
        .respond_with(
            move |_: &Request| match counted.fetch_add(1, Ordering::SeqCst) + 1 {
                number @ 1..=2 => ResponseTemplate::new(200).set_body_string(assumed(number)),
                _ => ResponseTemplate::new(403).set_body_string(
                    "<ErrorResponse><Error><Code>AccessDenied</Code>\
                     <Message>canary</Message></Error></ErrorResponse>",
                ),
            },
        )
        .mount(&sts)
        .await;
    for key in ["ROLE1", "ROLE2", "CONTAINER"] {
        Mock::given(header_regex(
            "authorization",
            &format!("Credential={key}/[0-9]+/us-west-2/secretsmanager/"),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "SecretString": key })))
        .mount(&manager)
        .await;
    }

    let own = Gateway::new(&manager.uri(), json!({"type": "default_chain"}));
    own.until("read as the environment's identity", |g| {
        g.value() == "CONTAINER"
    })
    .await;

    let auth = json!({"type": "default_chain", "role_arn": ROLE, "external_id": "ext-1"});
    let gateway = Gateway::new(&manager.uri(), auth);
    gateway
        .until("read as the role", |g| g.value() == "ROLE1")
        .await;
    gateway.until("renewed", |g| g.value() == "ROLE2").await;
    assert_eq!(logins.load(Ordering::SeqCst), 2);
    assert_eq!(LevelFilter::current(), LevelFilter::ERROR);
    // The role is refused from now on; its credentials last a little longer.
    gateway
        .until("a refused renewal", |_| logins.load(Ordering::SeqCst) > 2)
        .await;
    assert_eq!(gateway.failing(), None);
    gateway
        .until("the last credentials ran out", |g| {
            g.failing() == Some("auth_failed")
        })
        .await;
    assert_eq!(gateway.value(), "ROLE2");
    let shown = format!("{:?}", gateway.0.status());
    assert!(!shown.contains("canary"), "{shown}");

    // An STS that has had enough for now has not refused the role.
    Mock::given(body_string_contains("ExternalId=ext-2"))
        .respond_with(ResponseTemplate::new(429))
        .mount(&sts)
        .await;
    let auth = json!({"type": "default_chain", "role_arn": ROLE, "external_id": "ext-2"});
    let gateway = Gateway::new(&manager.uri(), auth);
    gateway
        .until("a throttled login", |g| g.failing().is_some())
        .await;
    assert_eq!(gateway.failing(), Some("unreachable"));

    // A container's endpoint that refuses, one that is set up wrong, and no
    // identity at all: only the last may still arrive, so start-up waits.
    let refusing = MockServer::builder().start().await;
    Mock::given(path("/"))
        .respond_with(ResponseTemplate::new(403))
        .mount(&refusing)
        .await;
    std::env::set_var("AWS_EC2_METADATA_DISABLED", "true");
    for (value, expected, waits) in [
        (Some(refusing.uri()), "auth_failed", false),
        (
            Some("http://192.0.2.1/".to_owned()),
            "not_configured",
            false,
        ),
        (None, "auth_failed", true),
    ] {
        let name = "AWS_CONTAINER_CREDENTIALS_FULL_URI";
        match value {
            Some(value) => std::env::set_var(name, value),
            None => std::env::remove_var(name),
        }
        let gateway = Gateway::new(&manager.uri(), json!({"type": "default_chain"}));
        gateway.until(expected, |g| g.failing().is_some()).await;
        assert_eq!(gateway.failing(), Some(expected));
        assert_eq!(gateway.0.has_started(), !waits, "{expected}");
    }

    // A pod with a role of its own, whose token is good and then is not.
    let token = tempfile::NamedTempFile::new().unwrap();
    std::env::set_var("AWS_ROLE_ARN", ROLE);
    std::env::set_var("AWS_WEB_IDENTITY_TOKEN_FILE", token.path());
    std::fs::write(token.path(), "good").unwrap();
    Mock::given(body_string_contains("Action=AssumeRoleWithWebIdentity"))
        .respond_with(|request: &Request| {
            if String::from_utf8_lossy(&request.body).contains("WebIdentityToken=good") {
                let body = assumed(1).replace("AssumeRole", "AssumeRoleWithWebIdentity");
                return ResponseTemplate::new(200).set_body_string(body);
            }
            ResponseTemplate::new(400).set_body_string(
                "<ErrorResponse><Error><Code>InvalidIdentityToken</Code>\
                 <Message>canary</Message></Error></ErrorResponse>",
            )
        })
        .with_priority(1)
        .mount(&sts)
        .await;
    let pod = Gateway::new(&manager.uri(), json!({"type": "default_chain"}));
    pod.until("read as the pod's role", |g| g.value() == "ROLE1")
        .await;
    std::fs::write(token.path(), "bad").unwrap();
    pod.until("the pod's role is refused", |g| {
        g.failing() == Some("auth_failed")
    })
    .await;
}
