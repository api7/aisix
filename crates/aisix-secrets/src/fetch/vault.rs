//! HashiCorp Vault: the KV secrets engine, versions 1 and 2.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use aisix_core::models::{SecretErrorClass, VaultAuth, VaultStoreConfig};
use async_trait::async_trait;
use reqwest::{Method, StatusCode};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokio::time::Instant;
use url::Url;

use super::{backoff, read_body, SecretError, SecretFetcher, SecretValue};

const SERVICE_ACCOUNT_TOKEN: &str = "/var/run/secrets/kubernetes.io/serviceaccount/token";

/// How often the renewal task looks at the login token.
const RENEWAL_TICK: Duration = Duration::from_secs(5);

/// Bound on a login or its renewal.
const LOGIN_TIMEOUT: Duration = Duration::from_secs(5);

/// A plain refusal is answered with a new login, since policies are bound to
/// a token when it is issued. One that changes nothing is not repeated for
/// this long, doubling up to [`MAX_RELOGIN_DELAY`]: each costs a lease and
/// perhaps a use of the SecretID, and a secret that stays forbidden is asked
/// for again every minute.
const RELOGIN_DELAY: Duration = Duration::from_secs(60);
const MAX_RELOGIN_DELAY: Duration = Duration::from_secs(3600);

pub(super) struct VaultFetcher {
    http: reqwest::Client,
    config: VaultStoreConfig,
    address: Url,
    service_account_token: PathBuf,
    login: tokio::sync::Mutex<Login>,
    /// By secret: the logins its refusals have cost since it could last be
    /// read, and when the next one may be.
    relogins: Mutex<HashMap<String, (u32, Instant)>>,
}

/// The gateway's own login, one at a time per store.
#[derive(Default)]
struct Login {
    token: Option<Token>,
    failures: u32,
    /// Why the last login failed, until it may be tried again.
    failed: Option<SecretError>,
}

struct Token {
    value: String,
    /// `None` when it does not expire, or nothing says when.
    expires_at: Option<Instant>,
    renew_at: Option<Instant>,
}

/// The fields read of any Vault answer.
#[derive(Default, Deserialize)]
struct Answer {
    #[serde(default)]
    data: Option<Map<String, Value>>,
    #[serde(default)]
    auth: Option<AuthAnswer>,
    #[serde(default)]
    errors: Vec<String>,
}

#[derive(Deserialize)]
struct AuthAnswer {
    client_token: String,
    #[serde(default)]
    lease_duration: u64,
    #[serde(default)]
    renewable: bool,
}

impl Token {
    fn new(value: String, lease_seconds: u64, renewable: bool) -> Self {
        let lease = (lease_seconds > 0).then(|| Duration::from_secs(lease_seconds));
        let now = Instant::now();
        Self {
            value,
            expires_at: lease.map(|lease| now + lease),
            renew_at: lease.filter(|_| renewable).map(|lease| now + lease * 2 / 3),
        }
    }

    fn is_live(&self) -> bool {
        self.expires_at.is_none_or(|at| Instant::now() < at)
    }
}

fn error(class: SecretErrorClass, message: impl Into<String>) -> SecretError {
    SecretError::new(class, message)
}

/// An answer that is neither the secret nor about the caller's rights.
fn unexpected(status: StatusCode) -> SecretError {
    let class = match status {
        StatusCode::TOO_MANY_REQUESTS => SecretErrorClass::Throttled,
        // Sealed, standby, or a proxy in front with nothing behind it.
        _ if status.is_server_error() => SecretErrorClass::Unreachable,
        _ => SecretErrorClass::NotConfigured,
    };
    error(class, format!("Vault answered HTTP {}", status.as_u16()))
}

impl VaultFetcher {
    pub(super) fn connect(
        config: &VaultStoreConfig,
    ) -> Result<Arc<dyn SecretFetcher>, SecretError> {
        Self::with_service_account_token(config, SERVICE_ACCOUNT_TOKEN.into())
            .map(|fetcher| fetcher as Arc<dyn SecretFetcher>)
    }

    fn with_service_account_token(
        config: &VaultStoreConfig,
        service_account_token: PathBuf,
    ) -> Result<Arc<Self>, SecretError> {
        let address = Url::parse(config.address.trim())
            .ok()
            .filter(|url| matches!(url.scheme(), "http" | "https"))
            .ok_or_else(|| {
                error(
                    SecretErrorClass::NotConfigured,
                    "`vault.address` is not an HTTP(S) URL",
                )
            })?;
        // The login token goes in a header of Vault's own, which would
        // follow a redirect to any host.
        let http = aisix_gateway::upstream_tls::client_builder_with_ca(config.ca_cert.as_deref())
            .and_then(|builder| {
                builder
                    .redirect(reqwest::redirect::Policy::none())
                    .build()
                    .map_err(|e| e.to_string())
            })
            .map_err(|_| {
                error(
                    SecretErrorClass::NotConfigured,
                    "`vault.ca_cert` holds no usable certificate",
                )
            })?;
        let fetcher = Arc::new(Self {
            http,
            config: config.clone(),
            address,
            service_account_token,
            login: Default::default(),
            relogins: Default::default(),
        });
        tokio::spawn(keep_renewed(Arc::downgrade(&fetcher)));
        Ok(fetcher)
    }

    /// `path` segments below the server's `/v1/`, each percent-encoded.
    fn url<'a>(&self, path: impl IntoIterator<Item = &'a str>) -> Url {
        let mut url = self.address.clone();
        url.set_query(None);
        url.set_fragment(None);
        url.path_segments_mut()
            .expect("an HTTP URL has a path")
            .pop_if_empty()
            .push("v1")
            .extend(path);
        url
    }

    async fn call(
        &self,
        method: Method,
        url: Url,
        namespace: Option<&str>,
        token: Option<&str>,
        body: Option<Value>,
    ) -> Result<(StatusCode, Answer), SecretError> {
        let mut request = self
            .http
            .request(method, url)
            .header("X-Vault-Request", "true");
        if let Some(namespace) = namespace {
            request = request.header("X-Vault-Namespace", namespace);
        }
        if let Some(token) = token {
            request = request.header("X-Vault-Token", token);
        }
        if let Some(body) = body {
            request = request.json(&body);
        }
        let response = request.send().await.map_err(SecretError::no_response)?;
        let status = response.status();
        let body = read_body(response).await?;
        match serde_json::from_slice(&body) {
            Ok(answer) => Ok((status, answer)),
            // A proxy's error page, or an empty body.
            Err(_) if !status.is_success() => Ok((status, Answer::default())),
            Err(_) => Err(error(
                SecretErrorClass::NotConfigured,
                "the answer is not one of Vault's; check `vault.address`",
            )),
        }
    }

    fn login_namespace(&self) -> Option<&str> {
        let own = match &self.config.auth {
            VaultAuth::Token { namespace, .. }
            | VaultAuth::Approle { namespace, .. }
            | VaultAuth::Kubernetes { namespace, .. } => namespace,
        };
        own.as_deref().or(self.config.namespace.as_deref())
    }

    /// Whether the refusal to read `name` is worth another login by now.
    fn may_log_in_again(&self, name: &str) -> bool {
        let mut relogins = self.relogins.lock().expect("Vault relogins");
        let now = Instant::now();
        let (made, next) = relogins.entry(name.to_owned()).or_insert((0, now));
        if now < *next {
            return false;
        }
        let delay = RELOGIN_DELAY * 2u32.pow((*made).min(6));
        (*made, *next) = (*made + 1, now + delay.min(MAX_RELOGIN_DELAY));
        true
    }

    /// A login token, signing in when there is none or it is `refused`.
    async fn token(&self, refused: Option<&str>) -> Result<String, SecretError> {
        let mut login = self.login.lock().await;
        if let Some(token) = &login.token {
            if token.is_live() && refused != Some(token.value.as_str()) {
                return Ok(token.value.clone());
            }
        }
        if let Some(failed) = &login.failed {
            if failed.retry_at.is_some_and(|at| Instant::now() < at) {
                return Err(failed.clone());
            }
        }
        // Bounded below the read's own limit, so that a server that hangs is
        // remembered as failing here and not asked by every secret in turn.
        let signed_in = tokio::time::timeout(LOGIN_TIMEOUT, self.sign_in())
            .await
            .unwrap_or_else(|_| {
                Err(error(
                    SecretErrorClass::Timeout,
                    "Vault did not answer the login in time",
                ))
            });
        match signed_in {
            Ok(token) => {
                let value = token.value.clone();
                *login = Login {
                    token: Some(token),
                    ..Login::default()
                };
                Ok(value)
            }
            Err(mut failed) => {
                login.failures += 1;
                failed.retry_at = Some(Instant::now() + backoff(login.failures));
                login.failed = Some(failed.clone());
                Err(failed)
            }
        }
    }

    async fn sign_in(&self) -> Result<Token, SecretError> {
        let (mount, body) = match &self.config.auth {
            VaultAuth::Token { token, .. } => return self.look_up(token).await,
            VaultAuth::Approle {
                role_id,
                secret_id,
                mount,
                ..
            } => (mount, json!({ "role_id": role_id, "secret_id": secret_id })),
            VaultAuth::Kubernetes { role, mount, .. } => {
                // Read at every login: the kubelet replaces it before it
                // expires.
                let jwt = tokio::fs::read_to_string(&self.service_account_token)
                    .await
                    .map_err(|_| {
                        error(
                            SecretErrorClass::NotConfigured,
                            "the pod's service account token cannot be read",
                        )
                    })?;
                (mount, json!({ "role": role, "jwt": jwt.trim() }))
            }
        };
        let url = self.url(["auth"].into_iter().chain(segments(mount)).chain(["login"]));
        let (status, answer) = self
            .call(Method::POST, url, self.login_namespace(), None, Some(body))
            .await?;
        match (status, answer.auth) {
            (status, Some(auth)) if status.is_success() => Ok(Token::new(
                auth.client_token,
                auth.lease_duration,
                auth.renewable,
            )),
            (
                StatusCode::BAD_REQUEST
                | StatusCode::UNAUTHORIZED
                | StatusCode::FORBIDDEN
                | StatusCode::NOT_FOUND,
                _,
            ) => Err(error(
                SecretErrorClass::AuthFailed,
                format!("Vault refused the login with HTTP {}", status.as_u16()),
            )),
            _ => Err(unexpected(status)),
        }
    }

    /// The lease of a configured token, which nothing else tells. A token
    /// that may not look itself up is used as it is.
    async fn look_up(&self, token: &str) -> Result<Token, SecretError> {
        let url = self.url(["auth", "token", "lookup-self"]);
        let (status, answer) = self
            .call(Method::GET, url, self.login_namespace(), Some(token), None)
            .await?;
        if is_invalid_token(&answer) {
            return Err(invalid_token());
        }
        if !status.is_success() && status != StatusCode::FORBIDDEN {
            return Err(unexpected(status));
        }
        let data = answer.data.unwrap_or_default();
        Ok(Token::new(
            token.to_owned(),
            data.get("ttl").and_then(Value::as_u64).unwrap_or(0),
            data.get("renewable")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        ))
    }

    /// Renew the login token once two thirds of its lease have passed. One
    /// that cannot be renewed is used until it expires.
    async fn renew_if_due(&self) {
        let mut login = self.login.lock().await;
        let Some(token) = login.token.as_mut() else {
            return;
        };
        if !token.is_live() || token.renew_at.is_none_or(|at| Instant::now() < at) {
            return;
        }
        let url = self.url(["auth", "token", "renew-self"]);
        let renewed = tokio::time::timeout(
            LOGIN_TIMEOUT,
            self.call(
                Method::POST,
                url,
                self.login_namespace(),
                Some(&token.value),
                Some(json!({})),
            ),
        )
        .await;
        match renewed {
            Ok(Ok((
                status,
                Answer {
                    auth: Some(auth), ..
                },
            ))) if status.is_success() => {
                *token = Token::new(auth.client_token, auth.lease_duration, auth.renewable);
            }
            _ => {
                tracing::debug!(
                    address = %self.address,
                    "the Vault login token could not be renewed; using it until it expires"
                );
            }
        }
    }

    async fn read(&self, name: &str, token: &str) -> Result<(StatusCode, Answer), SecretError> {
        let engine = (self.config.kv_version == 2).then_some("data");
        let prefix = self.config.path_prefix.as_deref().unwrap_or_default();
        let url = self.url(
            segments(&self.config.mount)
                .chain(engine)
                .chain(segments(prefix))
                .chain(name.split('/')),
        );
        self.call(
            Method::GET,
            url,
            self.config.namespace.as_deref(),
            Some(token),
            None,
        )
        .await
    }
}

/// The segments of a path that may start or end with `/`.
fn segments(path: &str) -> impl Iterator<Item = &str> {
    path.split('/').filter(|segment| !segment.is_empty())
}

/// Vault answers 403 both to a token it does not know and to one that may
/// not read the path; only its fixed error text tells them apart.
fn is_invalid_token(answer: &Answer) -> bool {
    answer.errors.iter().any(|e| e.contains("invalid token"))
}

fn invalid_token() -> SecretError {
    error(
        SecretErrorClass::AuthFailed,
        "Vault does not accept the login token",
    )
}

async fn keep_renewed(fetcher: Weak<VaultFetcher>) {
    loop {
        tokio::time::sleep(RENEWAL_TICK).await;
        match fetcher.upgrade() {
            Some(fetcher) => fetcher.renew_if_due().await,
            None => return,
        }
    }
}

#[async_trait]
impl SecretFetcher for VaultFetcher {
    async fn fetch(&self, name: &str) -> Result<SecretValue, SecretError> {
        let mut token = self.token(None).await?;
        let (mut status, mut answer) = self.read(name, &token).await?;
        let refused = |status| matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN);
        // The token may have been revoked, or lack a policy added since.
        if refused(status)
            && !matches!(self.config.auth, VaultAuth::Token { .. })
            && (is_invalid_token(&answer) || self.may_log_in_again(name))
        {
            token = self.token(Some(&token)).await?;
            (status, answer) = self.read(name, &token).await?;
        }
        if !refused(status) {
            self.relogins.lock().expect("Vault relogins").remove(name);
        }
        if refused(status) {
            return Err(if is_invalid_token(&answer) {
                invalid_token()
            } else {
                error(
                    SecretErrorClass::PermissionDenied,
                    format!("Vault refused the read with HTTP {}", status.as_u16()),
                )
            });
        }
        let not_found = || error(SecretErrorClass::NotFound, "Vault has no such secret");
        if status == StatusCode::NOT_FOUND {
            return Err(not_found());
        }
        if !status.is_success() {
            return Err(unexpected(status));
        }
        let data = answer.data.ok_or_else(not_found)?;
        if self.config.kv_version != 2 {
            return Ok(SecretValue::Members(data));
        }
        match data.get("data") {
            Some(Value::Object(members)) => Ok(SecretValue::Members(members.clone())),
            // The current version is deleted.
            Some(Value::Null) => Err(not_found()),
            _ => Err(error(
                SecretErrorClass::NotConfigured,
                "the answer is not one of a KV version 2 engine; check `vault.kv_version`",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{body_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn config(server: &MockServer, auth: Value) -> VaultStoreConfig {
        serde_json::from_value(json!({ "address": server.uri(), "auth": auth })).unwrap()
    }

    fn fetcher(config: &VaultStoreConfig) -> Arc<VaultFetcher> {
        VaultFetcher::with_service_account_token(config, "/nonexistent".into()).unwrap()
    }

    fn approle() -> Value {
        json!({"type": "approle", "role_id": "r", "secret_id": "s"})
    }

    fn login(token: &str, lease: u64) -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_json(json!({
            "auth": {"client_token": token, "lease_duration": lease, "renewable": true}
        }))
    }

    fn secret(value: &str) -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_json(json!({"data": {"data": {"key": value}}}))
    }

    async fn read(fetcher: &VaultFetcher) -> Result<String, &'static str> {
        match fetcher.fetch("openai").await {
            Ok(value) => Ok(value.select(Some("key")).unwrap()),
            Err(e) => {
                assert!(!e.message.contains("canary"), "{e:?}");
                Err(e.class.as_str())
            }
        }
    }

    async fn requests(server: &MockServer, at: &str) -> usize {
        let received = server.received_requests().await.unwrap();
        received.iter().filter(|r| r.url.path() == at).count()
    }

    async fn elapse(seconds: u64) {
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(seconds)).await;
        tokio::time::resume();
    }

    const LOGIN: &str = "/v1/auth/approle/login";
    const RENEW: &str = "/v1/auth/token/renew-self";
    const SECRET: &str = "/v1/secret/data/openai";

    #[tokio::test]
    async fn paths_and_namespaces_go_where_the_api_expects_them() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/base/v1/auth/k8s/cluster%20a/login"))
            .and(header("X-Vault-Namespace", "admin"))
            .and(body_json(json!({"role": "gw", "jwt": "jwt-1"})))
            .respond_with(login("t", 0))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/base/v1/kv/ai/team/prod/a%20b"))
            .and(header("X-Vault-Namespace", "admin/ai"))
            .and(header("X-Vault-Token", "t"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data": {"key": "v1"}})))
            .expect(1)
            .mount(&server)
            .await;
        let jwt = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(jwt.path(), "jwt-1\n").unwrap();
        let config: VaultStoreConfig = serde_json::from_value(json!({
            "address": format!("{}/base/", server.uri()),
            "namespace": "admin/ai",
            "mount": "/kv/ai/",
            "kv_version": 1,
            "path_prefix": "team/",
            "auth": {"type": "kubernetes", "role": "gw", "mount": "k8s/cluster a",
                     "namespace": "admin"},
        }))
        .unwrap();
        let fetcher = VaultFetcher::with_service_account_token(&config, jwt.path().into()).unwrap();
        let value = fetcher.fetch("prod/a b").await.unwrap();
        assert_eq!(value.select(Some("key")).unwrap(), "v1");
    }

    #[tokio::test]
    async fn one_login_serves_every_read_and_a_revoked_token_is_replaced_once() {
        let server = MockServer::builder().start().await;
        Mock::given(path(LOGIN))
            .respond_with(login("t1", 3600))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(path(LOGIN))
            .respond_with(login("t2", 3600))
            .mount(&server)
            .await;
        let t1 = Mock::given(path(SECRET))
            .and(header("X-Vault-Token", "t1"))
            .respond_with(secret("a"))
            .mount_as_scoped(&server)
            .await;
        Mock::given(path(SECRET))
            .and(header("X-Vault-Token", "t2"))
            .respond_with(secret("b"))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(path(SECRET))
            .respond_with(
                ResponseTemplate::new(403).set_body_json(json!({"errors": ["canary denied"]})),
            )
            .mount(&server)
            .await;
        let fetcher = fetcher(&config(&server, approle()));
        assert_eq!(read(&fetcher).await.unwrap(), "a");
        assert_eq!(read(&fetcher).await.unwrap(), "a");
        assert_eq!(requests(&server, LOGIN).await, 1);
        drop(t1);
        assert_eq!(read(&fetcher).await.unwrap(), "b");
        assert_eq!(requests(&server, LOGIN).await, 2);
        // Refused with another login too: it is the policy, however often it
        // is asked again.
        for _ in 0..5 {
            assert_eq!(read(&fetcher).await, Err("permission_denied"));
        }
        assert_eq!(requests(&server, LOGIN).await, 3);
        // A policy the role got since is found, at growing intervals.
        for (wait, logins) in [(61, 4), (61, 4), (60, 5), (121, 5)] {
            elapse(wait).await;
            assert_eq!(read(&fetcher).await, Err("permission_denied"));
            assert_eq!(requests(&server, LOGIN).await, logins);
        }
    }

    #[tokio::test]
    async fn one_forbidden_secret_does_not_delay_the_next_one() {
        let server = MockServer::builder().start().await;
        for token in ["t1", "t2", "t3"] {
            Mock::given(path(LOGIN))
                .respond_with(login(token, 3600))
                .up_to_n_times(1)
                .mount(&server)
                .await;
        }
        // The role got the policy for it after the second login.
        Mock::given(path("/v1/secret/data/other"))
            .and(header("X-Vault-Token", "t3"))
            .respond_with(secret("b"))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .respond_with(
                ResponseTemplate::new(403).set_body_json(json!({"errors": ["permission denied"]})),
            )
            .mount(&server)
            .await;
        let fetcher = fetcher(&config(&server, approle()));
        assert_eq!(read(&fetcher).await, Err("permission_denied"));
        let other = fetcher.fetch("other").await.unwrap();
        assert_eq!(other.select(Some("key")).unwrap(), "b");
        assert_eq!(requests(&server, LOGIN).await, 3);
        assert_eq!(read(&fetcher).await, Err("permission_denied"));
        assert_eq!(requests(&server, LOGIN).await, 3);
        assert!(!fetcher.relogins.lock().unwrap().contains_key("other"));
    }

    #[tokio::test]
    async fn a_token_the_server_no_longer_knows_is_replaced_whatever_its_age() {
        let server = MockServer::builder().start().await;
        for token in ["t1", "t2"] {
            Mock::given(path(LOGIN))
                .respond_with(login(token, 3600))
                .up_to_n_times(1)
                .mount(&server)
                .await;
        }
        Mock::given(path(SECRET))
            .and(header("X-Vault-Token", "t1"))
            .respond_with(
                ResponseTemplate::new(403)
                    .set_body_json(json!({"errors": ["permission denied", "invalid token"]})),
            )
            .mount(&server)
            .await;
        Mock::given(path(SECRET))
            .respond_with(secret("b"))
            .mount(&server)
            .await;
        let fetcher = fetcher(&config(&server, approle()));
        assert_eq!(read(&fetcher).await.unwrap(), "b");
    }

    #[tokio::test]
    async fn a_refused_login_is_not_repeated_by_every_secret() {
        let server = MockServer::builder().start().await;
        Mock::given(path(LOGIN))
            .respond_with(
                ResponseTemplate::new(400)
                    .set_body_json(json!({"errors": ["canary invalid role or secret ID"]})),
            )
            .mount(&server)
            .await;
        let fetcher = fetcher(&config(&server, approle()));
        for _ in 0..5 {
            assert_eq!(read(&fetcher).await, Err("auth_failed"));
        }
        assert_eq!(requests(&server, LOGIN).await, 1);
        assert!(fetcher
            .fetch("openai")
            .await
            .unwrap_err()
            .retry_at
            .is_some());
    }

    /// The lease is counted on the clock the test moves, and the renewal is
    /// called as the background task calls it.
    #[tokio::test]
    async fn a_lease_is_renewed_before_it_ends_and_used_until_then() {
        let server = MockServer::builder().start().await;
        Mock::given(path(LOGIN))
            .respond_with(login("t", 300))
            .mount(&server)
            .await;
        Mock::given(path(SECRET))
            .respond_with(secret("a"))
            .mount(&server)
            .await;
        Mock::given(path(RENEW))
            .respond_with(login("t", 300))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(path(RENEW))
            .respond_with(ResponseTemplate::new(503))
            .mount(&server)
            .await;
        let fetcher = fetcher(&config(&server, approle()));
        read(&fetcher).await.unwrap();
        fetcher.renew_if_due().await;
        assert_eq!(requests(&server, RENEW).await, 0);
        elapse(201).await;
        fetcher.renew_if_due().await;
        assert_eq!(requests(&server, RENEW).await, 1);
        // The renewed lease outlives the first one.
        elapse(201).await;
        read(&fetcher).await.unwrap();
        // This renewal fails; the token still has a third of its lease.
        fetcher.renew_if_due().await;
        read(&fetcher).await.unwrap();
        assert_eq!(requests(&server, LOGIN).await, 1);
        elapse(100).await;
        read(&fetcher).await.unwrap();
        assert_eq!(requests(&server, LOGIN).await, 2);
    }

    #[tokio::test]
    async fn a_configured_token_is_looked_up_and_renewed() {
        let server = MockServer::builder().start().await;
        Mock::given(path("/v1/auth/token/lookup-self"))
            .and(header("X-Vault-Token", "t"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"data": {"ttl": 300, "renewable": true}})),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(path(SECRET))
            .respond_with(secret("a"))
            .mount(&server)
            .await;
        let fetcher = fetcher(&config(&server, json!({"type": "token", "token": "t"})));
        read(&fetcher).await.unwrap();
        read(&fetcher).await.unwrap();
        let login = fetcher.login.lock().await;
        assert!(login.token.as_ref().unwrap().renew_at.is_some());
    }

    #[tokio::test]
    async fn answers_are_classified() {
        for (status, body, expected) in [
            (404, json!({"errors": []}), "not_found"),
            (
                200,
                json!({"data": {"data": null, "metadata": {}}}),
                "not_found",
            ),
            (200, json!({"data": {"key": "canary"}}), "not_configured"),
            (
                403,
                json!({"errors": ["permission denied"]}),
                "permission_denied",
            ),
            (
                403,
                json!({"errors": ["2 errors occurred:\n\t* permission denied\n\t* invalid token\n"]}),
                "auth_failed",
            ),
            (429, json!({}), "throttled"),
            (503, json!({"errors": ["Vault is sealed"]}), "unreachable"),
            (307, json!({}), "not_configured"),
        ] {
            let server = MockServer::builder().start().await;
            Mock::given(path(SECRET))
                .respond_with(ResponseTemplate::new(status).set_body_json(&body))
                .mount(&server)
                .await;
            Mock::given(path("/v1/auth/token/lookup-self"))
                .respond_with(ResponseTemplate::new(403).set_body_json(json!({"errors": []})))
                .mount(&server)
                .await;
            let fetcher = fetcher(&config(&server, json!({"type": "token", "token": "t"})));
            assert_eq!(read(&fetcher).await, Err(expected), "{status} {body}");
        }
    }

    #[tokio::test]
    async fn a_server_that_is_not_there_is_unreachable_and_a_bad_ca_is_reported() {
        let mut config: VaultStoreConfig = serde_json::from_value(json!({
            "address": "http://127.0.0.1:1", "auth": approle()
        }))
        .unwrap();
        assert_eq!(read(&fetcher(&config)).await, Err("unreachable"));
        config.ca_cert = Some("not a certificate".into());
        let Err(refused) = VaultFetcher::connect(&config) else {
            panic!("a CA that is no certificate was accepted")
        };
        assert_eq!(refused.class, SecretErrorClass::NotConfigured);
    }
}
