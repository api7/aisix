//! HashiCorp Vault: the KV secrets engine, versions 1 and 2.

use std::path::PathBuf;
use std::sync::{Arc, Weak};
use std::time::Duration;

use aisix_core::models::{SecretErrorClass, VaultAuth, VaultStoreConfig};
use async_trait::async_trait;
use reqwest::{Method, StatusCode};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokio::time::Instant;
use url::Url;

use super::login::{lifetime, Login, Service, SignedIn, LOGIN_TIMEOUT};
use super::{denied, read_body, unexpected, SecretError, SecretFetcher, SecretValue};

const SERVICE_ACCOUNT_TOKEN: &str = "/var/run/secrets/kubernetes.io/serviceaccount/token";

/// How often the renewal task looks at the login token.
const RENEWAL_TICK: Duration = Duration::from_secs(5);

pub(super) struct Vault {
    http: reqwest::Client,
    config: VaultStoreConfig,
    address: Url,
    service_account_token: PathBuf,
}

pub(super) type VaultFetcher = SignedIn<Vault>;

/// A login token.
#[derive(Clone)]
pub(super) struct Token {
    value: String,
    renew_at: Option<Instant>,
}

/// Renewing one does not make it another.
impl PartialEq for Token {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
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

/// The login a lease of `lease_seconds` gives. [`keep_renewed`] renews it, so
/// it is not replaced before it expires.
fn leased(value: String, lease_seconds: u64, renewable: bool) -> Login<Token> {
    let lease = (lease_seconds > 0).then(|| lifetime(lease_seconds));
    let now = Instant::now();
    Login {
        session: Token {
            value,
            renew_at: lease.filter(|_| renewable).map(|lease| now + lease * 2 / 3),
        },
        expires_at: lease.map(|lease| now + lease),
        replace_at: None,
    }
}

fn error(class: SecretErrorClass, message: impl Into<String>) -> SecretError {
    SecretError::new(class, message)
}

pub(super) fn connect(config: &VaultStoreConfig) -> Result<Arc<dyn SecretFetcher>, SecretError> {
    let vault = Vault::new(config, SERVICE_ACCOUNT_TOKEN.into())?;
    Ok(fetcher(vault))
}

fn fetcher(vault: Vault) -> Arc<VaultFetcher> {
    let fetcher = Arc::new(SignedIn::new(vault));
    tokio::spawn(keep_renewed(Arc::downgrade(&fetcher)));
    fetcher
}

impl Vault {
    fn new(config: &VaultStoreConfig, service_account_token: PathBuf) -> Result<Self, SecretError> {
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
        Ok(Self {
            http,
            config: config.clone(),
            address,
            service_account_token,
        })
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

    /// The lease of a configured token, which nothing else tells. A token
    /// that may not look itself up is used as it is.
    async fn look_up(&self, token: &str) -> Result<Login<Token>, SecretError> {
        let url = self.url(["auth", "token", "lookup-self"]);
        let (status, answer) = self
            .call(Method::GET, url, self.login_namespace(), Some(token), None)
            .await?;
        if is_invalid_token(&answer) {
            return Err(invalid_token());
        }
        if !status.is_success() && status != StatusCode::FORBIDDEN {
            return Err(unexpected("Vault", status));
        }
        let data = answer.data.unwrap_or_default();
        Ok(leased(
            token.to_owned(),
            data.get("ttl").and_then(Value::as_u64).unwrap_or(0),
            data.get("renewable")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        ))
    }

    async fn get(&self, name: &str, token: &str) -> Result<(StatusCode, Answer), SecretError> {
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

impl VaultFetcher {
    /// Renew the login token once two thirds of its lease have passed. One
    /// that cannot be renewed is used until it expires.
    async fn renew_if_due(&self) {
        let vault = &self.service;
        let _turn = self.turn.lock().await;
        let due = {
            let state = self.state.lock().expect("store login");
            (state.login.as_ref())
                .filter(|login| login.is_live())
                .map(|login| login.session.clone())
                .filter(|token| token.renew_at.is_some_and(|at| Instant::now() >= at))
        };
        let Some(token) = due else {
            return;
        };
        let url = vault.url(["auth", "token", "renew-self"]);
        let renewed = tokio::time::timeout(
            LOGIN_TIMEOUT,
            vault.call(
                Method::POST,
                url,
                vault.login_namespace(),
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
                let login = leased(auth.client_token, auth.lease_duration, auth.renewable);
                self.state.lock().expect("store login").login = Some(login);
            }
            _ => {
                tracing::debug!(
                    address = %vault.address.origin().ascii_serialization(),
                    "the Vault login token could not be renewed; using it until it expires"
                );
            }
        }
    }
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
impl Service for Vault {
    type Session = Token;

    fn can_log_in_again(&self) -> bool {
        !matches!(self.config.auth, VaultAuth::Token { .. })
    }

    async fn sign_in(&self) -> Result<Login<Token>, SecretError> {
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
            (status, Some(auth)) if status.is_success() => Ok(leased(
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
            _ => Err(unexpected("Vault", status)),
        }
    }

    async fn read(&self, name: &str, token: &Token) -> Result<SecretValue, SecretError> {
        let (status, answer) = self.get(name, &token.value).await?;
        if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
            return Err(if is_invalid_token(&answer) {
                invalid_token()
            } else {
                denied("Vault", status)
            });
        }
        let not_found = || error(SecretErrorClass::NotFound, "Vault has no such secret");
        if status == StatusCode::NOT_FOUND {
            return Err(not_found());
        }
        if !status.is_success() {
            return Err(unexpected("Vault", status));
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
        super::fetcher(Vault::new(config, "/nonexistent".into()).unwrap())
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
        let fetcher = super::fetcher(Vault::new(&config, jwt.path().into()).unwrap());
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
    async fn a_lease_may_last_any_number_of_seconds() {
        let server = MockServer::builder().start().await;
        Mock::given(path(LOGIN))
            .respond_with(login("t", u64::MAX))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(path(SECRET))
            .respond_with(secret("a"))
            .mount(&server)
            .await;
        let fetcher = fetcher(&config(&server, approle()));
        for _ in 0..2 {
            assert_eq!(read(&fetcher).await.unwrap(), "a");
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

    /// An address may carry a password, for a proxy in front of Vault.
    #[tokio::test]
    async fn a_failed_renewal_is_logged_without_the_addresss_password() {
        #[derive(Clone, Default)]
        struct Log(Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Log {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().write(bytes)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let log = Log::default();
        let writer = log.clone();
        let _logging = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::TRACE)
                .with_writer(move || writer.clone())
                .finish(),
        );
        let server = MockServer::builder().start().await;
        Mock::given(path(LOGIN))
            .respond_with(login("t", 300))
            .mount(&server)
            .await;
        Mock::given(path(SECRET))
            .respond_with(secret("a"))
            .mount(&server)
            .await;
        let mut config = config(&server, approle());
        config.address = config.address.replace("://", "://proxy:canary@");
        let fetcher = fetcher(&config);
        assert_eq!(read(&fetcher).await.unwrap(), "a");
        elapse(201).await;
        fetcher.renew_if_due().await;
        let log = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
        assert!(log.contains("could not be renewed"), "{log}");
        assert!(log.contains(&server.uri()), "{log}");
        assert!(!log.contains("canary"), "{log}");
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
        let state = fetcher.state.lock().unwrap();
        assert!(state.login.as_ref().unwrap().session.renew_at.is_some());
    }

    #[test]
    fn a_renewed_token_is_the_same_token() {
        let token = |value: &str, seconds| leased(value.to_owned(), seconds, true).session;
        assert!(token("t", 300) == token("t", 600));
        assert!(token("t", 300) != token("u", 300));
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
        let Err(refused) = connect(&config) else {
            panic!("a CA that is no certificate was accepted")
        };
        assert_eq!(refused.class, SecretErrorClass::NotConfigured);
    }
    /// A Vault with a certificate of its own authority, whose secret is `v`.
    async fn tls_server() -> (String, String) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let rcgen::CertifiedKey { cert, key_pair } =
            rcgen::generate_simple_self_signed(vec!["localhost".to_owned()]).unwrap();
        let config = rustls::ServerConfig::builder_with_provider(
            aisix_gateway::upstream_tls::default_crypto_provider(),
        )
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![cert.der().clone()],
            rustls::pki_types::PrivatePkcs8KeyDer::from(key_pair.serialize_der()).into(),
        )
        .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(config));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                let Ok(mut stream) = acceptor.accept(stream).await else {
                    continue;
                };
                let mut request = Vec::new();
                while !request.ends_with(b"\r\n\r\n") {
                    request.push(stream.read_u8().await.unwrap());
                }
                let body = json!({"data": {"data": {"key": "v"}}}).to_string();
                let answer = format!(
                    "HTTP/1.1 200 OK\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(answer.as_bytes()).await.unwrap();
                stream.shutdown().await.ok();
            }
        });
        (format!("https://localhost:{port}"), cert.pem())
    }

    #[tokio::test]
    async fn a_private_ca_is_trusted_for_its_store() {
        let (address, ca) = tls_server().await;
        let mut config: VaultStoreConfig = serde_json::from_value(json!({
            "address": address, "auth": {"type": "token", "token": "t"}
        }))
        .unwrap();
        assert_eq!(read(&fetcher(&config)).await, Err("unreachable"));
        config.ca_cert = Some(ca);
        assert_eq!(read(&fetcher(&config)).await.unwrap(), "v");
    }
}
