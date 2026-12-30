//! Google Secret Manager.

use std::sync::Arc;
use std::time::Duration;

use aisix_core::credential::trimmed;
use aisix_core::models::{GcpStoreAuth, GcpStoreConfig, SecretErrorClass};
use aisix_provider_vertex::{process_env, EnvReader, GoogleLogin};
use async_trait::async_trait;
use base64::Engine as _;
use reqwest::StatusCode;
use serde::Deserialize;
use url::Url;

use super::login::{token_login, Login, Service, SignedIn, LOGIN_TIMEOUT};
use super::{denied, http_client, read_body, unexpected, SecretError, SecretFetcher, SecretValue};

const ENDPOINT: &str = "https://secretmanager.googleapis.com";

struct Gcp {
    http: reqwest::Client,
    login: GoogleLogin,
    project: String,
    endpoint: Url,
}

pub(super) fn connect(config: &GcpStoreConfig) -> Result<Arc<dyn SecretFetcher>, SecretError> {
    let gcp = Gcp::new(config, ENDPOINT, process_env())?;
    Ok(Arc::new(SignedIn::new(gcp)))
}

fn error(class: SecretErrorClass, message: impl Into<String>) -> SecretError {
    SecretError::new(class, message)
}

#[derive(Deserialize)]
struct Version {
    payload: Payload,
}

#[derive(Deserialize)]
struct Payload {
    /// Absent when the secret is empty.
    #[serde(default)]
    data: String,
}

/// An error's status and reasons. Its `message` is left out: nothing here is
/// shown but known text.
#[derive(Default, Deserialize)]
struct ErrorAnswer {
    #[serde(default)]
    error: ErrorStatus,
}

#[derive(Default, Deserialize)]
struct ErrorStatus {
    #[serde(default)]
    status: String,
    #[serde(default)]
    details: Vec<ErrorDetail>,
}

#[derive(Deserialize)]
struct ErrorDetail {
    #[serde(default)]
    reason: String,
}

impl Gcp {
    fn new(config: &GcpStoreConfig, endpoint: &str, env: EnvReader) -> Result<Self, SecretError> {
        let http = http_client()?;
        let login = match &config.auth {
            GcpStoreAuth::DefaultChain => GoogleLogin::default_chain(http.clone(), env),
            GcpStoreAuth::ServiceAccount {
                service_account_json,
            } => {
                let key = trimmed(service_account_json);
                GoogleLogin::service_account(http.clone(), key).map_err(|_| {
                    error(
                        SecretErrorClass::NotConfigured,
                        "`gcp.auth.service_account_json` is not a service account key file",
                    )
                })?
            }
        };
        Ok(Self {
            http,
            login,
            project: config.project_id.trim().to_owned(),
            endpoint: Url::parse(endpoint).expect("the endpoint is a URL"),
        })
    }
}

#[async_trait]
impl Service for Gcp {
    type Session = String;

    async fn login_timeout(&self) -> Duration {
        self.login.own_time_limit().await.unwrap_or(LOGIN_TIMEOUT)
    }

    async fn sign_in(&self) -> Result<Login<String>, SecretError> {
        token_login("Google", self.login.mint().await)
    }

    async fn read(&self, name: &str, token: &String) -> Result<SecretValue, SecretError> {
        let mut url = self.endpoint.clone();
        url.path_segments_mut()
            .expect("an HTTP URL has a path")
            .pop_if_empty()
            .extend(["v1", "projects", &self.project, "secrets", name])
            .extend(["versions", "latest:access"]);
        let request = self.http.get(url).bearer_auth(token);
        let response = request.send().await.map_err(SecretError::no_response)?;
        let status = response.status();
        let body = read_body(response).await?;
        if !status.is_success() {
            let answer: ErrorAnswer = serde_json::from_slice(&body).unwrap_or_default();
            return Err(refusal(status, &answer.error));
        }
        let version: Version = serde_json::from_slice(&body).map_err(|_| {
            error(
                SecretErrorClass::NotConfigured,
                "the answer is not one of Google Secret Manager's",
            )
        })?;
        base64::engine::general_purpose::STANDARD
            .decode(version.payload.data)
            .ok()
            .and_then(|data| String::from_utf8(data).ok())
            .map(SecretValue::Text)
            .ok_or_else(|| {
                error(
                    SecretErrorClass::InvalidValue,
                    "the secret is binary; only UTF-8 text can be read",
                )
            })
    }
}

fn refusal(status: StatusCode, answer: &ErrorStatus) -> SecretError {
    let is = |reason: &str| answer.details.iter().any(|detail| detail.reason == reason);
    match answer.status.as_str() {
        "PERMISSION_DENIED" if is("SERVICE_DISABLED") => error(
            SecretErrorClass::NotConfigured,
            "the Secret Manager API is not enabled in the project",
        ),
        "PERMISSION_DENIED" => denied("Google Secret Manager", status),
        "NOT_FOUND" => error(
            SecretErrorClass::NotFound,
            "Google Secret Manager has no such secret, or no version of it",
        ),
        "FAILED_PRECONDITION" => error(
            SecretErrorClass::NotFound,
            "the secret's latest version is disabled or destroyed",
        ),
        "UNAUTHENTICATED" => error(
            SecretErrorClass::AuthFailed,
            "Google Secret Manager does not accept the gateway's token",
        ),
        "RESOURCE_EXHAUSTED" => error(
            SecretErrorClass::Throttled,
            "Google Secret Manager limits the requests",
        ),
        _ => unexpected("Google Secret Manager", status),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::time::Duration;
    use wiremock::matchers::{body_string_contains, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const LOGIN: &str = "/token";
    const SECRET: &str = "/v1/projects/p-1/secrets/openai/versions/latest:access";

    fn store(
        server: &MockServer,
        auth: Value,
        env: EnvReader,
    ) -> Result<SignedIn<Gcp>, SecretError> {
        let config = serde_json::from_value(json!({"project_id": "p-1", "auth": auth})).unwrap();
        Gcp::new(&config, &server.uri(), env).map(SignedIn::new)
    }

    fn service_account(server: &MockServer) -> SignedIn<Gcp> {
        let key = json!({
            "type": "service_account",
            "private_key": include_str!(
                "../../../aisix-provider-vertex/test-fixtures/test_sa_private.pem"
            ),
            "client_email": "gw@p-1.iam.gserviceaccount.com",
            "token_uri": format!("{}{LOGIN}", server.uri()),
        });
        let auth = json!({"type": "service_account", "service_account_json": key.to_string()});
        store(server, auth, Arc::new(|_| None)).unwrap()
    }

    async fn login(server: &MockServer, token: &str) {
        Mock::given(path(LOGIN))
            .and(body_string_contains("jwt-bearer"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"access_token": token, "expires_in": 300})),
            )
            .up_to_n_times(1)
            .mount(server)
            .await;
    }

    async fn secret(server: &MockServer, token: &str, answer: ResponseTemplate) {
        Mock::given(method("GET"))
            .and(path(SECRET))
            .and(header("authorization", format!("Bearer {token}")))
            .respond_with(answer)
            .mount(server)
            .await;
    }

    fn value(value: &[u8]) -> ResponseTemplate {
        let data = base64::engine::general_purpose::STANDARD.encode(value);
        ResponseTemplate::new(200)
            .set_body_json(json!({"name": "x", "payload": {"data": data, "dataCrc32c": "1"}}))
    }

    async fn read(store: &SignedIn<Gcp>) -> Result<String, &'static str> {
        match store.fetch("openai").await {
            Ok(value) => Ok(value.select(None).unwrap()),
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

    #[tokio::test]
    async fn a_token_serves_every_read_until_it_is_due_or_refused() {
        let server = MockServer::builder().start().await;
        for token in ["t1", "t2", "t3"] {
            login(&server, token).await;
        }
        secret(&server, "t1", value("clé".as_bytes())).await;
        let refused = json!({"error": {"code": 401, "status": "UNAUTHENTICATED"}});
        secret(
            &server,
            "t2",
            ResponseTemplate::new(401).set_body_json(refused),
        )
        .await;
        secret(&server, "t3", value(b"c")).await;
        let store = service_account(&server);
        for _ in 0..3 {
            assert_eq!(read(&store).await.unwrap(), "clé");
        }
        assert_eq!(requests(&server, LOGIN).await, 1);
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(201)).await;
        tokio::time::resume();
        // It is replaced behind this read.
        assert_eq!(read(&store).await.unwrap(), "clé");
        while requests(&server, LOGIN).await < 2 || store.turn.try_lock().is_err() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // The second token is not accepted, which is worth a third.
        assert_eq!(read(&store).await.unwrap(), "c");
        assert_eq!(requests(&server, LOGIN).await, 3);
    }

    #[tokio::test]
    async fn answers_are_classified_by_their_status() {
        let failure = |code: u16, status: &str, reason: Option<&str>| {
            ResponseTemplate::new(code).set_body_json(json!({"error": {
                "code": code, "message": "canary", "status": status,
                "details": reason.map(|reason| vec![
                    json!({"@type": "type.googleapis.com/google.rpc.Help", "links": []}),
                    json!({"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason}),
                ]).unwrap_or_default(),
            }}))
        };
        for (answer, expected) in [
            (
                failure(403, "PERMISSION_DENIED", Some("IAM_PERMISSION_DENIED")),
                "permission_denied",
            ),
            (
                failure(403, "PERMISSION_DENIED", Some("SERVICE_DISABLED")),
                "not_configured",
            ),
            (failure(404, "NOT_FOUND", None), "not_found"),
            (failure(400, "FAILED_PRECONDITION", None), "not_found"),
            (failure(401, "UNAUTHENTICATED", None), "auth_failed"),
            (failure(429, "RESOURCE_EXHAUSTED", None), "throttled"),
            (failure(503, "UNAVAILABLE", None), "unreachable"),
            (value(&[0xff, 0xfe]), "invalid_value"),
            (
                ResponseTemplate::new(200).set_body_string("canary"),
                "not_configured",
            ),
        ] {
            let server = MockServer::builder().start().await;
            for _ in 0..2 {
                login(&server, "t").await;
            }
            secret(&server, "t", answer).await;
            assert_eq!(read(&service_account(&server)).await, Err(expected));
        }
    }

    #[tokio::test]
    async fn the_gateways_own_identity_signs_in() {
        let server = MockServer::builder().start().await;
        Mock::given(path(
            "/computeMetadata/v1/instance/service-accounts/default/token",
        ))
        .and(header("Metadata-Flavor", "Google"))
        .and(query_param(
            "scopes",
            "https://www.googleapis.com/auth/cloud-platform",
        ))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"access_token": "metadata", "expires_in": 3600})),
        )
        .expect(1)
        .mount(&server)
        .await;
        secret(&server, "metadata", value(b"a")).await;
        let host = server.uri().trim_start_matches("http://").to_owned();
        let env: EnvReader = Arc::new(move |name| match name {
            "GCE_METADATA_HOST" => Some(host.clone()),
            _ => None,
        });
        let store = store(&server, json!({"type": "default_chain"}), env).unwrap();
        for _ in 0..2 {
            assert_eq!(read(&store).await.unwrap(), "a");
        }
    }

    #[tokio::test]
    async fn a_credential_files_command_keeps_its_own_limit() {
        let server = MockServer::builder().start().await;
        let limit = |file: Option<&'static str>| {
            let env: EnvReader = Arc::new(move |name| match name {
                "GOOGLE_APPLICATION_CREDENTIALS" => file.map(str::to_owned),
                _ => None,
            });
            store(&server, json!({"type": "default_chain"}), env).unwrap()
        };
        let longest = Duration::from_secs(120);
        assert!(limit(Some("/adc.json")).service.login_timeout().await > longest);
        assert_eq!(limit(None).service.login_timeout().await, LOGIN_TIMEOUT);
        let key = service_account(&server);
        assert_eq!(key.service.login_timeout().await, LOGIN_TIMEOUT);
    }

    #[tokio::test]
    async fn a_key_that_is_none_is_refused_without_quoting_it() {
        let server = MockServer::builder().start().await;
        let auth = |json: &str| json!({"type": "service_account", "service_account_json": json});
        for text in ["canary", r#"{"type": "canary"}"#] {
            let Err(refused) = store(&server, auth(text), Arc::new(|_| None)) else {
                panic!("{text} was accepted")
            };
            assert_eq!(refused.class, SecretErrorClass::NotConfigured);
            assert!(!refused.message.contains("canary"));
        }
        // One that only fails to sign.
        let key = json!({"type": "service_account", "client_email": "e",
            "private_key": "-----BEGIN PRIVATE KEY-----\ncanary\n-----END PRIVATE KEY-----\n",
            "token_uri": server.uri()});
        let store = store(&server, auth(&key.to_string()), Arc::new(|_| None)).unwrap();
        assert_eq!(read(&store).await, Err("not_configured"));
    }
}
