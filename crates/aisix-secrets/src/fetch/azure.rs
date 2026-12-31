//! Azure Key Vault secrets.

use std::sync::Arc;

use aisix_core::models::{AzureStoreAuth, AzureStoreConfig, SecretErrorClass};
use aisix_provider_azure_openai::{process_env, EntraLogin, EnvReader};
use async_trait::async_trait;
use reqwest::StatusCode;
use serde::Deserialize;
use url::Url;

use super::login::{token_error, token_login, Login, Service, SignedIn};
use super::{denied, http_client, read_body, unexpected, SecretError, SecretFetcher, SecretValue};

const API_VERSION: &str = "7.4";

struct Azure {
    http: reqwest::Client,
    login: EntraLogin,
    vault: Url,
}

pub(super) fn connect(config: &AzureStoreConfig) -> Result<Arc<dyn SecretFetcher>, SecretError> {
    config
        .check_default_chain()
        .map_err(|message| error(SecretErrorClass::NotConfigured, message))?;
    let azure = Azure::new(config, None, process_env())?;
    Ok(Arc::new(SignedIn::new(azure)))
}

fn error(class: SecretErrorClass, message: impl Into<String>) -> SecretError {
    SecretError::new(class, message)
}

/// The token scope and the login host of the cloud a vault's host is in:
/// <https://learn.microsoft.com/en-us/azure/key-vault/general/about-keys-secrets-certificates#dns-suffixes-for-object-identifiers>
fn cloud(vault: &Url) -> (&'static str, &'static str) {
    let host = vault.host_str().unwrap_or_default();
    if host.ends_with(".vault.azure.cn") {
        (
            "https://vault.azure.cn/.default",
            "https://login.chinacloudapi.cn",
        )
    } else if host.ends_with(".vault.usgovcloudapi.net") {
        (
            "https://vault.usgovcloudapi.net/.default",
            "https://login.microsoftonline.us",
        )
    } else {
        (
            "https://vault.azure.net/.default",
            "https://login.microsoftonline.com",
        )
    }
}

#[derive(Deserialize)]
struct Secret {
    value: String,
}

/// An error's codes. Its `message` is left out: nothing here is shown but
/// known text.
#[derive(Default, Deserialize)]
struct ErrorAnswer {
    #[serde(default)]
    error: ErrorCode,
}

#[derive(Default, Deserialize)]
struct ErrorCode {
    #[serde(default)]
    code: String,
    #[serde(default)]
    innererror: Option<Box<ErrorCode>>,
}

impl Azure {
    /// `authority` replaces the login host of the vault's cloud.
    fn new(
        config: &AzureStoreConfig,
        authority: Option<String>,
        env: EnvReader,
    ) -> Result<Self, SecretError> {
        let vault = Url::parse(config.vault_url.trim())
            .ok()
            .filter(|url| matches!(url.scheme(), "http" | "https"))
            .ok_or_else(|| {
                error(
                    SecretErrorClass::NotConfigured,
                    "`azure.vault_url` is not an HTTP(S) URL",
                )
            })?;
        let http = http_client()?;
        let (scope, host) = cloud(&vault);
        let authority = authority.unwrap_or_else(|| host.to_owned());
        let login = match &config.auth {
            AzureStoreAuth::DefaultChain => {
                EntraLogin::default_chain(http.clone(), scope, authority, env)
            }
            AzureStoreAuth::ClientSecret {
                tenant_id,
                client_id,
                client_secret,
            } => EntraLogin::client_secret(
                http.clone(),
                scope,
                authority,
                tenant_id.trim(),
                client_id.trim(),
                client_secret,
            )
            .map_err(|e| token_error("Microsoft Entra", e))?,
        };
        Ok(Self { http, login, vault })
    }
}

#[async_trait]
impl Service for Azure {
    type Session = String;

    async fn sign_in(&self) -> Result<Login<String>, SecretError> {
        token_login("Microsoft Entra", self.login.mint().await)
    }

    async fn read(&self, name: &str, token: &String) -> Result<SecretValue, SecretError> {
        let mut url = self.vault.clone();
        url.set_fragment(None);
        url.path_segments_mut()
            .expect("an HTTP URL has a path")
            .pop_if_empty()
            .extend(["secrets", name]);
        url.set_query(Some(&format!("api-version={API_VERSION}")));
        let request = self.http.get(url).bearer_auth(token);
        let response = request.send().await.map_err(SecretError::no_response)?;
        let status = response.status();
        let body = read_body(response).await?;
        if status.is_success() {
            return match serde_json::from_slice::<Secret>(&body) {
                Ok(secret) => Ok(SecretValue::Text(secret.value)),
                Err(_) => Err(error(
                    SecretErrorClass::NotConfigured,
                    "the answer is not one of Azure Key Vault's; check `azure.vault_url`",
                )),
            };
        }
        let answer: ErrorAnswer = serde_json::from_slice(&body).unwrap_or_default();
        Err(refusal(status, &answer.error))
    }
}

fn refusal(status: StatusCode, answer: &ErrorCode) -> SecretError {
    let reason = answer.innererror.as_ref().map_or("", |inner| &inner.code);
    match (answer.code.as_str(), reason) {
        ("SecretNotFound", _) => error(
            SecretErrorClass::NotFound,
            "Azure Key Vault has no such secret",
        ),
        ("Forbidden", "SecretDisabled") => error(
            SecretErrorClass::NotFound,
            "the secret's current version is disabled",
        ),
        ("Forbidden", "ForbiddenByFirewall" | "ForbiddenByConnection") => error(
            SecretErrorClass::PermissionDenied,
            "Azure Key Vault does not accept connections from the gateway's network",
        ),
        ("Forbidden", _) => denied("Azure Key Vault", status),
        ("Unauthorized", _) => error(
            SecretErrorClass::AuthFailed,
            "Azure Key Vault does not accept the gateway's token; check that the vault is in \
             the tenant the gateway signs in to",
        ),
        ("Throttled", _) => error(
            SecretErrorClass::Throttled,
            "Azure Key Vault limits the requests",
        ),
        _ => unexpected("Azure Key Vault", status),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::time::Duration;
    use wiremock::matchers::{body_string_contains, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const LOGIN: &str = "/tenant/oauth2/v2.0/token";
    const SECRET: &str = "/secrets/openai";

    /// The vault and the login host are the same server.
    fn store(server: &MockServer, auth: Value, env: EnvReader) -> SignedIn<Azure> {
        let config =
            serde_json::from_value(json!({ "vault_url": server.uri(), "auth": auth })).unwrap();
        SignedIn::new(Azure::new(&config, Some(server.uri()), env).unwrap())
    }

    fn application(server: &MockServer) -> SignedIn<Azure> {
        let auth = json!({"type": "client_secret", "tenant_id": "tenant", "client_id": "app",
            "client_secret": "s3cret"});
        store(server, auth, Arc::new(|_| None))
    }

    async fn login(server: &MockServer, token: &str, seconds: u64) {
        Mock::given(path(LOGIN))
            .and(body_string_contains("client_id=app"))
            .and(body_string_contains("client_secret=s3cret"))
            .and(body_string_contains(
                "scope=https%3A%2F%2Fvault.azure.net%2F.default",
            ))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"access_token": token, "expires_in": seconds})),
            )
            .up_to_n_times(1)
            .mount(server)
            .await;
    }

    async fn secret(server: &MockServer, token: &str, answer: ResponseTemplate) {
        Mock::given(method("GET"))
            .and(path(SECRET))
            .and(query_param("api-version", API_VERSION))
            .and(header("authorization", format!("Bearer {token}")))
            .respond_with(answer)
            .mount(server)
            .await;
    }

    fn value(value: &str) -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_json(json!({"value": value, "id": "x"}))
    }

    fn failure(status: u16, code: &str, inner: Option<&str>) -> ResponseTemplate {
        ResponseTemplate::new(status).set_body_json(json!({"error": {
            "code": code, "message": "canary", "innererror": inner.map(|code| json!({"code": code})),
        }}))
    }

    async fn read(store: &SignedIn<Azure>) -> Result<String, &'static str> {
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
        for (token, answer) in [("t1", value("a")), ("t2", value("b")), ("t3", value("c"))] {
            login(&server, token, 300).await;
            if token != "t2" {
                secret(&server, token, answer).await;
            }
        }
        secret(&server, "t2", failure(401, "Unauthorized", None)).await;
        let store = application(&server);
        for _ in 0..3 {
            assert_eq!(read(&store).await.unwrap(), "a");
        }
        assert_eq!(requests(&server, LOGIN).await, 1);
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(201)).await;
        tokio::time::resume();
        // It is replaced behind this read.
        assert_eq!(read(&store).await.unwrap(), "a");
        while requests(&server, LOGIN).await < 2 || store.turn.try_lock().is_err() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // The second token is not accepted, which is worth a third.
        assert_eq!(read(&store).await.unwrap(), "c");
        assert_eq!(requests(&server, LOGIN).await, 3);
    }

    #[tokio::test]
    async fn answers_are_classified_by_their_code() {
        for (status, code, inner, expected) in [
            (
                403,
                "Forbidden",
                Some("ForbiddenByRbac"),
                "permission_denied",
            ),
            (
                403,
                "Forbidden",
                Some("ForbiddenByFirewall"),
                "permission_denied",
            ),
            (403, "Forbidden", Some("SecretDisabled"), "not_found"),
            (404, "SecretNotFound", None, "not_found"),
            (404, "", None, "not_configured"),
            (401, "Unauthorized", None, "auth_failed"),
            (401, "", None, "auth_failed"),
            (403, "", None, "permission_denied"),
            (429, "Throttled", None, "throttled"),
            (500, "InternalError", None, "unreachable"),
            (302, "", None, "not_configured"),
        ] {
            let server = MockServer::builder().start().await;
            for _ in 0..2 {
                login(&server, "t", 3600).await;
            }
            secret(&server, "t", failure(status, code, inner)).await;
            let store = application(&server);
            assert_eq!(read(&store).await, Err(expected), "{status} {code}");
            let again = matches!(expected, "permission_denied" | "auth_failed");
            assert_eq!(requests(&server, LOGIN).await, 1 + usize::from(again));
        }
        let server = MockServer::builder().start().await;
        Mock::given(path(LOGIN))
            .respond_with(ResponseTemplate::new(401).set_body_json(json!({
                "error": "invalid_client", "error_codes": [7000215], "error_description": "canary"
            })))
            .mount(&server)
            .await;
        let store = application(&server);
        for _ in 0..3 {
            assert_eq!(read(&store).await, Err("auth_failed"));
        }
        assert_eq!(requests(&server, LOGIN).await, 1);
        let message = store.fetch("openai").await.unwrap_err().message;
        assert!(message.contains("AADSTS7000215"), "{message}");
    }

    #[tokio::test]
    async fn a_login_whose_answer_breaks_off_was_not_answered() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let _ = stream.read(&mut [0; 8192]).await;
            let answer = b"HTTP/1.1 200 OK\r\ncontent-length: 99\r\n\r\n{\"access";
            stream.write_all(answer).await.unwrap();
        });
        let config = serde_json::from_value(json!({"vault_url": url, "auth": {
            "type": "client_secret", "tenant_id": "t", "client_id": "a", "client_secret": "s"}}))
        .unwrap();
        let azure = Azure::new(&config, Some(url), Arc::new(|_| None)).unwrap();
        assert_eq!(read(&SignedIn::new(azure)).await, Err("unreachable"));
    }

    #[tokio::test]
    async fn the_gateways_own_identity_is_asked_for_a_vault_token() {
        let server = MockServer::builder().start().await;
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), "federated\n").unwrap();
        let token_file = file.path().to_str().unwrap().to_owned();
        let answer = |token: &str| {
            ResponseTemplate::new(200)
                .set_body_json(json!({"access_token": token, "expires_in": "3600"}))
        };
        Mock::given(path(LOGIN))
            .and(body_string_contains("client_assertion=federated"))
            .and(body_string_contains(
                "scope=https%3A%2F%2Fvault.azure.net%2F.default",
            ))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"access_token": "workload", "expires_in": 3600})),
            )
            .mount(&server)
            .await;
        Mock::given(path("/metadata/identity/oauth2/token"))
            .and(query_param("resource", "https://vault.azure.net"))
            .respond_with(answer("managed"))
            .mount(&server)
            .await;
        secret(&server, "workload", value("a")).await;
        secret(&server, "managed", value("b")).await;
        let chain = json!({"type": "default_chain"});
        // The login host is the vault's cloud's: the environment names none.
        let workload: EnvReader = Arc::new(move |name| match name {
            "AZURE_TENANT_ID" => Some("tenant".into()),
            "AZURE_CLIENT_ID" => Some("app".into()),
            "AZURE_FEDERATED_TOKEN_FILE" => Some(token_file.clone()),
            _ => None,
        });
        let store_of = |env| store(&server, chain.clone(), env);
        assert_eq!(read(&store_of(workload)).await.unwrap(), "a");
        let imds = server.uri();
        let managed: EnvReader = Arc::new(move |name| {
            (name == "AZURE_POD_IDENTITY_AUTHORITY_HOST").then(|| imds.clone())
        });
        assert_eq!(read(&store_of(managed)).await.unwrap(), "b");
    }

    #[tokio::test]
    async fn the_gateways_own_identity_is_not_sent_to_another_host() {
        let store = |url: &str, auth: Value| {
            let config = serde_json::from_value(json!({"vault_url": url, "auth": auth})).unwrap();
            connect(&config)
        };
        let own = || json!({"type": "default_chain"});
        for url in [
            "https://V.vault.azure.net/",
            "https://v.vault.azure.cn",
            "https://v.vault.usgovcloudapi.net:443",
        ] {
            assert!(store(url, own()).is_ok(), "{url}");
        }
        for url in [
            "http://127.0.0.1:1",
            "https://vault.example.com",
            "https://evilvault.azure.net",
            "https://v.vault.azure.net.example.com",
            "https://v.vault.azure.net@example.com",
            "https://example.com/v.vault.azure.net",
            "https://example.com#.vault.azure.net",
            "https://example.com\\.vault.azure.net",
        ] {
            let refused = store(url, own()).err().expect(url);
            assert_eq!(refused.class.as_str(), "not_configured", "{url}");
            assert!(refused.message.contains("default_chain"), "{refused:?}");
            let application = json!({"type": "client_secret", "tenant_id": "t",
                "client_id": "c", "client_secret": "s"});
            assert!(store(url, application).is_ok(), "{url}");
        }
    }

    #[test]
    fn the_cloud_follows_the_vaults_host() {
        for (url, scope, authority) in [
            (
                "https://v.vault.azure.net/",
                "https://vault.azure.net/.default",
                "https://login.microsoftonline.com",
            ),
            (
                "https://v.vault.azure.cn",
                "https://vault.azure.cn/.default",
                "https://login.chinacloudapi.cn",
            ),
            (
                "https://V.vault.usgovcloudapi.net",
                "https://vault.usgovcloudapi.net/.default",
                "https://login.microsoftonline.us",
            ),
        ] {
            assert_eq!(cloud(&Url::parse(url).unwrap()), (scope, authority));
        }
    }
}
