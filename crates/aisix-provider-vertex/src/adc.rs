//! Google Application Default Credentials from the gateway's own
//! environment, for `auth_type: default_chain`. The chain and the
//! credential file types follow Google's auth libraries:
//!
//! 1. `GOOGLE_APPLICATION_CREDENTIALS` names a credential file. A named
//!    file that cannot be read is an error, not a fall-through.
//! 2. Otherwise the gcloud well-known file,
//!    `application_default_credentials.json` under `CLOUDSDK_CONFIG`, or
//!    under `~/.config/gcloud` when that is unset — when it exists.
//! 3. Otherwise the metadata server: Compute Engine, Cloud Run, and GKE
//!    Workload Identity, whose metadata server answers for the Kubernetes
//!    service account's bound Google identity. `GCE_METADATA_HOST` (or
//!    `GCE_METADATA_ROOT`) moves it.
//!
//! A credential file is one of:
//!
//! - `service_account` — a service-account key, minted like a key stored
//!   on the Provider Key;
//! - `authorized_user` — a user's refresh token (`gcloud auth
//!   application-default login`);
//! - `external_account` — workload identity federation; see
//!   [`crate::adc_external`] for its credential sources;
//! - `external_account_authorized_user` — a workforce identity user's
//!   refresh token;
//! - `impersonated_service_account` — one of the above, exchanged for a
//!   service account's token.
//!
//! The file is re-read at every mint, so a rotated key or a refreshed
//! subject token is picked up when the cached token expires.
//!
//! # References
//!
//! - Application Default Credentials:
//!   <https://cloud.google.com/docs/authentication/application-default-credentials>
//! - Refresh-token grant: <https://developers.google.com/identity/protocols/oauth2/web-server#offline>
//! - Service account impersonation:
//!   <https://cloud.google.com/iam/docs/reference/credentials/rest/v1/projects.serviceAccounts/generateAccessToken>
//! - Metadata server access tokens:
//!   <https://cloud.google.com/compute/docs/access/authenticate-workloads#applications>

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use aisix_gateway::bridge::TokenIssuer;
use aisix_gateway::token_cache::MINT_TIMEOUT;
use aisix_gateway::{credential_fingerprint, BridgeError};
use serde::Deserialize;

use crate::token_mint::{ServiceAccountKey, TokenMinter, TokenResponse, VERTEX_SCOPE};

/// Reads one environment variable; empty values read as unset.
pub type EnvReader = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// The gateway's own environment.
pub fn process_env() -> EnvReader {
    Arc::new(|name| std::env::var(name).ok().filter(|v| !v.is_empty()))
}

/// `(access_token, expires_in seconds)`.
pub(crate) type Minted = Result<(String, u64), BridgeError>;

const DEFAULT_METADATA_HOST: &str = "metadata.google.internal";
const DEFAULT_TOKEN_URI: &str = "https://oauth2.googleapis.com/token";
const WELL_KNOWN_FILE: &str = "application_default_credentials.json";
pub(crate) const ISSUER: TokenIssuer = TokenIssuer::Vertex;
pub(crate) const PHASE: &str = ISSUER.mint_phase();
pub(crate) const DEFAULT_IMPERSONATION_LIFETIME_SECS: u64 = 3600;

pub(crate) fn credential_error(detail: impl std::fmt::Display) -> BridgeError {
    BridgeError::InvalidUpstreamCredentials(format!("vertex default_chain: {detail}"))
}

/// Never quote serde's message: it can carry the file's secret contents.
pub(crate) fn parse_file<T: serde::de::DeserializeOwned>(
    value: serde_json::Value,
    what: &str,
    shape: &str,
) -> Result<T, BridgeError> {
    serde_json::from_value(value)
        .map_err(|_e| credential_error(format_args!("the {what} file needs {shape}")))
}

#[derive(Deserialize)]
struct AuthorizedUser {
    client_id: String,
    client_secret: String,
    refresh_token: String,
    #[serde(default)]
    token_uri: Option<String>,
}

#[derive(Deserialize)]
struct ExternalAccountAuthorizedUser {
    token_url: String,
    refresh_token: String,
    #[serde(default)]
    client_id: Option<String>,
    #[serde(default)]
    client_secret: Option<String>,
}

#[derive(Deserialize)]
struct ImpersonatedServiceAccount {
    service_account_impersonation_url: String,
    source_credentials: serde_json::Value,
    #[serde(default)]
    delegates: Vec<String>,
}

/// The bound on a mint from a credential file: one naming an executable
/// source may run it for up to its own `timeout_millis` before the token
/// exchange starts. Any other file's mint keeps the ordinary bound.
const FILE_MINT_TIMEOUT: std::time::Duration = MINT_TIMEOUT.saturating_add(
    std::time::Duration::from_millis(*crate::adc_external::EXECUTABLE_TIMEOUT_RANGE_MS.end()),
);

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ImpersonatedToken {
    access_token: String,
    expire_time: String,
}

/// Where the chain found a credential.
#[derive(Clone)]
enum Source {
    File(String),
    MetadataServer(String),
}

impl TokenMinter {
    /// A Google access token from the gateway's environment.
    pub(crate) async fn get_default_chain_token(&self) -> Result<String, BridgeError> {
        let source = self.source().await;
        let (key, budget) = match &source {
            Source::File(path) => (["adc_file", path], FILE_MINT_TIMEOUT),
            Source::MetadataServer(host) => (["metadata_server", host], MINT_TIMEOUT),
        };
        self.cache
            .get(credential_fingerprint(&key), budget, || {
                let (minter, source) = (self.clone(), source.clone());
                async move { minter.mint_from(&source).await }
            })
            .await
    }

    /// [`Self::get_default_chain_token`] past the cache.
    pub(crate) async fn mint_default_chain(&self) -> Minted {
        self.mint_from(&self.source().await).await
    }

    /// The bound on [`Self::mint_default_chain`] when a file decides it.
    pub(crate) async fn file_time_limit(&self) -> Option<std::time::Duration> {
        matches!(self.source().await, Source::File(_)).then_some(FILE_MINT_TIMEOUT)
    }

    async fn source(&self) -> Source {
        let file = match (self.env)("GOOGLE_APPLICATION_CREDENTIALS") {
            Some(path) => Some(path),
            None => self.well_known_file().await,
        };
        match file {
            Some(path) => Source::File(path),
            None => Source::MetadataServer(
                (self.env)("GCE_METADATA_HOST")
                    .or_else(|| (self.env)("GCE_METADATA_ROOT"))
                    .unwrap_or_else(|| DEFAULT_METADATA_HOST.to_string()),
            ),
        }
    }

    async fn mint_from(&self, source: &Source) -> Minted {
        match source {
            Source::File(path) => self.mint_from_file(path).await,
            Source::MetadataServer(host) => self.mint_from_metadata_server(host).await,
        }
    }

    async fn well_known_file(&self) -> Option<String> {
        let dir = match (self.env)("CLOUDSDK_CONFIG") {
            Some(dir) => std::path::PathBuf::from(dir),
            None => std::path::PathBuf::from((self.env)("HOME")?)
                .join(".config")
                .join("gcloud"),
        };
        let path = dir.join(WELL_KNOWN_FILE);
        tokio::fs::try_exists(&path)
            .await
            .unwrap_or(false)
            .then(|| path.to_string_lossy().into_owned())
    }

    async fn mint_from_file(&self, path: &str) -> Minted {
        let raw = tokio::fs::read_to_string(path).await.map_err(|e| {
            credential_error(format_args!(
                "cannot read the credential file: {}",
                e.kind()
            ))
        })?;
        let value: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|_e| credential_error("the credential file is not JSON"))?;
        if runs_an_executable(&value) {
            self.mint_credential(value).await
        } else {
            aisix_gateway::token_cache::within(MINT_TIMEOUT, self.mint_credential(value)).await
        }
    }

    /// A token for the credential `value` holds, by its `type`.
    fn mint_credential(
        &self,
        value: serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = Minted> + Send + '_>> {
        Box::pin(async move {
            let kind = value
                .get("type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_string();
            match kind.as_str() {
                "service_account" => {
                    let sa: ServiceAccountKey = parse_file(
                        value,
                        "service-account key",
                        "string fields type, private_key, client_email and token_uri",
                    )?;
                    sa.validate()?;
                    self.mint(&sa).await
                }
                "authorized_user" => {
                    let user: AuthorizedUser = parse_file(
                        value,
                        "authorized_user",
                        "client_id, client_secret and refresh_token",
                    )?;
                    let uri = user.token_uri.as_deref().unwrap_or(DEFAULT_TOKEN_URI);
                    let req = self.client.post(uri).form(&[
                        ("grant_type", "refresh_token"),
                        ("client_id", user.client_id.as_str()),
                        ("client_secret", user.client_secret.as_str()),
                        ("refresh_token", user.refresh_token.as_str()),
                        ("scope", VERTEX_SCOPE),
                    ]);
                    token_exchange(req).await
                }
                "external_account_authorized_user" => {
                    let user: ExternalAccountAuthorizedUser = parse_file(
                        value,
                        "external_account_authorized_user",
                        "token_url and refresh_token",
                    )?;
                    let mut req = self.client.post(&user.token_url).form(&[
                        ("grant_type", "refresh_token"),
                        ("refresh_token", user.refresh_token.as_str()),
                    ]);
                    if let Some(id) = &user.client_id {
                        req = req.basic_auth(id, user.client_secret.as_deref());
                    }
                    token_exchange(req).await
                }
                "external_account" => self.mint_external_account(value).await,
                "impersonated_service_account" => {
                    let account: ImpersonatedServiceAccount = parse_file(
                        value,
                        "impersonated_service_account",
                        "service_account_impersonation_url and source_credentials",
                    )?;
                    if account
                        .source_credentials
                        .get("type")
                        .and_then(|t| t.as_str())
                        == Some("impersonated_service_account")
                    {
                        return Err(credential_error(
                            "source_credentials cannot itself be impersonated_service_account",
                        ));
                    }
                    let (source, _) = self.mint_credential(account.source_credentials).await?;
                    impersonate(
                        &self.client,
                        &account.service_account_impersonation_url,
                        &source,
                        &account.delegates,
                        DEFAULT_IMPERSONATION_LIFETIME_SECS,
                    )
                    .await
                }
                "" => Err(credential_error("the credential file has no `type`")),
                other => Err(credential_error(format_args!(
                    "credential file type {other:?} is not supported"
                ))),
            }
        })
    }

    async fn mint_from_metadata_server(&self, host: &str) -> Minted {
        let url = format!(
            "http://{}/computeMetadata/v1/instance/service-accounts/default/token",
            host.trim_end_matches('/')
        );
        let req = self
            .direct_client
            .get(&url)
            .query(&[("scopes", VERTEX_SCOPE)])
            .header("Metadata-Flavor", "Google");
        token_exchange(req).await
    }
}

/// Whether minting `credential` runs an executable source, directly or as
/// the source credential of an impersonated service account.
fn runs_an_executable(credential: &serde_json::Value) -> bool {
    credential
        .pointer("/credential_source/executable")
        .is_some_and(|e| !e.is_null())
        || credential
            .get("source_credentials")
            .is_some_and(runs_an_executable)
}

/// Send a token request and read `{access_token, expires_in}`.
pub(crate) async fn token_exchange(req: reqwest::RequestBuilder) -> Minted {
    let resp = BridgeError::send_token_exchange(PHASE, req).await?;
    if !resp.status().is_success() {
        return Err(BridgeError::token_exchange_rejected(ISSUER, resp).await);
    }
    let parsed: TokenResponse = BridgeError::decode_token_exchange(PHASE, resp).await?;
    Ok((parsed.access_token, parsed.expires_in))
}

/// Exchange `source_token` for a service account's token through IAM
/// Credentials `generateAccessToken`.
pub(crate) async fn impersonate(
    client: &reqwest::Client,
    endpoint: &str,
    source_token: &str,
    delegates: &[String],
    lifetime_secs: u64,
) -> Minted {
    let mut body = serde_json::json!({
        "scope": [VERTEX_SCOPE],
        "lifetime": format!("{lifetime_secs}s"),
    });
    if !delegates.is_empty() {
        body["delegates"] = serde_json::json!(delegates);
    }
    let body = aisix_gateway::json_body(&body).map_err(|e| {
        credential_error(format_args!("cannot encode the impersonation request: {e}"))
    })?;
    let resp = BridgeError::send_token_exchange(
        PHASE,
        client
            .post(endpoint)
            .bearer_auth(source_token)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body),
    )
    .await?;
    if !resp.status().is_success() {
        return Err(BridgeError::token_exchange_rejected(ISSUER, resp).await);
    }
    let token: ImpersonatedToken = BridgeError::decode_token_exchange(PHASE, resp).await?;
    let expires_in = chrono::DateTime::parse_from_rfc3339(&token.expire_time)
        .ok()
        .and_then(|at| {
            u64::try_from((at.with_timezone(&chrono::Utc) - chrono::Utc::now()).num_seconds()).ok()
        })
        .unwrap_or(lifetime_secs);
    Ok((token.access_token, expires_in))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::HashMap;
    use wiremock::matchers::{body_string_contains, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    pub(crate) fn minter(pairs: &[(&str, &str)]) -> TokenMinter {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let mut m = TokenMinter::new(reqwest::Client::new());
        m.env = Arc::new(move |name| map.get(name).cloned());
        m
    }

    pub(crate) fn token_reply(token: &str) -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "access_token": token, "expires_in": 3600, "token_type": "Bearer"
        }))
    }

    #[tokio::test]
    async fn without_a_credential_file_the_metadata_server_mints_once_for_concurrent_and_later_calls(
    ) {
        let server = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path(
                "/computeMetadata/v1/instance/service-accounts/default/token",
            ))
            .and(header("Metadata-Flavor", "Google"))
            .and(query_param("scopes", VERTEX_SCOPE))
            .respond_with(token_reply("gce-token").set_delay(std::time::Duration::from_millis(200)))
            .expect(1)
            .mount(&server)
            .await;
        let host = server.uri().trim_start_matches("http://").to_string();
        let empty = tempfile::tempdir().unwrap();
        let m = minter(&[
            ("GCE_METADATA_HOST", &host),
            ("CLOUDSDK_CONFIG", empty.path().to_str().unwrap()),
        ]);
        // Requests that miss the cache together share one mint.
        let (a, b, c) = tokio::join!(
            m.get_default_chain_token(),
            m.get_default_chain_token(),
            m.get_default_chain_token()
        );
        for token in [a, b, c] {
            assert_eq!(token.unwrap(), "gce-token");
        }
        assert_eq!(m.get_default_chain_token().await.unwrap(), "gce-token");
    }

    #[tokio::test]
    async fn the_gcloud_well_known_file_refreshes_an_authorized_user() {
        let server = MockServer::builder().start().await;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join(WELL_KNOWN_FILE),
            serde_json::json!({
                "type": "authorized_user", "client_id": "cid", "client_secret": "csecret",
                "refresh_token": "rt-1", "token_uri": format!("{}/token", server.uri())
            })
            .to_string(),
        )
        .unwrap();
        Mock::given(method("POST"))
            .and(path("/token"))
            .and(body_string_contains("grant_type=refresh_token"))
            .and(body_string_contains("refresh_token=rt-1"))
            .and(body_string_contains("client_secret=csecret"))
            .respond_with(token_reply("user-token"))
            .expect(1)
            .mount(&server)
            .await;
        let m = minter(&[("CLOUDSDK_CONFIG", dir.path().to_str().unwrap())]);
        assert_eq!(m.get_default_chain_token().await.unwrap(), "user-token");
    }

    #[tokio::test]
    async fn an_impersonated_service_account_file_exchanges_its_source_token() {
        let server = MockServer::builder().start().await;
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("impersonated.json");
        std::fs::write(
            &file,
            serde_json::json!({
                "type": "impersonated_service_account",
                "service_account_impersonation_url": format!(
                    "{}/v1/projects/-/serviceAccounts/sa@p.iam.gserviceaccount.com:generateAccessToken",
                    server.uri()
                ),
                "delegates": ["d@p.iam.gserviceaccount.com"],
                "source_credentials": {
                    "type": "authorized_user", "client_id": "c", "client_secret": "s",
                    "refresh_token": "rt", "token_uri": format!("{}/token", server.uri())
                }
            })
            .to_string(),
        )
        .unwrap();
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(token_reply("source"))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path(
                "/v1/projects/-/serviceAccounts/sa@p.iam.gserviceaccount.com:generateAccessToken",
            ))
            .and(header("authorization", "Bearer source"))
            .and(body_string_contains("d@p.iam.gserviceaccount.com"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "accessToken": "impersonated",
                "expireTime": (chrono::Utc::now() + chrono::Duration::hours(1)).to_rfc3339()
            })))
            .expect(1)
            .mount(&server)
            .await;
        let m = minter(&[("GOOGLE_APPLICATION_CREDENTIALS", file.to_str().unwrap())]);
        assert_eq!(m.get_default_chain_token().await.unwrap(), "impersonated");
    }

    #[tokio::test]
    async fn unsupported_or_unreadable_credential_files_fail_with_a_named_reason() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("c.json");
        std::fs::write(
            &file,
            serde_json::json!({"type": "gdch_service_account", "private_key": "SECRET-MARKER"})
                .to_string(),
        )
        .unwrap();
        let missing = dir.path().join("missing.json");
        for (path, needle) in [
            (
                file.to_str().unwrap(),
                "\"gdch_service_account\" is not supported",
            ),
            (missing.to_str().unwrap(), "cannot read the credential file"),
        ] {
            let m = minter(&[("GOOGLE_APPLICATION_CREDENTIALS", path)]);
            match m.get_default_chain_token().await.unwrap_err() {
                BridgeError::InvalidUpstreamCredentials(msg) => {
                    assert!(msg.contains(needle), "{msg}");
                    assert!(!msg.contains("SECRET-MARKER"));
                }
                other => panic!("{other:?}"),
            }
        }
    }

    /// A credential file without an executable source keeps the ordinary
    /// mint bound, whatever kind of file it is.
    #[tokio::test(start_paused = true)]
    async fn a_credential_file_without_an_executable_is_bounded_like_any_mint() {
        // Accepts connections and never answers.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let stalled = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((sock, _)) = listener.accept().await {
                held.push(sock);
            }
        });
        let dir = tempfile::tempdir().unwrap();
        for (name, credential) in [
            (
                "url-sourced external_account",
                serde_json::json!({
                    "type": "external_account",
                    "audience": "aud",
                    "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                    "token_url": format!("{stalled}/v1/token"),
                    "credential_source": {"url": format!("{stalled}/subject")}
                }),
            ),
            (
                "authorized_user",
                serde_json::json!({
                    "type": "authorized_user",
                    "client_id": "c",
                    "client_secret": "s",
                    "refresh_token": "r",
                    "token_uri": format!("{stalled}/token")
                }),
            ),
        ] {
            let file = dir.path().join(format!("{}.json", name.len()));
            std::fs::write(&file, credential.to_string()).unwrap();
            let m = minter(&[("GOOGLE_APPLICATION_CREDENTIALS", file.to_str().unwrap())]);
            let started = tokio::time::Instant::now();
            let err = m.get_default_chain_token().await.unwrap_err().to_string();
            assert!(err.contains("did not finish within 30s"), "{name}: {err}");
            assert_eq!(
                started.elapsed().as_secs(),
                MINT_TIMEOUT.as_secs(),
                "{name}"
            );
        }
    }
}
