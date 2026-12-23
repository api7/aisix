//! Google Application Default Credentials from the gateway's own
//! environment, for `auth_type: default_chain`.
//!
//! 1. `GOOGLE_APPLICATION_CREDENTIALS` names a credential file: a
//!    service-account key (`type: service_account`, minted like a key
//!    stored on the Provider Key) or a workload identity federation
//!    configuration (`type: external_account`) whose subject token comes
//!    from a file or a URL.
//! 2. Otherwise the metadata server — Compute Engine, Cloud Run, and GKE
//!    Workload Identity, whose metadata server answers for the Kubernetes
//!    service account's bound Google identity. `GCE_METADATA_HOST` (or
//!    `GCE_METADATA_ROOT`) moves it, as in Google's client libraries.
//!
//! The file is re-read at every mint, so a rotated key or a refreshed
//! subject token is picked up when the cached token expires.
//!
//! # References
//!
//! - Application Default Credentials:
//!   <https://cloud.google.com/docs/authentication/application-default-credentials>
//! - Credential configuration for workload identity federation (AIP-4117):
//!   <https://google.aip.dev/auth/4117>
//! - STS token exchange: <https://cloud.google.com/iam/docs/reference/sts/rest/v1/TopLevel/token>
//! - Service account impersonation:
//!   <https://cloud.google.com/iam/docs/reference/credentials/rest/v1/projects.serviceAccounts/generateAccessToken>
//! - Metadata server access tokens:
//!   <https://cloud.google.com/compute/docs/access/authenticate-workloads#applications>

use std::collections::BTreeMap;
use std::sync::Arc;

use aisix_gateway::bridge::TokenIssuer;
use aisix_gateway::{credential_fingerprint, BridgeError};
use serde::Deserialize;

use crate::token_mint::{ServiceAccountKey, TokenMinter, TokenResponse, VERTEX_SCOPE};

/// Reads one environment variable; empty values read as unset.
pub(crate) type EnvReader = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

pub(crate) fn process_env() -> EnvReader {
    Arc::new(|name| std::env::var(name).ok().filter(|v| !v.is_empty()))
}

const DEFAULT_METADATA_HOST: &str = "metadata.google.internal";
const ISSUER: TokenIssuer = TokenIssuer::Vertex;
const PHASE: &str = ISSUER.mint_phase();
const DEFAULT_IMPERSONATION_LIFETIME_SECS: u64 = 3600;

fn credential_error(detail: impl std::fmt::Display) -> BridgeError {
    BridgeError::InvalidUpstreamCredentials(format!("vertex default_chain: {detail}"))
}

#[derive(Deserialize)]
struct ExternalAccount {
    audience: String,
    subject_token_type: String,
    token_url: String,
    credential_source: CredentialSource,
    #[serde(default)]
    service_account_impersonation_url: Option<String>,
    #[serde(default)]
    service_account_impersonation: Option<ImpersonationOptions>,
    #[serde(default)]
    client_id: Option<String>,
    #[serde(default)]
    client_secret: Option<String>,
}

#[derive(Deserialize)]
struct ImpersonationOptions {
    #[serde(default)]
    token_lifetime_seconds: Option<u64>,
}

#[derive(Deserialize)]
struct CredentialSource {
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    #[serde(default)]
    format: Option<SubjectTokenFormat>,
    #[serde(default)]
    environment_id: Option<String>,
    #[serde(default)]
    executable: Option<serde_json::Value>,
    #[serde(default)]
    certificate: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct SubjectTokenFormat {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    subject_token_field_name: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ImpersonatedToken {
    access_token: String,
    expire_time: String,
}

impl TokenMinter {
    /// A Google access token for Vertex AI from the gateway's environment.
    pub(crate) async fn get_default_chain_token(&self) -> Result<String, BridgeError> {
        match (self.env)("GOOGLE_APPLICATION_CREDENTIALS") {
            Some(path) => {
                let key = credential_fingerprint(&["adc_file", &path]);
                self.cached(key, self.mint_from_file(&path)).await
            }
            None => {
                let host = (self.env)("GCE_METADATA_HOST")
                    .or_else(|| (self.env)("GCE_METADATA_ROOT"))
                    .unwrap_or_else(|| DEFAULT_METADATA_HOST.to_string());
                let key = credential_fingerprint(&["metadata_server", &host]);
                self.cached(key, self.mint_from_metadata_server(&host))
                    .await
            }
        }
    }

    async fn mint_from_file(&self, path: &str) -> Result<(String, u64), BridgeError> {
        let raw = tokio::fs::read_to_string(path).await.map_err(|e| {
            credential_error(format_args!(
                "cannot read GOOGLE_APPLICATION_CREDENTIALS: {}",
                e.kind()
            ))
        })?;
        // Never quote serde's message: it can carry the file's contents.
        let value: serde_json::Value = serde_json::from_str(&raw).map_err(|_e| {
            credential_error("GOOGLE_APPLICATION_CREDENTIALS is not a JSON credential file")
        })?;
        match value.get("type").and_then(serde_json::Value::as_str) {
            Some("service_account") => {
                let sa: ServiceAccountKey = serde_json::from_value(value).map_err(|_e| {
                    credential_error(
                        "the service-account key file needs string fields type, \
                         private_key, client_email and token_uri",
                    )
                })?;
                sa.validate()?;
                self.mint(&sa).await
            }
            Some("external_account") => {
                let account: ExternalAccount = serde_json::from_value(value).map_err(|_e| {
                    credential_error(
                        "the external_account file needs audience, subject_token_type, \
                         token_url and credential_source",
                    )
                })?;
                self.mint_external_account(&account).await
            }
            Some(other) => Err(credential_error(format_args!(
                "credential file type {other:?} is not supported; use a \
                 service_account key or an external_account configuration"
            ))),
            None => Err(credential_error("the credential file has no `type`")),
        }
    }

    async fn mint_external_account(
        &self,
        account: &ExternalAccount,
    ) -> Result<(String, u64), BridgeError> {
        let subject_token = self.subject_token(&account.credential_source).await?;
        let mut sts = self.client.post(&account.token_url).form(&[
            (
                "grant_type",
                "urn:ietf:params:oauth:grant-type:token-exchange",
            ),
            ("audience", account.audience.as_str()),
            (
                "requested_token_type",
                "urn:ietf:params:oauth:token-type:access_token",
            ),
            ("scope", VERTEX_SCOPE),
            ("subject_token_type", account.subject_token_type.as_str()),
            ("subject_token", subject_token.as_str()),
        ]);
        if let Some(client_id) = &account.client_id {
            sts = sts.basic_auth(client_id, account.client_secret.as_deref());
        }
        let resp = sts
            .send()
            .await
            .map_err(|e| BridgeError::token_exchange_transport(PHASE, &e))?;
        if !resp.status().is_success() {
            return Err(BridgeError::token_exchange_rejected(ISSUER, resp).await);
        }
        let federated: TokenResponse = BridgeError::decode_token_exchange(PHASE, resp).await?;
        let Some(url) = &account.service_account_impersonation_url else {
            return Ok((federated.access_token, federated.expires_in));
        };
        let lifetime = account
            .service_account_impersonation
            .as_ref()
            .and_then(|o| o.token_lifetime_seconds)
            .unwrap_or(DEFAULT_IMPERSONATION_LIFETIME_SECS);
        let resp = self
            .client
            .post(url)
            .bearer_auth(&federated.access_token)
            .json(&serde_json::json!({
                "scope": [VERTEX_SCOPE],
                "lifetime": format!("{lifetime}s"),
            }))
            .send()
            .await
            .map_err(|e| BridgeError::token_exchange_transport(PHASE, &e))?;
        if !resp.status().is_success() {
            return Err(BridgeError::token_exchange_rejected(ISSUER, resp).await);
        }
        let token: ImpersonatedToken = BridgeError::decode_token_exchange(PHASE, resp).await?;
        let expires_in = chrono::DateTime::parse_from_rfc3339(&token.expire_time)
            .ok()
            .and_then(|at| {
                u64::try_from((at.with_timezone(&chrono::Utc) - chrono::Utc::now()).num_seconds())
                    .ok()
            })
            .unwrap_or(lifetime);
        Ok((token.access_token, expires_in))
    }

    async fn subject_token(&self, source: &CredentialSource) -> Result<String, BridgeError> {
        if source.environment_id.is_some()
            || source.executable.is_some()
            || source.certificate.is_some()
        {
            return Err(credential_error(
                "only file- and URL-sourced external_account credentials are supported",
            ));
        }
        let raw = match (&source.file, &source.url) {
            (Some(path), None) => tokio::fs::read_to_string(path).await.map_err(|e| {
                credential_error(format_args!(
                    "cannot read the credential_source file: {}",
                    e.kind()
                ))
            })?,
            (None, Some(url)) => {
                let mut req = self.client.get(url);
                for (name, value) in &source.headers {
                    req = req.header(name, value);
                }
                let resp = req
                    .send()
                    .await
                    .map_err(|e| BridgeError::token_exchange_transport(PHASE, &e))?;
                if !resp.status().is_success() {
                    return Err(BridgeError::token_exchange_rejected(ISSUER, resp).await);
                }
                resp.text()
                    .await
                    .map_err(|e| BridgeError::token_exchange_transport(PHASE, &e))?
            }
            _ => {
                return Err(credential_error(
                    "credential_source must set exactly one of file or url",
                ))
            }
        };
        let format = source.format.as_ref();
        let token = match format.and_then(|f| f.kind.as_deref()).unwrap_or("text") {
            "text" => raw.trim().to_string(),
            "json" => {
                let field = format
                    .and_then(|f| f.subject_token_field_name.as_deref())
                    .ok_or_else(|| {
                        credential_error(
                            "credential_source.format of type json needs subject_token_field_name",
                        )
                    })?;
                serde_json::from_str::<serde_json::Value>(&raw)
                    .ok()
                    .and_then(|v| v.get(field)?.as_str().map(str::to_owned))
                    .ok_or_else(|| {
                        credential_error(format_args!(
                            "the subject token has no string field {field:?}"
                        ))
                    })?
            }
            other => {
                return Err(credential_error(format_args!(
                    "credential_source.format type {other:?} is not text or json"
                )))
            }
        };
        if token.is_empty() {
            return Err(credential_error("the subject token is empty"));
        }
        Ok(token)
    }

    async fn mint_from_metadata_server(&self, host: &str) -> Result<(String, u64), BridgeError> {
        let url = format!(
            "http://{}/computeMetadata/v1/instance/service-accounts/default/token",
            host.trim_end_matches('/')
        );
        let resp = self
            .direct_client
            .get(&url)
            .query(&[("scopes", VERTEX_SCOPE)])
            .header("Metadata-Flavor", "Google")
            .send()
            .await
            .map_err(|e| BridgeError::token_exchange_transport(PHASE, &e))?;
        if !resp.status().is_success() {
            return Err(BridgeError::token_exchange_rejected(ISSUER, resp).await);
        }
        let parsed: TokenResponse = BridgeError::decode_token_exchange(PHASE, resp).await?;
        Ok((parsed.access_token, parsed.expires_in))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use wiremock::matchers::{body_string_contains, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn minter(pairs: &[(&str, &str)]) -> TokenMinter {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let mut m = TokenMinter::new(reqwest::Client::new());
        m.env = Arc::new(move |name| map.get(name).cloned());
        m
    }

    #[tokio::test]
    async fn without_a_credential_file_the_metadata_server_mints_once_per_lifetime() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path(
                "/computeMetadata/v1/instance/service-accounts/default/token",
            ))
            .and(header("Metadata-Flavor", "Google"))
            .and(query_param("scopes", VERTEX_SCOPE))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "gce-token", "expires_in": 3599, "token_type": "Bearer"
            })))
            .expect(1)
            .mount(&server)
            .await;
        let host = server.uri().trim_start_matches("http://").to_string();
        let m = minter(&[("GCE_METADATA_HOST", &host)]);
        for _ in 0..2 {
            assert_eq!(m.get_default_chain_token().await.unwrap(), "gce-token");
        }
    }

    #[tokio::test]
    async fn an_external_account_file_exchanges_the_subject_token_then_impersonates() {
        let server = MockServer::start().await;
        let dir = tempfile::tempdir().unwrap();
        let subject = dir.path().join("oidc");
        std::fs::write(&subject, r#"{"id_token":"oidc-subject"}"#).unwrap();
        let config = dir.path().join("adc.json");
        std::fs::write(
            &config,
            serde_json::json!({
                "type": "external_account",
                "audience": "//iam.googleapis.com/projects/1/locations/global/workloadIdentityPools/p/providers/q",
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "token_url": format!("{}/v1/token", server.uri()),
                "service_account_impersonation_url": format!(
                    "{}/v1/projects/-/serviceAccounts/sa@p.iam.gserviceaccount.com:generateAccessToken",
                    server.uri()
                ),
                "credential_source": {
                    "file": subject,
                    "format": {"type": "json", "subject_token_field_name": "id_token"}
                }
            })
            .to_string(),
        )
        .unwrap();
        Mock::given(method("POST"))
            .and(path("/v1/token"))
            .and(body_string_contains("subject_token=oidc-subject"))
            .and(body_string_contains(
                "grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Atoken-exchange",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "federated", "expires_in": 3600,
                "issued_token_type": "urn:ietf:params:oauth:token-type:access_token",
                "token_type": "Bearer"
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path(
                "/v1/projects/-/serviceAccounts/sa@p.iam.gserviceaccount.com:generateAccessToken",
            ))
            .and(header("authorization", "Bearer federated"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "accessToken": "impersonated",
                "expireTime": (chrono::Utc::now() + chrono::Duration::hours(1)).to_rfc3339()
            })))
            .expect(1)
            .mount(&server)
            .await;
        let m = minter(&[("GOOGLE_APPLICATION_CREDENTIALS", config.to_str().unwrap())]);
        assert_eq!(m.get_default_chain_token().await.unwrap(), "impersonated");
    }

    #[tokio::test]
    async fn unsupported_credential_files_fail_with_a_named_reason() {
        let dir = tempfile::tempdir().unwrap();
        for (body, needle) in [
            (
                serde_json::json!({"type": "authorized_user", "refresh_token": "SECRET-MARKER"}),
                "\"authorized_user\" is not supported",
            ),
            (
                serde_json::json!({
                    "type": "external_account", "audience": "a",
                    "subject_token_type": "t", "token_url": "http://127.0.0.1:1",
                    "credential_source": {"environment_id": "aws1"}
                }),
                "only file- and URL-sourced",
            ),
        ] {
            let file = dir.path().join("c.json");
            std::fs::write(&file, body.to_string()).unwrap();
            let m = minter(&[("GOOGLE_APPLICATION_CREDENTIALS", file.to_str().unwrap())]);
            match m.get_default_chain_token().await.unwrap_err() {
                BridgeError::InvalidUpstreamCredentials(msg) => {
                    assert!(msg.contains(needle), "{msg}");
                    assert!(!msg.contains("SECRET-MARKER"));
                }
                other => panic!("{other:?}"),
            }
        }
    }
}
