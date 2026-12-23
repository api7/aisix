//! Microsoft Entra tokens from the gateway's own environment, for
//! `auth_type: default_chain`.
//!
//! The first configured source wins, in the order the Azure Identity
//! libraries' default chain uses for deployed workloads:
//!
//! 1. Environment client credentials: `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`
//!    and `AZURE_CLIENT_SECRET` — the client credentials grant.
//! 2. Workload identity: `AZURE_FEDERATED_TOKEN_FILE` with
//!    `AZURE_TENANT_ID` and `AZURE_CLIENT_ID` (what the AKS workload
//!    identity webhook injects) — the client credentials grant with the
//!    file's token as a client assertion, re-read at every mint because
//!    the kubelet rotates it.
//! 3. Managed identity, the Provider Key's `client_id` selecting a
//!    user-assigned identity, else `AZURE_CLIENT_ID`, else the
//!    system-assigned one; asked from the App Service / Container Apps
//!    endpoint when `IDENTITY_ENDPOINT` and `IDENTITY_HEADER` are set
//!    (and `IDENTITY_SERVER_THUMBPRINT`, which marks Service Fabric, is
//!    not), else from the instance metadata service.
//!
//! A source is chosen by whether it is configured, never by whether an
//! earlier one failed: a configured source that cannot mint is an error.
//! Developer-tool credentials (Azure CLI and similar) are not consulted.
//!
//! `AZURE_AUTHORITY_HOST` moves the token endpoint of sources 1 and 2 (a
//! national cloud) and `AZURE_POD_IDENTITY_AUTHORITY_HOST` the instance
//! metadata endpoint, as in the Azure Identity libraries.
//!
//! # References
//!
//! - Client credentials with a federated assertion:
//!   <https://learn.microsoft.com/en-us/entra/identity-platform/v2-oauth2-client-creds-grant-flow#third-case-access-token-request-with-a-federated-credential>
//! - AKS workload identity environment:
//!   <https://learn.microsoft.com/en-us/azure/aks/workload-identity-overview>
//! - Managed identity token from IMDS:
//!   <https://learn.microsoft.com/en-us/entra/identity/managed-identities-azure-resources/how-to-use-vm-token>
//! - Managed identity token on App Service and Container Apps:
//!   <https://learn.microsoft.com/en-us/azure/app-service/overview-managed-identity#rest-endpoint-reference>

use std::sync::Arc;

use aisix_gateway::bridge::TokenIssuer;
use aisix_gateway::{credential_fingerprint, BridgeError};
use serde::Deserialize;

use crate::aad_token_mint::{AadCredentials, TokenMinter, TokenResponse, AZURE_OPENAI_SCOPE};

/// Reads one environment variable; empty values read as unset.
pub(crate) type EnvReader = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

pub(crate) fn process_env() -> EnvReader {
    Arc::new(|name| std::env::var(name).ok().filter(|v| !v.is_empty()))
}

const DEFAULT_AUTHORITY: &str = "https://login.microsoftonline.com";
const DEFAULT_IMDS: &str = "http://169.254.169.254";
/// The managed-identity token resource is the scope without `/.default`.
const AZURE_OPENAI_RESOURCE: &str = "https://cognitiveservices.azure.com";

#[derive(Debug, PartialEq, Eq)]
enum Source {
    ClientSecret(AadCredentials),
    WorkloadIdentity {
        tenant_id: String,
        client_id: String,
        token_file: String,
        authority: String,
    },
    ManagedIdentity {
        client_id: Option<String>,
        endpoint: String,
    },
    AppServiceIdentity {
        client_id: Option<String>,
        endpoint: String,
        secret: String,
    },
}

fn select_source(env: &EnvReader, client_id: Option<&str>) -> Source {
    let tenant = env("AZURE_TENANT_ID");
    let env_client = env("AZURE_CLIENT_ID");
    let authority = env("AZURE_AUTHORITY_HOST");
    if let (Some(tenant_id), Some(client), Some(secret)) =
        (&tenant, &env_client, env("AZURE_CLIENT_SECRET"))
    {
        return Source::ClientSecret(AadCredentials {
            tenant_id: tenant_id.clone(),
            client_id: client.clone(),
            client_secret: secret,
            authority_host: authority,
        });
    }
    if let (Some(tenant_id), Some(client), Some(token_file)) =
        (&tenant, &env_client, env("AZURE_FEDERATED_TOKEN_FILE"))
    {
        return Source::WorkloadIdentity {
            tenant_id: tenant_id.clone(),
            client_id: client.clone(),
            token_file,
            authority: authority.unwrap_or_else(|| DEFAULT_AUTHORITY.to_string()),
        };
    }
    let client_id = client_id.map(str::to_owned).or(env_client);
    if let (Some(endpoint), Some(secret), None) = (
        env("IDENTITY_ENDPOINT"),
        env("IDENTITY_HEADER"),
        env("IDENTITY_SERVER_THUMBPRINT"),
    ) {
        return Source::AppServiceIdentity {
            client_id,
            endpoint,
            secret,
        };
    }
    Source::ManagedIdentity {
        client_id,
        endpoint: env("AZURE_POD_IDENTITY_AUTHORITY_HOST")
            .unwrap_or_else(|| DEFAULT_IMDS.to_string()),
    }
}

/// The App Service answer carries only the absolute expiry, as a string.
#[derive(Deserialize)]
struct AppServiceTokenResponse {
    access_token: String,
    #[serde(deserialize_with = "number_or_string")]
    expires_on: u64,
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The managed-identity answer carries `expires_in` as a string.
#[derive(Deserialize)]
struct ImdsTokenResponse {
    access_token: String,
    #[serde(deserialize_with = "number_or_string")]
    expires_in: u64,
    /// Absolute expiry in Unix seconds. IMDS may hand out a token it
    /// cached earlier, whose `expires_in` counts from issuance.
    #[serde(default, deserialize_with = "optional_number_or_string")]
    expires_on: Option<u64>,
}

fn optional_number_or_string<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<u64>, D::Error> {
    number_or_string(d).map(Some)
}

fn number_or_string<'de, D: serde::Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Either {
        Number(u64),
        Text(String),
    }
    match Either::deserialize(d)? {
        Either::Number(n) => Ok(n),
        Either::Text(s) => s.trim().parse().map_err(serde::de::Error::custom),
    }
}

impl TokenMinter {
    /// An Entra token for Azure OpenAI from the gateway's environment.
    pub(crate) async fn get_default_chain_token(
        &self,
        client_id: Option<&str>,
    ) -> Result<String, BridgeError> {
        match select_source(&self.env, client_id) {
            Source::ClientSecret(creds) => self.get_token(&creds).await,
            Source::WorkloadIdentity {
                tenant_id,
                client_id,
                token_file,
                authority,
            } => {
                let key = credential_fingerprint(&[
                    "workload_identity",
                    &tenant_id,
                    &client_id,
                    &token_file,
                    &authority,
                ]);
                self.cached(
                    key,
                    self.mint_workload_identity(&tenant_id, &client_id, &token_file, &authority),
                )
                .await
            }
            Source::ManagedIdentity {
                client_id,
                endpoint,
            } => {
                let key = credential_fingerprint(&[
                    "managed_identity",
                    client_id.as_deref().unwrap_or(""),
                    &endpoint,
                ]);
                self.cached(
                    key,
                    self.mint_managed_identity(client_id.as_deref(), &endpoint),
                )
                .await
            }
            Source::AppServiceIdentity {
                client_id,
                endpoint,
                secret,
            } => {
                let key = credential_fingerprint(&[
                    "app_service_identity",
                    client_id.as_deref().unwrap_or(""),
                    &endpoint,
                    &secret,
                ]);
                self.cached(
                    key,
                    self.mint_app_service_identity(client_id.as_deref(), &endpoint, &secret),
                )
                .await
            }
        }
    }

    async fn mint_app_service_identity(
        &self,
        client_id: Option<&str>,
        endpoint: &str,
        secret: &str,
    ) -> Result<(String, u64), BridgeError> {
        const ISSUER: TokenIssuer = TokenIssuer::AzureAad;
        const PHASE: &str = ISSUER.mint_phase();
        let mut query = vec![
            ("api-version", "2019-08-01"),
            ("resource", AZURE_OPENAI_RESOURCE),
        ];
        if let Some(id) = client_id {
            query.push(("client_id", id));
        }
        let resp = self
            .direct_client
            .get(endpoint)
            .header("X-IDENTITY-HEADER", secret)
            .query(&query)
            .send()
            .await
            .map_err(|e| BridgeError::token_exchange_transport(PHASE, &e))?;
        if !resp.status().is_success() {
            return Err(BridgeError::token_exchange_rejected(ISSUER, resp).await);
        }
        let parsed: AppServiceTokenResponse =
            BridgeError::decode_token_exchange(PHASE, resp).await?;
        Ok((
            parsed.access_token,
            parsed.expires_on.saturating_sub(unix_now()),
        ))
    }

    async fn mint_workload_identity(
        &self,
        tenant_id: &str,
        client_id: &str,
        token_file: &str,
        authority: &str,
    ) -> Result<(String, u64), BridgeError> {
        const ISSUER: TokenIssuer = TokenIssuer::AzureAad;
        const PHASE: &str = ISSUER.mint_phase();
        let creds = AadCredentials {
            tenant_id: tenant_id.to_string(),
            client_id: client_id.to_string(),
            client_secret: "-".to_string(),
            authority_host: Some(authority.to_string()),
        };
        creds.validate()?;
        let assertion = tokio::fs::read_to_string(token_file).await.map_err(|e| {
            BridgeError::InvalidUpstreamCredentials(format!(
                "azure default_chain: cannot read AZURE_FEDERATED_TOKEN_FILE: {}",
                e.kind()
            ))
        })?;
        let endpoint = format!(
            "{}/{tenant_id}/oauth2/v2.0/token",
            authority.trim().trim_end_matches('/')
        );
        let resp = self
            .client
            .post(&endpoint)
            .form(&[
                ("grant_type", "client_credentials"),
                ("client_id", client_id),
                (
                    "client_assertion_type",
                    "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
                ),
                ("client_assertion", assertion.trim()),
                ("scope", AZURE_OPENAI_SCOPE),
            ])
            .send()
            .await
            .map_err(|e| BridgeError::token_exchange_transport(PHASE, &e))?;
        if !resp.status().is_success() {
            return Err(BridgeError::token_exchange_rejected(ISSUER, resp).await);
        }
        let parsed: TokenResponse = BridgeError::decode_token_exchange(PHASE, resp).await?;
        Ok((parsed.access_token, parsed.expires_in))
    }

    async fn mint_managed_identity(
        &self,
        client_id: Option<&str>,
        endpoint: &str,
    ) -> Result<(String, u64), BridgeError> {
        const ISSUER: TokenIssuer = TokenIssuer::AzureAad;
        const PHASE: &str = ISSUER.mint_phase();
        let url = format!(
            "{}/metadata/identity/oauth2/token",
            endpoint.trim_end_matches('/')
        );
        let mut query = vec![
            ("api-version", "2018-02-01"),
            ("resource", AZURE_OPENAI_RESOURCE),
        ];
        if let Some(id) = client_id {
            query.push(("client_id", id));
        }
        let resp = self
            .direct_client
            .get(&url)
            .header("Metadata", "true")
            .query(&query)
            .send()
            .await
            .map_err(|e| BridgeError::token_exchange_transport(PHASE, &e))?;
        if !resp.status().is_success() {
            return Err(BridgeError::token_exchange_rejected(ISSUER, resp).await);
        }
        let parsed: ImdsTokenResponse = BridgeError::decode_token_exchange(PHASE, resp).await?;
        let now = unix_now();
        let remaining = parsed.expires_on.map_or(parsed.expires_in, |at| {
            at.saturating_sub(now).min(parsed.expires_in)
        });
        Ok((parsed.access_token, remaining))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use wiremock::matchers::{body_string_contains, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn env_of(pairs: &[(&str, &str)]) -> EnvReader {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Arc::new(move |name| map.get(name).cloned())
    }

    fn minter(env: EnvReader) -> TokenMinter {
        let mut m = TokenMinter::new(reqwest::Client::new());
        m.env = env;
        m
    }

    #[test]
    fn source_order_is_client_secret_then_workload_identity_then_managed_identity() {
        let all = [
            ("AZURE_TENANT_ID", "t"),
            ("AZURE_CLIENT_ID", "c"),
            ("AZURE_CLIENT_SECRET", "s"),
            ("AZURE_FEDERATED_TOKEN_FILE", "/f"),
        ];
        assert!(matches!(
            select_source(&env_of(&all), None),
            Source::ClientSecret(_)
        ));
        assert!(matches!(
            select_source(&env_of(&all[..2]), None),
            Source::ManagedIdentity { client_id: Some(ref c), .. } if c == "c"
        ));
        let workload = [all[0], all[1], all[3]];
        assert!(matches!(
            select_source(&env_of(&workload), None),
            Source::WorkloadIdentity { .. }
        ));
        assert_eq!(
            select_source(&env_of(&[]), Some("uami")),
            Source::ManagedIdentity {
                client_id: Some("uami".into()),
                endpoint: DEFAULT_IMDS.into()
            }
        );
        assert_eq!(
            select_source(&env_of(&[("AZURE_CLIENT_ID", "env")]), Some("stored")),
            Source::ManagedIdentity {
                client_id: Some("stored".into()),
                endpoint: DEFAULT_IMDS.into()
            }
        );
    }

    #[test]
    fn app_service_identity_comes_after_workload_identity_and_before_imds() {
        let app_service = [
            ("IDENTITY_ENDPOINT", "http://localhost:4141/msi/token"),
            ("IDENTITY_HEADER", "h"),
            ("AZURE_CLIENT_ID", "env"),
        ];
        assert_eq!(
            select_source(&env_of(&app_service), Some("stored")),
            Source::AppServiceIdentity {
                client_id: Some("stored".into()),
                endpoint: "http://localhost:4141/msi/token".into(),
                secret: "h".into(),
            }
        );
        assert!(matches!(
            select_source(&env_of(&app_service), None),
            Source::AppServiceIdentity { client_id: Some(ref c), .. } if c == "env"
        ));
        let workload = [
            app_service[0],
            app_service[1],
            ("AZURE_TENANT_ID", "t"),
            ("AZURE_CLIENT_ID", "c"),
            ("AZURE_FEDERATED_TOKEN_FILE", "/f"),
        ];
        assert!(matches!(
            select_source(&env_of(&workload), None),
            Source::WorkloadIdentity { .. }
        ));
        // Service Fabric's endpoint speaks another protocol.
        let fabric = [
            app_service[0],
            app_service[1],
            ("IDENTITY_SERVER_THUMBPRINT", "ab"),
        ];
        assert!(matches!(
            select_source(&env_of(&fabric), None),
            Source::ManagedIdentity { .. }
        ));
        assert!(matches!(
            select_source(&env_of(&app_service[..1]), None),
            Source::ManagedIdentity { .. }
        ));
    }

    #[tokio::test]
    async fn app_service_identity_sends_the_header_and_caches_until_expiry() {
        let server = MockServer::builder().start().await;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        Mock::given(method("GET"))
            .and(path("/msi/token"))
            .and(header("X-IDENTITY-HEADER", "app-secret"))
            .and(query_param("api-version", "2019-08-01"))
            .and(query_param("resource", AZURE_OPENAI_RESOURCE))
            .and(query_param("client_id", "uami-2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "as-token",
                "expires_on": (now + 3600).to_string(),
                "resource": AZURE_OPENAI_RESOURCE,
                "token_type": "Bearer",
                "client_id": "uami-2"
            })))
            .expect(1)
            .mount(&server)
            .await;
        let m = minter(env_of(&[
            ("IDENTITY_ENDPOINT", &format!("{}/msi/token", server.uri())),
            ("IDENTITY_HEADER", "app-secret"),
        ]));
        for _ in 0..2 {
            assert_eq!(
                m.get_default_chain_token(Some("uami-2")).await.unwrap(),
                "as-token"
            );
        }
    }

    #[tokio::test]
    async fn managed_identity_asks_imds_for_the_azure_openai_resource_once() {
        let server = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path("/metadata/identity/oauth2/token"))
            .and(header("Metadata", "true"))
            .and(query_param("resource", AZURE_OPENAI_RESOURCE))
            .and(query_param("client_id", "uami-1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "mi-token",
                "expires_in": "3599",
                "token_type": "Bearer"
            })))
            .expect(1)
            .mount(&server)
            .await;
        let m = minter(env_of(&[(
            "AZURE_POD_IDENTITY_AUTHORITY_HOST",
            &server.uri(),
        )]));
        for _ in 0..2 {
            assert_eq!(
                m.get_default_chain_token(Some("uami-1")).await.unwrap(),
                "mi-token"
            );
        }
    }

    #[tokio::test]
    async fn managed_identity_caches_until_the_absolute_expiry() {
        let server = MockServer::builder().start().await;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        // A token IMDS issued earlier: an hour long, a minute left.
        Mock::given(method("GET"))
            .and(path("/metadata/identity/oauth2/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "mi-token",
                "expires_in": "3599",
                "expires_on": (now + 60).to_string(),
                "token_type": "Bearer"
            })))
            .expect(2)
            .mount(&server)
            .await;
        let m = minter(env_of(&[(
            "AZURE_POD_IDENTITY_AUTHORITY_HOST",
            &server.uri(),
        )]));
        for _ in 0..2 {
            m.get_default_chain_token(None).await.unwrap();
        }
    }

    #[tokio::test]
    async fn workload_identity_sends_the_token_file_as_a_client_assertion() {
        let server = MockServer::builder().start().await;
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("token");
        std::fs::write(&file, "projected-sa-jwt\n").unwrap();
        Mock::given(method("POST"))
            .and(path("/tenant-1/oauth2/v2.0/token"))
            .and(body_string_contains("client_assertion=projected-sa-jwt&"))
            .and(body_string_contains("client_id=app-1"))
            .and(body_string_contains(
                "client_assertion_type=urn%3Aietf%3Aparams%3Aoauth%3Aclient-assertion-type%3Ajwt-bearer",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "wi-token",
                "expires_in": 3600
            })))
            .expect(1)
            .mount(&server)
            .await;
        let m = minter(env_of(&[
            ("AZURE_TENANT_ID", "tenant-1"),
            ("AZURE_CLIENT_ID", "app-1"),
            ("AZURE_FEDERATED_TOKEN_FILE", file.to_str().unwrap()),
            ("AZURE_AUTHORITY_HOST", &server.uri()),
        ]));
        assert_eq!(m.get_default_chain_token(None).await.unwrap(), "wi-token");
    }
}
