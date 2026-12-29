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
//!    system-assigned one, asked from the first endpoint the environment
//!    names:
//!    - Service Fabric: `IDENTITY_ENDPOINT`, `IDENTITY_HEADER` and
//!      `IDENTITY_SERVER_THUMBPRINT`. The endpoint's self-signed
//!      certificate is accepted only with that SHA-1 thumbprint. The
//!      cluster chooses the identity, so a `client_id` is an error.
//!    - App Service / Container Apps: `IDENTITY_ENDPOINT` and
//!      `IDENTITY_HEADER`.
//!    - Azure Arc: `IDENTITY_ENDPOINT` and `IMDS_ENDPOINT`. The agent
//!      answers with a challenge naming a key file under [`ARC_KEY_DIR`],
//!      whose content authenticates the retry. A user-assigned identity is
//!      used only when the agent's answer confirms it.
//!    - `IDENTITY_ENDPOINT` with neither of the above: an error, since it
//!      names no platform this chain knows.
//!    - Otherwise the instance metadata service.
//!
//! A source is chosen by whether it is configured, never by whether an
//! earlier one failed: a configured source that cannot mint is an error.
//! Developer-tool credentials (Azure CLI and similar) are not consulted.
//!
//! `AZURE_AUTHORITY_HOST` moves the token endpoint of sources 1 and 2 (a
//! national cloud) and `AZURE_POD_IDENTITY_AUTHORITY_HOST` the instance
//! metadata endpoint, as in the Azure Identity libraries.
//! An Azure Government `AZURE_AUTHORITY_HOST` also picks that cloud's token
//! audience for every source.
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
//! - Managed identity token on Service Fabric:
//!   <https://learn.microsoft.com/en-us/azure/service-fabric/how-to-managed-identity-service-fabric-app-code#acquiring-an-access-token-using-rest-api>
//! - Managed identity token on Azure Arc-enabled servers:
//!   <https://learn.microsoft.com/en-us/azure/azure-arc/servers/managed-identity-authentication>

use std::sync::Arc;

use aisix_gateway::bridge::TokenIssuer;
use aisix_gateway::token_cache::MINT_TIMEOUT;
use aisix_gateway::{credential_fingerprint, BridgeError};
use serde::Deserialize;

use crate::aad_token_mint::{azure_openai_scope, AadCredentials, TokenMinter, TokenResponse};

/// Reads one environment variable; empty values read as unset.
pub(crate) type EnvReader = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

pub(crate) fn process_env() -> EnvReader {
    Arc::new(|name| std::env::var(name).ok().filter(|v| !v.is_empty()))
}

const DEFAULT_AUTHORITY: &str = "https://login.microsoftonline.com";
const DEFAULT_IMDS: &str = "http://169.254.169.254";
/// The only directory an Azure Arc agent's challenge may name.
pub(crate) const ARC_KEY_DIR: &str = "/var/opt/azcmagent/tokens";
/// The largest Azure Arc challenge key file read.
const ARC_KEY_MAX_BYTES: u64 = 4096;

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
    ServiceFabricIdentity {
        client_id: Option<String>,
        endpoint: String,
        secret: String,
        thumbprint: String,
    },
    ArcIdentity {
        client_id: Option<String>,
        endpoint: String,
    },
    /// `IDENTITY_ENDPOINT` without `IDENTITY_HEADER` or `IMDS_ENDPOINT`
    /// names no managed-identity platform.
    IncompleteIdentityEndpoint,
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
    if let Some(endpoint) = env("IDENTITY_ENDPOINT") {
        if let Some(secret) = env("IDENTITY_HEADER") {
            if let Some(thumbprint) = env("IDENTITY_SERVER_THUMBPRINT") {
                return Source::ServiceFabricIdentity {
                    client_id,
                    endpoint,
                    secret,
                    thumbprint,
                };
            }
            return Source::AppServiceIdentity {
                client_id,
                endpoint,
                secret,
            };
        }
        if env("IMDS_ENDPOINT").is_some() {
            return Source::ArcIdentity {
                client_id,
                endpoint,
            };
        }
        return Source::IncompleteIdentityEndpoint;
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

/// The Azure Arc answer, which names the identity it used when it
/// honoured a user-assigned one.
#[derive(Deserialize)]
struct ArcTokenResponse {
    access_token: String,
    #[serde(deserialize_with = "number_or_string")]
    expires_in: u64,
    #[serde(default)]
    client_id: Option<String>,
}

/// A Service Fabric `IDENTITY_SERVER_THUMBPRINT`: the SHA-1 digest in hex,
/// spaces and colons allowed between the digits.
fn service_fabric_thumbprint(text: &str) -> Result<[u8; 20], BridgeError> {
    let digits: Vec<u8> = text
        .bytes()
        .filter(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b':'))
        .collect();
    let invalid = || {
        BridgeError::InvalidUpstreamCredentials(
            "azure default_chain: IDENTITY_SERVER_THUMBPRINT is not a SHA-1 certificate \
             thumbprint"
                .into(),
        )
    };
    if digits.len() != 40 {
        return Err(invalid());
    }
    let mut out = [0u8; 20];
    for (i, pair) in digits.chunks(2).enumerate() {
        let pair = std::str::from_utf8(pair).map_err(|_| invalid())?;
        out[i] = u8::from_str_radix(pair, 16).map_err(|_| invalid())?;
    }
    Ok(out)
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
                let mint = || {
                    let minter = self.clone();
                    let (tenant_id, client_id) = (tenant_id.clone(), client_id.clone());
                    let (token_file, authority) = (token_file.clone(), authority.clone());
                    async move {
                        minter
                            .mint_workload_identity(&tenant_id, &client_id, &token_file, &authority)
                            .await
                    }
                };
                self.cache.get(key, MINT_TIMEOUT, mint).await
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
                let mint = || {
                    let minter = self.clone();
                    let (client_id, endpoint) = (client_id.clone(), endpoint.clone());
                    async move {
                        minter
                            .mint_managed_identity(client_id.as_deref(), &endpoint)
                            .await
                    }
                };
                self.cache.get(key, MINT_TIMEOUT, mint).await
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
                let mint = || {
                    let minter = self.clone();
                    let (client_id, endpoint) = (client_id.clone(), endpoint.clone());
                    let secret = secret.clone();
                    async move {
                        minter
                            .mint_app_service_identity(client_id.as_deref(), &endpoint, &secret)
                            .await
                    }
                };
                self.cache.get(key, MINT_TIMEOUT, mint).await
            }
            Source::ServiceFabricIdentity {
                client_id,
                endpoint,
                secret,
                thumbprint,
            } => {
                if client_id.is_some() {
                    return Err(BridgeError::InvalidUpstreamCredentials(
                        "azure default_chain: Service Fabric managed identity takes no client_id \
                         (from the provider key or AZURE_CLIENT_ID): the cluster's configuration \
                         chooses the identity"
                            .into(),
                    ));
                }
                let key = credential_fingerprint(&[
                    "service_fabric_identity",
                    &endpoint,
                    &secret,
                    &thumbprint,
                ]);
                let mint = || {
                    let minter = self.clone();
                    let (endpoint, secret) = (endpoint.clone(), secret.clone());
                    let thumbprint = thumbprint.clone();
                    async move {
                        minter
                            .mint_service_fabric_identity(&endpoint, &secret, &thumbprint)
                            .await
                    }
                };
                self.cache.get(key, MINT_TIMEOUT, mint).await
            }
            Source::IncompleteIdentityEndpoint => Err(BridgeError::InvalidUpstreamCredentials(
                "azure default_chain: no managed identity is available: IDENTITY_ENDPOINT is set \
                 without IDENTITY_HEADER (App Service, Service Fabric) or IMDS_ENDPOINT (Azure Arc)"
                    .into(),
            )),
            Source::ArcIdentity {
                client_id,
                endpoint,
            } => {
                let key = credential_fingerprint(&[
                    "arc_identity",
                    client_id.as_deref().unwrap_or(""),
                    &endpoint,
                ]);
                let mint = || {
                    let minter = self.clone();
                    let (client_id, endpoint) = (client_id.clone(), endpoint.clone());
                    async move {
                        minter
                            .mint_arc_identity(client_id.as_deref(), &endpoint)
                            .await
                    }
                };
                self.cache.get(key, MINT_TIMEOUT, mint).await
            }
        }
    }

    /// The managed-identity token resource: the scope of the cloud
    /// `AZURE_AUTHORITY_HOST` names, without `/.default`.
    fn managed_identity_resource(&self) -> &'static str {
        azure_openai_scope((self.env)("AZURE_AUTHORITY_HOST").as_deref())
            .trim_end_matches("/.default")
    }

    async fn mint_service_fabric_identity(
        &self,
        endpoint: &str,
        secret: &str,
        thumbprint: &str,
    ) -> Result<(String, u64), BridgeError> {
        const ISSUER: TokenIssuer = TokenIssuer::AzureAad;
        const PHASE: &str = ISSUER.mint_phase();
        let pin = service_fabric_thumbprint(thumbprint)?;
        let https = reqwest::Url::parse(endpoint)
            .is_ok_and(|u| u.scheme() == "https" && u.host_str().is_some_and(|h| !h.is_empty()));
        if !https {
            return Err(BridgeError::InvalidUpstreamCredentials(
                "azure default_chain: the Service Fabric IDENTITY_ENDPOINT is not an https URL"
                    .into(),
            ));
        }
        let client = aisix_gateway::upstream_tls::thumbprint_pinned_client_builder(pin)
            .and_then(|b| {
                b.no_proxy()
                    .redirect(reqwest::redirect::Policy::none())
                    .build()
                    .map_err(|e| e.to_string())
            })
            .map_err(|e| {
                tracing::warn!(error = %e, "azure default_chain: Service Fabric client build failed");
                BridgeError::Transport(format!("{PHASE}: Service Fabric client: {e}"))
            })?;
        let resp = BridgeError::send_token_exchange(
            PHASE,
            client.get(endpoint).header("Secret", secret).query(&[
                ("api-version", "2019-07-01-preview"),
                ("resource", self.managed_identity_resource()),
            ]),
        )
        .await?;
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

    async fn mint_arc_identity(
        &self,
        client_id: Option<&str>,
        endpoint: &str,
    ) -> Result<(String, u64), BridgeError> {
        const ISSUER: TokenIssuer = TokenIssuer::AzureAad;
        const PHASE: &str = ISSUER.mint_phase();
        let mut query = vec![
            ("api-version", "2020-06-01"),
            ("resource", self.managed_identity_resource()),
        ];
        if let Some(id) = client_id {
            query.push(("client_id", id));
        }
        let challenge = BridgeError::send_token_exchange(
            PHASE,
            self.direct_client
                .get(endpoint)
                .header("Metadata", "true")
                .query(&query),
        )
        .await?;
        if challenge.status() != reqwest::StatusCode::UNAUTHORIZED {
            return Err(BridgeError::token_exchange_rejected(ISSUER, challenge).await);
        }
        let key = self.read_arc_key(challenge.headers()).await?;
        let resp = BridgeError::send_token_exchange(
            PHASE,
            self.direct_client
                .get(endpoint)
                .header("Metadata", "true")
                .header("Authorization", format!("Basic {key}"))
                .query(&query),
        )
        .await?;
        if !resp.status().is_success() {
            return Err(BridgeError::token_exchange_rejected(ISSUER, resp).await);
        }
        let parsed: ArcTokenResponse = BridgeError::decode_token_exchange(PHASE, resp).await?;
        if let Some(wanted) = client_id {
            // An agent without user-assigned identity support ignores
            // `client_id` and answers with the system-assigned identity.
            if !parsed
                .client_id
                .as_deref()
                .is_some_and(|got| got.eq_ignore_ascii_case(wanted))
            {
                return Err(BridgeError::InvalidUpstreamCredentials(
                    "azure default_chain: Azure Arc did not confirm the requested user-assigned \
                     managed identity (client_id); the agent likely returned the \
                     system-assigned identity"
                        .into(),
                ));
            }
        }
        Ok((parsed.access_token, parsed.expires_in))
    }

    /// The key file an Azure Arc challenge (`WWW-Authenticate: Basic
    /// realm=<path>`) names, read only from [`ARC_KEY_DIR`], with a `.key`
    /// extension and at most [`ARC_KEY_MAX_BYTES`] long.
    async fn read_arc_key(&self, headers: &http::HeaderMap) -> Result<String, BridgeError> {
        let refuse = |reason: &str| {
            BridgeError::InvalidUpstreamCredentials(format!(
                "azure default_chain: Azure Arc challenge refused: {reason}"
            ))
        };
        let header = headers
            .get(http::header::WWW_AUTHENTICATE)
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| refuse("no WWW-Authenticate header"))?;
        let path = match header.split('=').collect::<Vec<_>>()[..] {
            [scheme, path] if scheme.eq_ignore_ascii_case("basic realm") => path,
            _ => return Err(refuse("unrecognised WWW-Authenticate header")),
        };
        let path = std::path::Path::new(path);
        if path.parent() != Some(self.arc_key_dir.as_path()) {
            tracing::warn!(path = %path.display(), "azure default_chain: Azure Arc key file outside the agent's token directory");
            return Err(refuse(
                "the key file is outside the agent's token directory",
            ));
        }
        if !path.to_string_lossy().ends_with(".key") {
            return Err(refuse("the key file does not have a .key extension"));
        }
        let unreadable = |e: std::io::Error| {
            tracing::warn!(path = %path.display(), error = %e, "azure default_chain: cannot read the Azure Arc key file");
            refuse(&format!("cannot read the key file: {}", e.kind()))
        };
        let size = tokio::fs::metadata(path).await.map_err(unreadable)?.len();
        if size > ARC_KEY_MAX_BYTES {
            return Err(refuse("the key file is larger than 4096 bytes"));
        }
        tokio::fs::read_to_string(path).await.map_err(unreadable)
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
            ("resource", self.managed_identity_resource()),
        ];
        if let Some(id) = client_id {
            query.push(("client_id", id));
        }
        let resp = BridgeError::send_token_exchange(
            PHASE,
            self.direct_client
                .get(endpoint)
                .header("X-IDENTITY-HEADER", secret)
                .query(&query),
        )
        .await?;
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
        let resp = BridgeError::send_token_exchange(
            PHASE,
            self.client.post(&endpoint).form(&[
                ("grant_type", "client_credentials"),
                ("client_id", client_id),
                (
                    "client_assertion_type",
                    "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
                ),
                ("client_assertion", assertion.trim()),
                ("scope", azure_openai_scope(Some(authority))),
            ]),
        )
        .await?;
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
            ("resource", self.managed_identity_resource()),
        ];
        if let Some(id) = client_id {
            query.push(("client_id", id));
        }
        let resp = BridgeError::send_token_exchange(
            PHASE,
            self.direct_client
                .get(&url)
                .header("Metadata", "true")
                .query(&query),
        )
        .await?;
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
    const AZURE_OPENAI_RESOURCE: &str = "https://cognitiveservices.azure.com";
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
            Source::ServiceFabricIdentity { .. }
        ));
        assert_eq!(
            select_source(&env_of(&app_service[..1]), None),
            Source::IncompleteIdentityEndpoint
        );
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
    async fn managed_identity_in_azure_government_asks_for_that_clouds_resource() {
        let server = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(query_param(
                "resource",
                "https://cognitiveservices.azure.us",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "gov-token",
                "expires_in": "3599",
                "expires_on": "4102444800",
            })))
            .mount(&server)
            .await;
        let (imds, app) = (server.uri(), format!("{}/msi/token", server.uri()));
        let government = ("AZURE_AUTHORITY_HOST", "https://login.microsoftonline.us/");
        for vars in [
            vec![government, ("AZURE_POD_IDENTITY_AUTHORITY_HOST", &imds)],
            vec![
                government,
                ("IDENTITY_ENDPOINT", &app),
                ("IDENTITY_HEADER", "app-secret"),
            ],
        ] {
            let token = minter(env_of(&vars)).get_default_chain_token(None).await;
            assert_eq!(token.unwrap(), "gov-token");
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

    #[test]
    fn service_fabric_and_arc_are_told_apart_by_their_variables() {
        let fabric = [
            (
                "IDENTITY_ENDPOINT",
                "https://10.0.0.4:2377/metadata/identity/oauth2/token",
            ),
            ("IDENTITY_HEADER", "sf-secret"),
            ("IDENTITY_SERVER_THUMBPRINT", "ab"),
            ("IMDS_ENDPOINT", "http://localhost:40342"),
        ];
        assert_eq!(
            select_source(&env_of(&fabric), Some("stored")),
            Source::ServiceFabricIdentity {
                client_id: Some("stored".into()),
                endpoint: fabric[0].1.into(),
                secret: "sf-secret".into(),
                thumbprint: "ab".into(),
            }
        );
        // IDENTITY_HEADER marks App Service even beside IMDS_ENDPOINT.
        assert!(matches!(
            select_source(&env_of(&[fabric[0], fabric[1], fabric[3]]), None),
            Source::AppServiceIdentity { .. }
        ));
        let arc = [
            (
                "IDENTITY_ENDPOINT",
                "http://localhost:40342/metadata/identity/oauth2/token",
            ),
            ("IMDS_ENDPOINT", "http://localhost:40342"),
            ("AZURE_CLIENT_ID", "env"),
        ];
        assert_eq!(
            select_source(&env_of(&arc), None),
            Source::ArcIdentity {
                client_id: Some("env".into()),
                endpoint: arc[0].1.into(),
            }
        );
        let workload = [
            arc[0],
            arc[1],
            ("AZURE_TENANT_ID", "t"),
            ("AZURE_CLIENT_ID", "c"),
            ("AZURE_FEDERATED_TOKEN_FILE", "/f"),
        ];
        assert!(matches!(
            select_source(&env_of(&workload), None),
            Source::WorkloadIdentity { .. }
        ));
        assert!(matches!(
            select_source(&env_of(&arc[1..2]), None),
            Source::ManagedIdentity { .. }
        ));
    }

    /// A Service Fabric managed-identity endpoint: TLS with a self-signed
    /// certificate; answers `GET` with a token when the `Secret` header and
    /// the protocol's query match. Returns the URL, the certificate's
    /// SHA-1 thumbprint in hex, and the requests received.
    async fn service_fabric_endpoint() -> (String, String, Arc<std::sync::Mutex<Vec<String>>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let cert = rcgen::generate_simple_self_signed(vec!["sf-node".to_string()]).unwrap();
        let digest = aws_lc_rs::digest::digest(
            &aws_lc_rs::digest::SHA1_FOR_LEGACY_USE_ONLY,
            cert.cert.der(),
        );
        let thumbprint: String = digest.as_ref().iter().map(|b| format!("{b:02X}")).collect();
        let config = rustls::ServerConfig::builder_with_provider(Arc::new(
            rustls::crypto::aws_lc_rs::default_provider(),
        ))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![cert.cert.der().clone()],
            rustls::pki_types::PrivateKeyDer::Pkcs8(cert.key_pair.serialize_der().into()),
        )
        .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(config));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let received = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = Arc::clone(&received);
        tokio::spawn(async move {
            while let Ok((sock, _)) = listener.accept().await {
                let acceptor = acceptor.clone();
                let log = Arc::clone(&log);
                tokio::spawn(async move {
                    let Ok(mut tls) = acceptor.accept(sock).await else {
                        return;
                    };
                    let mut buf = vec![0u8; 8192];
                    let n = tls.read(&mut buf).await.unwrap_or(0);
                    let request = String::from_utf8_lossy(&buf[..n]).to_string();
                    log.lock().unwrap().push(request.clone());
                    let head = request.to_ascii_lowercase();
                    let ok = request.starts_with(
                        "GET /metadata/identity/oauth2/token?api-version=2019-07-01-preview&resource=https%3A%2F%2Fcognitiveservices.azure.com HTTP/1.1",
                    ) && head.contains("\r\nsecret: sf-secret\r\n");
                    let body = if ok {
                        serde_json::json!({
                            "access_token": "sf-token",
                            "expires_on": (unix_now() + 3600).to_string(),
                            "resource": AZURE_OPENAI_RESOURCE,
                            "token_type": "Bearer"
                        })
                    } else {
                        serde_json::json!({"error": {"code": "SecretHeaderNotFound"}})
                    }
                    .to_string();
                    let status = if ok { "200 OK" } else { "401 Unauthorized" };
                    let _ = tls
                        .write_all(
                            format!(
                                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                                body.len()
                            )
                            .as_bytes(),
                        )
                        .await;
                    let _ = tls.shutdown().await;
                });
            }
        });
        (
            format!("https://127.0.0.1:{port}/metadata/identity/oauth2/token"),
            thumbprint,
            received,
        )
    }

    #[tokio::test]
    async fn an_identity_endpoint_alone_is_an_error_not_imds() {
        let imds = MockServer::builder().start().await;
        let err = minter(env_of(&[
            ("IDENTITY_ENDPOINT", "http://localhost:42356/msi/token"),
            ("AZURE_POD_IDENTITY_AUTHORITY_HOST", &imds.uri()),
        ]))
        .get_default_chain_token(None)
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("no managed identity is available"),
            "{err}"
        );
        assert!(imds.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn service_fabric_identity_pins_the_endpoint_certificate_and_caches() {
        let (endpoint, thumbprint, received) = service_fabric_endpoint().await;
        // The platform may write the thumbprint with separators.
        let spaced: String = thumbprint
            .as_bytes()
            .chunks(2)
            .map(|p| std::str::from_utf8(p).unwrap())
            .collect::<Vec<_>>()
            .join(":");
        let m = minter(env_of(&[
            ("IDENTITY_ENDPOINT", &endpoint),
            ("IDENTITY_HEADER", "sf-secret"),
            ("IDENTITY_SERVER_THUMBPRINT", &spaced),
        ]));
        for _ in 0..2 {
            assert_eq!(m.get_default_chain_token(None).await.unwrap(), "sf-token");
        }
        assert_eq!(received.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn service_fabric_identity_refuses_another_certificate() {
        let (endpoint, thumbprint, received) = service_fabric_endpoint().await;
        let mut other = thumbprint.into_bytes();
        other[0] = if other[0] == b'0' { b'1' } else { b'0' };
        let m = minter(env_of(&[
            ("IDENTITY_ENDPOINT", &endpoint),
            ("IDENTITY_HEADER", "sf-secret"),
            (
                "IDENTITY_SERVER_THUMBPRINT",
                std::str::from_utf8(&other).unwrap(),
            ),
        ]));
        m.get_default_chain_token(None)
            .await
            .expect_err("a certificate with another thumbprint is refused");
        assert!(received.lock().unwrap().is_empty(), "the secret was sent");
    }

    #[tokio::test]
    async fn service_fabric_identity_refuses_a_client_id_and_a_bad_endpoint() {
        let (endpoint, thumbprint, received) = service_fabric_endpoint().await;
        let base = [
            ("IDENTITY_ENDPOINT", endpoint.as_str()),
            ("IDENTITY_HEADER", "sf-secret"),
            ("IDENTITY_SERVER_THUMBPRINT", thumbprint.as_str()),
        ];
        let err = minter(env_of(&base))
            .get_default_chain_token(Some("uami"))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("client_id"), "{err}");
        let with_env = [base[0], base[1], base[2], ("AZURE_CLIENT_ID", "env")];
        assert!(minter(env_of(&with_env))
            .get_default_chain_token(None)
            .await
            .is_err());
        // Over plain HTTP the secret would travel in the clear: never sent.
        let plain = MockServer::builder().start().await;
        let plain_endpoint = format!("{}/metadata/identity/oauth2/token", plain.uri());
        let err = minter(env_of(&[
            ("IDENTITY_ENDPOINT", plain_endpoint.as_str()),
            base[1],
            base[2],
        ]))
        .get_default_chain_token(None)
        .await
        .unwrap_err();
        assert!(err.to_string().contains("not an https URL"), "{err}");
        assert!(plain.received_requests().await.unwrap().is_empty());
        let err = minter(env_of(&[
            base[0],
            base[1],
            ("IDENTITY_SERVER_THUMBPRINT", "abcd"),
        ]))
        .get_default_chain_token(None)
        .await
        .unwrap_err();
        assert!(err.to_string().contains("SHA-1"), "{err}");
        assert!(received.lock().unwrap().is_empty());
    }

    /// An Azure Arc agent: a request without `Authorization` gets a
    /// challenge naming `key_path`; one carrying `Basic <key>` gets `token`.
    async fn arc_agent(key_path: &str, key: &str, token: serde_json::Value) -> MockServer {
        let server = MockServer::builder().start().await;
        Mock::given(method("GET"))
            .and(path("/metadata/identity/oauth2/token"))
            .and(header("Metadata", "true"))
            .and(header("Authorization", format!("Basic {key}").as_str()))
            .and(query_param("api-version", "2020-06-01"))
            .and(query_param("resource", AZURE_OPENAI_RESOURCE))
            .respond_with(ResponseTemplate::new(200).set_body_json(token))
            .with_priority(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/metadata/identity/oauth2/token"))
            .and(header("Metadata", "true"))
            .respond_with(ResponseTemplate::new(401).insert_header(
                "WWW-Authenticate",
                format!("Basic realm={key_path}").as_str(),
            ))
            .mount(&server)
            .await;
        server
    }

    fn arc_minter(
        server: &MockServer,
        dir: &std::path::Path,
        extra: &[(&str, &str)],
    ) -> TokenMinter {
        let endpoint = format!("{}/metadata/identity/oauth2/token", server.uri());
        let mut env = vec![
            ("IDENTITY_ENDPOINT", endpoint.as_str()),
            ("IMDS_ENDPOINT", "http://localhost:40342"),
        ];
        env.extend_from_slice(extra);
        let mut m = minter(env_of(&env));
        m.arc_key_dir = dir.to_path_buf();
        m
    }

    fn arc_token(client_id: Option<&str>) -> serde_json::Value {
        let mut token = serde_json::json!({
            "access_token": "arc-token",
            "expires_in": "3599",
            "token_type": "Bearer"
        });
        if let Some(id) = client_id {
            token["client_id"] = id.into();
        }
        token
    }

    #[tokio::test]
    async fn arc_identity_answers_the_challenge_with_the_key_file_and_caches() {
        let dir = tempfile::tempdir().unwrap();
        let key = dir.path().join("agent.key");
        std::fs::write(&key, "arc-key-secret").unwrap();
        let server = arc_agent(key.to_str().unwrap(), "arc-key-secret", arc_token(None)).await;
        let m = arc_minter(&server, dir.path(), &[]);
        for _ in 0..2 {
            assert_eq!(m.get_default_chain_token(None).await.unwrap(), "arc-token");
        }
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn arc_identity_reads_only_a_small_key_file_in_the_agent_directory() {
        let dir = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        let outside = elsewhere.path().join("agent.key");
        std::fs::write(&outside, "k").unwrap();
        let wrong_ext = dir.path().join("agent.txt");
        std::fs::write(&wrong_ext, "k").unwrap();
        let big = dir.path().join("big.key");
        std::fs::write(&big, "k".repeat(4097)).unwrap();
        let fits = dir.path().join("fits.key");
        std::fs::write(&fits, "k".repeat(4096)).unwrap();
        for (file, expect) in [(&outside, "outside"), (&wrong_ext, ".key"), (&big, "4096")] {
            let server = arc_agent(file.to_str().unwrap(), "k", arc_token(None)).await;
            let err = arc_minter(&server, dir.path(), &[])
                .get_default_chain_token(None)
                .await
                .unwrap_err();
            assert!(err.to_string().contains(expect), "{file:?}: {err}");
            assert!(
                !err.to_string().contains(dir.path().to_str().unwrap()),
                "{err}"
            );
            assert_eq!(
                server.received_requests().await.unwrap().len(),
                1,
                "{file:?}"
            );
        }
        let server = arc_agent(fits.to_str().unwrap(), &"k".repeat(4096), arc_token(None)).await;
        assert_eq!(
            arc_minter(&server, dir.path(), &[])
                .get_default_chain_token(None)
                .await
                .unwrap(),
            "arc-token"
        );
    }

    #[tokio::test]
    async fn arc_identity_uses_a_user_assigned_identity_only_when_the_agent_confirms_it() {
        let dir = tempfile::tempdir().unwrap();
        let key = dir.path().join("agent.key");
        std::fs::write(&key, "kk").unwrap();
        let path = key.to_str().unwrap();

        let confirmed = arc_agent(path, "kk", arc_token(Some("UAMI-1"))).await;
        assert_eq!(
            arc_minter(&confirmed, dir.path(), &[])
                .get_default_chain_token(Some("uami-1"))
                .await
                .unwrap(),
            "arc-token"
        );
        let sent = confirmed.received_requests().await.unwrap();
        assert!(sent
            .iter()
            .all(|r| r.url.query().unwrap_or("").contains("client_id=uami-1")));

        for answer in [arc_token(None), arc_token(Some("other"))] {
            let ignored = arc_agent(path, "kk", answer).await;
            let err = arc_minter(&ignored, dir.path(), &[("AZURE_CLIENT_ID", "uami-1")])
                .get_default_chain_token(None)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("did not confirm"), "{err}");
        }
    }
}
