//! Azure AD (Entra ID) `client_credentials` OAuth2 flow + token cache
//! for the Azure OpenAI Service bridge.
//!
//! Unlike Vertex (JWT-bearer assertion grant with RS256 signing),
//! Azure AAD's `client_credentials` flow is a straight form-encoded
//! POST — no JWT signing on the gateway side:
//!
//! ```text
//! POST https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token
//!   Content-Type: application/x-www-form-urlencoded
//!
//!   grant_type=client_credentials
//!   &client_id=<app-registration-uuid>
//!   &client_secret=<rotation-managed-secret>
//!   &scope=https://cognitiveservices.azure.com/.default
//! ```
//!
//! Response: `{access_token, expires_in, token_type: "Bearer"}`. The
//! customer then sends `Authorization: Bearer <access_token>` on every
//! Azure OpenAI request — replacing the `api-key:` header used by the
//! resource-key scheme.
//!
//! Cache is keyed by a fingerprint of the whole credential: two
//! distinct AAD app registrations under the same tenant must NOT share
//! a token slot, and neither must a rotated `client_secret` and the
//! secret it replaced. Refresh ~60s before upstream-reported expiry so
//! an in-flight request never lands on an expired token.
//!
//! A token issuer's 5xx uses upstream cooldown and `Retry-After`.
//! A 4xx is reported as a gateway configuration error.
//!
//! # References
//!
//! - Microsoft identity platform — client credentials grant flow:
//!   <https://learn.microsoft.com/en-us/entra/identity-platform/v2-oauth2-client-creds-grant-flow>
//! - Azure OpenAI authentication (Entra ID section):
//!   <https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/managed-identity>
//! - OAuth2 `client_credentials` spec (RFC 6749 §4.4):
//!   <https://www.rfc-editor.org/rfc/rfc6749#section-4.4>

use aisix_gateway::bridge::TokenIssuer;
use aisix_gateway::{credential_fingerprint, BridgeError};
use reqwest::Client;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;

/// Default scope for Azure OpenAI Service. Per Microsoft's docs the
/// `.default` suffix tells AAD to issue a token covering every
/// permission the app registration is configured for — the standard
/// pattern for non-interactive service-to-service auth.
pub(crate) const AZURE_OPENAI_SCOPE: &str = "https://cognitiveservices.azure.com/.default";

/// Refresh cached tokens at least this many seconds before their
/// reported expiry. Prevents a request from picking up a token that
/// expires while the request is mid-flight.
const TOKEN_REFRESH_SAFETY_MARGIN: Duration = Duration::from_secs(60);

/// Longest one token mint may take. Requests that miss the cache together
/// wait for one mint, so a stalled one must give up rather than hold them.
const MINT_TIMEOUT: Duration = Duration::from_secs(30);

/// AAD app-registration credentials for the `client_credentials`
/// grant. Field names match the JSON shape an operator pastes
/// directly from the Azure portal's "Certificates & secrets" view.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub(crate) struct AadCredentials {
    /// AAD tenant UUID (or vanity domain). Embedded in the token
    /// endpoint URL path.
    pub tenant_id: String,
    /// App-registration (application) UUID.
    pub client_id: String,
    /// Client secret value (NOT the secret id). Confidential.
    pub client_secret: String,
    /// Optional AAD authority host override. Absent for the common
    /// public-cloud case, which defaults to
    /// `https://login.microsoftonline.com`. Set when the tenant lives
    /// in an Azure national / sovereign cloud whose AAD authority
    /// differs from public Azure:
    ///   - US Government: `https://login.microsoftonline.us`
    ///   - China (21Vianet): `https://login.chinacloudapi.cn`
    ///
    /// per Microsoft's national-cloud authentication endpoints table
    /// <https://learn.microsoft.com/en-us/entra/identity-platform/authentication-national-cloud>
    /// (the same value the Azure SDK reads from the
    /// `AZURE_AUTHORITY_HOST` environment variable). Must be a bare
    /// http(s) origin — the bridge interpolates the tenant and the
    /// `/oauth2/v2.0/token` path itself.
    #[serde(default)]
    pub authority_host: Option<String>,
}

impl AadCredentials {
    /// Cheap shape validation at parse time. Tenant id / client id
    /// must not contain URL-control characters (so we can interpolate
    /// the tenant into the token endpoint path without injection).
    pub fn validate(&self) -> Result<(), BridgeError> {
        for (name, value) in [
            ("tenant_id", &self.tenant_id),
            ("client_id", &self.client_id),
            ("client_secret", &self.client_secret),
        ] {
            if value.is_empty() {
                return Err(BridgeError::InvalidUpstreamCredentials(format!(
                    "azure aad credentials.{name} is empty"
                )));
            }
        }
        for (name, value) in [
            ("tenant_id", &self.tenant_id),
            ("client_id", &self.client_id),
        ] {
            if value.bytes().any(|b| {
                matches!(b, b'/' | b'\\' | b'?' | b'#' | b'%' | b' ') || b.is_ascii_control()
            }) || value.contains("..")
            {
                return Err(BridgeError::InvalidUpstreamCredentials(format!(
                    "azure aad credentials.{name} contains URL-control \
                     characters — reject `/`, `\\`, `?`, `#`, `%`, space, control \
                     characters, and `..`"
                )));
            }
            if value.bytes().all(|b| b == b'.') {
                return Err(BridgeError::InvalidUpstreamCredentials(format!(
                    "azure aad credentials.{name} {value:?} is made only of dots, \
                     which is not a valid identifier"
                )));
            }
        }
        // Optional authority_host: when present it becomes the origin
        // of the token-endpoint URL, so it must be a bare http(s)
        // origin. Mirrors the Vertex `resolve_api_base` validation
        // (PR #392) — reject query / fragment first, then enforce the
        // scheme.
        if let Some(host) = self
            .authority_host
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if host.contains('?') || host.contains('#') {
                return Err(BridgeError::invalid_upstream_endpoint(
                    "azure aad credentials.authority_host must be a bare origin — \
                     reject query (?), fragment (#)",
                    host,
                    None,
                ));
            }
            if !(host.starts_with("https://") || host.starts_with("http://")) {
                return Err(BridgeError::invalid_upstream_endpoint(
                    "azure aad credentials.authority_host must use http:// or https:// \
                     scheme",
                    host,
                    None,
                ));
            }
            // Reject an embedded path component — only `scheme://host[:port]`
            // is a valid origin. A real path segment would silently redirect
            // the token endpoint (e.g. `.../evil/{tenant}/oauth2/v2.0/token`).
            // A bare trailing slash is tolerated for symmetry with the Vertex
            // `resolve_api_base` check. Backslashes are rejected too: the
            // WHATWG URL parser the HTTP client uses normalizes `\` to `/` on
            // http(s) URLs, so `host\evil` injects a path exactly like
            // `host/evil`. `host` has no `?`/`#` here. Audit #434 LOW-1 / #435 (+ #464 audit MEDIUM).
            let after_scheme = host
                .split_once("://")
                .map(|(_, rest)| rest)
                .unwrap_or(host)
                .trim_end_matches('/');
            if after_scheme.contains('/') || after_scheme.contains('\\') {
                return Err(BridgeError::invalid_upstream_endpoint(
                    "azure aad credentials.authority_host must be a bare origin \
                     (scheme://host[:port]) with no path",
                    host,
                    None,
                ));
            }
        }
        Ok(())
    }

    /// Token-cache key. Every field of the credential feeds the
    /// fingerprint — add new fields here when the struct grows, or a
    /// rotation that only touches the new field will serve the stale
    /// token for its full TTL. `authority_host` is in scope because it
    /// selects which AAD cloud minted the token.
    fn cache_key(&self) -> String {
        credential_fingerprint(&[
            &self.tenant_id,
            &self.client_id,
            &self.client_secret,
            self.authority_host.as_deref().unwrap_or(""),
        ])
    }
}

/// Token-endpoint response shape per OAuth2 spec.
#[derive(Deserialize)]
pub(crate) struct TokenResponse {
    pub(crate) access_token: String,
    pub(crate) expires_in: u64,
}

/// Serialises the mints of one cache key and counts the failed ones.
#[derive(Default)]
struct MintSlot {
    lock: tokio::sync::Mutex<()>,
    failures: std::sync::atomic::AtomicU64,
}

#[derive(Clone)]
struct CachedToken {
    access_token: String,
    expires_at: Instant,
}

/// In-process token cache + minter. One instance per
/// `AzureOpenAiBridge`. Cache is keyed by a fingerprint of the whole
/// credential, so ProviderKeys backed by the same app registration
/// share a slot while distinct apps — and a rotated `client_secret`
/// under one app — get their own. Keying by `(tenant_id, client_id)`
/// alone would pin the pre-rotation token for its full TTL, since
/// rotation issues a new secret under the same app registration.
pub(crate) struct TokenMinter {
    pub(crate) client: Client,
    /// Never proxied: the managed-identity endpoint is link-local, so an
    /// egress proxy can never serve it.
    pub(crate) direct_client: Client,
    /// Reads the gateway's environment for `auth_type: default_chain`;
    /// replaced in tests so they need not mutate the process environment.
    pub(crate) env: crate::entra_default_chain::EnvReader,
    /// Where an Azure Arc agent may point at its challenge key file;
    /// replaced in tests, which cannot write to the real directory.
    pub(crate) arc_key_dir: std::path::PathBuf,
    cache: Arc<RwLock<HashMap<String, CachedToken>>>,
    /// One slot per cache key, held while minting, so requests that miss
    /// the cache together wait for one mint instead of each calling the
    /// token endpoint.
    mint_slots: Arc<std::sync::Mutex<HashMap<String, Arc<MintSlot>>>>,
    /// Test-only override for the AAD token endpoint. In production
    /// the URL is derived from the tenant id; tests substitute a
    /// wiremock URI here.
    #[cfg(test)]
    token_endpoint_override: Option<String>,
}

impl TokenMinter {
    pub fn new(client: Client) -> Self {
        Self {
            client,
            direct_client: aisix_gateway::client_builder()
                .no_proxy()
                .build()
                .unwrap_or_else(|_| {
                    Client::builder()
                        .no_proxy()
                        .build()
                        .expect("a client with default settings builds")
                }),
            env: crate::entra_default_chain::process_env(),
            arc_key_dir: crate::entra_default_chain::ARC_KEY_DIR.into(),
            cache: Arc::new(RwLock::new(HashMap::new())),
            mint_slots: Arc::default(),
            #[cfg(test)]
            token_endpoint_override: None,
        }
    }

    /// Test-only seam: replace the `login.microsoftonline.com` host
    /// with this URL. Tenant id is still interpolated into the path
    /// (so the request URL shape is verifiable end-to-end against
    /// wiremock matchers).
    #[cfg(test)]
    pub(crate) fn with_token_endpoint_override(mut self, url: impl Into<String>) -> Self {
        self.token_endpoint_override = Some(url.into());
        self
    }

    /// Resolve an access token for `creds`. Returns the cached token
    /// when one exists and is unexpired; otherwise mints a fresh one
    /// and caches it.
    pub async fn get_token(&self, creds: &AadCredentials) -> Result<String, BridgeError> {
        self.cached(creds.cache_key(), self.mint(creds)).await
    }

    /// The cached token under `key`, or the one `mint` yields — `(token,
    /// expires_in seconds)` — cached until shortly before it expires.
    pub(crate) async fn cached(
        &self,
        key: String,
        mint: impl std::future::Future<Output = Result<(String, u64), BridgeError>>,
    ) -> Result<String, BridgeError> {
        {
            let cache = self.cache.read().await;
            if let Some(cached) = cache.get(&key) {
                if cached.expires_at > Instant::now() {
                    return Ok(cached.access_token.clone());
                }
            }
        }
        let slot = Arc::clone(
            self.mint_slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entry(key.clone())
                .or_default(),
        );
        let failures = slot.failures.load(std::sync::atomic::Ordering::Acquire);
        let minting = slot.lock.lock().await;
        if let Some(cached) = self.cache.read().await.get(&key) {
            if cached.expires_at > Instant::now() {
                return Ok(cached.access_token.clone());
            }
        }
        // The mint this request waited for failed: mint again without
        // queueing behind the others, which would each wait a full mint.
        let _minting = (slot.failures.load(std::sync::atomic::Ordering::Acquire) == failures)
            .then_some(minting);
        let minted = tokio::time::timeout(MINT_TIMEOUT, mint)
            .await
            .unwrap_or_else(|_| {
                Err(BridgeError::Transport(format!(
                    "token mint did not finish within {}s",
                    MINT_TIMEOUT.as_secs()
                )))
            });
        if minted.is_err() {
            slot.failures
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        let (access_token, expires_in_secs) = minted?;
        let cached = CachedToken {
            access_token: access_token.clone(),
            expires_at: Instant::now()
                + Duration::from_secs(expires_in_secs).saturating_sub(TOKEN_REFRESH_SAFETY_MARGIN),
        };
        self.cache.write().await.insert(key, cached);
        Ok(access_token)
    }

    /// Mint a fresh token by POSTing the client_credentials grant
    /// to the AAD token endpoint. Returns `(access_token, expires_in)`.
    async fn mint(&self, creds: &AadCredentials) -> Result<(String, u64), BridgeError> {
        const ISSUER: TokenIssuer = TokenIssuer::AzureAad;
        const PHASE: &str = ISSUER.mint_phase();
        creds.validate()?;
        let endpoint = self.resolve_token_endpoint(creds);
        let resp = self
            .client
            .post(&endpoint)
            .form(&[
                ("grant_type", "client_credentials"),
                ("client_id", &creds.client_id),
                ("client_secret", &creds.client_secret),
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

    /// Resolve the AAD token endpoint URL. Precedence:
    ///   1. `#[cfg(test)]` `token_endpoint_override` — unit-test seam,
    ///      a full fixed URL (tenant not interpolated).
    ///   2. `creds.authority_host` — production override for Azure
    ///      national / sovereign clouds (and the live-e2e mock). The
    ///      tenant + `/oauth2/v2.0/token` path is interpolated onto it.
    ///   3. Default public-cloud authority `login.microsoftonline.com`.
    ///
    /// `authority_host` is validated by [`AadCredentials::validate`]
    /// (bare http(s) origin, no query / fragment) before
    /// this runs, so the only normalisation needed here is trimming a
    /// trailing slash to avoid a `//{tenant}` double slash.
    fn resolve_token_endpoint(&self, creds: &AadCredentials) -> String {
        #[cfg(test)]
        if let Some(base) = &self.token_endpoint_override {
            // Tests get a fixed URL — tenant id is still validated
            // upstream of this call.
            return base.clone();
        }
        let authority = creds
            .authority_host
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("https://login.microsoftonline.com")
            .trim_end_matches('/');
        format!("{authority}/{}/oauth2/v2.0/token", creds.tenant_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{body_string_contains, method};
    use wiremock::{Mock, MockServer, Request, ResponseTemplate};

    #[tokio::test(start_paused = true)]
    async fn a_stalled_mint_gives_up_and_a_waiting_request_mints_again() {
        let minter = TokenMinter::new(Client::new());
        let stalled = minter.cached("k".into(), std::future::pending());
        let waiting = async {
            tokio::task::yield_now().await;
            minter
                .cached("k".into(), async { Ok(("fresh".to_string(), 3600)) })
                .await
        };
        let (stalled, waiting) =
            tokio::time::timeout(MINT_TIMEOUT * 2, async { tokio::join!(stalled, waiting) })
                .await
                .expect("a stalled mint must not hold the requests waiting for it");
        assert!(
            matches!(stalled, Err(BridgeError::Transport(_))),
            "{stalled:?}"
        );
        assert_eq!(waiting.unwrap(), "fresh");
    }

    fn sample_creds() -> AadCredentials {
        AadCredentials {
            tenant_id: "11111111-1111-1111-1111-111111111111".into(),
            client_id: "22222222-2222-2222-2222-222222222222".into(),
            client_secret: "fake-secret-not-a-real-one".into(),
            authority_host: None,
        }
    }

    #[tokio::test]
    async fn mint_posts_client_credentials_grant_with_correct_scope() {
        let server = MockServer::builder().start().await;
        let captured_body: Arc<std::sync::Mutex<Option<String>>> =
            Arc::new(std::sync::Mutex::new(None));
        let captured_for_responder = captured_body.clone();
        Mock::given(method("POST"))
            .and(body_string_contains("grant_type=client_credentials"))
            .respond_with(move |req: &Request| {
                *captured_for_responder.lock().unwrap() =
                    Some(String::from_utf8(req.body.clone()).unwrap());
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "access_token": "aad.minted-by-mock",
                    "expires_in": 3600,
                    "token_type": "Bearer"
                }))
            })
            .mount(&server)
            .await;

        let minter = TokenMinter::new(Client::new()).with_token_endpoint_override(server.uri());
        let token = minter.get_token(&sample_creds()).await.unwrap();
        assert_eq!(token, "aad.minted-by-mock");

        let body = captured_body
            .lock()
            .unwrap()
            .clone()
            .expect("body captured");
        // Form fields per RFC 6749 §4.4 + Microsoft client-credentials docs.
        assert!(body.contains("grant_type=client_credentials"));
        assert!(body.contains("client_id=22222222-2222-2222-2222-222222222222"));
        assert!(body.contains("client_secret=fake-secret-not-a-real-one"));
        assert!(body.contains("scope=https%3A%2F%2Fcognitiveservices.azure.com%2F.default"));
    }

    /// An unreadable token answer is not a model answer: nothing was
    /// served or billed, so it must stay retryable rather than take the
    /// never-retry rule an undecodable 2xx model response gets.
    #[tokio::test]
    async fn an_unreadable_token_answer_is_a_retryable_exchange_failure() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_string("<html>proxy</html>"))
            .mount(&server)
            .await;
        let minter = TokenMinter::new(Client::new()).with_token_endpoint_override(server.uri());
        let err = minter.get_token(&sample_creds()).await.unwrap_err();
        assert!(
            matches!(err, BridgeError::TokenExchangeDecode(_)),
            "got {err:?}"
        );
    }

    #[tokio::test]
    async fn get_token_caches_within_ttl_and_only_calls_endpoint_once() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "aad.cache-hit",
                "expires_in": 3600,
                "token_type": "Bearer"
            })))
            .expect(1)
            .mount(&server)
            .await;
        let minter = TokenMinter::new(Client::new()).with_token_endpoint_override(server.uri());
        let creds = sample_creds();
        for _ in 0..3 {
            assert_eq!(minter.get_token(&creds).await.unwrap(), "aad.cache-hit");
        }
    }

    #[tokio::test]
    async fn cache_separates_distinct_app_registrations_under_same_tenant() {
        // Two apps under the same tenant get distinct cache slots —
        // a regression that keyed only by tenant_id would serve
        // app B's request app A's token (or vice versa). Pin the
        // separation explicitly.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(body_string_contains("client_id=aaaa"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "token-for-app-A",
                "expires_in": 3600,
                "token_type": "Bearer"
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(body_string_contains("client_id=bbbb"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "token-for-app-B",
                "expires_in": 3600,
                "token_type": "Bearer"
            })))
            .mount(&server)
            .await;

        let minter = TokenMinter::new(Client::new()).with_token_endpoint_override(server.uri());
        let app_a = AadCredentials {
            tenant_id: "shared-tenant".into(),
            client_id: "aaaa-aaaa".into(),
            client_secret: "secret-a".into(),
            authority_host: None,
        };
        let app_b = AadCredentials {
            tenant_id: "shared-tenant".into(),
            client_id: "bbbb-bbbb".into(),
            client_secret: "secret-b".into(),
            authority_host: None,
        };
        assert_eq!(minter.get_token(&app_a).await.unwrap(), "token-for-app-A");
        assert_eq!(minter.get_token(&app_b).await.unwrap(), "token-for-app-B");
        // Repeat — both must come from cache, not re-mint.
        assert_eq!(minter.get_token(&app_a).await.unwrap(), "token-for-app-A");
        assert_eq!(minter.get_token(&app_b).await.unwrap(), "token-for-app-B");
    }

    #[tokio::test]
    async fn cache_remints_after_the_client_secret_is_rotated() {
        // Rotating an AAD client secret keeps the app registration —
        // same tenant_id + client_id — so a cache keyed on those alone
        // serves the pre-rotation token for its full hour. The gateway
        // would keep authenticating with the secret the operator just
        // replaced, and report success while doing it.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(body_string_contains("client_secret=secret-old"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "token-from-old-secret",
                "expires_in": 3600,
                "token_type": "Bearer"
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(body_string_contains("client_secret=secret-new"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "token-from-new-secret",
                "expires_in": 3600,
                "token_type": "Bearer"
            })))
            .mount(&server)
            .await;

        let minter = TokenMinter::new(Client::new()).with_token_endpoint_override(server.uri());
        let before = AadCredentials {
            client_secret: "secret-old".into(),
            ..sample_creds()
        };
        let after = AadCredentials {
            client_secret: "secret-new".into(),
            ..sample_creds()
        };
        assert_eq!(
            minter.get_token(&before).await.unwrap(),
            "token-from-old-secret"
        );
        assert_eq!(
            minter.get_token(&after).await.unwrap(),
            "token-from-new-secret",
            "rotated client_secret must mint a fresh token, not reuse the app's cached one"
        );
    }

    #[tokio::test]
    async fn cache_separates_the_same_app_across_authority_hosts() {
        // authority_host selects which AAD cloud minted the token, so a
        // public-cloud token must never be served to a sovereign-cloud
        // request that happens to share tenant_id + client_id.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "token-per-authority",
                "expires_in": 3600,
                "token_type": "Bearer"
            })))
            .expect(2)
            .mount(&server)
            .await;

        let minter = TokenMinter::new(Client::new()).with_token_endpoint_override(server.uri());
        let public = sample_creds();
        let sovereign = AadCredentials {
            authority_host: Some("https://login.microsoftonline.us".into()),
            ..sample_creds()
        };
        minter.get_token(&public).await.unwrap();
        minter.get_token(&sovereign).await.unwrap();
        // `.expect(2)` above is the assertion: two distinct authority
        // hosts must not collapse into one cache slot.
    }

    #[tokio::test]
    async fn token_endpoint_5xx_surfaces_as_upstream_status_with_retry_hint() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(503)
                    .insert_header("Retry-After", "45")
                    .set_body_string("Service Unavailable: please retry"),
            )
            .mount(&server)
            .await;
        let minter = TokenMinter::new(Client::new()).with_token_endpoint_override(server.uri());
        let err = minter.get_token(&sample_creds()).await.err().unwrap();
        match err {
            BridgeError::TokenExchangeStatus {
                status,
                retry_after,
                ..
            } => {
                assert_eq!(status, 503);
                assert_eq!(retry_after, Some(Duration::from_secs(45)));
            }
            other => panic!("expected token exchange status, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn token_endpoint_4xx_invalid_client_surfaces_as_config_error() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(401).set_body_string(
                r#"{"error":"invalid_client","error_description":"AADSTS7000215: Invalid client secret provided"}"#,
            ))
            .mount(&server)
            .await;
        let minter = TokenMinter::new(Client::new()).with_token_endpoint_override(server.uri());
        let err = minter.get_token(&sample_creds()).await.err().unwrap();
        match err {
            BridgeError::TokenExchangeStatus {
                diagnostic: msg, ..
            } => {
                assert!(msg.contains("HTTP 401"));
                assert!(msg.contains("invalid_client"));
            }
            other => panic!("expected token exchange status, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn empty_tenant_id_rejected_before_endpoint_call() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;
        let minter = TokenMinter::new(Client::new()).with_token_endpoint_override(server.uri());
        let creds = AadCredentials {
            tenant_id: "".into(),
            client_id: "abc".into(),
            client_secret: "xyz".into(),
            authority_host: None,
        };
        let err = minter.get_token(&creds).await.err().unwrap();
        match err {
            BridgeError::InvalidUpstreamCredentials(msg) => {
                assert!(msg.contains("tenant_id is empty"));
            }
            other => panic!("expected InvalidUpstreamCredentials, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn tenant_id_with_url_injection_rejected_before_endpoint_call() {
        // A `/` in tenant_id could redirect the token POST to a path
        // the operator never authorized. validate() must catch this
        // before we interpolate into the URL.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;
        let minter = TokenMinter::new(Client::new()).with_token_endpoint_override(server.uri());
        let creds = AadCredentials {
            tenant_id: "../malicious".into(),
            client_id: "abc".into(),
            client_secret: "xyz".into(),
            authority_host: None,
        };
        let err = minter.get_token(&creds).await.err().unwrap();
        match err {
            BridgeError::InvalidUpstreamCredentials(msg) => {
                assert!(msg.contains("URL-control"));
            }
            other => panic!("expected InvalidUpstreamCredentials, got {other:?}"),
        }
    }

    #[test]
    fn tenant_and_client_id_refuse_dot_segments_and_percent() {
        for (tenant_id, client_id) in [
            (".", "abc"),
            ("%2e%2e", "abc"),
            ("t", "."),
            ("t", "a%2Fb"),
            (".\\.", "abc"),
            ("a\\b", "abc"),
            ("t\r", "abc"),
            ("t", "a\u{7f}"),
        ] {
            let creds = AadCredentials {
                tenant_id: tenant_id.into(),
                client_id: client_id.into(),
                client_secret: "xyz".into(),
                authority_host: None,
            };
            assert!(
                matches!(
                    creds.validate(),
                    Err(BridgeError::InvalidUpstreamCredentials(_))
                ),
                "{tenant_id:?}/{client_id:?} must be refused"
            );
        }
        let creds = AadCredentials {
            tenant_id: "contoso.onmicrosoft.com".into(),
            client_id: "11111111-1111-1111-1111-111111111111".into(),
            client_secret: "xyz".into(),
            authority_host: None,
        };
        creds.validate().unwrap();
    }

    // ─── authority_host production seam (ai-gateway#413 / #302 D6.6) ───

    /// The default public-cloud authority is used when `authority_host`
    /// is absent — backward compat for every existing operator who
    /// pasted only `{tenant_id, client_id, client_secret}`.
    #[test]
    fn resolve_token_endpoint_defaults_to_public_cloud_when_authority_absent() {
        let minter = TokenMinter::new(Client::new());
        let creds = sample_creds();
        assert_eq!(
            minter.resolve_token_endpoint(&creds),
            "https://login.microsoftonline.com/11111111-1111-1111-1111-111111111111/oauth2/v2.0/token",
        );
    }

    /// A production `authority_host` (national cloud / sovereign /
    /// live-e2e mock) becomes the origin; the tenant + standard path
    /// are interpolated. This is the production code path — NO
    /// `#[cfg(test)]` override is set, so a regression that ignored
    /// `authority_host` would fail here.
    #[test]
    fn resolve_token_endpoint_honors_authority_host_in_production() {
        let minter = TokenMinter::new(Client::new());
        let creds = AadCredentials {
            tenant_id: "tenant-gov".into(),
            client_id: "app".into(),
            client_secret: "s".into(),
            // US Government cloud authority per Microsoft national-cloud docs.
            authority_host: Some("https://login.microsoftonline.us".into()),
        };
        assert_eq!(
            minter.resolve_token_endpoint(&creds),
            "https://login.microsoftonline.us/tenant-gov/oauth2/v2.0/token",
        );
    }

    /// A trailing slash on `authority_host` must not produce a `//`
    /// double-slash before the tenant segment.
    #[test]
    fn resolve_token_endpoint_trims_authority_host_trailing_slash() {
        let minter = TokenMinter::new(Client::new());
        let creds = AadCredentials {
            tenant_id: "t".into(),
            client_id: "app".into(),
            client_secret: "s".into(),
            authority_host: Some("https://login.microsoftonline.us/".into()),
        };
        assert_eq!(
            minter.resolve_token_endpoint(&creds),
            "https://login.microsoftonline.us/t/oauth2/v2.0/token",
        );
    }

    /// End-to-end through the production path: build the minter WITHOUT
    /// the `#[cfg(test)]` override, point `authority_host` at a wiremock
    /// server, and assert the client-credentials POST lands on the
    /// interpolated `/{tenant}/oauth2/v2.0/token` path. A regression
    /// that POSTed to the wrong path (or to public-cloud regardless of
    /// authority_host) would not match and the mock would 404.
    #[tokio::test]
    async fn mint_via_production_authority_host_posts_to_interpolated_path() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(wiremock::matchers::path("/tenant-xyz/oauth2/v2.0/token"))
            .and(body_string_contains("grant_type=client_credentials"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "aad.gov-cloud-token",
                "expires_in": 3600,
                "token_type": "Bearer"
            })))
            .mount(&server)
            .await;

        // NOTE: no with_token_endpoint_override — exercises the real
        // production resolve_token_endpoint via authority_host.
        let minter = TokenMinter::new(Client::new());
        let creds = AadCredentials {
            tenant_id: "tenant-xyz".into(),
            client_id: "app".into(),
            client_secret: "s".into(),
            authority_host: Some(server.uri()),
        };
        let token = minter.get_token(&creds).await.unwrap();
        assert_eq!(token, "aad.gov-cloud-token");
    }

    #[test]
    fn validate_rejects_authority_host_without_scheme() {
        let creds = AadCredentials {
            tenant_id: "t".into(),
            client_id: "app".into(),
            client_secret: "s".into(),
            authority_host: Some("login.microsoftonline.us".into()),
        };
        let err = creds.validate().err().unwrap();
        match err {
            BridgeError::InvalidUpstreamEndpoint { message: msg, .. } => {
                assert!(msg.contains("http:// or https://"))
            }
            other => panic!("expected invalid upstream endpoint, got {other:?}"),
        }
    }

    #[test]
    fn validate_rejects_authority_host_with_embedded_path() {
        // #435: a path segment would silently redirect the token endpoint
        // (e.g. `.../evil/{tenant}/oauth2/v2.0/token`) — reject it.
        let creds = AadCredentials {
            tenant_id: "t".into(),
            client_id: "app".into(),
            client_secret: "s".into(),
            authority_host: Some("https://login.microsoftonline.us/evil".into()),
        };
        let err = creds.validate().err().unwrap();
        match err {
            BridgeError::InvalidUpstreamEndpoint { message: msg, .. } => assert!(
                msg.contains("bare origin") && msg.contains("no path"),
                "expected a bare-origin/no-path rejection; got {msg}"
            ),
            other => panic!("expected invalid upstream endpoint, got {other:?}"),
        }
    }

    #[test]
    fn validate_allows_authority_host_bare_origin_with_port() {
        // A `host:port` origin (no path) must still validate — the path
        // rejection must not false-positive on the `:port` colon, and a
        // bare trailing slash is tolerated (trimmed at URL-build time).
        for host in [
            "https://login.microsoftonline.us:8443",
            "https://login.microsoftonline.us/",
        ] {
            let creds = AadCredentials {
                tenant_id: "t".into(),
                client_id: "app".into(),
                client_secret: "s".into(),
                authority_host: Some(host.into()),
            };
            assert!(creds.validate().is_ok(), "{host} should validate");
        }
    }

    #[test]
    fn validate_rejects_authority_host_with_backslash_path() {
        // #464 audit: the WHATWG URL parser the HTTP client uses normalizes
        // `\` to `/` on http(s) URLs, so `host\evil` injects a path just like
        // `host/evil` — it must be rejected the same way.
        let creds = AadCredentials {
            tenant_id: "t".into(),
            client_id: "app".into(),
            client_secret: "s".into(),
            authority_host: Some("https://login.microsoftonline.us\\evil".into()),
        };
        let err = creds.validate().err().unwrap();
        match err {
            BridgeError::InvalidUpstreamEndpoint { message: msg, .. } => assert!(
                msg.contains("bare origin") && msg.contains("no path"),
                "expected a bare-origin/no-path rejection; got {msg}"
            ),
            other => panic!("expected invalid upstream endpoint, got {other:?}"),
        }
    }

    #[test]
    fn validate_accepts_authority_host_with_userinfo() {
        let creds = AadCredentials {
            tenant_id: "t".into(),
            client_id: "app".into(),
            client_secret: "s".into(),
            authority_host: Some("https://user:pass@login.example.com".into()),
        };
        creds.validate().expect("userinfo is part of an opaque URL");
    }

    /// Run `f` under a capturing subscriber; returns its result and what it logged.
    async fn capture_logs<T>(f: impl std::future::Future<Output = T>) -> (T, String) {
        #[derive(Clone, Default)]
        struct Buf(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Buf {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let buf = Buf::default();
        let writer = buf.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);
        // A callsite first hit where no subscriber was set has cached "disabled".
        tracing::callsite::rebuild_interest_cache();
        let out = f.await;
        let logged = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        (out, logged)
    }

    /// A loopback address nothing listens on, so a connect is refused at once.
    fn refused_url(path: &str) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}{path}", listener.local_addr().unwrap())
    }

    /// Usage events and logs retain the cause from the failed mint.
    #[tokio::test]
    async fn a_failed_mint_logs_its_cause_and_keeps_the_error_text() {
        let minter =
            TokenMinter::new(Client::new()).with_token_endpoint_override(refused_url("/token"));
        let (result, logged) = capture_logs(minter.get_token(&sample_creds())).await;
        let Err(BridgeError::Transport(text)) = result else {
            panic!("expected a transport failure, got {result:?}");
        };
        assert!(logged.to_lowercase().contains("refused"), "{logged}");
        assert!(text.starts_with("azure aad token mint POST"), "{text}");
        assert!(text.to_lowercase().contains("refused"), "{text}");
        assert!(!logged.contains("fake-secret-not-a-real-one"), "{logged}");
    }
}
