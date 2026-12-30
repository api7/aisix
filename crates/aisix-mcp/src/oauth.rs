//! OAuth 2.0 client-credentials token minting for upstream MCP servers.
//!
//! When an upstream is registered with `auth_type: oauth2`, the gateway mints
//! its own access token at the server's token endpoint (RFC 6749 §4.4, the
//! machine-to-machine grant) and presents it as `Authorization: Bearer
//! <access_token>`. The token is a gateway-held credential: the calling
//! agent's AISIX key is never forwarded upstream, in line with the MCP
//! authorization spec's no-token-passthrough requirement.
//!
//! Tokens are cached process-globally by token endpoint, authentication method,
//! client credentials, and scopes until shortly before expiry. [`invalidate`]
//! drops an entry early when the upstream rejects the token.

use std::sync::OnceLock;
use std::time::Duration;

use aisix_core::McpTokenEndpointAuthMethod;
use base64::{engine::general_purpose::STANDARD, Engine};
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use url::form_urlencoded;

use crate::bridge::{OAuthClientConfig, DEFAULT_UPSTREAM_TIMEOUT};
use crate::error::{McpError, ToolCallFailure};
use crate::token_cache::{expires_in_secs, token_lifetime, Flights, TokenCache};

/// Process-global token cache. Entries are evicted only by 401-invalidation or
/// key rotation, so tokens for deleted servers linger until restart — the map
/// is bounded by the set of distinct configs ever seen (~100 bytes each), which
/// is acceptable.
fn cache() -> &'static TokenCache {
    static CACHE: OnceLock<TokenCache> = OnceLock::new();
    CACHE.get_or_init(|| TokenCache::new(None))
}

fn flights() -> &'static Flights<McpError> {
    static FLIGHTS: OnceLock<Flights<McpError>> = OnceLock::new();
    FLIGHTS.get_or_init(Flights::new)
}

/// Shared HTTP client for token fetches, bounded per request by the same
/// default deadline as any other upstream MCP operation. Redirects are
/// disabled: a token endpoint never legitimately redirects, and following one
/// would re-POST the secret-bearing form to wherever it points (307/308 keep
/// the body; a chain may even downgrade to plain HTTP).
pub(crate) fn http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        aisix_gateway::client_builder()
            .timeout(DEFAULT_UPSTREAM_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            // Building a client with only a timeout and redirect policy set
            // cannot fail on any supported platform; fall back to the default
            // client if it does.
            .unwrap_or_default()
    })
}

/// Two servers sharing one OAuth client but requesting different scopes or
/// using different authentication methods must mint their tokens separately.
/// The secret is folded in as a digest — never in plaintext — so a rotated
/// secret can never reuse the previous secret's token. Each component is
/// length-prefixed so no crafted field value can shift a boundary and make
/// two distinct configs collide.
fn cache_key(cfg: &OAuthClientConfig) -> String {
    let secret_digest = hex::encode(aws_lc_rs::digest::digest(
        &aws_lc_rs::digest::SHA256,
        cfg.client_secret.as_bytes(),
    ));
    let joined_scopes = cfg.scopes.join(" ");
    format!(
        "{:?}\x1f{}:{}\x1f{}:{}\x1f{}\x1f{}:{}",
        cfg.token_endpoint_auth_method,
        cfg.token_url.len(),
        cfg.token_url,
        cfg.client_id.len(),
        cfg.client_id,
        secret_digest,
        joined_scopes.len(),
        joined_scopes
    )
}

const TOKEN_REQUEST_TIMEOUT: &str = "upstream OAuth token request timed out";

pub(crate) async fn token(
    cfg: &OAuthClientConfig,
    deadline: tokio::time::Instant,
) -> Result<String, McpError> {
    tokio::time::timeout_at(deadline, get_or_fetch(cfg))
        .await
        .map_err(|_| McpError::credential_failure(TOKEN_REQUEST_TIMEOUT))?
}

/// Return the cached access token for `cfg`, minting a fresh one at the token
/// endpoint on a miss or when the cached token is within
/// [`crate::token_cache::EXPIRY_SKEW`] of expiry.
///
/// A config missing `client_id`, the client secret, or `token_url` fails here
/// with a clean error (no panic): the mis-configured server simply becomes
/// unavailable, like any upstream that cannot be reached.
async fn get_or_fetch(cfg: &OAuthClientConfig) -> Result<String, McpError> {
    let missing: Vec<_> = [
        ("client_id", &cfg.client_id),
        ("secret", &cfg.client_secret),
        ("token_url", &cfg.token_url),
    ]
    .into_iter()
    .filter_map(|(name, value)| value.is_empty().then_some(name))
    .collect();
    if !missing.is_empty() {
        return Err(McpError::credential_failure(format!(
            "oauth2 upstream auth is missing {}",
            missing.join(", ")
        )));
    }

    let fetch = || {
        let cfg = cfg.clone();
        async move { fetch_token(&cfg).await }
    };
    flights()
        .get_or_fetch(cache(), cache_key(cfg), fetch, || {
            McpError::credential_failure("the upstream OAuth token request was interrupted")
        })
        .await
}

/// Drop the cached token for `cfg`, forcing the next [`get_or_fetch`] to
/// re-mint. Called when the upstream rejects the presented token with `401`
/// (revoked, or expired earlier than `expires_in` promised).
pub(crate) fn invalidate(cfg: &OAuthClientConfig) {
    cache().remove(&cache_key(cfg));
}

/// Token endpoint success payload (RFC 6749 §5.1). Unknown fields (`scope`,
/// `refresh_token`, …) are ignored; `token_type` is not needed — the gateway
/// always presents the token as `Bearer`.
#[derive(Deserialize)]
struct TokenResponse {
    access_token: Option<String>,
    /// A number or a numeric string, as [`expires_in_secs`] reads it.
    #[serde(default)]
    expires_in: Option<serde_json::Value>,
}

/// Read a credential response outside upstream body capture.
pub(crate) async fn read_token_response<T: DeserializeOwned>(
    response: reqwest::Response,
    endpoint: &'static str,
) -> Result<T, String> {
    // reqwest tags both a failed body read and invalid JSON as decode errors.
    let bytes = response.bytes().await.map_err(|error| {
        let reason = if error.is_timeout() {
            format!("reading the response from the {endpoint} timed out")
        } else if let Some(cause) = aisix_gateway::upstream_http::transport_diagnostic(&error) {
            format!("could not read the response from the {endpoint}: {cause}")
        } else {
            format!("could not read the response from the {endpoint}")
        };
        aisix_gateway::log_body_read_causes(&error.without_url());
        reason
    })?;
    serde_json::from_slice(&bytes)
        .map_err(|_| format!("{endpoint} returned a malformed token response"))
}

/// POST the client-credentials grant to the token endpoint and return the
/// minted `(access_token, lifetime)`.
///
/// Error hygiene: the request carries the client secret, so the form body is
/// never logged or echoed into errors; error responses are reported by status
/// only (identity providers may reflect request parameters into their error
/// payloads).
async fn fetch_token(cfg: &OAuthClientConfig) -> Result<(String, Duration), McpError> {
    let request = http_client().post(&cfg.token_url);
    let mut form = vec![("grant_type", "client_credentials")];
    let request = match cfg.token_endpoint_auth_method {
        McpTokenEndpointAuthMethod::ClientSecretBasic => {
            // RFC 6749 §2.3.1 form-encodes each credential before joining them.
            let client_id: String =
                form_urlencoded::byte_serialize(cfg.client_id.as_bytes()).collect();
            let secret: String =
                form_urlencoded::byte_serialize(cfg.client_secret.as_bytes()).collect();
            let value = STANDARD.encode(format!("{client_id}:{secret}"));
            let mut authorization = HeaderValue::from_str(&format!("Basic {value}"))
                .expect("Base64 is valid in an Authorization header");
            authorization.set_sensitive(true);
            // Replace any Authorization header reqwest derived from URL userinfo.
            request.headers(HeaderMap::from_iter([(AUTHORIZATION, authorization)]))
        }
        McpTokenEndpointAuthMethod::ClientSecretPost => {
            form.push(("client_id", cfg.client_id.as_str()));
            form.push(("client_secret", cfg.client_secret.as_str()));
            request
        }
    };
    let joined_scopes;
    if !cfg.scopes.is_empty() {
        joined_scopes = cfg.scopes.join(" ");
        form.push(("scope", joined_scopes.as_str()));
    }

    let response = request.form(&form).send().await.map_err(|e| {
        let reason = if e.is_timeout() {
            TOKEN_REQUEST_TIMEOUT
        } else if e.is_connect() {
            "upstream OAuth token endpoint connection failed"
        } else if e.is_builder() {
            "upstream OAuth token request could not be built"
        } else {
            "upstream OAuth token request failed"
        };
        let diagnostic = aisix_gateway::upstream_http::transport_diagnostic(&e)
            .map_or_else(|| reason.to_string(), |cause| format!("{reason}: {cause}"));
        McpError::Upstream {
            failure: ToolCallFailure::CredentialUnavailable(diagnostic),
            detail: format!("{reason}: {}", aisix_gateway::transport_error_message(&e)),
        }
    })?;

    let status = response.status();
    if !status.is_success() {
        return Err(McpError::credential_failure(format!(
            "upstream OAuth token endpoint returned HTTP {status}"
        )));
    }

    let token: TokenResponse = read_token_response(response, "upstream OAuth token endpoint")
        .await
        .map_err(McpError::credential_failure)?;
    let access_token = token.access_token.ok_or_else(|| {
        McpError::credential_failure("upstream OAuth token endpoint returned no access_token")
    })?;
    if access_token.is_empty() {
        return Err(McpError::credential_failure(
            "upstream OAuth token endpoint returned an empty access_token",
        ));
    }
    let expires_in = token.expires_in.as_ref().and_then(expires_in_secs);
    Ok((access_token, token_lifetime(expires_in)))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use super::*;

    /// How a test token endpoint answers.
    #[derive(Clone)]
    enum TokenEndpointBehavior {
        /// `200` with `access_token: "tok-<n>"` (`n` = 1-based request count)
        /// and this `expires_in` (`None` → field omitted).
        Mint {
            expires_in: Option<serde_json::Value>,
        },
        /// A fixed status + fixed body.
        Static {
            status: axum::http::StatusCode,
            body: &'static str,
        },
    }

    #[derive(Clone)]
    struct TokenEndpointState {
        behavior: TokenEndpointBehavior,
        hits: Arc<AtomicUsize>,
        /// Every decoded form body, for asserting the request shape.
        requests: Arc<Mutex<Vec<HashMap<String, String>>>>,
    }

    struct TokenEndpoint {
        addr: SocketAddr,
        hits: Arc<AtomicUsize>,
        requests: Arc<Mutex<Vec<HashMap<String, String>>>>,
    }

    impl TokenEndpoint {
        fn url(&self) -> String {
            format!("http://{}/oauth/token", self.addr)
        }

        fn hits(&self) -> usize {
            self.hits.load(Ordering::SeqCst)
        }

        fn request(&self, index: usize) -> HashMap<String, String> {
            self.requests.lock().expect("requests lock")[index].clone()
        }
    }

    async fn handle_token_request(
        axum::extract::State(state): axum::extract::State<TokenEndpointState>,
        axum::extract::Form(form): axum::extract::Form<HashMap<String, String>>,
    ) -> axum::response::Response {
        use axum::response::IntoResponse;
        let n = state.hits.fetch_add(1, Ordering::SeqCst) + 1;
        state.requests.lock().expect("requests lock").push(form);
        match &state.behavior {
            TokenEndpointBehavior::Mint { expires_in } => {
                let mut body = serde_json::json!({
                    "access_token": format!("tok-{n}"),
                    "token_type": "Bearer",
                });
                if let Some(expires_in) = expires_in {
                    body["expires_in"] = expires_in.clone();
                }
                axum::Json(body).into_response()
            }
            TokenEndpointBehavior::Static { status, body } => (*status, *body).into_response(),
        }
    }

    /// Stand up a real token endpoint on an ephemeral port. Each test gets
    /// its own port, so `token_url`-keyed cache entries never collide across
    /// tests sharing the process-global cache.
    async fn spawn_token_endpoint(behavior: TokenEndpointBehavior) -> TokenEndpoint {
        let state = TokenEndpointState {
            behavior,
            hits: Arc::new(AtomicUsize::new(0)),
            requests: Arc::new(Mutex::new(Vec::new())),
        };
        let hits = state.hits.clone();
        let requests = state.requests.clone();
        let app = axum::Router::new()
            .route("/oauth/token", axum::routing::post(handle_token_request))
            .with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("serve");
        });
        TokenEndpoint {
            addr,
            hits,
            requests,
        }
    }

    /// Every call mints a UNIQUE `client_id`. The token cache is
    /// process-global; each test binds its endpoint on an ephemeral port, but
    /// the OS can hand a later test the port a finished test just
    /// released — with identical ids that collides the cache key, and
    /// the later test is served the earlier test's token while its own
    /// endpoint records zero hits (observed as CI flakes on
    /// `second_call_within_expiry_hits_the_cache`). A per-call id keeps
    /// every test's cache slice disjoint no matter how ports recycle.
    fn config(token_url: String) -> OAuthClientConfig {
        static NEXT_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        OAuthClientConfig {
            client_id: format!("cid-{n}"),
            client_secret: "s3cret".to_string(),
            token_url,
            token_endpoint_auth_method: McpTokenEndpointAuthMethod::default(),
            scopes: Vec::new(),
        }
    }

    #[tokio::test]
    async fn mints_token_with_client_credentials_form() {
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Mint {
            expires_in: Some(3600.into()),
        })
        .await;
        let cfg = config(endpoint.url());

        let token = get_or_fetch(&cfg).await.expect("mint token");
        assert_eq!(token, "tok-1");

        // The grant is the urlencoded client-credentials shape (RFC 6749
        // §4.4.2), with no `scope` parameter when no scopes are configured.
        let form = endpoint.request(0);
        assert_eq!(
            form.get("grant_type").map(String::as_str),
            Some("client_credentials")
        );
        assert_eq!(
            form.get("client_id").map(String::as_str),
            Some(cfg.client_id.as_str())
        );
        assert_eq!(
            form.get("client_secret").map(String::as_str),
            Some("s3cret")
        );
        assert!(
            !form.contains_key("scope"),
            "no scope param when scopes are empty"
        );
    }

    #[tokio::test]
    async fn second_call_within_expiry_hits_the_cache() {
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Mint {
            expires_in: Some(3600.into()),
        })
        .await;
        let cfg = config(endpoint.url());

        assert_eq!(get_or_fetch(&cfg).await.expect("first"), "tok-1");
        assert_eq!(get_or_fetch(&cfg).await.expect("second"), "tok-1");
        assert_eq!(endpoint.hits(), 1, "second call must be served from cache");
    }

    #[tokio::test]
    async fn missing_expires_in_defaults_to_a_cacheable_lifetime() {
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Mint { expires_in: None }).await;
        let cfg = config(endpoint.url());

        assert_eq!(get_or_fetch(&cfg).await.expect("first"), "tok-1");
        assert_eq!(get_or_fetch(&cfg).await.expect("second"), "tok-1");
        assert_eq!(endpoint.hits(), 1, "default lifetime must allow caching");
    }

    #[tokio::test]
    async fn expires_in_sent_as_a_string_is_read_as_seconds() {
        for (expires_in, mints) in [("3600", 1), ("10", 2)] {
            let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Mint {
                expires_in: Some(expires_in.into()),
            })
            .await;
            let cfg = config(endpoint.url());

            assert_eq!(get_or_fetch(&cfg).await.expect("first"), "tok-1");
            get_or_fetch(&cfg).await.expect("second");
            assert_eq!(endpoint.hits(), mints, "expires_in: {expires_in:?}");
        }
    }

    #[tokio::test]
    async fn token_expiring_within_the_skew_is_refetched() {
        // `expires_in` below EXPIRY_SKEW: valid to hand out now, but stale
        // for reuse — the second call must mint a fresh token (no sleeping).
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Mint {
            expires_in: Some(10.into()),
        })
        .await;
        let cfg = config(endpoint.url());

        assert_eq!(get_or_fetch(&cfg).await.expect("first"), "tok-1");
        assert_eq!(get_or_fetch(&cfg).await.expect("second"), "tok-2");
        assert_eq!(endpoint.hits(), 2, "near-expiry token must be refetched");
    }

    #[tokio::test]
    async fn rotated_client_secret_never_reuses_the_old_token() {
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Mint {
            expires_in: Some(3600.into()),
        })
        .await;
        let cfg = config(endpoint.url());
        assert_eq!(get_or_fetch(&cfg).await.expect("first"), "tok-1");

        let rotated = OAuthClientConfig {
            client_secret: "rotated".to_string(),
            ..cfg.clone()
        };
        assert_eq!(
            get_or_fetch(&rotated).await.expect("rotated"),
            "tok-2",
            "a rotated secret is a different cache key and must re-mint"
        );
        assert_eq!(endpoint.hits(), 2);

        // The original secret's entry is untouched.
        assert_eq!(get_or_fetch(&cfg).await.expect("original"), "tok-1");
        assert_eq!(endpoint.hits(), 2);
    }

    #[tokio::test]
    async fn invalidate_forces_a_refetch() {
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Mint {
            expires_in: Some(3600.into()),
        })
        .await;
        let cfg = config(endpoint.url());

        assert_eq!(get_or_fetch(&cfg).await.expect("first"), "tok-1");
        invalidate(&cfg);
        assert_eq!(get_or_fetch(&cfg).await.expect("after invalidate"), "tok-2");
        assert_eq!(endpoint.hits(), 2);
    }

    #[tokio::test]
    async fn token_endpoint_auth_methods_have_separate_cache_entries() {
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Mint {
            expires_in: Some(3600.into()),
        })
        .await;
        let post = config(endpoint.url());
        let basic = OAuthClientConfig {
            token_endpoint_auth_method: McpTokenEndpointAuthMethod::ClientSecretBasic,
            ..post.clone()
        };

        assert_eq!(get_or_fetch(&post).await.unwrap(), "tok-1");
        assert_eq!(get_or_fetch(&basic).await.unwrap(), "tok-2");
        assert_eq!(get_or_fetch(&basic).await.unwrap(), "tok-2");
        invalidate(&basic);
        assert_eq!(get_or_fetch(&post).await.unwrap(), "tok-1");
        assert_eq!(get_or_fetch(&basic).await.unwrap(), "tok-3");
        assert_eq!(endpoint.hits(), 3);
    }

    #[tokio::test]
    async fn rejected_basic_credentials_do_not_fall_back_to_post() {
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Static {
            status: axum::http::StatusCode::UNAUTHORIZED,
            body: "invalid_client",
        })
        .await;
        let cfg = OAuthClientConfig {
            token_endpoint_auth_method: McpTokenEndpointAuthMethod::ClientSecretBasic,
            ..config(endpoint.url())
        };

        let err = get_or_fetch(&cfg).await.expect_err("Basic must fail");
        assert!(err.to_string().contains("HTTP 401"));
        assert_eq!(endpoint.hits(), 1);
    }

    #[tokio::test]
    async fn scopes_are_joined_with_spaces() {
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Mint {
            expires_in: Some(3600.into()),
        })
        .await;
        let cfg = OAuthClientConfig {
            scopes: vec!["read".to_string(), "write".to_string()],
            ..config(endpoint.url())
        };

        get_or_fetch(&cfg).await.expect("mint token");
        let form = endpoint.request(0);
        assert_eq!(form.get("scope").map(String::as_str), Some("read write"));
    }

    #[tokio::test]
    async fn error_statuses_and_malformed_bodies_fail_cleanly() {
        // 500 with a body that must never be echoed into the error.
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Static {
            status: axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            body: "identity provider exploded: client_secret=echoed-back",
        })
        .await;
        let cfg = config(endpoint.url());
        let err = get_or_fetch(&cfg).await.expect_err("500 must fail");
        let msg = err.to_string();
        assert!(msg.contains("HTTP 500"), "status should be reported: {msg}");
        assert!(
            !msg.contains("echoed-back") && !msg.contains("s3cret"),
            "neither the response body nor the secret may leak: {msg}"
        );

        // 200 but not JSON.
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Static {
            status: axum::http::StatusCode::OK,
            body: "not json",
        })
        .await;
        let err = get_or_fetch(&config(endpoint.url()))
            .await
            .expect_err("malformed body must fail");
        assert!(err.to_string().contains("malformed"), "got: {err}");

        // 200 JSON but no access_token.
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Static {
            status: axum::http::StatusCode::OK,
            body: r#"{"token_type":"Bearer"}"#,
        })
        .await;
        let err = get_or_fetch(&config(endpoint.url()))
            .await
            .expect_err("missing access_token must fail");
        assert_eq!(
            err.tool_call_failure().unwrap().error_message(),
            "upstream OAuth token endpoint returned no access_token"
        );

        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Static {
            status: axum::http::StatusCode::OK,
            body: r#"{"access_token":""}"#,
        })
        .await;
        let err = get_or_fetch(&config(endpoint.url()))
            .await
            .expect_err("empty access_token must fail");
        assert_eq!(
            err.tool_call_failure().unwrap().error_message(),
            "upstream OAuth token endpoint returned an empty access_token"
        );
    }

    #[tokio::test]
    async fn same_client_different_scopes_mint_distinct_tokens() {
        // Two servers sharing one OAuth client (same IdP, client_id, secret)
        // but requesting different scopes must never share a cached token —
        // one would be presented a token minted for the other's scopes.
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Mint {
            expires_in: Some(3600.into()),
        })
        .await;
        // One base config, cloned: the test's subject is SAME client id +
        // secret with different scopes (two `config()` calls would get
        // distinct ids and stop testing that).
        let base = config(endpoint.url());
        let read_cfg = OAuthClientConfig {
            scopes: vec!["read".to_string()],
            ..base.clone()
        };
        let write_cfg = OAuthClientConfig {
            scopes: vec!["write".to_string()],
            ..base
        };

        assert_eq!(get_or_fetch(&read_cfg).await.expect("read"), "tok-1");
        assert_eq!(get_or_fetch(&write_cfg).await.expect("write"), "tok-2");
        assert_eq!(endpoint.hits(), 2, "different scopes must mint separately");
        assert_eq!(
            endpoint.request(1).get("scope").map(String::as_str),
            Some("write")
        );
        // Each scope set keeps its own cached token.
        assert_eq!(get_or_fetch(&read_cfg).await.expect("read again"), "tok-1");
        assert_eq!(endpoint.hits(), 2);
    }

    #[tokio::test]
    async fn absurd_expires_in_is_clamped_not_panicking() {
        // A hostile IdP can return any u64; an unclamped
        // `Instant::now() + Duration::from_secs(u64::MAX)` overflows and
        // panics the connect task.
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Mint {
            expires_in: Some(u64::MAX.into()),
        })
        .await;
        let cfg = config(endpoint.url());
        assert_eq!(get_or_fetch(&cfg).await.expect("clamped mint"), "tok-1");
        // Still cached (clamped lifetime is far above the skew).
        assert_eq!(get_or_fetch(&cfg).await.expect("cached"), "tok-1");
        assert_eq!(endpoint.hits(), 1);
    }

    #[tokio::test]
    async fn token_endpoint_redirects_are_refused() {
        // A token endpoint never legitimately redirects; following one would
        // re-POST the secret-bearing form to wherever it points. The client
        // must refuse and fail with the redirect status, not follow it.
        let endpoint = spawn_token_endpoint(TokenEndpointBehavior::Static {
            status: axum::http::StatusCode::TEMPORARY_REDIRECT,
            body: "",
        })
        .await;
        let err = get_or_fetch(&config(endpoint.url()))
            .await
            .expect_err("redirect must fail");
        assert!(
            err.to_string().contains("HTTP 307"),
            "redirect should surface as its status: {err}"
        );
        assert_eq!(endpoint.hits(), 1, "the redirect must not be followed");
    }

    #[tokio::test]
    async fn incomplete_config_fails_without_contacting_anything() {
        for broken in [
            OAuthClientConfig {
                token_url: String::new(),
                ..config("ignored".to_string())
            },
            OAuthClientConfig {
                client_id: String::new(),
                ..config("http://127.0.0.1:9/oauth/token".to_string())
            },
            OAuthClientConfig {
                client_secret: String::new(),
                ..config("http://127.0.0.1:9/oauth/token".to_string())
            },
        ] {
            let err = get_or_fetch(&broken)
                .await
                .expect_err("incomplete oauth2 config must fail cleanly");
            assert!(
                err.to_string().contains("oauth2"),
                "error should name the misconfiguration: {err}"
            );
        }
    }

    #[tokio::test]
    async fn a_failed_token_request_names_its_cause() {
        let err = get_or_fetch(&config("http://127.0.0.1:1/oauth/token".to_string()))
            .await
            .expect_err("nothing listens");
        let text = err.to_string();
        assert!(text.to_lowercase().contains("refused"), "{text}");
        assert!(!text.contains("s3cret"), "{text}");
    }
}
