//! Access tokens a provider key's credential is exchanged for.

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use crate::shared_fetch::SharedFetch;
use crate::BridgeError;

/// Refresh cached tokens at least this many seconds before their
/// reported expiry. Prevents a request from picking up a token that
/// expires while the request is mid-flight.
const TOKEN_REFRESH_SAFETY_MARGIN: Duration = Duration::from_secs(60);

/// Longest a token is cached. A login service may name any number of seconds,
/// and an [`Instant`] cannot be moved by all of them.
const MAX_TOKEN_LIFETIME: Duration = Duration::from_secs(30 * 24 * 3600);

/// Longest one token mint may take. Requests that miss the cache together
/// wait for one mint, so a stalled one must give up rather than hold them.
pub const MINT_TIMEOUT: Duration = Duration::from_secs(30);

/// `mint`, failed when it takes longer than `budget`.
pub async fn within(
    budget: Duration,
    mint: impl Future<Output = Result<(String, u64), BridgeError>>,
) -> Result<(String, u64), BridgeError> {
    tokio::time::timeout(budget, mint)
        .await
        .unwrap_or_else(|_| {
            Err(BridgeError::Transport(format!(
                "token mint did not finish within {}s",
                budget.as_secs()
            )))
        })
}

struct CachedToken {
    access_token: String,
    expires_at: Instant,
}

type Tokens = RwLock<HashMap<String, CachedToken>>;
type Mint = SharedFetch<Result<String, BridgeError>>;

/// Tokens by a fingerprint of the credential each was minted for. Clones
/// share one cache.
///
/// A mint is not bounded by the requests waiting for it: each of them stops
/// waiting at its own deadline (see
/// [`with_deadline`](crate::upstream_http::with_deadline)), and the mint goes
/// on for the others and for the cache.
#[derive(Clone, Default)]
pub struct TokenCache {
    tokens: Arc<Tokens>,
    mints: Arc<Mutex<HashMap<String, Arc<Mint>>>>,
}

fn unexpired(tokens: &Tokens, key: &str) -> Option<String> {
    let tokens = tokens.read().unwrap_or_else(PoisonError::into_inner);
    let cached = tokens.get(key)?;
    (cached.expires_at > Instant::now()).then(|| cached.access_token.clone())
}

impl TokenCache {
    /// The token cached under `key`, or the one `mint` yields — `(token,
    /// expires_in seconds)` — within `budget`, cached until shortly before
    /// it expires. Requests that miss the cache together share one mint; one
    /// that found a mint in progress and saw it fail takes part in one more.
    pub async fn get<F>(
        &self,
        key: String,
        budget: Duration,
        mint: impl Fn() -> F,
    ) -> Result<String, BridgeError>
    where
        F: Future<Output = Result<(String, u64), BridgeError>> + Send + 'static,
    {
        if let Some(token) = unexpired(&self.tokens, &key) {
            return Ok(token);
        }
        let shared = Arc::clone(
            self.mints
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(key.clone())
                .or_default(),
        );
        let start = || {
            let (tokens, key, mint) = (Arc::clone(&self.tokens), key.clone(), mint());
            async move {
                if let Some(token) = unexpired(&tokens, &key) {
                    return Ok(token);
                }
                let (access_token, expires_in_secs) = within(budget, mint).await?;
                let expires_at = Instant::now()
                    + Duration::from_secs(expires_in_secs)
                        .min(MAX_TOKEN_LIFETIME)
                        .saturating_sub(TOKEN_REFRESH_SAFETY_MARGIN);
                let cached = CachedToken {
                    access_token: access_token.clone(),
                    expires_at,
                };
                tokens
                    .write()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(key, cached);
                Ok(access_token)
            }
        };
        let mut joined = shared.join(start).await;
        if !joined.started && !matches!(joined.result, Some(Ok(_))) {
            joined = shared.join(start).await;
        }
        joined.result.unwrap_or_else(|| {
            Err(BridgeError::Transport(
                "the token mint ended without a result".into(),
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::upstream_http::with_deadline;

    async fn minted(token: &str, after: Duration) -> Result<(String, u64), BridgeError> {
        tokio::time::sleep(after).await;
        Ok((token.to_string(), 3600))
    }

    #[tokio::test]
    async fn a_token_may_last_any_number_of_seconds() {
        let mint = || async { Ok(("t".to_owned(), u64::MAX)) };
        let cache = TokenCache::default();
        assert_eq!(
            cache.get("k".into(), MINT_TIMEOUT, mint).await.unwrap(),
            "t"
        );
        assert!(unexpired(&cache.tokens, "k").is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn a_stalled_mint_gives_up_and_a_waiting_request_mints_again() {
        let cache = TokenCache::default();
        let stalled = cache.get("k".into(), MINT_TIMEOUT, std::future::pending);
        let waiting = async {
            tokio::task::yield_now().await;
            cache
                .get("k".into(), MINT_TIMEOUT, || minted("fresh", Duration::ZERO))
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

    /// The request that started the mint times out at its own deadline, and
    /// the one that joined it still gets that mint's token.
    #[tokio::test]
    async fn a_request_past_its_deadline_leaves_the_mint_to_the_others() {
        let cache = TokenCache::default();
        let first = with_deadline(
            Some(Duration::from_millis(50)),
            Instant::now(),
            cache.get("k".into(), MINT_TIMEOUT, || {
                minted("shared", Duration::from_millis(300))
            }),
        );
        let second = async {
            tokio::time::sleep(Duration::from_millis(10)).await;
            cache
                .get("k".into(), MINT_TIMEOUT, || {
                    minted("another", Duration::ZERO)
                })
                .await
        };
        let (first, second) = tokio::join!(first, second);
        assert!(
            matches!(first, Err(BridgeError::Timeout { .. })),
            "{first:?}"
        );
        assert_eq!(second.unwrap(), "shared");
    }
}
