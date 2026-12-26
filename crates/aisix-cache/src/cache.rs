//! [`Cache`] trait — the storage seam every backend implements against.
//!
//! Returning `Result<Option<…>, _>` rather than `Result<…, NotFound>`
//! makes the call site read naturally: cache miss is an expected control
//! flow, not an error.
//!
//! Held behind `Arc<dyn Cache>` in `ProxyState`. Trait objects need
//! `async_trait` until native async-fn-in-traits become dyn-compatible.

use aisix_gateway::ChatResponse;
use async_trait::async_trait;
use std::time::Duration;

#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    #[error("cache backend error: {0}")]
    Backend(String),
}

/// Outcome of a cache lookup. Public so the proxy can attach the
/// `x-aisix-cache: hit|miss` header without owning string literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheOutcome {
    Hit,
    Miss,
}

impl CacheOutcome {
    pub fn as_header_value(self) -> &'static str {
        match self {
            CacheOutcome::Hit => "hit",
            CacheOutcome::Miss => "miss",
        }
    }
}

#[async_trait]
pub trait Cache: Send + Sync + 'static {
    async fn get(&self, key: &str) -> Result<Option<ChatResponse>, CacheError>;
    async fn put(&self, key: &str, value: ChatResponse) -> Result<(), CacheError>;

    /// Insert with an explicit TTL override. Used by the proxy when
    /// the matching `CachePolicy` carries a `ttl_seconds` value, so
    /// each entry expires according to its own policy rather than the
    /// cache backend's global TTL. Backends that can't honor
    /// per-entry TTL must document the gap; the default impl falls
    /// back to `put` (= the backend's global TTL) so adding a new
    /// backend doesn't have to ship per-entry support up front.
    async fn put_with_ttl(
        &self,
        key: &str,
        value: ChatResponse,
        _ttl: Duration,
    ) -> Result<(), CacheError> {
        self.put(key, value).await
    }

    /// Whether this cache backend will admit `(key, value)` rather than
    /// bypassing admission due to per-entry size limits.
    fn accepts_entry(&self, _key: &str, _value: &ChatResponse) -> bool {
        true
    }

    /// Remove any existing entry stored under `key`.
    async fn invalidate(&self, _key: &str) -> Result<(), CacheError> {
        Ok(())
    }

    /// Entries held in this process, for an in-process store; `None` for
    /// a shared backend whose contents live elsewhere.
    fn local_entry_count(&self) -> Option<u64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_outcome_emits_canonical_header_string() {
        assert_eq!(CacheOutcome::Hit.as_header_value(), "hit");
        assert_eq!(CacheOutcome::Miss.as_header_value(), "miss");
    }
}
