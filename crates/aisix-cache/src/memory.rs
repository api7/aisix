//! In-memory backend backed by `moka`.
//!
//! TTL strategy:
//! - The constructor's `ttl` argument is the **fallback** TTL — used
//!   when the proxy calls `put` (no per-policy override available).
//! - When the proxy calls `put_with_ttl` it ships the matching
//!   `CachePolicy::ttl_seconds`. Each entry then expires according to
//!   its own policy. moka's `Expiry` trait reads the per-entry TTL
//!   we stash next to the response.

use aisix_gateway::ChatResponse;
use async_trait::async_trait;
use moka::future::Cache as MokaCache;
use moka::Expiry;
use std::time::{Duration, Instant};

use crate::cache::{Cache, CacheError};

pub const DEFAULT_TTL: Duration = Duration::from_secs(300);
pub const DEFAULT_CAPACITY: u64 = 10_000;
/// Default Moka byte-weight target for an [`MemoryCache`] instance (256 MiB).
///
/// Note that Moka enforces `max_capacity` asynchronously during background/amortized
/// TinyLFU maintenance rather than as a synchronous hard admission cap or process RSS bound.
pub const DEFAULT_MAX_BYTES: u64 = 256 * 1024 * 1024;
/// Single responses larger than 4 MiB synchronously bypass the in-memory cache
/// at admission so one outlier cannot evict thousands of normal entries.
pub const DEFAULT_MAX_ENTRY_BYTES: usize = 4 * 1024 * 1024;

fn exact_entry_bytes(key: &str, response: &ChatResponse) -> usize {
    std::mem::size_of::<String>()
        + key.len()
        + std::mem::size_of::<Entry>()
        + response.cached_heap_bytes()
}

/// What we actually store inside moka — the response, the per-entry TTL,
/// and the precomputed moka entry weight.
#[derive(Debug, Clone)]
struct Entry {
    response: ChatResponse,
    ttl: Duration,
    weight: u32,
}

#[derive(Debug)]
pub struct MemoryCache {
    inner: MokaCache<String, Entry>,
    /// Fallback TTL used by the no-override `put` path. Kept for the
    /// `ttl()` accessor + tests; not consulted by the Expiry impl.
    ttl: Duration,
    /// Single-entry byte ceiling (`None` on the entry-count constructor).
    max_entry_bytes: Option<usize>,
    /// Minimum moka weight per entry. On `with_defaults()`, set to
    /// `DEFAULT_MAX_BYTES.div_ceil(DEFAULT_CAPACITY)` so small responses
    /// remain bounded by `<= DEFAULT_CAPACITY` entries as well as
    /// `DEFAULT_MAX_BYTES`.
    min_entry_weight: usize,
}

/// Per-entry expiry that defers to the value's stashed `ttl`.
/// A write over an existing entry starts its life again; a read does not
/// extend it (semantic is "expires N seconds from insert", not "expires N
/// seconds from last access").
struct PerEntryExpiry;

impl Expiry<String, Entry> for PerEntryExpiry {
    fn expire_after_create(
        &self,
        _key: &String,
        value: &Entry,
        _current_time: Instant,
    ) -> Option<Duration> {
        Some(value.ttl)
    }

    fn expire_after_update(
        &self,
        _key: &String,
        value: &Entry,
        _updated_at: Instant,
        _duration_until_expiry: Option<Duration>,
    ) -> Option<Duration> {
        Some(value.ttl)
    }
}

impl MemoryCache {
    pub fn new(ttl: Duration, capacity: u64) -> Self {
        let inner = MokaCache::builder()
            .max_capacity(capacity)
            .expire_after(PerEntryExpiry)
            .build();
        Self {
            inner,
            ttl,
            max_entry_bytes: None,
            min_entry_weight: 1,
        }
    }

    /// Construct an in-memory exact cache with an asynchronous Moka byte-weight
    /// target (`max_bytes`) and a synchronous per-entry size ceiling (`max_entry_bytes`).
    pub fn with_byte_budget(ttl: Duration, max_bytes: u64, max_entry_bytes: usize) -> Self {
        Self::with_byte_and_entry_floor(ttl, max_bytes, max_entry_bytes, 1)
    }

    fn with_byte_and_entry_floor(
        ttl: Duration,
        max_bytes: u64,
        max_entry_bytes: usize,
        min_entry_weight: usize,
    ) -> Self {
        let inner = MokaCache::builder()
            .weigher(|_key: &String, value: &Entry| -> u32 { value.weight })
            .max_capacity(max_bytes)
            .expire_after(PerEntryExpiry)
            .build();
        let effective_max_entry =
            max_entry_bytes.min(usize::try_from(max_bytes).unwrap_or(usize::MAX));
        Self {
            inner,
            ttl,
            max_entry_bytes: Some(effective_max_entry),
            min_entry_weight: min_entry_weight.max(1),
        }
    }

    pub fn with_defaults() -> Self {
        let floor = DEFAULT_MAX_BYTES.div_ceil(DEFAULT_CAPACITY) as usize;
        Self::with_byte_and_entry_floor(
            DEFAULT_TTL,
            DEFAULT_MAX_BYTES,
            DEFAULT_MAX_ENTRY_BYTES,
            floor,
        )
    }

    pub fn ttl(&self) -> Duration {
        self.ttl
    }

    pub fn weighted_size(&self) -> u64 {
        self.inner.weighted_size()
    }
}

impl Default for MemoryCache {
    fn default() -> Self {
        Self::with_defaults()
    }
}

#[async_trait]
impl Cache for MemoryCache {
    /// moka's own count: O(1), and it trails inserts and expiries until
    /// the cache runs its pending maintenance.
    fn local_entry_count(&self) -> Option<u64> {
        Some(self.inner.entry_count())
    }

    async fn get(&self, key: &str) -> Result<Option<ChatResponse>, CacheError> {
        Ok(self.inner.get(key).await.map(|e| e.response))
    }

    async fn put(&self, key: &str, value: ChatResponse) -> Result<(), CacheError> {
        self.put_with_ttl(key, value, self.ttl).await
    }

    fn accepts_entry(&self, key: &str, value: &ChatResponse) -> bool {
        self.max_entry_bytes
            .is_none_or(|max_entry| exact_entry_bytes(key, value) <= max_entry)
    }

    async fn invalidate(&self, key: &str) -> Result<(), CacheError> {
        self.inner.invalidate(key).await;
        Ok(())
    }

    async fn put_with_ttl(
        &self,
        key: &str,
        mut value: ChatResponse,
        ttl: Duration,
    ) -> Result<(), CacheError> {
        // Same as a serialized entry: a hit was served by no upstream.
        value.service_tier = None;
        let entry_bytes = exact_entry_bytes(key, &value);
        if let Some(max_entry) = self.max_entry_bytes {
            if entry_bytes > max_entry {
                // Invalidate any pre-existing value under the same key so an
                // oversized refresh cannot leave a stale cached response behind.
                self.inner.invalidate(key).await;
                return Ok(());
            }
        }
        let weight = if self.max_entry_bytes.is_some() {
            entry_bytes
                .max(self.min_entry_weight)
                .clamp(1, u32::MAX as usize) as u32
        } else {
            1
        };
        self.inner
            .insert(
                key.to_string(),
                Entry {
                    response: value,
                    ttl,
                    weight,
                },
            )
            .await;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_gateway::chat::ChatChoice;
    use aisix_gateway::reasoning_state::{Publisher, RawWire, ReasoningItem, ReasoningOrigin};
    use aisix_gateway::{ChatMessage, FinishReason, UsageStats};
    use serde_json::json;

    fn sample_response() -> ChatResponse {
        ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "cmpl-1".into(),
            model: "m".into(),
            message: ChatMessage::assistant("hi back"),
            finish_reason: FinishReason::Stop,
            usage: UsageStats::new(2, 3),
            service_tier: None,
        }
    }

    #[tokio::test]
    async fn put_then_get_round_trips() {
        let cache = MemoryCache::with_defaults();
        cache.put("k1", sample_response()).await.unwrap();
        let got = cache.get("k1").await.unwrap().unwrap();
        assert_eq!(got.message.content_str(), "hi back");
        assert_eq!(got.usage.total_tokens, 5);
    }

    #[tokio::test]
    async fn a_hit_reports_no_service_tier() {
        // Like a serialized entry: no upstream served a hit.
        let cache = MemoryCache::with_defaults();
        let mut resp = sample_response();
        resp.service_tier = Some(aisix_gateway::ServiceTier::OpenAi("priority".into()));
        cache.put("k1", resp).await.unwrap();
        assert_eq!(cache.get("k1").await.unwrap().unwrap().service_tier, None);
    }

    #[tokio::test]
    async fn get_for_missing_key_returns_none() {
        let cache = MemoryCache::with_defaults();
        assert!(cache.get("absent").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn ttl_eviction_drops_stale_entries() {
        let cache = MemoryCache::new(Duration::from_millis(50), 100);
        cache.put("k1", sample_response()).await.unwrap();
        assert!(cache.get("k1").await.unwrap().is_some());
        // Wait past TTL. Moka uses lazy eviction on read; one extra
        // milli of slack to clear the boundary.
        tokio::time::sleep(Duration::from_millis(120)).await;
        // Force housekeeping so the test isn't dependent on the random
        // background eviction tick.
        cache.inner.run_pending_tasks().await;
        assert!(cache.get("k1").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn put_overwrites_previous_value_for_same_key() {
        let cache = MemoryCache::with_defaults();
        cache.put("k", sample_response()).await.unwrap();
        let mut updated = sample_response();
        updated.message.content = Some("second".into());
        cache.put("k", updated).await.unwrap();
        let got = cache.get("k").await.unwrap().unwrap();
        assert_eq!(got.message.content_str(), "second");
    }

    /// Per-entry TTL: two keys inserted at the same time with
    /// different TTLs must expire independently. Without the
    /// `Expiry` impl moka would use one global TTL and either both
    /// entries survive or both die — this test catches that
    /// regression.
    #[tokio::test]
    async fn overwriting_an_entry_starts_its_ttl_again() {
        let cache = MemoryCache::new(Duration::from_secs(300), 100);
        for (first, second) in [(100, 60_000), (60_000, 100)] {
            for ttl in [first, second] {
                cache
                    .put_with_ttl("k", sample_response(), Duration::from_millis(ttl))
                    .await
                    .unwrap();
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
            assert_eq!(cache.get("k").await.unwrap().is_some(), second > first);
        }
    }

    #[tokio::test]
    async fn put_with_ttl_uses_per_entry_expiry() {
        // Long-fallback cache so a regression that ignores the
        // per-entry TTL doesn't accidentally pass by global eviction.
        let cache = MemoryCache::new(Duration::from_secs(300), 100);
        cache
            .put_with_ttl("short", sample_response(), Duration::from_millis(50))
            .await
            .unwrap();
        cache
            .put_with_ttl("long", sample_response(), Duration::from_secs(60))
            .await
            .unwrap();

        // Both alive immediately after insert.
        assert!(cache.get("short").await.unwrap().is_some());
        assert!(cache.get("long").await.unwrap().is_some());

        // Wait past the short TTL only.
        tokio::time::sleep(Duration::from_millis(120)).await;
        cache.inner.run_pending_tasks().await;

        assert!(
            cache.get("short").await.unwrap().is_none(),
            "short-TTL entry should have expired",
        );
        assert!(
            cache.get("long").await.unwrap().is_some(),
            "long-TTL entry must survive past the short TTL",
        );
    }

    #[tokio::test]
    async fn byte_budget_caps_total_weight_and_invalidates_stale_key_on_oversize_refresh() {
        const BUDGET: u64 = 4 * 1024 * 1024;
        const MAX_ENTRY: usize = 256 * 1024;
        let cache = MemoryCache::with_byte_budget(Duration::from_secs(300), BUDGET, MAX_ENTRY);

        let make_resp = |i: usize, size: usize| ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: format!("cmpl-{i}"),
            model: "gpt-4.1".into(),
            message: ChatMessage::assistant("x".repeat(size)),
            finish_reason: FinishReason::Stop,
            usage: UsageStats::new(10, 20),
            service_tier: None,
        };

        // 1. Small value cached under "refresh-key", then refreshed with an
        //    oversized response: the old cached value must be invalidated.
        cache.put("refresh-key", make_resp(0, 1024)).await.unwrap();
        assert!(cache.get("refresh-key").await.unwrap().is_some());
        cache
            .put("refresh-key", make_resp(1, 300 * 1024))
            .await
            .unwrap();
        cache.inner.run_pending_tasks().await;
        assert!(
            cache.get("refresh-key").await.unwrap().is_none(),
            "oversized refresh must invalidate previously cached entry"
        );
        assert_eq!(cache.weighted_size(), 0);

        // 2. Empty assistant text with oversized reasoning blocks, raw blocks,
        //    provider_key origin, multi-choice reasoning, or FinishReason::Other
        //    is counted independently and rejected when > MAX_ENTRY (256 KiB).
        let small_origin = ReasoningOrigin::new(Publisher::Claude, "prov");
        let mut thinking_oversize = sample_response();
        thinking_oversize.message.content = None;
        thinking_oversize.message.reasoning_blocks = vec![ReasoningItem::thinking(
            small_origin.clone(),
            "t".repeat(140 * 1024),
            Some("s".repeat(140 * 1024)),
        )];
        cache
            .put("thinking-oversize", thinking_oversize)
            .await
            .unwrap();

        let mut raw_and_origin_oversize = sample_response();
        raw_and_origin_oversize.message.content = None;
        raw_and_origin_oversize.message.reasoning_blocks = vec![ReasoningItem::raw(
            ReasoningOrigin::new(Publisher::Claude, &"p".repeat(140 * 1024)),
            RawWire::Responses,
            json!({"enc": "e".repeat(140 * 1024)}),
        )];
        cache
            .put("raw-origin-oversize", raw_and_origin_oversize)
            .await
            .unwrap();
        cache.inner.run_pending_tasks().await;
        assert!(
            cache.get("thinking-oversize").await.unwrap().is_none(),
            "response exceeding max_entry_bytes via thinking+signature must bypass cache"
        );
        assert!(
            cache.get("raw-origin-oversize").await.unwrap().is_none(),
            "response exceeding max_entry_bytes via Raw block + origin.provider_key must bypass cache"
        );

        let mut choice_oversize = sample_response();
        choice_oversize.more_choices.push(ChatChoice {
            provider_fields: Default::default(),
            index: 1,
            message: {
                let mut m = ChatMessage::assistant("");
                m.reasoning_blocks = vec![ReasoningItem::redacted(
                    small_origin,
                    "d".repeat(200 * 1024),
                )];
                m
            },
            finish_reason: FinishReason::Other("f".repeat(80 * 1024)),
            logprobs: None,
        });
        cache.put("choice-oversize", choice_oversize).await.unwrap();
        cache.inner.run_pending_tasks().await;
        assert!(
            cache.get("choice-oversize").await.unwrap().is_none(),
            "response exceeding max_entry_bytes via more_choices + FinishReason::Other must bypass cache"
        );

        // 3. Insert > 12 MiB (3x the 4 MiB budget) of distinct 128 KiB responses.
        for i in 0..100 {
            cache
                .put(&format!("k-{i:04}"), make_resp(i + 2, 128 * 1024))
                .await
                .unwrap();
        }
        cache.inner.run_pending_tasks().await;
        assert!(
            cache.weighted_size() <= BUDGET,
            "weighted_size {} exceeded budget {}",
            cache.weighted_size(),
            BUDGET
        );
        assert!(cache.inner.entry_count() > 0 && cache.inner.entry_count() <= 32);
    }

    #[tokio::test]
    async fn defaults_preserve_ten_thousand_entry_ceiling_on_tiny_responses() {
        let cache = MemoryCache::with_defaults();
        for i in 0..12_000 {
            cache
                .put(&format!("tiny-{i}"), sample_response())
                .await
                .unwrap();
        }
        cache.inner.run_pending_tasks().await;
        assert!(
            cache.inner.entry_count() >= 9_000 && cache.inner.entry_count() <= DEFAULT_CAPACITY,
            "entry_count {} outside expected [9000, {}]",
            cache.inner.entry_count(),
            DEFAULT_CAPACITY
        );
        assert!(cache.weighted_size() <= DEFAULT_MAX_BYTES);

        // max_entry_bytes larger than max_bytes is clamped to max_bytes.
        let clamped = MemoryCache::with_byte_budget(Duration::from_secs(60), 64 * 1024, 512 * 1024);
        clamped
            .put(
                "too-big-for-cache",
                ChatResponse {
                    provider_fields: Default::default(),
                    logprobs: None,
                    more_choices: Vec::new(),
                    id: "cmpl-99".into(),
                    model: "gpt-4.1".into(),
                    message: ChatMessage::assistant("x".repeat(128 * 1024)),
                    finish_reason: FinishReason::Stop,
                    usage: UsageStats::new(10, 20),
                    service_tier: None,
                },
            )
            .await
            .unwrap();
        clamped.inner.run_pending_tasks().await;
        assert!(clamped.get("too-big-for-cache").await.unwrap().is_none());
    }
}
