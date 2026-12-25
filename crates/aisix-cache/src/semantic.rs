//! Semantic (embedding-similarity) storage — the L2 matching layer.
//!
//! Entries live *beside* the exact cache, not inside it: the [`Cache`]
//! trait is keyed by an opaque fingerprint string, while a semantic
//! lookup needs the candidate scope, the request embedding, and a
//! similarity threshold. The proxy consults the exact layer first and
//! only reaches for [`SemanticCacheStore`] on an exact miss.
//!
//! Scoping mirrors the exact key: candidates are pre-filtered by
//! `scope_fp` ([`crate::CacheKey::scope_fingerprint`] — model, sampling
//! params, extras, policy, generation, caller scope) so only the
//! *messages* are ever fuzzy. Purge works generationally: entries are
//! stored under the policy's `purge_generation`, and a bumped
//! generation makes every earlier entry unreachable.
//!
//! [`MemorySemanticCache`] is the in-process implementation (`backend:
//! memory`): per-policy entry lists scanned with brute-force cosine
//! under a map-shard read guard. In addition to each policy's
//! `max_entries` schema cap (10 000), memory residency is bounded by
//! single-entry (4 MiB), per-policy (64 MiB), and store-wide (256 MiB)
//! byte budgets. Workloads beyond that belong on the shared (redis
//! vector) backend. Like the exact memory backend, it is per-instance —
//! replicas do not share entries.

use aisix_core::best_similarity_by;
use aisix_gateway::ChatResponse;
use async_trait::async_trait;
use dashmap::DashMap;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::cache::CacheError;

/// Default single-entry size limit for in-process semantic cache (4 MiB).
pub const DEFAULT_SEMANTIC_MAX_ENTRY_BYTES: usize = 4 * 1024 * 1024;
/// Default per-policy byte budget for in-process semantic cache (64 MiB).
pub const DEFAULT_SEMANTIC_MAX_POLICY_BYTES: usize = 64 * 1024 * 1024;
/// Default store-wide total byte budget across all semantic cache policies (256 MiB).
pub const DEFAULT_SEMANTIC_MAX_TOTAL_BYTES: usize = 256 * 1024 * 1024;

/// A semantic lookup match: the stored response plus how similar the
/// stored request was to the incoming one (cosine, `[0, 1]`-ish).
#[derive(Debug, Clone)]
pub struct SemanticHit {
    pub response: ChatResponse,
    pub similarity: f32,
    /// When the matched entry expires. Callers that copy the response
    /// into another layer (the exact-layer backfill) must cap that
    /// copy's TTL to this deadline, so a near-expiry entry cannot be
    /// granted a fresh full lifetime on every similar request.
    pub expires_at: Instant,
}

/// Storage seam for the semantic layer. Implementations must treat
/// `(policy_id, generation, scope_fp)` as the candidate partition:
/// lookups only ever compare against entries stored under the same
/// triple.
#[async_trait]
pub trait SemanticCacheStore: Send + Sync + 'static {
    /// Nearest stored entry in the partition with cosine similarity
    /// `>= threshold`, or `None`. A similarity of exactly `0.0` never
    /// matches regardless of threshold: `0.0` is also the fold value
    /// for degenerate comparisons (dimension mismatch, zero vector),
    /// and a `threshold: 0.0` policy must not turn those into hits.
    async fn lookup(
        &self,
        policy_id: &str,
        generation: u32,
        scope_fp: &str,
        embedding: &[f32],
        threshold: f32,
    ) -> Result<Option<SemanticHit>, CacheError>;

    /// Store a response under the partition. `exact_key` is the
    /// request's exact-layer fingerprint: an existing entry with the
    /// same `exact_key` is REPLACED (a `Cache-Control: no-cache`
    /// refresh must update the entry, not stack a duplicate beside
    /// it). `max_entries` caps the policy's entry count where the
    /// backend enforces one (the memory backend evicts oldest-first;
    /// shared backends may ignore it and bound growth by TTL).
    #[allow(clippy::too_many_arguments)]
    async fn store(
        &self,
        policy_id: &str,
        generation: u32,
        scope_fp: &str,
        exact_key: &str,
        embedding: Vec<f32>,
        response: ChatResponse,
        ttl: Duration,
        max_entries: u32,
    ) -> Result<(), CacheError>;

    /// Entries held in this process, for an in-process store; `None` for
    /// a shared backend whose contents live elsewhere.
    fn local_entry_count(&self) -> Option<u64> {
        None
    }
}

struct SemanticEntry {
    scope_fp: String,
    exact_key: String,
    embedding: Vec<f32>,
    response: ChatResponse,
    expires_at: Instant,
    bytes: usize,
}

fn semantic_entry_bytes(
    scope_fp: &str,
    exact_key: &str,
    embedding_capacity: usize,
    response: &ChatResponse,
) -> usize {
    std::mem::size_of::<SemanticEntry>()
        + scope_fp.len()
        + exact_key.len()
        + embedding_capacity * std::mem::size_of::<f32>()
        + response.heap_bytes()
}

fn compact_deque(entries: &mut VecDeque<SemanticEntry>) {
    if entries.is_empty() {
        *entries = VecDeque::new();
    } else if entries.capacity() > 64 && entries.len() <= entries.capacity() / 4 {
        entries.shrink_to(entries.len().max(16));
    }
}

/// One policy's entries. `generation` is the `purge_generation` the
/// entries were stored under; a store or lookup with a different
/// generation treats the whole list as stale (lookups miss, the next
/// store resets it) — that lazy check is what makes purge O(1) without
/// any watch/callback plumbing.
struct PolicyEntries {
    generation: u32,
    entries: VecDeque<SemanticEntry>,
    bytes: usize,
}

/// In-process semantic store for `backend: memory` policies.
pub struct MemorySemanticCache {
    policies: DashMap<String, PolicyEntries>,
    total_bytes: AtomicUsize,
    max_entry_bytes: usize,
    max_policy_bytes: usize,
    max_total_bytes: usize,
}

impl Default for MemorySemanticCache {
    fn default() -> Self {
        Self::new()
    }
}

impl MemorySemanticCache {
    pub fn new() -> Self {
        Self::with_budgets(
            DEFAULT_SEMANTIC_MAX_ENTRY_BYTES,
            DEFAULT_SEMANTIC_MAX_POLICY_BYTES,
            DEFAULT_SEMANTIC_MAX_TOTAL_BYTES,
        )
    }

    pub fn with_budgets(
        max_entry_bytes: usize,
        max_policy_bytes: usize,
        max_total_bytes: usize,
    ) -> Self {
        Self {
            policies: DashMap::new(),
            total_bytes: AtomicUsize::new(0),
            max_entry_bytes,
            max_policy_bytes,
            max_total_bytes,
        }
    }

    pub fn local_byte_count(&self) -> usize {
        self.total_bytes.load(Ordering::Acquire)
    }

    fn sub_total_bytes(&self, reclaimed: usize) {
        if reclaimed == 0 {
            return;
        }
        let _ = self
            .total_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(reclaimed))
            });
    }

    /// Evict expired and oldest entries one policy write lock at a time until
    /// `total_bytes <= max_total_bytes`. Batch-evicts up to the needed byte
    /// excess from the chosen largest policy before rescanning policies,
    /// dropping each `DashMap` item read guard before advancing and never
    /// holding two policy write locks simultaneously.
    fn evict_to_global_budget(&self, now: Instant) {
        let mut empty_races = 0usize;
        loop {
            let current = self.total_bytes.load(Ordering::Acquire);
            if current <= self.max_total_bytes {
                break;
            }
            let victim = self
                .policies
                .iter()
                .fold(None::<((bool, usize), String)>, |best, p| {
                    if p.entries.is_empty() {
                        return best;
                    }
                    let score = (
                        p.entries.front().is_some_and(|e| e.expires_at <= now),
                        p.bytes,
                    );
                    let replace = best
                        .as_ref()
                        .is_none_or(|(best_score, _)| score >= *best_score);
                    let key = replace.then(|| p.key().clone());
                    drop(p);
                    match key {
                        Some(k) => Some((score, k)),
                        None => best,
                    }
                })
                .map(|(_, k)| k);
            let Some(victim_id) = victim else {
                break;
            };
            let mut reclaimed = 0usize;
            let mut popped_any = false;
            let mut remove_empty = false;
            let mut budget_satisfied = false;
            if let Some(mut p) = self.policies.get_mut(&victim_id) {
                while p.entries.front().is_some_and(|e| e.expires_at <= now) {
                    if let Some(removed) = p.entries.pop_front() {
                        popped_any = true;
                        p.bytes = p.bytes.saturating_sub(removed.bytes);
                        reclaimed += removed.bytes;
                    }
                }
                let live_excess = self
                    .total_bytes
                    .load(Ordering::Acquire)
                    .saturating_sub(reclaimed)
                    .saturating_sub(self.max_total_bytes);
                budget_satisfied = live_excess == 0;
                let mut live_reclaimed = 0usize;
                while live_reclaimed < live_excess {
                    let Some(removed) = p.entries.pop_front() else {
                        break;
                    };
                    popped_any = true;
                    p.bytes = p.bytes.saturating_sub(removed.bytes);
                    reclaimed += removed.bytes;
                    live_reclaimed += removed.bytes;
                }
                if p.entries.is_empty() {
                    reclaimed += std::mem::replace(&mut p.bytes, 0);
                    remove_empty = p.generation == 0;
                }
                compact_deque(&mut p.entries);
                self.sub_total_bytes(reclaimed);
            }
            if remove_empty {
                self.policies
                    .remove_if(&victim_id, |_, p| p.entries.is_empty() && p.generation == 0);
            }
            if budget_satisfied {
                break;
            }
            if !popped_any {
                // Selected victim was concurrently drained between scan and
                // get_mut; rescan remaining policies (bounded against churn).
                empty_races += 1;
                if empty_races > 64 {
                    break;
                }
                continue;
            }
            empty_races = 0;
            if reclaimed == 0 {
                break;
            }
        }
    }

    #[cfg(test)]
    fn entry_count(&self, policy_id: &str) -> usize {
        self.policies
            .get(policy_id)
            .map(|p| p.entries.len())
            .unwrap_or(0)
    }
}

#[async_trait]
impl SemanticCacheStore for MemorySemanticCache {
    /// A walk over the policies, not the entries: bounded by how many
    /// semantic policies are configured.
    fn local_entry_count(&self) -> Option<u64> {
        Some(self.policies.iter().map(|p| p.entries.len() as u64).sum())
    }

    async fn lookup(
        &self,
        policy_id: &str,
        generation: u32,
        scope_fp: &str,
        embedding: &[f32],
        threshold: f32,
    ) -> Result<Option<SemanticHit>, CacheError> {
        let Some(policy) = self.policies.get(policy_id) else {
            return Ok(None);
        };
        if policy.generation != generation {
            // Purged since these entries were written; read path stays
            // immutable, the next store resets the list.
            return Ok(None);
        }
        let now = Instant::now();
        let best = best_similarity_by(
            embedding,
            policy
                .entries
                .iter()
                .filter(|entry| entry.scope_fp == scope_fp && entry.expires_at > now)
                .map(|entry| (entry, entry.embedding.as_slice())),
        );
        Ok(best.and_then(|(entry, similarity)| {
            // `> 0.0` (not just `>= threshold`): 0.0 is the degenerate
            // fold — see the trait docs.
            (similarity >= threshold && similarity > 0.0).then(|| SemanticHit {
                response: entry.response.clone(),
                similarity,
                expires_at: entry.expires_at,
            })
        }))
    }

    async fn store(
        &self,
        policy_id: &str,
        generation: u32,
        scope_fp: &str,
        exact_key: &str,
        embedding: Vec<f32>,
        mut response: ChatResponse,
        ttl: Duration,
        max_entries: u32,
    ) -> Result<(), CacheError> {
        // Same as a serialized entry: a hit was served by no upstream.
        response.service_tier = None;
        let now = Instant::now();
        // Opportunistic reclamation of OTHER policies' storage: a policy
        // that was deleted (or just went idle) never runs its own store
        // path again, so front-drain its expired entries here and drop
        // buckets that emptied. Bounds orphaned memory at one TTL
        // (≤ 7 days) past the last write instead of process lifetime.
        // O(#policies) per store — policies are operator-configured and
        // few, and stores only happen on upstream misses.
        let mut cross_reclaimed = 0usize;
        self.policies.retain(|id, p| {
            if id == policy_id {
                return true;
            }
            while p.entries.front().is_some_and(|e| e.expires_at <= now) {
                if let Some(removed) = p.entries.pop_front() {
                    p.bytes = p.bytes.saturating_sub(removed.bytes);
                    cross_reclaimed += removed.bytes;
                }
            }
            if p.entries.is_empty() {
                cross_reclaimed += std::mem::replace(&mut p.bytes, 0);
                false
            } else {
                compact_deque(&mut p.entries);
                true
            }
        });
        self.sub_total_bytes(cross_reclaimed);

        let entry_bytes =
            semantic_entry_bytes(scope_fp, exact_key, embedding.capacity(), &response);
        let fits_budgets = max_entries > 0
            && entry_bytes <= self.max_entry_bytes
            && entry_bytes <= self.max_policy_bytes
            && entry_bytes <= self.max_total_bytes;

        if !fits_budgets {
            if let Some(mut policy_ref) = self.policies.get_mut(policy_id) {
                let policy = &mut *policy_ref;
                if generation < policy.generation {
                    return Ok(());
                }
                let mut local_reclaimed = 0usize;
                if generation > policy.generation {
                    policy.generation = generation;
                    local_reclaimed += std::mem::replace(&mut policy.bytes, 0);
                    policy.entries = VecDeque::new();
                }
                while policy.entries.front().is_some_and(|e| e.expires_at <= now) {
                    if let Some(removed) = policy.entries.pop_front() {
                        policy.bytes = policy.bytes.saturating_sub(removed.bytes);
                        local_reclaimed += removed.bytes;
                    }
                }
                policy.entries.retain(|e| {
                    if e.exact_key == exact_key && e.scope_fp == scope_fp {
                        policy.bytes = policy.bytes.saturating_sub(e.bytes);
                        local_reclaimed += e.bytes;
                        false
                    } else {
                        true
                    }
                });
                compact_deque(&mut policy.entries);
                self.sub_total_bytes(local_reclaimed);
            }
            return Ok(());
        }

        {
            let mut policy_ref = self
                .policies
                .entry(policy_id.to_string())
                .or_insert_with(|| PolicyEntries {
                    generation,
                    entries: VecDeque::new(),
                    bytes: 0,
                });
            let policy = &mut *policy_ref;
            // A store from a request that read the policy BEFORE a purge
            // must not roll the bucket back and wipe post-purge entries:
            // drop the stale write instead. (Generations only ever move
            // forward — cp-api increments on purge.)
            if generation < policy.generation {
                return Ok(());
            }
            let mut local_reclaimed = 0usize;
            if generation > policy.generation {
                policy.generation = generation;
                local_reclaimed += std::mem::replace(&mut policy.bytes, 0);
                policy.entries = VecDeque::new();
            }
            // Drop expired entries from the front (insertion order ≈ expiry
            // order for a fixed TTL; mixed TTLs just expire lazily later).
            while policy.entries.front().is_some_and(|e| e.expires_at <= now) {
                if let Some(removed) = policy.entries.pop_front() {
                    policy.bytes = policy.bytes.saturating_sub(removed.bytes);
                    local_reclaimed += removed.bytes;
                }
            }
            // Upsert by exact wording: a refresh replaces, never duplicates.
            policy.entries.retain(|e| {
                if e.exact_key == exact_key && e.scope_fp == scope_fp {
                    policy.bytes = policy.bytes.saturating_sub(e.bytes);
                    local_reclaimed += e.bytes;
                    false
                } else {
                    true
                }
            });
            while policy.entries.len() >= max_entries as usize
                || policy.bytes.saturating_add(entry_bytes) > self.max_policy_bytes
            {
                let Some(removed) = policy.entries.pop_front() else {
                    break;
                };
                policy.bytes = policy.bytes.saturating_sub(removed.bytes);
                local_reclaimed += removed.bytes;
            }
            self.sub_total_bytes(local_reclaimed);
            policy.bytes += entry_bytes;
            policy.entries.push_back(SemanticEntry {
                scope_fp: scope_fp.to_string(),
                exact_key: exact_key.to_string(),
                embedding,
                response,
                expires_at: now + ttl,
                bytes: entry_bytes,
            });
            compact_deque(&mut policy.entries);
            self.total_bytes.fetch_add(entry_bytes, Ordering::AcqRel);
        }

        if self.total_bytes.load(Ordering::Acquire) > self.max_total_bytes {
            self.evict_to_global_budget(now);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_gateway::reasoning_state::{Publisher, ReasoningItem, ReasoningOrigin};
    use aisix_gateway::{ChatMessage, FinishReason, UsageStats};

    fn resp(text: &str) -> ChatResponse {
        ChatResponse {
            logprobs: None,
            more_choices: Vec::new(),
            id: "cmpl-1".into(),
            model: "m".into(),
            message: ChatMessage::assistant(text),
            finish_reason: FinishReason::Stop,
            usage: UsageStats::new(2, 3),
            service_tier: None,
        }
    }

    const TTL: Duration = Duration::from_secs(60);

    #[tokio::test]
    async fn nearest_entry_above_threshold_wins() {
        let store = MemorySemanticCache::new();
        store
            .store("p", 0, "fp", "k1", vec![1.0, 0.0], resp("exact"), TTL, 100)
            .await
            .unwrap();
        store
            .store(
                "p",
                0,
                "fp",
                "k2",
                vec![0.9, 0.4359],
                resp("near"),
                TTL,
                100,
            )
            .await
            .unwrap();
        // Query aligned with the second entry: both clear 0.8, nearest wins.
        let hit = store
            .lookup("p", 0, "fp", &[0.9, 0.4359], 0.8)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(hit.response.message.content_str(), "near");
        assert!(hit.similarity > 0.99);
    }

    #[tokio::test]
    async fn below_threshold_misses() {
        let store = MemorySemanticCache::new();
        store
            .store("p", 0, "fp", "k3", vec![1.0, 0.0], resp("a"), TTL, 100)
            .await
            .unwrap();
        // cos = 0.7071 < 0.9.
        let got = store.lookup("p", 0, "fp", &[1.0, 1.0], 0.9).await.unwrap();
        assert!(got.is_none());
    }

    #[tokio::test]
    async fn scope_fp_partitions_candidates() {
        let store = MemorySemanticCache::new();
        store
            .store("p", 0, "fp-a", "k4", vec![1.0, 0.0], resp("a"), TTL, 100)
            .await
            .unwrap();
        let got = store
            .lookup("p", 0, "fp-b", &[1.0, 0.0], 0.5)
            .await
            .unwrap();
        assert!(got.is_none(), "entries must not cross scope fingerprints");
    }

    #[tokio::test]
    async fn policies_partition_candidates() {
        let store = MemorySemanticCache::new();
        store
            .store("p1", 0, "fp", "k5", vec![1.0, 0.0], resp("a"), TTL, 100)
            .await
            .unwrap();
        let got = store.lookup("p2", 0, "fp", &[1.0, 0.0], 0.5).await.unwrap();
        assert!(got.is_none());
    }

    #[tokio::test]
    async fn generation_bump_purges_lookups_and_resets_on_store() {
        let store = MemorySemanticCache::new();
        store
            .store("p", 0, "fp", "k6", vec![1.0, 0.0], resp("old"), TTL, 100)
            .await
            .unwrap();
        // Purge: lookups under the new generation miss.
        let got = store.lookup("p", 1, "fp", &[1.0, 0.0], 0.5).await.unwrap();
        assert!(got.is_none());
        // First store under the new generation resets the list.
        store
            .store("p", 1, "fp", "k7", vec![0.0, 1.0], resp("new"), TTL, 100)
            .await
            .unwrap();
        assert_eq!(store.entry_count("p"), 1);
        // Old-generation entry is gone even for old-generation lookups.
        let got = store.lookup("p", 0, "fp", &[1.0, 0.0], 0.5).await.unwrap();
        assert!(got.is_none());
    }

    #[tokio::test]
    async fn stale_generation_store_is_dropped_not_rolled_back() {
        let store = MemorySemanticCache::new();
        // Purged bucket already re-warmed at generation 1.
        store
            .store("p", 1, "fp", "k8", vec![0.0, 1.0], resp("new"), TTL, 100)
            .await
            .unwrap();
        // A request that read the pre-purge policy snapshot finishes its
        // upstream call late and stores under generation 0: dropped.
        store
            .store("p", 0, "fp", "k9", vec![1.0, 0.0], resp("stale"), TTL, 100)
            .await
            .unwrap();
        assert_eq!(store.entry_count("p"), 1);
        let hit = store
            .lookup("p", 1, "fp", &[0.0, 1.0], 0.9)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(hit.response.message.content_str(), "new");
        assert!(store
            .lookup("p", 0, "fp", &[1.0, 0.0], 0.5)
            .await
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    async fn store_reclaims_other_policies_expired_buckets() {
        let store = MemorySemanticCache::new();
        store
            .store(
                "idle",
                0,
                "fp",
                "k10",
                vec![1.0, 0.0],
                resp("orphan"),
                Duration::from_millis(20),
                100,
            )
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;
        // A store on ANY other policy sweeps the fully-expired bucket.
        store
            .store(
                "busy",
                0,
                "fp",
                "k11",
                vec![0.0, 1.0],
                resp("live"),
                TTL,
                100,
            )
            .await
            .unwrap();
        assert_eq!(store.entry_count("idle"), 0);
        assert_eq!(store.entry_count("busy"), 1);
    }

    #[tokio::test]
    async fn lookup_reports_entry_expiry_for_backfill_capping() {
        let store = MemorySemanticCache::new();
        let ttl = Duration::from_secs(60);
        store
            .store("p", 0, "fp", "k12", vec![1.0, 0.0], resp("a"), ttl, 100)
            .await
            .unwrap();
        let hit = store
            .lookup("p", 0, "fp", &[1.0, 0.0], 0.9)
            .await
            .unwrap()
            .unwrap();
        // `expires_at` was set at store time, so measured from any later
        // instant the remaining lifetime is within (ttl - ε, ttl].
        let remaining = hit.expires_at.saturating_duration_since(Instant::now());
        assert!(remaining <= ttl);
        assert!(remaining > ttl - Duration::from_secs(5));
    }

    #[tokio::test]
    async fn expired_entries_never_match() {
        let store = MemorySemanticCache::new();
        store
            .store(
                "p",
                0,
                "fp",
                "k13",
                vec![1.0, 0.0],
                resp("a"),
                Duration::from_millis(20),
                100,
            )
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;
        let got = store.lookup("p", 0, "fp", &[1.0, 0.0], 0.5).await.unwrap();
        assert!(got.is_none());
    }

    #[tokio::test]
    async fn max_entries_evicts_oldest_first() {
        let store = MemorySemanticCache::new();
        store
            .store("p", 0, "fp", "k14", vec![1.0, 0.0], resp("first"), TTL, 2)
            .await
            .unwrap();
        store
            .store("p", 0, "fp", "k15", vec![0.0, 1.0], resp("second"), TTL, 2)
            .await
            .unwrap();
        store
            .store("p", 0, "fp", "k16", vec![-1.0, 0.0], resp("third"), TTL, 2)
            .await
            .unwrap();
        assert_eq!(store.entry_count("p"), 2);
        // "first" ([1,0]) was evicted; an aligned query now misses.
        let got = store.lookup("p", 0, "fp", &[1.0, 0.0], 0.9).await.unwrap();
        assert!(got.is_none());
        // "second" survives.
        let hit = store
            .lookup("p", 0, "fp", &[0.0, 1.0], 0.9)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(hit.response.message.content_str(), "second");
    }

    #[tokio::test]
    async fn store_upserts_by_exact_key() {
        let store = MemorySemanticCache::new();
        store
            .store(
                "p",
                0,
                "fp",
                "same-wording",
                vec![1.0, 0.0],
                resp("v1"),
                TTL,
                100,
            )
            .await
            .unwrap();
        // A refresh of the SAME wording replaces the entry in place.
        store
            .store(
                "p",
                0,
                "fp",
                "same-wording",
                vec![1.0, 0.0],
                resp("v2"),
                TTL,
                100,
            )
            .await
            .unwrap();
        assert_eq!(store.entry_count("p"), 1);
        let hit = store
            .lookup("p", 0, "fp", &[1.0, 0.0], 0.9)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(hit.response.message.content_str(), "v2");
        // Same wording under a DIFFERENT scope partition is untouched.
        store
            .store(
                "p",
                0,
                "fp-b",
                "same-wording",
                vec![1.0, 0.0],
                resp("other"),
                TTL,
                100,
            )
            .await
            .unwrap();
        assert_eq!(store.entry_count("p"), 2);
    }

    #[tokio::test]
    async fn zero_similarity_never_matches_even_at_threshold_zero() {
        let store = MemorySemanticCache::new();
        // Dimension mismatch folds to 0.0; threshold 0.0 must still miss.
        store
            .store("p", 0, "fp", "k", vec![1.0, 0.0, 0.0], resp("a"), TTL, 100)
            .await
            .unwrap();
        let got = store.lookup("p", 0, "fp", &[1.0, 0.0], 0.0).await.unwrap();
        assert!(got.is_none());
    }

    #[tokio::test]
    async fn three_tier_byte_budgets_reasoning_and_oversize_refresh_reconcile_cleanly() {
        const MAX_ENTRY: usize = 256 * 1024;
        const MAX_POLICY: usize = 1024 * 1024; // 1 MiB per policy
        const MAX_TOTAL: usize = 2 * 1024 * 1024; // 2 MiB global
        let store = MemorySemanticCache::with_budgets(MAX_ENTRY, MAX_POLICY, MAX_TOTAL);

        let big = |n: usize| ChatResponse {
            logprobs: None,
            more_choices: Vec::new(),
            id: "cmpl".into(),
            model: "gpt-4.1".into(),
            message: ChatMessage::assistant("z".repeat(n)),
            finish_reason: FinishReason::Stop,
            usage: UsageStats::new(10, 10),
            service_tier: None,
        };

        // 1. Oversize reasoning-only or over-reserved embedding capacity bypasses
        //    cache without allocating an orphan policy entry.
        let mut reasoning_big = resp("");
        reasoning_big.message.content = None;
        reasoning_big.message.reasoning_blocks = vec![ReasoningItem::thinking(
            ReasoningOrigin::new(Publisher::Claude, "prov"),
            "t".repeat(180 * 1024),
            Some("s".repeat(100 * 1024)),
        )];
        store
            .store(
                "p1",
                1,
                "fp",
                "reasoning-oversize",
                vec![1.0, 0.0],
                reasoning_big,
                TTL,
                1000,
            )
            .await
            .unwrap();
        let mut reserved_emb = Vec::with_capacity(80_000);
        reserved_emb.extend_from_slice(&[1.0, 0.0]);
        store
            .store(
                "p1",
                1,
                "fp",
                "emb-cap-oversize",
                reserved_emb,
                resp("ok"),
                TTL,
                1000,
            )
            .await
            .unwrap();
        assert_eq!(store.local_entry_count(), Some(0));
        assert_eq!(store.local_byte_count(), 0);
        assert!(store.policies.is_empty());

        // 2. Oversize refresh of an existing wording removes the stale entry and reconciles bytes.
        store
            .store(
                "p1",
                1,
                "fp",
                "refresh-me",
                vec![1.0, 0.0],
                resp("v1"),
                TTL,
                1000,
            )
            .await
            .unwrap();
        assert_eq!(store.entry_count("p1"), 1);
        assert!(store.local_byte_count() > 0);
        store
            .store(
                "p1",
                1,
                "fp",
                "refresh-me",
                vec![1.0, 0.0],
                big(300 * 1024),
                TTL,
                1000,
            )
            .await
            .unwrap();
        assert_eq!(store.entry_count("p1"), 0);
        assert_eq!(store.local_byte_count(), 0);

        // 3. Per-policy cap: write ~3 MiB into p1 -> bounded <= 1 MiB.
        for i in 0..30 {
            store
                .store(
                    "p1",
                    1,
                    "fp",
                    &format!("k-{i}"),
                    vec![1.0; 1536],
                    big(100 * 1024),
                    TTL,
                    1000,
                )
                .await
                .unwrap();
        }
        assert!(store.local_byte_count() > 0 && store.local_byte_count() <= MAX_POLICY);

        // 4. Global cap across multiple policies: batch eviction keeps total <= 2 MiB
        //    and exact byte accounting matches live entries.
        for p in ["p2", "p3", "p4"] {
            for i in 0..12 {
                store
                    .store(
                        p,
                        1,
                        "fp",
                        &format!("k-{i}"),
                        vec![1.0; 1536],
                        big(100 * 1024),
                        TTL,
                        1000,
                    )
                    .await
                    .unwrap();
            }
        }
        assert!(
            store.local_byte_count() <= MAX_TOTAL,
            "global bytes {} > {}",
            store.local_byte_count(),
            MAX_TOTAL
        );
        let exact_sum: usize = store
            .policies
            .iter()
            .map(|p| p.entries.iter().map(|e| e.bytes).sum::<usize>())
            .sum();
        assert_eq!(store.local_byte_count(), exact_sum);

        // 5. Generation bump on p4 reconciles its bytes cleanly.
        store
            .store(
                "p4",
                2,
                "fp",
                "fresh",
                vec![1.0, 0.0],
                resp("tiny"),
                TTL,
                1000,
            )
            .await
            .unwrap();
        let exact_sum_after_purge: usize = store
            .policies
            .iter()
            .map(|p| p.entries.iter().map(|e| e.bytes).sum::<usize>())
            .sum();
        assert_eq!(store.local_byte_count(), exact_sum_after_purge);

        // 6. Concurrent multi-policy stores racing with short-TTL expired
        //    victims and oversized early-return sweeps preserve global budget
        //    and exact byte accounting.
        let shared = std::sync::Arc::new(MemorySemanticCache::with_budgets(
            MAX_ENTRY, MAX_POLICY, MAX_TOTAL,
        ));
        let mut tasks = Vec::new();
        for worker in 0..8usize {
            let s = std::sync::Arc::clone(&shared);
            tasks.push(tokio::spawn(async move {
                for step in 0..24usize {
                    let policy = format!("cp-{}", (worker + step) % 6);
                    let ttl = if step % 5 == 0 {
                        Duration::from_millis(1)
                    } else {
                        TTL
                    };
                    let size = if step % 7 == 0 { 300 * 1024 } else { 48 * 1024 };
                    s.store(
                        &policy,
                        1,
                        "fp",
                        &format!("w{worker}-s{step}"),
                        vec![1.0; 256],
                        ChatResponse {
                            logprobs: None,
                            more_choices: Vec::new(),
                            id: "cmpl".into(),
                            model: "gpt-4.1".into(),
                            message: ChatMessage::assistant("z".repeat(size)),
                            finish_reason: FinishReason::Stop,
                            usage: UsageStats::new(10, 10),
                            service_tier: None,
                        },
                        ttl,
                        1000,
                    )
                    .await
                    .unwrap();
                    if step % 4 == 0 {
                        tokio::task::yield_now().await;
                    }
                }
            }));
        }
        for t in tasks {
            t.await.unwrap();
        }
        assert!(
            shared.local_byte_count() <= MAX_TOTAL,
            "concurrent global bytes {} > {}",
            shared.local_byte_count(),
            MAX_TOTAL
        );
        let concurrent_exact_sum: usize = shared
            .policies
            .iter()
            .map(|p| p.entries.iter().map(|e| e.bytes).sum::<usize>())
            .sum();
        assert_eq!(shared.local_byte_count(), concurrent_exact_sum);

        // 7. Barrier-synchronized concurrent overflow does NOT K-fold over-evict
        //    warm policies below MAX_TOTAL - MAX_ENTRY, and generation purge
        //    releases retained VecDeque capacity.
        let warm = std::sync::Arc::new(MemorySemanticCache::with_budgets(
            MAX_ENTRY, MAX_POLICY, MAX_TOTAL,
        ));
        for p in ["wp1", "wp2"] {
            for i in 0..9 {
                warm.store(
                    p,
                    1,
                    "fp",
                    &format!("warm-{i}"),
                    vec![1.0; 128],
                    big(96 * 1024),
                    TTL,
                    1000,
                )
                .await
                .unwrap();
            }
        }
        let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(8));
        let mut burst = Vec::new();
        for w in 0..8usize {
            let s = std::sync::Arc::clone(&warm);
            let b = std::sync::Arc::clone(&barrier);
            burst.push(tokio::spawn(async move {
                b.wait().await;
                s.store(
                    "wp3",
                    1,
                    "fp",
                    &format!("burst-{w}"),
                    vec![1.0; 128],
                    ChatResponse {
                        logprobs: None,
                        more_choices: Vec::new(),
                        id: "cmpl".into(),
                        model: "gpt-4.1".into(),
                        message: ChatMessage::assistant("z".repeat(64 * 1024)),
                        finish_reason: FinishReason::Stop,
                        usage: UsageStats::new(10, 10),
                        service_tier: None,
                    },
                    TTL,
                    1000,
                )
                .await
                .unwrap();
            }));
        }
        for t in burst {
            t.await.unwrap();
        }
        assert!(warm.local_byte_count() <= MAX_TOTAL);
        assert!(
            warm.local_byte_count() >= MAX_TOTAL - MAX_ENTRY,
            "concurrent eviction over-evicted warm store down to {} bytes (< {})",
            warm.local_byte_count(),
            MAX_TOTAL - MAX_ENTRY
        );
        warm.store(
            "wp1",
            2,
            "fp",
            "post-purge",
            vec![1.0, 0.0],
            resp("tiny"),
            TTL,
            1000,
        )
        .await
        .unwrap();
        assert!(warm.policies.get("wp1").unwrap().entries.capacity() <= 16);
    }
}
