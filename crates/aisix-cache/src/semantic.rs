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

    /// Whether this semantic store can admit `(scope_fp, exact_key, response)`
    /// before embedding bytes are added, allowing callers to skip a remote
    /// embedding call when the response payload alone exceeds configured
    /// entry/policy/total budgets or `max_entries == 0`.
    fn accepts_entry(
        &self,
        _scope_fp: &str,
        _exact_key: &str,
        _response: &ChatResponse,
        max_entries: u32,
    ) -> bool {
        max_entries > 0
    }

    /// Remove any stored entry matching `(policy_id, generation, scope_fp, exact_key)`
    /// without requiring a request embedding vector. Stale generations are ignored;
    /// newer generations purge any pre-existing older bucket in in-process stores.
    async fn invalidate_exact(
        &self,
        _policy_id: &str,
        _generation: u32,
        _scope_fp: &str,
        _exact_key: &str,
    ) -> Result<(), CacheError> {
        Ok(())
    }

    /// Entries held in this process, for an in-process store; `None` for
    /// a shared backend whose contents live elsewhere.
    fn local_entry_count(&self) -> Option<u64> {
        None
    }
}

/// Scale `v` to unit length, so scoring a pair takes only their dot product.
/// A zero vector has no direction and stays as it is, scoring 0 against
/// everything.
fn normalize(v: &mut [f32]) {
    let norm = dot(v, v).sqrt();
    if norm > 0.0 {
        for x in v {
            *x /= norm;
        }
    }
}

/// How far rounding can leave the similarity of two equal vectors under 1.
pub(crate) const ROUNDING: f32 = 1e-6;

/// Dot product, summed in lanes the compiler can vectorize.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 16;
    let (a_lanes, b_lanes) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let rest: f32 = a_lanes
        .remainder()
        .iter()
        .zip(b_lanes.remainder())
        .map(|(x, y)| x * y)
        .sum();
    let mut sums = [0.0f32; LANES];
    for (x, y) in a_lanes.zip(b_lanes) {
        for i in 0..LANES {
            sums[i] += x[i] * y[i];
        }
    }
    sums.iter().sum::<f32>() + rest
}

struct SemanticEntry {
    scope_fp: String,
    exact_key: String,
    /// Unit length ([`normalize`]).
    embedding: Vec<f32>,
    response: ChatResponse,
    expires_at: Instant,
    /// Heap bytes owned by this entry (excluding its inline `VecDeque` slot,
    /// which is accounted at the deque's full reserved capacity).
    heap_bytes: usize,
}

fn semantic_entry_heap_bytes(
    scope_fp: &str,
    exact_key: &str,
    embedding_capacity: usize,
    response: &ChatResponse,
) -> usize {
    scope_fp.len()
        + exact_key.len()
        + embedding_capacity * std::mem::size_of::<f32>()
        + response.cached_heap_bytes()
}

fn deque_slot_bytes(entries: &VecDeque<SemanticEntry>) -> usize {
    entries
        .capacity()
        .saturating_mul(std::mem::size_of::<SemanticEntry>())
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
    /// Sum of `SemanticEntry::heap_bytes` across live entries in `entries`.
    heap_bytes: usize,
    /// Last published resident byte charge (`heap_bytes + deque_slot_bytes(&entries)`).
    bytes: usize,
}

impl PolicyEntries {
    fn resident_bytes(&self) -> usize {
        self.heap_bytes
            .saturating_add(deque_slot_bytes(&self.entries))
    }

    fn sync_bytes(&mut self) -> (usize, usize) {
        let prev = self.bytes;
        let next = self.resident_bytes();
        self.bytes = next;
        (prev, next)
    }
}

/// In-process semantic store for `backend: memory` policies.
pub struct MemorySemanticCache {
    policies: DashMap<String, PolicyEntries>,
    total_bytes: AtomicUsize,
    /// Serializes slow-path global overflow eviction across different victim
    /// policies so concurrent inserters never redundantly evict the same excess.
    /// Always acquired OUTSIDE per-policy `DashMap` shard locks.
    global_evict_lock: std::sync::Mutex<()>,
    max_entry_bytes: usize,
    max_policy_bytes: usize,
    max_total_bytes: usize,
    #[cfg(test)]
    evict_pause: Option<(Duration, std::sync::atomic::AtomicBool)>,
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
            global_evict_lock: std::sync::Mutex::new(()),
            max_entry_bytes,
            max_policy_bytes,
            max_total_bytes,
            #[cfg(test)]
            evict_pause: None,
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

    fn apply_policy_delta(&self, prev_bytes: usize, next_bytes: usize) {
        if next_bytes > prev_bytes {
            self.total_bytes
                .fetch_add(next_bytes - prev_bytes, Ordering::AcqRel);
        } else if prev_bytes > next_bytes {
            self.sub_total_bytes(prev_bytes - next_bytes);
        }
    }

    /// Evict expired and oldest entries one policy write lock at a time until
    /// `total_bytes <= max_total_bytes`. Serialized by `global_evict_lock` so
    /// concurrent overflow writers targeting different victim policies never
    /// redundantly evict the same byte excess.
    fn evict_to_global_budget(&self, now: Instant) {
        let _evict_guard = self
            .global_evict_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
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
                    if p.entries.is_empty() && p.bytes == 0 {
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
            #[cfg(test)]
            if let Some((pause, ref first_only)) = self.evict_pause {
                if first_only.swap(false, Ordering::SeqCst) {
                    std::thread::sleep(pause);
                }
            }
            let mut progressed = false;
            let mut remove_empty = false;
            let mut budget_satisfied = false;
            if let Some(mut p) = self.policies.get_mut(&victim_id) {
                let prev_policy_bytes = p.bytes;
                while p.entries.front().is_some_and(|e| e.expires_at <= now) {
                    if let Some(removed) = p.entries.pop_front() {
                        progressed = true;
                        p.heap_bytes = p.heap_bytes.saturating_sub(removed.heap_bytes);
                    }
                }
                compact_deque(&mut p.entries);

                let slot_bytes = std::mem::size_of::<SemanticEntry>();
                let after_expired_bytes = p.resident_bytes();
                let expired_reclaimed = prev_policy_bytes.saturating_sub(after_expired_bytes);
                let mut target_total = self
                    .total_bytes
                    .load(Ordering::Acquire)
                    .saturating_sub(expired_reclaimed);
                while target_total > self.max_total_bytes {
                    let min_resident = p
                        .heap_bytes
                        .saturating_add(p.entries.len().saturating_mul(slot_bytes));
                    let max_reclaim_with_shrink = prev_policy_bytes.saturating_sub(min_resident);
                    if p.entries.capacity() > p.entries.len()
                        && self
                            .total_bytes
                            .load(Ordering::Acquire)
                            .saturating_sub(max_reclaim_with_shrink)
                            <= self.max_total_bytes
                    {
                        let before_cap = p.entries.capacity();
                        p.entries.shrink_to_fit();
                        if p.entries.capacity() < before_cap {
                            progressed = true;
                        }
                        let total_reclaimed = prev_policy_bytes.saturating_sub(p.resident_bytes());
                        target_total = self
                            .total_bytes
                            .load(Ordering::Acquire)
                            .saturating_sub(total_reclaimed);
                        if target_total <= self.max_total_bytes {
                            break;
                        }
                    }
                    let Some(removed) = p.entries.pop_front() else {
                        break;
                    };
                    progressed = true;
                    p.heap_bytes = p.heap_bytes.saturating_sub(removed.heap_bytes);
                    compact_deque(&mut p.entries);
                    let total_reclaimed = prev_policy_bytes.saturating_sub(p.resident_bytes());
                    target_total = self
                        .total_bytes
                        .load(Ordering::Acquire)
                        .saturating_sub(total_reclaimed);
                }
                if p.entries.is_empty() {
                    p.entries = VecDeque::new();
                    p.heap_bytes = 0;
                    remove_empty = p.generation == 0;
                }
                #[cfg(test)]
                if let Some((pause, _)) = self.evict_pause {
                    std::thread::sleep(pause);
                }
                let (prev, next) = p.sync_bytes();
                self.apply_policy_delta(prev, next);
                budget_satisfied = self.total_bytes.load(Ordering::Acquire) <= self.max_total_bytes;
            }
            if remove_empty {
                self.policies
                    .remove_if(&victim_id, |_, p| p.entries.is_empty() && p.generation == 0);
            }
            if budget_satisfied {
                break;
            }
            if !progressed {
                // Selected victim was concurrently drained between scan and
                // get_mut; rescan remaining policies (bounded against churn).
                empty_races += 1;
                if empty_races > 64 {
                    break;
                }
                continue;
            }
            empty_races = 0;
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
        let mut probe = embedding.to_vec();
        normalize(&mut probe);
        let best = policy
            .entries
            .iter()
            .filter(|entry| {
                entry.embedding.len() == probe.len()
                    && entry.scope_fp == scope_fp
                    && entry.expires_at > now
            })
            .map(|entry| (entry, dot(&probe, &entry.embedding)))
            .filter(|(_, similarity)| similarity.is_finite())
            .fold(None::<(&SemanticEntry, f32)>, |best, scored| match best {
                Some(best) if best.1 >= scored.1 => Some(best),
                _ => Some(scored),
            });
        Ok(best.and_then(|(entry, similarity)| {
            // `> 0.0` (not just `>= threshold`): 0.0 is the degenerate
            // fold — see the trait docs.
            (similarity + ROUNDING >= threshold && similarity > 0.0).then(|| SemanticHit {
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
        mut embedding: Vec<f32>,
        mut response: ChatResponse,
        ttl: Duration,
        max_entries: u32,
    ) -> Result<(), CacheError> {
        normalize(&mut embedding);
        // Same as a serialized entry: a hit was served by no upstream.
        response.service_tier = None;
        let now = Instant::now();
        self.reclaim_expired_other_policies(policy_id, now);

        let entry_heap_bytes =
            semantic_entry_heap_bytes(scope_fp, exact_key, embedding.capacity(), &response);
        let min_entry_bytes = std::mem::size_of::<SemanticEntry>().saturating_add(entry_heap_bytes);
        let fits_budgets = max_entries > 0
            && min_entry_bytes <= self.max_entry_bytes
            && min_entry_bytes <= self.max_policy_bytes
            && min_entry_bytes <= self.max_total_bytes;

        if !fits_budgets {
            self.remove_exact_in_policy(policy_id, generation, scope_fp, exact_key, now);
            return Ok(());
        }

        {
            let mut policy_ref = self
                .policies
                .entry(policy_id.to_string())
                .or_insert_with(|| PolicyEntries {
                    generation,
                    entries: VecDeque::new(),
                    heap_bytes: 0,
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
            if generation > policy.generation {
                policy.generation = generation;
                policy.heap_bytes = 0;
                policy.entries = VecDeque::new();
            }
            // Drop expired entries from the front (insertion order ≈ expiry
            // order for a fixed TTL; mixed TTLs just expire lazily later).
            while policy.entries.front().is_some_and(|e| e.expires_at <= now) {
                if let Some(removed) = policy.entries.pop_front() {
                    policy.heap_bytes = policy.heap_bytes.saturating_sub(removed.heap_bytes);
                }
            }
            // Upsert by exact wording: a refresh replaces, never duplicates.
            policy.entries.retain(|e| {
                if e.exact_key == exact_key && e.scope_fp == scope_fp {
                    policy.heap_bytes = policy.heap_bytes.saturating_sub(e.heap_bytes);
                    false
                } else {
                    true
                }
            });
            let slot_bytes = std::mem::size_of::<SemanticEntry>();
            while policy.entries.len() >= max_entries as usize
                || (!policy.entries.is_empty()
                    && policy
                        .heap_bytes
                        .saturating_add(entry_heap_bytes)
                        .saturating_add(
                            policy
                                .entries
                                .len()
                                .saturating_add(1)
                                .saturating_mul(slot_bytes),
                        )
                        > self.max_policy_bytes)
            {
                let Some(removed) = policy.entries.pop_front() else {
                    break;
                };
                policy.heap_bytes = policy.heap_bytes.saturating_sub(removed.heap_bytes);
            }
            policy.heap_bytes = policy.heap_bytes.saturating_add(entry_heap_bytes);
            policy.entries.push_back(SemanticEntry {
                scope_fp: scope_fp.to_string(),
                exact_key: exact_key.to_string(),
                embedding,
                response,
                expires_at: now + ttl,
                heap_bytes: entry_heap_bytes,
            });
            compact_deque(&mut policy.entries);
            if policy.resident_bytes() > self.max_policy_bytes {
                let max_slots =
                    self.max_policy_bytes.saturating_sub(policy.heap_bytes) / slot_bytes;
                policy
                    .entries
                    .shrink_to(max_slots.max(policy.entries.len()));
                if policy.resident_bytes() > self.max_policy_bytes {
                    policy.entries.shrink_to_fit();
                }
            }
            let (prev, next) = policy.sync_bytes();
            self.apply_policy_delta(prev, next);
        }

        if self.total_bytes.load(Ordering::Acquire) > self.max_total_bytes {
            self.evict_to_global_budget(now);
        }
        Ok(())
    }

    fn accepts_entry(
        &self,
        scope_fp: &str,
        exact_key: &str,
        response: &ChatResponse,
        max_entries: u32,
    ) -> bool {
        let entry_heap_bytes = semantic_entry_heap_bytes(scope_fp, exact_key, 0, response);
        let min_entry_bytes = std::mem::size_of::<SemanticEntry>().saturating_add(entry_heap_bytes);
        max_entries > 0
            && min_entry_bytes <= self.max_entry_bytes
            && min_entry_bytes <= self.max_policy_bytes
            && min_entry_bytes <= self.max_total_bytes
    }

    async fn invalidate_exact(
        &self,
        policy_id: &str,
        generation: u32,
        scope_fp: &str,
        exact_key: &str,
    ) -> Result<(), CacheError> {
        let now = Instant::now();
        self.reclaim_expired_other_policies(policy_id, now);
        self.remove_exact_in_policy(policy_id, generation, scope_fp, exact_key, now);
        Ok(())
    }
}

impl MemorySemanticCache {
    /// Opportunistic reclamation of OTHER policies' storage: a policy that was
    /// deleted (or just went idle) never runs its own write path again, so
    /// front-drain its expired entries here and drop buckets that emptied.
    fn reclaim_expired_other_policies(&self, active_policy_id: &str, now: Instant) {
        self.policies.retain(|id, p| {
            if id == active_policy_id {
                return true;
            }
            while p.entries.front().is_some_and(|e| e.expires_at <= now) {
                if let Some(removed) = p.entries.pop_front() {
                    p.heap_bytes = p.heap_bytes.saturating_sub(removed.heap_bytes);
                }
            }
            if p.entries.is_empty() {
                p.entries = VecDeque::new();
                p.heap_bytes = 0;
                let (prev, next) = p.sync_bytes();
                self.apply_policy_delta(prev, next);
                false
            } else {
                compact_deque(&mut p.entries);
                let (prev, next) = p.sync_bytes();
                self.apply_policy_delta(prev, next);
                true
            }
        });
    }

    /// Remove any stored entry for `(scope_fp, exact_key)` in `policy_id` while
    /// enforcing monotonic `generation` semantics and keeping `total_bytes`
    /// synchronized before releasing the policy shard lock.
    fn remove_exact_in_policy(
        &self,
        policy_id: &str,
        generation: u32,
        scope_fp: &str,
        exact_key: &str,
        now: Instant,
    ) {
        if let Some(mut policy_ref) = self.policies.get_mut(policy_id) {
            let policy = &mut *policy_ref;
            if generation < policy.generation {
                return;
            }
            if generation > policy.generation {
                policy.generation = generation;
                policy.heap_bytes = 0;
                policy.entries = VecDeque::new();
            }
            while policy.entries.front().is_some_and(|e| e.expires_at <= now) {
                if let Some(removed) = policy.entries.pop_front() {
                    policy.heap_bytes = policy.heap_bytes.saturating_sub(removed.heap_bytes);
                }
            }
            policy.entries.retain(|e| {
                if e.exact_key == exact_key && e.scope_fp == scope_fp {
                    policy.heap_bytes = policy.heap_bytes.saturating_sub(e.heap_bytes);
                    false
                } else {
                    true
                }
            });
            compact_deque(&mut policy.entries);
            let (prev, next) = policy.sync_bytes();
            self.apply_policy_delta(prev, next);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_gateway::reasoning_state::{Publisher, ReasoningItem, ReasoningOrigin};
    use aisix_gateway::{ChatMessage, FinishReason, UsageStats};

    fn resp(text: &str) -> ChatResponse {
        ChatResponse {
            provider_fields: Default::default(),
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
            provider_fields: Default::default(),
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
        let exact_sum_of = |c: &MemorySemanticCache| -> usize {
            c.policies
                .iter()
                .map(|p| {
                    let computed = p.entries.iter().map(|e| e.heap_bytes).sum::<usize>()
                        + deque_slot_bytes(&p.entries);
                    assert_eq!(p.bytes, computed);
                    assert!(p.bytes <= MAX_POLICY);
                    computed
                })
                .sum()
        };
        assert_eq!(store.local_byte_count(), exact_sum_of(&store));

        // 5. Generation bump on p4 reconciles its bytes (including reserved
        //    VecDeque slots) cleanly.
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
        assert_eq!(store.local_byte_count(), exact_sum_of(&store));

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
                            provider_fields: Default::default(),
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
        assert_eq!(shared.local_byte_count(), exact_sum_of(&shared));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_cross_policy_eviction_does_not_over_evict_and_reserved_deque_slots_are_budgeted(
    ) {
        const MAX_ENTRY: usize = 256 * 1024;
        const MAX_POLICY: usize = 1024 * 1024; // 1 MiB per policy
        const MAX_TOTAL: usize = 2 * 1024 * 1024; // 2 MiB global

        let big = |n: usize| ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "cmpl".into(),
            model: "gpt-4.1".into(),
            message: ChatMessage::assistant("z".repeat(n)),
            finish_reason: FinishReason::Stop,
            usage: UsageStats::new(10, 10),
            service_tier: None,
        };

        // 1. Grow a policy's VecDeque, expire half so > 25% occupancy remains,
        //    and verify reserved empty VecDeque slots are charged in both
        //    policy.bytes and total_bytes.
        let deque_store = MemorySemanticCache::with_budgets(MAX_ENTRY, MAX_POLICY, MAX_TOTAL);
        for i in 0..40 {
            deque_store
                .store(
                    "dq",
                    1,
                    "fp",
                    &format!("short-{i}"),
                    vec![1.0, 0.0],
                    resp("s"),
                    Duration::from_millis(80),
                    1000,
                )
                .await
                .unwrap();
        }
        for i in 0..45 {
            deque_store
                .store(
                    "dq",
                    1,
                    "fp",
                    &format!("long-{i}"),
                    vec![1.0, 0.0],
                    resp("l"),
                    TTL,
                    1000,
                )
                .await
                .unwrap();
        }
        tokio::time::sleep(Duration::from_millis(120)).await;
        deque_store
            .store(
                "dq",
                1,
                "fp",
                "trigger",
                vec![1.0, 0.0],
                resp("t"),
                TTL,
                1000,
            )
            .await
            .unwrap();
        {
            let p = deque_store.policies.get("dq").unwrap();
            assert!(
                p.entries.capacity() > p.entries.len(),
                "expected spare reserved VecDeque slots ({} cap vs {} len)",
                p.entries.capacity(),
                p.entries.len()
            );
            let live_heap: usize = p.entries.iter().map(|e| e.heap_bytes).sum();
            let full_deque_bytes = deque_slot_bytes(&p.entries);
            assert_eq!(p.bytes, live_heap + full_deque_bytes);
            assert_eq!(deque_store.local_byte_count(), p.bytes);
        }

        // 2. Multi-threaded cross-policy eviction race across GUARANTEED distinct
        //    DashMap shards: Policy X (~960 KiB in 64 KiB entries) and Policy Y
        //    (~896 KiB in 64 KiB entries) sit in different shards near the 2 MiB
        //    cap (~1,984 KiB with Policy Z ~128 KiB). Thread A inserts 220 KiB
        //    into Policy A (selecting Policy X and pausing 35ms before publishing
        //    its reclaimed delta), while Thread B inserts 110 KiB into Policy Y
        //    5ms later (making Policy Y ~1,006 KiB > Policy X so an uncoordinated
        //    evictor selects Policy Y in a distinct shard and re-evicts the same excess).
        let mut raw_warm = MemorySemanticCache::with_budgets(MAX_ENTRY, MAX_POLICY, MAX_TOTAL);
        raw_warm.evict_pause = Some((
            Duration::from_millis(25),
            std::sync::atomic::AtomicBool::new(true),
        ));
        let warm = std::sync::Arc::new(raw_warm);

        let vx_id = "victim-x".to_string();
        warm.store(
            &vx_id,
            1,
            "fp",
            "vx-0",
            vec![1.0; 32],
            big(63 * 1024),
            TTL,
            1000,
        )
        .await
        .unwrap();
        let (vy_id, pa_id) = {
            let _vx_lock = warm.policies.get_mut(&vx_id).unwrap();
            let vy = (0..1024)
                .map(|n| format!("victim-y-{n}"))
                .find(|cand| warm.policies.try_entry(cand.clone()).is_some())
                .expect("distinct DashMap shard for victim-y");
            warm.policies.insert(
                vy.clone(),
                PolicyEntries {
                    generation: 1,
                    entries: VecDeque::new(),
                    heap_bytes: 0,
                    bytes: 0,
                },
            );
            let _vy_lock = warm.policies.get_mut(&vy).unwrap();
            let pa = (0..1024)
                .map(|n| format!("policy-a-{n}"))
                .find(|cand| warm.policies.try_entry(cand.clone()).is_some())
                .unwrap_or_else(|| "policy-a".to_string());
            (vy, pa)
        };
        warm.policies.remove(&vy_id);

        for i in 1..15 {
            warm.store(
                &vx_id,
                1,
                "fp",
                &format!("vx-{i}"),
                vec![1.0; 32],
                big(63 * 1024),
                TTL,
                1000,
            )
            .await
            .unwrap();
        }
        for i in 0..14 {
            warm.store(
                &vy_id,
                1,
                "fp",
                &format!("vy-{i}"),
                vec![1.0; 32],
                big(63 * 1024),
                TTL,
                1000,
            )
            .await
            .unwrap();
        }
        for i in 0..2 {
            warm.store(
                "policy-z",
                1,
                "fp",
                &format!("pz-{i}"),
                vec![1.0; 32],
                big(63 * 1024),
                TTL,
                1000,
            )
            .await
            .unwrap();
        }
        assert!(warm.local_byte_count() <= MAX_TOTAL);

        let start_barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let plans = [
            (pa_id, 220 * 1024, Duration::ZERO),
            (vy_id.clone(), 110 * 1024, Duration::from_millis(5)),
        ];
        let mut handles = Vec::new();
        for (idx, (pol, sz, delay)) in plans.into_iter().enumerate() {
            let s = std::sync::Arc::clone(&warm);
            let b = std::sync::Arc::clone(&start_barrier);
            let rt = tokio::runtime::Handle::current();
            let payload = ChatResponse {
                provider_fields: Default::default(),
                logprobs: None,
                more_choices: Vec::new(),
                id: "cmpl".into(),
                model: "gpt-4.1".into(),
                message: ChatMessage::assistant("z".repeat(sz)),
                finish_reason: FinishReason::Stop,
                usage: UsageStats::new(10, 10),
                service_tier: None,
            };
            handles.push(tokio::task::spawn_blocking(move || {
                b.wait();
                if !delay.is_zero() {
                    std::thread::sleep(delay);
                }
                rt.block_on(s.store(
                    &pol,
                    1,
                    "fp",
                    &format!("race-{idx}"),
                    vec![1.0; 32],
                    payload,
                    TTL,
                    1000,
                ))
                .unwrap();
            }));
        }
        for h in handles {
            h.await.unwrap();
        }

        assert!(warm.local_byte_count() <= MAX_TOTAL);
        // Victim entries are ~64 KiB each, so coordinated eviction overshoots
        // MAX_TOTAL by less than one ~64 KiB entry (staying >= MAX_TOTAL - 96 KiB).
        // Uncoordinated dual-victim eviction across distinct shards removes ~192 KiB
        // from X AND ~256 KiB from Y, dropping residency well below MAX_TOTAL - 96 KiB.
        assert!(
            warm.local_byte_count() >= MAX_TOTAL - 96 * 1024,
            "cross-policy concurrent eviction over-evicted warm store down to {} bytes (< {})",
            warm.local_byte_count(),
            MAX_TOTAL - 96 * 1024
        );
        let warm_reconciled: usize = warm
            .policies
            .iter()
            .map(|p| {
                let computed = p.entries.iter().map(|e| e.heap_bytes).sum::<usize>()
                    + deque_slot_bytes(&p.entries);
                assert_eq!(p.bytes, computed);
                assert!(p.bytes <= MAX_POLICY);
                computed
            })
            .sum();
        assert_eq!(warm.local_byte_count(), warm_reconciled);

        // 3. Tight global budget where a newly admitted entry fits exactly
        //    (`min_entry_bytes == max_total_bytes`) after an earlier entry:
        //    global eviction must evict the older entry and shrink spare deque
        //    slots rather than evicting the newly admitted entry itself.
        let probe_resp = resp("exact-fit");
        let exact_fit_budget = std::mem::size_of::<SemanticEntry>()
            + semantic_entry_heap_bytes("fp", "second", 2, &probe_resp);
        let tight = MemorySemanticCache::with_budgets(
            exact_fit_budget,
            exact_fit_budget * 4,
            exact_fit_budget,
        );
        tight
            .store("tp", 1, "fp", "first", vec![1.0, 0.0], resp("a"), TTL, 100)
            .await
            .unwrap();
        tight
            .store(
                "tp",
                1,
                "fp",
                "second",
                vec![1.0, 0.0],
                probe_resp,
                TTL,
                100,
            )
            .await
            .unwrap();
        assert_eq!(tight.local_entry_count(), Some(1));
        assert_eq!(tight.local_byte_count(), exact_fit_budget);

        // 4. Embedding-free `invalidate_exact` removes only the targeted
        //    `(policy, generation, scope_fp, exact_key)` entry, honors
        //    generation monotonicity, and reconciles `total_bytes`.
        let inv = MemorySemanticCache::new();
        inv.store(
            "p1",
            2,
            "scope-a",
            "k1",
            vec![1.0, 0.0],
            resp("v1"),
            TTL,
            10,
        )
        .await
        .unwrap();
        inv.store(
            "p1",
            2,
            "scope-b",
            "k1",
            vec![1.0, 0.0],
            resp("v-other-scope"),
            TTL,
            10,
        )
        .await
        .unwrap();
        inv.store(
            "p2",
            0,
            "scope-a",
            "k1",
            vec![1.0, 0.0],
            resp("v-other-policy"),
            TTL,
            10,
        )
        .await
        .unwrap();
        // Stale generation (< 2) is ignored.
        inv.invalidate_exact("p1", 1, "scope-a", "k1")
            .await
            .unwrap();
        assert!(inv
            .lookup("p1", 2, "scope-a", &[1.0, 0.0], 0.85)
            .await
            .unwrap()
            .is_some());
        // Matching generation removes `(scope-a, k1)` without touching `scope-b` or `p2`.
        inv.invalidate_exact("p1", 2, "scope-a", "k1")
            .await
            .unwrap();
        assert!(inv
            .lookup("p1", 2, "scope-a", &[1.0, 0.0], 0.85)
            .await
            .unwrap()
            .is_none());
        assert_eq!(
            inv.lookup("p1", 2, "scope-b", &[1.0, 0.0], 0.85)
                .await
                .unwrap()
                .unwrap()
                .response
                .message
                .content_str(),
            "v-other-scope"
        );
        assert_eq!(
            inv.lookup("p2", 0, "scope-a", &[1.0, 0.0], 0.85)
                .await
                .unwrap()
                .unwrap()
                .response
                .message
                .content_str(),
            "v-other-policy"
        );
        let oversize = resp(&"x".repeat(DEFAULT_SEMANTIC_MAX_ENTRY_BYTES + 1));
        assert!(!inv.accepts_entry("scope-a", "k1", &oversize, 10));
        assert!(!inv.accepts_entry("scope-a", "k1", &resp("small"), 0));
        assert!(inv.accepts_entry("scope-a", "k1", &resp("small"), 10));
    }
}
