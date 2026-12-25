//! In-process counter store — the historical, default backend.
//!
//! Behaviour-identical to the pre-#798 limiter: sharded `DashMap` partitions
//! of per-key window counters guarded by one `parking_lot::Mutex` each.
//! Fully expired idle keys (`in_flight == 0` and every fixed/sliding window
//! expired) are reclaimed opportunistically one partition at a time without
//! blocking live callers. State is per-replica and not shared, so a
//! multi-replica cluster multiplies every limit by the replica count —
//! exactly what [`super::redis`] exists to fix. `member` is ignored here
//! (concurrency is a plain `in_flight` counter).

use aisix_core::{RateLimit, RateLimitScope, RateLimitWindowType};
use async_trait::async_trait;
use dashmap::DashMap;
use parking_lot::Mutex;
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use super::{
    request_dims, sliding_step_secs, token_dims, AcquireStamp, Dim, RateStore, DAY_SECS, DIM_RPD,
    DIM_RPH, DIM_RPM, DIM_RPS, DIM_TPD, DIM_TPM, HOUR_SECS, MINUTE_SECS, SECOND_SECS,
};
use crate::clock::{Clock, SystemClock};
use crate::error::{LimitDetail, RateLimitError};
use crate::limiter::RateLimitStatus;
use crate::window::{FixedWindowCounter, SlidingWindowCounter, WindowCheck};

/// Number of outer sweep partitions (32 partitions * 2 inner DashMap shards =
/// 64 total `RwLock` shards), letting opportunistic reclamation visit 1/32nd
/// of the keyspace per sweep tick without scanning the whole store.
const NUM_SWEEP_PARTITIONS: usize = 32;
/// Number of inner `DashMap` shards per sweep partition (`DashMap` requires a
/// power of two strictly greater than 1).
const INNER_SHARDS_PER_PARTITION: usize = 2;
/// Opportunistically sweep one partition every N mutating operations.
const SWEEP_OP_INTERVAL: usize = 64;

/// Per-key state guarded by a single mutex. Hot path locks once per
/// request; each operation inside is O(1) for a fixed window and
/// O(window / step) for a sliding one.
#[derive(Debug)]
struct KeyState {
    rps: FixedWindowCounter,
    rpm: FixedWindowCounter,
    rph: FixedWindowCounter,
    rpd: FixedWindowCounter,
    tpm: FixedWindowCounter,
    tpd: FixedWindowCounter,
    /// Allocated on first sliding use, so a bucket that only ever counts
    /// fixed windows carries no sub-buckets. Separate from the fixed
    /// counters: switching a limit's `window_type` starts from zero.
    sliding: Option<Box<SlidingState>>,
    in_flight: u32,
}

/// Each counter is allocated on first use, so a bucket holds rings only
/// for the dimensions its limits actually count.
#[derive(Debug, Default)]
struct SlidingState {
    rpm: Option<SlidingWindowCounter>,
    rph: Option<SlidingWindowCounter>,
    rpd: Option<SlidingWindowCounter>,
    tpm: Option<SlidingWindowCounter>,
    tpd: Option<SlidingWindowCounter>,
}

impl SlidingState {
    fn counter(&mut self, name: &str) -> &mut SlidingWindowCounter {
        let (slot, window) = match name {
            DIM_RPM => (&mut self.rpm, MINUTE_SECS),
            DIM_RPH => (&mut self.rph, HOUR_SECS),
            DIM_RPD => (&mut self.rpd, DAY_SECS),
            DIM_TPM => (&mut self.tpm, MINUTE_SECS),
            DIM_TPD => (&mut self.tpd, DAY_SECS),
            other => unreachable!("dimension {other} has no sliding window"),
        };
        slot.get_or_insert_with(|| SlidingWindowCounter::new(window, sliding_step_secs(window)))
    }

    fn is_expired(&self, now: u64) -> bool {
        let Self {
            rpm,
            rph,
            rpd,
            tpm,
            tpd,
        } = self;
        rpm.as_ref().is_none_or(|c| c.is_expired(now))
            && rph.as_ref().is_none_or(|c| c.is_expired(now))
            && rpd.as_ref().is_none_or(|c| c.is_expired(now))
            && tpm.as_ref().is_none_or(|c| c.is_expired(now))
            && tpd.as_ref().is_none_or(|c| c.is_expired(now))
    }
}

impl KeyState {
    fn new() -> Self {
        Self {
            rps: FixedWindowCounter::new(SECOND_SECS),
            rpm: FixedWindowCounter::new(MINUTE_SECS),
            rph: FixedWindowCounter::new(HOUR_SECS),
            rpd: FixedWindowCounter::new(DAY_SECS),
            tpm: FixedWindowCounter::new(MINUTE_SECS),
            tpd: FixedWindowCounter::new(DAY_SECS),
            sliding: None,
            in_flight: 0,
        }
    }

    fn is_reclaimable(&self, now: u64) -> bool {
        let Self {
            rps,
            rpm,
            rph,
            rpd,
            tpm,
            tpd,
            sliding,
            in_flight,
        } = self;
        *in_flight == 0
            && rps.is_expired(now)
            && rpm.is_expired(now)
            && rph.is_expired(now)
            && rpd.is_expired(now)
            && tpm.is_expired(now)
            && tpd.is_expired(now)
            && sliding.as_deref().is_none_or(|sl| sl.is_expired(now))
    }

    fn fixed(&mut self, name: &str) -> &mut FixedWindowCounter {
        match name {
            DIM_RPS => &mut self.rps,
            DIM_RPM => &mut self.rpm,
            DIM_RPH => &mut self.rph,
            DIM_RPD => &mut self.rpd,
            DIM_TPM => &mut self.tpm,
            DIM_TPD => &mut self.tpd,
            other => unreachable!("unknown dimension {other}"),
        }
    }

    fn sliding(&mut self, name: &str) -> &mut SlidingWindowCounter {
        self.sliding.get_or_insert_with(Box::default).counter(name)
    }

    fn check_and_increment(&mut self, d: &Dim, now: u64) -> WindowCheck {
        match d.step_secs {
            None => self.fixed(d.name).check_and_increment(now, 1, d.limit),
            Some(_) => self.sliding(d.name).check_and_increment(now, 1, d.limit),
        }
    }

    fn decrement(&mut self, d: &Dim, now: u64) {
        match d.step_secs {
            None => self.fixed(d.name).decrement(now, 1),
            Some(_) => self.sliding(d.name).decrement(now, 1),
        }
    }

    /// Undo the increment an acquire at `at` made, in the window (fixed)
    /// or sub-bucket (sliding) it landed in; a no-op once that has rolled.
    fn refund(&mut self, d: &Dim, at: u64) {
        match d.step_secs {
            None => self.fixed(d.name).decrement(at, 1),
            Some(_) => self.sliding(d.name).refund(at, 1),
        }
    }

    fn current(&mut self, d: &Dim, now: u64) -> u64 {
        match d.step_secs {
            None => self.fixed(d.name).current(now),
            Some(_) => self.sliding(d.name).current(now),
        }
    }

    fn is_exceeded(&mut self, d: &Dim, now: u64) -> Option<u64> {
        match d.step_secs {
            None => self.fixed(d.name).is_exceeded(now, d.limit),
            Some(_) => self.sliding(d.name).is_exceeded(now, d.limit),
        }
    }

    fn check_tokens(&mut self, limits: &RateLimit, now: u64) -> Result<(), RateLimitError> {
        for d in token_dims(limits) {
            if let Some(retry) = self.is_exceeded(&d, now) {
                return Err(RateLimitError::Tokens {
                    scope: RateLimitScope::Tokens,
                    detail: LimitDetail::window(d.name, d.limit, self.current(&d, now), retry),
                });
            }
        }
        Ok(())
    }

    fn add_tokens(&mut self, now: u64, tokens: u64, window_type: RateLimitWindowType) {
        for name in [DIM_TPM, DIM_TPD] {
            match window_type {
                RateLimitWindowType::Fixed => self.fixed(name).add(now, tokens),
                RateLimitWindowType::Sliding => self.sliding(name).add(now, tokens),
            }
        }
    }
}

/// Per-process window store.
pub struct LocalStore<C: Clock = SystemClock> {
    partitions: Box<[DashMap<String, Arc<Mutex<KeyState>>>; NUM_SWEEP_PARTITIONS]>,
    partition_hasher: RandomState,
    sweep_ops: AtomicUsize,
    sweep_cursor: AtomicUsize,
    clock: C,
}

impl LocalStore<SystemClock> {
    pub fn new() -> Self {
        Self::with_clock(SystemClock)
    }
}

impl Default for LocalStore<SystemClock> {
    fn default() -> Self {
        Self::new()
    }
}

impl<C: Clock> LocalStore<C> {
    pub fn with_clock(clock: C) -> Self {
        let partitions = Box::new(std::array::from_fn(|_| {
            DashMap::with_shard_amount(INNER_SHARDS_PER_PARTITION)
        }));
        Self {
            partitions,
            partition_hasher: RandomState::new(),
            sweep_ops: AtomicUsize::new(0),
            sweep_cursor: AtomicUsize::new(0),
            clock,
        }
    }

    fn partition_for(&self, key: &str) -> &DashMap<String, Arc<Mutex<KeyState>>> {
        let idx = (self.partition_hasher.hash_one(key) as usize) % NUM_SWEEP_PARTITIONS;
        &self.partitions[idx]
    }

    fn get_existing(&self, key: &str) -> Option<Arc<Mutex<KeyState>>> {
        self.partition_for(key).get(key).map(|entry| entry.clone())
    }

    fn state_for(&self, key: &str) -> Arc<Mutex<KeyState>> {
        let map = self.partition_for(key);
        if let Some(entry) = map.get(key) {
            return entry.clone();
        }
        map.entry(key.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(KeyState::new())))
            .clone()
    }

    fn maybe_sweep_with(&self, now: impl FnOnce() -> u64) {
        let tick = self
            .sweep_ops
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        if tick.is_multiple_of(SWEEP_OP_INTERVAL) {
            let idx = self.sweep_cursor.fetch_add(1, Ordering::Relaxed) % NUM_SWEEP_PARTITIONS;
            if !self.partitions[idx].is_empty() {
                self.sweep_partition(idx, now());
            }
        }
    }

    fn maybe_sweep(&self, now: u64) {
        self.maybe_sweep_with(|| now);
    }

    fn sweep_partition(&self, idx: usize, now: u64) {
        let map = &self.partitions[idx];
        if map.is_empty() {
            return;
        }
        let mut expired = Vec::new();
        for entry in map.iter() {
            let arc = entry.value();
            if Arc::strong_count(arc) == 1 && arc.try_lock().is_some_and(|s| s.is_reclaimable(now))
            {
                expired.push(entry.key().clone());
            }
        }
        for k in expired {
            // Re-verify under the shard's exclusive write lock: if a concurrent
            // caller cloned `Arc` after the probe above, `strong_count > 1`
            // keeps the entry in the map so its subsequent update is never lost.
            map.remove_if(&k, |_, arc| {
                Arc::strong_count(arc) == 1 && arc.try_lock().is_some_and(|s| s.is_reclaimable(now))
            });
        }
    }

    /// Reclaim all currently idle, fully-expired key entries across every
    /// partition at the store's current clock instant.
    pub fn sweep_expired(&self) {
        let now = self.clock.unix_secs();
        for idx in 0..NUM_SWEEP_PARTITIONS {
            self.sweep_partition(idx, now);
        }
    }
}

#[async_trait]
impl<C: Clock> RateStore for LocalStore<C> {
    async fn acquire(
        &self,
        key: &str,
        limits: &RateLimit,
        _member: &str,
    ) -> Result<AcquireStamp, RateLimitError> {
        let now = self.clock.unix_secs();
        self.maybe_sweep(now);
        let state = self.state_for(key);
        let mut s = state.lock();

        // Concurrency first — cheapest and never consumes a window slot.
        if let Some(max) = limits.concurrency {
            if s.in_flight >= max {
                return Err(RateLimitError::Concurrency {
                    detail: LimitDetail::concurrency(u64::from(max), u64::from(s.in_flight)),
                });
            }
        }

        // Token limits — checked but not incremented. We refuse new
        // requests if the window already reached the cap.
        s.check_tokens(limits, now)?;

        // Request limits — checked AND incremented. Layered chain
        // (rps → rpm → rph → rpd) so a tighter window short-circuits a
        // looser one without consuming its slot. If any later layer
        // rejects, every earlier-incremented counter is rolled back by
        // exactly the delta this call contributed — concurrent sibling
        // requests' increments survive.
        //
        // Each rejection first reads the refused window's own state for
        // the 429's `x-ratelimit-*` headers, before the roll-backs.
        let dims = request_dims(limits);
        for (i, d) in dims.iter().enumerate() {
            if let WindowCheck::Full { retry_after_secs } = s.check_and_increment(d, now) {
                let detail =
                    LimitDetail::window(d.name, d.limit, s.current(d, now), retry_after_secs);
                for earlier in &dims[..i] {
                    s.decrement(earlier, now);
                }
                return Err(RateLimitError::Requests {
                    scope: RateLimitScope::Requests,
                    detail,
                });
            }
        }

        s.in_flight += 1;
        Ok(AcquireStamp::local(now))
    }

    async fn check_tokens(&self, key: &str, limits: &RateLimit) -> Result<(), RateLimitError> {
        let now = self.clock.unix_secs();
        if let Some(state) = self.get_existing(key) {
            let mut s = state.lock();
            return s.check_tokens(limits, now);
        }
        KeyState::new().check_tokens(limits, now)
    }

    async fn refund(&self, key: &str, limits: &RateLimit, _member: &str, stamp: AcquireStamp) {
        let Some(state) = self.get_existing(key) else {
            return;
        };
        let mut s = state.lock();
        for d in request_dims(limits) {
            s.refund(&d, stamp.at_secs);
        }
        s.in_flight = s.in_flight.saturating_sub(1);
    }

    async fn commit(
        &self,
        key: &str,
        tokens: u64,
        _member: &str,
        window_type: RateLimitWindowType,
    ) {
        let now = self.clock.unix_secs();
        let state = self.state_for(key);
        {
            let mut s = state.lock();
            s.add_tokens(now, tokens, window_type);
            s.in_flight = s.in_flight.saturating_sub(1);
        }
        drop(state);
        self.maybe_sweep(now);
    }

    fn release(&self, key: &str, _member: &str) {
        // Non-inserting: a release for a never-acquired bucket is a no-op,
        // so the Redis store's belt-and-suspenders local release on the
        // happy path doesn't pollute the local map with empty state.
        if let Some(state) = self.get_existing(key) {
            let mut s = state.lock();
            s.in_flight = s.in_flight.saturating_sub(1);
        }
        self.maybe_sweep_with(|| self.clock.unix_secs());
    }

    fn add_tokens(&self, key: &str, tokens: u64, window_type: RateLimitWindowType) {
        if tokens == 0 {
            return;
        }
        let now = self.clock.unix_secs();
        let state = self.state_for(key);
        {
            let mut s = state.lock();
            s.add_tokens(now, tokens, window_type);
        }
        drop(state);
        self.maybe_sweep(now);
    }

    fn local_key_count(&self) -> Option<u64> {
        Some(self.partitions.iter().map(|p| p.len() as u64).sum())
    }

    async fn peek(&self, key: &str, limits: &RateLimit) -> Option<RateLimitStatus> {
        let now = self.clock.unix_secs();
        let Some(state) = self.get_existing(key) else {
            if limits.is_unrestricted() {
                return None;
            }
            let reset_secs = if limits.window_type.is_sliding() {
                0
            } else {
                MINUTE_SECS - (now % MINUTE_SECS)
            };
            return Some(RateLimitStatus {
                rpm_limit: limits.rpm,
                rpm_used: 0,
                rpm_reset_secs: reset_secs,
                tpm_limit: limits.tpm,
                tpm_used: 0,
                tpm_reset_secs: reset_secs,
                concurrency_limit: limits.concurrency,
                in_flight: 0,
            });
        };
        let mut s = state.lock();

        let in_flight = s.in_flight;

        let (rpm_used, rpm_reset_secs, tpm_used, tpm_reset_secs) =
            if limits.window_type.is_sliding() {
                // Reset is when everything counted now has left the window.
                let read = |c: Option<&SlidingWindowCounter>| {
                    c.map_or((0, 0), |c| (c.current(now), c.reset_secs(now)))
                };
                let sl = s.sliding.as_deref();
                let rpm = read(sl.and_then(|sl| sl.rpm.as_ref()));
                let tpm = read(sl.and_then(|sl| sl.tpm.as_ref()));
                (rpm.0, rpm.1, tpm.0, tpm.1)
            } else {
                // Seconds remaining in the current minute-window.
                let minute_reset = MINUTE_SECS - (now % MINUTE_SECS);
                (
                    s.rpm.current(now),
                    minute_reset,
                    s.tpm.current(now),
                    minute_reset,
                )
            };

        Some(RateLimitStatus {
            rpm_limit: limits.rpm,
            rpm_used,
            rpm_reset_secs,
            tpm_limit: limits.tpm,
            tpm_used,
            tpm_reset_secs,
            concurrency_limit: limits.concurrency,
            in_flight,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[derive(Clone)]
    struct ManualClock(Arc<AtomicU64>);

    impl ManualClock {
        fn new(initial: u64) -> Self {
            Self(Arc::new(AtomicU64::new(initial)))
        }
        fn set(&self, secs: u64) {
            self.0.store(secs, Ordering::SeqCst);
        }
    }

    impl Clock for ManualClock {
        fn unix_secs(&self) -> u64 {
            self.0.load(Ordering::SeqCst)
        }
    }

    const T0: u64 = 1_700_006_400; // aligned to 86_400s day boundary

    #[tokio::test]
    async fn fixed_and_sliding_windows_reclaim_only_after_longest_recorded_window_expires() {
        let clock = ManualClock::new(T0 + 10);
        let store = LocalStore::with_clock(clock.clone());

        // 1. Request-only fixed dimensions: RPS (1s), RPM (60s), RPH (3600s), RPD (86400s).
        store
            .acquire(
                "fixed-rps",
                &RateLimit {
                    rps: Some(5),
                    ..RateLimit::default()
                },
                "m1",
            )
            .await
            .unwrap();
        store.release("fixed-rps", "m1");

        store
            .acquire(
                "fixed-rpd",
                &RateLimit {
                    rpd: Some(5),
                    ..RateLimit::default()
                },
                "m2",
            )
            .await
            .unwrap();
        store.release("fixed-rpd", "m2");

        // 2. Sliding daily window (25 hourly sub-buckets: [T0, T0+86400+3600)).
        let sliding_day = RateLimit {
            rpd: Some(5),
            window_type: RateLimitWindowType::Sliding,
            ..RateLimit::default()
        };
        store
            .acquire("sliding-rpd", &sliding_day, "m3")
            .await
            .unwrap();
        store.release("sliding-rpd", "m3");

        // 3. Held streaming reservation (`in_flight == 1`) must NEVER be reclaimed.
        store
            .acquire(
                "in-flight-stream",
                &RateLimit {
                    rpm: Some(5),
                    ..RateLimit::default()
                },
                "m4",
            )
            .await
            .unwrap();

        assert_eq!(store.local_key_count(), Some(4));

        // Same second: fixed-rps still live.
        store.sweep_expired();
        assert_eq!(store.local_key_count(), Some(4));

        // Next second (T0 + 11): fixed-rps expired and reclaimed; others stay.
        clock.set(T0 + 11);
        store.sweep_expired();
        assert_eq!(store.local_key_count(), Some(3));
        assert!(store.get_existing("fixed-rps").is_none());

        // Exact 24h boundary (T0 + 86_400) AND last second of the 25th hourly
        // sub-bucket (T0 + 89_999): fixed-rpd rolled to next day and is
        // reclaimed, while sliding-rpd's oldest hourly sub-bucket [T0, T0+3600)
        // STILL participates in the 25-bucket rolling sum until T0 + 90_000!
        clock.set(T0 + DAY_SECS);
        store.sweep_expired();
        assert!(store.get_existing("fixed-rpd").is_none());
        assert!(
            store.get_existing("sliding-rpd").is_some(),
            "25-bucket daily sliding window must not reclaim at exact 24h boundary"
        );
        clock.set(T0 + DAY_SECS + HOUR_SECS - 1);
        store.sweep_expired();
        assert!(
            store.get_existing("sliding-rpd").is_some(),
            "25-bucket daily sliding window must survive through the end of the 25th sub-bucket"
        );
        assert!(store.get_existing("in-flight-stream").is_some());

        // Clock rollback before window_start / slot_start keeps non-zero fixed
        // and sliding windows conservative.
        clock.set(T0 + DAY_SECS);
        store
            .acquire(
                "rollback-guard",
                &RateLimit {
                    rph: Some(5),
                    ..RateLimit::default()
                },
                "m5",
            )
            .await
            .unwrap();
        store.release("rollback-guard", "m5");
        clock.set(T0);
        store.sweep_expired();
        assert!(store.get_existing("rollback-guard").is_some());
        assert!(store.get_existing("sliding-rpd").is_some());

        // Exact 25h boundary (T0 + DAY_SECS + HOUR_SECS = T0 + 90_000): both
        // sliding-rpd ([T0, T0+3600)) and rollback-guard ([T0+86400, T0+90000))
        // expire and reclaim, while in-flight-stream stays protected.
        clock.set(T0 + DAY_SECS + HOUR_SECS);
        store.sweep_expired();
        assert!(store.get_existing("sliding-rpd").is_none());
        assert!(store.get_existing("rollback-guard").is_none());
        assert_eq!(store.local_key_count(), Some(1));
        assert!(store.get_existing("in-flight-stream").is_some());

        // Releasing the stream finally allows reclamation.
        store.release("in-flight-stream", "m4");
        store.sweep_expired();
        assert_eq!(store.local_key_count(), Some(0));
    }

    #[tokio::test]
    async fn tpm_to_tpd_dynamic_policy_upgrade_and_concurrent_arc_holder_stay_intact() {
        let clock = ManualClock::new(T0 + 100);
        let store = LocalStore::with_clock(clock.clone());

        // 1. Key starts with TPM-only policy and consumes 10,000 tokens.
        let tpm_only = RateLimit {
            tpm: Some(20_000),
            ..RateLimit::default()
        };
        store.acquire("dyn-key", &tpm_only, "m1").await.unwrap();
        store
            .commit("dyn-key", 10_000, "m1", RateLimitWindowType::Fixed)
            .await;

        // 10 minutes later (TPM expired, TPD still in same day): must NOT drop
        // same-day TPD history so dynamically adding TPD=10,000 refuses immediately.
        clock.set(T0 + 700);
        store.sweep_expired();
        assert!(store.get_existing("dyn-key").is_some());
        let with_tpd = RateLimit {
            tpm: Some(20_000),
            tpd: Some(10_000),
            ..RateLimit::default()
        };
        assert!(
            store.check_tokens("dyn-key", &with_tpd).await.is_err(),
            "same-day TPD consumption must survive after TPM window rolls"
        );

        // Read-only check_tokens and peek on an absent/reclaimed key enforce
        // limits and report headroom without inserting an empty entry.
        let positive_tpm = RateLimit {
            tpm: Some(100),
            ..RateLimit::default()
        };
        assert!(store
            .check_tokens("never-seen", &positive_tpm)
            .await
            .is_ok());
        let peeked = store.peek("never-seen", &positive_tpm).await.unwrap();
        assert_eq!(peeked.tpm_remaining(), Some(100));
        assert!(store.get_existing("never-seen").is_none());

        let zero_tpm = RateLimit {
            tpm: Some(0),
            ..RateLimit::default()
        };
        assert!(store.check_tokens("never-seen", &zero_tpm).await.is_err());
        assert!(store.get_existing("never-seen").is_none());

        // 2. Concurrent caller holding a cloned Arc<Mutex<KeyState>> across a
        //    sweep (before locking) must NOT have its entry unlinked from the map.
        clock.set(T0 + 2 * DAY_SECS);
        let held_arc = store.state_for("dyn-key");
        // Entry is currently fully expired at T0 + 2d, but `held_arc` raises strong_count to 2.
        store.sweep_expired();
        assert!(
            store.get_existing("dyn-key").is_some(),
            "sweep must not unlink an entry while a concurrent caller holds an Arc"
        );
        {
            let mut guard = held_arc.lock();
            guard.add_tokens(clock.unix_secs(), 500, RateLimitWindowType::Fixed);
        }
        drop(held_arc);
        let tight_tpm = RateLimit {
            tpm: Some(500),
            ..RateLimit::default()
        };
        assert!(
            store.check_tokens("dyn-key", &tight_tpm).await.is_err(),
            "tokens committed through pre-fetched Arc must remain visible"
        );

        // 3. Opportunistic background sweeping reclaims expired keys without explicit sweep_expired().
        clock.set(T0 + 4 * DAY_SECS);
        for i in 0..(NUM_SWEEP_PARTITIONS * SWEEP_OP_INTERVAL) {
            let k = format!("ephemeral-{i}");
            store
                .acquire(
                    &k,
                    &RateLimit {
                        rps: Some(10),
                        ..RateLimit::default()
                    },
                    "m",
                )
                .await
                .unwrap();
            store.release(&k, "m");
        }
        assert!(
            store.get_existing("dyn-key").is_none(),
            "opportunistic per-partition sweeping must reclaim expired dyn-key"
        );
    }
}
