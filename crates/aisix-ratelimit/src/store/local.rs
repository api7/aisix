//! In-process counter store — the historical, default backend.
//!
//! Behaviour-identical to the pre-#798 limiter: 64 `parking_lot::RwLock`
//! partitions of per-key window counters guarded by one `parking_lot::Mutex`
//! each. Fully expired idle keys (`in_flight == 0` and every fixed/sliding
//! window expired) are reclaimed opportunistically with a bounded resumable
//! cursor one partition at a time without blocking live callers. State is
//! per-replica and not shared, so a multi-replica cluster multiplies every
//! limit by the replica count — exactly what [`super::redis`] exists to fix.
//! `member` is ignored here (concurrency is a plain `in_flight` counter).

use aisix_core::{RateLimit, RateLimitScope, RateLimitWindowType};
use async_trait::async_trait;
use parking_lot::{Mutex, RwLock};
use std::collections::hash_map::RandomState;
use std::collections::HashMap;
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

/// Number of sharded sweep partitions (`64` `parking_lot::RwLock` shards,
/// matching `DashMap`'s default shard count while giving each shard a dense
/// entry table and resumable sweep cursor).
const NUM_SWEEP_PARTITIONS: usize = 64;
/// Opportunistically sweep one partition every N mutating operations.
const SWEEP_OP_INTERVAL: usize = 32;
/// Maximum entries probed in a single opportunistic sweep tick so request-path
/// work and shard read-lock hold time stay strictly O(1) regardless of active
/// daily key cardinality.
const MAX_SWEEP_PROBES_PER_TICK: usize = 64;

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

#[derive(Default)]
struct LocalPartition {
    index: HashMap<String, usize>,
    entries: Vec<(String, Arc<Mutex<KeyState>>)>,
}

impl LocalPartition {
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn get(&self, key: &str) -> Option<Arc<Mutex<KeyState>>> {
        self.index
            .get(key)
            .map(|&idx| Arc::clone(&self.entries[idx].1))
    }

    fn get_or_insert(&mut self, key: &str) -> Arc<Mutex<KeyState>> {
        if let Some(&idx) = self.index.get(key) {
            return Arc::clone(&self.entries[idx].1);
        }
        let idx = self.entries.len();
        let state = Arc::new(Mutex::new(KeyState::new()));
        let owned = key.to_string();
        self.entries.push((owned.clone(), Arc::clone(&state)));
        self.index.insert(owned, idx);
        state
    }
}

#[derive(Default)]
struct PartitionSlot {
    lock: RwLock<LocalPartition>,
    cursor: AtomicUsize,
}

/// Per-process window store.
pub struct LocalStore<C: Clock = SystemClock> {
    partitions: Box<[PartitionSlot; NUM_SWEEP_PARTITIONS]>,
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
        let partitions = Box::new(std::array::from_fn(|_| PartitionSlot::default()));
        Self {
            partitions,
            partition_hasher: RandomState::new(),
            sweep_ops: AtomicUsize::new(0),
            sweep_cursor: AtomicUsize::new(0),
            clock,
        }
    }

    fn partition_index(&self, key: &str) -> usize {
        (self.partition_hasher.hash_one(key) as usize) % NUM_SWEEP_PARTITIONS
    }

    fn partition_for(&self, key: &str) -> &PartitionSlot {
        &self.partitions[self.partition_index(key)]
    }

    fn get_existing(&self, key: &str) -> Option<Arc<Mutex<KeyState>>> {
        self.partition_for(key).lock.read().get(key)
    }

    fn state_for(&self, key: &str) -> Arc<Mutex<KeyState>> {
        let slot = self.partition_for(key);
        if let Some(entry) = slot.lock.read().get(key) {
            return entry;
        }
        slot.lock.write().get_or_insert(key)
    }

    fn maybe_sweep_with(&self, now: impl FnOnce() -> u64) {
        let tick = self
            .sweep_ops
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        if tick.is_multiple_of(SWEEP_OP_INTERVAL) {
            let idx = self.sweep_cursor.fetch_add(1, Ordering::Relaxed) % NUM_SWEEP_PARTITIONS;
            if !self.partitions[idx].lock.read().is_empty() {
                self.sweep_partition_step(idx, now(), MAX_SWEEP_PROBES_PER_TICK, || {});
            }
        }
    }

    fn sweep_partition_step(
        &self,
        idx: usize,
        probe_now: u64,
        max_probes: usize,
        after_probe: impl FnOnce(),
    ) {
        let slot = &self.partitions[idx];
        let (expired, end, probed_len) = {
            let p = slot.lock.read();
            let len = p.len();
            if len == 0 || max_probes == 0 {
                return;
            }
            let start = slot.cursor.load(Ordering::Relaxed) % len;
            let end = start.saturating_add(max_probes).min(len);
            let mut expired = Vec::new();
            for (key, arc) in &p.entries[start..end] {
                if Arc::strong_count(arc) == 1
                    && arc.try_lock().is_some_and(|s| s.is_reclaimable(probe_now))
                {
                    expired.push(key.clone());
                }
            }
            (expired, end, len)
        };

        after_probe();

        if expired.is_empty() {
            slot.cursor
                .store(if end >= probed_len { 0 } else { end }, Ordering::Relaxed);
            return;
        }

        let mut p = slot.lock.write();
        // Re-read the clock inside the exclusive removal check so a clock
        // rollback between candidate probing and removal cannot delete usage
        // that remains live at the current clock reading.
        let fresh_now = self.clock.unix_secs();
        for k in expired {
            // Re-verify under the shard's exclusive write lock: if a concurrent
            // caller cloned `Arc` after the probe above, `strong_count > 1`
            // keeps the entry in the map so its subsequent update is never lost.
            if let Some(&entry_idx) = p.index.get(&k) {
                let can_remove = {
                    let arc = &p.entries[entry_idx].1;
                    Arc::strong_count(arc) == 1
                        && arc.try_lock().is_some_and(|s| s.is_reclaimable(fresh_now))
                };
                if can_remove {
                    p.index.remove(&k);
                    p.entries.swap_remove(entry_idx);
                    if entry_idx < p.entries.len() {
                        let moved_key = p.entries[entry_idx].0.clone();
                        if let Some(slot_idx) = p.index.get_mut(&moved_key) {
                            *slot_idx = entry_idx;
                        }
                    }
                }
            }
        }
        // Avoid `shrink_to` on non-empty partitions so a bounded 64-entry
        // request-path sweep never triggers an O(N) whole-partition rehash
        // under the exclusive write lock. Only drop backing buffers when the
        // entire partition drains to zero entries (O(1), zero rehashing).
        if p.entries.is_empty() {
            p.entries = Vec::new();
            p.index = HashMap::new();
        }
        // Advance monotonically to `end` (wrapping at `new_len`) rather than
        // rewinding to `earliest_removed`: trickle short-lived arrivals at the
        // tail swapped into an early slot cannot pin the cursor and starve
        // later slots, and any swapped-in element at `< end` is visited on the
        // next wraparound pass.
        let new_len = p.len();
        let next_cursor = if end >= new_len { 0 } else { end };
        slot.cursor.store(next_cursor, Ordering::Relaxed);
    }

    /// Reclaim all currently idle, fully-expired key entries across every
    /// partition at the store's current clock instant.
    pub fn sweep_expired(&self) {
        let now = self.clock.unix_secs();
        for idx in 0..NUM_SWEEP_PARTITIONS {
            self.partitions[idx].cursor.store(0, Ordering::Relaxed);
            self.sweep_partition_step(idx, now, usize::MAX, || {});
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
        self.maybe_sweep_with(|| self.clock.unix_secs());
        let state = self.state_for(key);
        let mut s = state.lock();
        // Sample the admission clock inside the per-key mutex so an earlier
        // pre-lock or sweep timestamp cannot overwrite a newer window bucket
        // recorded by a concurrent request across a second boundary.
        let now = self.clock.unix_secs();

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
        if let Some(state) = self.get_existing(key) {
            let mut s = state.lock();
            let now = self.clock.unix_secs();
            return s.check_tokens(limits, now);
        }
        let now = self.clock.unix_secs();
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
        let state = self.state_for(key);
        {
            let mut s = state.lock();
            if tokens > 0 {
                let now = self.clock.unix_secs();
                s.add_tokens(now, tokens, window_type);
            }
            s.in_flight = s.in_flight.saturating_sub(1);
        }
        drop(state);
        self.maybe_sweep_with(|| self.clock.unix_secs());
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
        let state = self.state_for(key);
        {
            let mut s = state.lock();
            let now = self.clock.unix_secs();
            s.add_tokens(now, tokens, window_type);
        }
        drop(state);
        self.maybe_sweep_with(|| self.clock.unix_secs());
    }

    fn local_key_count(&self) -> Option<u64> {
        Some(
            self.partitions
                .iter()
                .map(|p| p.lock.read().len() as u64)
                .sum(),
        )
    }

    async fn peek(&self, key: &str, limits: &RateLimit) -> Option<RateLimitStatus> {
        let Some(state) = self.get_existing(key) else {
            if limits.is_unrestricted() {
                return None;
            }
            let now = self.clock.unix_secs();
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
        let now = self.clock.unix_secs();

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

    #[tokio::test]
    async fn removal_recheck_preserves_entry_cloned_between_probe_and_remove() {
        let clock = ManualClock::new(T0 + 10);
        let store = LocalStore::with_clock(clock.clone());
        let rps_limit = RateLimit {
            rps: Some(5),
            ..RateLimit::default()
        };

        store.acquire("race-arc", &rps_limit, "m1").await.unwrap();
        store.release("race-arc", "m1");
        let idx = store.partition_index("race-arc");

        // Advance clock so the initial read-lock probe selects `race-arc` as an
        // expired candidate, then ONLY clone its `Arc` in the hook before the
        // write-lock removal predicate runs (keeping `is_reclaimable == true`
        // during removal so `Arc::strong_count == 1` alone prevents unlinking),
        // and record token usage through that `Arc` AFTER the sweep returns.
        clock.set(T0 + 11);
        let mut mid_sweep_arc: Option<Arc<Mutex<KeyState>>> = None;
        store.sweep_partition_step(idx, T0 + 11, MAX_SWEEP_PROBES_PER_TICK, || {
            let cloned = store
                .get_existing("race-arc")
                .expect("candidate still present before write-lock removal");
            mid_sweep_arc = Some(cloned);
        });
        let held = mid_sweep_arc.expect("hook cloned candidate Arc");
        held.lock()
            .add_tokens(T0 + 11, 150, RateLimitWindowType::Fixed);
        drop(held);

        assert!(
            store.get_existing("race-arc").is_some(),
            "write-lock removal recheck must preserve entry when a caller cloned its Arc after probing"
        );
        let tight_tpm = RateLimit {
            tpm: Some(150),
            ..RateLimit::default()
        };
        assert!(
            store.check_tokens("race-arc", &tight_tpm).await.is_err(),
            "usage recorded through the mid-sweep Arc must remain visible"
        );
    }

    #[tokio::test]
    async fn removal_recheck_preserves_entry_when_clock_rolls_back_before_remove() {
        let clock = ManualClock::new(T0 + 10);
        let store = LocalStore::with_clock(clock.clone());
        let rps_one = RateLimit {
            rps: Some(1),
            ..RateLimit::default()
        };

        store.acquire("race-clock", &rps_one, "m1").await.unwrap();
        store.release("race-clock", "m1");
        let idx = store.partition_index("race-clock");

        // Probe at T0 + 11 (where `race-clock` looks expired), then roll the
        // clock back to T0 + 10 before the write-lock removal phase runs.
        clock.set(T0 + 11);
        store.sweep_partition_step(idx, T0 + 11, MAX_SWEEP_PROBES_PER_TICK, || {
            clock.set(T0 + 10);
        });

        assert!(
            store.get_existing("race-clock").is_some(),
            "removal predicate must re-read current clock and preserve live quota on rollback"
        );
        assert!(
            store.acquire("race-clock", &rps_one, "m2").await.is_err(),
            "preserved RPS=1 usage at T0 + 10 must still enforce its quota"
        );
    }

    #[tokio::test]
    async fn bounded_sweep_resumes_past_live_daily_keys_without_full_partition_scan() {
        let clock = ManualClock::new(T0 + 10);
        let store = LocalStore::with_clock(clock.clone());
        let target_idx = 0usize;

        // Deterministically generate keys mapping to partition 0:
        // first 200 live daily-token keys, followed by 40 short-lived RPS keys.
        let mut live_keys = Vec::with_capacity(200);
        let mut expired_keys = Vec::with_capacity(40);
        let mut seq = 0usize;
        while live_keys.len() < 200 {
            let candidate = format!("p0-live-{seq}");
            seq += 1;
            if store.partition_index(&candidate) == target_idx {
                store.add_tokens(&candidate, 10, RateLimitWindowType::Fixed);
                live_keys.push(candidate);
            }
        }
        while expired_keys.len() < 40 {
            let candidate = format!("p0-exp-{seq}");
            seq += 1;
            if store.partition_index(&candidate) == target_idx {
                store
                    .acquire(
                        &candidate,
                        &RateLimit {
                            rps: Some(5),
                            ..RateLimit::default()
                        },
                        "m",
                    )
                    .await
                    .unwrap();
                store.release(&candidate, "m");
                expired_keys.push(candidate);
            }
        }

        // Advance by 2 seconds: all 40 RPS keys at indices 200..240 are now
        // expired, while all 200 TPD keys at indices 0..200 remain live.
        clock.set(T0 + 12);

        // One bounded sweep tick probes at most MAX_SWEEP_PROBES_PER_TICK (64)
        // entries (indices 0..64), so none of the tail keys at 200..240 are
        // visited in a single request-path tick.
        store.sweep_partition_step(target_idx, T0 + 12, MAX_SWEEP_PROBES_PER_TICK, || {});
        assert_eq!(store.partitions[target_idx].lock.read().len(), 240);

        // Continuing bounded ticks resumes from the saved cursor past the 200
        // live keys and reclaims every expired tail key within O(N / 64) ticks.
        for _ in 0..6 {
            store.sweep_partition_step(target_idx, T0 + 12, MAX_SWEEP_PROBES_PER_TICK, || {});
        }
        assert_eq!(store.partitions[target_idx].lock.read().len(), 200);
        for k in &expired_keys {
            assert!(
                store.get_existing(k).is_none(),
                "expired key {k} not reclaimed"
            );
        }
        for k in &live_keys {
            assert!(
                store.get_existing(k).is_some(),
                "live key {k} wrongly reclaimed"
            );
        }

        // Regression against cursor-rewind starvation: place 1 expired key at
        // slot 0, 63 live daily keys at slots 1..64, and 64 expired keys at
        // slots 64..128, then append 1 new expired tail key before every tick.
        // Monotonic cursor advancement must still sweep past slots 1..64 and
        // reclaim slots 64..128 instead of pinning at slot 0.
        let trickle_store = LocalStore::with_clock(clock.clone());
        let mut t_seq = 0usize;
        let next_p0_key = |prefix: &str, seq: &mut usize| -> String {
            loop {
                let c = format!("{prefix}-{}", *seq);
                *seq += 1;
                if trickle_store.partition_index(&c) == target_idx {
                    return c;
                }
            }
        };
        let rps_five = RateLimit {
            rps: Some(5),
            ..RateLimit::default()
        };
        clock.set(T0 + 20);
        let head_exp = next_p0_key("tr-head", &mut t_seq);
        trickle_store
            .acquire(&head_exp, &rps_five, "m")
            .await
            .unwrap();
        trickle_store.release(&head_exp, "m");
        for _ in 0..63 {
            let lk = next_p0_key("tr-live", &mut t_seq);
            trickle_store.add_tokens(&lk, 10, RateLimitWindowType::Fixed);
        }
        let mut mid_expired = Vec::with_capacity(64);
        for _ in 0..64 {
            let ek = next_p0_key("tr-mid", &mut t_seq);
            trickle_store.acquire(&ek, &rps_five, "m").await.unwrap();
            trickle_store.release(&ek, "m");
            mid_expired.push(ek);
        }
        let mut now_t = T0 + 22;
        for _ in 0..4 {
            clock.set(now_t);
            let tail_arrival = next_p0_key("tr-tail", &mut t_seq);
            trickle_store
                .acquire(&tail_arrival, &rps_five, "m")
                .await
                .unwrap();
            trickle_store.release(&tail_arrival, "m");
            now_t += 2;
            clock.set(now_t);
            trickle_store.sweep_partition_step(target_idx, now_t, MAX_SWEEP_PROBES_PER_TICK, || {});
        }
        for ek in &mid_expired {
            assert!(
                trickle_store.get_existing(ek).is_none(),
                "mid-table expired key {ek} starved by trickle tail arrivals"
            );
        }
    }

    #[test]
    fn rollover_during_sweep_does_not_roll_fixed_window_backward() {
        use std::sync::Barrier;

        struct PauseClock {
            calls: AtomicUsize,
            start: Barrier,
            finish: Barrier,
        }

        impl Clock for PauseClock {
            fn unix_secs(&self) -> u64 {
                match self.calls.fetch_add(1, Ordering::SeqCst) {
                    0 => 10,
                    1 => {
                        self.start.wait();
                        self.finish.wait();
                        11
                    }
                    _ => 11,
                }
            }
        }

        let s = LocalStore::with_clock(PauseClock {
            calls: AtomicUsize::new(0),
            start: Barrier::new(2),
            finish: Barrier::new(2),
        });
        let cold = (0..300)
            .map(|i| format!("sweep-{i}"))
            .find(|k| s.partition_index(k) != s.partition_index("hot"))
            .unwrap();
        drop(s.state_for(&cold));
        s.sweep_ops.store(SWEEP_OP_INTERVAL - 1, Ordering::SeqCst);
        s.sweep_cursor
            .store(s.partition_index(&cold), Ordering::SeqCst);
        let rps = RateLimit {
            rps: Some(1),
            ..RateLimit::default()
        };

        std::thread::scope(|scope| {
            let handle_b = scope.spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .build()
                    .unwrap()
                    .block_on(async {
                        s.clock.start.wait();
                        let b = s.acquire("hot", &rps, "b").await;
                        s.clock.finish.wait();
                        assert_eq!(b.expect("request B at second 11 must succeed").at_secs, 11);
                    });
            });
            let handle_a = scope.spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .build()
                    .unwrap()
                    .block_on(async {
                        let a = s.acquire("hot", &rps, "a").await;
                        assert!(
                            a.is_err(),
                            "request A resuming after sweep at second 11 must observe B's second-11 admission, got {a:?}"
                        );
                    });
            });
            handle_a.join().unwrap();
            handle_b.join().unwrap();
        });

        let c = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(s.acquire("hot", &rps, "c"));
        assert!(
            c.is_err(),
            "request C must be rejected because second 11 RPS=1 budget was already consumed by B"
        );
    }
}
