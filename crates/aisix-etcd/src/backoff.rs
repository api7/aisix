//! Exponential backoff with bounded jitter used by the watch supervisor when
//! reconnecting to etcd (ceilings 1s → 2s → 4s → 8s → 16s → 32s → 60s max,
//! each step sampled in `[ceil(step / 2), step]`, plus graceful stream-end
//! delay in `[100ms, 1500ms]`).
//!
//! This is a pure data structure — it returns durations. The calling task is
//! responsible for actually sleeping.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

pub const BASE_MS: u64 = 1_000;
pub const MAX_MS: u64 = 60_000;
pub const GRACEFUL_MIN_MS: u64 = 100;
pub const GRACEFUL_MAX_MS: u64 = 1_500;

/// Deterministically map `sample` into `[lo, hi]` inclusive (`lo <= hi`).
pub(crate) const fn map_sample_inclusive(lo: u64, hi: u64, sample: u64) -> u64 {
    if lo >= hi {
        return lo;
    }
    let span = (hi - lo).saturating_add(1);
    lo + (sample % span)
}

/// Draw a non-cryptographic sample in `[lo, hi]` inclusive for reconnect
/// jitter, mixing OS-seeded [`RandomState`] with a monotonic counter so
/// concurrent reconnects never share identical state.
pub(crate) fn sample_inclusive(lo: u64, hi: u64) -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(seq);
    map_sample_inclusive(lo, hi, hasher.finish())
}

/// Sample a graceful watch stream-close pause in `[GRACEFUL_MIN_MS, GRACEFUL_MAX_MS]`.
pub fn graceful_delay() -> Duration {
    graceful_delay_with(sample_inclusive)
}

pub(crate) fn graceful_delay_with(mut pick: impl FnMut(u64, u64) -> u64) -> Duration {
    let ms = pick(GRACEFUL_MIN_MS, GRACEFUL_MAX_MS).clamp(GRACEFUL_MIN_MS, GRACEFUL_MAX_MS);
    Duration::from_millis(ms)
}

#[derive(Debug, Clone)]
pub struct ExpBackoff {
    current_ms: u64,
    base_ms: u64,
    max_ms: u64,
}

impl Default for ExpBackoff {
    fn default() -> Self {
        Self::new(BASE_MS, MAX_MS)
    }
}

impl ExpBackoff {
    pub const fn new(base_ms: u64, max_ms: u64) -> Self {
        Self {
            current_ms: base_ms,
            base_ms,
            max_ms,
        }
    }

    /// The pre-jitter ceiling for the next step (used as the steady-state
    /// health duration required before resetting escalated backoff).
    pub const fn current_ceiling(&self) -> Duration {
        Duration::from_millis(self.current_ms)
    }

    /// Return a jittered delay in `[ceil(current_ms / 2), current_ms]` and
    /// advance the ceiling for the next call, saturating at `max_ms`.
    pub fn next_delay(&mut self) -> Duration {
        self.next_delay_with(sample_inclusive)
    }

    pub(crate) fn next_delay_with(&mut self, mut pick: impl FnMut(u64, u64) -> u64) -> Duration {
        let hi = self.current_ms;
        let lo = hi.div_ceil(2);
        let ms = pick(lo, hi).clamp(lo, hi);
        self.current_ms = (self.current_ms.saturating_mul(2)).min(self.max_ms);
        Duration::from_millis(ms)
    }

    /// Reset the backoff after a successful reconnect so the next failure
    /// restarts from the `base_ms` ceiling.
    pub fn reset(&mut self) {
        self.current_ms = self.base_ms;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONST_BACKOFF: ExpBackoff = ExpBackoff::new(BASE_MS, MAX_MS);

    #[test]
    fn const_constructor_and_default_match_1s_to_60s() {
        let b = ExpBackoff::default();
        assert_eq!(b.base_ms, CONST_BACKOFF.base_ms);
        assert_eq!(b.max_ms, CONST_BACKOFF.max_ms);
        assert_eq!(b.base_ms, BASE_MS);
        assert_eq!(b.max_ms, MAX_MS);
    }

    #[test]
    fn ceiling_and_floor_schedules_double_then_saturate_at_max() {
        let mut upper = ExpBackoff::new(1_000, 60_000);
        let hi_seq: Vec<u64> = (0..8)
            .map(|_| upper.next_delay_with(|_lo, hi| hi).as_millis() as u64)
            .collect();
        assert_eq!(
            hi_seq,
            vec![1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 60_000, 60_000]
        );

        let mut lower = ExpBackoff::new(1_000, 60_000);
        let lo_seq: Vec<u64> = (0..8)
            .map(|_| lower.next_delay_with(|lo, _hi| lo).as_millis() as u64)
            .collect();
        assert_eq!(
            lo_seq,
            vec![500, 1_000, 2_000, 4_000, 8_000, 16_000, 30_000, 30_000]
        );

        let mut odd_lower = ExpBackoff::new(1, 5);
        let odd_lo: Vec<u64> = (0..4)
            .map(|_| odd_lower.next_delay_with(|lo, _hi| lo).as_millis() as u64)
            .collect();
        assert_eq!(odd_lo, vec![1, 1, 2, 3]);
    }

    #[test]
    fn sample_mapping_hits_exact_endpoints_and_stays_in_range() {
        assert_eq!(map_sample_inclusive(500, 1_000, 0), 500);
        assert_eq!(map_sample_inclusive(500, 1_000, 500), 1_000);
        assert_eq!(map_sample_inclusive(500, 1_000, 501), 500);
        assert_eq!(map_sample_inclusive(1_000, 1_000, 42), 1_000);

        assert_eq!(
            graceful_delay_with(|lo, hi| map_sample_inclusive(lo, hi, 0)),
            Duration::from_millis(GRACEFUL_MIN_MS)
        );
        assert_eq!(
            graceful_delay_with(|lo, hi| map_sample_inclusive(
                lo,
                hi,
                GRACEFUL_MAX_MS - GRACEFUL_MIN_MS
            )),
            Duration::from_millis(GRACEFUL_MAX_MS)
        );

        let mut b = ExpBackoff::new(1_000, 60_000);
        for &hi in &[
            1_000u64, 2_000, 4_000, 8_000, 16_000, 32_000, 60_000, 60_000,
        ] {
            let d = b.next_delay().as_millis() as u64;
            let lo = hi.div_ceil(2);
            assert!(
                (lo..=hi).contains(&d),
                "jittered step {d}ms outside [{lo}, {hi}]"
            );
        }

        let graceful_samples: Vec<u64> = (0..32)
            .map(|_| graceful_delay().as_millis() as u64)
            .collect();
        assert!(graceful_samples
            .iter()
            .all(|d| (GRACEFUL_MIN_MS..=GRACEFUL_MAX_MS).contains(d)));
        assert!(
            graceful_samples.iter().any(|&d| d < GRACEFUL_MAX_MS)
                && graceful_samples
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    >= 4,
            "graceful_delay() did not vary across 32 samples: {graceful_samples:?}"
        );

        let step1_samples: Vec<u64> = (0..32)
            .map(|_| ExpBackoff::default().next_delay().as_millis() as u64)
            .collect();
        assert!(step1_samples.iter().all(|d| (500..=1_000).contains(d)));
        assert!(
            step1_samples.iter().any(|&d| d < 1_000)
                && step1_samples
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    >= 4,
            "ExpBackoff::next_delay() did not jitter across 32 samples: {step1_samples:?}"
        );
    }

    #[test]
    fn reset_returns_to_base_window() {
        let mut b = ExpBackoff::new(500, 8_000);
        b.next_delay();
        b.next_delay();
        b.reset();
        assert_eq!(b.next_delay_with(|_lo, hi| hi).as_millis() as u64, 500);
        b.reset();
        assert_eq!(b.next_delay_with(|lo, _hi| lo).as_millis() as u64, 250);
    }
}
