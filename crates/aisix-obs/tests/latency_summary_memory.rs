//! Heap one latency series holds while it is in use, and once it is idle.
//!
//! A latency family without configured buckets is a summary: a sketch of the
//! samples of each 20-second window, for the last three windows. The default
//! labels name the API key and the model, so a gateway keeps such a series
//! for every key it has ever served, and most of them are idle at any
//! moment. An idle one must cost its labels, its sum and its count, and
//! nothing for the samples it once had.
//!
//! The counter sees every allocation in the process, so this file holds
//! exactly one test: a second one would run in parallel and skew it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::time::Duration;

use aisix_obs::{Metrics, RequestLabels};

struct CountingAllocator;

static LIVE: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_add(
            new_size as isize - layout.size() as isize,
            Ordering::Relaxed,
        );
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const KEYS: usize = 20;
/// Every key records into two families here.
const FAMILIES: [&str; 2] = [
    "aisix_proxy_request_duration_seconds",
    "aisix_llm_request_duration_seconds",
];
const WINDOW: Duration = Duration::from_secs(20);

/// What the three windows of a series in use may hold. They measure about
/// 7 KiB; at the 0.01% accuracy this replaced they held 768.
const MAX_IN_USE_BYTES: isize = 12 * 1024;
/// What an idle series may hold beyond its labels, sum and count. The
/// smallest sketch there is takes over 1 KiB, so one left behind fails this.
const MAX_IDLE_BYTES: isize = 256;

/// One window's samples, in ascending order: 50 ms to 5 s, evenly spread on
/// a log scale.
fn samples() -> Vec<f64> {
    (0..50)
        .map(|i| 0.05 * 100f64.powf(f64::from(i) / 49.0))
        .collect()
}

fn record(metrics: &Metrics, seconds: &[f64]) {
    for key in 0..KEYS {
        let api_key_id = format!("key-{key}");
        for &seconds in seconds {
            metrics.record_proxy_and_llm_request(
                RequestLabels {
                    api_key_id: &api_key_id,
                    ..Default::default()
                },
                Duration::from_secs_f64(seconds),
            );
        }
    }
}

/// The one exposed value of `series` for every key and family.
fn exposed(exposition: &str, suffix: &str, quantile: Option<f64>) -> Vec<f64> {
    let mut values = Vec::new();
    for family in FAMILIES {
        for key in 0..KEYS {
            let mut wanted = vec![format!("api_key_id=\"key-{key}\"")];
            wanted.extend(quantile.map(|q| format!("quantile=\"{q}\"")));
            let matching: Vec<_> = exposition
                .lines()
                .filter(|line| line.starts_with(&format!("{family}{suffix}{{")))
                .filter(|line| wanted.iter().all(|label| line.contains(label)))
                .collect();
            assert_eq!(
                matching.len(),
                1,
                "{family}{suffix} {wanted:?}: {matching:?}"
            );
            let (_, value) = matching[0].rsplit_once(' ').expect("a sample line");
            values.push(value.parse().expect("a number"));
        }
    }
    values
}

const QUANTILES: [f64; 7] = [0.0, 0.5, 0.9, 0.95, 0.99, 0.999, 1.0];

/// Every series is idle: its quantiles read NaN, and its sum and count still
/// cover all it has ever recorded.
fn assert_only_totals_exposed(metrics: &Metrics, recorded: &[f64]) {
    let exposition = metrics.render();
    for quantile in QUANTILES {
        for value in exposed(&exposition, "", Some(quantile)) {
            assert!(
                value.is_nan(),
                "quantile {quantile} of an idle series: {value}"
            );
        }
    }
    let sum: f64 = recorded.iter().sum();
    for value in exposed(&exposition, "_sum", None) {
        assert!((value - sum).abs() < 1e-6, "sum {value}, recorded {sum}");
    }
    for value in exposed(&exposition, "_count", None) {
        assert_eq!(value, recorded.len() as f64);
    }
}

#[test]
fn a_latency_series_is_small_in_use_and_holds_no_samples_once_idle() {
    let (clock, time) = quanta::Clock::mock();
    time.increment(Duration::from_secs(3600));
    quanta::with_clock(&clock, || {
        let metrics = Metrics::new(false);
        let live = || LIVE.load(Ordering::Relaxed);
        let per_series = |bytes: isize| bytes / (KEYS * FAMILIES.len()) as isize;
        let window = samples();

        // The first sample registers every series. It is still queued, so
        // what is held now is labels, sum and count, and no sketch.
        let mut recorded = vec![window[0]];
        record(&metrics, &recorded);
        let registered = live();

        for _ in 0..3 {
            record(&metrics, &window);
            recorded.extend(&window);
            metrics.run_upkeep();
            time.increment(WINDOW);
        }
        let in_use = per_series(live() - registered);

        time.increment(WINDOW * 2);
        metrics.run_upkeep();
        let idle = per_series(live() - registered);
        assert_only_totals_exposed(&metrics, &recorded);

        // A series that comes back works as before, and a window that a
        // scrape filled rather than maintenance is let go of as well. The
        // scrape above has cached the escaped labels, hence a new baseline.
        let before = live();
        record(&metrics, &window);
        recorded.extend(&window);
        let exposition = metrics.render();
        for quantile in QUANTILES {
            let exact = window[(quantile * 49.0) as usize];
            for value in exposed(&exposition, "", Some(quantile)) {
                assert!(
                    (value - exact).abs() <= exact * 0.01,
                    "quantile {quantile}: {value} is not within 1% of {exact}"
                );
            }
        }
        drop(exposition);
        time.increment(WINDOW * 3);
        metrics.run_upkeep();
        let idle_again = per_series(live() - before);
        assert_only_totals_exposed(&metrics, &recorded);

        eprintln!("bytes per series: {in_use} in use, {idle} idle, {idle_again} idle again");
        assert!(
            in_use <= MAX_IN_USE_BYTES,
            "a series in use holds {in_use} bytes, over the {MAX_IN_USE_BYTES}-byte bound"
        );
        for idle in [idle, idle_again] {
            assert!(
                idle <= MAX_IDLE_BYTES,
                "an idle series holds {idle} bytes beyond its labels, sum and count, \
                 over the {MAX_IDLE_BYTES}-byte bound"
            );
        }
    });
}
