//! Removal of the series of callers that have gone quiet
//! (`observability.metrics.series_idle_secs`). Off by default.
//!
//! A series is judged by the caller it names, never by itself: a caller in
//! use keeps every series it has, however long one of them went without a
//! sample. An error counter that left for being rare would come back at 1,
//! and `increase()` does not see a counter begin.
//!
//! No sample is lost to a removal. A worker can hold the handle of a series
//! that has just left the registry and still record into it, so a removed
//! series is parked first and freed once nothing refers to it:
//!
//! - registered again while it is parked, it is the same series that comes
//!   back ([`Parked::take_back`]);
//! - a sample recorded into it meanwhile puts it back on the next upkeep.

use std::{
    borrow::Borrow,
    collections::{HashMap, HashSet},
    hash::{Hash, Hasher},
    sync::{
        atomic::{fence, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use metrics::Key;

/// The labels that name a caller, the narrowest first. A series belongs to
/// the first of them it carries with a value.
const CALLER_LABELS: [&str; 6] = [
    "api_key_id",
    "api_key_name",
    "user_id",
    "user_name",
    "team_id",
    "team_name",
];

/// The callers a series names: the place in [`CALLER_LABELS`] and the value.
/// `unknown` and an empty value name nobody.
fn callers(key: &Key) -> impl Iterator<Item = (usize, &str)> {
    key.labels().filter_map(|label| {
        let place = CALLER_LABELS.iter().position(|name| *name == label.key())?;
        (!matches!(label.value(), "" | "unknown")).then_some((place, label.value()))
    })
}

/// What [`Labels::seen`](crate::prometheus) holds before the first pass over
/// a series: no series has this many samples.
pub(crate) const NEVER_SEEN: u64 = u64::MAX;

/// A series that can be removed.
pub(crate) trait Removable {
    fn key(&self) -> &Key;
    /// A number that every sample changes.
    fn samples(&self) -> u64;
    /// [`Self::samples`] as the last pass read it.
    fn seen(&self) -> &AtomicU64;

    fn changed(&self) -> bool {
        self.samples() != self.seen().load(Ordering::Relaxed)
    }
}

/// When each caller was last seen in use.
#[derive(Default)]
pub(crate) struct Callers([HashMap<Box<str>, Instant>; CALLER_LABELS.len()]);

impl Callers {
    /// Take a sample since the last pass as a use by every caller the series
    /// names: a key in use is its user and its team in use.
    pub(crate) fn observe(&mut self, series: &impl Removable, now: Instant) {
        let samples = series.samples();
        if series.seen().swap(samples, Ordering::Relaxed) == samples {
            return;
        }
        for (place, value) in callers(series.key()) {
            match self.0[place].get_mut(value) {
                Some(used) => *used = now,
                None => {
                    self.0[place].insert(value.into(), now);
                }
            }
        }
    }

    /// Whether the series belongs to a caller not in use for `idle`. One
    /// that names nobody never does.
    pub(crate) fn has_left(&self, series: &impl Removable, idle: Duration, now: Instant) -> bool {
        callers(series.key())
            .min_by_key(|(place, _)| *place)
            .is_some_and(|(place, value)| {
                self.0[place]
                    .get(value)
                    .is_none_or(|used| now.saturating_duration_since(*used) >= idle)
            })
    }

    /// Forget the callers whose series a pass has just removed.
    pub(crate) fn forget(&mut self, idle: Duration, now: Instant) {
        for callers in &mut self.0 {
            callers.retain(|_, used| now.saturating_duration_since(*used) < idle);
        }
    }
}

/// A series in a set, found by its key without a second copy of the key.
struct ByKey<S>(Arc<S>);

impl<S: Removable> Borrow<Key> for ByKey<S> {
    fn borrow(&self) -> &Key {
        self.0.key()
    }
}

impl<S: Removable> Hash for ByKey<S> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.key().hash(state);
    }
}

impl<S: Removable> PartialEq for ByKey<S> {
    fn eq(&self, other: &Self) -> bool {
        self.0.key() == other.0.key()
    }
}

impl<S: Removable> Eq for ByKey<S> {}

/// The series that have left the registry and may still be recorded into.
///
/// The registry asks for a series here while it holds the lock of a shard,
/// so nothing may enter the registry with this lock held.
pub(crate) struct Parked<S>(Mutex<HashSet<ByKey<S>, foldhash::fast::RandomState>>);

impl<S> Default for Parked<S> {
    fn default() -> Self {
        Self(Mutex::default())
    }
}

impl<S: Removable> Parked<S> {
    /// To be called before the series leaves the registry, so that it can be
    /// found in one of the two at any moment.
    pub(crate) fn park(&self, series: Arc<S>) {
        self.0.lock().expect("parked series").insert(ByKey(series));
    }

    /// The series of `key`, for the registry to hold again. Asking for it is
    /// a use, whether a sample has followed yet or not.
    pub(crate) fn take_back(&self, key: &Key) -> Option<Arc<S>> {
        let series = self.0.lock().expect("parked series").take(key)?.0;
        series.seen().store(NEVER_SEEN, Ordering::Relaxed);
        Some(series)
    }

    /// Whether the caller, who holds the one reference besides this set's,
    /// is done with `series`: the registry has it back, or nothing refers to
    /// it any more and it is not parked from here on.
    fn settled(&self, series: &Arc<S>) -> bool {
        let mut parked = self.0.lock().expect("parked series");
        if !parked
            .get(series.key())
            .is_some_and(|held| Arc::ptr_eq(&held.0, series))
        {
            return true;
        }
        if Arc::strong_count(series) > 2 {
            return false;
        }
        // Pairs with the release of the last handle, whose samples are then
        // all visible. No new one can appear: they come from the registry,
        // which has to go through the lock held here.
        fence(Ordering::Acquire);
        if series.changed() {
            return false;
        }
        parked.remove(series.key());
        if parked.is_empty() {
            parked.shrink_to_fit();
        }
        true
    }
}

/// Go through the removed series: put back those with a sample since, and
/// free those nothing refers to. `restore` registers a key again.
pub(crate) fn settle<S: Removable>(
    removed: &mut Vec<Arc<S>>,
    parked: &Parked<S>,
    restore: impl Fn(&Key),
) {
    removed.retain(|series| {
        if series.changed() {
            restore(series.key());
            return false;
        }
        !parked.settled(series)
    });
    if removed.is_empty() {
        removed.shrink_to_fit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{
        mark_worker_thread, BudgetGauges, BudgetLabels, HistogramBuckets, LlmUsage, Metrics,
        RequestLabels, RequestOutcome, UsageLabels,
    };

    const IDLE: Duration = Duration::from_secs(3600);

    fn metrics(idle: Option<Duration>) -> Metrics {
        Metrics::new_with_series_idle(
            "env",
            &HistogramBuckets::default(),
            &Default::default(),
            idle,
        )
        .unwrap()
    }

    fn request(metrics: &Metrics, api_key_id: &str) {
        metrics.record_proxy_and_llm_request(
            RequestLabels {
                api_key_id,
                team_id: "team",
                ..RequestLabels::default()
            },
            Duration::from_millis(5),
        );
        metrics.record_llm_usage(
            UsageLabels {
                api_key_id,
                team_id: "team",
                ..UsageLabels::default()
            },
            LlmUsage {
                input_tokens: 3,
                output_tokens: 4,
                total_tokens: 7,
                ..LlmUsage::default()
            },
        );
    }

    fn requests_of(metrics: &Metrics, api_key_id: &str) -> Option<u64> {
        let rendered = metrics.render();
        let mut series = rendered.lines().filter(|line| {
            line.starts_with("aisix_llm_requests_total{")
                && line.contains(&format!("api_key_id=\"{api_key_id}\""))
        });
        let value = series.next()?.rsplit_once(' ')?.1.parse().ok()?;
        assert_eq!(series.next(), None);
        Some(value)
    }

    /// One turn of the server's upkeep.
    fn upkeep(metrics: &Metrics, now: Instant) {
        metrics.run_upkeep();
        metrics.remove_idle_series_at(now);
    }

    #[test]
    fn nothing_is_removed_by_default() {
        let metrics = metrics(None);
        let start = Instant::now();
        request(&metrics, "a");
        let before = metrics.render();
        for hours in [0, 1, 100, 10_000] {
            upkeep(&metrics, start + IDLE * hours);
        }
        assert_eq!(metrics.render(), before);
    }

    #[test]
    fn only_the_series_of_idle_keys_are_removed() {
        let metrics = metrics(Some(IDLE));
        let start = Instant::now();
        metrics.record_request("openai", "m", 200, RequestOutcome::Success, IDLE);
        request(&metrics, "idle");
        request(&metrics, "busy");
        upkeep(&metrics, start);
        // An idle time of an hour is looked at every 10 minutes.
        upkeep(&metrics, start + IDLE / 2);
        request(&metrics, "busy");
        upkeep(&metrics, start + IDLE * 5 / 6);
        assert_eq!(requests_of(&metrics, "idle"), Some(1));
        upkeep(&metrics, start + IDLE);
        assert_eq!(requests_of(&metrics, "idle"), None);
        assert!(!metrics.render().contains("\"idle\""));
        assert_eq!(requests_of(&metrics, "busy"), Some(2));
        assert!(metrics.render().contains("\naisix_requests_total{"));

        // Once it is freed, the key counts from 0 again.
        upkeep(&metrics, start + IDLE);
        request(&metrics, "idle");
        assert_eq!(requests_of(&metrics, "idle"), Some(1));
    }

    /// The workers keep the handles of the series they write. Both the one
    /// that goes on serving and the one without a request have to let go.
    #[test]
    fn workers_let_go_of_removed_series_with_and_without_a_request() {
        let metrics = metrics(Some(IDLE));
        let start = Instant::now();
        let (stop, stopped) = tokio::sync::watch::channel(false);
        let workers: Vec<_> = (0..2)
            .map(|worker| {
                let (metrics, mut stopped) = (metrics.clone(), stopped.clone());
                let (ready, is_ready) = std::sync::mpsc::channel();
                let thread = std::thread::spawn(move || {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .build()
                        .unwrap();
                    crate::memory::register_runtime(
                        format!("idle-series-test-{worker}"),
                        runtime.handle().clone(),
                    );
                    mark_worker_thread();
                    runtime.block_on(async {
                        request(&metrics, "a");
                        request(&metrics, "a");
                        ready.send(tokio::runtime::Handle::current()).unwrap();
                        stopped.wait_for(|stop| *stop).await.unwrap();
                    });
                });
                (thread, is_ready.recv().unwrap())
            })
            .collect();
        assert_eq!(requests_of(&metrics, "a"), Some(4));
        upkeep(&metrics, start);
        upkeep(&metrics, start + IDLE);
        assert_eq!(requests_of(&metrics, "a"), None);

        // Freed without a request on either of them.
        let deadline = Instant::now() + Duration::from_secs(10);
        while metrics.removed_series_held() > 0 {
            assert!(
                Instant::now() < deadline,
                "a worker holds on to its handles"
            );
            std::thread::sleep(Duration::from_millis(5));
            upkeep(&metrics, start + IDLE);
        }

        // And each of them registers again, on the same series.
        for (_, runtime) in &workers {
            let (metrics, (done, is_done)) = (metrics.clone(), std::sync::mpsc::channel());
            runtime.spawn(async move {
                request(&metrics, "a");
                done.send(()).unwrap();
            });
            is_done.recv().unwrap();
        }
        assert_eq!(requests_of(&metrics, "a"), Some(2));
        stop.send(true).unwrap();
        for (thread, _) in workers {
            thread.join().unwrap();
        }
    }

    #[test]
    fn a_retired_gauge_goes_after_the_idle_time_and_stays_gone() {
        let metrics = metrics(Some(IDLE));
        let start = Instant::now();
        for api_key_id in ["deleted", "kept"] {
            metrics.set_budget_gauges(
                BudgetLabels {
                    api_key_id,
                    api_key_name: "unknown",
                    team_id: "team",
                    team_name: "unknown",
                    user_id: "user",
                    user_name: "alice",
                },
                BudgetGauges {
                    limit: Some(100.0),
                    spent: Some(1.0),
                    remaining: Some(99.0),
                    reset_seconds: None,
                },
            );
        }
        let is_live = |series: crate::metrics::LiveGaugeSeries<'_>| match series {
            crate::metrics::LiveGaugeSeries::Budget { api_key_id, .. } => api_key_id == "kept",
            _ => true,
        };
        let count = |api_key_id: &str| {
            metrics
                .render()
                .lines()
                .filter(|line| line.contains(&format!("api_key_id=\"{api_key_id}\"")))
                .count()
        };
        let series = count("deleted");
        assert!(series > 0);
        metrics.retire_stale_gauges(is_live);
        upkeep(&metrics, start);
        upkeep(&metrics, start + IDLE / 2);
        // Marked as before, and still there.
        assert_eq!(count("deleted"), series);

        for turn in 0..3 {
            metrics.retire_stale_gauges(is_live);
            upkeep(&metrics, start + IDLE * (2 + turn));
            assert_eq!(count("deleted"), 0);
        }
        // Idle for as long, but it still describes the configuration.
        assert_eq!(count("kept"), series);
    }
}
