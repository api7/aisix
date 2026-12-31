//! Removal of the series of callers that have gone quiet
//! (`observability.metrics.expire_after_idle_secs`). Off by default.
//!
//! A series is judged by the caller it names, never by itself: a caller in
//! use keeps every series it has, however long one of them went without a
//! sample. An error counter that left for being rare would come back at 1,
//! and `increase()` does not see a counter begin.
//!
//! No sample is lost to a removal. A worker can hold the handle of a series
//! that has just left the registry and still record into it, so the removed
//! series are parked first and freed once nothing refers to them.
//!
//! What becomes of them is decided once for all series of a caller
//! ([`Parked::settle`]). If the caller is back in use by then, all of them
//! return with the values they had. Otherwise all of them are freed at once,
//! and the caller counts from 0 on every one. Decided one by one, a caller
//! that returns in between would go on from the old value on some and start
//! again on others, and its requests and their durations would no longer add
//! up.
//!
//! A caller is back when one of its removed series is registered again or
//! gets a sample, and also when a series it never had is registered
//! ([`Parked::take_counter`]): the first request may be for another model.

use std::{
    borrow::Borrow,
    collections::{HashMap, HashSet},
    hash::{Hash, Hasher},
    sync::{
        atomic::{fence, AtomicU64, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::{Duration, Instant},
};

use metrics::Key;

use crate::prometheus::{DistributionSeries, Scalar};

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

/// A caller: the place in [`CALLER_LABELS`] and the value of the label.
pub(crate) type Caller<'a> = (usize, &'a str);

/// The callers a series names. `unknown` and an empty value name nobody.
fn callers(key: &Key) -> impl Iterator<Item = Caller<'_>> {
    key.labels().filter_map(|label| {
        let place = CALLER_LABELS.iter().position(|name| *name == label.key())?;
        (!matches!(label.value(), "" | "unknown")).then_some((place, label.value()))
    })
}

/// Something about each caller.
pub(crate) struct ByCaller<T>([HashMap<Box<str>, T>; CALLER_LABELS.len()]);

impl<T> Default for ByCaller<T> {
    fn default() -> Self {
        Self(std::array::from_fn(|_| HashMap::new()))
    }
}

impl<T> ByCaller<T> {
    pub(crate) fn is_empty(&self) -> bool {
        self.0.iter().all(HashMap::is_empty)
    }

    fn insert(&mut self, (place, value): Caller<'_>, item: T) {
        self.0[place].insert(value.into(), item);
    }

    pub(crate) fn contains(&self, (place, value): Caller<'_>) -> bool {
        self.0[place].contains_key(value)
    }

    fn get_mut(&mut self, (place, value): Caller<'_>) -> Option<&mut T> {
        self.0[place].get_mut(value)
    }

    fn remove(&mut self, (place, value): Caller<'_>) -> Option<T> {
        self.0[place].remove(value)
    }

    pub(crate) fn retain(&mut self, mut keep: impl FnMut(Caller<'_>, &mut T) -> bool) {
        for (place, items) in self.0.iter_mut().enumerate() {
            items.retain(|value, item| keep((place, value), item));
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (Caller<'_>, &T)> {
        self.0.iter().enumerate().flat_map(|(place, items)| {
            items
                .iter()
                .map(move |(value, item)| ((place, &**value), item))
        })
    }

    pub(crate) fn extend(&mut self, other: Self) {
        for (items, more) in self.0.iter_mut().zip(other.0) {
            items.extend(more);
        }
    }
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
pub(crate) type LastUse = ByCaller<Instant>;

impl LastUse {
    /// Take a sample since the last pass as a use by every caller the series
    /// names: a key in use is its user and its team in use.
    pub(crate) fn observe(&mut self, series: &impl Removable, now: Instant) {
        let samples = series.samples();
        if series.seen().swap(samples, Ordering::Relaxed) == samples {
            return;
        }
        for caller in callers(series.key()) {
            match self.get_mut(caller) {
                Some(used) => *used = now,
                None => self.insert(caller, now),
            }
        }
    }

    /// Take out the callers not in use for `idle`, each with room for its
    /// series.
    pub(crate) fn leaving(&mut self, idle: Duration, now: Instant) -> ByCaller<CallerSeries> {
        ByCaller(self.0.each_mut().map(|callers| {
            callers
                .extract_if(|_, used| now.saturating_duration_since(*used) >= idle)
                .map(|(value, _)| (value, CallerSeries::default()))
                .collect()
        }))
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

type Set<S> = HashSet<ByKey<S>, foldhash::fast::RandomState>;

/// Every removed series of one caller.
#[derive(Default)]
pub(crate) struct CallerSeries {
    pub(crate) counters: Vec<Arc<Scalar>>,
    pub(crate) distributions: Vec<Arc<DistributionSeries>>,
}

impl ByCaller<CallerSeries> {
    /// The series of the caller that `series` belongs to: of those it names,
    /// the narrowest. A series that names nobody belongs to nobody.
    pub(crate) fn of(&mut self, series: &impl Removable) -> Option<&mut CallerSeries> {
        self.get_mut(callers(series.key()).min_by_key(|(place, _)| *place)?)
    }
}

impl CallerSeries {
    pub(crate) fn len(&self) -> usize {
        self.counters.len() + self.distributions.len()
    }

    /// Whether one of them got a sample since the last pass.
    fn changed(&self) -> bool {
        self.counters.iter().any(|series| series.changed())
            || self.distributions.iter().any(|series| series.changed())
    }
}

/// What [`Parked::settle`] decided about the series of a caller.
pub(crate) enum Settled {
    /// The caller is back, and the registry has to hold all of them again.
    InUse,
    /// Somebody still has a handle of one of them. Ask again later.
    Held,
    /// They are not parked any more, and go with their last reference.
    Free,
}

/// The series that have left the registry and may still be recorded into.
///
/// The registry asks here before it makes a series, while it holds the lock
/// of a shard, so nothing may enter the registry with this lock held.
#[derive(Default)]
pub(crate) struct Parked(Mutex<ParkedSeries>);

#[derive(Default)]
struct ParkedSeries {
    counters: Set<Scalar>,
    distributions: Set<DistributionSeries>,
    /// The callers whose series are leaving or parked, and whether the
    /// registry has asked for a series of theirs since.
    back: ByCaller<bool>,
}

impl Parked {
    /// From here on, notice when one of these callers is back. To be called
    /// before their series are looked up in the registry: one made earlier is
    /// found there, one made later is noticed.
    pub(crate) fn watch(&self, leaving: &ByCaller<CallerSeries>) {
        let mut parked = self.lock();
        for (back, leaving) in parked.back.0.iter_mut().zip(&leaving.0) {
            back.reserve(leaving.len());
        }
        drop(parked);
        for (caller, _) in leaving.iter() {
            self.lock().back.insert(caller, false);
        }
    }

    /// Make room for what [`Self::park`] is about to add. A set that grows
    /// on the way hashes all it has again under the lock, which a request
    /// that registers a series waits for: 0.2 s with 400,000 of them. Here
    /// it has nothing to hash again but the series still held since the last
    /// pass.
    pub(crate) fn make_room(&self, leaving: &ByCaller<CallerSeries>) {
        let (mut counters, mut distributions) = (0, 0);
        for (_, series) in leaving.iter() {
            counters += series.counters.len();
            distributions += series.distributions.len();
        }
        let mut parked = self.lock();
        parked.counters.reserve(counters);
        parked.distributions.reserve(distributions);
    }

    /// Park the series of a caller, unless it is back or has none. To be
    /// called before they leave the registry, so that each can be found in
    /// one of the two at any moment.
    pub(crate) fn park(&self, caller: Caller<'_>, series: &CallerSeries) -> bool {
        let mut parked = self.lock();
        if series.len() == 0 || parked.back.get_mut(caller) == Some(&mut true) || series.changed() {
            parked.back.remove(caller);
            return false;
        }
        debug_assert!(parked.has_room_for(series));
        parked
            .counters
            .extend(series.counters.iter().cloned().map(ByKey));
        parked
            .distributions
            .extend(series.distributions.iter().cloned().map(ByKey));
        true
    }

    /// The parked counter of `key`, for the registry to hold again. If there
    /// is none, the registry makes a new one. Either is a use by the callers
    /// it names, whether a sample has followed yet or not.
    pub(crate) fn take_counter(&self, key: &Key) -> Option<Arc<Scalar>> {
        let mut parked = self.lock();
        parked.note_use(key);
        take(&mut parked.counters, key)
    }

    /// Like [`Self::take_counter`].
    pub(crate) fn take_distribution(&self, key: &Key) -> Option<Arc<DistributionSeries>> {
        let mut parked = self.lock();
        parked.note_use(key);
        take(&mut parked.distributions, key)
    }

    /// Decide about all series of a caller at once. `series` has to be the
    /// one reference to them besides those of this set and of the handles.
    pub(crate) fn settle(&self, caller: Caller<'_>, series: &CallerSeries) -> Settled {
        // Held to the end: with it no handle can appear, because it would
        // come from the registry, which has to ask here first.
        let mut parked = self.lock();
        let held = series.counters.iter().any(|s| Arc::strong_count(s) > 2)
            || series
                .distributions
                .iter()
                .any(|s| Arc::strong_count(s) > 2);
        // Pairs with the release of the last handle, whose samples are then
        // all visible.
        fence(Ordering::Acquire);
        if parked.back.get_mut(caller) == Some(&mut true) || series.changed() {
            parked.back.remove(caller);
            return Settled::InUse;
        }
        if held {
            return Settled::Held;
        }
        parked.back.remove(caller);
        for counter in &series.counters {
            parked.counters.remove(counter.key());
        }
        for distribution in &series.distributions {
            parked.distributions.remove(distribution.key());
        }
        Settled::Free
    }

    /// Give the memory back. To be called when no series is parked.
    pub(crate) fn release(&self) {
        let empty = std::mem::take(&mut *self.lock());
        drop(empty);
    }

    fn lock(&self) -> MutexGuard<'_, ParkedSeries> {
        self.0.lock().expect("parked series")
    }
}

impl ParkedSeries {
    fn has_room_for(&self, series: &CallerSeries) -> bool {
        self.counters.capacity() - self.counters.len() >= series.counters.len()
            && self.distributions.capacity() - self.distributions.len()
                >= series.distributions.len()
    }

    fn note_use(&mut self, key: &Key) {
        if self.back.is_empty() {
            return;
        }
        for caller in callers(key) {
            if let Some(back) = self.back.get_mut(caller) {
                *back = true;
            }
        }
    }
}

fn take<S: Removable>(parked: &mut Set<S>, key: &Key) -> Option<Arc<S>> {
    let series = parked.take(key)?.0;
    // For the next pass to count the idle time of its caller again, also
    // when no sample follows.
    series.seen().store(NEVER_SEEN, Ordering::Relaxed);
    Some(series)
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
        Metrics::new_with_expire_after_idle(
            "env",
            &HistogramBuckets::default(),
            &Default::default(),
            idle,
        )
        .unwrap()
    }

    fn request(metrics: &Metrics, api_key_id: &str) {
        request_for(metrics, api_key_id, "model");
    }

    fn request_for(metrics: &Metrics, api_key_id: &str, model: &str) {
        metrics.record_proxy_and_llm_request(
            RequestLabels {
                model,
                api_key_id,
                team_id: "team",
                ..RequestLabels::default()
            },
            Duration::from_millis(5),
        );
        metrics.record_llm_usage(
            UsageLabels {
                model,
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
        values(metrics, "aisix_llm_requests_total", "model")
            .get(api_key_id)
            .copied()
    }

    /// The value of a metric for each key.
    fn values(metrics: &Metrics, name: &str, model: &str) -> HashMap<String, u64> {
        let (name, model) = (format!("{name}{{"), format!(",model=\"{model}\""));
        let mut values = HashMap::new();
        for line in metrics.render().lines() {
            if !line.starts_with(&name) || !line.contains(&model) {
                continue;
            }
            let (_, key) = line.split_once("api_key_id=\"").unwrap();
            let key = key.split_once('"').unwrap().0.to_owned();
            let value = line.rsplit_once(' ').unwrap().1.parse().unwrap();
            assert_eq!(values.insert(key, value), None, "{line}");
        }
        values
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

    /// Requests that come while the removed series are being freed. Whether a
    /// key goes on from its old values or from 0, its metrics have to agree.
    #[test]
    fn requests_and_durations_agree_for_keys_that_return_during_the_removal() {
        const KEYS: usize = 512;
        const BEFORE: u64 = 5;
        let keys: Vec<_> = (0..KEYS).map(|key| format!("key-{key}")).collect();
        for _ in 0..5 {
            let metrics = metrics(Some(IDLE));
            let start = Instant::now();
            for _ in 0..BEFORE {
                keys.iter().for_each(|key| request(&metrics, key));
            }
            upkeep(&metrics, start);
            upkeep(&metrics, start + IDLE);
            assert_eq!(requests_of(&metrics, &keys[0]), None);

            let both_ready = std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    both_ready.wait();
                    upkeep(&metrics, start + IDLE);
                });
                both_ready.wait();
                keys.iter().for_each(|key| request(&metrics, key));
            });
            upkeep(&metrics, start + IDLE);

            let requests = values(&metrics, "aisix_llm_requests_total", "model");
            assert_eq!(requests.len(), KEYS);
            assert!(requests.values().all(|n| [1, BEFORE + 1].contains(n)));
            let durations = values(
                &metrics,
                "aisix_llm_request_duration_seconds_count",
                "model",
            );
            assert_eq!(durations.len(), KEYS);
            let differ: Vec<_> = keys
                .iter()
                .map(|key| (key, requests[key], durations[key]))
                .filter(|(_, requests, durations)| requests != durations)
                .collect();
            assert!(differ.is_empty(), "{differ:?}");
        }
    }

    /// The first request of a key that is back can be for a model it never
    /// used, and so register nothing that it had.
    #[test]
    fn a_key_back_on_another_model_goes_on_from_its_counts() {
        let metrics = metrics(Some(IDLE));
        let start = Instant::now();
        for _ in 0..5 {
            request_for(&metrics, "back", "a");
            request_for(&metrics, "gone", "a");
        }
        upkeep(&metrics, start);
        upkeep(&metrics, start + IDLE);
        assert_eq!(requests_of(&metrics, "back"), None);
        let parked = metrics.removed_series_held();

        request_for(&metrics, "back", "b");
        // A minute of upkeep. That the key was back is known at the first.
        for turn in 0..12 {
            upkeep(&metrics, start + IDLE + Duration::from_secs(5) * turn);
        }
        assert!(parked > 0);
        assert_eq!(metrics.removed_series_held(), 0);
        for key in ["back", "gone"] {
            request_for(&metrics, key, "a");
        }
        for (name, model, back, gone) in [
            ("aisix_llm_requests_total", "a", 6, Some(1)),
            ("aisix_llm_request_duration_seconds_count", "a", 6, Some(1)),
            ("aisix_llm_input_tokens_total", "a", 18, Some(3)),
            ("aisix_llm_output_tokens_total", "a", 24, Some(4)),
            ("aisix_llm_requests_total", "b", 1, None),
        ] {
            let values = values(&metrics, name, model);
            assert_eq!(values.get("back"), Some(&back), "{name}");
            assert_eq!(values.get("gone").copied(), gone, "{name}");
        }
    }

    /// The same while the series are leaving. The keys are back before any
    /// of them is freed, so each has to go on from its counts.
    #[test]
    fn keys_back_on_another_model_during_the_pass_go_on_from_their_counts() {
        let keys: Vec<_> = (0..512).map(|key| format!("key-{key}")).collect();
        for _ in 0..5 {
            let metrics = metrics(Some(IDLE));
            let start = Instant::now();
            for _ in 0..5 {
                keys.iter().for_each(|key| request_for(&metrics, key, "a"));
            }
            upkeep(&metrics, start);

            let both_ready = std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    both_ready.wait();
                    upkeep(&metrics, start + IDLE);
                });
                both_ready.wait();
                keys.iter().for_each(|key| request_for(&metrics, key, "b"));
            });
            upkeep(&metrics, start + IDLE);
            assert_eq!(metrics.removed_series_held(), 0);

            keys.iter().for_each(|key| request_for(&metrics, key, "a"));
            let requests = values(&metrics, "aisix_llm_requests_total", "a");
            assert_eq!(requests.len(), keys.len());
            let lost: Vec<_> = requests.iter().filter(|(_, n)| **n != 6).collect();
            assert!(lost.is_empty(), "{lost:?}");
        }
    }

    /// The workers keep the handles of the series they write. Both the one
    /// that goes on serving and the one without a request have to let go.
    #[test]
    fn workers_let_go_of_removed_series_without_a_request() {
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
