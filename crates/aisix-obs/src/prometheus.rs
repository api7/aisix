//! Per-series storage keeps scrape work off the recording path. Labels are
//! escaped once on the first scrape; histogram samples use a concurrent queue,
//! then the exporter's histogram or the rolling summary below.

use std::{
    collections::HashMap,
    fmt::Write,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::Duration,
};

use crossbeam_queue::SegQueue;
use metrics::{
    atomics::AtomicU64, Counter, CounterFn, Gauge, GaugeFn, Histogram, HistogramFn, Key, KeyName,
    Metadata, Recorder as MetricsRecorder, SharedString, Unit,
};
use metrics_exporter_prometheus::{
    formatting::{sanitize_label_key, sanitize_metric_name, write_help_line, write_type_line},
    DistributionBuilder,
};
use metrics_util::{registry::Registry, storage::Summary, Quantile};
use quanta::Instant;

struct Labels {
    name: String,
    key: Key,
    text: OnceLock<String>,
}

impl Labels {
    fn new(key: &Key) -> Self {
        Self {
            name: sanitize_metric_name(key.name()),
            key: key.clone(),
            text: OnceLock::new(),
        }
    }

    fn write(
        &self,
        output: &mut String,
        suffix: Option<&str>,
        extra: Option<(&str, &str)>,
        value: impl std::fmt::Display,
    ) {
        output.push_str(&self.name);
        if let Some(suffix) = suffix {
            output.push('_');
            output.push_str(suffix);
        }
        let labels = self.text.get_or_init(|| {
            let mut text = String::new();
            for (index, label) in self.key.labels().enumerate() {
                if index != 0 {
                    text.push(',');
                }
                write!(text, "{}=\"", sanitize_label_key(label.key()))
                    .expect("writing to a String");
                // Values are raw, never pre-escaped. Treating a pair of
                // backslashes as an existing escape aliases distinct series.
                for ch in label.value().chars() {
                    match ch {
                        '\\' => text.push_str("\\\\"),
                        '"' => text.push_str("\\\""),
                        '\n' => text.push_str("\\n"),
                        ch => text.push(ch),
                    }
                }
                text.push('"');
            }
            text
        });
        if !labels.is_empty() || extra.is_some() {
            output.push('{');
            output.push_str(labels);
            if let Some((name, value)) = extra {
                if !labels.is_empty() {
                    output.push(',');
                }
                output.push_str(name);
                output.push_str("=\"");
                output.push_str(value);
                output.push('"');
            }
            output.push('}');
        }
        writeln!(output, " {value}").expect("writing to a String");
    }
}

struct Scalar {
    labels: Labels,
    value: AtomicU64,
}

impl Scalar {
    fn new(key: &Key) -> Self {
        Self {
            labels: Labels::new(key),
            value: AtomicU64::new(0),
        }
    }
}

impl CounterFn for Scalar {
    fn increment(&self, value: u64) {
        CounterFn::increment(&self.value, value);
    }
    fn absolute(&self, value: u64) {
        self.value.absolute(value);
    }
}

impl GaugeFn for Scalar {
    fn increment(&self, value: f64) {
        GaugeFn::increment(&self.value, value);
    }
    fn decrement(&self, value: f64) {
        self.value.decrement(value);
    }
    fn set(&self, value: f64) {
        self.value.set(value);
    }
}

/// Relative error of a summary's quantiles. A sketch has one counter for every
/// range of values that a single estimate can stand for at this error, from
/// its fastest sample to its slowest, so accuracy is paid for in memory:
/// samples a hundredfold apart take 2 KiB at 1%, and about a hundred times
/// that at the 0.01% the exporter's own summary is fixed to.
const SUMMARY_ERROR: f64 = 0.01;
/// Most counters one sketch may have. At [`SUMMARY_ERROR`] they cover 17
/// orders of magnitude, so latencies never reach the limit.
const SUMMARY_MAX_COUNTERS: u32 = 2048;
/// Samples closer to zero than this count as zero.
const SUMMARY_MIN_VALUE: f64 = 1.0e-9;
/// How long one window takes samples.
const SUMMARY_WINDOW: Duration = Duration::from_secs(20);
/// How many windows the quantiles cover.
const SUMMARY_WINDOWS: u32 = 3;

fn empty_sketch() -> Summary {
    Summary::new(SUMMARY_ERROR, SUMMARY_MAX_COUNTERS, SUMMARY_MIN_VALUE)
}

/// Whether a window that began at `begin` still counts at `at`.
fn covered(begin: Instant, at: Instant) -> bool {
    at.duration_since(begin) < SUMMARY_WINDOW * SUMMARY_WINDOWS
}

/// Quantiles over the last [`SUMMARY_WINDOWS`] windows, and the sum and count
/// of every sample since the series began.
///
/// Windows begin and expire when those of the exporter's `RollingSummary`
/// do. That type is not used because its accuracy cannot be set, and because
/// it holds expired windows until the series' next sample. The default labels
/// name the API key, so most series belong to a key that is idle or deleted,
/// and would hold theirs for good.
#[derive(Default)]
struct RollingSummary {
    /// A whole number of windows apart.
    windows: Vec<Window>,
    /// When the newest window began. Kept once that window is dropped: a
    /// sample can be stamped before that and queued after it, and its window
    /// still has to begin where it would have.
    newest: Option<Instant>,
    sum: f64,
    count: u64,
}

struct Window {
    begin: Instant,
    samples: Summary,
}

impl RollingSummary {
    fn add(&mut self, value: f64, at: Instant) {
        self.sum += value;
        self.count += 1;
        if let Some(window) = self
            .windows
            .iter_mut()
            .find(|window| at >= window.begin && at < window.begin + SUMMARY_WINDOW)
        {
            window.samples.add(value);
            return;
        }
        let begin = match self.newest {
            // Too late for the window it belonged to; it still counts above.
            Some(newest) if at < newest => return,
            Some(newest) if covered(newest, at) => {
                let mut begin = newest;
                while at >= begin + SUMMARY_WINDOW {
                    begin += SUMMARY_WINDOW;
                }
                begin
            }
            _ => at,
        };
        self.newest = Some(begin);
        let mut samples = empty_sketch();
        samples.add(value);
        self.windows.push(Window { begin, samples });
    }

    /// Drop the windows that are over by `now`, and their memory.
    fn expire(&mut self, now: Instant) {
        self.windows.retain(|window| covered(window.begin, now));
        if self.windows.is_empty() {
            self.windows = Vec::new();
        }
    }

    /// The samples of every window held, in one sketch.
    fn merged(&self) -> Summary {
        let mut merged = empty_sketch();
        for window in &self.windows {
            merged
                .merge(&window.samples)
                .expect("sketches share one configuration");
        }
        merged
    }
}

/// What a series' samples accumulate into.
enum Distribution {
    Histogram(metrics_util::storage::Histogram),
    Summary(RollingSummary, Arc<Vec<Quantile>>),
}

impl Distribution {
    fn record_samples(&mut self, samples: &[(f64, Instant)]) {
        match self {
            Self::Histogram(histogram) => {
                histogram.record_many(samples.iter().map(|(value, _)| value));
            }
            Self::Summary(summary, _) => {
                for (value, at) in samples {
                    summary.add(*value, *at);
                }
            }
        }
    }
}

struct DistributionSeries {
    labels: Labels,
    kind: &'static str,
    pending: SegQueue<(f64, Instant)>,
    distribution: Mutex<Distribution>,
    /// Whether a summary has windows left to expire, for upkeep to read
    /// without the lock. Written under it; a stale read only leaves the
    /// windows to the next pass.
    holds_windows: AtomicBool,
}

impl HistogramFn for DistributionSeries {
    fn record(&self, value: f64) {
        self.pending.push((value, Instant::now()));
    }
}

impl DistributionSeries {
    /// Move the queued samples into the distribution, and let go of the
    /// windows that have expired.
    fn drain(&self, distribution: &mut Distribution) {
        // Bound this drain to the current backlog so ongoing writers cannot
        // keep a scrape busy indefinitely. New samples stay queued for next time.
        let count = self.pending.len();
        let mut samples = Vec::with_capacity(count.min(64));
        for _ in 0..count {
            let Some(sample) = self.pending.pop() else {
                break;
            };
            samples.push(sample);
            if samples.len() == 64 {
                distribution.record_samples(&samples);
                samples.clear();
            }
        }
        if !samples.is_empty() {
            distribution.record_samples(&samples);
        }
        if let Distribution::Summary(summary, _) = distribution {
            summary.expire(Instant::now());
            self.holds_windows
                .store(!summary.windows.is_empty(), Ordering::Relaxed);
        }
    }

    fn upkeep(&self) {
        // Nearly every series is idle at any moment, and there can be
        // hundreds of thousands: one with nothing queued and nothing left to
        // expire costs these loads and no lock.
        if self.pending.is_empty() && !self.holds_windows.load(Ordering::Relaxed) {
            return;
        }
        let mut distribution = self.distribution.lock().expect("metric distribution");
        self.drain(&mut distribution);
    }

    fn render(&self, output: &mut String) {
        let mut distribution = self.distribution.lock().expect("metric distribution");
        self.drain(&mut distribution);
        let (sum, count) = match &*distribution {
            Distribution::Summary(summary, quantiles) => {
                let samples = summary.merged();
                for quantile in quantiles.iter() {
                    // The minimum and the maximum are exact, the rest are
                    // estimates: kept between the two, or the median of a
                    // single request could read slower than its slowest.
                    let value = samples
                        .quantile(quantile.value())
                        .map_or(f64::NAN, |value| {
                            value.max(samples.min()).min(samples.max())
                        });
                    self.labels.write(
                        output,
                        None,
                        Some(("quantile", &quantile.value().to_string())),
                        value,
                    );
                }
                (summary.sum, summary.count)
            }
            Distribution::Histogram(histogram) => {
                for (bound, count) in histogram.buckets() {
                    self.labels.write(
                        output,
                        Some("bucket"),
                        Some(("le", &bound.to_string())),
                        count,
                    );
                }
                self.labels.write(
                    output,
                    Some("bucket"),
                    Some(("le", "+Inf")),
                    histogram.count(),
                );
                (histogram.sum(), histogram.count())
            }
        };
        self.labels.write(output, Some("sum"), None, sum);
        self.labels.write(output, Some("count"), None, count);
    }
}

/// Exposition text accumulated until it is worth handing to the response.
///
/// A warmed scrape at this deployment's cardinality is hundreds of
/// megabytes, and a body built in one piece is that much memory faulted
/// in, zeroed and given back to the kernel on every scrape. Handing it
/// over in pieces makes a scrape's peak cost this buffer rather than the
/// exposition's size, and the concatenation of the pieces is the same
/// text either way — the boundaries fall between whole series.
struct Chunks<'a> {
    buffer: String,
    emit: &'a mut dyn FnMut(String) -> bool,
    /// Cleared once the response is gone and there is nothing to render
    /// for any more.
    wanted: bool,
}

/// Target size of one handed-over piece. Large enough that the handover
/// is noise next to formatting the series in it, small enough that a
/// scrape's peak is a constant rather than a function of cardinality.
const CHUNK_BYTES: usize = 256 * 1024;

impl Chunks<'_> {
    fn new(emit: &mut dyn FnMut(String) -> bool) -> Chunks<'_> {
        Chunks {
            buffer: String::with_capacity(CHUNK_BYTES),
            emit,
            wanted: true,
        }
    }

    /// Hand over what has accumulated if it has reached a full piece.
    /// Called between series, never inside one.
    fn hand_over_if_full(&mut self) {
        if self.buffer.len() >= CHUNK_BYTES {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        if self.buffer.is_empty() {
            return;
        }
        let piece = std::mem::replace(&mut self.buffer, String::with_capacity(CHUNK_BYTES));
        self.wanted &= (self.emit)(piece);
    }
}

struct Storage {
    distributions: DistributionBuilder,
    // Counter, gauge and histogram membership invalidate independently.
    generation: Arc<[AtomicUsize; 3]>,
}

impl metrics_util::registry::Storage<Key> for Storage {
    type Counter = Arc<Scalar>;
    type Gauge = Arc<Scalar>;
    type Histogram = Arc<DistributionSeries>;

    fn counter(&self, key: &Key) -> Self::Counter {
        self.generation[0].fetch_add(1, Ordering::Release);
        Arc::new(Scalar::new(key))
    }
    fn gauge(&self, key: &Key) -> Self::Gauge {
        self.generation[1].fetch_add(1, Ordering::Release);
        Arc::new(Scalar::new(key))
    }
    fn histogram(&self, key: &Key) -> Self::Histogram {
        let (distribution, kind) = match self.distributions.get_distribution(key.name()) {
            metrics_exporter_prometheus::Distribution::Histogram(histogram) => {
                (Distribution::Histogram(histogram), "histogram")
            }
            // Only the quantiles to expose are taken from the builder.
            metrics_exporter_prometheus::Distribution::Summary(_, quantiles, _) => (
                Distribution::Summary(RollingSummary::default(), quantiles),
                "summary",
            ),
        };
        self.generation[2].fetch_add(1, Ordering::Release);
        Arc::new(DistributionSeries {
            labels: Labels::new(key),
            kind,
            pending: SegQueue::new(),
            distribution: Mutex::new(distribution),
            holds_windows: AtomicBool::new(false),
        })
    }
}

#[derive(Default)]
struct Series {
    counters: Arc<Vec<Arc<Scalar>>>,
    gauges: Arc<Vec<Arc<Scalar>>>,
    distributions: Arc<Vec<Arc<DistributionSeries>>>,
}

/// Counters whose value is not a whole number. `metrics` counters are
/// integers, so these are stored as gauges — set to the running total read
/// from the kernel — and only typed as counters in the exposition, which
/// is what the standard process collector publishes them as.
const FLOAT_COUNTERS: &[&str] = &[crate::metrics::M_PROCESS_CPU_SECONDS_TOTAL];

pub(crate) struct Recorder {
    registry: Registry<Key, Storage>,
    descriptions: Mutex<HashMap<String, SharedString>>,
    generation: Arc<[AtomicUsize; 3]>,
    series: Mutex<Option<([usize; 3], Arc<Series>)>>,
}

impl Recorder {
    pub(crate) fn new(distributions: DistributionBuilder) -> Self {
        let generation = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
        Self {
            registry: Registry::new(Storage {
                distributions,
                generation: generation.clone(),
            }),
            descriptions: Mutex::new(HashMap::new()),
            generation,
            series: Mutex::new(None),
        }
    }

    fn series(&self) -> Arc<Series> {
        let mut cached = self.series.lock().expect("metric series");
        // Read before visiting: a concurrent insertion can be absent from
        // this snapshot, but must invalidate it for the next visit. Storage
        // increments under the registry's insertion lock, which visits read.
        let generation = std::array::from_fn(|i| self.generation[i].load(Ordering::Acquire));
        if let Some((previous, series)) = &*cached {
            if *previous == generation {
                return series.clone();
            }
        }
        let series = Series {
            counters: if let Some((_, existing)) = cached
                .as_ref()
                .filter(|(previous, _)| previous[0] == generation[0])
            {
                existing.counters.clone()
            } else {
                let mut values = Vec::new();
                self.registry
                    .visit_counters(|_, value| values.push(value.clone()));
                values.sort_unstable_by(|a, b| a.labels.name.cmp(&b.labels.name));
                Arc::new(values)
            },
            gauges: if let Some((_, existing)) = cached
                .as_ref()
                .filter(|(previous, _)| previous[1] == generation[1])
            {
                existing.gauges.clone()
            } else {
                let mut values = Vec::new();
                self.registry
                    .visit_gauges(|_, value| values.push(value.clone()));
                values.sort_unstable_by(|a, b| a.labels.name.cmp(&b.labels.name));
                Arc::new(values)
            },
            distributions: if let Some((_, existing)) = cached
                .as_ref()
                .filter(|(previous, _)| previous[2] == generation[2])
            {
                existing.distributions.clone()
            } else {
                let mut values = Vec::new();
                self.registry
                    .visit_histograms(|_, value| values.push(value.clone()));
                values.sort_unstable_by(|a, b| a.labels.name.cmp(&b.labels.name));
                Arc::new(values)
            },
        };
        let series = Arc::new(series);
        *cached = Some((generation, series.clone()));
        series
    }

    /// Registered series — each label set of each family once, however many
    /// exposition lines a distribution renders into.
    pub(crate) fn series_count(&self) -> usize {
        let series = self.series();
        series.counters.len() + series.gauges.len() + series.distributions.len()
    }

    pub(crate) fn run_upkeep(&self) {
        for value in self.series().distributions.iter() {
            value.upkeep();
        }
    }

    /// Render the exposition, handing it over in bounded pieces.
    ///
    /// `emit` receives the pieces in order and returns `false` once the
    /// response is gone, which stops the walk. Whatever it received is
    /// still a correct prefix: a distribution renders by draining its
    /// pending samples into its own accumulator, so a walk that stops
    /// early has recorded them rather than discarded them.
    pub(crate) fn render_chunks(&self, emit: &mut dyn FnMut(String) -> bool) {
        let descriptions = self
            .descriptions
            .lock()
            .expect("metric descriptions")
            .clone();
        let mut chunks = Chunks::new(emit);
        let series = self.series();
        let mut previous = "";
        for value in series.counters.iter() {
            write_header(
                &mut chunks.buffer,
                &descriptions,
                &mut previous,
                &value.labels.name,
                "counter",
            );
            value.labels.write(
                &mut chunks.buffer,
                None,
                None,
                value.value.load(Ordering::Acquire),
            );
            chunks.hand_over_if_full();
            if !chunks.wanted {
                return;
            }
        }
        previous = "";
        for value in series.gauges.iter() {
            write_header(
                &mut chunks.buffer,
                &descriptions,
                &mut previous,
                &value.labels.name,
                if FLOAT_COUNTERS.contains(&value.labels.name.as_str()) {
                    "counter"
                } else {
                    "gauge"
                },
            );
            value.labels.write(
                &mut chunks.buffer,
                None,
                None,
                f64::from_bits(value.value.load(Ordering::Acquire)),
            );
            chunks.hand_over_if_full();
            if !chunks.wanted {
                return;
            }
        }
        previous = "";
        for value in series.distributions.iter() {
            write_header(
                &mut chunks.buffer,
                &descriptions,
                &mut previous,
                &value.labels.name,
                value.kind,
            );
            value.render(&mut chunks.buffer);
            chunks.hand_over_if_full();
            if !chunks.wanted {
                return;
            }
        }
        chunks.hand_over();
    }

    /// The whole exposition as one string — what a caller that is not a
    /// response body wants.
    pub(crate) fn render(&self) -> String {
        let mut output = String::new();
        self.render_chunks(&mut |piece| {
            output.push_str(&piece);
            true
        });
        output
    }

    fn describe(&self, name: KeyName, description: SharedString) {
        self.descriptions
            .lock()
            .expect("metric descriptions")
            .entry(sanitize_metric_name(name.as_str()))
            .or_insert(description);
    }
}

fn write_header<'a>(
    output: &mut String,
    descriptions: &HashMap<String, SharedString>,
    previous: &mut &'a str,
    name: &'a str,
    kind: &str,
) {
    if *previous != name {
        if let Some(description) = descriptions.get(name) {
            write_help_line(output, name, description);
        }
        write_type_line(output, name, kind);
        *previous = name;
    }
}

impl MetricsRecorder for Recorder {
    fn describe_counter(&self, name: KeyName, _: Option<Unit>, description: SharedString) {
        self.describe(name, description);
    }
    fn describe_gauge(&self, name: KeyName, _: Option<Unit>, description: SharedString) {
        self.describe(name, description);
    }
    fn describe_histogram(&self, name: KeyName, _: Option<Unit>, description: SharedString) {
        self.describe(name, description);
    }
    fn register_counter(&self, key: &Key, _: &Metadata<'_>) -> Counter {
        self.registry
            .get_or_create_counter(key, |value| Counter::from_arc(Arc::clone(value)))
    }
    fn register_gauge(&self, key: &Key, _: &Metadata<'_>) -> Gauge {
        self.registry
            .get_or_create_gauge(key, |value| Gauge::from_arc(Arc::clone(value)))
    }
    fn register_histogram(&self, key: &Key, _: &Metadata<'_>) -> Histogram {
        self.registry
            .get_or_create_histogram(key, |value| Histogram::from_arc(Arc::clone(value)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metrics_exporter_prometheus::{Matcher, PrometheusBuilder};

    fn distributions() -> DistributionBuilder {
        DistributionBuilder::new(
            metrics_util::parse_quantiles(&[0.0, 0.5, 0.9, 0.95, 0.99, 0.999, 1.0]),
            None,
            None,
            None,
            Some(HashMap::from([(
                Matcher::Full("latency".to_owned()),
                vec![0.1, 0.5, 1.0],
            )])),
        )
    }

    fn lines(output: &str) -> Vec<&str> {
        let mut lines = output
            .lines()
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>();
        lines.sort_unstable();
        lines
    }

    /// The same lines as the exporter library's own recorder, except that a
    /// quantile between the minimum and the maximum may differ by 1%.
    ///
    /// Those are estimates, and the two sketches are built to a different
    /// accuracy: within 1% of the sample a quantile stands for here, within
    /// 0.01% there. Comparing their text would pin the library's accuracy,
    /// and the memory it costs. The minimum and the maximum are not estimates
    /// and still have to match. An expired window, which the library writes
    /// as 0, is NaN here: 0 is a duration (no test records one).
    fn assert_same_exposition(ours: &str, library: &str) {
        let (ours, library) = (lines(ours), lines(library));
        assert_eq!(ours.len(), library.len(), "{ours:#?}\n{library:#?}");
        for (ours, library) in ours.into_iter().zip(library) {
            if let Some(series) = library
                .strip_suffix(" 0")
                .filter(|series| series.contains("quantile="))
            {
                assert_eq!(ours, format!("{series} NaN"));
                continue;
            }
            let estimated = ["0.5", "0.9", "0.95", "0.99", "0.999"]
                .iter()
                .any(|quantile| library.contains(&format!("quantile=\"{quantile}\"")));
            if !estimated {
                assert_eq!(ours, library);
                continue;
            }
            let ((ours, value), (library, expected)) = (
                ours.rsplit_once(' ').unwrap(),
                library.rsplit_once(' ').unwrap(),
            );
            assert_eq!(ours, library);
            let (value, expected): (f64, f64) = (value.parse().unwrap(), expected.parse().unwrap());
            // 1% here on top of the library's own 0.01%.
            assert!(
                (value - expected).abs() <= expected * 0.0102,
                "{ours}: {value} is not within 1% of {expected}"
            );
        }
    }

    /// A registry big enough that a body built in one piece is what this
    /// deployment cannot afford. What must hold: the pieces concatenate
    /// to the exposition, none of them is bigger than the target
    /// whatever the cardinality, and each ends on a line — so a reader
    /// that stops early has whole series rather than half of one.
    #[test]
    fn a_large_registry_is_handed_over_in_bounded_pieces() {
        let recorder = Recorder::new(distributions());
        let metadata = Metadata::new("test", metrics::Level::INFO, None);
        for i in 0..20_000 {
            recorder
                .register_counter(
                    &Key::from_parts(
                        "requests",
                        vec![
                            metrics::Label::new("model", format!("model-{i:05}")),
                            metrics::Label::new("environment", "a-label-value-of-some-length"),
                        ],
                    ),
                    &metadata,
                )
                .increment(i as u64);
        }

        let mut pieces = Vec::new();
        recorder.render_chunks(&mut |piece| {
            pieces.push(piece);
            true
        });
        assert_eq!(pieces.concat(), recorder.render());
        let whole = pieces.iter().map(String::len).sum::<usize>();
        assert!(
            whole > CHUNK_BYTES * 4,
            "the fixture must be large enough to test the bound ({whole} bytes)",
        );
        assert!(
            pieces.len() > 4,
            "a large registry is handed over in pieces"
        );
        let largest = pieces.iter().map(String::len).max().unwrap_or(0);
        assert!(
            largest < CHUNK_BYTES * 2,
            "a piece must stay bounded whatever the cardinality ({largest} bytes)",
        );
        for piece in &pieces {
            assert!(piece.ends_with('\n'), "pieces break between series");
        }
    }

    /// A reader that goes away stops the walk, and what it got is a
    /// prefix of the exposition rather than a rearrangement of it.
    #[test]
    fn a_reader_that_stops_gets_a_prefix_and_ends_the_walk() {
        let recorder = Recorder::new(distributions());
        let metadata = Metadata::new("test", metrics::Level::INFO, None);
        for i in 0..20_000 {
            recorder
                .register_counter(
                    &Key::from_parts(
                        "requests",
                        vec![metrics::Label::new("model", format!("model-{i:05}"))],
                    ),
                    &metadata,
                )
                .increment(1);
        }
        let whole = recorder.render();
        let mut taken = String::new();
        let mut offered = 0;
        recorder.render_chunks(&mut |piece| {
            offered += 1;
            taken.push_str(&piece);
            false
        });
        assert_eq!(offered, 1, "the walk stops at the first refusal");
        assert!(!taken.is_empty());
        assert!(whole.starts_with(&taken));
    }

    #[test]
    fn series_catalog_is_reused_while_values_and_membership_stay_live() {
        let recorder = Recorder::new(distributions());
        let metadata = Metadata::new("test", metrics::Level::INFO, None);
        assert!(recorder.render().is_empty());
        let counter = recorder.register_counter(&Key::from_name("requests"), &metadata);
        counter.increment(1);
        assert!(recorder.render().contains("requests 1\n"));
        let gauge = recorder.register_gauge(&Key::from_name("active"), &metadata);
        gauge.set(2.0);
        assert!(recorder.render().contains("active 2\n"));
        let histogram = recorder.register_histogram(&Key::from_name("latency"), &metadata);
        histogram.record(0.5);
        assert!(recorder.render().contains("latency_count 1\n"));

        let catalog = recorder.series();
        counter.increment(3);
        gauge.set(4.0);
        histogram.record(1.0);
        recorder.run_upkeep();
        let output = recorder.render();
        assert!(output.contains("requests 4\n"));
        assert!(output.contains("active 4\n"));
        assert!(output.contains("latency_count 2\n"));
        assert!(output.contains("latency_sum 1.5\n"));
        assert!(Arc::ptr_eq(&catalog, &recorder.series()));

        let _ = recorder.register_counter(&Key::from_name("requests"), &metadata);
        assert!(Arc::ptr_eq(&catalog, &recorder.series()));
        recorder
            .register_counter(&Key::from_name("new_requests"), &metadata)
            .increment(7);
        assert!(recorder.render().contains("new_requests 7\n"));
        assert!(!Arc::ptr_eq(&catalog, &recorder.series()));
    }

    #[test]
    fn new_membership_reuses_unrelated_metric_catalogs() {
        let recorder = Recorder::new(distributions());
        let metadata = Metadata::new("test", metrics::Level::INFO, None);
        let counter = recorder.register_counter(&Key::from_name("requests"), &metadata);
        let gauge = recorder.register_gauge(&Key::from_name("active"), &metadata);
        let histogram = recorder.register_histogram(&Key::from_name("latency"), &metadata);
        let mut unexpected = Vec::new();
        for kind in 0..3 {
            let before = recorder.series();
            match kind {
                0 => recorder
                    .register_counter(&Key::from_name("new_requests"), &metadata)
                    .increment(7),
                1 => recorder
                    .register_gauge(&Key::from_name("new_active"), &metadata)
                    .set(8.0),
                _ => recorder
                    .register_histogram(&Key::from_name("new_latency"), &metadata)
                    .record(0.5),
            }
            counter.increment(1);
            gauge.set(2.0);
            histogram.record(0.5);
            recorder.run_upkeep();
            let after = recorder.series();
            let reused = [
                before.counters.as_ptr() == after.counters.as_ptr(),
                before.gauges.as_ptr() == after.gauges.as_ptr(),
                before.distributions.as_ptr() == after.distributions.as_ptr(),
            ];
            if reused != std::array::from_fn(|i| i != kind) {
                unexpected.push((kind, reused));
            }
            let output = recorder.render();
            assert!(output.contains(&format!("requests {}\n", kind + 1)));
            assert!(output.contains("active 2\n"));
            assert!(output.contains(&format!("latency_count {}\n", kind + 1)));
            assert!(output.contains("new_requests 7\n"));
            if kind >= 1 {
                assert!(output.contains("new_active 8\n"));
            }
            if kind == 2 {
                assert!(output.contains("new_latency_count 1\n"));
            }
        }
        assert!(
            unexpected.is_empty(),
            "unrelated catalogs rebuilt: {unexpected:?}"
        );
    }

    #[test]
    fn concurrent_registration_and_scrapes_do_not_lose_new_series() {
        let recorder = Arc::new(Recorder::new(distributions()));
        recorder.render();
        let writers: Vec<_> = (0..4)
            .map(|worker| {
                let recorder = recorder.clone();
                std::thread::spawn(move || {
                    let metadata = Metadata::new("test", metrics::Level::INFO, None);
                    for i in 0..100 {
                        let key = |name| {
                            Key::from_parts(
                                name,
                                vec![metrics::Label::new("id", format!("{worker}-{i}"))],
                            )
                        };
                        recorder
                            .register_counter(&key("dynamic_counter"), &metadata)
                            .increment(1);
                        recorder
                            .register_gauge(&key("dynamic_gauge"), &metadata)
                            .set(2.0);
                        recorder
                            .register_histogram(&key("dynamic_histogram"), &metadata)
                            .record(0.5);
                    }
                })
            })
            .collect();
        while writers.iter().any(|writer| !writer.is_finished()) {
            recorder.run_upkeep();
            recorder.render();
        }
        for writer in writers {
            writer.join().unwrap();
        }
        let output = recorder.render();
        for worker in 0..4 {
            for i in 0..100 {
                let label = format!("{{id=\"{worker}-{i}\"}}");
                assert!(output.contains(&format!("dynamic_counter{label} 1\n")));
                assert!(output.contains(&format!("dynamic_gauge{label} 2\n")));
                assert!(output.contains(&format!("dynamic_histogram_count{label} 1\n")));
                assert!(output.contains(&format!("dynamic_histogram_sum{label} 0.5\n")));
            }
        }
    }

    #[test]
    fn preserves_exposition_and_rolling_summary_windows() {
        let (clock, time) = quanta::Clock::mock();
        time.increment(Duration::from_secs(3600));
        quanta::with_clock(&clock, || {
            let recorder = Recorder::new(distributions());
            let reference = PrometheusBuilder::new()
                .set_buckets_for_metric(Matcher::Full("latency".to_owned()), &[0.1, 0.5, 1.0])
                .unwrap()
                .build_recorder();
            let metadata = Metadata::new("test", metrics::Level::INFO, None);
            let labels = vec![
                metrics::Label::new("model", "a\\b\"c\nd"),
                metrics::Label::new("member", "成员"),
            ];
            let key = |name| Key::from_parts(name, labels.clone());
            for sink in [&recorder as &dyn MetricsRecorder, &reference] {
                sink.describe_histogram(
                    "latency".into(),
                    Some(Unit::Seconds),
                    "seconds\\and\nnewlines".into(),
                );
                sink.register_counter(&key("requests_total"), &metadata)
                    .increment(7);
                sink.register_counter(&key("requests_total"), &metadata)
                    .absolute(10);
                sink.register_counter(&key("requests_total"), &metadata)
                    .absolute(8);
                sink.register_gauge(&key("remaining"), &metadata).set(5.5);
                sink.register_gauge(&key("remaining"), &metadata)
                    .decrement(0.5);
                sink.register_gauge(&key("retired"), &metadata)
                    .set(f64::NAN);
                let _ = sink.register_histogram(&key("latency"), &metadata);
            }
            assert_eq!(
                lines(&recorder.render()),
                lines(&reference.handle().render())
            );
            for delay in [0, 21, 21, 81] {
                time.increment(Duration::from_secs(delay));
                for sink in [&recorder as &dyn MetricsRecorder, &reference] {
                    for value in [0.05, 0.1, 0.5, 1.0, 2.0] {
                        sink.register_histogram(&key("latency"), &metadata)
                            .record(value);
                        sink.register_histogram(&key("duration"), &metadata)
                            .record(value);
                    }
                }
                recorder.run_upkeep();
                reference.handle().run_upkeep();
                assert_same_exposition(&recorder.render(), &reference.handle().render());
            }
            time.increment(Duration::from_secs(81));
            let rendered = recorder.render();
            assert_same_exposition(&rendered, &reference.handle().render());
            assert!(
                rendered.contains("duration_count{model=\"a\\\\b\\\"c\\nd\",member=\"成员\"} 20")
            );
        });
    }

    /// Samples on the edge of a window, after a gap, and stamped well before
    /// they are queued (a thread can be held up in between) count, or stop
    /// counting, in the same second as in the library. Upkeep runs just
    /// before each is queued, and may have let go of the window it belongs to.
    #[test]
    fn windows_match_the_library_at_edges_after_gaps_and_for_late_samples() {
        let (clock, time) = quanta::Clock::mock();
        time.increment(Duration::from_secs(3600));
        quanta::with_clock(&clock, || {
            let metadata = Metadata::new("test", metrics::Level::INFO, None);
            // The second each sample is queued in, and the one it is stamped with.
            for samples in [
                &[(0, 0), (20, 20)][..],
                &[(0, 0), (40, 40)],
                &[(0, 0), (65, 65), (70, 70)],
                &[(0, 0), (25, 25), (25, 19)],
                &[(0, 0), (45, 45), (45, 25)],
                &[(10, 10), (10, 5)],
                &[(0, 0), (61, 59)],
                &[(0, 0), (61, 19)],
                &[(5, 5), (66, 4)],
            ] {
                let recorder = Recorder::new(distributions());
                let reference = PrometheusBuilder::new().build_recorder();
                let mut now = 0;
                for (value, &(queued, stamp)) in (1..).zip(samples) {
                    time.increment(Duration::from_secs(queued - now));
                    now = queued;
                    recorder.run_upkeep();
                    let late = Duration::from_secs(queued - stamp);
                    time.decrement(late);
                    for sink in [&recorder as &dyn MetricsRecorder, &reference] {
                        sink.register_histogram(&Key::from_name("duration"), &metadata)
                            .record(f64::from(value));
                    }
                    time.increment(late);
                }
                for _ in 0..=60 {
                    assert_same_exposition(&recorder.render(), &reference.handle().render());
                    time.increment(Duration::from_secs(1));
                }
            }
        });
    }

    /// One window can hold an answer from the cache and a generation of many
    /// minutes; the slow ones must not cost the fast ones their accuracy.
    #[test]
    fn quantiles_keep_their_accuracy_over_the_whole_range_of_latencies() {
        // 10 µs to 1000 s, evenly spread on a log scale.
        let samples: Vec<f64> = (0..=100)
            .map(|i| 1.0e-5 * 1.0e8f64.powf(f64::from(i) / 100.0))
            .collect();
        let mut summary = RollingSummary::default();
        let now = Instant::now();
        for &sample in &samples {
            summary.add(sample, now);
        }
        let merged = summary.merged();
        for (rank, exact) in samples.iter().enumerate().take(100) {
            let value = merged.quantile((rank as f64 + 0.5) / 100.0).unwrap();
            assert!(
                (value - exact).abs() <= exact * 0.0101,
                "rank {rank}: {value} is not within 1% of {exact}"
            );
        }
    }

    #[test]
    fn every_quantile_of_a_single_sample_is_that_sample() {
        let recorder = Recorder::new(distributions());
        let metadata = Metadata::new("test", metrics::Level::INFO, None);
        // Their estimates are 0.4025 and 0.99.
        for (name, value) in [("estimated_high", 0.4), ("estimated_low", 1.0)] {
            recorder
                .register_histogram(&Key::from_name(name), &metadata)
                .record(value);
            let output = recorder.render();
            for quantile in ["0", "0.5", "0.9", "0.95", "0.99", "0.999", "1"] {
                let line = format!("{name}{{quantile=\"{quantile}\"}} {value}\n");
                assert!(output.contains(&line), "no {line} in {output}");
            }
        }
    }

    /// Upkeep of a series that gets no more samples lets go of each window
    /// when the library stops counting it, and not before.
    #[test]
    fn a_quiet_series_loses_each_window_when_it_expires() {
        let (clock, time) = quanta::Clock::mock();
        time.increment(Duration::from_secs(3600));
        quanta::with_clock(&clock, || {
            let recorder = Recorder::new(distributions());
            let reference = PrometheusBuilder::new().build_recorder();
            let metadata = Metadata::new("test", metrics::Level::INFO, None);
            // At 0, 25 and 50 s. A window starts a whole number of windows
            // after the first, not at its first sample: at 0, 20 and 40 s.
            for (delay, value) in [(0, 1.0), (25, 2.0), (25, 3.0)] {
                time.increment(Duration::from_secs(delay));
                for sink in [&recorder as &dyn MetricsRecorder, &reference] {
                    sink.register_histogram(&Key::from_name("duration"), &metadata)
                        .record(value);
                }
                recorder.run_upkeep();
            }
            // So they expire at 60, 80 and 100 s.
            let mut held = Vec::new();
            for _ in 0..11 {
                time.increment(Duration::from_secs(5));
                recorder.run_upkeep();
                // Counted before the scrape, which expires windows as well.
                let series = recorder.series().distributions[0].clone();
                held.push(match &*series.distribution.lock().unwrap() {
                    Distribution::Summary(summary, _) => summary.windows.len(),
                    Distribution::Histogram(_) => unreachable!("no buckets are configured"),
                });
                assert_same_exposition(&recorder.render(), &reference.handle().render());
            }
            assert_eq!(held, [3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0]);
        });
    }

    /// Upkeep visits every series there is, and nearly all of them are idle.
    #[test]
    fn upkeep_skips_an_idle_series_without_locking_it() {
        let (clock, time) = quanta::Clock::mock();
        time.increment(Duration::from_secs(3600));
        quanta::with_clock(&clock, || {
            let recorder = Recorder::new(distributions());
            let metadata = Metadata::new("test", metrics::Level::INFO, None);
            recorder
                .register_histogram(&Key::from_name("duration"), &metadata)
                .record(1.0);
            recorder.run_upkeep();
            time.increment(SUMMARY_WINDOW * SUMMARY_WINDOWS);
            recorder.run_upkeep();

            // Taking a poisoned lock panics.
            let series = recorder.series().distributions[0].clone();
            std::thread::spawn(move || {
                let _held = series.distribution.lock().unwrap();
                panic!("poison the lock");
            })
            .join()
            .unwrap_err();
            recorder.run_upkeep();
        });
    }

    #[test]
    fn distinct_raw_label_values_remain_distinct_in_every_metric_type() {
        let recorder = Recorder::new(distributions());
        let metadata = Metadata::new("test", metrics::Level::INFO, None);
        let values = [
            (r"model\x", r"model\\x"),
            (r"model\\x", r"model\\\\x"),
            ("line\nnext", r"line\nnext"),
            (r"line\nnext", r"line\\nnext"),
            ("quote\\\"x", r#"quote\\\"x"#),
            ("末尾\\", r"末尾\\"),
        ];
        for (index, (raw, _)) in values.iter().enumerate() {
            let key = |name| Key::from_parts(name, vec![metrics::Label::new("model", *raw)]);
            let count = (index + 1) as u64;
            recorder
                .register_counter(&key("requests_total"), &metadata)
                .increment(count);
            recorder
                .register_gauge(&key("remaining"), &metadata)
                .set(count as f64);
            for name in ["duration", "latency"] {
                let histogram = recorder.register_histogram(&key(name), &metadata);
                for _ in 0..count {
                    histogram.record(0.1);
                }
            }
        }
        let output = recorder.render();
        for family in [
            "requests_total",
            "remaining",
            "duration_count",
            "latency_count",
        ] {
            for (index, (_, escaped)) in values.iter().enumerate() {
                let prefix = format!("{family}{{model=\"{escaped}\"}} ");
                let samples = output
                    .lines()
                    .filter_map(|line| line.strip_prefix(&prefix))
                    .collect::<Vec<_>>();
                assert_eq!(samples, vec![(index + 1).to_string()], "{prefix}");
            }
        }
    }

    #[test]
    fn concurrent_records_upkeep_and_scrapes_preserve_all_samples() {
        let recorder = Arc::new(Recorder::new(distributions()));
        let metadata = Metadata::new("test", metrics::Level::INFO, None);
        let histogram = recorder.register_histogram(&Key::from_name("latency"), &metadata);
        let summary = recorder.register_histogram(&Key::from_name("duration"), &metadata);
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let maintenance = {
            let recorder = Arc::clone(&recorder);
            let done = Arc::clone(&done);
            std::thread::spawn(move || {
                while !done.load(Ordering::Acquire) {
                    recorder.run_upkeep();
                    std::thread::yield_now();
                }
            })
        };
        let writers = (0..4)
            .map(|_| {
                let histogram = histogram.clone();
                let summary = summary.clone();
                std::thread::spawn(move || {
                    for _ in 0..10_000 {
                        histogram.record(0.5);
                        summary.record(0.5);
                    }
                })
            })
            .collect::<Vec<_>>();
        let sample = |output: &str, prefix: &str| -> f64 {
            output
                .lines()
                .find_map(|line| line.strip_prefix(prefix))
                .unwrap()
                .parse()
                .unwrap()
        };
        for _ in 0..10 {
            let output = recorder.render();
            let count = sample(&output, "latency_count ");
            assert_eq!(sample(&output, "latency_bucket{le=\"+Inf\"} "), count);
            assert_eq!(sample(&output, "latency_bucket{le=\"0.5\"} "), count);
            assert_eq!(sample(&output, "latency_sum "), count * 0.5);
            let count = sample(&output, "duration_count ");
            assert_eq!(sample(&output, "duration_sum "), count * 0.5);
        }
        for writer in writers {
            writer.join().unwrap();
        }
        done.store(true, Ordering::Release);
        maintenance.join().unwrap();
        let output = recorder.render();
        assert_eq!(sample(&output, "latency_count "), 40_000.0);
        assert_eq!(sample(&output, "latency_sum "), 20_000.0);
        assert_eq!(sample(&output, "duration_count "), 40_000.0);
        assert_eq!(sample(&output, "duration_sum "), 20_000.0);
    }
}
