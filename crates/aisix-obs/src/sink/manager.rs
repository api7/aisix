//! Per-exporter pipeline manager.
//!
//! Owns one [`SinkPipeline`] per configured exporter. The request hot path
//! resolves an exporter's pipeline with [`ExporterPipelines::get_or_create`]
//! — lazily starting it on first sighting, and rebuilding it when the
//! exporter's config changes — then enqueues into the returned handle.
//! [`ExporterPipelines::retain`], run on every configuration publish, stops
//! pipelines for exporters that left the snapshot.
//!
//! Lazy-on-first-sighting mirrors the previous `OtlpHttpFanOut` permit map:
//! it is immediately consistent with the snapshot (a just-added exporter
//! receives the very next request), avoiding the reconcile-loop race where a
//! newly-added exporter would miss requests until the next poll.
//!
//! Sink-agnostic — the caller supplies a `build` closure mapping an exporter
//! to an [`ObservabilitySink`], so the manager is shared by every
//! pipeline-backed sink family (`otlp`, `http_batch`, …).
//!
//! The first sighting happens on the request path, which is
//! one proxy worker's single-thread runtime, so a
//! pipeline must not inherit its runtime from the caller: it would stay on
//! that worker for life and take batching, encoding and delivery with it.
//! [`ExporterPipelines::set_runtime`] names where pipelines run instead.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::Instant;

use super::pipeline::{SinkStats, DRAIN_RETRY_BUDGET};
use super::{ObservabilitySink, PipelineConfig, SinkHandle, SinkPipeline, SinkStatsSnapshot};
use crate::metrics::Metrics;

/// One running pipeline plus the bookkeeping needed to stop/rebuild it.
struct Running {
    /// The exporter's display name, for logs and health reports.
    name: String,
    /// Hash of the exporter's delivery-relevant config. A change rebuilds the
    /// pipeline (old stops, new starts).
    fingerprint: u64,
    /// What its records hold. Those kept for want of a credential go only to
    /// a sink that takes the same.
    contents: u64,
    handle: SinkHandle,
    sink: watch::Sender<Arc<dyn ObservabilitySink>>,
    cancel: watch::Sender<Option<Instant>>,
    /// Detached worker; awaited only by [`ExporterPipelines::shutdown`].
    worker: JoinHandle<()>,
}

impl Running {
    fn lacks_credential(&self) -> bool {
        self.sink.borrow().missing_credential().is_some()
    }

    fn stop(self, deadline: Instant) -> Stopped {
        let _ = self.cancel.send(Some(deadline));
        Stopped {
            stats: self.handle.shared_stats(),
            name: self.name,
            cancel: self.cancel,
            worker: self.worker,
        }
    }
}

/// A pipeline told to stop, until its queue is drained.
struct Stopped {
    name: String,
    cancel: watch::Sender<Option<Instant>>,
    stats: Arc<SinkStats>,
    worker: JoinHandle<()>,
}

/// Manages the live set of per-exporter pipelines.
pub struct ExporterPipelines {
    running: Mutex<HashMap<String, Running>>,
    /// Workers of pipelines stopped by [`Self::retain`] or a rebuild, still
    /// draining their queue. Kept so [`Self::shutdown`] waits for them too.
    retiring: Mutex<Vec<Stopped>>,
    cfg: PipelineConfig,
    metrics: Option<Metrics>,
    /// Where pipelines run. Unset, they run on the runtime of the caller
    /// that starts them.
    runtime: OnceLock<tokio::runtime::Handle>,
}

impl ExporterPipelines {
    /// Build an empty manager. Pipelines start on first
    /// [`get_or_create`](Self::get_or_create).
    pub fn new(cfg: PipelineConfig) -> Self {
        Self {
            running: Mutex::new(HashMap::new()),
            retiring: Mutex::new(Vec::new()),
            cfg,
            metrics: None,
            runtime: OnceLock::new(),
        }
    }

    /// Emit the fan-out drop/failure counters on `metrics`. Every
    /// pipeline this manager starts inherits the handle.
    pub fn with_metrics(mut self, metrics: Metrics) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Run every pipeline started from now on on `runtime`. Called once at
    /// boot, before any pipeline starts; a later call is ignored.
    pub fn set_runtime(&self, runtime: tokio::runtime::Handle) {
        let _ = self.runtime.set(runtime);
    }

    /// Number of running pipelines.
    pub fn len(&self) -> usize {
        self.running.lock().len()
    }

    /// True when no pipeline is running.
    pub fn is_empty(&self) -> bool {
        self.running.lock().is_empty()
    }

    /// Resolve the pipeline handle for exporter `key`, lazily starting it via
    /// `build` on first sighting — or rebuilding it (stop old, start new) when
    /// `fingerprint` changed (the exporter's config was updated). A pipeline
    /// that still lacks a credential is not stopped for that, but given the
    /// new sink and keeps its records. `build` runs
    /// only when a (re)start is needed; an unchanged exporter just returns its
    /// existing handle. The returned handle is cheap to clone and enqueue into.
    pub fn get_or_create(
        &self,
        key: &str,
        fingerprint: u64,
        build: impl FnOnce() -> Arc<dyn ObservabilitySink>,
    ) -> SinkHandle {
        self.get_or_create_if(key, key, fingerprint, |_| true, || (build(), 0))
            .expect("admitted unconditionally")
    }

    /// As [`Self::get_or_create`], but a pipeline is (re)started only when
    /// `admit` holds. `admit` runs under the same lock as [`Self::retain`],
    /// so a caller that judges liveness from state published before a
    /// `retain` cannot start a pipeline that `retain` has already stopped. It
    /// is told whether the running pipeline keeps records for want of a
    /// credential, which any sink it admits would be handed. `build` also
    /// says what records the sink takes: when that differs, the kept ones are
    /// dropped with the old pipeline.
    pub fn get_or_create_if(
        &self,
        key: &str,
        name: &str,
        fingerprint: u64,
        admit: impl FnOnce(bool) -> bool,
        build: impl FnOnce() -> (Arc<dyn ObservabilitySink>, u64),
    ) -> Option<SinkHandle> {
        let mut running = self.running.lock();
        if let Some(existing) = running.get(key) {
            if existing.fingerprint == fingerprint && existing.name == name {
                return Some(existing.handle.clone());
            }
        }
        if !admit(running.get(key).is_some_and(Running::lacks_credential)) {
            return None;
        }
        let (sink, contents) = build();
        // One that has delivered nothing for want of a credential goes on with
        // the records it kept.
        if let Some(waiting) = (running.get_mut(key))
            .filter(|running| running.lacks_credential() && running.contents == contents)
        {
            waiting.handle.rename(name);
            waiting.name = name.to_string();
            waiting.fingerprint = fingerprint;
            waiting.sink.send_replace(sink);
            return Some(waiting.handle.clone());
        }
        // Config changed — stop the stale pipeline, then rebuild below.
        if let Some(old) = running.remove(key) {
            self.retire(old);
            tracing::info!(exporter = %name, "rebuilding reconfigured exporter pipeline");
        }
        let (sink, current) = watch::channel(sink);
        let (handle, pipeline) =
            SinkPipeline::replaceable(current, self.cfg.clone(), self.metrics.clone());
        let (cancel_tx, cancel_rx) = watch::channel(None);
        let worker = match self.runtime.get() {
            Some(runtime) => runtime.spawn(pipeline.run(cancel_rx)),
            None => tokio::spawn(pipeline.run(cancel_rx)),
        };
        running.insert(
            key.to_string(),
            Running {
                name: name.to_string(),
                fingerprint,
                contents,
                handle: handle.clone(),
                sink,
                cancel: cancel_tx,
                worker,
            },
        );
        Some(handle)
    }

    /// Whether the pipeline of exporter `key` keeps its records until it is
    /// given a sink that has a credential.
    pub(crate) fn lacks_credential(&self, key: &str) -> bool {
        (self.running.lock().get(key)).is_some_and(Running::lacks_credential)
    }

    /// Stop pipelines whose exporter key is not in `live`. Stopped pipelines
    /// drain their queue, for at most [`PipelineConfig::retry_budget`], and
    /// exit on their own (cancel signal); they are not aborted.
    pub fn retain(&self, live: &HashSet<String>) {
        let mut running = self.running.lock();
        let removed: Vec<String> = running
            .keys()
            .filter(|key| !live.contains(*key))
            .cloned()
            .collect();
        for key in removed {
            if let Some(pipeline) = running.remove(&key) {
                tracing::info!(exporter = %pipeline.name, "stopping removed exporter pipeline");
                self.retire(pipeline);
            }
        }
    }

    /// Stop a pipeline and keep its worker until it has drained, so a
    /// shutdown right after a configuration change still waits for it. The
    /// process lives on, so the drain has as long as a batch is retried for.
    fn retire(&self, pipeline: Running) {
        let mut retiring = self.retiring.lock();
        retiring.retain(|stopped| !stopped.worker.is_finished());
        retiring.push(pipeline.stop(Instant::now() + self.cfg.retry_budget));
    }

    /// Per-exporter delivery stats, keyed by exporter name
    /// (health/dashboard). Exporters sharing a name are reported as one.
    pub fn stats(&self) -> HashMap<String, SinkStatsSnapshot> {
        let mut by_name: HashMap<String, SinkStatsSnapshot> = HashMap::new();
        for pipeline in self.running.lock().values() {
            let stats = pipeline.handle.stats();
            match by_name.entry(pipeline.name.clone()) {
                Entry::Vacant(slot) => {
                    slot.insert(stats);
                }
                Entry::Occupied(mut slot) => slot.get_mut().add(stats),
            }
        }
        by_name
    }

    /// Records waiting in each running pipeline's queue, keyed by exporter
    /// name, one entry per name. A pipeline already stopped by a config change drains outside
    /// this map and is not counted.
    pub fn queue_depths(&self) -> Vec<(String, u64)> {
        let mut by_name: HashMap<String, u64> = HashMap::new();
        for pipeline in self.running.lock().values() {
            *by_name.entry(pipeline.name.clone()).or_default() += pipeline.handle.queued();
        }
        by_name.into_iter().collect()
    }

    /// Stop every pipeline and wait for its final drain, including the
    /// pipelines a configuration change already stopped. Bounded by
    /// [`DRAIN_RETRY_BUDGET`]: a receiver that is down or hangs cannot hold
    /// the caller longer, and what has not been delivered by then is lost.
    /// Returns whether every drain finished within the bound; when one did
    /// not, each exporter still draining is named in a warning with what it lost.
    pub async fn shutdown(&self) -> bool {
        let pipelines: Vec<(String, Running)> = self.running.lock().drain().collect();
        let deadline = Instant::now() + DRAIN_RETRY_BUDGET;
        let mut stopped = std::mem::take(&mut *self.retiring.lock());
        for pipeline in &stopped {
            let _ = pipeline.cancel.send(Some(deadline));
        }
        stopped.extend(
            pipelines
                .into_iter()
                .map(|(_, pipeline)| pipeline.stop(deadline)),
        );
        let drained = async {
            for pipeline in &mut stopped {
                let _ = (&mut pipeline.worker).await;
            }
        };
        if tokio::time::timeout(DRAIN_RETRY_BUDGET, drained)
            .await
            .is_ok()
        {
            return true;
        }
        // A batch the receiver is still answering counts as lost here, since
        // nobody will read the answer.
        for pipeline in stopped.iter().filter(|p| !p.worker.is_finished()) {
            let dropped = pipeline.stats.pending();
            if let (Some(metrics), true) = (&self.metrics, dropped > 0) {
                metrics.record_otlp_fanout_drop(&pipeline.name, "worker_stopped", dropped);
            }
            tracing::warn!(
                exporter = %pipeline.name,
                dropped,
                "exporter pipeline did not finish draining before the shutdown bound; \
                 its undelivered events are dropped"
            );
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sink::{
        BatchUnit, EventBatch, IdempotencyMarker, IdempotencyScheme, ObservabilitySink,
        OrderingScope, SinkAck, SinkCapabilities, SinkHealth, SinkRecord, SinkResult,
    };
    use crate::usage::UsageEvent;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    /// A sink that adds each delivered batch's size to a shared counter.
    struct CountingSink {
        delivered: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl ObservabilitySink for CountingSink {
        fn name(&self) -> &str {
            "counting"
        }
        fn capabilities(&self) -> SinkCapabilities {
            SinkCapabilities {
                idempotency: IdempotencyScheme::None,
                ordering: OrderingScope::None,
                batch_unit: BatchUnit::Records,
                max_batch_bytes: None,
                supports_partial_batch: false,
                supports_streaming_ingest: false,
            }
        }
        async fn append_batch(
            &self,
            batch: &EventBatch,
            _marker: &IdempotencyMarker,
        ) -> SinkResult {
            self.delivered.fetch_add(batch.len(), Ordering::Relaxed);
            Ok(SinkAck {
                accepted: batch.len(),
                ..SinkAck::default()
            })
        }
        async fn healthcheck(&self) -> SinkHealth {
            SinkHealth::healthy()
        }
    }

    fn rec() -> Arc<SinkRecord> {
        Arc::new(SinkRecord::metadata_only(UsageEvent::default()))
    }

    fn manager() -> ExporterPipelines {
        // Long flush interval so the only flush is the shutdown drain —
        // keeps delivery assertions deterministic.
        let cfg = PipelineConfig {
            flush_interval: std::time::Duration::from_secs(60),
            ..PipelineConfig::default()
        };
        ExporterPipelines::new(cfg)
    }

    /// A `build` closure that counts invocations and shares a delivery counter.
    fn counting(
        builds: &Arc<AtomicU32>,
        delivered: &Arc<AtomicUsize>,
    ) -> impl FnOnce() -> Arc<dyn ObservabilitySink> {
        let builds = Arc::clone(builds);
        let delivered = Arc::clone(delivered);
        move || {
            builds.fetch_add(1, Ordering::Relaxed);
            Arc::new(CountingSink { delivered }) as Arc<dyn ObservabilitySink>
        }
    }

    #[tokio::test]
    async fn get_or_create_starts_once_and_reuses() {
        let mgr = manager();
        let builds = Arc::new(AtomicU32::new(0));
        let delivered = Arc::new(AtomicUsize::new(0));
        let h1 = mgr.get_or_create("a", 1, counting(&builds, &delivered));
        let h2 = mgr.get_or_create("a", 1, counting(&builds, &delivered));
        assert_eq!(
            builds.load(Ordering::Relaxed),
            1,
            "second call reuses the pipeline"
        );
        assert_eq!(mgr.len(), 1);

        // Both handles point at the same pipeline.
        h1.try_enqueue(rec());
        h2.try_enqueue(rec());
        mgr.shutdown().await;
        assert_eq!(delivered.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn get_or_create_rebuilds_on_fingerprint_change() {
        let mgr = manager();
        let builds = Arc::new(AtomicU32::new(0));
        let delivered = Arc::new(AtomicUsize::new(0));
        mgr.get_or_create("a", 1, counting(&builds, &delivered));
        mgr.get_or_create("a", 2, counting(&builds, &delivered));
        assert_eq!(
            builds.load(Ordering::Relaxed),
            2,
            "config change rebuilds the pipeline"
        );
        assert_eq!(mgr.len(), 1, "still exactly one pipeline for exporter a");
    }

    /// A sink that records the name of the thread each batch is delivered on.
    struct ThreadRecordingSink {
        delivered_on: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl ObservabilitySink for ThreadRecordingSink {
        fn name(&self) -> &str {
            "thread-recording"
        }
        fn capabilities(&self) -> SinkCapabilities {
            SinkCapabilities {
                idempotency: IdempotencyScheme::None,
                ordering: OrderingScope::None,
                batch_unit: BatchUnit::Records,
                max_batch_bytes: None,
                supports_partial_batch: false,
                supports_streaming_ingest: false,
            }
        }
        async fn append_batch(
            &self,
            batch: &EventBatch,
            _marker: &IdempotencyMarker,
        ) -> SinkResult {
            let thread = std::thread::current();
            self.delivered_on
                .lock()
                .push(thread.name().unwrap_or("unnamed").to_string());
            Ok(SinkAck {
                accepted: batch.len(),
                ..SinkAck::default()
            })
        }
        async fn healthcheck(&self) -> SinkHealth {
            SinkHealth::healthy()
        }
    }

    /// The first sighting comes from a request worker's single-thread
    /// runtime; delivery has to happen on the runtime the manager was given,
    /// including for the pipeline a config change rebuilds from that worker.
    #[tokio::test]
    async fn pipelines_run_on_the_given_runtime_not_the_callers() {
        let control = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .thread_name("control-rt")
            .enable_all()
            .build()
            .unwrap();
        let mgr = manager();
        mgr.set_runtime(control.handle().clone());

        let delivered_on = Arc::new(Mutex::new(Vec::new()));
        let build = || {
            Arc::new(ThreadRecordingSink {
                delivered_on: Arc::clone(&delivered_on),
            }) as Arc<dyn ObservabilitySink>
        };
        mgr.get_or_create("a", 1, build).try_enqueue(rec());
        mgr.get_or_create("a", 2, build).try_enqueue(rec());
        assert!(
            mgr.shutdown().await,
            "both pipelines drain within the bound"
        );
        assert_eq!(delivered_on.lock().len(), 2, "both pipelines deliver");

        let delivered_on = delivered_on.lock().clone();
        assert!(
            delivered_on.iter().all(|thread| thread == "control-rt"),
            "delivered on {delivered_on:?}"
        );
        control.shutdown_background();
    }

    #[tokio::test]
    async fn retain_stops_absent_exporters() {
        let mgr = manager();
        let builds = Arc::new(AtomicU32::new(0));
        let delivered = Arc::new(AtomicUsize::new(0));
        mgr.get_or_create("a", 1, counting(&builds, &delivered));
        mgr.get_or_create("b", 1, counting(&builds, &delivered));
        assert_eq!(mgr.len(), 2);

        let live: HashSet<String> = ["a".to_string()].into_iter().collect();
        mgr.retain(&live);
        assert_eq!(mgr.len(), 1, "exporter b's pipeline was stopped");
    }

    /// A sink that takes `delay` to accept each batch, or never answers.
    struct SlowSink {
        delay: Option<std::time::Duration>,
        delivered: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl ObservabilitySink for SlowSink {
        fn name(&self) -> &str {
            "slow"
        }
        fn capabilities(&self) -> SinkCapabilities {
            SinkCapabilities {
                idempotency: IdempotencyScheme::None,
                ordering: OrderingScope::None,
                batch_unit: BatchUnit::Records,
                max_batch_bytes: None,
                supports_partial_batch: false,
                supports_streaming_ingest: false,
            }
        }
        async fn append_batch(
            &self,
            batch: &EventBatch,
            _marker: &IdempotencyMarker,
        ) -> SinkResult {
            match self.delay {
                Some(delay) => tokio::time::sleep(delay).await,
                None => std::future::pending::<()>().await,
            }
            self.delivered.fetch_add(batch.len(), Ordering::Relaxed);
            Ok(SinkAck {
                accepted: batch.len(),
                ..SinkAck::default()
            })
        }
        async fn healthcheck(&self) -> SinkHealth {
            SinkHealth::healthy()
        }
    }

    fn slow(
        delay: Option<std::time::Duration>,
        delivered: &Arc<AtomicUsize>,
    ) -> impl FnOnce() -> Arc<dyn ObservabilitySink> {
        let delivered = Arc::clone(delivered);
        move || Arc::new(SlowSink { delay, delivered }) as Arc<dyn ObservabilitySink>
    }

    #[tokio::test(start_paused = true)]
    async fn shutdown_waits_for_pipelines_a_config_change_stopped() {
        let mgr = manager();
        let delivered = Arc::new(AtomicUsize::new(0));
        let pause = Some(std::time::Duration::from_millis(500));
        mgr.get_or_create("removed", 1, slow(pause, &delivered))
            .try_enqueue(rec());
        mgr.get_or_create("rebuilt", 1, slow(pause, &delivered))
            .try_enqueue(rec());
        mgr.get_or_create("rebuilt", 2, slow(pause, &delivered));
        mgr.retain(&["rebuilt".to_string()].into_iter().collect());

        assert!(mgr.shutdown().await);
        assert_eq!(
            delivered.load(Ordering::Relaxed),
            2,
            "what the stopped pipelines held was delivered before shutdown returned"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_pipeline_a_config_change_stopped_delivers_its_whole_queue() {
        let mgr = manager();
        let delivered = Arc::new(AtomicUsize::new(0));
        let pause = Some(std::time::Duration::from_secs(2));
        let handle = mgr.get_or_create("rebuilt", 1, slow(pause, &delivered));
        for _ in 0..500 {
            handle.try_enqueue(rec());
        }
        mgr.get_or_create("rebuilt", 2, slow(pause, &delivered));
        tokio::time::sleep(std::time::Duration::from_secs(20)).await;
        assert_eq!(delivered.load(Ordering::Relaxed), 500);
    }

    #[tokio::test(start_paused = true)]
    async fn shutdown_gives_up_on_a_receiver_that_never_answers() {
        let metrics = Metrics::new(false);
        let mgr = manager().with_metrics(metrics.clone());
        let delivered = Arc::new(AtomicUsize::new(0));
        let handle = mgr.get_or_create("silent", 1, slow(None, &delivered));
        for _ in 0..3 {
            handle.try_enqueue(rec());
        }

        let started = tokio::time::Instant::now();
        assert!(!mgr.shutdown().await, "the drain did not finish");
        assert_eq!(started.elapsed(), DRAIN_RETRY_BUDGET);
        assert_eq!(delivered.load(Ordering::Relaxed), 0);
        let rendered = metrics.render();
        assert!(
            rendered.contains(
                r#"aisix_otlp_fanout_drops_total{exporter="silent",reason="worker_stopped"} 3"#
            ),
            "what was lost is counted: {rendered}"
        );
    }

    fn flushing() -> ExporterPipelines {
        ExporterPipelines::new(PipelineConfig {
            flush_interval: std::time::Duration::from_secs(1),
            ..PipelineConfig::default()
        })
    }

    /// Counts like [`CountingSink`], and has no credential while `missing`.
    struct LockedSink {
        name: &'static str,
        missing: Option<&'static str>,
        inner: CountingSink,
    }

    #[async_trait::async_trait]
    impl ObservabilitySink for LockedSink {
        fn name(&self) -> &str {
            self.name
        }
        fn capabilities(&self) -> SinkCapabilities {
            self.inner.capabilities()
        }
        fn missing_credential(&self) -> Option<&str> {
            self.missing
        }
        async fn append_batch(&self, batch: &EventBatch, m: &IdempotencyMarker) -> SinkResult {
            assert_eq!(self.missing, None, "nothing is sent without a credential");
            self.inner.append_batch(batch, m).await
        }
        async fn healthcheck(&self) -> SinkHealth {
            SinkHealth::healthy()
        }
    }

    fn locked(
        name: &'static str,
        missing: Option<&'static str>,
        delivered: &Arc<AtomicUsize>,
    ) -> impl FnOnce() -> Arc<dyn ObservabilitySink> {
        let inner = CountingSink {
            delivered: Arc::clone(delivered),
        };
        move || {
            Arc::new(LockedSink {
                name,
                missing,
                inner,
            })
        }
    }

    #[tokio::test(start_paused = true)]
    async fn records_are_kept_until_the_credential_is_there() {
        let mgr = flushing();
        let delivered = Arc::new(AtomicUsize::new(0));
        let start = |name, fingerprint, missing| {
            mgr.get_or_create_if(
                "a",
                name,
                fingerprint,
                |_| true,
                || (locked(name, missing, &delivered)(), 0),
            )
            .unwrap()
        };
        let first = start("one", 1, Some("not read yet"));
        first.try_enqueue(rec());
        tokio::time::sleep(std::time::Duration::from_secs(150)).await;
        // Another reason, and later another name: still the same records.
        start("one", 2, Some("unreachable")).try_enqueue(rec());
        tokio::time::sleep(std::time::Duration::from_secs(140)).await;
        assert!(mgr.lacks_credential("a"));
        let stats = first.stats();
        assert_eq!((stats.dropped, stats.failed_batches), (0, 0));
        assert_eq!(stats.last_error.as_deref(), Some("unreachable"));

        let handle = start("two", 3, None);
        assert_eq!((handle.name(), mgr.len()), ("two", 1));
        assert!(!mgr.lacks_credential("a"));
        first.try_enqueue(rec());
        tokio::time::sleep(std::time::Duration::from_secs(10)).await;
        assert_eq!(delivered.load(Ordering::Relaxed), 3);
        assert_eq!(handle.stats().last_error, None);
    }

    #[tokio::test(start_paused = true)]
    async fn a_missing_credential_ends_with_the_retry_budget_and_holds_no_shutdown() {
        let metrics = Metrics::new(false);
        let mgr = flushing().with_metrics(metrics.clone());
        let delivered = Arc::new(AtomicUsize::new(0));
        let start = |key| {
            let handle = mgr.get_or_create(key, 1, locked(key, Some("unreachable"), &delivered));
            handle.try_enqueue(rec());
            handle
        };
        let handle = start("a");
        tokio::time::sleep(std::time::Duration::from_secs(290)).await;
        assert_eq!(handle.stats().dropped, 0);
        tokio::time::sleep(std::time::Duration::from_secs(20)).await;
        assert_eq!(handle.stats().dropped, 1);

        start("a");
        start("b");
        tokio::time::sleep(std::time::Duration::from_secs(10)).await;
        start("b");
        let since = tokio::time::Instant::now();
        assert!(mgr.shutdown().await, "the drain finished");
        assert_eq!(since.elapsed(), std::time::Duration::ZERO);
        let rendered = metrics.render();
        for counted in [
            r#"exporter="a",reason="retries_exhausted"} 1"#,
            r#"exporter="a",reason="worker_stopped"} 1"#,
            r#"exporter="b",reason="worker_stopped"} 2"#,
        ] {
            assert!(rendered.contains(counted), "{counted}: {rendered}");
        }
    }
}
