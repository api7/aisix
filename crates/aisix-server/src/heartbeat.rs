//! Periodic `POST /dp/heartbeat` so cp-api knows the DP is alive.
//!
//! Protocol (prd-09a §9A.7.2 + §9A.10A.3): the DP authenticates via
//! its mTLS client certificate. cp-api reads the peer cert SAN URI
//! (`x-aisix://env/<env_id>/dp/<dp_id>`) to derive the *credential*
//! identity — there is no `Authorization` header on the v3 wire. The
//! body still carries `{ dp_id, uptime_seconds, version }` for
//! diagnostics and to keep parity with the legacy log shape.
//!
//! The cert's `dp_id` is a credential, not a runtime identity: every
//! replica deployed from the same bundle (k8s Deployment mounting one
//! Secret) presents the same `dp_id`. So each process additionally
//! reports a per-boot `instance_id` (UUID v4) plus its `hostname`,
//! letting cp-api track replicas individually instead of collapsing
//! them into one last-writer-wins row (#592).
//!
//! Shape:
//!   - spawned once from `main` after registration / bundle-on-disk
//!     load is complete
//!   - ticks at the interval returned by the register response
//!     (default 15s)
//!   - individual heartbeats fail fast on network errors; the ticker
//!     keeps running so a transient outage doesn't stop the DP from
//!     being seen when the CP comes back
//!   - cancelled via the shared `watch::Receiver<bool>` so graceful
//!     shutdown doesn't leave an in-flight request dangling

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use aisix_core::ConfigRejectionSnapshot;
use aisix_etcd::loader::PartialCompatEntry;
use aisix_obs::SinkStatsSnapshot;
use aisix_secrets::{FailingReference, SecretStatus};
use anyhow::{anyhow, Context};
use serde::Serialize;
use tokio::sync::watch;

/// Cheap clonable callback the heartbeat invokes once per tick to pull
/// the supervisor's most recent loader rejections. Returning a clone
/// (not borrowing) lets the heartbeat send the list over the wire
/// without holding the supervisor's lock across the HTTP call.
///
/// Pre-fix the loader logged a warning and silently moved on. Customers
/// who saved an invalid resource in the dashboard saw "Saved" but the
/// DP dropped the row — no signal back. See issue #115.
pub type RejectionFetcher = Arc<dyn Fn() -> Vec<ConfigRejectionSnapshot> + Send + Sync>;

/// Per-tick source of the highest etcd/kine revision the watch
/// supervisor has applied to its snapshot (`WatchStatus.revision`).
/// Reported as `applied_revision` so cp-api can compare it against the
/// revision returned when IT wrote a resource through kine and show
/// "propagating…" until the DP catches up (#519 B.3). `0` = the
/// supervisor has not completed its first load yet.
pub type AppliedRevisionFetcher = Arc<dyn Fn() -> i64 + Send + Sync>;
/// Per watched prefix, the revision the gateway has processed every event
/// under it to. Empty before the first live read.
pub type AppliedRevisionsFetcher =
    Arc<dyn Fn() -> std::collections::BTreeMap<String, i64> + Send + Sync>;

/// Per-tick source of the observability exporters' delivery counters,
/// keyed by exporter name (`OtlpHttpFanOut::exporter_stats`). Reported
/// as `exporter_health` so cp-api can surface silently-failing
/// exporters in the dashboard (#519 D.2). Counters reset when an
/// exporter's pipeline is rebuilt on config change — the CP must treat
/// them as resettable, not lifetime totals.
pub type ExporterHealthFetcher = Arc<dyn Fn() -> HashMap<String, SinkStatsSnapshot> + Send + Sync>;

/// Per-tick source of the applied configuration hash — the sha256 the
/// supervisor computed over the accepted (served) resource set
/// (`ConfigStatus::applied_config_hash`, added in #774). Reported as
/// `config_hash` so cp-api can diff the hash a DP node actually applied
/// against the hash it expects that node to be serving (per-node config
/// verification). Returning `None` (config not applied yet) or leaving
/// the fetcher unwired (tests / managed configs) omits the field, so the
/// legacy body shape is preserved and cp-api's tolerance of its absence
/// is honoured.
pub type ConfigHashFetcher = Arc<dyn Fn() -> Option<String> + Send + Sync>;

/// Per-tick source of the supervisor's partially-compatible aggregate:
/// resources served with unknown fields ignored, per (kind, field) with
/// row counts and ids (#871, `Supervisor::recent_partial_compat`). Reported as
/// `partially_compatible_resources` so cp-api can tell an operator
/// "these DPs load your documents but do not enforce field X" — the
/// signal that a fleet is mid-rollout behind a newer control plane.
pub type PartialCompatFetcher = Arc<dyn Fn() -> Vec<PartialCompatEntry> + Send + Sync>;

/// Per-tick source of what the gateway reads from secret stores
/// (`SecretResolver::status`). Reported as `secret_stores`.
pub type SecretStatusFetcher = Arc<dyn Fn() -> SecretStatus + Send + Sync>;

/// File paths to the on-disk mTLS bundle the heartbeat client presents
/// to cp-api. Same three files written by cert-bundle provisioning and
/// re-used on every subsequent boot when the bundle is already on disk.
///
/// `extra_ca_pem` is an optional second CA bundle the operator points
/// at via `managed.cp_ca_cert_file` — needed in e2e / on-prem
/// deployments where dp-manager's *server* cert is signed by a CA
/// distinct from the cert-manager-issued one (which only signs DP
/// *client* certs). When set, every outbound mTLS client built from
/// this bundle (heartbeat, telemetry) appends it to
/// the verify chain, beside the system trust store. The etcd connection
/// does not read that store, so a deployment whose etcd port serves a
/// public-CA cert sets this too.
#[derive(Debug, Clone)]
pub struct MtlsBundle {
    pub ca_cert_path: PathBuf,
    pub client_cert_path: PathBuf,
    pub client_key_path: PathBuf,
    pub extra_ca_pem: Option<Vec<u8>>,
}

/// Path the DP POSTs a heartbeat to, under `managed.cp_base_url`. The
/// telemetry worker derives its URL by swapping it for `/dp/telemetry`.
pub const HEARTBEAT_PATH: &str = "/dp/heartbeat";

/// Build the heartbeat URL from `managed.cp_base_url`.
///
/// Both managed boot paths (fresh provision, persisted bundle) derive
/// it here so they cannot drift, and so a test can exercise the same
/// derivation the binary uses. The base already carries a scheme —
/// `aisix_core::Config` normalises it at load.
pub fn heartbeat_url(cp_base: &str) -> String {
    format!("{}{HEARTBEAT_PATH}", cp_base.trim_end_matches('/'))
}

/// Configuration captured at register time. `url`, `dp_id`, `interval`
/// come from the register response (or are synthesised on bundle-on-disk
/// boots); `mtls` points at the persisted bundle.
#[derive(Clone)]
pub struct HeartbeatConfig {
    pub url: String,
    pub dp_id: String,
    /// Per-boot runtime identity (UUID v4), minted once when the
    /// config is built and stable for the process lifetime. Distinct
    /// from `dp_id`, which is shared by every replica using the same
    /// cert bundle (#592).
    pub instance_id: String,
    /// OS hostname (pod name on k8s, container id on docker). Sent
    /// for display only — `instance_id` is the unique key.
    pub hostname: String,
    pub interval: Duration,
    pub mtls: MtlsBundle,
    /// Optional source of supervisor-reported loader rejections. When
    /// set, every heartbeat includes a `rejected_resources` array so
    /// cp-api can surface "your DP rejected these resources" in the
    /// dashboard. None means the legacy schema (no rejection field) —
    /// kept for tests / managed-mode configs that don't have a
    /// supervisor wired in. See issue #115.
    pub rejection_fetcher: Option<RejectionFetcher>,
    /// Optional source of the supervisor's applied etcd revision.
    /// `None` (tests / no supervisor) reports `applied_revision: 0`,
    /// the same value as "not yet loaded". See #519 B.3.
    pub applied_revision_fetcher: Option<AppliedRevisionFetcher>,
    /// Optional source of `applied_revisions`; `None` omits the field.
    pub applied_revisions_fetcher: Option<AppliedRevisionsFetcher>,
    /// Optional source of per-exporter delivery counters. `None`
    /// reports an empty `exporter_health` array. See #519 D.2.
    pub exporter_health_fetcher: Option<ExporterHealthFetcher>,
    /// Optional source of the supervisor's applied config hash. `None`
    /// (tests / managed-mode configs without a supervisor wired in) omits
    /// `config_hash` from the body — cp-api tolerates its absence. See
    /// #774.
    pub config_hash_fetcher: Option<ConfigHashFetcher>,
    /// Optional source of the supervisor's partially-compatible
    /// aggregate. `None` (tests / no supervisor) omits the field, same
    /// tolerance contract as the other optional fields. See #871.
    pub partial_compat_fetcher: Option<PartialCompatFetcher>,
    /// Optional source of the state of the secret stores. `None` omits
    /// `secret_stores`.
    pub secret_status_fetcher: Option<SecretStatusFetcher>,
}

impl std::fmt::Debug for HeartbeatConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeartbeatConfig")
            .field("url", &self.url)
            .field("dp_id", &self.dp_id)
            .field("instance_id", &self.instance_id)
            .field("hostname", &self.hostname)
            .field("interval", &self.interval)
            .field("mtls", &self.mtls)
            .field(
                "rejection_fetcher",
                &self.rejection_fetcher.as_ref().map(|_| "<fn>"),
            )
            .field(
                "applied_revision_fetcher",
                &self.applied_revision_fetcher.as_ref().map(|_| "<fn>"),
            )
            .field(
                "applied_revisions_fetcher",
                &self.applied_revisions_fetcher.as_ref().map(|_| "<fn>"),
            )
            .field(
                "exporter_health_fetcher",
                &self.exporter_health_fetcher.as_ref().map(|_| "<fn>"),
            )
            .field(
                "config_hash_fetcher",
                &self.config_hash_fetcher.as_ref().map(|_| "<fn>"),
            )
            .field(
                "partial_compat_fetcher",
                &self.partial_compat_fetcher.as_ref().map(|_| "<fn>"),
            )
            .field(
                "secret_status_fetcher",
                &self.secret_status_fetcher.as_ref().map(|_| "<fn>"),
            )
            .finish()
    }
}

impl HeartbeatConfig {
    /// Clamp the server-suggested interval into a safe band. Defence
    /// against a buggy CP config that returns 0 or a week.
    pub fn sanitised(url: String, dp_id: String, interval: Duration, mtls: MtlsBundle) -> Self {
        const MIN: Duration = Duration::from_secs(5);
        const MAX: Duration = Duration::from_secs(300);
        let interval = interval.clamp(MIN, MAX);
        Self {
            url,
            dp_id,
            // Minted here because this is the single constructor and
            // main builds the config exactly once per boot — the id
            // lives as long as the process (#592).
            instance_id: uuid::Uuid::new_v4().to_string(),
            hostname: hostname::get()
                .map(|h| h.to_string_lossy().into_owned())
                .unwrap_or_default(),
            interval,
            mtls,
            rejection_fetcher: None,
            applied_revision_fetcher: None,
            applied_revisions_fetcher: None,
            exporter_health_fetcher: None,
            config_hash_fetcher: None,
            partial_compat_fetcher: None,
            secret_status_fetcher: None,
        }
    }

    /// Wire a supervisor's rejection callback. The closure is cloned
    /// per-heartbeat call (cheap — it's an Arc).
    pub fn with_rejection_fetcher(mut self, fetcher: RejectionFetcher) -> Self {
        self.rejection_fetcher = Some(fetcher);
        self
    }

    /// Wire the supervisor's applied-revision source (#519 B.3).
    pub fn with_applied_revision_fetcher(mut self, fetcher: AppliedRevisionFetcher) -> Self {
        self.applied_revision_fetcher = Some(fetcher);
        self
    }

    /// Wire the per-prefix applied-revision source.
    pub fn with_applied_revisions_fetcher(mut self, fetcher: AppliedRevisionsFetcher) -> Self {
        self.applied_revisions_fetcher = Some(fetcher);
        self
    }

    /// Wire the exporter delivery-counter source (#519 D.2).
    pub fn with_exporter_health_fetcher(mut self, fetcher: ExporterHealthFetcher) -> Self {
        self.exporter_health_fetcher = Some(fetcher);
        self
    }

    /// Wire the supervisor's applied config-hash source (#774).
    pub fn with_config_hash_fetcher(mut self, fetcher: ConfigHashFetcher) -> Self {
        self.config_hash_fetcher = Some(fetcher);
        self
    }

    /// Wire the supervisor's partially-compatible aggregate source (#871).
    pub fn with_partial_compat_fetcher(mut self, fetcher: PartialCompatFetcher) -> Self {
        self.partial_compat_fetcher = Some(fetcher);
        self
    }

    /// Wire the source of the state of the secret stores.
    pub fn with_secret_status_fetcher(mut self, fetcher: SecretStatusFetcher) -> Self {
        self.secret_status_fetcher = Some(fetcher);
        self
    }
}

/// Spawn the heartbeat worker. Returns the JoinHandle so `main` can
/// await it at shutdown. Errors during individual heartbeats are
/// logged, not propagated — a heartbeat that can't reach the CP is
/// noisy, not fatal.
pub fn spawn(
    cfg: HeartbeatConfig,
    mut cancel: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        run(cfg, &mut cancel).await;
    })
}

async fn run(cfg: HeartbeatConfig, cancel: &mut watch::Receiver<bool>) {
    let client = match build_client(&cfg.mtls) {
        Ok(c) => Arc::new(c),
        Err(e) => {
            tracing::error!(error = %format_args!("{e:#}"), "heartbeat: build mTLS reqwest client failed; disabled");
            return;
        }
    };
    let started = Instant::now();
    let mut ticker = tokio::time::interval(cfg.interval);
    // Skip the catch-up fire — we want the first beat to happen
    // immediately at spawn but subsequent ones to follow the tick
    // schedule without bursting if we fall behind.
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    tracing::info!(
        url = %cfg.url,
        dp_id = %cfg.dp_id,
        instance_id = %cfg.instance_id,
        hostname = %cfg.hostname,
        interval_secs = cfg.interval.as_secs(),
        "heartbeat started (mTLS)",
    );

    // A dropped sender never signals again and `changed` would return at
    // once on every turn; the beat then keeps its schedule.
    let mut cancel_open = true;
    loop {
        tokio::select! {
            _ = ticker.tick() => {
                let uptime = started.elapsed().as_secs() as i64;
                match send(&client, &cfg, uptime).await {
                    Ok(()) => tracing::debug!("heartbeat ok"),
                    Err(e) => tracing::warn!(error = %format_args!("{e:#}"), "heartbeat failed"),
                }
            }
            changed = cancel.changed(), if cancel_open => {
                if changed.is_err() {
                    cancel_open = false;
                } else if *cancel.borrow() {
                    tracing::info!("heartbeat shutting down");
                    return;
                }
            }
        }
    }
}

#[derive(Debug, Serialize)]
struct HeartbeatBody<'a> {
    dp_id: &'a str,
    /// Per-boot runtime identity (#592). cp-api keys instance rows on
    /// `(dp_id, instance_id)` so N replicas sharing one cert show up
    /// as N instances instead of one last-writer-wins row.
    instance_id: &'a str,
    /// OS hostname for display (pod name on k8s).
    hostname: &'a str,
    uptime_seconds: i64,
    version: &'a str,
    /// Guardrail `kind` discriminators this node can serve (#519 B.6).
    /// Always present so cp-api can hide / flag kinds the DP can't
    /// serve. Fixed at compile time — a build without the `bedrock`
    /// feature does not advertise `bedrock`.
    supported_guardrail_kinds: &'static [&'static str],
    /// Highest etcd/kine revision the watch supervisor has applied
    /// (#519 B.3). `0` = snapshot not loaded yet. cp-api compares this
    /// against the revision returned by its own kine writes: a DP with
    /// `applied_revision >= write_revision` has seen that write.
    applied_revision: i64,
    /// Keyed by each watched prefix exactly as the gateway watches it:
    /// every configuration event under that prefix at or below the value
    /// has been processed (applied or rejected). Per prefix because the
    /// prefixes are watched on separate streams with no order between
    /// them, so no single revision can say the same across all of them.
    /// Omitted until the first live read (a snapshot restored from the
    /// disk cache does not know it).
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    applied_revisions: std::collections::BTreeMap<String, i64>,
    /// The sha256 the DP computed over its applied (served) config set
    /// (#774). Omitted from the wire when the supervisor has not applied a
    /// snapshot yet, or the fetcher isn't wired (tests / managed-mode
    /// configs), so cp-api still sees the historical body shape — cp-api
    /// records it on telemetry-bearing beats and tolerates its absence.
    /// Present, it lets cp-api diff the hash a node applied against the
    /// hash it expects that node to serve.
    #[serde(skip_serializing_if = "Option::is_none")]
    config_hash: Option<String>,
    /// Per-exporter delivery counters (#519 D.2), sorted by exporter
    /// name. Always present; empty when no exporter pipeline has
    /// started. Counters reset when an exporter's pipeline is rebuilt
    /// on config change.
    exporter_health: Vec<ExporterHealthWire>,
    /// Loader rejections the supervisor has accumulated since last
    /// drain. Omitted from the wire when empty so legacy / managed-mode
    /// CP endpoints (which don't yet parse this field) still see the
    /// historical body shape. See issue #115.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    rejected_resources: Vec<RejectedResourceWire>,
    /// Resources served with unknown fields ignored, aggregated per
    /// (kind, field) with row counts and ids (#871). Omitted when empty for the
    /// same historical-shape tolerance as `rejected_resources`; cp-api's
    /// heartbeat handler accepts unknown fields, so an older CP simply
    /// ignores this until AISIX-Cloud#1227 surfaces it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    partially_compatible_resources: Vec<PartialCompatWire>,
    /// The whole current state of the secret stores, on every beat: it
    /// replaces what the beat before said. Always present (there is always
    /// the `file` store), so its absence means a gateway that does not
    /// report it.
    #[serde(skip_serializing_if = "Option::is_none")]
    secret_stores: Option<Vec<SecretStoreWire>>,
}

/// Cap on the `last_error` excerpt forwarded per exporter. The pipeline
/// already trims sink errors to 200 chars; this is the wire-side
/// guarantee so a future verbose sink can't bloat the heartbeat.
const EXPORTER_LAST_ERROR_MAX_CHARS: usize = 256;

/// Defensive cap on the reported `config_hash` length. The applied hash
/// is a 64-char sha256 hex string, so this never triggers in practice —
/// it matches the cp-api ingestion contract (`config_hash` ≤ 128 chars)
/// so a future hash-scheme change can't overflow the CP's column.
const CONFIG_HASH_MAX_CHARS: usize = 128;

/// On-the-wire shape of one exporter's delivery health (#519 D.2). Kept
/// separate from `aisix_obs::SinkStatsSnapshot` so the obs crate's
/// internal counters can evolve without forcing a wire bump.
#[derive(Debug, Serialize)]
struct ExporterHealthWire {
    name: String,
    delivered_batches: u64,
    failed_batches: u64,
    last_error: Option<String>,
    last_failure_unix: Option<i64>,
    last_success_unix: Option<i64>,
}

impl ExporterHealthWire {
    fn from_stats(name: String, stats: &SinkStatsSnapshot) -> Self {
        Self {
            name,
            delivered_batches: stats.delivered_batches,
            failed_batches: stats.failed_batches,
            last_error: stats
                .last_error
                .as_ref()
                .map(|e| e.chars().take(EXPORTER_LAST_ERROR_MAX_CHARS).collect()),
            last_failure_unix: stats.last_failure_unix,
            last_success_unix: stats.last_success_unix,
        }
    }
}

/// On-the-wire shape for one rejection. Kept as a separate type from
/// [`ConfigRejectionSnapshot`] so the status subsystem's internal
/// representation can evolve without forcing a wire bump. `kind` is
/// serialised as a string ("bad_key",
/// "non_json", "schema_failed", "parse_failed", "unknown_kind") so
/// cp-api can match without depending on Rust enum repr.
#[derive(Debug, Serialize)]
struct RejectedResourceWire {
    key: String,
    kind: String,
    error: String,
    timestamp_unix_secs: u64,
    /// Unix seconds since when this key has been serving its last known
    /// good value instead of the rejected bytes (#871) — present on
    /// every beat while stale serving lasts, so cp-api can derive the
    /// staleness age each cycle. Omitted when nothing serves for the
    /// key, preserving the historical body shape for older CPs (whose
    /// heartbeat handler tolerates unknown fields either way).
    #[serde(skip_serializing_if = "Option::is_none")]
    stale_serving_since_unix_secs: Option<u64>,
}

impl From<&ConfigRejectionSnapshot> for RejectedResourceWire {
    fn from(r: &ConfigRejectionSnapshot) -> Self {
        Self {
            key: r.key.clone(),
            kind: r.kind.clone(),
            error: r.error.clone(),
            timestamp_unix_secs: r.timestamp_unix_secs,
            stale_serving_since_unix_secs: r.stale_serving_since_unix_secs,
        }
    }
}

/// On-the-wire shape of one partially-compatible aggregate entry (#871).
/// Kept separate from `aisix_etcd::loader::PartialCompatEntry` so the
/// loader's internal representation can evolve without a wire bump.
/// `kind` is the plural resource kind; `field` a dotted document path
/// with array indices normalized to `[]`; `count` the number of served
/// rows of that kind carrying the field; `resource_ids` their sorted ids,
/// where `count > len(resource_ids)` tells cp-api the list was cut.
#[derive(Debug, Serialize)]
struct PartialCompatWire {
    kind: String,
    field: String,
    count: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    resource_ids: Vec<String>,
}

impl From<PartialCompatEntry> for PartialCompatWire {
    fn from(e: PartialCompatEntry) -> Self {
        Self {
            kind: e.kind,
            field: e.field,
            count: e.count,
            resource_ids: e.resource_ids,
        }
    }
}

/// Caps on `secret_stores`. The control plane drops a beat over 1 MiB as a
/// whole, rejections included, so they are what the other lists at their own
/// caps leave room for. References over a cap still count in
/// `failing_count`; stores with a failure come first, so the cap on stores
/// cuts the others.
const MAX_SECRET_STORES: usize = 256;
const MAX_FAILING_REFERENCES_PER_STORE: usize = 50;
const MAX_FAILING_REFERENCES: usize = 256;
/// Per text. In bytes: a character can take four.
const SECRET_TEXT_MAX_BYTES: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
enum SecretStoreState {
    /// At least one live reference is failing. `failing_references` says why:
    /// one that is refused without asking the store (malformed, or to a store
    /// there is not) leaves no `last_error_*`, or that of an earlier read.
    Error,
    /// It has live references and none is failing. Without
    /// `last_success_unix_secs` nothing was read from it yet: the first read
    /// is pending.
    Ok,
    /// Nothing refers to it, so nothing is read from it.
    Unused,
}

/// On-the-wire state of one secret store.
#[derive(Debug, Serialize)]
struct SecretStoreWire {
    /// Empty for the references too malformed to name a store.
    name: String,
    /// Id of the `secret_stores` row. `null` for `file`, and where there is
    /// no such row.
    id: Option<String>,
    state: SecretStoreState,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_success_unix_secs: Option<u64>,
    /// The last failed read, all three or none. It stays after a recovery and
    /// can be missing while `state` is `error`: `state` alone says whether
    /// something fails now.
    #[serde(skip_serializing_if = "Option::is_none")]
    last_error_unix_secs: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_error_class: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_error: Option<String>,
    failing_count: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    failing_references: Vec<FailingReferenceWire>,
}

/// On-the-wire shape of one reference without a current value.
#[derive(Debug, Serialize)]
struct FailingReferenceWire {
    /// Plural resource kind.
    kind: &'static str,
    resource_id: String,
    field: String,
    error_class: &'static str,
    error: String,
    /// When the value still in use was read. Omitted when there is none: the
    /// resource cannot be used.
    #[serde(skip_serializing_if = "Option::is_none")]
    last_value_unix_secs: Option<u64>,
}

fn unix_secs(at: SystemTime) -> u64 {
    at.duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

fn secret_text(text: &str) -> String {
    let ends = text.char_indices().map(|(at, c)| at + c.len_utf8());
    let end = ends.take_while(|end| *end <= SECRET_TEXT_MAX_BYTES).last();
    text[..end.unwrap_or(0)].to_owned()
}

fn secret_stores_wire(status: SecretStatus) -> Vec<SecretStoreWire> {
    let mut failing: BTreeMap<String, Vec<FailingReference>> = BTreeMap::new();
    for reference in status.failing {
        failing
            .entry(reference.store.clone())
            .or_default()
            .push(reference);
    }
    let mut stores: Vec<(SecretStoreWire, Vec<FailingReference>)> = Vec::new();
    for store in status.stores {
        let references = failing.remove(&store.name).unwrap_or_default();
        let last_error = store.last_error.as_ref();
        let wire = SecretStoreWire {
            state: match (references.is_empty(), store.referenced) {
                (false, _) => SecretStoreState::Error,
                (true, true) => SecretStoreState::Ok,
                (true, false) => SecretStoreState::Unused,
            },
            name: store.name,
            id: store.id,
            last_success_unix_secs: store.last_success.map(unix_secs),
            last_error_unix_secs: last_error.map(|error| unix_secs(error.at)),
            last_error_class: last_error.map(|error| error.class.as_str()),
            last_error: last_error.map(|error| secret_text(&error.message)),
            failing_count: references.len(),
            failing_references: Vec::new(),
        };
        stores.push((wire, references));
    }
    // What names a store there is not, or none at all.
    for (name, references) in failing {
        let wire = SecretStoreWire {
            name,
            id: None,
            state: SecretStoreState::Error,
            last_success_unix_secs: None,
            last_error_unix_secs: None,
            last_error_class: None,
            last_error: None,
            failing_count: references.len(),
            failing_references: Vec::new(),
        };
        stores.push((wire, references));
    }
    stores.sort_by(|(a, _), (b, _)| (a.state, &a.name).cmp(&(b.state, &b.name)));
    stores.truncate(MAX_SECRET_STORES);
    let mut left = MAX_FAILING_REFERENCES;
    stores
        .into_iter()
        .map(|(mut store, references)| {
            store.failing_references = references
                .into_iter()
                .take(MAX_FAILING_REFERENCES_PER_STORE.min(left))
                .map(|reference| FailingReferenceWire {
                    kind: reference.kind,
                    resource_id: reference.id,
                    field: secret_text(&reference.field),
                    error_class: reference.class.as_str(),
                    error: secret_text(&reference.message),
                    last_value_unix_secs: reference.in_use_since.map(unix_secs),
                })
                .collect();
            left -= store.failing_references.len();
            store
        })
        .collect()
}

async fn send(client: &reqwest::Client, cfg: &HeartbeatConfig, uptime: i64) -> anyhow::Result<()> {
    let rejections: Vec<RejectedResourceWire> = cfg
        .rejection_fetcher
        .as_ref()
        .map(|fetcher| fetcher().iter().map(RejectedResourceWire::from).collect())
        .unwrap_or_default();
    let applied_revision = cfg
        .applied_revision_fetcher
        .as_ref()
        .map(|fetcher| fetcher())
        .unwrap_or(0);
    let applied_revisions = cfg
        .applied_revisions_fetcher
        .as_ref()
        .map(|fetcher| fetcher())
        .unwrap_or_default();
    // Off the runtime's own threads: the configuration status computes
    // this digest when something reports it rather than on every apply,
    // so the first heartbeat after an apply walks the whole
    // configuration on a background-priority thread.
    let config_hash = match cfg.config_hash_fetcher.clone() {
        Some(fetcher) => match tokio::task::spawn_blocking(move || fetcher()).await {
            Ok(hash) => hash,
            Err(error) => {
                // Silently omitting it would repeat every cycle with
                // nothing to read.
                tracing::error!(%error, "reading the applied config hash failed");
                None
            }
        },
        None => None,
    }
    // Defensive clamp — the hash is 64 hex chars, but the CP column
    // caps at 128 so never send more.
    .map(|h| h.chars().take(CONFIG_HASH_MAX_CHARS).collect::<String>());
    let mut exporter_health: Vec<ExporterHealthWire> = cfg
        .exporter_health_fetcher
        .as_ref()
        .map(|fetcher| {
            fetcher()
                .into_iter()
                .map(|(name, stats)| ExporterHealthWire::from_stats(name, &stats))
                .collect()
        })
        .unwrap_or_default();
    // Deterministic order — the fetcher hands back a HashMap.
    exporter_health.sort_by(|a, b| a.name.cmp(&b.name));
    // Already (kind, field)-sorted by the supervisor's aggregation.
    let partially_compatible_resources: Vec<PartialCompatWire> = cfg
        .partial_compat_fetcher
        .as_ref()
        .map(|fetcher| fetcher().into_iter().map(PartialCompatWire::from).collect())
        .unwrap_or_default();
    // On a blocking thread: the resolver holds its lock while it applies a
    // configuration.
    let secret_stores = match cfg.secret_status_fetcher.clone() {
        Some(fetcher) => tokio::task::spawn_blocking(move || secret_stores_wire(fetcher()))
            .await
            .inspect_err(|error| tracing::error!(%error, "reading the secret stores' state failed"))
            .ok(),
        None => None,
    };

    let resp = client
        .post(&cfg.url)
        // No bearer header — cp-api authenticates via the peer
        // certificate SAN URI (§9A.7.2).
        .json(&HeartbeatBody {
            dp_id: &cfg.dp_id,
            instance_id: &cfg.instance_id,
            hostname: &cfg.hostname,
            uptime_seconds: uptime,
            version: &aisix_core::HEARTBEAT_VERSION,
            supported_guardrail_kinds: aisix_guardrails::supported_kinds(),
            applied_revision,
            applied_revisions,
            config_hash,
            exporter_health,
            rejected_resources: rejections,
            partially_compatible_resources,
            secret_stores,
        })
        .send()
        .await
        .with_context(|| format!("POST {}", cfg.url))?;

    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!(
            "heartbeat {} returned {} — {}",
            cfg.url,
            status,
            body.trim().chars().take(200).collect::<String>()
        ));
    }
    Ok(())
}

/// Build a reqwest client wired up with the on-disk mTLS bundle: the
/// CA from cp-api as a trust root, plus the DP's client cert + key as
/// the presenting identity. Files are read here (not at config-load
/// time) so an unreadable/rotated bundle surfaces an actionable error
/// at the same place every other heartbeat error does.
pub(crate) fn build_client(mtls: &MtlsBundle) -> anyhow::Result<reqwest::Client> {
    let ca_pem = std::fs::read(&mtls.ca_cert_path)
        .with_context(|| format!("read {}", mtls.ca_cert_path.display()))?;
    let cert_pem = std::fs::read(&mtls.client_cert_path)
        .with_context(|| format!("read {}", mtls.client_cert_path.display()))?;
    let key_pem = std::fs::read(&mtls.client_key_path)
        .with_context(|| format!("read {}", mtls.client_key_path.display()))?;

    let mut ca_pems: Vec<&[u8]> = vec![ca_pem.as_slice()];
    // Operator-supplied extra root (e2e / on-prem). Covers the dp-
    // manager server cert when it's signed by a CA distinct from the
    // cert-manager-issued client-cert CA.
    if let Some(extra) = mtls.extra_ca_pem.as_ref() {
        ca_pems.push(extra.as_slice());
    }

    // Pin HTTP/1.1 for the dp-manager REST calls. dp-manager
    // multiplexes gRPC (kine/etcd, HTTP/2) and the REST surface
    // (/dp/*) on one TLS port via cmux, which routes by the
    // negotiated ALPN protocol. When the observability cloud-sink
    // crates pulled reqwest's `http2` feature into the workspace
    // (Cargo feature unification), this client began advertising `h2`
    // in ALPN, so cmux handed these REST requests to the gRPC handler
    // and every POST failed with "error sending request". Forcing
    // http/1.1 keeps ALPN at `http/1.1` so cmux routes to the REST
    // mux. The etcd/gRPC client is a separate tonic h2 connection and
    // is unaffected.
    aisix_gateway::upstream_tls::client_builder_with_mtls_override(
        &ca_pems,
        &cert_pem,
        &key_pem,
        vec![b"http/1.1".to_vec()],
    )
    .map_err(|e| anyhow::anyhow!(e))?
    .timeout(Duration::from_secs(10))
    .user_agent(format!("aisix-dp/{}", &*aisix_core::BUILD_VERSION))
    .http1_only()
    .build()
    .context("build reqwest client with mTLS")
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgen::{CertificateParams, DistinguishedName, KeyPair, PKCS_ECDSA_P256_SHA256};
    use std::path::Path;
    use wiremock::matchers::{body_string_contains, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    /// Bundle on disk used by the build_client test: generates a real
    /// self-signed CA + leaf so reqwest's PEM parser actually accepts
    /// it. Lives in a TempDir that's dropped at end of test.
    fn write_test_bundle(dir: &Path) -> MtlsBundle {
        // Self-signed CA: subject = issuer = "aisix-test-ca".
        let ca_kp = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).unwrap();
        let mut ca_params = CertificateParams::new(Vec::<String>::new()).unwrap();
        ca_params.distinguished_name = {
            let mut dn = DistinguishedName::new();
            dn.push(rcgen::DnType::CommonName, "aisix-test-ca");
            dn
        };
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        let ca_cert = ca_params.self_signed(&ca_kp).unwrap();

        // Leaf signed by the CA.
        let leaf_kp = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).unwrap();
        let mut leaf_params = CertificateParams::new(vec!["dp-test".to_string()]).unwrap();
        leaf_params.distinguished_name = {
            let mut dn = DistinguishedName::new();
            dn.push(rcgen::DnType::CommonName, "dp-test");
            dn
        };
        let leaf_cert = leaf_params.signed_by(&leaf_kp, &ca_cert, &ca_kp).unwrap();

        let ca_path = dir.join("ca.crt");
        let cert_path = dir.join("client.crt");
        let key_path = dir.join("client.key");
        std::fs::write(&ca_path, ca_cert.pem()).unwrap();
        std::fs::write(&cert_path, leaf_cert.pem()).unwrap();
        std::fs::write(&key_path, leaf_kp.serialize_pem()).unwrap();

        MtlsBundle {
            ca_cert_path: ca_path,
            client_cert_path: cert_path,
            client_key_path: key_path,
            extra_ca_pem: None,
        }
    }

    fn cfg_with_bundle(url: String, mtls: MtlsBundle) -> HeartbeatConfig {
        HeartbeatConfig::sanitised(
            url,
            "dp_test_node_42".into(),
            Duration::from_millis(50),
            mtls,
        )
    }

    /// A scheme-less `managed.cp_base_url` used to produce
    /// `127.0.0.1:7944/dp/heartbeat`, which reqwest rejects when the
    /// request is BUILT — so the beat never left the process and the
    /// only symptom was one WARN per interval, while etcd (which
    /// attaches its own scheme) stayed connected and the console showed
    /// the gateway healthy (AISIX-Cloud#1643).
    ///
    /// The probe is the error kind: a builder error means no request was
    /// ever formed, while any transport error means one was and only the
    /// exchange failed. A peer that accepts and hangs up is what makes
    /// the two distinguishable without standing up a control plane.
    #[tokio::test]
    async fn heartbeat_request_is_built_from_a_scheme_less_cp_base_url() {
        // The listener is HELD for the whole test and answers by
        // closing the connection immediately. Binding a port and
        // dropping it would leave a window in which another process on
        // a busy CI box takes it, and the probe below needs the peer's
        // behaviour to be deterministic, not merely likely.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                drop(stream);
            }
        });
        let file = tempfile::Builder::new().suffix(".yaml").tempfile().unwrap();
        std::fs::write(
            file.path(),
            format!(
                r#"
etcd:
  endpoints: ["http://127.0.0.1:2379"]
  prefix: "/aisix"
proxy:
  addr: "0.0.0.0:3000"
admin:
  addr: "127.0.0.1:3001"
  admin_keys: ["k1"]
managed:
  enabled: true
  cp_base_url: "127.0.0.1:{port}"
"#
            ),
        )
        .unwrap();
        let loaded = aisix_core::Config::load_from_path(Some(file.path())).unwrap();
        let url = heartbeat_url(loaded.managed.cp_base_url.as_deref().unwrap());
        assert_eq!(url, format!("https://127.0.0.1:{port}/dp/heartbeat"));

        let dir = tempfile::tempdir().unwrap();
        let cfg = cfg_with_bundle(url, write_test_bundle(dir.path()));
        let err = send(&plain_client(), &cfg, 0).await.unwrap_err();
        let source = err
            .chain()
            .find_map(|e| e.downcast_ref::<reqwest::Error>())
            .unwrap_or_else(|| panic!("expected a reqwest failure, got: {err:#}"));
        assert!(
            !source.is_builder(),
            "the heartbeat request was never built: {source}"
        );
    }

    fn plain_client() -> reqwest::Client {
        // Plain HTTP client used by the wiremock-based send tests.
        // We don't want to drag the wiremock test through TLS termination
        // — the protocol-level assertions (body shape, HTTP error
        // propagation) are independent of the mTLS handshake.
        reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn send_omits_authorization_header_and_posts_body() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/dp/heartbeat"))
            .and(body_string_contains("\"dp_id\":\"dp_test_node_42\""))
            .and(body_string_contains("\"uptime_seconds\":"))
            // Negative-match the Authorization header below via
            // `received_requests()` since wiremock has no built-in
            // header-absence matcher.
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "ok": true
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let mtls = write_test_bundle(dir.path());
        let c = plain_client();
        send(
            &c,
            &cfg_with_bundle(format!("{}/dp/heartbeat", server.uri()), mtls),
            7,
        )
        .await
        .unwrap();

        // Inspect the recorded request to confirm no Authorization header.
        let received = server.received_requests().await.unwrap();
        let req = received.first().expect("expected one request");
        assert!(
            req.headers.get("authorization").is_none(),
            "v3 heartbeat MUST NOT carry Authorization header (mTLS-only auth)",
        );
    }

    /// #519 B.6 + B.3 + D.2: the heartbeat body always carries the
    /// compiled-in guardrail kinds, the applied etcd revision, and the
    /// per-exporter delivery health (sorted by name).
    #[tokio::test]
    async fn send_includes_guardrail_kinds_revision_and_exporter_health() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/dp/heartbeat"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "ok": true
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let mtls = write_test_bundle(dir.path());
        let cfg = cfg_with_bundle(format!("{}/dp/heartbeat", server.uri()), mtls)
            .with_applied_revision_fetcher(Arc::new(|| 42))
            .with_applied_revisions_fetcher(Arc::new(|| {
                std::collections::BTreeMap::from([("/aisix/e/".to_string(), 41)])
            }))
            .with_exporter_health_fetcher(Arc::new(|| {
                let mut m = std::collections::HashMap::new();
                m.insert(
                    "zeta-exporter".to_string(),
                    aisix_obs::SinkStatsSnapshot {
                        delivered_batches: 3,
                        failed_batches: 1,
                        last_error: Some("HTTP 503: upstream sad".into()),
                        last_failure_unix: Some(1_770_000_000),
                        last_success_unix: Some(1_770_000_100),
                        ..Default::default()
                    },
                );
                m.insert(
                    "alpha-exporter".to_string(),
                    aisix_obs::SinkStatsSnapshot::default(),
                );
                m
            }));
        send(&plain_client(), &cfg, 7).await.unwrap();

        let received = server.received_requests().await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();

        // B.6 — the compiled-in kinds reach the wire verbatim, in order.
        // Compared against the crate that owns the list rather than a copy
        // of it: a second hand-written list here would only freeze whatever
        // the first one says. What the list must CONTAIN is pinned against
        // the schema vocabulary in `aisix_guardrails`.
        assert_eq!(
            body["supported_guardrail_kinds"],
            serde_json::json!(aisix_guardrails::supported_kinds()),
        );

        // B.3 — the fetched applied revision.
        assert_eq!(body["applied_revision"], 42);
        assert_eq!(body["applied_revisions"]["/aisix/e/"], 41);

        // D.2 — both exporters, sorted by name, with the wire fields.
        let health = body["exporter_health"].as_array().unwrap();
        assert_eq!(health.len(), 2);
        assert_eq!(health[0]["name"], "alpha-exporter");
        assert_eq!(health[0]["delivered_batches"], 0);
        assert_eq!(health[0]["last_error"], serde_json::Value::Null);
        assert_eq!(health[1]["name"], "zeta-exporter");
        assert_eq!(health[1]["delivered_batches"], 3);
        assert_eq!(health[1]["failed_batches"], 1);
        assert_eq!(health[1]["last_error"], "HTTP 503: upstream sad");
        assert_eq!(health[1]["last_failure_unix"], 1_770_000_000_i64);
        assert_eq!(health[1]["last_success_unix"], 1_770_000_100_i64);

        // `rejected_resources` keeps its omit-when-empty behavior.
        assert!(
            body.get("rejected_resources").is_none(),
            "empty rejected_resources must stay off the wire",
        );
        // Same for the partially-compatible aggregate: unwired fetcher
        // (or an empty aggregate) keeps the historical body shape.
        assert!(
            body.get("partially_compatible_resources").is_none(),
            "empty partially_compatible_resources must stay off the wire",
        );
    }

    /// #871: a rejection whose key still serves its last known good value
    /// carries the stale-serving instant on every beat; one with nothing
    /// serving omits the field (historical body shape).
    #[tokio::test]
    async fn send_includes_stale_serving_since_on_rejections() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/dp/heartbeat"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "ok": true
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let mtls = write_test_bundle(dir.path());
        let cfg = cfg_with_bundle(format!("{}/dp/heartbeat", server.uri()), mtls)
            .with_rejection_fetcher(Arc::new(|| {
                vec![
                    ConfigRejectionSnapshot {
                        key: "/aisix/models/stale-served".into(),
                        kind: "schema_failed".into(),
                        error: "schema validation failed".into(),
                        timestamp_unix_secs: 1_770_000_100,
                        stale_serving_since_unix_secs: Some(1_770_000_000),
                    },
                    ConfigRejectionSnapshot {
                        key: "/aisix/models/never-loaded".into(),
                        kind: "schema_failed".into(),
                        error: "schema validation failed".into(),
                        timestamp_unix_secs: 1_770_000_100,
                        stale_serving_since_unix_secs: None,
                    },
                ]
            }));
        send(&plain_client(), &cfg, 7).await.unwrap();

        let received = server.received_requests().await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        let rejected = body["rejected_resources"].as_array().unwrap();
        assert_eq!(rejected.len(), 2);
        assert_eq!(
            rejected[0]["stale_serving_since_unix_secs"],
            1_770_000_000_i64,
        );
        assert!(
            rejected[1].get("stale_serving_since_unix_secs").is_none(),
            "a rejection with nothing serving must omit the stale field",
        );
    }

    #[tokio::test]
    async fn send_includes_partially_compatible_resources_when_wired() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/dp/heartbeat"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "ok": true
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let mtls = write_test_bundle(dir.path());
        let cfg = cfg_with_bundle(format!("{}/dp/heartbeat", server.uri()), mtls)
            .with_partial_compat_fetcher(Arc::new(|| {
                vec![
                    PartialCompatEntry {
                        kind: "api_keys".into(),
                        field: "quota_profile".into(),
                        count: 3,
                        resource_ids: vec!["k-1".into(), "k-2".into(), "k-3".into()],
                    },
                    PartialCompatEntry {
                        kind: "models".into(),
                        field: "future_knob".into(),
                        count: 2,
                        resource_ids: Vec::new(),
                    },
                ]
            }));
        send(&plain_client(), &cfg, 7).await.unwrap();

        let received = server.received_requests().await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(
            body["partially_compatible_resources"],
            serde_json::json!([
                {
                    "kind": "api_keys",
                    "field": "quota_profile",
                    "count": 3,
                    "resource_ids": ["k-1", "k-2", "k-3"],
                },
                {"kind": "models", "field": "future_knob", "count": 2},
            ]),
        );
    }

    /// Without fetchers (tests / no supervisor), the new fields still
    /// serialize: revision 0 and an empty exporter_health array.
    #[tokio::test]
    async fn send_defaults_new_fields_without_fetchers() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/dp/heartbeat"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "ok": true
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let mtls = write_test_bundle(dir.path());
        send(
            &plain_client(),
            &cfg_with_bundle(format!("{}/dp/heartbeat", server.uri()), mtls),
            7,
        )
        .await
        .unwrap();

        let received = server.received_requests().await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(body["applied_revision"], 0);
        assert!(body.get("applied_revisions").is_none(), "{body}");
        assert_eq!(body["exporter_health"], serde_json::json!([]));
        assert!(body["supported_guardrail_kinds"]
            .as_array()
            .unwrap()
            .iter()
            .any(|k| k == "keyword"));
        // No config-hash fetcher wired → the field stays off the wire so
        // the legacy body shape is preserved (#774).
        assert!(
            body.get("config_hash").is_none(),
            "config_hash must stay off the wire when no fetcher is wired",
        );
    }

    /// #774: a telemetry-bearing beat carries the supervisor's applied
    /// config hash so cp-api can diff expected-vs-reported config per
    /// node. A normal 64-hex-char hash rides verbatim; an over-long value
    /// is clamped to 128 chars (the cp-api ingestion contract).
    #[tokio::test]
    async fn send_includes_and_clamps_config_hash() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/dp/heartbeat"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "ok": true
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let mtls = write_test_bundle(dir.path());

        // Real-shaped hash (64 hex chars) rides unchanged.
        let hash64 = "a".repeat(64);
        let cfg = cfg_with_bundle(format!("{}/dp/heartbeat", server.uri()), mtls.clone())
            .with_config_hash_fetcher({
                let h = hash64.clone();
                Arc::new(move || Some(h.clone()))
            });
        send(&plain_client(), &cfg, 7).await.unwrap();

        // A pathologically long value is clamped to 128 chars.
        let cfg_long = cfg_with_bundle(format!("{}/dp/heartbeat", server.uri()), mtls)
            .with_config_hash_fetcher(Arc::new(|| Some("b".repeat(300))));
        send(&plain_client(), &cfg_long, 8).await.unwrap();

        let received = server.received_requests().await.unwrap();
        let b0: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(b0["config_hash"], hash64);

        let b1: serde_json::Value = serde_json::from_slice(&received[1].body).unwrap();
        assert_eq!(b1["config_hash"].as_str().unwrap().len(), 128);
        assert_eq!(b1["config_hash"], "b".repeat(128));
    }

    /// A wired fetcher that yields `None` (config not applied yet) still
    /// omits `config_hash` — the CP treats absence and "no hash yet" the
    /// same, and the legacy body shape is preserved.
    #[tokio::test]
    async fn send_omits_config_hash_when_fetcher_yields_none() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/dp/heartbeat"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "ok": true
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let mtls = write_test_bundle(dir.path());
        let cfg = cfg_with_bundle(format!("{}/dp/heartbeat", server.uri()), mtls)
            .with_config_hash_fetcher(Arc::new(|| None));
        send(&plain_client(), &cfg, 7).await.unwrap();

        let received = server.received_requests().await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert!(
            body.get("config_hash").is_none(),
            "a None fetcher result must omit config_hash from the wire",
        );
    }

    /// #592: every heartbeat carries the per-boot instance identity —
    /// stable across ticks of one process, distinct across processes
    /// presenting the same cert bundle (k8s replicas).
    #[tokio::test]
    async fn send_includes_per_boot_instance_identity() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/dp/heartbeat"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "ok": true
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let mtls = write_test_bundle(dir.path());
        let cfg_a = cfg_with_bundle(format!("{}/dp/heartbeat", server.uri()), mtls.clone());
        let cfg_b = cfg_with_bundle(format!("{}/dp/heartbeat", server.uri()), mtls);

        let c = plain_client();
        send(&c, &cfg_a, 1).await.unwrap();
        send(&c, &cfg_a, 2).await.unwrap();
        send(&c, &cfg_b, 1).await.unwrap();

        let received = server.received_requests().await.unwrap();
        let bodies: Vec<serde_json::Value> = received
            .iter()
            .map(|r| serde_json::from_slice(&r.body).unwrap())
            .collect();

        let a0 = bodies[0]["instance_id"].as_str().unwrap();
        uuid::Uuid::parse_str(a0).expect("instance_id must be a UUID");
        assert_eq!(bodies[0]["instance_id"], bodies[1]["instance_id"]);
        assert_ne!(
            bodies[0]["instance_id"], bodies[2]["instance_id"],
            "two configs (≈ two replicas on one cert) must not share an instance_id",
        );

        assert_eq!(
            bodies[0]["hostname"].as_str().unwrap(),
            hostname::get().unwrap().to_string_lossy(),
        );
        // The credential identity stays shared.
        assert_eq!(bodies[0]["dp_id"], bodies[2]["dp_id"]);
    }

    #[tokio::test]
    async fn send_propagates_non_success_body() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/dp/heartbeat"))
            .respond_with(ResponseTemplate::new(404).set_body_json(serde_json::json!({
                "error": {"code": "DP_NOT_FOUND", "message": "no registered DP matches this id"}
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let mtls = write_test_bundle(dir.path());
        let c = plain_client();
        let err = send(
            &c,
            &cfg_with_bundle(format!("{}/dp/heartbeat", server.uri()), mtls),
            7,
        )
        .await
        .unwrap_err();
        let s = format!("{err:#}");
        assert!(s.contains("404"), "expected status in error: {s}");
        assert!(s.contains("DP_NOT_FOUND"), "expected body in error: {s}");
    }

    #[tokio::test]
    async fn run_stops_on_cancel() {
        // Start a server that 200s fast enough that the first tick
        // completes, then cancel and make sure the task exits.
        // Bundle is real but the tick uses plain HTTP wiremock — the
        // mTLS client builder still has to succeed for `run` to enter
        // its loop, which is what this test exercises.
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/dp/heartbeat"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let mtls = write_test_bundle(dir.path());
        let (tx, rx) = watch::channel(false);
        let handle = spawn(
            cfg_with_bundle(format!("{}/dp/heartbeat", server.uri()), mtls),
            rx,
        );

        tokio::time::sleep(Duration::from_millis(150)).await;
        tx.send(true).unwrap();

        // Runs to completion within a small grace window.
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("heartbeat did not stop after cancel")
            .unwrap();
    }

    /// A spinning worker keeps the runtime busy, so the paused clock never
    /// advances and the test hangs rather than reaching its assertion.
    #[tokio::test]
    async fn a_dropped_cancel_sender_leaves_the_heartbeat_running() {
        let server = MockServer::builder().start().await;
        Mock::given(method("POST"))
            .and(path("/dp/heartbeat"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let mtls = write_test_bundle(dir.path());
        let (tx, rx) = watch::channel(false);
        let handle = spawn(
            cfg_with_bundle(format!("{}/dp/heartbeat", server.uri()), mtls),
            rx,
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while server
            .received_requests()
            .await
            .unwrap_or_default()
            .is_empty()
        {
            assert!(Instant::now() < deadline, "the first beat never arrived");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        tokio::time::pause();
        drop(tx);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!handle.is_finished());

        tokio::time::resume();
        let deadline = Instant::now() + Duration::from_secs(15);
        while server.received_requests().await.unwrap_or_default().len() < 2 {
            assert!(
                Instant::now() < deadline,
                "no beat after the sender was dropped"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        handle.abort();
    }

    #[test]
    fn secret_stores_are_capped_with_the_failing_ones_first() {
        let store = |name: String, referenced| aisix_secrets::StoreStatus {
            id: Some(format!("id-{name}")),
            name,
            referenced,
            last_success: None,
            last_error: None,
        };
        let mut stores: Vec<_> = (0..300).map(|n| store(format!("a{n:03}"), true)).collect();
        stores.extend((0..20).map(|n| store(format!("z{n:02}"), true)));
        let failing = |store: &str, n: usize| FailingReference {
            store: store.into(),
            kind: "provider_keys",
            id: format!("{n:03}"),
            field: "f".repeat(300),
            class: aisix_core::models::SecretErrorClass::Timeout,
            message: "é".repeat(300),
            in_use_since: None,
        };
        let failing = (0..20)
            .flat_map(|s| (0..60).map(move |n| (format!("z{s:02}"), n)))
            .map(|(store, n)| failing(&store, n))
            .collect();
        let wire = secret_stores_wire(SecretStatus { stores, failing });
        assert_eq!(wire.len(), MAX_SECRET_STORES);
        assert!(wire[..20]
            .iter()
            .all(|s| s.state == SecretStoreState::Error && s.failing_count == 60));
        let listed: Vec<_> = wire.iter().map(|s| s.failing_references.len()).collect();
        assert_eq!(listed[..12], [50, 50, 50, 50, 50, 6, 0, 0, 0, 0, 0, 0]);
        let first = &wire[0].failing_references[0];
        assert_eq!(first.field, "f".repeat(200));
        assert_eq!(first.error, "é".repeat(100));
    }

    /// Every list at its caps, in text whose characters take four bytes.
    #[test]
    fn a_full_beat_is_one_the_control_plane_takes() {
        let uuid = |n: usize| format!("00000000-0000-4000-8000-{n:012}");
        let text = |chars| "\u{1f512}".repeat(chars);
        let rejected_resources = (0..aisix_core::config_status::MAX_CONFIG_REJECTIONS
            + aisix_core::config_status::MAX_CONFIG_UNKNOWN_KINDS)
            .map(|n| RejectedResourceWire {
                key: format!("/aisix/{}/observability_exporters/{}", uuid(0), uuid(n)),
                kind: "schema_failed".into(),
                error: text(256),
                timestamp_unix_secs: 1_800_000_000,
                stale_serving_since_unix_secs: Some(1_800_000_000),
            })
            .collect();
        let rows: Vec<_> = (0..1024)
            .map(|n| aisix_etcd::loader::PartialCompatRow {
                key: String::new(),
                kind: format!("observability_exporters{}", n % 5),
                id: uuid(n),
                fields: (0..20)
                    .map(|f| format!("config.some_new_setting_{f}"))
                    .collect(),
            })
            .collect();
        let partial = aisix_etcd::loader::aggregate_partial_compat(&rows);
        let listed: usize = partial.iter().map(|entry| entry.resource_ids.len()).sum();
        assert_eq!(listed, 2048);

        let class = aisix_core::models::SecretErrorClass::InvalidReference;
        let name = |n: usize| format!("{n:063}");
        let now = SystemTime::now();
        let status = SecretStatus {
            stores: (0..MAX_SECRET_STORES)
                .map(|n| aisix_secrets::StoreStatus {
                    id: Some(uuid(n)),
                    name: name(n),
                    referenced: true,
                    last_success: Some(now),
                    last_error: Some(aisix_secrets::StoreError {
                        at: now,
                        class,
                        message: text(256),
                    }),
                })
                .collect(),
            failing: (0..MAX_FAILING_REFERENCES)
                .map(|n| FailingReference {
                    store: name(n / MAX_FAILING_REFERENCES_PER_STORE),
                    kind: "observability_exporters",
                    id: uuid(n),
                    field: text(256),
                    class,
                    message: text(256),
                    in_use_since: Some(now),
                })
                .collect(),
        };
        let secret_stores = secret_stores_wire(status);
        let references = |s: &SecretStoreWire| s.failing_references.len();
        assert_eq!(secret_stores.len(), MAX_SECRET_STORES);
        assert_eq!(
            secret_stores.iter().map(references).sum::<usize>(),
            MAX_FAILING_REFERENCES
        );
        let body = HeartbeatBody {
            dp_id: &uuid(1),
            instance_id: &uuid(2),
            hostname: &"h".repeat(253),
            uptime_seconds: i64::MAX,
            version: &aisix_core::HEARTBEAT_VERSION,
            supported_guardrail_kinds: aisix_guardrails::supported_kinds(),
            applied_revision: i64::MAX,
            applied_revisions: Default::default(),
            config_hash: Some("a".repeat(CONFIG_HASH_MAX_CHARS)),
            exporter_health: Vec::new(),
            rejected_resources,
            partially_compatible_resources: partial.into_iter().map(Into::into).collect(),
            secret_stores: Some(secret_stores),
        };
        let length = serde_json::to_vec(&body).unwrap().len();
        assert!(length < 1 << 20, "{length}");
    }

    #[test]
    fn sanitised_interval_clamps_extremes() {
        let dir = tempfile::tempdir().unwrap();
        let mtls = write_test_bundle(dir.path());
        let a = HeartbeatConfig::sanitised(
            "http://x".into(),
            "id".into(),
            Duration::from_millis(10),
            mtls.clone(),
        );
        assert_eq!(a.interval, Duration::from_secs(5));

        let b = HeartbeatConfig::sanitised(
            "http://x".into(),
            "id".into(),
            Duration::from_secs(86_400),
            mtls.clone(),
        );
        assert_eq!(b.interval, Duration::from_secs(300));

        let c = HeartbeatConfig::sanitised(
            "http://x".into(),
            "id".into(),
            Duration::from_secs(30),
            mtls,
        );
        assert_eq!(c.interval, Duration::from_secs(30));
    }

    #[test]
    fn build_client_loads_real_mtls_bundle() {
        let dir = tempfile::tempdir().unwrap();
        let mtls = write_test_bundle(dir.path());
        let _client = build_client(&mtls).expect("build_client should succeed with valid bundle");
    }

    #[test]
    fn build_client_surfaces_missing_files() {
        let mtls = MtlsBundle {
            ca_cert_path: "/definitely/missing/ca.crt".into(),
            client_cert_path: "/definitely/missing/client.crt".into(),
            client_key_path: "/definitely/missing/client.key".into(),
            extra_ca_pem: None,
        };
        let err = build_client(&mtls).unwrap_err();
        // The error must mention which file was missing — operators
        // should not have to diff config against filesystem state.
        assert!(
            err.to_string().contains("ca.crt"),
            "unexpected error: {err}"
        );
    }

    /// Regression: PEM files from dashboard deploy scripts may lack a
    /// trailing newline. Without the separator fix, key + cert merge
    /// into `-----END EC PRIVATE KEY----------BEGIN CERTIFICATE-----`
    /// and reqwest's PEM parser rejects the blob.
    #[test]
    fn build_client_works_without_trailing_newlines() {
        let dir = tempfile::tempdir().unwrap();

        let ca_kp = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).unwrap();
        let mut ca_params = CertificateParams::new(Vec::<String>::new()).unwrap();
        ca_params.distinguished_name = {
            let mut dn = DistinguishedName::new();
            dn.push(rcgen::DnType::CommonName, "aisix-test-ca");
            dn
        };
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        let ca_cert = ca_params.self_signed(&ca_kp).unwrap();

        let leaf_kp = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).unwrap();
        let mut leaf_params = CertificateParams::new(vec!["dp-test".to_string()]).unwrap();
        leaf_params.distinguished_name = {
            let mut dn = DistinguishedName::new();
            dn.push(rcgen::DnType::CommonName, "dp-test");
            dn
        };
        let leaf_cert = leaf_params.signed_by(&leaf_kp, &ca_cert, &ca_kp).unwrap();

        let ca_path = dir.path().join("ca.crt");
        let cert_path = dir.path().join("client.crt");
        let key_path = dir.path().join("client.key");
        // Strip trailing newlines to mimic dashboard-generated PEMs.
        std::fs::write(&ca_path, ca_cert.pem().trim_end()).unwrap();
        std::fs::write(&cert_path, leaf_cert.pem().trim_end()).unwrap();
        std::fs::write(&key_path, leaf_kp.serialize_pem().trim_end()).unwrap();

        let mtls = MtlsBundle {
            ca_cert_path: ca_path,
            client_cert_path: cert_path,
            client_key_path: key_path,
            extra_ca_pem: None,
        };
        build_client(&mtls).expect("build_client must tolerate PEM without trailing newline");
    }

    #[tokio::test]
    async fn a_failed_heartbeat_logs_its_cause() {
        let dir = tempfile::tempdir().unwrap();
        let url = "http://127.0.0.1:1/dp/heartbeat".to_string();
        let cfg = cfg_with_bundle(url, write_test_bundle(dir.path()));
        let (_keep, mut cancel) = watch::channel(false);
        // The first tick fires at once; `run` never returns on its own.
        let (_, logged) = crate::dp_store::test_logs::capture_logs(tokio::time::timeout(
            Duration::from_secs(3),
            run(cfg, &mut cancel),
        ))
        .await;
        assert!(logged.contains("heartbeat failed"), "{logged}");
        assert!(logged.to_lowercase().contains("refused"), "{logged}");
    }
}
