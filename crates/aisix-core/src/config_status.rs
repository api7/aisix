//! Load-observability state for the data plane's configuration source.
//!
//! Answers one operator question — *did my configuration take effect, and
//! if not, why?* — for both load paths the gateway supports:
//!
//! - the **etcd** watch source, and
//! - the standalone **file** source (`resources_file`), which runs through
//!   the same supervisor as rows read from the file.
//!
//! [`ConfigStatus`] is a cheap-to-clone shared handle the load paths update
//! as they observe and apply snapshots. It is read by the non-admin
//! metrics/status listener to serve `GET /status/config`, `GET /status/ready`,
//! and the `aisix_config_*` Prometheus series.
//!
//! The supervisor supplies loader observations for both. Runtime
//! builders may add rejections for rows that passed the lenient loader but
//! could not materialise; those are retained independently so a subsequent
//! loader observation cannot erase a still-broken runtime row.
//!
//! ## Reported state
//!
//! [`ConfigState`] is server-derived from the last observed and applied
//! snapshots (see [`ConfigStatusInner::derive_state`]).
//!
//! ## Hash definition
//!
//! `source_hash` and `config_hash` are deterministic and reproducible by a
//! caller that knows what it wrote:
//!
//! `sha256` over the entries, each rendered as
//! `key '\0' canonical_json_value '\n'`, concatenated in ascending key
//! order. `canonical_json_value` recursively sorts object keys and drops
//! insignificant whitespace ([`canonical_json`]); a value that is not JSON
//! is hashed as its raw bytes. `source_hash` covers every entry the DP has
//! observed from etcd — full snapshots and live watch events alike,
//! including rejected writes. `config_hash` covers the bytes each key
//! actually *serves*: the observed bytes for accepted keys, the pinned
//! last-known-good bytes for keys serving stale (#871, see
//! `serving_stale_since` on `rejected[]`), and nothing for a rejected key
//! with no last good. When everything is accepted the two hashes are
//! equal; a rejection makes them diverge, with `rejected[]` (or, for a
//! `kind` segment this build does not know, `unknown_kinds[]`) as the
//! authoritative per-resource explanation. A row rejected later by a
//! runtime builder is removed from the reported count, unless its last
//! good version still serves, and derives a stable effective hash from
//! that loader hash plus the sorted rejected identities; this keeps the
//! source/applied hashes divergent without retaining a second copy of
//! every source document in the status handle. A resources file is hashed
//! the same way, over the rows it is read as.

use chrono::{DateTime, SecondsFormat, Utc};
use ring::digest::{Context, SHA256};
use serde::Serialize;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::watch;

/// Maximum number of source + runtime rejection details retained for status
/// and heartbeat reporting. Aggregate counts and the runtime identity digest
/// still cover every rejection.
pub const MAX_CONFIG_REJECTIONS: usize = 256;

/// Maximum unknown-kind details retained, in its own budget so a newer
/// control plane's forward-compatible volume can never evict a real
/// rejection from [`MAX_CONFIG_REJECTIONS`] — a single new resource kind
/// can account for one row per model in the environment.
pub const MAX_CONFIG_UNKNOWN_KINDS: usize = 256;

/// The loader's `RejectionKind::UnknownKind` rendered snake_case: the key
/// named a `kind` segment this build does not know.
///
/// This is forward compatibility, not a load failure. Under the supported
/// upgrade order the control plane upgrades first, and a new resource kind
/// is a free change — every gateway in the field then reports the key as an
/// unknown kind until it is upgraded, while serving, readiness and later
/// configuration updates are unaffected. Such rows are therefore reported
/// apart from real rejections: `unknown_kinds[]` rather than `rejected[]`,
/// their own gauge rather than `aisix_config_rejected_resources`, and they
/// never flip `last_reload.successful` (issue #1207). What does NOT change
/// is the heartbeat: [`ConfigStatus::rejection_snapshots`] keeps reporting
/// them to the control plane, which filters them by this same reason.
const UNKNOWN_KIND_ERROR_KIND: &str = "unknown_kind";

const MAX_REJECTION_ERROR_CHARS: usize = 256;

/// Which source the data plane reads configuration from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    Etcd,
    File,
}

impl SourceKind {
    fn is_etcd(self) -> bool {
        matches!(self, SourceKind::Etcd)
    }
}

/// Server-derived configuration state reported by `GET /status/config`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigState {
    /// Applied config matches the latest observed snapshot and nothing was
    /// rejected. Rows of a kind this build does not know are reported in
    /// `unknown_kinds[]` and do not disturb this state (issue #1207).
    Synced,
    /// Applied config is serving, but the latest snapshot carried entries the
    /// gateway rejected.
    Degraded,
    /// The latest observed snapshot was wholly rejected; the gateway is
    /// serving the last-good snapshot (or nothing usable from the latest).
    OutOfSync,
    /// A valid configuration was applied but it holds zero resources.
    Empty,
    /// No valid configuration has ever been applied this boot.
    NeverLoaded,
}

/// Coarse reason bucket for `aisix_config_reload_failures_total{reason}`.
///
/// Deliberately low-cardinality — the per-resource detail lives in
/// `rejected[]`, this is the aggregate "why did a reload not fully succeed".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReloadReason {
    /// The source could not be fetched (etcd unreachable, file unreadable).
    Fetch,
    /// The source was fetched but could not be parsed (non-JSON value, bad
    /// YAML).
    Parse,
    /// The source parsed but a resource failed schema / shape / reference
    /// validation.
    Validate,
}

impl ReloadReason {
    pub fn as_str(self) -> &'static str {
        match self {
            ReloadReason::Fetch => "fetch",
            ReloadReason::Parse => "parse",
            ReloadReason::Validate => "validate",
        }
    }

    /// Map a rejected entry's `last_error_kind` (the loader's `RejectionKind`
    /// rendered snake_case, or a file classification) to a coarse reason.
    ///
    /// `fetch` is a source that could not be read and `non_json` the only
    /// source-format ("parse") kind; every other resource-level rejection is a shape/identity ("validate") failure.
    pub fn from_error_kind(last_error_kind: &str) -> Self {
        match last_error_kind {
            "fetch" => ReloadReason::Fetch,
            "non_json" => ReloadReason::Parse,
            _ => ReloadReason::Validate,
        }
    }
}

/// A resource the gateway rejected, as reported on the wire. Field names
/// match the control plane's `rejected_resources` surface so an operator sees
/// the same vocabulary on both planes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RejectedResource {
    /// Plural resource kind (`models`, `provider_keys`, …); empty when the
    /// source identifier could not be parsed into `kind`/`id`.
    pub resource_kind: String,
    /// Resource id; empty when unparseable.
    pub resource_id: String,
    /// Snake-case failure kind: `bad_key | non_json | schema_failed |
    /// parse_failed` for etcd; a file classification otherwise. `unknown_kind`
    /// is deliberately absent — those rows are reported in
    /// [`ConfigStatusView::unknown_kinds`] instead, and reach the control
    /// plane through [`ConfigRejectionSnapshot`], which does carry them.
    pub last_error_kind: String,
    /// Human-readable error message. Schema-validation messages are
    /// credential-masked at the schema layer (instance values redacted before
    /// they reach this buffer); parse / decode / key messages are positional
    /// and carry no instance values.
    pub last_error: String,
    /// RFC3339 UTC timestamp the rejection was first observed this boot.
    pub first_seen_at: String,
    /// RFC3339 UTC timestamp the rejection was most recently observed.
    pub last_seen_at: String,
    /// RFC3339 UTC timestamp since when this resource has been serving its
    /// last known good value instead of the rejected bytes (issue #871).
    /// Absent when nothing is serving for this resource — the row either
    /// never loaded successfully or its retention was dropped.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub serving_stale_since: Option<String>,
    /// Seconds elapsed since `serving_stale_since`, recomputed on every
    /// read so the staleness age is reported every cycle. Absent together
    /// with `serving_stale_since`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub serving_stale_age_seconds: Option<u64>,
}

/// One resource whose `kind` segment this build does not know, as reported
/// on the wire under `unknown_kinds[]`. Not a rejection: nothing an operator
/// can fix, and nothing that means the last reload failed — see
/// [`UNKNOWN_KIND_ERROR_KIND`].
///
/// Deliberately narrower than [`RejectedResource`]: `last_error_kind` is
/// implied by the field, and `serving_stale_since` can never apply because a
/// kind this build does not know has never had a value that served.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UnknownKindResource {
    /// Plural resource kind as written in the key (`pricing`, …).
    pub resource_kind: String,
    /// Resource id; empty when the key was unparseable.
    pub resource_id: String,
    /// Human-readable explanation from the load path.
    pub last_error: String,
    /// RFC3339 UTC timestamp the row was first observed this boot.
    pub first_seen_at: String,
    /// RFC3339 UTC timestamp the row was most recently observed.
    pub last_seen_at: String,
}

/// One rejected entry handed to [`ConfigStatus`] by a load path. `identity`
/// (the etcd key or file scope) is the stable merge key used to preserve
/// `first_seen_at` across reloads; it is never serialized.
#[derive(Debug, Clone)]
pub struct IncomingRejection {
    pub identity: String,
    pub resource_kind: String,
    pub resource_id: String,
    pub last_error_kind: String,
    pub last_error: String,
    pub seen_at: DateTime<Utc>,
    /// When set, the resource is still serving its last known good value
    /// (pinned before this rejection) and this is the instant that stale
    /// serving began (#871). `None` means nothing serves for this row.
    pub serving_stale_since: Option<DateTime<Utc>>,
}

/// A retained rejection snapshot for consumers outside the status HTTP
/// surface, notably the managed-mode heartbeat.
///
/// `key` is the load path's stable identity. Loader rejections use the source
/// key; runtime builders use a synthetic, stable identity for the row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigRejectionSnapshot {
    pub key: String,
    pub kind: String,
    pub error: String,
    pub timestamp_unix_secs: u64,
    pub stale_serving_since_unix_secs: Option<u64>,
}

/// One partially compatible observation, aggregated per (kind, field):
/// `count` resources of `resource_kind` are currently served with `field`
/// ignored because this gateway version does not know it — a field the
/// control plane added after this build, or one this build retired after
/// the control plane; the two are indistinguishable from here (issue
/// #871, AISIX-Cloud#1435). Shown next to
/// `rejected[]` on `GET /status/config` so a matching `config_hash` can
/// never silently hide that enforcement differs from the stored
/// documents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PartialCompatResource {
    /// Plural resource kind (`api_keys`, `provider_keys`, …).
    pub resource_kind: String,
    /// Dotted path of the ignored field inside the document, with array
    /// indices normalized to `[]` (e.g. `routing.targets[].priority`).
    pub field: String,
    /// Number of served resources of this kind carrying this field.
    pub count: usize,
    /// Ids of those resources, sorted. Capped, so it can be shorter than
    /// `count`; omitted when the caps left no room for any.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub resource_ids: Vec<String>,
}

/// A configuration digest, computed the first time something reports it.
///
/// Hashing is proportional to the whole configuration, not to the change
/// that triggered the apply, so a gateway under a stream of small writes
/// spends most of an apply re-digesting rows nothing touched — 44% of the
/// apply thread's CPU at 53k api_keys and 14 writes a second. Nothing on
/// the request path reads a digest: it reaches `GET /status/config`, the
/// `aisix_config_hash_info` series and the heartbeat, all of which run at
/// their own cadence and are happy to pay for it there. So an apply hands
/// over the *means* to compute the digest and the identity of the bytes it
/// would cover, and the first reader after that apply computes it once.
///
/// `version` identifies those bytes: two values with the same `version`
/// digest the same input, which is what lets [`ConfigStatus`] decide
/// whether the applied configuration changed without resolving either
/// side. It is NOT a digest and never reaches the wire.
///
/// Resolution runs on a background-priority thread ([`crate::run_demoted`])
/// because it is the same whole-configuration work an apply was demoted
/// for; a caller inside an async runtime must therefore reach it from a
/// blocking context.
#[derive(Clone)]
pub struct LazyHash {
    version: u64,
    inner: Arc<LazyHashInner>,
}

struct LazyHashInner {
    compute: Box<dyn Fn() -> String + Send + Sync>,
    value: OnceLock<String>,
}

impl LazyHash {
    /// A digest that will be computed by `compute` on first report.
    ///
    /// `version` must change whenever the bytes `compute` would digest
    /// change. The converse is owed only as far as the producer can give
    /// it without digesting them: `apply_seq` keys on this, so a version
    /// that moves where the digest would not costs an extra advance,
    /// while one that fails to move loses an apply entirely.
    pub fn deferred(version: u64, compute: impl Fn() -> String + Send + Sync + 'static) -> Self {
        Self {
            version,
            inner: Arc::new(LazyHashInner {
                compute: Box::new(compute),
                value: OnceLock::new(),
            }),
        }
    }

    /// The same digest under a different identity.
    ///
    /// Two surfaces can report one digest and still disagree about when
    /// it counts as having changed — the observed configuration and the
    /// served one are the same bytes until something is rejected. This
    /// shares the value, so reporting both costs one computation.
    pub fn rekeyed(&self, version: u64) -> Self {
        Self {
            version,
            inner: Arc::clone(&self.inner),
        }
    }

    /// A digest already in hand (tests).
    pub fn ready(value: impl Into<String>) -> Self {
        let value = value.into();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        value.hash(&mut hasher);
        let version = hasher.finish();
        let cell = OnceLock::new();
        let _ = cell.set(value);
        Self {
            version,
            inner: Arc::new(LazyHashInner {
                compute: Box::new(|| unreachable!("a ready digest is never computed")),
                value: cell,
            }),
        }
    }

    /// Identity of the bytes this digest covers.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// The digest, computed once per [`LazyHash`] and shared by every
    /// later reader of the same one.
    pub fn get(&self) -> String {
        if let Some(value) = self.inner.value.get() {
            return value.clone();
        }
        self.inner
            .value
            .get_or_init(|| crate::run_demoted("config-hash", || (self.inner.compute)()))
            .clone()
    }
}

/// The applied digest as the status handle holds it: the served-bytes
/// digest, plus the identities of rows a runtime builder rejected folded
/// over it.
///
/// It exists so a reader can take it out from under the status lock and
/// resolve it outside: `/readyz`, every configuration apply and the
/// heartbeat take that lock, and the digest underneath is computed on a
/// background-priority thread that a saturated core may keep waiting.
#[derive(Debug, Clone)]
struct EffectiveHash {
    base: LazyHash,
    runtime_rejections: Option<String>,
}

impl EffectiveHash {
    fn get(&self) -> String {
        let base = self.base.get();
        let Some(identity_hash) = self.runtime_rejections.as_ref() else {
            return base;
        };
        let mut hasher = Context::new(&SHA256);
        hasher.update(b"aisix-runtime-filtered-v1\0");
        hasher.update(base.as_bytes());
        hasher.update(&[0u8]);
        hasher.update(identity_hash.as_bytes());
        hex(hasher.finish().as_ref())
    }
}

impl<T: Into<String>> From<T> for LazyHash {
    fn from(value: T) -> Self {
        Self::ready(value)
    }
}

impl std::fmt::Debug for LazyHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyHash")
            .field("version", &self.version)
            .field("resolved", &self.inner.value.get())
            .finish()
    }
}

/// The result of a snapshot the gateway actually applied (served).
#[derive(Debug, Clone)]
pub struct AppliedSnapshot {
    /// Hash of the accepted (served) entry set.
    pub config_hash: LazyHash,
    /// etcd revision the applied snapshot reflects; `None` in file mode.
    pub revision: Option<i64>,
    /// Per-kind counts of served resources.
    pub resource_counts: BTreeMap<String, usize>,
}

/// A completed load observation handed to [`ConfigStatus::record_load`].
#[derive(Debug, Clone)]
pub struct LoadObservation {
    /// Hash of the full raw snapshot observed from the source.
    pub source_hash: LazyHash,
    /// etcd revision the observed snapshot reflects; `None` in file mode.
    pub observed_revision: Option<i64>,
    /// The applied snapshot, when this load produced/kept a served snapshot.
    /// `None` only when a reload was wholly rejected and the last-good
    /// snapshot is retained — the caller then sets
    /// [`Self::wholly_rejected`].
    pub applied: Option<AppliedSnapshot>,
    /// Rejected entries observed in this snapshot.
    pub rejected: Vec<IncomingRejection>,
    /// Partially compatible observations for the served snapshot,
    /// aggregated per (kind, field). Replaces the previous set wholesale.
    pub partially_compatible: Vec<PartialCompatResource>,
    /// Served resources per kind that carry at least one ignored field.
    /// Row-based (a resource with two unknown fields counts once), for
    /// the `aisix_config_partially_compatible_resources` gauge.
    pub partially_compatible_rows_by_kind: BTreeMap<String, usize>,
    /// Served resources per kind whose latest source bytes are rejected
    /// and whose last known good value serves instead (#871), for the
    /// `aisix_config_stale_served_resources` gauge. The per-resource
    /// detail (which row, since when) rides on `rejected[]`.
    pub stale_served_rows_by_kind: BTreeMap<String, usize>,
    /// Whether this load counts as a config reload for
    /// `aisix_config_reloads_total` (full (re)syncs and file loads do;
    /// incremental etcd events do not).
    pub is_reload: bool,
    /// True when the latest observed snapshot was rejected as a whole and the
    /// gateway kept serving a previous snapshot.
    pub wholly_rejected: bool,
}

/// Cheap-to-clone shared handle to the config load state.
#[derive(Debug, Clone)]
pub struct ConfigStatus {
    inner: Arc<Mutex<ConfigStatusInner>>,
    /// Level-triggered mirror of `inner.ever_applied`, so the boot path can
    /// *await* the first apply instead of polling [`Self::is_ready`].
    /// A `watch` rather than a `Notify` deliberately: a waiter that arrives
    /// after the first apply resolves immediately instead of hanging on a
    /// notification that already fired.
    ever_applied_tx: Arc<watch::Sender<bool>>,
}

#[derive(Debug)]
struct RetainedRejection {
    resource_kind: String,
    resource_id: String,
    last_error_kind: String,
    last_error: String,
    first_seen_at: DateTime<Utc>,
    last_seen_at: DateTime<Utc>,
    serving_stale_since: Option<DateTime<Utc>>,
}

#[derive(Debug)]
struct ConfigStatusInner {
    source_kind: SourceKind,

    // Observed (latest raw snapshot seen from the source).
    connected: bool,
    observed_revision: Option<i64>,
    source_hash: Option<LazyHash>,
    observed_at: Option<DateTime<Utc>>,

    // Applied (last snapshot actually served).
    ever_applied: bool,
    config_hash: Option<LazyHash>,
    applied_revision: Option<i64>,
    applied_at: Option<DateTime<Utc>>,
    apply_seq: u64,
    resource_counts: BTreeMap<String, usize>,

    // Latest observed snapshot rejected as a whole (last-good retained).
    latest_wholly_rejected: bool,

    // Reload signals.
    last_reload_successful: bool,
    last_reload_at: Option<DateTime<Utc>>,
    last_reload_success_at: Option<DateTime<Utc>>,

    // Sticky failure (until next boot).
    last_failure: Option<StickyFailure>,

    // Retained rejections, keyed by source identity to keep first_seen stable.
    rejected: BTreeMap<String, RetainedRejection>,
    rejected_counts: BTreeMap<String, usize>,

    // Rows whose `kind` segment this build does not know, kept apart from
    // the rejections above on both budget and classification
    // (UNKNOWN_KIND_ERROR_KIND). Same identity keying, same replace-wholesale
    // lifecycle as `rejected`.
    unknown_kind: BTreeMap<String, RetainedRejection>,
    unknown_kind_counts: BTreeMap<String, usize>,

    // Rows accepted by the loader but rejected by a runtime builder. Kept
    // separate because `record_load` replaces only the loader's observation;
    // a watch event unrelated to the broken row must not clear its signal.
    build_rejected: BTreeMap<String, RetainedRejection>,
    build_rejected_counts: BTreeMap<String, usize>,
    /// The part of `build_rejected_counts` whose last good version serves.
    build_stale_served_counts: BTreeMap<String, usize>,
    build_rejected_identity_hash: Option<String>,
    // What a runtime builder found in a snapshot that is about to be
    // published; the `record_load` of that snapshot puts it in effect.
    staged_build_rejections: Option<Vec<IncomingRejection>>,

    // Partially compatible observations for the served snapshot (#871).
    // Replaced wholesale on every load; the load paths own the retention.
    partially_compatible: Vec<PartialCompatResource>,
    partially_compatible_rows_by_kind: BTreeMap<String, usize>,

    // Rows serving their last known good value (#871), per kind. Replaced
    // wholesale on every load, like the partially-compatible state.
    stale_served_rows_by_kind: BTreeMap<String, usize>,

    // Metric counters.
    reloads_total: u64,
    reload_failures: BTreeMap<&'static str, u64>,
}

#[derive(Debug, Clone)]
struct StickyFailure {
    at: DateTime<Utc>,
    last_error_kind: String,
    last_error: String,
}

impl ConfigStatus {
    /// Construct a status handle for a source. Starts in `never_loaded`.
    pub fn new(source_kind: SourceKind) -> Self {
        Self {
            ever_applied_tx: Arc::new(watch::channel(false).0),
            inner: Arc::new(Mutex::new(ConfigStatusInner {
                source_kind,
                connected: false,
                observed_revision: None,
                source_hash: None,
                observed_at: None,
                ever_applied: false,
                config_hash: None,
                applied_revision: None,
                applied_at: None,
                apply_seq: 0,
                resource_counts: BTreeMap::new(),
                latest_wholly_rejected: false,
                last_reload_successful: false,
                last_reload_at: None,
                last_reload_success_at: None,
                last_failure: None,
                rejected: BTreeMap::new(),
                rejected_counts: BTreeMap::new(),
                unknown_kind: BTreeMap::new(),
                unknown_kind_counts: BTreeMap::new(),
                build_rejected: BTreeMap::new(),
                build_rejected_counts: BTreeMap::new(),
                build_stale_served_counts: BTreeMap::new(),
                build_rejected_identity_hash: None,
                staged_build_rejections: None,
                partially_compatible: Vec::new(),
                partially_compatible_rows_by_kind: BTreeMap::new(),
                stale_served_rows_by_kind: BTreeMap::new(),
                reloads_total: 0,
                reload_failures: BTreeMap::new(),
            })),
        }
    }

    /// Record a completed load observation. Idempotent enough to be called
    /// on every apply: `apply_seq` and `applied_at` only advance when the
    /// applied `config_hash` changes.
    pub fn record_load(&self, obs: LoadObservation) {
        let now = Utc::now();
        let mut inner = self.inner.lock().unwrap();
        let previous_effective_version = inner.effective_config_version();
        let was_applied = inner.ever_applied;

        inner.connected = true;
        inner.observed_at = Some(now);
        inner.source_hash = Some(obs.source_hash);
        inner.observed_revision = obs.observed_revision;
        inner.latest_wholly_rejected = obs.wholly_rejected;

        if let Some(staged) = inner.staged_build_rejections.take() {
            inner.replace_build_rejections(staged);
        }

        let applied_now = obs.applied.is_some();
        if let Some(applied) = obs.applied {
            if !was_applied {
                // Open the boot-time proxy-listener gate. Sending under the
                // inner lock is safe: waiters are woken, not run inline.
                self.ever_applied_tx.send_replace(true);
            }
            inner.ever_applied = true;
            inner.config_hash = Some(applied.config_hash);
            inner.applied_revision = applied.revision;
            inner.resource_counts = applied.resource_counts;
        }

        // Keep aggregate state for every rejection while retaining only a
        // bounded detail set for unauthenticated status and heartbeat output.
        // Unknown kinds are split out first: they are forward compatibility,
        // so they contribute to neither the rejection counts, the reload
        // reasons, nor the sticky failure (see UNKNOWN_KIND_ERROR_KIND).
        let mut all_rejected = BTreeMap::new();
        let mut all_unknown_kind = BTreeMap::new();
        for rejection in obs.rejected {
            if rejection.last_error_kind == UNKNOWN_KIND_ERROR_KIND {
                all_unknown_kind.insert(rejection.identity.clone(), rejection);
            } else {
                all_rejected.insert(rejection.identity.clone(), rejection);
            }
        }
        let mut rejected_counts = BTreeMap::new();
        for rejection in all_rejected.values() {
            *rejected_counts
                .entry(rejection.resource_kind.clone())
                .or_insert(0) += 1;
        }
        let mut unknown_kind_counts = BTreeMap::new();
        for row in all_unknown_kind.values() {
            *unknown_kind_counts
                .entry(row.resource_kind.clone())
                .or_insert(0) += 1;
        }
        let reload_reasons: BTreeMap<&'static str, ()> = all_rejected
            .values()
            .map(|r| {
                (
                    ReloadReason::from_error_kind(&r.last_error_kind).as_str(),
                    (),
                )
            })
            .collect();

        // Merge details, preserving first_seen for identities still present.
        let mut merged: BTreeMap<String, RetainedRejection> = BTreeMap::new();
        for (identity, r) in all_rejected.into_iter().take(MAX_CONFIG_REJECTIONS) {
            let first_seen_at = inner
                .rejected
                .get(&identity)
                .map(|prev| prev.first_seen_at)
                .unwrap_or(r.seen_at);
            merged.insert(
                identity,
                RetainedRejection {
                    resource_kind: r.resource_kind,
                    resource_id: r.resource_id,
                    last_error_kind: r.last_error_kind,
                    last_error: bounded_rejection_error(r.last_error),
                    first_seen_at,
                    last_seen_at: r.seen_at,
                    serving_stale_since: r.serving_stale_since,
                },
            );
        }
        inner.rejected = merged;
        inner.rejected_counts = rejected_counts;

        let mut merged_unknown: BTreeMap<String, RetainedRejection> = BTreeMap::new();
        for (identity, r) in all_unknown_kind.into_iter().take(MAX_CONFIG_UNKNOWN_KINDS) {
            let first_seen_at = inner
                .unknown_kind
                .get(&identity)
                .map(|prev| prev.first_seen_at)
                .unwrap_or(r.seen_at);
            merged_unknown.insert(
                identity,
                RetainedRejection {
                    resource_kind: r.resource_kind,
                    resource_id: r.resource_id,
                    last_error_kind: r.last_error_kind,
                    last_error: bounded_rejection_error(r.last_error),
                    first_seen_at,
                    last_seen_at: r.seen_at,
                    serving_stale_since: r.serving_stale_since,
                },
            );
        }
        inner.unknown_kind = merged_unknown;
        inner.unknown_kind_counts = unknown_kind_counts;
        // These describe the served snapshot, which a load that applied
        // nothing (a wholly rejected reload) left as it was.
        if applied_now {
            inner.partially_compatible = obs.partially_compatible;
            inner.partially_compatible_rows_by_kind = obs.partially_compatible_rows_by_kind;
            inner.stale_served_rows_by_kind = obs.stale_served_rows_by_kind;
        }

        if inner.ever_applied
            && (!was_applied || previous_effective_version != inner.effective_config_version())
        {
            inner.apply_seq += 1;
            inner.applied_at = Some(now);
        }

        let clean = !inner.has_rejections();
        inner.last_reload_successful = clean;
        inner.last_reload_at = Some(now);
        if clean {
            inner.last_reload_success_at = Some(now);
        } else if let Some((kind, err)) = inner
            .rejected
            .values()
            .chain(inner.build_rejected.values())
            .next()
            .map(|r| (r.last_error_kind.clone(), r.last_error.clone()))
        {
            inner.last_failure = Some(StickyFailure {
                at: now,
                last_error_kind: kind,
                last_error: err,
            });
        }

        if obs.is_reload {
            inner.reloads_total += 1;
            // One increment per reason category present in this reload.
            for reason in reload_reasons.keys() {
                *inner.reload_failures.entry(reason).or_insert(0) += 1;
            }
        }
    }

    /// Hold the runtime-builder rejections of a snapshot that is about to be
    /// published until its [`Self::record_load`], so both take effect as the
    /// one apply they are and no reader sees the verdict on a configuration
    /// that is not serving yet. Staging again replaces what was staged.
    pub fn stage_build_rejections(&self, rejected: Vec<IncomingRejection>) {
        self.inner.lock().unwrap().staged_build_rejections = Some(rejected);
    }

    /// Put staged rejections in effect without waiting for a load. For a
    /// builder created after the configuration it built was already recorded,
    /// which no `record_load` will follow. No-op when nothing is staged.
    pub fn commit_build_rejections(&self) {
        let now = Utc::now();
        let mut inner = self.inner.lock().unwrap();
        let Some(rejected) = inner.staged_build_rejections.take() else {
            return;
        };
        let previous_effective_version = inner.effective_config_version();
        inner.replace_build_rejections(rejected);
        if inner.ever_applied && previous_effective_version != inner.effective_config_version() {
            inner.apply_seq += 1;
            inner.applied_at = Some(now);
        }

        // A builder is constructed before the first source observation on a
        // cold start. Its empty result must not fabricate a successful reload.
        let clean = inner.connected && !inner.has_rejections();
        inner.last_reload_successful = clean;
        if inner.connected {
            inner.last_reload_at = Some(now);
            if clean {
                inner.last_reload_success_at = Some(now);
            }
        }
        if let Some((kind, err)) = inner
            .build_rejected
            .values()
            .chain(inner.rejected.values())
            .next()
            .map(|r| (r.last_error_kind.clone(), r.last_error.clone()))
        {
            inner.last_failure = Some(StickyFailure {
                at: now,
                last_error_kind: kind,
                last_error: err,
            });
        }
    }

    /// Record that the source became unreachable (etcd connect / load failed).
    /// Counts a fetch-reason reload failure and marks the source disconnected;
    /// leaves the last-good applied state intact. `reason` is served without
    /// authentication, so it is a fixed text and never the source's own error.
    pub fn record_fetch_failure(&self, reason: &'static str) {
        let now = Utc::now();
        let mut inner = self.inner.lock().unwrap();
        inner.connected = false;
        inner.last_reload_successful = false;
        inner.last_reload_at = Some(now);
        inner.reloads_total += 1;
        *inner
            .reload_failures
            .entry(ReloadReason::Fetch.as_str())
            .or_insert(0) += 1;
        inner.last_failure = Some(StickyFailure {
            at: now,
            last_error_kind: "fetch".to_string(),
            last_error: reason.to_string(),
        });
    }

    /// What was recorded so far came from the on-disk cache: the
    /// configuration serves, but the source has not been heard from.
    pub fn forget_source_contact(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.connected = false;
        inner.observed_at = None;
        inner.last_reload_successful = false;
        inner.last_reload_at = None;
        inner.last_reload_success_at = None;
        inner.reloads_total = 0;
        inner.reload_failures.clear();
    }

    /// Whether the last contact with the source succeeded.
    pub fn source_connected(&self) -> bool {
        self.inner.lock().unwrap().connected
    }

    /// Whether a valid configuration has ever been applied. Gates
    /// `GET /status/ready`.
    pub fn is_ready(&self) -> bool {
        self.inner.lock().unwrap().ever_applied
    }

    /// Resolve once a configuration has been applied — the awaitable form of
    /// [`Self::is_ready`]. Returns immediately when an apply already
    /// happened, so a caller cannot miss the signal by racing it.
    ///
    /// The boot path gates the proxy listener on this: an instance that has
    /// never applied a configuration must not accept client traffic, because
    /// a platform that reads "the TCP port accepts" as "this instance is
    /// ready" would route to a gateway with nothing to serve.
    pub async fn wait_until_applied(&self) {
        // `wait_for` inspects the current value before it awaits.
        // The error arm is unreachable — `self` owns the sender.
        let _ = self.ever_applied_tx.subscribe().wait_for(|v| *v).await;
    }

    /// The hash of the last applied (served) config snapshot, or `None`
    /// when no snapshot has been applied yet this boot. A cheap targeted
    /// read for callers that need only the hash — the heartbeat's
    /// per-node config-verification field — without building the full
    /// [`Self::view`] / [`Self::metrics`] snapshot.
    pub fn applied_config_hash(&self) -> Option<String> {
        let hash = self.inner.lock().unwrap().effective_hash();
        hash.map(|hash| hash.get())
    }

    /// Current loader + runtime-builder rejections for heartbeat reporting.
    ///
    /// Unknown kinds are included, with their `unknown_kind` reason intact:
    /// the control plane is the one party that can tell "a kind no released
    /// gateway reads yet" from "a kind this gateway alone is too old for",
    /// and it filters them by that reason. Reporting them apart on the local
    /// status surface (issue #1207) does not change what it receives.
    pub fn rejection_snapshots(&self) -> Vec<ConfigRejectionSnapshot> {
        let inner = self.inner.lock().unwrap();
        let mut out: Vec<_> = inner
            .reported_rejections()
            .chain(inner.unknown_kind.iter())
            .map(|(key, r)| ConfigRejectionSnapshot {
                key: key.clone(),
                kind: r.last_error_kind.clone(),
                error: r.last_error.clone(),
                timestamp_unix_secs: r.last_seen_at.timestamp().max(0) as u64,
                stale_serving_since_unix_secs: r
                    .serving_stale_since
                    .map(|at| at.timestamp().max(0) as u64),
            })
            .collect();
        out.sort_by(|a, b| a.key.cmp(&b.key));
        out
    }

    /// Point-in-time JSON view for `GET /status/config`.
    ///
    /// The two digests are resolved after the status lock is released, so
    /// they are the ones the rest of the view was built from unless an
    /// apply landed while they were being computed.
    pub fn view(&self) -> ConfigStatusView {
        let (mut view, source, applied) = self.inner.lock().unwrap().view();
        view.source.source_hash = source.map(|hash| hash.get());
        if let Some(rendered) = view.applied.as_mut() {
            rendered.config_hash = applied.map(|hash| hash.get()).unwrap_or_default();
        }
        view
    }

    /// Point-in-time numeric view for the `aisix_config_*` Prometheus series.
    pub fn metrics(&self) -> ConfigMetricsView {
        let (mut metrics, applied) = self.inner.lock().unwrap().metrics();
        metrics.config_hash = applied.map(|hash| hash.get());
        metrics
    }
}

impl ConfigStatusInner {
    /// Replace the runtime-builder rejection set, keeping the loader's
    /// rejections and each still-broken row's first-seen time. An empty
    /// vector clears it.
    fn replace_build_rejections(&mut self, rejected: Vec<IncomingRejection>) {
        let mut all_rejected = BTreeMap::new();
        for rejection in rejected {
            all_rejected.insert(rejection.identity.clone(), rejection);
        }
        let mut counts = BTreeMap::new();
        let mut stale_served = BTreeMap::new();
        for rejection in all_rejected.values() {
            *counts.entry(rejection.resource_kind.clone()).or_insert(0) += 1;
            if rejection.serving_stale_since.is_some() {
                *stale_served
                    .entry(rejection.resource_kind.clone())
                    .or_insert(0) += 1;
            }
        }
        let identity_hash = if all_rejected.is_empty() {
            None
        } else {
            let mut hasher = Context::new(&SHA256);
            hasher.update(b"aisix-runtime-rejections-v1\0");
            for identity in all_rejected.keys() {
                hasher.update(identity.as_bytes());
                hasher.update(b"\n");
            }
            Some(hex(hasher.finish().as_ref()))
        };

        let mut merged = BTreeMap::new();
        for (identity, r) in all_rejected.into_iter().take(MAX_CONFIG_REJECTIONS) {
            let first_seen_at = self
                .build_rejected
                .get(&identity)
                .map(|prev| prev.first_seen_at)
                .unwrap_or(r.seen_at);
            merged.insert(
                identity,
                RetainedRejection {
                    resource_kind: r.resource_kind,
                    resource_id: r.resource_id,
                    last_error_kind: r.last_error_kind,
                    last_error: bounded_rejection_error(r.last_error),
                    first_seen_at,
                    last_seen_at: r.seen_at,
                    serving_stale_since: r.serving_stale_since,
                },
            );
        }
        self.build_rejected = merged;
        self.build_rejected_counts = counts;
        self.build_stale_served_counts = stale_served;
        self.build_rejected_identity_hash = identity_hash;
    }

    /// The rejection details to report, at most [`MAX_CONFIG_REJECTIONS`] of
    /// both sources together. Bounded here and not where each is retained:
    /// one source shrinking does not make the other report again.
    fn reported_rejections(&self) -> impl Iterator<Item = (&String, &RetainedRejection)> {
        self.build_rejected
            .iter()
            .chain(&self.rejected)
            .take(MAX_CONFIG_REJECTIONS)
    }

    fn has_rejections(&self) -> bool {
        !self.rejected_counts.is_empty() || !self.build_rejected_counts.is_empty()
    }

    /// Identity of the applied configuration, without digesting it.
    ///
    /// Two observations with the same value cover the same bytes, which
    /// is all `apply_seq` / `applied_at` need to decide whether the
    /// applied configuration moved. Whether it is exact is the
    /// producer's to say: the etcd source's is exact while everything
    /// loads, and conservative once something is rejected — a write that
    /// lands as a rejection counts as an apply even though what serves
    /// did not change, because knowing otherwise means digesting the
    /// served bytes, which is the cost this exists to defer.
    fn effective_config_version(&self) -> Option<u64> {
        let base = self.config_hash.as_ref()?.version();
        let Some(identity_hash) = self.build_rejected_identity_hash.as_ref() else {
            return Some(base);
        };
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        base.hash(&mut hasher);
        identity_hash.hash(&mut hasher);
        Some(hasher.finish())
    }

    /// The reported applied digest, still unresolved. Resolving it walks
    /// the whole observed configuration, so it is deliberately handed out
    /// rather than computed here — see [`EffectiveHash`].
    fn effective_hash(&self) -> Option<EffectiveHash> {
        Some(EffectiveHash {
            base: self.config_hash.clone()?,
            runtime_rejections: self.build_rejected_identity_hash.clone(),
        })
    }

    fn effective_resource_counts(&self) -> BTreeMap<String, usize> {
        let mut counts = self.resource_counts.clone();
        for (kind, rejected) in &self.build_rejected_counts {
            let served = self.build_stale_served_counts.get(kind).unwrap_or(&0);
            let count = counts.entry(kind.clone()).or_default();
            *count = count.saturating_sub(rejected - served);
        }
        counts
    }

    fn applied_total(&self) -> usize {
        self.effective_resource_counts().values().sum()
    }

    fn derive_state(&self) -> ConfigState {
        if !self.ever_applied {
            return ConfigState::NeverLoaded;
        }
        if self.latest_wholly_rejected {
            return ConfigState::OutOfSync;
        }
        let total = self.applied_total();
        if self.has_rejections() {
            // A whole-snapshot rejection that stored an empty snapshot still
            // reads as out-of-sync; a partial rejection is degraded.
            if total == 0 {
                ConfigState::OutOfSync
            } else {
                ConfigState::Degraded
            }
        } else if total == 0 {
            ConfigState::Empty
        } else {
            ConfigState::Synced
        }
    }

    /// The view, minus the two digests: those come back unresolved so the
    /// caller can compute them with the status lock released.
    fn view(&self) -> (ConfigStatusView, Option<LazyHash>, Option<EffectiveHash>) {
        let etcd = self.source_kind.is_etcd();
        let source = SourceView {
            source_type: self.source_kind,
            connected: etcd.then_some(self.connected),
            observed_revision: if etcd { self.observed_revision } else { None },
            source_hash: None,
            observed_at: self.observed_at.map(rfc3339),
        };
        let applied = if self.ever_applied {
            Some(AppliedView {
                applied_revision: if etcd { self.applied_revision } else { None },
                config_hash: String::new(),
                apply_seq: self.apply_seq,
                applied_at: self.applied_at.map(rfc3339).unwrap_or_default(),
                resource_counts: self.effective_resource_counts(),
            })
        } else {
            None
        };
        let last_reload = self.last_reload_at.map(|at| LastReloadView {
            successful: self.last_reload_successful,
            at: rfc3339(at),
        });
        let last_failure = self.last_failure.as_ref().map(|f| FailureView {
            at: rfc3339(f.at),
            last_error_kind: f.last_error_kind.clone(),
            last_error: f.last_error.clone(),
        });
        let now = Utc::now();
        let mut rejected: Vec<RejectedResource> = self
            .reported_rejections()
            .map(|(_, r)| RejectedResource {
                resource_kind: r.resource_kind.clone(),
                resource_id: r.resource_id.clone(),
                last_error_kind: r.last_error_kind.clone(),
                last_error: r.last_error.clone(),
                first_seen_at: rfc3339(r.first_seen_at),
                last_seen_at: rfc3339(r.last_seen_at),
                serving_stale_since: r.serving_stale_since.map(rfc3339),
                // Recomputed on every read — the "reported every cycle"
                // staleness age (#871). Clamped at zero for clock skew.
                serving_stale_age_seconds: r
                    .serving_stale_since
                    .map(|s| now.signed_duration_since(s).num_seconds().max(0) as u64),
            })
            .collect();
        rejected.sort_by(|a, b| {
            (&a.resource_kind, &a.resource_id).cmp(&(&b.resource_kind, &b.resource_id))
        });
        let mut unknown_kinds: Vec<UnknownKindResource> = self
            .unknown_kind
            .values()
            .map(|r| UnknownKindResource {
                resource_kind: r.resource_kind.clone(),
                resource_id: r.resource_id.clone(),
                last_error: r.last_error.clone(),
                first_seen_at: rfc3339(r.first_seen_at),
                last_seen_at: rfc3339(r.last_seen_at),
            })
            .collect();
        unknown_kinds.sort_by(|a, b| {
            (&a.resource_kind, &a.resource_id).cmp(&(&b.resource_kind, &b.resource_id))
        });
        let mut partially_compatible = self.partially_compatible.clone();
        partially_compatible
            .sort_by(|a, b| (&a.resource_kind, &a.field).cmp(&(&b.resource_kind, &b.field)));
        (
            ConfigStatusView {
                state: self.derive_state(),
                source,
                applied,
                last_reload,
                last_failure,
                rejected,
                unknown_kinds,
                partially_compatible,
            },
            self.source_hash.clone(),
            self.effective_hash(),
        )
    }

    /// As [`Self::view`]: the applied digest comes back unresolved.
    fn metrics(&self) -> (ConfigMetricsView, Option<EffectiveHash>) {
        let etcd = self.source_kind.is_etcd();
        let mut rejected_by_kind = self.rejected_counts.clone();
        for (kind, count) in &self.build_rejected_counts {
            *rejected_by_kind.entry(kind.clone()).or_insert(0) += count;
        }
        let mut stale_served_by_kind = self.stale_served_rows_by_kind.clone();
        for (kind, count) in &self.build_stale_served_counts {
            *stale_served_by_kind.entry(kind.clone()).or_insert(0) += count;
        }
        let metrics = ConfigMetricsView {
            source_kind: self.source_kind,
            last_reload_successful: self.last_reload_successful,
            last_reload_success_ts: self.last_reload_success_at.map(|t| t.timestamp()),
            reloads_total: self.reloads_total,
            reload_failures: self.reload_failures.iter().map(|(k, v)| (*k, *v)).collect(),
            rejected_by_kind,
            unknown_kind_by_kind: self.unknown_kind_counts.clone(),
            partially_compatible_by_kind: self.partially_compatible_rows_by_kind.clone(),
            stale_served_by_kind,
            observed_revision: if etcd { self.observed_revision } else { None },
            applied_revision: if etcd { self.applied_revision } else { None },
            config_hash: None,
            connected: etcd.then_some(self.connected),
        };
        (metrics, self.effective_hash())
    }
}

/// `GET /status/config` response body.
#[derive(Debug, Clone, Serialize)]
pub struct ConfigStatusView {
    pub state: ConfigState,
    pub source: SourceView,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub applied: Option<AppliedView>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_reload: Option<LastReloadView>,
    /// `null` when no failure has occurred this boot.
    pub last_failure: Option<FailureView>,
    pub rejected: Vec<RejectedResource>,
    /// Resources whose `kind` segment this build does not know, sorted.
    /// Forward compatibility rather than failure, so these rows are absent
    /// from `rejected[]`, leave `state` and `last_reload.successful` alone,
    /// and are counted by `aisix_config_unknown_kind_resources` instead of
    /// `aisix_config_rejected_resources` (issue #1207). They are not served,
    /// so they are the other reason `applied.config_hash` can differ from
    /// `source.source_hash`.
    pub unknown_kinds: Vec<UnknownKindResource>,
    /// Resources served with unknown fields ignored, aggregated per
    /// (kind, field) and sorted. Empty when every served document matched
    /// its schema exactly. The companion to `applied.config_hash`: the
    /// hash covers these rows (they are served), so this list is what
    /// distinguishes "fully synced" from "synced with fields this
    /// gateway version does not enforce".
    pub partially_compatible: Vec<PartialCompatResource>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SourceView {
    #[serde(rename = "type")]
    pub source_type: SourceKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub connected: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_revision: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observed_at: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AppliedView {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub applied_revision: Option<i64>,
    pub config_hash: String,
    pub apply_seq: u64,
    pub applied_at: String,
    pub resource_counts: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LastReloadView {
    pub successful: bool,
    pub at: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct FailureView {
    pub at: String,
    pub last_error_kind: String,
    pub last_error: String,
}

/// Numeric view consumed by the metrics exporter.
#[derive(Debug, Clone)]
pub struct ConfigMetricsView {
    pub source_kind: SourceKind,
    pub last_reload_successful: bool,
    pub last_reload_success_ts: Option<i64>,
    pub reloads_total: u64,
    pub reload_failures: BTreeMap<&'static str, u64>,
    pub rejected_by_kind: BTreeMap<String, usize>,
    /// Rows per kind whose `kind` segment this build does not know
    /// (issue #1207). Disjoint from `rejected_by_kind`.
    pub unknown_kind_by_kind: BTreeMap<String, usize>,
    /// Served resources per kind carrying at least one ignored field.
    pub partially_compatible_by_kind: BTreeMap<String, usize>,
    /// Served resources per kind running on their last known good value
    /// because the latest source bytes are rejected (#871).
    pub stale_served_by_kind: BTreeMap<String, usize>,
    pub observed_revision: Option<i64>,
    pub applied_revision: Option<i64>,
    pub config_hash: Option<String>,
    pub connected: Option<bool>,
}

fn rfc3339(t: DateTime<Utc>) -> String {
    t.to_rfc3339_opts(SecondsFormat::Secs, true)
}

fn bounded_rejection_error(error: String) -> String {
    if error.chars().count() <= MAX_REJECTION_ERROR_CHARS {
        return error;
    }
    let mut out: String = error.chars().take(MAX_REJECTION_ERROR_CHARS - 1).collect();
    out.push('…');
    out
}

/// Hash an etcd entry set: `sha256` over `key '\0' canonical_value '\n'` for
/// each entry, in ascending key order. See the module docs for the exact
/// definition. `entries` is `(key, raw_value_bytes)`.
///
/// The digest is a published contract — the control plane stores what the
/// gateway reports and never recomputes it, and the algorithm is documented
/// in the public Admin API reference — so its output must stay byte-identical
/// across releases.
pub fn hash_entries<'a, I>(entries: I) -> String
where
    I: IntoIterator<Item = (&'a str, &'a [u8])>,
{
    let mut sorted: Vec<(&str, &[u8])> = entries.into_iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    hash_records(
        sorted
            .into_iter()
            .map(|(key, value)| hash_record(key, value)),
    )
}

/// The exact bytes one entry contributes to [`hash_entries`]:
/// `key '\0' canonical_value '\n'`.
///
/// Split out so a caller that hashes the same entry set repeatedly can
/// compute this once per entry version and keep it — the JSON parse and
/// canonical re-serialisation are what make a full-config digest
/// expensive, and re-running them for every unchanged row on every watch
/// event is the cost AISIX-Cloud#1542 measured.
pub fn hash_record(key: &str, value: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(key.len() + value.len() + 2);
    out.extend_from_slice(key.as_bytes());
    out.push(0u8);
    match serde_json::from_slice::<serde_json::Value>(value) {
        Ok(v) => out.extend_from_slice(canonical_json(&v).as_bytes()),
        // Not JSON (rejected as non_json): hash the raw bytes so the
        // observed hash still changes deterministically with the input.
        Err(_) => out.extend_from_slice(value),
    }
    out.push(b'\n');
    out
}

/// Digest pre-computed [`hash_record`]s. The caller supplies them in
/// ascending key order — the ordering [`hash_entries`] establishes by
/// sorting.
pub fn hash_records<I, R>(records: I) -> String
where
    I: IntoIterator<Item = R>,
    R: AsRef<[u8]>,
{
    let mut hasher = Context::new(&SHA256);
    for record in records {
        hasher.update(record.as_ref());
    }
    hex(hasher.finish().as_ref())
}

/// Serialize a JSON value with object keys sorted recursively and no
/// insignificant whitespace, so two structurally-equal documents hash the
/// same regardless of key order or spacing.
fn canonical_json(value: &serde_json::Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

fn write_canonical(value: &serde_json::Value, out: &mut String) {
    use serde_json::Value;
    match value {
        Value::Object(map) => {
            out.push('{');
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                // A JSON string key is itself canonical via serde_json.
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push(':');
                write_canonical(&map[*k], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        // Scalars round-trip deterministically through serde_json.
        other => out.push_str(&serde_json::to_string(other).unwrap_or_default()),
    }
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(char::from_digit((b >> 4) as u32, 16).unwrap());
        s.push(char::from_digit((b & 0x0f) as u32, 16).unwrap());
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record_build_rejections(cs: &ConfigStatus, rejected: Vec<IncomingRejection>) {
        cs.stage_build_rejections(rejected);
        cs.commit_build_rejections();
    }

    fn incoming(
        identity: &str,
        kind: &str,
        id: &str,
        error_kind: &str,
        error: &str,
    ) -> IncomingRejection {
        IncomingRejection {
            identity: identity.to_string(),
            resource_kind: kind.to_string(),
            resource_id: id.to_string(),
            last_error_kind: error_kind.to_string(),
            last_error: error.to_string(),
            seen_at: Utc::now(),
            serving_stale_since: None,
        }
    }

    fn applied(hash: &str, counts: &[(&str, usize)]) -> AppliedSnapshot {
        AppliedSnapshot {
            config_hash: hash.into(),
            revision: Some(7),
            resource_counts: counts.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        }
    }

    #[test]
    fn never_loaded_before_any_load() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        assert_eq!(cs.view().state, ConfigState::NeverLoaded);
        assert!(!cs.is_ready());
    }

    fn clean_load() -> LoadObservation {
        LoadObservation {
            source_hash: "h".into(),
            observed_revision: Some(7),
            applied: Some(applied("h", &[("models", 1)])),
            rejected: vec![],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        }
    }

    #[test]
    fn a_wholly_rejected_load_keeps_the_served_snapshot_s_summaries() {
        let cs = ConfigStatus::new(SourceKind::File);
        cs.record_load(LoadObservation {
            partially_compatible_rows_by_kind: [("models".to_string(), 1)].into(),
            stale_served_rows_by_kind: [("models".to_string(), 2)].into(),
            ..clean_load()
        });
        cs.record_load(LoadObservation {
            applied: None,
            wholly_rejected: true,
            ..clean_load()
        });
        let inner = cs.inner.lock().unwrap();
        assert_eq!(
            inner.partially_compatible_rows_by_kind.get("models"),
            Some(&1)
        );
        assert_eq!(inner.stale_served_rows_by_kind.get("models"), Some(&2));
    }

    // The boot path gates the proxy listener on this: a waiter that never
    // resolves would hang a gateway that HAS a configuration, and one that
    // resolves early would bind a listener with nothing to serve.
    #[tokio::test]
    async fn wait_until_applied_resolves_on_the_first_apply() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        let waiter = tokio::spawn({
            let cs = cs.clone();
            async move { cs.wait_until_applied().await }
        });
        // Nothing applied yet, so the waiter must still be pending.
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished());

        cs.record_load(clean_load());
        waiter.await.unwrap();
    }

    #[tokio::test]
    async fn wait_until_applied_returns_immediately_after_an_earlier_apply() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(clean_load());
        // Subscribing after the fact must not miss the signal — the reason
        // this is a watch channel and not a one-shot notification.
        cs.wait_until_applied().await;
    }

    #[tokio::test]
    async fn wait_until_applied_stays_pending_while_every_load_is_rejected() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            applied: None,
            wholly_rejected: true,
            ..clean_load()
        });
        cs.record_fetch_failure("configuration source unreachable");
        assert!(!cs.is_ready());
        tokio::time::timeout(
            std::time::Duration::from_millis(50),
            cs.wait_until_applied(),
        )
        .await
        .expect_err("no configuration was applied, so the gate must stay closed");
    }

    #[test]
    fn synced_when_clean_load_with_resources() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            source_hash: "h".into(),
            observed_revision: Some(7),
            applied: Some(applied("h", &[("models", 2)])),
            rejected: vec![],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        let v = cs.view();
        assert_eq!(v.state, ConfigState::Synced);
        assert!(cs.is_ready());
        let applied = v.applied.unwrap();
        assert_eq!(applied.applied_revision, Some(7));
        assert_eq!(applied.resource_counts.get("models"), Some(&2));
        assert_eq!(applied.apply_seq, 1);
        assert!(v.last_failure.is_none());
    }

    #[test]
    fn applied_config_hash_is_none_until_applied_then_tracks_latest() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        assert_eq!(cs.applied_config_hash(), None);
        // Distinct source vs applied hashes: a regression reading the
        // observed source_hash instead of the served config_hash would
        // pass with equal values, so keep them apart.
        cs.record_load(LoadObservation {
            source_hash: "src1".into(),
            observed_revision: Some(1),
            applied: Some(applied("applied1", &[("models", 1)])),
            rejected: vec![],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        // Must be the APPLIED (served) hash, never the observed source_hash.
        assert_eq!(cs.applied_config_hash().as_deref(), Some("applied1"));
        // A later apply carrying a new hash is reflected.
        cs.record_load(LoadObservation {
            source_hash: "src2".into(),
            observed_revision: Some(2),
            applied: Some(applied("applied2", &[("models", 1)])),
            rejected: vec![],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        assert_eq!(cs.applied_config_hash().as_deref(), Some("applied2"));
        // A wholly-rejected reload keeps the last-good applied hash even
        // as source_hash advances — we report what we serve, not what we
        // observed.
        cs.record_load(LoadObservation {
            source_hash: "src3".into(),
            observed_revision: Some(3),
            applied: None,
            rejected: vec![],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: true,
        });
        assert_eq!(cs.applied_config_hash().as_deref(), Some("applied2"));
    }

    #[test]
    fn empty_when_clean_load_with_zero_resources() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            source_hash: "h".into(),
            observed_revision: Some(3),
            applied: Some(applied("h", &[])),
            rejected: vec![],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        assert_eq!(cs.view().state, ConfigState::Empty);
        assert!(cs.is_ready());
    }

    #[test]
    fn degraded_when_partial_rejection() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            source_hash: "src".into(),
            observed_revision: Some(9),
            applied: Some(applied("applied", &[("models", 1)])),
            rejected: vec![incoming(
                "/aisix/models/bad",
                "models",
                "bad",
                "schema_failed",
                "schema validation failed at `/display_name`",
            )],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        let v = cs.view();
        assert_eq!(v.state, ConfigState::Degraded);
        assert_eq!(v.rejected.len(), 1);
        assert_eq!(v.rejected[0].resource_kind, "models");
        assert_eq!(v.rejected[0].last_error_kind, "schema_failed");
        assert!(v.last_failure.is_some());
    }

    #[test]
    fn staged_build_rejections_take_effect_with_the_load_they_belong_to() {
        let load = |hash: &str, models_rejected: usize| LoadObservation {
            source_hash: hash.into(),
            observed_revision: Some(1),
            applied: Some(applied(hash, &[("guardrails", 1), ("models", 1)])),
            rejected: (0..models_rejected)
                .map(|i| {
                    let id = format!("m-{i}");
                    incoming(&format!("/aisix/models/{id}"), "models", &id, "k", "e")
                })
                .collect(),
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        };
        let broken = || vec![incoming("/g/g-1", "guardrails", "g-1", "k", "e")];
        let seq = |view: &ConfigStatusView| view.applied.as_ref().map(|a| a.apply_seq);
        let cs = ConfigStatus::new(SourceKind::Etcd);

        // Startup: the first applied status already carries the rejection.
        cs.stage_build_rejections(broken());
        assert_eq!(cs.view().state, ConfigState::NeverLoaded);
        assert!(cs.view().rejected.is_empty());
        cs.record_load(load("one", 0));
        assert_eq!(cs.view().state, ConfigState::Degraded);
        assert_eq!(seq(&cs.view()), Some(1));

        // Repair: nothing moves until the configuration does, then once.
        cs.stage_build_rejections(vec![]);
        assert_eq!(cs.view().state, ConfigState::Degraded);
        cs.record_load(load("two", 0));
        assert_eq!(cs.view().state, ConfigState::Synced);
        assert_eq!(seq(&cs.view()), Some(2));

        // Broken again while the loader's own rejections fill the budget, before
        // and after, and still named once those are gone.
        cs.record_load(load("full", MAX_CONFIG_REJECTIONS));
        cs.stage_build_rejections(broken());
        for models_rejected in [MAX_CONFIG_REJECTIONS, 0] {
            cs.record_load(load("three", models_rejected));
            assert!(cs.view().rejected.iter().any(|r| r.resource_id == "g-1"));
            assert!(cs.rejection_snapshots().iter().any(|r| r.key == "/g/g-1"));
            assert!(cs.view().rejected.len() <= MAX_CONFIG_REJECTIONS);
        }
    }

    #[test]
    fn runtime_build_rejections_merge_with_loader_state_and_clear_independently() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            source_hash: "src".into(),
            observed_revision: Some(9),
            applied: Some(applied("src", &[("guardrails", 1), ("models", 1)])),
            rejected: vec![],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        let clean = cs.view();
        let clean_hash = clean.applied.as_ref().unwrap().config_hash.clone();
        let clean_seq = clean.applied.as_ref().unwrap().apply_seq;
        record_build_rejections(
            &cs,
            vec![incoming(
                "/aisix/runtime/guardrails/g-1",
                "guardrails",
                "g-1",
                "schema_failed",
                "guardrail failed to build",
            )],
        );
        let runtime_rejected = cs.view();
        assert_eq!(runtime_rejected.state, ConfigState::Degraded);
        let effective = runtime_rejected.applied.as_ref().unwrap();
        assert_ne!(effective.config_hash, clean_hash);
        assert_ne!(
            effective.config_hash,
            runtime_rejected.source.source_hash.unwrap()
        );
        assert_eq!(effective.resource_counts["guardrails"], 0);
        assert_eq!(effective.resource_counts["models"], 1);
        assert_eq!(effective.apply_seq, clean_seq + 1);
        assert_eq!(
            cs.applied_config_hash().as_deref(),
            Some(effective.config_hash.as_str())
        );
        assert_eq!(
            cs.metrics().config_hash.as_deref(),
            Some(effective.config_hash.as_str())
        );
        assert_eq!(
            cs.rejection_snapshots()[0].key,
            "/aisix/runtime/guardrails/g-1"
        );

        cs.record_load(LoadObservation {
            source_hash: "src2".into(),
            observed_revision: Some(10),
            applied: Some(applied("applied2", &[("guardrails", 1), ("models", 1)])),
            rejected: vec![incoming(
                "/aisix/models/bad",
                "models",
                "bad",
                "schema_failed",
                "model schema failed",
            )],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: false,
            wholly_rejected: false,
        });
        assert_eq!(cs.view().rejected.len(), 2);

        record_build_rejections(&cs, vec![]);
        let view = cs.view();
        assert_eq!(view.state, ConfigState::Degraded);
        assert_eq!(view.rejected.len(), 1);
        assert_eq!(view.rejected[0].resource_kind, "models");
        assert_eq!(
            view.applied.as_ref().unwrap().resource_counts["guardrails"],
            1
        );
    }

    #[test]
    fn rejection_reporting_is_bounded_across_loader_and_runtime_sources() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            source_hash: "src".into(),
            observed_revision: Some(1),
            applied: Some(applied("src", &[("guardrails", 300)])),
            rejected: (0..300)
                .map(|i| {
                    incoming(
                        &format!("/aisix/models/l-{i}"),
                        "models",
                        "l",
                        "schema_failed",
                        &"x".repeat(1000),
                    )
                })
                .collect(),
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        record_build_rejections(
            &cs,
            (0..300)
                .map(|i| {
                    incoming(
                        &format!("/aisix/runtime/guardrails/g-{i}"),
                        "guardrails",
                        "g",
                        "schema_failed",
                        &"y".repeat(1000),
                    )
                })
                .collect(),
        );

        let rejected = cs.view().rejected;
        assert_eq!(rejected.len(), MAX_CONFIG_REJECTIONS);
        assert!(rejected
            .iter()
            .all(|row| row.last_error.chars().count() <= MAX_REJECTION_ERROR_CHARS));
        assert_eq!(cs.rejection_snapshots().len(), MAX_CONFIG_REJECTIONS);
        let view = cs.view();
        assert_eq!(view.applied.unwrap().resource_counts["guardrails"], 0);
        assert_ne!(cs.applied_config_hash().as_deref(), Some("src"));
        let metrics = cs.metrics();
        assert_eq!(metrics.rejected_by_kind.get("models"), Some(&300));
        assert_eq!(metrics.rejected_by_kind.get("guardrails"), Some(&300));
        assert_eq!(metrics.config_hash, cs.applied_config_hash());
    }

    #[test]
    fn an_initial_empty_build_does_not_fabricate_a_reload() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        record_build_rejections(&cs, vec![]);

        let view = cs.view();
        assert_eq!(view.state, ConfigState::NeverLoaded);
        assert!(view.last_reload.is_none());
        assert!(!cs.metrics().last_reload_successful);
        assert!(cs.metrics().last_reload_success_ts.is_none());
    }

    #[test]
    fn out_of_sync_when_whole_snapshot_rejected_and_last_good_retained() {
        let cs = ConfigStatus::new(SourceKind::File);
        // First a clean load establishes last-good.
        cs.record_load(LoadObservation {
            source_hash: "good".into(),
            observed_revision: None,
            applied: Some(applied("good", &[("models", 1)])),
            rejected: vec![],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        // A reload that fails wholesale keeps last-good but flags wholly-rejected.
        cs.record_load(LoadObservation {
            source_hash: "bad".into(),
            observed_revision: None,
            applied: None,
            rejected: vec![incoming(
                "models[0] (\"x\")",
                "models",
                "x",
                "schema_failed",
                "boom",
            )],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: true,
        });
        assert_eq!(cs.view().state, ConfigState::OutOfSync);
    }

    #[test]
    fn out_of_sync_when_etcd_resync_wholly_rejected_to_empty() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            source_hash: "src".into(),
            observed_revision: Some(4),
            applied: Some(applied("empty", &[])), // zero accepted
            rejected: vec![incoming(
                "/aisix/models/bad",
                "models",
                "bad",
                "non_json",
                "not json",
            )],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        assert_eq!(cs.view().state, ConfigState::OutOfSync);
    }

    #[test]
    fn apply_seq_advances_only_on_config_change() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        let obs = |hash: &str| LoadObservation {
            source_hash: hash.into(),
            observed_revision: Some(1),
            applied: Some(applied(hash, &[("models", 1)])),
            rejected: vec![],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: false,
            wholly_rejected: false,
        };
        cs.record_load(obs("a"));
        assert_eq!(cs.view().applied.unwrap().apply_seq, 1);
        cs.record_load(obs("a")); // unchanged
        assert_eq!(cs.view().applied.unwrap().apply_seq, 1);
        cs.record_load(obs("b")); // changed
        assert_eq!(cs.view().applied.unwrap().apply_seq, 2);
    }

    #[test]
    fn last_failure_is_sticky_across_a_later_clean_reload() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            source_hash: "s1".into(),
            observed_revision: Some(1),
            applied: Some(applied("a1", &[("models", 1)])),
            rejected: vec![incoming(
                "/aisix/models/bad",
                "models",
                "bad",
                "schema_failed",
                "boom",
            )],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        assert!(cs.view().last_failure.is_some());
        // Clean reload: last_reload flips to successful but last_failure stays.
        cs.record_load(LoadObservation {
            source_hash: "s2".into(),
            observed_revision: Some(2),
            applied: Some(applied("a2", &[("models", 1)])),
            rejected: vec![],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        let v = cs.view();
        assert_eq!(v.state, ConfigState::Synced);
        assert!(v.last_reload.unwrap().successful);
        assert!(v.last_failure.is_some(), "last_failure must be sticky");
        assert!(v.rejected.is_empty());
    }

    /// #871: a rejection whose key serves its last known good value
    /// reports the stale-since instant and a freshly computed age on
    /// every read; one with nothing serving omits both fields.
    #[test]
    fn stale_serving_rejections_report_since_and_age() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        let mut stale = incoming(
            "/aisix/models/stale",
            "models",
            "stale",
            "schema_failed",
            "boom",
        );
        stale.serving_stale_since = Some(Utc::now() - chrono::Duration::seconds(90));
        let dead = incoming(
            "/aisix/models/dead",
            "models",
            "dead",
            "schema_failed",
            "boom",
        );
        cs.record_load(LoadObservation {
            source_hash: "s".into(),
            observed_revision: Some(1),
            applied: Some(applied("a", &[("models", 1)])),
            rejected: vec![stale, dead],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: [("models".to_string(), 1)].into_iter().collect(),
            is_reload: true,
            wholly_rejected: false,
        });

        let json = serde_json::to_value(cs.view()).unwrap();
        let rejected = json["rejected"].as_array().unwrap();
        let dead_row = rejected
            .iter()
            .find(|r| r["resource_id"] == "dead")
            .unwrap();
        assert!(
            dead_row.get("serving_stale_since").is_none(),
            "a rejection with nothing serving must omit the stale fields",
        );
        let stale_row = rejected
            .iter()
            .find(|r| r["resource_id"] == "stale")
            .unwrap();
        assert!(stale_row["serving_stale_since"].is_string());
        let age = stale_row["serving_stale_age_seconds"].as_u64().unwrap();
        assert!((90..=95).contains(&age), "age ≈ 90s, got {age}");

        // The per-kind stale row counts flow through to the metrics view.
        assert_eq!(cs.metrics().stale_served_by_kind.get("models"), Some(&1));
    }

    #[test]
    fn first_seen_is_preserved_across_reloads() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        let mut r = incoming(
            "/aisix/models/bad",
            "models",
            "bad",
            "schema_failed",
            "boom",
        );
        r.seen_at = "2026-07-14T00:00:00Z".parse::<DateTime<Utc>>().unwrap();
        cs.record_load(LoadObservation {
            source_hash: "s".into(),
            observed_revision: Some(1),
            applied: Some(applied("a", &[])),
            rejected: vec![r],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        let first = cs.view().rejected[0].first_seen_at.clone();

        let mut r2 = incoming(
            "/aisix/models/bad",
            "models",
            "bad",
            "schema_failed",
            "boom again",
        );
        r2.seen_at = "2026-07-14T01:00:00Z".parse::<DateTime<Utc>>().unwrap();
        cs.record_load(LoadObservation {
            source_hash: "s".into(),
            observed_revision: Some(2),
            applied: Some(applied("a", &[])),
            rejected: vec![r2],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        let v = cs.view();
        assert_eq!(
            v.rejected[0].first_seen_at, first,
            "first_seen must be stable"
        );
        assert_eq!(v.rejected[0].last_seen_at, "2026-07-14T01:00:00Z");
    }

    #[test]
    fn file_mode_omits_etcd_only_fields() {
        let cs = ConfigStatus::new(SourceKind::File);
        cs.record_load(LoadObservation {
            source_hash: "f".into(),
            observed_revision: None,
            applied: Some(AppliedSnapshot {
                config_hash: "f".into(),
                revision: None,
                resource_counts: [("models".to_string(), 1)].into_iter().collect(),
            }),
            rejected: vec![],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        let json = serde_json::to_value(cs.view()).unwrap();
        assert_eq!(json["source"]["type"], "file");
        assert!(json["source"].get("connected").is_none());
        assert!(json["source"].get("observed_revision").is_none());
        assert!(json["applied"].get("applied_revision").is_none());
    }

    #[test]
    fn etcd_mode_includes_connected_and_revisions() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            source_hash: "e".into(),
            observed_revision: Some(11),
            applied: Some(applied("e", &[("models", 1)])),
            rejected: vec![],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        let json = serde_json::to_value(cs.view()).unwrap();
        assert_eq!(json["source"]["type"], "etcd");
        assert_eq!(json["source"]["connected"], true);
        assert_eq!(json["source"]["observed_revision"], 11);
        assert_eq!(json["applied"]["applied_revision"], 7);
    }

    #[test]
    fn reload_failure_counters_bucket_by_reason() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            source_hash: "s".into(),
            observed_revision: Some(1),
            applied: Some(applied("a", &[("models", 1)])),
            rejected: vec![
                incoming("/aisix/models/a", "models", "a", "non_json", "x"),
                incoming(
                    "/aisix/provider_keys/b",
                    "provider_keys",
                    "b",
                    "schema_failed",
                    "y",
                ),
            ],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });
        let m = cs.metrics();
        assert_eq!(m.reloads_total, 1);
        assert_eq!(m.reload_failures.get("parse"), Some(&1)); // non_json
        assert_eq!(m.reload_failures.get("validate"), Some(&1)); // schema_failed
        assert_eq!(m.rejected_by_kind.get("models"), Some(&1));
        assert_eq!(m.rejected_by_kind.get("provider_keys"), Some(&1));
    }

    // Issue #1207. A resource of a kind this build does not know is forward
    // compatibility, not a load failure: the control plane upgrades first and
    // a new resource kind is a free change, so every gateway in the field
    // reports the key until it is upgraded while serving is unaffected.
    #[test]
    fn an_unknown_kind_alone_keeps_the_reload_successful() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            source_hash: "src".into(),
            observed_revision: Some(9),
            applied: Some(applied("applied", &[("models", 1)])),
            rejected: vec![incoming(
                "/aisix/global/pricing/p-1",
                "pricing",
                "p-1",
                "unknown_kind",
                "unknown kind \"pricing\"",
            )],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });

        let v = cs.view();
        assert_eq!(v.state, ConfigState::Synced);
        assert!(v.rejected.is_empty(), "{:?}", v.rejected);
        assert_eq!(v.unknown_kinds.len(), 1);
        assert_eq!(v.unknown_kinds[0].resource_kind, "pricing");
        assert_eq!(v.unknown_kinds[0].resource_id, "p-1");
        assert!(
            v.last_reload.as_ref().unwrap().successful,
            "an unknown kind must not report the last reload as failed",
        );
        assert!(v.last_failure.is_none(), "{:?}", v.last_failure);

        let m = cs.metrics();
        assert!(m.last_reload_successful);
        assert!(m.rejected_by_kind.is_empty(), "{:?}", m.rejected_by_kind);
        assert_eq!(m.unknown_kind_by_kind.get("pricing"), Some(&1));
        assert!(m.reload_failures.is_empty(), "{:?}", m.reload_failures);
        assert!(m.last_reload_success_ts.is_some());
    }

    // The other half of the same rule: a genuine rejection in the same
    // reload still fails it, and the two classes never mix in either view.
    #[test]
    fn a_real_rejection_beside_an_unknown_kind_still_fails_the_reload() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            source_hash: "src".into(),
            observed_revision: Some(9),
            applied: Some(applied("applied", &[("models", 1)])),
            rejected: vec![
                incoming(
                    "/aisix/env/pricing/p-1",
                    "pricing",
                    "p-1",
                    "unknown_kind",
                    "unknown kind \"pricing\"",
                ),
                incoming(
                    "/aisix/env/models/bad",
                    "models",
                    "bad",
                    "schema_failed",
                    "schema validation failed at `/display_name`",
                ),
            ],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });

        let v = cs.view();
        assert_eq!(v.state, ConfigState::Degraded);
        assert_eq!(v.rejected.len(), 1);
        assert_eq!(v.rejected[0].resource_kind, "models");
        assert_eq!(v.unknown_kinds.len(), 1);
        assert!(!v.last_reload.as_ref().unwrap().successful);
        assert_eq!(
            v.last_failure.as_ref().map(|f| f.last_error_kind.as_str()),
            Some("schema_failed"),
            "the sticky failure must name the real rejection, not the unknown kind",
        );

        let m = cs.metrics();
        assert!(!m.last_reload_successful);
        assert_eq!(m.rejected_by_kind.get("models"), Some(&1));
        assert!(!m.rejected_by_kind.contains_key("pricing"));
        assert_eq!(m.unknown_kind_by_kind.get("pricing"), Some(&1));
        assert_eq!(m.reload_failures.get("validate"), Some(&1));
    }

    // The control plane is the only party that can tell "a kind no released
    // gateway reads yet" from "a kind this gateway alone is too old for", and
    // it filters on the `unknown_kind` reason. Splitting the local views must
    // not change what it receives.
    #[test]
    fn unknown_kinds_still_reach_the_heartbeat_with_their_reason() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            source_hash: "src".into(),
            observed_revision: Some(9),
            applied: Some(applied("applied", &[("models", 1)])),
            rejected: vec![
                incoming(
                    "/aisix/global/pricing/p-1",
                    "pricing",
                    "p-1",
                    "unknown_kind",
                    "unknown kind \"pricing\"",
                ),
                incoming(
                    "/aisix/env/models/bad",
                    "models",
                    "bad",
                    "schema_failed",
                    "boom",
                ),
            ],
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });

        let beat = cs.rejection_snapshots();
        let reported: BTreeMap<&str, &str> = beat
            .iter()
            .map(|r| (r.key.as_str(), r.kind.as_str()))
            .collect();
        assert_eq!(
            reported.get("/aisix/global/pricing/p-1"),
            Some(&"unknown_kind"),
        );
        assert_eq!(
            reported.get("/aisix/env/models/bad"),
            Some(&"schema_failed")
        );
    }

    // One new resource kind can be one row per model in the environment, so
    // the two detail sets get independent budgets: forward-compatible volume
    // must never evict the rejection an operator can actually fix. This
    // covers the budget at THIS layer; the etcd supervisor's own retention
    // buffer, which truncates before a load observation is ever built, is
    // split the same way and tested there (`MAX_RETAINED_UNKNOWN_KINDS`).
    #[test]
    fn unknown_kind_volume_does_not_evict_a_real_rejection() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        let mut rejected: Vec<IncomingRejection> = (0..MAX_CONFIG_UNKNOWN_KINDS + 50)
            .map(|i| {
                incoming(
                    &format!("/aisix/global/pricing/p-{i:04}"),
                    "pricing",
                    &format!("p-{i:04}"),
                    "unknown_kind",
                    "unknown kind \"pricing\"",
                )
            })
            .collect();
        rejected.push(incoming(
            "/aisix/env/models/zzz-bad",
            "models",
            "zzz-bad",
            "schema_failed",
            "boom",
        ));
        cs.record_load(LoadObservation {
            source_hash: "src".into(),
            observed_revision: Some(9),
            applied: Some(applied("applied", &[("models", 1)])),
            rejected,
            partially_compatible: Vec::new(),
            partially_compatible_rows_by_kind: Default::default(),
            stale_served_rows_by_kind: Default::default(),
            is_reload: true,
            wholly_rejected: false,
        });

        let v = cs.view();
        assert_eq!(
            v.rejected.len(),
            1,
            "the real rejection must survive unknown-kind volume",
        );
        assert_eq!(v.rejected[0].resource_id, "zzz-bad");
        assert_eq!(v.unknown_kinds.len(), MAX_CONFIG_UNKNOWN_KINDS);
        // Counts cover every row, bounded detail or not.
        let m = cs.metrics();
        assert_eq!(
            m.unknown_kind_by_kind.get("pricing"),
            Some(&(MAX_CONFIG_UNKNOWN_KINDS + 50)),
        );
    }

    #[test]
    fn unknown_kinds_clear_when_the_rows_go_away() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_load(LoadObservation {
            rejected: vec![incoming(
                "/aisix/global/pricing/p-1",
                "pricing",
                "p-1",
                "unknown_kind",
                "unknown kind \"pricing\"",
            )],
            ..clean_load()
        });
        assert_eq!(cs.view().unknown_kinds.len(), 1);
        cs.record_load(clean_load());
        let v = cs.view();
        assert!(v.unknown_kinds.is_empty());
        assert_eq!(v.state, ConfigState::Synced);
        assert!(cs.metrics().unknown_kind_by_kind.is_empty());
    }

    #[test]
    fn fetch_failure_marks_disconnected_and_counts_fetch_reason() {
        let cs = ConfigStatus::new(SourceKind::Etcd);
        cs.record_fetch_failure("configuration source unreachable");
        let m = cs.metrics();
        assert_eq!(m.connected, Some(false));
        assert_eq!(m.reload_failures.get("fetch"), Some(&1));
        // Still never_loaded — a fetch failure never applied anything.
        assert_eq!(cs.view().state, ConfigState::NeverLoaded);
    }

    #[test]
    fn hash_is_order_independent_over_keys_and_whitespace() {
        let a = hash_entries([
            ("/aisix/models/m1", br#"{"b":1,"a":2}"#.as_slice()),
            ("/aisix/models/m2", br#"{"x":  "y"}"#.as_slice()),
        ]);
        // Same entries, different insertion order + key order + whitespace.
        let b = hash_entries([
            ("/aisix/models/m2", br#"{"x":"y"}"#.as_slice()),
            ("/aisix/models/m1", br#"{ "a":2, "b":1 }"#.as_slice()),
        ]);
        assert_eq!(a, b, "hash must be canonical over key order and whitespace");
    }

    #[test]
    fn hash_changes_when_a_value_changes() {
        let a = hash_entries([("/aisix/models/m1", br#"{"a":1}"#.as_slice())]);
        let b = hash_entries([("/aisix/models/m1", br#"{"a":2}"#.as_slice())]);
        assert_ne!(a, b);
    }

    #[test]
    fn accepted_subset_hash_equals_source_hash_when_nothing_rejected() {
        let entries: [(&str, &[u8]); 2] = [
            ("/aisix/models/m1", br#"{"a":1}"#),
            ("/aisix/models/m2", br#"{"b":2}"#),
        ];
        let source = hash_entries(entries.iter().map(|(k, v)| (*k, *v)));
        let accepted = hash_entries(entries.iter().map(|(k, v)| (*k, *v)));
        assert_eq!(source, accepted);
    }

    #[test]
    fn non_json_value_still_hashes_deterministically() {
        let a = hash_entries([("/aisix/models/m1", b"not-json".as_slice())]);
        let b = hash_entries([("/aisix/models/m1", b"not-json".as_slice())]);
        assert_eq!(a, b);
        let c = hash_entries([("/aisix/models/m1", b"other".as_slice())]);
        assert_ne!(a, c);
    }

    #[test]
    fn reload_reason_maps_error_kinds() {
        assert_eq!(
            ReloadReason::from_error_kind("non_json"),
            ReloadReason::Parse
        );
        assert_eq!(
            ReloadReason::from_error_kind("schema_failed"),
            ReloadReason::Validate
        );
        assert_eq!(
            ReloadReason::from_error_kind("parse_failed"),
            ReloadReason::Validate
        );
        assert_eq!(
            ReloadReason::from_error_kind("bad_key"),
            ReloadReason::Validate
        );
    }

    // The digest is a published contract (see `hash_entries`): cp-api stores
    // what the gateway reports and never recomputes it, and the algorithm is
    // rendered into the public Admin API reference. These two constants were
    // produced by the implementation as it stood before the record cache was
    // introduced (AISIX-Cloud#1542); they must never change. The fixture
    // deliberately carries what the canonicalisation actually has to get
    // right: nested objects whose keys arrive unsorted, an array of objects
    // (arrays keep their order, the objects inside them do not), a `null`,
    // a value that is not JSON at all, and keys whose etcd order differs
    // from their sorted order.
    const HASH_FIXTURE: &[(&str, &str)] = &[
        (
            "/aisix/env/models/b",
            r#"{"z":1,"a":{"d":[3,1],"c":"x"},"m":null}"#,
        ),
        (
            "/aisix/env/api_keys/a",
            r#"{"key_hash":"deadbeef","allowed_models":["m2","m1"]}"#,
        ),
        ("/aisix/env/guardrails/c", "not json at all"),
        (
            "/aisix/env/models/z",
            r#"{"nested":{"y":{"b":2,"a":1}},"arr":[{"q":1,"p":2}]}"#,
        ),
    ];
    const HASH_FIXTURE_ALL: &str =
        "19ad332bd0ec12bd419a56786f81ca90b17d9796ac60f46545b9f77642427129";
    /// The same fixture minus `/aisix/env/models/z` — the shape
    /// `config_hash` takes when a key is rejected with nothing to serve,
    /// so the two digests differ.
    const HASH_FIXTURE_ACCEPTED: &str =
        "f0b4b0cdc9ae4da988e11b3e64b47e802212859e6ed2d08b64434967a9d41308";

    #[test]
    fn hash_backend_matches_sha256_across_chunk_boundaries() {
        use sha2::{Digest, Sha256};
        for len in [0, 1, 55, 56, 63, 64, 65, 127, 128, 129, 4096, 65537] {
            let bytes: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let expected = hex(Sha256::digest(&bytes).as_slice());
            assert_eq!(hash_records([&bytes]), expected);
            for chunk in [1, 7, 64, 1024] {
                assert_eq!(hash_records(bytes.chunks(chunk)), expected);
            }
        }
    }

    #[test]
    fn hash_entries_output_is_pinned() {
        let all = hash_entries(HASH_FIXTURE.iter().map(|(k, v)| (*k, v.as_bytes())));
        let accepted = hash_entries(
            HASH_FIXTURE
                .iter()
                .filter(|(k, _)| *k != "/aisix/env/models/z")
                .map(|(k, v)| (*k, v.as_bytes())),
        );
        assert_eq!(all, HASH_FIXTURE_ALL);
        assert_eq!(accepted, HASH_FIXTURE_ACCEPTED);
        assert_ne!(all, accepted);
    }

    #[test]
    fn hash_records_reproduces_hash_entries() {
        // Records supplied in ascending key order, the ordering
        // `hash_entries` establishes by sorting its own input.
        let mut sorted: Vec<(&str, &str)> = HASH_FIXTURE.to_vec();
        sorted.sort_by(|a, b| a.0.cmp(b.0));
        let from_records = hash_records(
            sorted
                .iter()
                .map(|(k, v)| hash_record(k, v.as_bytes()))
                .collect::<Vec<_>>(),
        );
        assert_eq!(from_records, HASH_FIXTURE_ALL);
    }
}
