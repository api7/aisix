//! Axum state shared across every proxy handler.
//!
//! `ProxyState` holds:
//! - the lock-free `SnapshotHandle<AisixSnapshot>` for looking up
//!   Models and ApiKeys on every request
//! - the `Hub` for resolving a `Provider` to the Bridge that serves it
//! - the per-key [`Limiter`] — queried before each upstream call and
//!   finalised after the response completes
//! - an `Arc<Metrics>` shared with the admin `/metrics` endpoint
//! - the [`CacheBackends`] consulted before bridge dispatch (None disables
//!   caching for that ProxyState; tests use this to keep the cache off
//!   the hot path when they don't care about it)
//! - the configured request-body size limit
//!
//! Cheap to clone: every field is either an `Arc` or a small Copy scalar.

use std::sync::atomic::{AtomicBool, Ordering};

use aisix_cache::{Cache, MemoryCache, MemorySemanticCache, SemanticCacheStore};
use aisix_core::models::CacheBackend;
use aisix_core::models::{LiveMcpServerIndex, LivePricingIndex};
use aisix_core::snapshot::SnapshotHandle;
use aisix_core::{AisixSnapshot, ProxyConfig};
use aisix_gateway::Hub;
use aisix_guardrails::LiveGuardrailIndex;
use aisix_obs::{ClientTypeClassifier, Metrics, OtlpHttpFanOut, UsageSink};
use aisix_ratelimit::Limiter;
use dashmap::DashSet;
use std::sync::Arc;

use crate::client_ip::ResolvedRealIp;
use crate::health::{HealthTracker, LivezState, ModelRuntimeStatusTracker};
use crate::routing::RoutingRegistry;

/// The cache instances a DP deployment has available, selected per
/// request by the matched `CachePolicy.backend` (#519 B.8).
///
/// The memory cache is always built (in-process, no config needed);
/// the redis cache exists iff the boot config carries `cache.redis`.
/// A policy that asks for `redis` on a deployment without one gets NO
/// caching for its requests (`cache_status = disabled`) — never a
/// silent fallback to node-local memory, which would lie about the
/// sharing semantics the operator picked.
/// The write-once home of the `backend: redis` semantic store.
///
/// A `OnceLock` rather than a swap cell because that is the whole
/// contract: the vector-search question is answered once, against the
/// first live connection, and the answer never changes for the life of
/// the process.
pub type SemanticRedisCell = std::sync::OnceLock<Arc<dyn SemanticCacheStore>>;

const CACHE_WRITE_EPOCH_STRIPES: usize = 4096;

struct CacheEpochStripe {
    /// Even when no post-upstream cache mutation is in progress on this stripe;
    /// odd while an L2+L1 refresh or invalidation critical section is active.
    epoch: std::sync::atomic::AtomicU64,
    lock: tokio::sync::Mutex<()>,
}

impl Default for CacheEpochStripe {
    fn default() -> Self {
        Self {
            epoch: std::sync::atomic::AtomicU64::new(0),
            lock: tokio::sync::Mutex::new(()),
        }
    }
}

/// Fixed-size striped epoch coordinator that prevents concurrent L2->L1
/// backfills from resurrecting stale responses across an L2+L1 refresh or
/// oversized invalidation. Never held across remote embedding HTTP calls.
pub struct CacheWriteEpochs {
    stripes: Box<[CacheEpochStripe]>,
    hasher: std::collections::hash_map::RandomState,
}

pub struct CacheEpochWriteGuard<'a> {
    stripe: &'a CacheEpochStripe,
    _guard: tokio::sync::MutexGuard<'a, ()>,
}

impl Drop for CacheEpochWriteGuard<'_> {
    fn drop(&mut self) {
        // Advance from odd (in-flight write) to the next even epoch while
        // `_guard` is still held (struct fields drop after `Drop::drop`).
        self.stripe.epoch.fetch_add(1, Ordering::Release);
    }
}

impl Default for CacheWriteEpochs {
    fn default() -> Self {
        Self::new()
    }
}

impl CacheWriteEpochs {
    pub fn new() -> Self {
        let mut vec = Vec::with_capacity(CACHE_WRITE_EPOCH_STRIPES);
        vec.resize_with(CACHE_WRITE_EPOCH_STRIPES, CacheEpochStripe::default);
        Self {
            stripes: vec.into_boxed_slice(),
            hasher: std::collections::hash_map::RandomState::new(),
        }
    }

    fn stripe(&self, partition_key: &str) -> &CacheEpochStripe {
        use std::hash::BuildHasher;
        let idx = (self.hasher.hash_one(partition_key) as usize) % CACHE_WRITE_EPOCH_STRIPES;
        &self.stripes[idx]
    }

    /// Lock-free epoch read taken immediately before `SemanticCacheStore::lookup`.
    pub fn snapshot(&self, partition_key: &str) -> u64 {
        self.stripe(partition_key).epoch.load(Ordering::Acquire)
    }

    /// Enter an L2+L1 post-upstream write/invalidation critical section.
    pub async fn begin_write(&self, partition_key: &str) -> CacheEpochWriteGuard<'_> {
        let stripe = self.stripe(partition_key);
        let guard = stripe.lock.lock().await;
        stripe.epoch.fetch_add(1, Ordering::AcqRel);
        CacheEpochWriteGuard {
            stripe,
            _guard: guard,
        }
    }

    /// Acquire the stripe mutex for an L2->L1 backfill only if no write was
    /// active at `observed_epoch` and no write has occurred since.
    pub async fn lock_if_unchanged(
        &self,
        partition_key: &str,
        observed_epoch: u64,
    ) -> Option<tokio::sync::MutexGuard<'_, ()>> {
        if observed_epoch & 1 != 0 {
            return None;
        }
        let stripe = self.stripe(partition_key);
        let guard = stripe.lock.lock().await;
        if stripe.epoch.load(Ordering::Acquire) == observed_epoch {
            Some(guard)
        } else {
            None
        }
    }
}

#[derive(Clone)]
pub struct CacheBackends {
    memory: Arc<dyn Cache>,
    redis: Option<Arc<dyn Cache>>,
    /// Semantic (L2) store for `backend: memory` policies. Always
    /// built — in-process, no config needed, zero cost until a policy
    /// with a `semantic` block matches a request.
    semantic_memory: Arc<dyn SemanticCacheStore>,
    /// Semantic (L2) store for `backend: redis` policies. Wired only
    /// when `cache.redis` is configured, is not cluster mode, AND the
    /// server passed the vector-search capability probe — so its absence
    /// here IS the degradation signal, and a policy that asks for
    /// semantic matching is told once and then served exact-only with no
    /// embedding call and no Redis round trip.
    ///
    /// Swappable because the probe can only run against a live
    /// connection, and `cache.redis` may be unreachable when the gateway
    /// starts: the answer is then not "no vector search" but "not asked
    /// yet", and the background attach fills it in when it gets there.
    /// It is written once, by that attach, and never cleared.
    semantic_redis: Arc<SemanticRedisCell>,
    /// Policy ids already warned about an unavailable redis backend,
    /// so the gate logs once per policy instead of once per request.
    redis_warned: Arc<DashSet<String>>,
    /// Policy ids already warned about the redis semantic layer being
    /// unavailable (same warn-once discipline as `redis_warned`). The
    /// line has to name both reasons the cell can be empty, because
    /// warn-once means it is never corrected: a store published by the
    /// background attach simply stops the gate reaching this branch.
    semantic_redis_warned: Arc<DashSet<String>>,
    /// Policy ids already warned about a stable semantic config error
    /// (missing / non-embedding `embedding_model`). The per-request
    /// metric keeps counting; only the log line is deduplicated.
    semantic_resolve_warned: Arc<DashSet<String>>,
    /// Set while the redis cache is failing, so the gate reports an
    /// outage once rather than once per request. Re-armed by the next
    /// success, so a second outage is reported again.
    ///
    /// A cache Redis can now be unreachable from boot and stay that way
    /// (the connection attaches in the background instead of the process
    /// exiting), and every cached-policy request produces both a read and
    /// a write failure — so an unthrottled line is two per request for as
    /// long as the outage lasts, which buries every other line in the
    /// log. How hard and how long it is failing is
    /// `aisix_redis_failures_total{operation}`; the log says that it
    /// started.
    ///
    /// Two latches, not one: the exact-KV and vector-search halves fail
    /// and recover independently, and only one of them costs an
    /// embedding call.
    exact_degraded: Arc<AtomicBool>,
    semantic_degraded: Arc<AtomicBool>,
    write_epochs: Arc<CacheWriteEpochs>,
}

impl CacheBackends {
    pub fn new(memory: Arc<dyn Cache>, redis: Option<Arc<dyn Cache>>) -> Self {
        Self::with_stores(memory, Arc::new(MemorySemanticCache::new()), redis)
    }

    /// Construct with explicit exact and semantic in-process stores (used by
    /// `new` and deterministic cross-layer interleaving tests).
    pub fn with_stores(
        memory: Arc<dyn Cache>,
        semantic_memory: Arc<dyn SemanticCacheStore>,
        redis: Option<Arc<dyn Cache>>,
    ) -> Self {
        Self {
            memory,
            redis,
            semantic_memory,
            semantic_redis: Arc::new(SemanticRedisCell::new()),
            redis_warned: Arc::new(DashSet::new()),
            semantic_redis_warned: Arc::new(DashSet::new()),
            semantic_resolve_warned: Arc::new(DashSet::new()),
            exact_degraded: Arc::new(AtomicBool::new(false)),
            semantic_degraded: Arc::new(AtomicBool::new(false)),
            write_epochs: Arc::new(CacheWriteEpochs::new()),
        }
    }

    pub(crate) fn write_epochs(&self) -> &CacheWriteEpochs {
        &self.write_epochs
    }

    /// Entries held by the in-process exact-match response cache.
    pub fn response_cache_entries(&self) -> u64 {
        self.memory.local_entry_count().unwrap_or(0)
    }

    /// Entries held by the in-process semantic cache.
    pub fn semantic_cache_entries(&self) -> u64 {
        self.semantic_memory.local_entry_count().unwrap_or(0)
    }

    /// True the first time the exact-KV cache fails in an outage, false
    /// for the rest of it — the caller logs only when it is true.
    pub fn note_exact_failure(&self) -> bool {
        !self.exact_degraded.swap(true, Ordering::Relaxed)
    }

    /// Re-arm [`Self::note_exact_failure`] after a successful operation.
    ///
    /// Read before write: this runs on every cache MISS, the commonest
    /// branch there is, and an unconditional store is a cross-core line
    /// invalidation per request across the proxy workers. The
    /// healthy path only ever reads.
    pub fn note_exact_success(&self) {
        if self.exact_degraded.load(Ordering::Relaxed) {
            self.exact_degraded.store(false, Ordering::Relaxed);
        }
    }

    /// [`Self::note_exact_failure`] for the vector-search half.
    pub fn note_semantic_failure(&self) -> bool {
        !self.semantic_degraded.swap(true, Ordering::Relaxed)
    }

    /// Re-arm [`Self::note_semantic_failure`]. Read before write, for
    /// the reason on [`Self::note_exact_success`].
    pub fn note_semantic_success(&self) {
        if self.semantic_degraded.load(Ordering::Relaxed) {
            self.semantic_degraded.store(false, Ordering::Relaxed);
        }
    }

    /// Attach the shared semantic store for `backend: redis` policies.
    /// Callers reach this only after the capability probe passed.
    pub fn with_semantic_redis(self, store: Arc<dyn SemanticCacheStore>) -> Self {
        let _ = self.semantic_redis.set(store);
        self
    }

    /// The cell [`Self::with_semantic_redis`] writes, for a bootstrap
    /// that has to attach the store later than it builds the backends —
    /// a `cache.redis` that was unreachable at startup.
    pub fn semantic_redis_cell(&self) -> Arc<SemanticRedisCell> {
        Arc::clone(&self.semantic_redis)
    }

    /// True the FIRST time `policy_id` reports a stable semantic config
    /// error, so the gate logs once per policy instead of per request.
    pub fn semantic_resolve_warn_once(&self, policy_id: &str) -> bool {
        self.semantic_resolve_warned.insert(policy_id.to_string())
    }

    /// Memory cache only — the default for self-hosted dev and tests.
    pub fn memory_only() -> Self {
        Self::new(Arc::new(MemoryCache::with_defaults()), None)
    }

    /// Resolve the cache instance for a matched policy's `backend`.
    ///
    /// `Memory` always resolves. `Redis` resolves iff the deployment
    /// configured one; otherwise caching is inactive for the request
    /// and we warn once per policy id.
    pub fn for_policy_backend(
        &self,
        backend: CacheBackend,
        policy_id: &str,
        policy_name: &str,
    ) -> Option<&Arc<dyn Cache>> {
        match backend {
            CacheBackend::Memory => Some(&self.memory),
            CacheBackend::Redis => {
                let redis = self.redis.as_ref();
                if redis.is_none() && self.redis_warned.insert(policy_id.to_string()) {
                    tracing::warn!(
                        target: "aisix::cache",
                        policy_id = %policy_id,
                        policy_name = %policy_name,
                        "cache policy requests backend=redis but this DP has no \
                         redis cache configured; caching is disabled for matching \
                         requests (set `cache.redis` in the gateway config)"
                    );
                }
                redis
            }
        }
    }

    /// Resolve the semantic (L2) store for a matched policy's
    /// `backend`. Same never-fall-back discipline as
    /// [`Self::for_policy_backend`]: a policy whose backend has no
    /// semantic store gets NO semantic matching (exact matching still
    /// works) rather than a silent per-node stand-in with different
    /// sharing semantics.
    pub fn semantic_for_policy_backend(
        &self,
        backend: CacheBackend,
        policy_id: &str,
        policy_name: &str,
    ) -> Option<&Arc<dyn SemanticCacheStore>> {
        match backend {
            CacheBackend::Memory => Some(&self.semantic_memory),
            CacheBackend::Redis => {
                let store = self.semantic_redis.get();
                if store.is_none() && self.semantic_redis_warned.insert(policy_id.to_string()) {
                    tracing::warn!(
                        target: "aisix::cache",
                        policy_id = %policy_id,
                        policy_name = %policy_name,
                        "cache policy configures semantic matching on backend=redis but \
                         no vector-search store is available: either the configured \
                         cache.redis has no vector-search support (requires Redis 8+ or \
                         the search module; cluster mode is not supported yet), or it \
                         was unreachable at startup and has not been probed yet — a \
                         background attach publishes the store if the probe then \
                         passes. Requests fall back to exact matching only"
                    );
                }
                store
            }
        }
    }
}

#[derive(Clone)]
pub struct ProxyState {
    // Axum clones state for several layers on every request. Keep the many
    // shared handles behind one refcount so each clone/drop uses one atomic.
    inner: Arc<ProxyStateInner>,
}

#[derive(Clone)]
pub struct ProxyStateInner {
    pub snapshot: SnapshotHandle<AisixSnapshot>,
    pub hub: Arc<Hub>,
    pub limiter: Arc<Limiter>,
    pub(crate) policy_index: Arc<crate::policy_index::LivePolicyIndex>,
    pub(crate) resource_tags: Arc<crate::usage_attr::LiveResourceTags>,
    pub(crate) jwt_bindings: Arc<crate::jwt_index::LiveJwtBindings>,
    pub metrics: Arc<Metrics>,
    pub cache: Option<CacheBackends>,
    pub routing: Arc<RoutingRegistry>,
    /// Per-instance cache of semantic-router example embeddings, populated
    /// lazily on first use and reused across requests so a steady-state
    /// logical embedding batch contains only the prompt.
    pub semantic_cache: Arc<crate::semantic::SemanticVectorCache>,
    /// Per-request guardrail index. Resolves the applicable chain from
    /// attachment scope + priority on each request. Rebuilt by the
    /// configuration apply that changes a guardrail or an attachment.
    pub guardrail_index: Arc<LiveGuardrailIndex>,
    /// Prices by `pricing_key`, derived from the two pricing tables and
    /// rebuilt only when one of them changes. Every reader of a model's
    /// price goes through it — `least_cost` ranking today — so no reader
    /// can disagree with another about what a model costs.
    pub pricing: Arc<LivePricingIndex>,
    /// Registered MCP servers by name → resource id, rebuilt only when the
    /// `mcp_servers` table changes. Both MCP gates that a key can address by
    /// server id read it — the tool ACL and the per-server rate limit — so
    /// the two resolve a rename at the same instant.
    pub mcp_servers: Arc<LiveMcpServerIndex>,
    /// Per-user tokens of `oauth2_authorization_code` MCP servers.
    /// [`ProxyState::with_shared_store`] picks where they are kept; until
    /// then, this process alone.
    pub(crate) mcp_oauth: Arc<aisix_mcp::UserOAuthManager>,
    /// Semantic-router session pins, kept in the same store as `mcp_oauth`.
    pub(crate) session_pins: Arc<crate::session_affinity::SessionPins>,
    /// The `budgets` documents indexed for the per-request budget gate,
    /// rebuilt only when that table changes.
    pub(crate) budgets: Arc<crate::budget::LiveBudgetIndex>,
    /// Whether configuration comes from a control plane.
    pub managed: bool,
    /// Per-model health tracker. Updated on every upstream call outcome;
    /// read by `GET /admin/v1/health`.
    pub health: Arc<HealthTracker>,
    /// Public liveness state served on `GET /livez`.
    pub livez: Arc<LivezState>,
    /// Runtime model-status tracker keyed by resolved direct-model id.
    /// Used for request-path cooldown/background health exclusion and
    /// surfaced by `GET /admin/v1/models/status`.
    pub runtime_status: Arc<ModelRuntimeStatusTracker>,
    /// CP-side usage telemetry sink. Backed by an mpsc channel into the
    /// sender worker spawned in aisix-server (see `telemetry::spawn`).
    /// Defaults to a no-op sink when running outside managed mode so
    /// chat handlers don't have to special-case `Option`.
    pub usage_sink: UsageSink,
    /// Per-env OTLP/HTTP fan-out — POSTs one OTLP-encoded span per
    /// chat request to every enabled `ObservabilityExporter` in the
    /// snapshot. Cheap clonable handle holding a shared
    /// `reqwest::Client` connection pool. Always present (the
    /// no-exporters case = empty snapshot table = no spawned tasks).
    pub otlp_fan_out: OtlpHttpFanOut,
    pub request_body_limit_bytes: usize,
    /// `downstream.request_body_stall_timeout_secs`; `None` waits forever.
    pub request_body_stall_timeout: Option<std::time::Duration>,
    /// Pre-parsed `proxy.real_ip` config for resolving the downstream
    /// client IP on each request (#492). Default = trust nothing → the
    /// logged source IP is the immediate TCP peer.
    pub real_ip: Arc<ResolvedRealIp>,
    /// Pre-parsed `proxy.request_id.accept_headers`: the inbound headers a
    /// caller may supply its own request id in, in priority order
    /// (AISIX-Cloud#1288). Default = `[x-aisix-request-id]`.
    pub request_id_accept: Arc<[axum::http::HeaderName]>,
    /// Boot-compiled `proxy.url_rewrites` rules, applied in order to every
    /// request before routing (first match wins). Empty = layer no-ops.
    pub url_rewrites: Arc<[crate::rewrite::CompiledRewrite]>,
    /// `proxy.expose_debug_headers`: whether the chat-family routes carry the
    /// `x-aisix-call-id` / `-served-by` / `-route` / `-cache*` headers.
    pub expose_debug_headers: bool,
    /// Config-freshness probe for `GET /readyz`: returns the time
    /// since the etcd watch last applied config (`None` = never applied).
    /// Wired from the watch supervisor in aisix-server. Without a freshness
    /// signal, readiness stays unavailable (#591, #803).
    pub config_apply_age: Option<Arc<dyn Fn() -> Option<std::time::Duration> + Send + Sync>>,
    /// Batch ids whose completed output this process has already attributed
    /// (#720), kept for the life of the process and never pruned. It spares
    /// one process from re-downloading a batch's output and re-emitting its
    /// rows on every retrieve; it is not what makes attribution exactly-once.
    /// Across restarts and replicas the same rows go out again under the same
    /// deterministic `request_id` (see `jobs::batch_attribution_request_id`),
    /// and the control plane drops a re-sent batch-attribution row at ingest
    /// by `(env_id, request_id)` — but only while the original row is still
    /// within usage retention, which is why an entry here must not expire.
    pub billed_batches: Arc<dashmap::DashSet<String>>,
    /// The startup `id_signing_key`, the fallback signing secret of the
    /// jobs surface when the snapshot carries no `id_signing_key` row
    /// (`job_ids::IdSigner::resolve`).
    pub id_signing_key: Option<aisix_core::models::HmacSecret>,
    /// Boot-compiled User-Agent → `client_type` classifier: operator
    /// rules from `observability.metrics.client_type_rules` first, then
    /// the built-in allowlist (AISIX-Cloud#1045). Default = built-ins
    /// only; the server bootstrap swaps in the compiled config rules.
    pub client_classifier: Arc<ClientTypeClassifier>,
    /// Deployment-wide retry budget (`upstream.retries`) — the floor every
    /// dispatch falls back to when neither the target Model nor its model
    /// group sets one. See `routing::effective_retries`.
    pub default_retries: u32,
    /// Deployment-wide timeout defaults (`upstream.timeout_ms` /
    /// `upstream.stream_timeout_ms`) — the floor every dispatch falls back
    /// to when neither the target Model nor its model group sets one. See
    /// `routing::effective_timeouts`.
    pub default_timeouts: crate::routing::TimeoutDefaults,
}

impl std::ops::Deref for ProxyState {
    type Target = ProxyStateInner;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl std::ops::DerefMut for ProxyState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        Arc::make_mut(&mut self.inner)
    }
}

/// Frozen `unix_secs` for unit-test limiters — an arbitrary mid-window
/// instant; the exact value only shapes reported retry-after seconds.
#[cfg(test)]
const TEST_RATE_LIMIT_CLOCK_SECS: u64 = 1_763_000_000;

/// The embedding dispatcher `kind: "semantic"` guardrail rows compile
/// against. Free function rather than a method because the three
/// `ProxyState` constructors need it before `self` exists.
fn guardrail_embedder_slot(
    hub: &Arc<Hub>,
    snapshot: &SnapshotHandle<AisixSnapshot>,
    cache: &Arc<crate::semantic::SemanticVectorCache>,
) -> aisix_guardrails::GuardrailEmbedderSlot {
    aisix_guardrails::GuardrailEmbedderSlot::new(Arc::new(
        crate::guardrail_embedder::ProxyGuardrailEmbedder::new(
            Arc::clone(hub),
            snapshot.clone(),
            Arc::clone(cache),
        ),
    ))
}

impl ProxyState {
    /// Load the configuration the model or upstream credential is selected
    /// from and pin its tags to responses that outlive this handler.
    pub(crate) fn load_dispatch_snapshot(&self) -> Arc<AisixSnapshot> {
        let snapshot = self.snapshot.load();
        crate::attribution::pin_resource_tags(self, &snapshot);
        snapshot
    }

    /// Resolve the guardrail chain that governs this request. The one way in,
    /// so that the row of a request its caller abandons reports what the
    /// chain had found (see [`crate::cancel`]).
    pub(crate) fn resolve_guardrails(
        &self,
        context: &aisix_guardrails::RequestContext<'_>,
    ) -> aisix_guardrails::GuardrailChain {
        let chain = self.guardrail_index.resolve(context);
        crate::attribution::note_guardrail_audit(chain.audit_log());
        chain
    }

    /// Resolve a chain this endpoint runs on responses before reading upstream output.
    pub(crate) fn resolve_output_guardrails(
        &self,
        context: &aisix_guardrails::RequestContext<'_>,
    ) -> aisix_guardrails::GuardrailChain {
        use aisix_guardrails::Guardrail;
        let chain = self.resolve_guardrails(context);
        if (aisix_gateway::wants_upstream_error_body()
            || aisix_gateway::response_tap::observes_sse())
            && (chain.redacts_output() || chain.stream_output_policy().holds_back())
        {
            aisix_gateway::protect_upstream_output();
        }
        chain
    }
}

impl ProxyState {
    pub fn new(snapshot: SnapshotHandle<AisixSnapshot>, hub: Arc<Hub>, cfg: &ProxyConfig) -> Self {
        let metrics = Arc::new(Metrics::new(false));
        let semantic_cache = Arc::new(crate::semantic::SemanticVectorCache::default());
        let shared_store: Arc<dyn aisix_mcp::SharedStore> =
            Arc::new(aisix_mcp::MemoryStore::default());
        let guardrail_index = LiveGuardrailIndex::new_with_sink(
            snapshot.clone(),
            None,
            Some(metrics.clone()),
            guardrail_embedder_slot(&hub, &snapshot, &semantic_cache),
        );
        // Unit tests get a frozen rate-limit clock: on the wall clock, any
        // "the next request 429s" assertion silently races the fixed-window
        // minute boundary — a test that straddles :00 lands its two requests
        // in different windows and the 429 never comes (seen flaking in the
        // mcp per-server-limit tests under a loaded runner). Freezing the
        // clock puts every request of a test in one window by construction.
        // Only this crate's own test build is affected; other crates calling
        // `ProxyState::new` (e.g. aisix-admin's playground) compile the
        // system-clock arm.
        #[cfg(test)]
        let limiter = Arc::new(Limiter::local_with_clock(aisix_ratelimit::TestClock::new(
            TEST_RATE_LIMIT_CLOCK_SECS,
        )));
        #[cfg(not(test))]
        let limiter = Arc::new(Limiter::new());
        let fan_out = OtlpHttpFanOut::with_metrics((*metrics).clone());
        Self::from_inner(ProxyStateInner {
            snapshot,
            hub,
            limiter,
            policy_index: Arc::new(crate::policy_index::LivePolicyIndex::default()),
            resource_tags: Arc::default(),
            jwt_bindings: Arc::new(crate::jwt_index::LiveJwtBindings::default()),
            metrics,
            cache: Some(CacheBackends::memory_only()),
            routing: Arc::new(RoutingRegistry::new()),
            semantic_cache,
            guardrail_index,
            pricing: Arc::new(LivePricingIndex::new()),
            mcp_servers: Arc::new(LiveMcpServerIndex::new()),
            mcp_oauth: Arc::new(aisix_mcp::UserOAuthManager::new(Arc::clone(&shared_store))),
            session_pins: Arc::new(crate::session_affinity::SessionPins::new(shared_store)),
            budgets: Arc::new(crate::budget::LiveBudgetIndex::default()),
            managed: false,
            health: Arc::new(HealthTracker::new()),
            livez: Arc::new(LivezState::new()),
            config_apply_age: Some(Arc::new(|| None)),
            runtime_status: Arc::new(ModelRuntimeStatusTracker::new()),
            usage_sink: UsageSink::disabled(),
            otlp_fan_out: fan_out,
            request_body_limit_bytes: cfg.request_body_limit_bytes,
            request_body_stall_timeout: None,
            real_ip: Arc::new(ResolvedRealIp::from_config(&cfg.real_ip)),
            request_id_accept: cfg
                .request_id
                .parse_accept_headers()
                .unwrap_or_default()
                .into(),
            url_rewrites: crate::rewrite::compile(&cfg.url_rewrites),
            expose_debug_headers: cfg.expose_debug_headers,
            billed_batches: Arc::new(dashmap::DashSet::new()),
            id_signing_key: None,
            client_classifier: Arc::new(ClientTypeClassifier::builtin()),
            default_retries: aisix_core::config::DEFAULT_UPSTREAM_RETRIES,
            default_timeouts: crate::routing::TimeoutDefaults::default(),
        })
    }

    /// Alternative constructor for callers that want to share a preexisting
    /// limiter (e.g. tests with a deterministic clock).
    pub fn with_limiter(
        snapshot: SnapshotHandle<AisixSnapshot>,
        hub: Arc<Hub>,
        limiter: Arc<Limiter>,
        cfg: &ProxyConfig,
    ) -> Self {
        let metrics = Arc::new(Metrics::new(false));
        let semantic_cache = Arc::new(crate::semantic::SemanticVectorCache::default());
        let shared_store: Arc<dyn aisix_mcp::SharedStore> =
            Arc::new(aisix_mcp::MemoryStore::default());
        let guardrail_index = LiveGuardrailIndex::new_with_sink(
            snapshot.clone(),
            None,
            Some(metrics.clone()),
            guardrail_embedder_slot(&hub, &snapshot, &semantic_cache),
        );
        let fan_out = OtlpHttpFanOut::with_metrics((*metrics).clone());
        Self::from_inner(ProxyStateInner {
            snapshot,
            hub,
            limiter,
            policy_index: Arc::new(crate::policy_index::LivePolicyIndex::default()),
            resource_tags: Arc::default(),
            jwt_bindings: Arc::new(crate::jwt_index::LiveJwtBindings::default()),
            metrics,
            cache: Some(CacheBackends::memory_only()),
            routing: Arc::new(RoutingRegistry::new()),
            semantic_cache,
            guardrail_index,
            pricing: Arc::new(LivePricingIndex::new()),
            mcp_servers: Arc::new(LiveMcpServerIndex::new()),
            mcp_oauth: Arc::new(aisix_mcp::UserOAuthManager::new(Arc::clone(&shared_store))),
            session_pins: Arc::new(crate::session_affinity::SessionPins::new(shared_store)),
            budgets: Arc::new(crate::budget::LiveBudgetIndex::default()),
            managed: false,
            health: Arc::new(HealthTracker::new()),
            livez: Arc::new(LivezState::new()),
            config_apply_age: Some(Arc::new(|| None)),
            runtime_status: Arc::new(ModelRuntimeStatusTracker::new()),
            usage_sink: UsageSink::disabled(),
            otlp_fan_out: fan_out,
            request_body_limit_bytes: cfg.request_body_limit_bytes,
            request_body_stall_timeout: None,
            real_ip: Arc::new(ResolvedRealIp::from_config(&cfg.real_ip)),
            request_id_accept: cfg
                .request_id
                .parse_accept_headers()
                .unwrap_or_default()
                .into(),
            url_rewrites: crate::rewrite::compile(&cfg.url_rewrites),
            expose_debug_headers: cfg.expose_debug_headers,
            billed_batches: Arc::new(dashmap::DashSet::new()),
            id_signing_key: None,
            client_classifier: Arc::new(ClientTypeClassifier::builtin()),
            default_retries: aisix_core::config::DEFAULT_UPSTREAM_RETRIES,
            default_timeouts: crate::routing::TimeoutDefaults::default(),
        })
    }

    /// Full constructor used by the server bootstrap — lets the same
    /// Metrics handle be shared with the admin `/metrics` endpoint and
    /// lets the caller supply the configured cache backends.
    ///
    /// `guardrail_index` builds the live index around this state's embedding
    /// dispatcher. Taken here rather than swapped in afterwards, because
    /// creating an index builds every guardrail of the configuration.
    pub fn with_components(
        snapshot: SnapshotHandle<AisixSnapshot>,
        hub: Arc<Hub>,
        limiter: Arc<Limiter>,
        metrics: Arc<Metrics>,
        cache: Option<CacheBackends>,
        cfg: &ProxyConfig,
        guardrail_index: impl FnOnce(aisix_guardrails::GuardrailEmbedderSlot) -> Arc<LiveGuardrailIndex>,
    ) -> Self {
        let semantic_cache = Arc::new(crate::semantic::SemanticVectorCache::default());
        let shared_store: Arc<dyn aisix_mcp::SharedStore> =
            Arc::new(aisix_mcp::MemoryStore::default());
        let guardrail_index =
            guardrail_index(guardrail_embedder_slot(&hub, &snapshot, &semantic_cache));
        // The bootstrap constructor is the one place the tracker gets a
        // metrics sink + snapshot handle, so cooldown transitions emit
        // `aisix_deployment_*`. Clone both before they are moved into the
        // struct below. Both trackers consult one shared BookkeepingFlags
        // so the "does any configured consumer read this?" answer can't
        // drift between them.
        let bookkeeping_flags = crate::health::BookkeepingFlags::new(snapshot.clone());
        let runtime_status = Arc::new(ModelRuntimeStatusTracker::with_observability(
            metrics.clone(),
            snapshot.clone(),
            Arc::clone(&bookkeeping_flags),
        ));
        let fan_out = OtlpHttpFanOut::with_metrics((*metrics).clone());
        Self::from_inner(ProxyStateInner {
            snapshot,
            hub,
            limiter,
            policy_index: Arc::new(crate::policy_index::LivePolicyIndex::default()),
            resource_tags: Arc::default(),
            jwt_bindings: Arc::new(crate::jwt_index::LiveJwtBindings::default()),
            metrics,
            cache,
            routing: Arc::new(RoutingRegistry::new()),
            semantic_cache,
            guardrail_index,
            pricing: Arc::new(LivePricingIndex::new()),
            mcp_servers: Arc::new(LiveMcpServerIndex::new()),
            mcp_oauth: Arc::new(aisix_mcp::UserOAuthManager::new(Arc::clone(&shared_store))),
            session_pins: Arc::new(crate::session_affinity::SessionPins::new(shared_store)),
            budgets: Arc::new(crate::budget::LiveBudgetIndex::default()),
            managed: false,
            health: Arc::new(HealthTracker::with_flags(bookkeeping_flags)),
            livez: Arc::new(LivezState::new()),
            config_apply_age: Some(Arc::new(|| None)),
            runtime_status,
            usage_sink: UsageSink::disabled(),
            otlp_fan_out: fan_out,
            request_body_limit_bytes: cfg.request_body_limit_bytes,
            request_body_stall_timeout: None,
            real_ip: Arc::new(ResolvedRealIp::from_config(&cfg.real_ip)),
            request_id_accept: cfg
                .request_id
                .parse_accept_headers()
                .unwrap_or_default()
                .into(),
            url_rewrites: crate::rewrite::compile(&cfg.url_rewrites),
            expose_debug_headers: cfg.expose_debug_headers,
            billed_batches: Arc::new(dashmap::DashSet::new()),
            id_signing_key: None,
            client_classifier: Arc::new(ClientTypeClassifier::builtin()),
            default_retries: aisix_core::config::DEFAULT_UPSTREAM_RETRIES,
            default_timeouts: crate::routing::TimeoutDefaults::default(),
        })
    }

    fn from_inner(inner: ProxyStateInner) -> Self {
        Self {
            inner: Arc::new(inner),
        }
    }

    /// Disable caching on an existing state. Used by tests that need
    /// every request to reach wiremock.
    pub fn without_cache(mut self) -> Self {
        Arc::make_mut(&mut self.inner).cache = None;
        self
    }

    /// Replace the guardrail index, for tests that substitute a
    /// deterministic one via `LiveGuardrailIndex::new(stub_handle, None)`.
    pub fn with_guardrail_index(mut self, index: Arc<LiveGuardrailIndex>) -> Self {
        Arc::make_mut(&mut self.inner).guardrail_index = index;
        self
    }

    /// Swap in the classifier compiled from
    /// `observability.metrics.client_type_rules` (AISIX-Cloud#1045).
    /// Default is built-ins only.
    pub fn with_client_classifier(mut self, classifier: Arc<ClientTypeClassifier>) -> Self {
        Arc::make_mut(&mut self.inner).client_classifier = classifier;
        self
    }

    /// Apply the deployment-wide `upstream.retries` budget. Default is
    /// [`aisix_core::config::DEFAULT_UPSTREAM_RETRIES`].
    pub fn with_default_retries(mut self, retries: u32) -> Self {
        Arc::make_mut(&mut self.inner).default_retries = retries;
        self
    }

    /// Apply the deployment-wide `upstream.timeout_ms` /
    /// `upstream.stream_timeout_ms` defaults, with `0` meaning "no
    /// default at that slot".
    pub fn with_default_timeouts(mut self, timeout_ms: u64, stream_timeout_ms: u64) -> Self {
        Arc::make_mut(&mut self.inner).default_timeouts = crate::routing::TimeoutDefaults {
            request: (timeout_ms > 0).then(|| std::time::Duration::from_millis(timeout_ms)),
            stream: (stream_timeout_ms > 0)
                .then(|| std::time::Duration::from_millis(stream_timeout_ms)),
        };
        self
    }

    /// Attach a CP-side usage telemetry sink. Default is `disabled()`;
    /// the server bootstrap calls this in managed mode after spawning
    /// the sender worker.
    /// Keep per-user MCP tokens and semantic session pins in `store` rather
    /// than in this process.
    pub fn with_shared_store(mut self, store: Arc<dyn aisix_mcp::SharedStore>) -> Self {
        let inner = Arc::make_mut(&mut self.inner);
        inner.mcp_oauth = Arc::new(aisix_mcp::UserOAuthManager::new(Arc::clone(&store)));
        inner.session_pins = Arc::new(crate::session_affinity::SessionPins::new(store));
        self
    }

    /// Apply the startup `id_signing_key`.
    pub fn with_id_signing_key(mut self, secret: Option<aisix_core::models::HmacSecret>) -> Self {
        Arc::make_mut(&mut self.inner).id_signing_key = secret;
        self
    }

    pub fn with_request_body_stall_timeout(mut self, timeout: Option<std::time::Duration>) -> Self {
        self.request_body_stall_timeout = timeout;
        self
    }

    pub fn with_usage_sink(mut self, sink: UsageSink) -> Self {
        Arc::make_mut(&mut self.inner).usage_sink = sink;
        self
    }

    /// Wire the config-freshness probe used by `GET /readyz` (#591). The
    /// closure returns the time since the etcd watch last applied config.
    pub fn with_config_apply_age(
        mut self,
        probe: Arc<dyn Fn() -> Option<std::time::Duration> + Send + Sync>,
    ) -> Self {
        Arc::make_mut(&mut self.inner).config_apply_age = Some(probe);
        self
    }

    /// Report the config as always fresh for `GET /readyz`. For file mode
    /// and for tests or callers that intentionally do not wire a
    /// config-freshness probe. Shutdown still makes the instance unready.
    pub fn with_config_always_fresh(self) -> Self {
        self.with_config_apply_age(Arc::new(|| Some(std::time::Duration::ZERO)))
    }
}

#[cfg(test)]
mod tests {

    // The re-arm is the only direction of this latch that can cause
    // SILENCE — a latch stuck set means the NEXT outage reports at debug
    // and nobody hears about it — and it has already been got wrong once
    // (a semantic HIT did not re-arm). Without this test, deleting the
    // re-arm leaves every other test green.
    #[test]
    fn a_second_outage_is_reported_again() {
        let b = super::CacheBackends::memory_only();
        assert!(b.note_exact_failure(), "the first failure reports");
        assert!(!b.note_exact_failure(), "the rest of the outage is quiet");
        b.note_exact_success();
        assert!(b.note_exact_failure(), "a later outage must report again");
    }

    // The two halves fail and recover independently — one connection is
    // exact-KV and the other is vector search — so neither latch may
    // speak for the other.
    #[test]
    fn the_two_cache_halves_latch_independently() {
        let b = super::CacheBackends::memory_only();
        assert!(b.note_exact_failure());
        assert!(
            b.note_semantic_failure(),
            "the exact half's outage must not silence the semantic one"
        );
        b.note_exact_success();
        assert!(
            !b.note_semantic_failure(),
            "and recovering the exact half must not re-arm the semantic one"
        );
    }
    use super::ProxyState;
    use aisix_core::snapshot::SnapshotHandle;
    use aisix_core::{AisixSnapshot, ProxyConfig};
    use aisix_gateway::Hub;
    use std::sync::Arc;

    fn test_state() -> ProxyState {
        ProxyState::new(
            SnapshotHandle::new(AisixSnapshot::new()),
            Arc::new(Hub::new()),
            &ProxyConfig {
                addr: "127.0.0.1:0".into(),
                request_body_limit_bytes: 1_048_576,
                tls: None,
                listeners: Vec::new(),
                real_ip: Default::default(),
                request_id: Default::default(),
                workers: None,
                max_connections_per_worker: 2048,
                url_rewrites: Vec::new(),
                expose_debug_headers: false,
            },
        )
    }

    #[test]
    fn proxy_state_clone_shares_one_inner_and_mutation_is_copy_on_write() {
        assert_eq!(
            std::mem::size_of::<ProxyState>(),
            std::mem::size_of::<Arc<()>>()
        );

        let original = test_state();
        assert_eq!(Arc::strong_count(&original.inner), 1);

        let mut cloned = original.clone();
        assert!(Arc::ptr_eq(&original.inner, &cloned.inner));
        assert_eq!(Arc::strong_count(&original.inner), 2);

        cloned.cache = None;
        assert!(!Arc::ptr_eq(&original.inner, &cloned.inner));
        assert!(original.cache.is_some());
        assert!(cloned.cache.is_none());

        let configured = original.clone().with_default_retries(99);
        assert!(!Arc::ptr_eq(&original.inner, &configured.inner));
        assert_ne!(original.default_retries, 99);
        assert_eq!(configured.default_retries, 99);
    }
}
