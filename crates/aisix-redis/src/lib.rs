//! Shared Redis connection layer for the response cache
//! ([`aisix-cache`]) and the shared rate-limit counter store
//! ([`aisix-ratelimit`]).
//!
//! Both subsystems used to hold a single-node [`ConnectionManager`]
//! directly. This crate factors the connection out behind one
//! [`RedisConn`] so the operator can pick the topology with
//! `redis.mode` — `single`, `cluster`, or `sentinel` — and both
//! subsystems support all three without each re-implementing the
//! dispatch (and drifting apart).
//!
//! A live connection is obtained per operation via
//! [`RedisConn::acquire`], which yields a [`RedisConnHandle`] that
//! implements [`redis::aio::ConnectionLike`], so existing call sites
//! keep running `Script::invoke_async`/`cmd().query_async` against it
//! unchanged.
//!
//! - **single** — a [`ConnectionManager`] (transparent reconnect). The
//!   handle is a cheap clone; `acquire` never fails.
//! - **cluster** — a [`cluster_async::ClusterConnection`] that discovers
//!   the slot topology and reconnects internally. The handle is a cheap
//!   clone; `acquire` never fails. NOTE: scripts that touch multiple keys
//!   must declare a key carrying the bucket hash tag so the `EVAL` routes
//!   to the slot owning every key it touches — callers are responsible
//!   for that (see `aisix-ratelimit`).
//! - **sentinel** — the sentinels are asked for the current master of
//!   `master_name`, and the connection goes to it.
//!
//! # When a connection is opened again
//!
//! The same rules hold for all three modes, and none of them runs on the
//! request path:
//!
//! - **Redis stopped answering** (an I/O error or a timeout) opens the
//!   breaker below. Its prober opens every connection of the subsystem
//!   again — the driver's own reconnect can give up for good, keep using a
//!   stale address, or lose the connection again while it sits idle — and
//!   closes the breaker once each new connection has answered a command.
//! - **Redis answered that this node cannot serve the command**
//!   ([`is_wrong_node`]: `READONLY`, `MASTERDOWN`, `LOADING`) opens every
//!   connection again in the background, at most once per
//!   [`BREAKER_WINDOW`], and leaves the breaker alone.
//! - **Any other reply** (`OOM`, `MISCONF`, `NOREPLICAS`, a script error)
//!   changes nothing: a new connection would get the same answer.
//!
//! # Bounded failure
//!
//! Every consumer of this layer fails **open** on a Redis error — the
//! rate limiter degrades to per-replica counters, the caches to a miss —
//! but that only helps if the error *arrives*. A peer that stops
//! answering without closing the socket (host down, network partition, a
//! stopped container) leaves a command blocked on TCP retransmission for
//! minutes, so the fallback is never reached and the request hangs.
//!
//! Two mechanisms, both applied here so no consumer can forget them:
//!
//! - **A timeout on every command and every connection attempt**, from
//!   `redis.timeout_secs` (default 5s). It is set natively on the driver
//!   for all three topologies *and* enforced around each command, because
//!   the native response timeout does not cover time spent waiting on the
//!   connection manager's own in-progress reconnect — which is where the
//!   remaining unbounded wait lived.
//! - **A cool-off breaker, shared per subsystem.** Paying the timeout on *every* request during
//!   an outage is still a several-second latency floor for as long as the
//!   outage lasts. After a connectivity failure the subsystem is held
//!   open for [`BREAKER_WINDOW`] — 30s, long enough to span an upstream
//!   call so a request's cache write is still covered by the cool-off its
//!   cache read opened; commands issued inside that window
//!   return an error immediately, with no round trip, so each consumer's
//!   existing fail-open branch runs at once.
//! - **A background prober closes it.** Opening the breaker starts a task
//!   that opens the subsystem's connections again when the window expires,
//!   closes the breaker on success and re-arms the window on failure.
//!   Business commands keep short-circuiting until it closes, so none of
//!   them is ever the half-open probe. A connection the peer closed is
//!   re-tested at once instead of after a window: the server is usually
//!   there, having only dropped an idle connection.
//!   What the probe proves is narrower than what a business command would:
//!   a server that answers it while the operations this subsystem actually
//!   runs keep timing out (a loaded vector search, a partly-down cluster)
//!   closes the breaker, and the commands behind it each pay one budget
//!   until the first failure re-opens it. That is one window's worth of
//!   concurrent commands rather than one command — bounded, and the
//!   alternative is billing a caller for detection on every window of
//!   every outage.
//!
//! The same reasoning applies to the connection a subsystem opens at
//! **boot**, which nothing else bounds: [`connect_bounded`] spends at
//! most one budget there, because the driver's own retry schedule for
//! the initial connect is measured in minutes and boot holds the
//! listeners closed while it runs.
//!
//! The breaker belongs to a **subsystem**, not to a connection — see
//! [`FailurePolicy`]. A subsystem may hold several connections (the cache
//! holds two: exact-KV and vector search) and one request touches all of
//! them, so a per-connection breaker let a single request pay the budget
//! once per connection.
//!
//! Breaker short-circuits are ordinary `Err`s, so they are counted by the
//! consumers' existing `aisix_redis_failures_total{operation=...}` calls
//! with no new metric.

use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use aisix_core::{RedisConnConfig, RedisMode};
use redis::aio::{
    ConnectionLike, ConnectionManager, ConnectionManagerConfig, MultiplexedConnection,
};
use redis::cluster::ClusterClient;
use redis::cluster_async::ClusterConnection;
use redis::{AsyncConnectionConfig, FromRedisValue, IntoConnectionInfo, RedisResult};

/// How long commands short-circuit after a connectivity failure. Fixed,
/// not configurable: it trades at most this much staleness (a Redis that
/// recovered mid-window is not noticed until the window ends) for a hard
/// ceiling on how often a request pays the full timeout during an outage.
///
/// Sized to outlast an upstream call, not to be a small multiple of the
/// command budget. A request's cache read and its cache write straddle
/// the upstream leg, so a window shorter than that leg leaves the write
/// to find the cool-off expired and pay the budget a second time — which
/// is what a 5s window did, since the non-streaming completions this
/// cache stores routinely take longer than that.
pub const BREAKER_WINDOW: Duration = Duration::from_secs(30);

/// A [`RedisConn`] that may not exist yet, shared by every operation of
/// one subsystem.
///
/// A Redis that is unreachable when the gateway starts must not keep it
/// from binding its listeners, so a subsystem carries on with the slot
/// empty and a background task fills it in when Redis answers. An empty
/// slot is the state a mid-flight outage already puts the subsystem in —
/// every operation gets a connectivity error and runs its existing
/// fail-open branch — which is why no consumer needs a branch of its own
/// for it.
///
/// `ArcSwapOption` rather than a lock around the value: cloning a
/// `RedisConn` out per operation is a deep clone of the driver's
/// connection info (host, username, password), and [`RedisConn::acquire`]
/// already makes one of those internally.
#[derive(Clone)]
pub struct ConnSlot(Arc<arc_swap::ArcSwapOption<RedisConn>>);

impl ConnSlot {
    pub fn filled(conn: RedisConn) -> Self {
        Self(Arc::new(arc_swap::ArcSwapOption::from_pointee(conn)))
    }

    pub fn empty() -> Self {
        Self(Arc::new(arc_swap::ArcSwapOption::empty()))
    }

    pub fn attach(&self, conn: RedisConn) {
        self.0.store(Some(Arc::new(conn)));
    }

    /// Whether a connection has landed, so a retry loop does not re-dial
    /// a slot it already filled.
    pub fn is_attached(&self) -> bool {
        self.get().is_some()
    }

    fn get(&self) -> Option<Arc<RedisConn>> {
        self.0.load_full()
    }

    /// A live handle, or the error that makes the caller fail open.
    pub async fn acquire(&self) -> RedisResult<RedisConnHandle> {
        match self.get() {
            Some(conn) => conn.acquire().await,
            None => Err(not_connected_error()),
        }
    }
}

/// A long-lived Redis client handle. Cheap to [`Clone`] (it is
/// `Arc`-backed). Build one with [`connect`].
#[derive(Clone)]
pub struct RedisConn {
    link: Arc<Link>,
    guard: Arc<Guard>,
}

/// One connection of a subsystem, and what it takes to open it again.
struct Link {
    dialer: Dialer,
    mode: RedisMode,
    timeout: Duration,
    /// What opening it may spend, see [`discovery_budget`].
    dial_budget: Duration,
    live: arc_swap::ArcSwap<LiveConn>,
}

impl Link {
    /// Open the connection again and use it from now on. Commands already
    /// running finish on the old one.
    async fn reopen(&self) -> RedisResult<()> {
        let mut conn = tokio::time::timeout(self.dial_budget, self.dialer.dial(self.timeout))
            .await
            .map_err(|_| connect_timed_out_error(self.dial_budget, self.timeout))??;
        match prove_with(&mut conn, proof_command(self.mode), self.timeout).await {
            Err(e)
                if e.is_io_error() || classify_connect_failure(&e) == ConnectFailure::Refused =>
            {
                return Err(e)
            }
            // Any other reply is still Redis answering.
            _ => {}
        }
        self.live.store(Arc::new(conn));
        Ok(())
    }
}

async fn reopen_all(links: &[Arc<Link>]) -> RedisResult<()> {
    for link in links {
        link.reopen().await?;
    }
    Ok(())
}

// `Single` (the hot, common path) is the largest variant; boxing it to
// equalize variant size would add an allocation to the common case to
// shrink the rarer ones — not worth it for a handful of instances.
#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
enum LiveConn {
    Single(ConnectionManager),
    Cluster(ClusterConnection),
    Sentinel(MultiplexedConnection),
}

/// How each mode opens a connection.
#[allow(clippy::large_enum_variant)]
enum Dialer {
    Single(redis::Client),
    Cluster(ClusterClient),
    Sentinel(SentinelDialer),
}

impl Dialer {
    /// One attempt. The driver's own retry schedule for `single` waits
    /// minutes and reports only its last error.
    async fn dial(&self, timeout: Duration) -> RedisResult<LiveConn> {
        Ok(match self {
            Dialer::Single(client) => {
                let cfg = ConnectionManagerConfig::new()
                    .set_connection_timeout(timeout)
                    .set_response_timeout(timeout)
                    .set_number_of_retries(0);
                LiveConn::Single(ConnectionManager::new_with_config(client.clone(), cfg).await?)
            }
            Dialer::Cluster(client) => LiveConn::Cluster(client.get_async_connection().await?),
            Dialer::Sentinel(dialer) => LiveConn::Sentinel(dialer.dial(timeout).await?),
        })
    }
}

/// Finds the master through the sentinels and connects to it. The driver's
/// own sentinel client puts no deadline on a sentinel it is asking and
/// stops at the first one that answers, so one unreachable or outdated
/// sentinel would hide the others.
struct SentinelDialer {
    sentinels: Vec<redis::Client>,
    master_name: String,
    tls: Option<redis::TlsCertificates>,
    /// `Some(insecure)` when the master is reached over TLS.
    master_tls: Option<bool>,
    master_settings: redis::RedisConnectionInfo,
}

impl SentinelDialer {
    async fn dial(&self, timeout: Duration) -> RedisResult<MultiplexedConnection> {
        let mut tried = Vec::new();
        let mut failure: Option<redis::RedisError> = None;
        for sentinel in &self.sentinels {
            let attempt = match ask_sentinel(sentinel, &self.master_name, timeout).await {
                Ok(addr) if tried.contains(&addr) => continue,
                Ok(addr) => {
                    tried.push(addr.clone());
                    tokio::time::timeout(timeout, self.connect_master(addr, timeout))
                        .await
                        .unwrap_or_else(|_| Err(timed_out_error(timeout)))
                }
                Err(e) => Err(e),
            };
            match attempt {
                Ok(conn) => return Ok(conn),
                // A refusal says what to fix; keep it over a later sentinel
                // that is merely unreachable.
                Err(e) => {
                    if !failure
                        .as_ref()
                        .is_some_and(|f| classify_connect_failure(f) == ConnectFailure::Refused)
                    {
                        failure = Some(e);
                    }
                }
            }
        }
        // `InvalidClientConfig` is also what a host name resolving to
        // nothing raises, and here it must not read as a local error.
        Err(failure
            .filter(|e| !is_boot_fatal(e))
            .unwrap_or_else(master_not_found_error))
    }

    async fn connect_master(
        &self,
        (host, port): (String, u16),
        timeout: Duration,
    ) -> RedisResult<MultiplexedConnection> {
        let addr = match self.master_tls {
            None => redis::ConnectionAddr::Tcp(host, port),
            Some(insecure) => redis::ConnectionAddr::TcpTls {
                host,
                port,
                insecure,
                tls_params: None,
            },
        };
        let mut conn = open_client(
            redis::ConnectionInfo {
                addr,
                redis: self.master_settings.clone(),
            },
            &self.tls,
        )?
        .get_multiplexed_async_connection_with_config(&conn_config(timeout))
        .await?;
        // A sentinel cut off from the others keeps naming the old master.
        let role: Vec<redis::Value> = redis::cmd("ROLE").query_async(&mut conn).await?;
        let is_master = role
            .first()
            .and_then(|r| String::from_redis_value(r).ok())
            .is_some_and(|r| r == "master");
        if is_master {
            Ok(conn)
        } else {
            Err(master_not_found_error())
        }
    }
}

fn master_not_found_error() -> redis::RedisError {
    redis::RedisError::from((
        redis::ErrorKind::MasterNameNotFoundBySentinel,
        "no sentinel named a reachable master",
    ))
}

/// The master's address according to one sentinel.
async fn ask_sentinel(
    sentinel: &redis::Client,
    master_name: &str,
    timeout: Duration,
) -> RedisResult<(String, u16)> {
    tokio::time::timeout(timeout, async {
        let mut conn = sentinel
            .get_multiplexed_async_connection_with_config(&conn_config(timeout))
            .await?;
        redis::cmd("SENTINEL")
            .arg("get-master-addr-by-name")
            .arg(master_name)
            .query_async::<Option<(String, u16)>>(&mut conn)
            .await?
            .ok_or_else(master_not_found_error)
    })
    .await
    .unwrap_or_else(|_| Err(timed_out_error(timeout)))
}

/// A live connection usable for one or more operations. Implements
/// [`ConnectionLike`] by delegating to the underlying connection, with
/// the timeout and breaker of the [`RedisConn`] it came from applied to
/// every command.
pub struct RedisConnHandle {
    inner: LiveConn,
    guard: Arc<Guard>,
}

/// One command budget and one breaker. Reached through [`FailurePolicy`],
/// which is what decides how widely it is shared.
struct Guard {
    timeout: Duration,
    breaker: Breaker,
    /// Every connection opened against this policy, for the background
    /// prober and [`Guard::refresh`] to open again. Weak, so a connection
    /// its subsystem has dropped is not kept alive or tested.
    links: std::sync::Mutex<Vec<Weak<Link>>>,
    /// The runtime the first connection was opened on, where every later one
    /// is opened too: a connection is driven by the runtime that opened it,
    /// and the one a request runs on is a single proxy worker's.
    runtime: std::sync::OnceLock<tokio::runtime::Handle>,
}

/// The failure policy of one Redis **subsystem**: a command budget and a
/// cool-off window shared by every connection that subsystem opens.
///
/// A subsystem is the unit that fails open together, and it is not the
/// same thing as a connection. The cache is one subsystem holding two
/// connections — exact-KV and vector search — and a single chat request
/// touches both twice: exact lookup, semantic lookup, exact write,
/// semantic write. With a breaker per connection each of those four
/// operations found a breaker that no earlier operation had opened, so
/// one request against a black-holed Redis paid the budget four times
/// (measured: 20s at the default 5s budget). Sharing the policy makes the
/// first failure short-circuit the operations that follow it inside the
/// cool-off window.
///
/// The two lookups run back to back, but the two writes run after the
/// upstream call, so this holds for a whole request only while
/// [`BREAKER_WINDOW`] outlasts that upstream leg — which is why the
/// window is 30s rather than a small multiple of the budget. A request
/// whose upstream call runs longer than the window still finds it
/// expired and pays a second budget on the write that follows.
///
/// Sharing the policy does NOT share the connection: the two cache
/// connections stay separate so they do not serialize on one pipeline.
///
/// One policy per `redis:` config block. The rate limiter reads a
/// different block and is a different subsystem, so it holds its own —
/// a Redis outage that is really one outage still costs a request one
/// budget for the cache and one for the limiter, which is the price of
/// letting the two degrade independently.
#[derive(Clone)]
pub struct FailurePolicy(Arc<Guard>);

impl FailurePolicy {
    /// Build the policy for one `redis:` config block. Pass the same
    /// value to every [`connect_with`] call for that block.
    pub fn new(cfg: &RedisConnConfig) -> Self {
        Self(Arc::new(Guard {
            // `validate` rejects 0, but this type is constructible from a
            // hand-built config in tests; clamping keeps "no budget at
            // all" unreachable rather than merely unconfigurable.
            timeout: Duration::from_secs(cfg.timeout_secs.max(1)),
            breaker: Breaker::new(BREAKER_WINDOW),
            links: Default::default(),
            runtime: Default::default(),
        }))
    }
}

impl Guard {
    /// Run one Redis operation under the breaker and the command budget.
    ///
    /// A success closes the breaker; a *connectivity* failure or a
    /// timeout opens it. A failure the server itself reported (a script
    /// error, `WRONGTYPE`, an ACL refusal) is returned untouched — Redis
    /// answered, so short-circuiting the subsystem's next half minute of
    /// traffic would be wrong.
    async fn run<T>(
        guard: &Arc<Self>,
        fut: impl std::future::Future<Output = RedisResult<T>>,
    ) -> RedisResult<T> {
        // The generation `admit` returns is read before the await, because
        // a command already in flight when the outage began can land its
        // success after a *concurrent* command opened the breaker, and
        // closing on that stale evidence would send the requests behind it
        // back into the full budget.
        let Some(seen) = guard.breaker.admit() else {
            return Err(breaker_open_error());
        };
        match tokio::time::timeout(guard.timeout, fut).await {
            Ok(Ok(v)) => {
                guard.breaker.close_unless_reopened(seen);
                Ok(v)
            }
            Ok(Err(e)) => {
                // `is_io_error` is the whole test: `is_timeout` and
                // `is_connection_dropped` are strict subsets of it, and
                // the connectivity errors that are NOT io errors —
                // `ClusterConnectionNotFound`, `MasterNameNotFoundBySentinel`
                // — return instantly, so the caller already failed open
                // without paying anything and has nothing to cool off from.
                if e.is_io_error() {
                    Self::trip(guard, e.is_connection_dropped());
                }
                Err(e)
            }
            Err(_) => {
                Self::trip(guard, false);
                Err(timed_out_error(guard.timeout))
            }
        }
    }

    /// Open the breaker and put a background prober in charge of closing
    /// it, so the command that re-tests Redis is never a business one.
    /// `dropped` is a connection the peer closed, which is re-tested at
    /// once.
    ///
    /// Without a registered connection there is nothing to probe with —
    /// the only way in is a failure during [`connect_with`] itself, before
    /// any connection exists — and the breaker falls back to admitting one
    /// caller once the window expires, or it would never close at all.
    fn trip(guard: &Arc<Self>, dropped: bool) {
        guard.breaker.open(dropped);
        if guard.links().is_empty() {
            return;
        }
        let Some(claim) = guard.breaker.claim_prober() else {
            return;
        };
        guard.spawn(probe_until_closed(Arc::clone(guard), claim));
    }

    /// Run `task` where the connections are driven. Only called once a
    /// connection is registered, which is what sets the runtime.
    fn spawn(&self, task: impl std::future::Future<Output = ()> + Send + 'static) {
        if let Some(runtime) = self.runtime.get() {
            runtime.spawn(task);
        }
    }

    /// Open the subsystem's connections again in the background, at most
    /// once per window. The breaker stays as it is: Redis answered. A
    /// failed attempt does not use the window up, or a failover would last
    /// that long whenever the old master steps down before the sentinels
    /// name a new one.
    fn refresh(guard: &Arc<Self>) {
        if !guard.breaker.claim_refresh() {
            return;
        }
        let task = Arc::clone(guard);
        guard.spawn(async move {
            let guard = task;
            match reopen_all(&guard.links()).await {
                Ok(()) => tracing::info!(
                    target: "aisix::redis",
                    "redis answered from a node that cannot serve; reconnected"
                ),
                Err(e) => {
                    tracing::debug!(
                        target: "aisix::redis",
                        error = %e,
                        "redis answered from a node that cannot serve; reconnecting failed"
                    );
                    tokio::time::sleep(REFRESH_RETRY_WAIT).await;
                    guard.breaker.lock().refreshed_at = None;
                }
            }
        });
    }

    fn links(&self) -> Vec<Arc<Link>> {
        let mut links = lock(&self.links);
        links.retain(|l| l.strong_count() > 0);
        links.iter().filter_map(Weak::upgrade).collect()
    }
}

/// How long after a failed [`Guard::refresh`] the next one may run.
const REFRESH_RETRY_WAIT: Duration = Duration::from_secs(1);

/// Re-test Redis until the breaker closes, by opening every connection
/// again. Runs detached, off the request path; exactly one of these exists
/// per open breaker ([`Breaker::claim_prober`]).
async fn probe_until_closed(guard: Arc<Guard>, claim: u64) {
    let mut wait = guard.breaker.probe_delay();
    loop {
        let links = guard.links();
        if links.is_empty() {
            return;
        }
        // What one probe can cost at worst. `timeout_secs` has no upper
        // bound, so a deadline sized on a constant would expire under a
        // live prober on some configurations and let callers pay the
        // budget after all.
        let probe_budget: Duration = links.iter().map(|l| l.dial_budget + l.timeout).sum();
        if !guard.breaker.hold_off(claim, wait + probe_budget) {
            return;
        }
        tokio::time::sleep(wait).await;
        let seen = guard.breaker.generation();
        match reopen_all(&links).await {
            Ok(()) => {
                if guard.breaker.close_from_prober(claim, seen) {
                    tracing::info!(
                        target: "aisix::redis",
                        "redis answered the cool-off probe; commands resume"
                    );
                    return;
                }
                // A command that was already in flight when the outage
                // began landed its failure while this probe ran. Its
                // evidence is newer than this probe's — keep probing.
                wait = guard.breaker.probe_delay();
            }
            Err(e) => {
                tracing::debug!(
                    target: "aisix::redis",
                    error = %e,
                    window_secs = guard.breaker.window.as_secs(),
                    "redis cool-off probe failed; commands keep short-circuiting"
                );
                wait = guard.breaker.window;
            }
        }
    }
}

/// Whether a reply says the node on this connection cannot serve commands
/// where another one might: a demoted master, a replica that lost its
/// master, a node still loading its data.
fn is_wrong_node(code: &str, detail: Option<&str>) -> bool {
    matches!(code, "READONLY" | "MASTERDOWN" | "LOADING")
        // Before Redis 7 an error raised by a command inside a script is
        // reported as `ERR` with the original error in its text.
        || detail.is_some_and(|d| d.contains("-READONLY "))
}

fn error_is_wrong_node(e: &redis::RedisError) -> bool {
    is_wrong_node(e.code().unwrap_or_default(), e.detail())
}

/// A server error reaches this layer as a value, except in `cluster` mode.
fn value_is_wrong_node(v: &redis::Value) -> bool {
    matches!(v, redis::Value::ServerError(e) if is_wrong_node(e.code(), e.details()))
}

/// Nothing under these locks can panic, so they cannot be poisoned;
/// taking the value through a poisoned guard would be equally correct if
/// one ever were.
fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A fixed-window cool-off. Open until `open_until` has passed, then the
/// next command probes Redis for real.
///
/// `generation` counts openings, so a success can tell "the breaker I saw
/// closed when I started" from "a breaker something else opened while I
/// was in flight". A plain timestamp comparison cannot: the two events
/// are microseconds apart.
struct Breaker {
    window: Duration,
    state: std::sync::Mutex<BreakerState>,
}

#[derive(Default)]
struct BreakerState {
    open_until: Option<Instant>,
    generation: u64,
    /// Whether the latest opening was a connection the peer closed.
    dropped: bool,
    /// When [`Guard::refresh`] last ran.
    refreshed_at: Option<Instant>,
    /// The prober in charge of closing this breaker, if any. An id rather
    /// than a flag, because the claim can change hands: a prober whose
    /// deadline lapsed has it taken back by the caller that got through,
    /// and the failure of THAT caller starts a replacement. The original
    /// must not then renew the replacement's window or close the breaker
    /// on evidence the replacement never asked for — with a flag, both
    /// would read as "a prober is in charge" and both probers would run
    /// on one connection.
    prober: Option<u64>,
    /// Ids handed out so far, so a returning prober cannot match a
    /// claim it no longer owns.
    claims: u64,
}

impl Breaker {
    fn new(window: Duration) -> Self {
        Self {
            window,
            state: std::sync::Mutex::new(BreakerState::default()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BreakerState> {
        lock(&self.state)
    }

    /// True once something has closed the breaker on evidence, rather
    /// than its window merely having expired with nothing to show for it.
    #[cfg(test)]
    fn is_closed(&self) -> bool {
        self.lock().open_until.is_none()
    }

    /// Whether a caller arriving now is held off. ONE predicate, read by
    /// both the pre-flight check on [`RedisConn::acquire`] and by
    /// [`Breaker::admit`] — a caller the pre-flight check turns away
    /// never reaches `admit`, so anything `admit` alone knew (a grace
    /// period, a fallback) would never be reached on the request path at
    /// all, and the breaker could latch open for the life of the process.
    ///
    /// A live prober is expressed as a deadline in the future rather than
    /// as a flag, precisely so it needs no second predicate: it claims
    /// the sleep AND the probe that follows before each round
    /// ([`Breaker::hold_off`]), and one that stopped without closing the
    /// breaker simply lets its deadline pass.
    fn is_open(&self) -> bool {
        let st = self.lock();
        st.open_until.is_some_and(|until| Instant::now() < until)
    }

    /// Decide whether this command reaches Redis, and hand back the
    /// generation it is allowed to close.
    ///
    /// `None` short-circuits. While a prober is in charge that is every
    /// caller, until the prober itself closes the breaker — the point of
    /// the prober being that a re-test against an unreachable Redis costs
    /// the full command budget, and no business request should pay it.
    ///
    /// The last arm is the no-prober fallback ([`Guard::trip`]): one
    /// caller is admitted once the window expires and the window is
    /// re-armed behind it, so commands arriving while that probe is in
    /// flight still short-circuit instead of all paying the budget.
    fn admit(&self) -> Option<u64> {
        let mut st = self.lock();
        match st.open_until {
            None => Some(st.generation),
            Some(until) if Instant::now() < until => None,
            // The deadline has passed: either no prober was ever
            // registered (a failure during `connect_with` itself), or the
            // one that claimed it stopped without closing the breaker —
            // its task was dropped, or the runtime is gone. Either way,
            // admit one caller and re-arm behind it, which is what the
            // window alone used to do; releasing the claim also lets the
            // next failure start a fresh prober.
            Some(_) => {
                st.prober = None;
                st.open_until = Some(Instant::now() + self.window);
                Some(st.generation)
            }
        }
    }

    fn open(&self, dropped: bool) {
        let mut st = self.lock();
        st.dropped = dropped;
        st.open_until = Some(Instant::now() + self.window);
        st.generation = st.generation.wrapping_add(1);
    }

    /// Take charge of probing, if nothing else already has. True means the
    /// caller must start the prober task; it stays true until that task
    /// closes the breaker.
    fn claim_prober(&self) -> Option<u64> {
        let mut st = self.lock();
        if st.prober.is_some() {
            return None;
        }
        st.claims += 1;
        st.prober = Some(st.claims);
        st.prober
    }

    /// How long to wait before re-testing Redis after the latest failure.
    fn probe_delay(&self) -> Duration {
        if self.lock().dropped {
            Duration::ZERO
        } else {
            self.window
        }
    }

    fn claim_refresh(&self) -> bool {
        let mut st = self.lock();
        let now = Instant::now();
        if st
            .refreshed_at
            .is_some_and(|at| now.duration_since(at) < self.window)
        {
            return false;
        }
        st.refreshed_at = Some(now);
        true
    }

    fn generation(&self) -> u64 {
        self.lock().generation
    }

    /// The prober claiming the next `for_` of short-circuiting: its wait
    /// plus the probe that follows, so nothing can read it as stopped
    /// while it is working. False means the claim is no longer this
    /// prober's — a caller took it back after the deadline passed, or the
    /// breaker closed — and the task must end rather than probe on;
    /// otherwise a second prober started meanwhile would double up, and
    /// the two would serialize on the same connection.
    fn hold_off(&self, claim: u64, for_: Duration) -> bool {
        let mut st = self.lock();
        if st.prober != Some(claim) {
            return false;
        }
        st.open_until = Some(Instant::now() + for_);
        true
    }

    /// Close the breaker on the prober's evidence and release the
    /// prober's claim. False when a failure newer than `seen` re-opened
    /// it, which leaves the claim in place — the prober keeps going.
    fn close_from_prober(&self, claim: u64, seen: u64) -> bool {
        let mut st = self.lock();
        if st.prober != Some(claim) || st.generation != seen {
            return false;
        }
        st.open_until = None;
        st.prober = None;
        true
    }

    /// Close the breaker unless it was opened after `seen` was read.
    fn close_unless_reopened(&self, seen: u64) {
        let mut st = self.lock();
        if st.generation == seen {
            st.open_until = None;
        }
    }
}

/// The error a short-circuited command returns. `IoError` so consumers
/// classify it exactly as they classify the real connectivity failure it
/// stands in for.
fn breaker_open_error() -> redis::RedisError {
    redis::RedisError::from((
        redis::ErrorKind::IoError,
        "redis is in a failure cool-off",
        format!(
            "a Redis command failed within the last {}s; commands short-circuit until the \
             cool-off expires so the caller's fallback runs without paying the timeout again",
            BREAKER_WINDOW.as_secs()
        ),
    ))
}

/// The error an operation gets while its subsystem holds no connection
/// yet — the state [`connect_bounded`] leaves behind when Redis is
/// unreachable at startup and the subsystem chose to carry on without
/// it. `IoError` for the same reason as [`breaker_open_error`]: every
/// consumer already classifies a connectivity failure as the cue to run
/// its fail-open branch, and this is one.
pub fn not_connected_error() -> redis::RedisError {
    redis::RedisError::from((
        redis::ErrorKind::IoError,
        "redis is not connected yet",
        "the backend was unreachable at startup; a background task keeps trying and \
         commands run on the local fallback until it attaches"
            .to_string(),
    ))
}

/// Why a connect failed, as far as it changes what an operator should
/// do about it.
///
/// Only [`ConnectFailure::Local`] ends a boot. The other two are served
/// degraded — per-replica counting, cache misses — with the background
/// re-attach still running, because both can come good without the
/// gateway being restarted: a server comes back, or an operator fixes
/// the credential on the server side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectFailure {
    /// Rejected before a packet was sent: a `url` the driver cannot
    /// parse, TLS material that will not read. Nothing about the network
    /// or the server can change it, and there is no degraded state worth
    /// entering — the operator has to edit the configuration and start
    /// again.
    Local,
    /// The server answered, and refused what we connected with: the
    /// credential, or a `database` it does not have. It is NOT an
    /// outage, and saying so sends an operator to the network for a
    /// server that replied in milliseconds — which is the whole reason
    /// this variant exists separately from the one below.
    Refused,
    /// Nothing usable answered inside the budget.
    Unreachable,
}

/// Classify a connect error.
pub fn classify_connect_failure(e: &redis::RedisError) -> ConnectFailure {
    // `InvalidClientConfig` is raised only by the URL parse and by
    // reading the TLS material — both of which happen before any socket.
    if e.kind() == redis::ErrorKind::InvalidClientConfig {
        return ConnectFailure::Local;
    }
    // Everything the server can say about what we connected with. The
    // handshake runs `AUTH` and `SELECT` and nothing else, so a
    // `ResponseError` from it is a refused `database`; a refused
    // credential arrives as `AuthenticationFailed` from the handshake,
    // or as the server's own `NOAUTH`/`WRONGPASS` against the proof
    // command when no credential was sent at all.
    //
    // `DENIED` is protected mode, which is a refusal the server spells
    // out in a sentence telling the operator exactly what to change —
    // and it arrives with no credential configured at all, so reporting
    // it as an outage sends them to the network instead of reading it.
    //
    // Deliberately NOT `NOPERM`: that answer comes from a connection the
    // server has already authenticated and only says this user may not
    // run this command — see [`prove_with`].
    //
    // One conflation stays, because the driver creates it: redis-rs
    // reports EVERY server error raised during `AUTH` as
    // `AuthenticationFailed` with a fixed message, discarding what the
    // server said. So a server refusing the handshake for a reason of
    // its own — `ERR max number of clients reached` — is reported here
    // as a refusal too. It is still not an outage, and the alternative
    // reading (call every refused credential an outage) is the failure
    // this whole classification exists to remove.
    if matches!(
        e.kind(),
        redis::ErrorKind::AuthenticationFailed | redis::ErrorKind::ResponseError
    ) || matches!(e.code(), Some("NOAUTH" | "WRONGPASS" | "DENIED"))
    {
        return ConnectFailure::Refused;
    }
    ConnectFailure::Unreachable
}

/// Whether a connect failure has to end the boot.
pub fn is_boot_fatal(e: &redis::RedisError) -> bool {
    classify_connect_failure(e) == ConnectFailure::Local
}

/// The word every line about a degraded backend carries, so the boot's
/// line and the periodic restatement cannot drift apart and so a
/// `reason=` filter finds both.
pub fn failure_reason(e: &redis::RedisError) -> &'static str {
    match classify_connect_failure(e) {
        ConnectFailure::Refused => "refused",
        // A `Local` failure never reaches a degraded-state line.
        ConnectFailure::Local | ConnectFailure::Unreachable => "unreachable",
    }
}

/// The error a connect that outran its whole budget returns.
///
/// Separate from [`timed_out_error`] because the budget it spent is a
/// MULTIPLE of the field the operator set, and a message that named
/// `redis.timeout_secs (20s)` would send someone grepping their config
/// for a 20 that is not in it. Name the product and the field it came
/// from, both.
fn connect_timed_out_error(budget: Duration, per_attempt: Duration) -> redis::RedisError {
    redis::RedisError::from((
        redis::ErrorKind::IoError,
        "redis connect timed out",
        format!(
            "no connection within {}s (redis.timeout_secs = {}s, once per configured \
             endpoint the connect walks plus one)",
            budget.as_secs(),
            per_attempt.as_secs()
        ),
    ))
}

fn timed_out_error(budget: Duration) -> redis::RedisError {
    redis::RedisError::from((
        redis::ErrorKind::IoError,
        "redis command timed out",
        format!("no reply within redis.timeout_secs ({}s)", budget.as_secs()),
    ))
}

impl RedisConn {
    /// Obtain a live connection: a cheap clone of the current one, which
    /// never waits on the network.
    ///
    /// While the breaker is open this returns the short-circuit error, so
    /// the caller's fail-open branch runs immediately.
    pub async fn acquire(&self) -> RedisResult<RedisConnHandle> {
        if self.guard.breaker.is_open() {
            return Err(breaker_open_error());
        }
        Ok(RedisConnHandle {
            inner: LiveConn::clone(&self.link.live.load()),
            guard: Arc::clone(&self.guard),
        })
    }
}

/// The driver-native timeouts, shared by every topology that accepts them.
fn conn_config(timeout: Duration) -> AsyncConnectionConfig {
    AsyncConnectionConfig::new()
        .set_connection_timeout(timeout)
        .set_response_timeout(timeout)
}

/// The credential the `redis:` block itself names. A deployment that sets
/// `AISIX_…__PASSWORD` to nothing has not named one, so an empty value counts
/// as unset — except an empty password beside a username, which is the login
/// of a passwordless ACL user.
fn explicit_credential(cfg: &RedisConnConfig) -> (Option<String>, Option<String>) {
    let username = cfg.username.clone().filter(|u| !u.is_empty());
    let password = cfg
        .password
        .clone()
        .filter(|p| !p.is_empty() || username.is_some());
    (username, password)
}

/// Apply the explicitly configured connection settings on top of what
/// the URL carried.
///
/// The explicit fields WIN. That is what they exist for: `password` is
/// documented as the way to keep the secret out of the config file
/// (`AISIX_CACHE__REDIS__PASSWORD`), and a value supplied that way is
/// useless if a stale credential left in the URL quietly outranks it.
///
/// The credential is taken as a PAIR. Overriding the two halves
/// independently can compose a login that exists in neither source — a
/// URL's `alice:s3cret` plus a leftover `username: bob` would send
/// `AUTH bob s3cret`, a credential nobody configured, and its refusal
/// would be reported against config that looks correct in both places.
/// So setting either half replaces both, and a half-specified override
/// fails as itself.
///
/// `database` is left alone in `cluster` mode, where Redis has only DB 0
/// and `SELECT` is rejected outright.
fn apply_explicit_settings(info: &mut redis::RedisConnectionInfo, cfg: &RedisConnConfig) {
    let (username, password) = explicit_credential(cfg);
    if username.is_some() || password.is_some() {
        info.username = username;
        info.password = password;
    }
    match cfg.mode {
        // Redis Cluster has only DB 0 and rejects `SELECT` outright, so
        // the index is forced to 0 rather than merely left unset: a node
        // URL with a `/1` path is harmless to the real cluster connect
        // (the driver overwrites it) but would make every probe fail
        // with a server error, which now reads as a refusal — telling
        // the operator their credential was rejected by a cluster that
        // is simply unreachable.
        RedisMode::Cluster => info.db = 0,
        _ => {
            if let Some(db) = cfg.database {
                info.db = db;
            }
        }
    }
}

/// Say which `tls` settings of a `redis:` block the client library cannot
/// apply, so a configured value does not look applied.
///
/// Called once per `redis:` block at boot, NOT from the connect path, for
/// the reason [`warn_on_credential_shadowing`] gives.
pub fn warn_on_unapplied_tls_settings(cfg: &RedisConnConfig) {
    if !cfg.tls.post_quantum_key_exchange {
        tracing::warn!(
            target: "aisix::redis",
            "redis.tls.post_quantum_key_exchange=false does not apply to Redis: the client \
             library (redis-rs) does not expose custom rustls key-exchange group configuration, \
             so Redis TLS connections keep the default key-exchange groups."
        );
    }
}

/// Say so when a credential is configured in both places, since only one
/// of them is in force.
///
/// Called once per `redis:` block at boot, NOT from the connect path:
/// the background re-attach dials every `timeout_secs` for as long as an
/// outage lasts, and the cache dials twice per round, so a connect-path
/// warning would repeat this for hours over configuration that has not
/// changed since the process started.
///
/// `password` had no effect at all in `single` mode until this release,
/// so a stale one could sit in the config for a long time without ever
/// being noticed — and it now outranks the URL's. Never the values, and
/// never the URL: both carry the secret.
pub fn warn_on_credential_shadowing(cfg: &RedisConnConfig) {
    if explicit_credential(cfg) == (None, None) {
        return;
    }
    let in_url = |url: &String| {
        url.trim()
            .into_connection_info()
            .is_ok_and(|i| i.redis.username.is_some() || i.redis.password.is_some())
    };
    let shadowed = match cfg.mode {
        RedisMode::Single => cfg.url.as_ref().is_some_and(in_url),
        RedisMode::Cluster => cfg.nodes.iter().any(in_url),
        // The sentinels' own credentials are a different credential, not
        // a second copy of the master's, so they shadow nothing.
        RedisMode::Sentinel => false,
    };
    if !shadowed {
        return;
    }
    tracing::warn!(
        target: "aisix::redis",
        endpoint = %endpoint_label(cfg),
        "redis credentials are configured in two places: the URL carries one and \
         redis.username/redis.password carry another. The explicit fields are what is \
         sent; remove the credential from the URL, or clear the fields, so the \
         configuration says which one is in force."
    );
}

/// One real command on the connection the subsystem will actually use,
/// so "connected" can never be logged for a connection the server has
/// not authenticated.
///
/// Opening the connection is not proof of that. A `requirepass` server
/// accepts the socket and refuses the *commands*, so a credential that
/// never reached the handshake looks exactly like a healthy boot — the
/// shape this gateway shipped in when `password` was parsed and then
/// dropped on the floor in `single` mode: `connected`, no warning, and
/// every counter and cache operation failing per request from then on.
///
/// It is a diagnosis rather than a gate: it fails the connect only when
/// the server REFUSED, because that is the one answer a working
/// connection cannot give.
///
/// Anything else is let through. The connection is established at this
/// point, every operation on it already fails open behind the breaker,
/// and the proof is one command among the many that can fail for
/// reasons of their own — a cluster slot mid-failover answering
/// `CLUSTERDOWN`, a replica still `LOADING`. Failing the connect on
/// those would start the subsystem degraded over a condition that has
/// already passed by the time anyone reads the log.
async fn prove(
    conn: &mut impl ConnectionLike,
    mode: RedisMode,
    timeout: Duration,
) -> RedisResult<()> {
    match prove_with(conn, proof_command(mode), timeout).await {
        Err(e) if classify_connect_failure(&e) == ConnectFailure::Refused => Err(e),
        _ => Ok(()),
    }
}

/// The command a mode's boot proof runs.
///
/// `PING` everywhere except `cluster`, where redis-rs routes it to ALL
/// masters and fails it unless every one of them answers — so a cluster
/// running with a master down, the failure that topology exists to
/// survive, would stop connecting. A read of one key routes to that
/// key's slot owner and nowhere else, which proves the same thing
/// against one node. The key is never written and need not exist.
fn proof_command(mode: RedisMode) -> redis::Cmd {
    match mode {
        RedisMode::Cluster => {
            let mut cmd = redis::cmd("GET");
            cmd.arg("aisix:{boot}:connection-proof");
            cmd
        }
        _ => redis::cmd("PING"),
    }
}

async fn prove_with(
    conn: &mut impl ConnectionLike,
    cmd: redis::Cmd,
    timeout: Duration,
) -> RedisResult<()> {
    let answer = tokio::time::timeout(timeout, cmd.query_async::<()>(conn))
        .await
        .map_err(|_| timed_out_error(timeout))?;
    match answer {
        Err(e) if e.code() == Some("NOPERM") => {
            tracing::debug!(
                target: "aisix::redis",
                "the configured Redis user is authenticated but not permitted to PING; \
                 taking the refusal itself as proof the credential was accepted"
            );
            Ok(())
        }
        other => other,
    }
}

/// What one direct connection to a data node established.
enum Probe {
    /// It answered, on an authenticated connection.
    Answered,
    /// It answered, and it refused the settings we connected with.
    Refused(redis::RedisError),
    /// Nothing usable came back. Not evidence of anything.
    Silent,
}

/// Ask the data node directly whether it refuses the settings we would
/// connect with, and return the refusal if it does.
///
/// This exists for the two modes whose connect hides it, landing in the
/// same place — the gateway concludes the backend is merely unreachable,
/// binds its listeners and serves fail-open for the life of the process
/// against configuration that is never going to start working, while the
/// log blames the network:
///
/// - `cluster` — a seed that refuses is dropped from the initial
///   connection map; an empty map is an `IoError`.
/// - `sentinel` — a master that refuses fails discovery's `ROLE` check
///   and is skipped, so the group reads as not found.
///
/// It is asked even with nothing configured, because a `requirepass`
/// backend addressed with no credential is hidden the same way. `single`
/// does not need it: its connect returns the server's own answer.
///
/// A plain connection has none of that machinery. It runs a command rather
/// than only connecting, because connecting proves nothing: a
/// `requirepass` server accepts the socket and refuses the *commands*.
///
/// It reports ONLY a refusal. Every other outcome is discarded and the
/// mode's own error stands, so this can never turn a slow or unreachable
/// backend into a boot failure.
async fn settings_refusal(
    cfg: &RedisConnConfig,
    tls: &Option<redis::TlsCertificates>,
    timeout: Duration,
) -> Result<bool, redis::RedisError> {
    let probed = match cfg.mode {
        RedisMode::Single => Probe::Silent,
        RedisMode::Cluster => {
            // All seeds at once, not one after another. One answer
            // settles the question for every node, since the settings are
            // applied to all of them identically — but a node that stays
            // silent is not an answer, so a serial walk pays a full
            // budget for each dead seed before reaching a live one. With
            // every seed black-holed that turned a 2s boot into an 8s one
            // (measured, three seeds at `timeout_secs: 2`), which is the
            // outage this whole path exists to keep short. Concurrently
            // it is one budget however many seeds there are, and the
            // dials are the same sockets the connect just failed on.
            let mut dials = tokio::task::JoinSet::new();
            for node in &cfg.nodes {
                let (node, cfg, tls) = (node.clone(), cfg.clone(), tls.clone());
                dials.spawn(async move { probe(&node, &cfg, &tls, timeout).await });
            }
            let mut seen = Probe::Silent;
            while let Some(joined) = dials.join_next().await {
                match joined {
                    // A refusal is conclusive; keep an `Answered` in case
                    // nothing better arrives, and let silence be silence.
                    Ok(Probe::Refused(e)) => return Err(e),
                    Ok(Probe::Answered) => seen = Probe::Answered,
                    Ok(Probe::Silent) | Err(_) => {}
                }
            }
            seen
        }
        RedisMode::Sentinel => match sentinel_master_address(cfg, tls, timeout).await {
            Some(master) => probe(&master, cfg, tls, timeout).await,
            None => Probe::Silent,
        },
    };
    match probed {
        Probe::Refused(e) => Err(e),
        Probe::Answered => Ok(true),
        Probe::Silent => Ok(false),
    }
}

/// One plain, single-attempt connection to `url` with the configured
/// settings applied, plus one command on it.
///
/// The handshake and the command are classified apart on purpose. The
/// handshake runs only `AUTH` and `SELECT`, so a server error raised
/// there is a refusal of the configuration by construction, whatever
/// kind the driver gave it. A server error raised by the command after
/// it is a refusal only when it says so.
async fn probe(
    url: &str,
    cfg: &RedisConnConfig,
    tls: &Option<redis::TlsCertificates>,
    timeout: Duration,
) -> Probe {
    let url = insecure_url(url.trim(), cfg);
    let Ok(mut info) = url.as_str().into_connection_info() else {
        return Probe::Silent;
    };
    apply_explicit_settings(&mut info.redis, cfg);
    let client = match tls {
        Some(certs) => redis::Client::build_with_tls(info, certs.clone()),
        None => redis::Client::open(info),
    };
    let Ok(client) = client else {
        return Probe::Silent;
    };
    let mut conn = match client
        .get_multiplexed_async_connection_with_config(&conn_config(timeout))
        .await
    {
        Ok(conn) => conn,
        // `IoError` and the timeouts are the unreachable case, which is
        // not ours to report. Neither is `InvalidClientConfig`, which
        // this connect can also raise on its own — "No address found for
        // host" is one — and which would otherwise be handed back as a
        // refusal and END THE BOOT, since that is the one kind that
        // still does. The real connect raises it again on its own
        // account if it is genuine.
        Err(e)
            if matches!(
                e.kind(),
                redis::ErrorKind::IoError | redis::ErrorKind::InvalidClientConfig
            ) =>
        {
            return Probe::Silent;
        }
        // Kept as the driver handed it over rather than rewrapped: a
        // refused `SELECT` still carries the server's own text, which is
        // the only part that says WHICH setting. A refused AUTH does
        // not — redis-rs replaces the server's message with a fixed
        // "Password authentication failed" — so the WARN built from this
        // promises the refusal, not always the setting.
        Err(e) => return Probe::Refused(e),
    };
    // `PING`, whatever the mode. The fan-out that makes it wrong on a
    // cluster belongs to the cluster CONNECTION, and this one is a plain
    // single-node connection to one seed — where the keyed read used on
    // the real connection would instead come back `MOVED` from any node
    // that does not own that slot, and prove nothing.
    match prove_with(&mut conn, redis::cmd("PING"), timeout).await {
        Ok(()) => Probe::Answered,
        Err(e) if classify_connect_failure(&e) == ConnectFailure::Refused => Probe::Refused(e),
        Err(_) => Probe::Silent,
    }
}

/// `host:port` of the monitored master, asked of the sentinels directly.
///
/// The first sentinel that answers is enough. The sentinels carry their own credentials in their
/// URLs, independent of the master's, and are reached exactly the way
/// the real discovery reaches them — same `insecure_url` treatment, same
/// trust material — or this would go silent on every TLS deployment and
/// take the diagnostic with it.
async fn sentinel_master_address(
    cfg: &RedisConnConfig,
    tls: &Option<redis::TlsCertificates>,
    timeout: Duration,
) -> Option<String> {
    let master_name = cfg.master_name.as_deref()?;
    for sentinel in &cfg.sentinels {
        let sentinel = insecure_url(sentinel.trim(), cfg);
        let Ok(client) = open_client(sentinel.as_str(), tls) else {
            continue;
        };
        if let Ok((host, port)) = ask_sentinel(&client, master_name, timeout).await {
            // The master's scheme follows the sentinels', the same
            // uniform-TLS assumption the sentinel connect itself makes.
            let scheme = if sentinel.starts_with("rediss://") {
                "rediss"
            } else {
                "redis"
            };
            return Some(format!("{scheme}://{host}:{port}"));
        }
    }
    None
}

// Every command from every consumer — `Script::invoke_async`,
// `cmd().query_async`, pipelines — funnels through this impl, which is
// why the budget and the breaker live here rather than in each store.
impl ConnectionLike for RedisConnHandle {
    fn req_packed_command<'a>(
        &'a mut self,
        cmd: &'a redis::Cmd,
    ) -> redis::RedisFuture<'a, redis::Value> {
        Box::pin(async move {
            let reply = Guard::run(&self.guard, self.inner.req_packed_command(cmd)).await;
            let wrong_node = match &reply {
                Ok(v) => value_is_wrong_node(v),
                Err(e) => error_is_wrong_node(e),
            };
            if wrong_node {
                Guard::refresh(&self.guard);
            }
            reply
        })
    }

    fn req_packed_commands<'a>(
        &'a mut self,
        cmd: &'a redis::Pipeline,
        offset: usize,
        count: usize,
    ) -> redis::RedisFuture<'a, Vec<redis::Value>> {
        Box::pin(async move {
            let replies = Guard::run(
                &self.guard,
                self.inner.req_packed_commands(cmd, offset, count),
            )
            .await;
            let wrong_node = match &replies {
                Ok(vs) => vs.iter().any(value_is_wrong_node),
                Err(e) => error_is_wrong_node(e),
            };
            if wrong_node {
                Guard::refresh(&self.guard);
            }
            replies
        })
    }

    fn get_db(&self) -> i64 {
        self.inner.get_db()
    }
}

impl ConnectionLike for LiveConn {
    fn req_packed_command<'a>(
        &'a mut self,
        cmd: &'a redis::Cmd,
    ) -> redis::RedisFuture<'a, redis::Value> {
        match self {
            LiveConn::Single(c) => c.req_packed_command(cmd),
            LiveConn::Cluster(c) => c.req_packed_command(cmd),
            LiveConn::Sentinel(c) => c.req_packed_command(cmd),
        }
    }

    fn req_packed_commands<'a>(
        &'a mut self,
        cmd: &'a redis::Pipeline,
        offset: usize,
        count: usize,
    ) -> redis::RedisFuture<'a, Vec<redis::Value>> {
        match self {
            LiveConn::Single(c) => c.req_packed_commands(cmd, offset, count),
            LiveConn::Cluster(c) => c.req_packed_commands(cmd, offset, count),
            LiveConn::Sentinel(c) => c.req_packed_commands(cmd, offset, count),
        }
    }

    fn get_db(&self) -> i64 {
        match self {
            LiveConn::Single(c) => c.get_db(),
            LiveConn::Cluster(c) => c.get_db(),
            LiveConn::Sentinel(c) => c.get_db(),
        }
    }
}

/// Build a [`RedisConn`] from operator config. Validates connectivity
/// eagerly: a single/cluster handshake or an initial sentinel master
/// resolution must succeed, so a misconfigured backend fails at boot
/// rather than per request. Assumes [`RedisConnConfig::validate`] already
/// passed (the boot path validates before calling this).
pub async fn connect(cfg: &RedisConnConfig) -> RedisResult<RedisConn> {
    connect_with(cfg, &FailurePolicy::new(cfg)).await
}

/// [`connect_with`], bounded in aggregate by the subsystem's command
/// budget (`redis.timeout_secs`) rather than only per attempt.
///
/// `single` tries again within that budget, so a Redis that comes up a
/// moment after the gateway is still used from the start, and a failure
/// is reported with the reason the last attempt gave. The other modes
/// spend the budget walking their endpoints.
///
/// Boot awaits this connection before it binds a listener, so what it may
/// spend is the budget the operator set.
pub async fn connect_bounded(
    cfg: &RedisConnConfig,
    policy: &FailurePolicy,
) -> RedisResult<RedisConn> {
    let per_attempt = policy.0.timeout;
    let budget = discovery_budget(configured_endpoints(cfg), per_attempt);
    if cfg.mode == RedisMode::Single {
        return connect_single_until(cfg, policy, budget).await;
    }
    // Started alongside the connect, not after it, so asking costs no
    // extra wall clock.
    let probe = {
        let (cfg, timeout) = (cfg.clone(), per_attempt);
        tokio::spawn(async move {
            let tls = load_tls(&cfg).ok().flatten();
            settings_refusal(&cfg, &tls, timeout).await
        })
    };
    let outcome = match tokio::time::timeout(budget, connect_with(cfg, policy)).await {
        Ok(r) => r,
        Err(_) => Err(connect_timed_out_error(budget, per_attempt)),
    };
    let Err(e) = outcome else {
        probe.abort();
        return outcome;
    };
    // A local error outranks anything the server said. It is the only
    // class that still ends the boot, and the probe can be answering
    // about a DIFFERENT endpoint — one live cluster seed refusing a
    // credential would otherwise mask an unparsable URL on another, and
    // the gateway would degrade over a typo it could have named.
    if is_boot_fatal(&e) {
        probe.abort();
        return Err(e);
    }
    // The connect failed, so what the server said about the settings is
    // the better answer if it said anything. It has had the same wall
    // clock the connect had, so this is a join, not a wait.
    match tokio::time::timeout(per_attempt, probe).await {
        Ok(Ok(Err(refusal))) => Err(refusal),
        _ => Err(e),
    }
}

/// Wait between two attempts of [`connect_single_until`].
const SINGLE_RETRY_WAIT: Duration = Duration::from_secs(1);

/// Try a `single` endpoint until it answers or `budget` is spent. What the
/// server refused, or this process cannot use, is final at once.
async fn connect_single_until(
    cfg: &RedisConnConfig,
    policy: &FailurePolicy,
    budget: Duration,
) -> RedisResult<RedisConn> {
    let deadline = tokio::time::Instant::now() + budget;
    let mut last = None;
    while let Ok(attempt) = tokio::time::timeout_at(deadline, connect_with(cfg, policy)).await {
        match attempt {
            Err(e) if classify_connect_failure(&e) == ConnectFailure::Unreachable => last = Some(e),
            done => return done,
        }
        if tokio::time::Instant::now() + SINGLE_RETRY_WAIT >= deadline {
            break;
        }
        tokio::time::sleep(SINGLE_RETRY_WAIT).await;
    }
    // The driver says only "timed out", which does not name the setting.
    Err(last
        .filter(|e| !e.is_timeout())
        .unwrap_or_else(|| connect_timed_out_error(budget, policy.0.timeout)))
}

/// How many endpoints a connect may have to pay for before it lands.
fn configured_endpoints(cfg: &RedisConnConfig) -> usize {
    // Trimmed-empty entries are what `validate` tolerates and what
    // `connect_with` then filters out, so they are never dialled and must
    // not each buy a budget the walk will not spend.
    let live = |urls: &[String]| urls.iter().filter(|u| !u.trim().is_empty()).count();
    match cfg.mode {
        RedisMode::Single => 0,
        RedisMode::Cluster => live(&cfg.nodes),
        RedisMode::Sentinel => live(&cfg.sentinels),
    }
}

/// What a whole connect may spend, which is NOT one command budget in
/// every topology: one per endpoint it may have to pay for, plus one for
/// the connection it ends in.
///
/// `sentinel` discovery walks its sentinel list serially. `cluster`
/// dials its seeds concurrently, but then walks the resulting connection
/// map serially for `CLUSTER SLOTS` and again to dial the slot map's
/// nodes — so either way a list whose front entries are unreachable is
/// what spends the budgets, and that is the normal case those topologies
/// exist for. One budget for the whole call would fail a connect that is
/// working exactly as designed, in the one deployment shape built to
/// survive a dead node.
///
/// For `cluster` this is an approximation rather than a strict ceiling:
/// the slot map can name more nodes than the seed list does. Reaching it
/// needs several of them black-holed at once, by which point the cluster
/// itself is already broken.
///
/// One expression, used by both the outer bound in [`connect_bounded`]
/// and sentinel's own discovery bound inside [`connect_with`], so the
/// two cannot drift. They are equal, and the outer one starts marginally
/// earlier (before the TLS material is read), so the outer is the one
/// that reports — with the same budget in its message.
fn discovery_budget(endpoints: usize, per_attempt: Duration) -> Duration {
    let budgets = u32::try_from(endpoints)
        .unwrap_or(u32::MAX)
        .saturating_add(1);
    per_attempt.saturating_mul(budgets)
}

/// The configured endpoint(s), as configured, so a diagnostic can name
/// WHICH Redis is unreachable.
pub fn endpoint_label(cfg: &RedisConnConfig) -> String {
    match cfg.mode {
        RedisMode::Single => cfg.url.clone().unwrap_or_default(),
        RedisMode::Cluster => cfg.nodes.join(","),
        RedisMode::Sentinel => format!(
            "master {} via {}",
            cfg.master_name.as_deref().unwrap_or_default(),
            cfg.sentinels.join(",")
        ),
    }
}

/// [`connect`] against an existing [`FailurePolicy`].
///
/// Every connection a subsystem opens from the same `redis:` block must
/// be built this way from ONE policy, or the subsystem's operations each
/// pay the command budget separately — see [`FailurePolicy`].
pub async fn connect_with(cfg: &RedisConnConfig, policy: &FailurePolicy) -> RedisResult<RedisConn> {
    let tls = load_tls(cfg)?;
    let guard = Arc::clone(&policy.0);
    let timeout = guard.timeout;
    let dialer = match cfg.mode {
        RedisMode::Single => {
            let url = insecure_url(cfg.url.as_deref().unwrap_or_default(), cfg);
            let mut info = url.as_str().into_connection_info()?;
            apply_explicit_settings(&mut info.redis, cfg);
            Dialer::Single(match &tls {
                Some(certs) => redis::Client::build_with_tls(info, certs.clone())?,
                None => redis::Client::open(info)?,
            })
        }
        RedisMode::Cluster => {
            let nodes: Vec<String> = cfg
                .nodes
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(|s| insecure_url(s, cfg))
                .collect();
            // The settings are applied to each node through the same
            // function the other modes use, rather than through the
            // builder's own `username`/`password`. The builder fills each
            // of those from the first node URL INDEPENDENTLY when it is
            // unset, so setting one there cannot clear the other: a
            // `password` with no `username` — the documented shape — went
            // out as `AUTH "" <password>` and was refused by every server
            // that wanted `AUTH <password>`. Carrying the settings on the
            // nodes themselves leaves nothing for the builder to fill in
            // and keeps one definition of what "the explicit fields win"
            // means.
            // The parse error is propagated, not filtered away: it is an
            // `InvalidClientConfig`, which is the one class that still
            // ends the boot, and dropping it would let a typo'd seed
            // quietly reduce discovery redundancy instead of being
            // reported. Passing raw strings used to get this for free,
            // because the builder parsed them itself.
            let nodes = nodes
                .iter()
                .map(|url| {
                    let mut info = url.as_str().into_connection_info()?;
                    apply_explicit_settings(&mut info.redis, cfg);
                    Ok(info)
                })
                .collect::<RedisResult<Vec<_>>>()?;
            // `certs` alone means "verify", whatever the node URLs say.
            let mode = match nodes.first().map(|n| &n.addr) {
                Some(redis::ConnectionAddr::TcpTls { insecure: true, .. }) => {
                    redis::cluster::TlsMode::Insecure
                }
                _ => redis::cluster::TlsMode::Secure,
            };
            let mut builder = ClusterClient::builder(nodes)
                .connection_timeout(timeout)
                .response_timeout(timeout);
            if let Some(certs) = &tls {
                builder = builder.tls(mode).certs(certs.clone());
            }
            Dialer::Cluster(builder.build()?)
        }
        RedisMode::Sentinel => {
            let sentinels: Vec<String> = cfg
                .sentinels
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(|s| insecure_url(s, cfg))
                .collect();
            // The master/data node may need its own auth and TLS; the
            // sentinels themselves carry theirs in `sentinels` URLs. Derive
            // the master's TLS from whether the sentinels are reached over
            // `rediss://`, the common uniform-TLS deployment.
            let master_tls = sentinels
                .first()
                .filter(|u| u.starts_with("rediss://"))
                .map(|_| !cfg.tls.verify);
            let (username, password) = explicit_credential(cfg);
            Dialer::Sentinel(SentinelDialer {
                sentinels: sentinels
                    .iter()
                    .map(|url| open_client(url.as_str(), &tls))
                    .collect::<RedisResult<_>>()?,
                master_name: cfg.master_name.clone().unwrap_or_default(),
                tls,
                master_tls,
                // The discovered master has no URL of its own, so its
                // credential and DB index are configured here, independently
                // of the sentinels' own.
                master_settings: redis::RedisConnectionInfo {
                    db: cfg.database.unwrap_or(0),
                    username,
                    password,
                    ..Default::default()
                },
            })
        }
    };
    let dial_budget = discovery_budget(configured_endpoints(cfg), timeout);
    let dial = dialer.dial(timeout);
    let dialed = match cfg.mode {
        RedisMode::Sentinel => tokio::time::timeout(dial_budget, dial)
            .await
            .map_err(|_| connect_timed_out_error(dial_budget, timeout))?,
        _ => dial.await,
    };
    // Past this point the configuration was accepted, so nothing the dial
    // raises may read as a local error: a host name resolving to nothing
    // comes back with the same kind as an unparsable URL.
    let mut conn = dialed.map_err(|e| {
        if is_boot_fatal(&e) {
            redis::RedisError::from((
                redis::ErrorKind::IoError,
                "redis connect failed",
                e.to_string(),
            ))
        } else {
            e
        }
    })?;
    prove(&mut conn, cfg.mode, timeout).await?;
    tracing::info!(
        target: "aisix::redis",
        mode = match cfg.mode {
            RedisMode::Single => "single",
            RedisMode::Cluster => "cluster",
            RedisMode::Sentinel => "sentinel",
        },
        timeout_secs = timeout.as_secs(),
        "connected"
    );
    let link = Arc::new(Link {
        dialer,
        mode: cfg.mode,
        timeout,
        dial_budget,
        live: arc_swap::ArcSwap::from_pointee(conn),
    });
    guard.runtime.get_or_init(tokio::runtime::Handle::current);
    lock(&guard.links).push(Arc::downgrade(&link));
    Ok(RedisConn { link, guard })
}

/// Whether any address of the configured mode is a `rediss://` one.
fn uses_tls(cfg: &RedisConnConfig) -> bool {
    let tls = |url: &String| url.trim().starts_with("rediss://");
    match cfg.mode {
        RedisMode::Single => cfg.url.as_ref().is_some_and(tls),
        RedisMode::Cluster => cfg.nodes.iter().any(tls),
        RedisMode::Sentinel => cfg.sentinels.iter().any(tls),
    }
}

/// A client for `info`, with the configured certificates when it is a TLS
/// address: the driver refuses them on a plaintext one.
fn open_client(
    info: impl redis::IntoConnectionInfo,
    tls: &Option<redis::TlsCertificates>,
) -> RedisResult<redis::Client> {
    let info = info.into_connection_info()?;
    match (&info.addr, tls) {
        (redis::ConnectionAddr::TcpTls { .. }, Some(certs)) => {
            redis::Client::build_with_tls(info, certs.clone())
        }
        _ => redis::Client::open(info),
    }
}

/// Read the `redis.tls` PEM files into the shape redis-rs wants, or
/// `None` when the operator configured no custom trust material (the
/// built-in root set then applies) or no address
/// uses TLS, where handing the driver certificates would fail the connect.
fn load_tls(cfg: &RedisConnConfig) -> RedisResult<Option<redis::TlsCertificates>> {
    if !uses_tls(cfg) {
        return Ok(None);
    }
    let read = |path: &str, field: &str| -> RedisResult<Vec<u8>> {
        std::fs::read(path).map_err(|e| {
            redis::RedisError::from((
                redis::ErrorKind::InvalidClientConfig,
                "redis TLS material could not be read",
                format!("redis.tls.{field}: read {path}: {e}"),
            ))
        })
    };

    let root_cert = match &cfg.tls.ca_file {
        Some(path) => Some(read(path, "ca_file")?),
        None => None,
    };
    let client_tls = match (&cfg.tls.client_cert_file, &cfg.tls.client_key_file) {
        // The mismatched pairs are rejected by `RedisConnConfig::validate`.
        (Some(cert), Some(key)) => Some(redis::ClientTlsConfig {
            client_cert: read(cert, "client_cert_file")?,
            client_key: read(key, "client_key_file")?,
        }),
        _ => None,
    };

    if root_cert.is_none() && client_tls.is_none() {
        return Ok(None);
    }
    Ok(Some(redis::TlsCertificates {
        client_tls,
        root_cert,
    }))
}

/// redis-rs carries "do not verify the server certificate" in the URL
/// rather than in a builder option, as the `#insecure` fragment on a
/// `rediss://` URL. Translate `redis.tls.verify: false` into that.
///
/// Left alone for a plaintext `redis://` URL, where the fragment is
/// rejected outright, and for a URL that already carries a fragment,
/// which the operator set deliberately.
fn insecure_url(url: &str, cfg: &RedisConnConfig) -> String {
    if cfg.tls.verify || !url.starts_with("rediss://") || url.contains('#') {
        return url.to_string();
    }
    format!("{url}#insecure")
}

/// Re-export so dependents don't need a direct `redis` dependency just to
/// name the connect error.
pub use redis::RedisError as ConnectError;

#[cfg(test)]
mod tls_tests {
    use super::*;
    use aisix_core::config::OutboundTlsConfig;

    fn cfg_with(url: &str, verify: bool) -> RedisConnConfig {
        RedisConnConfig {
            mode: RedisMode::Single,
            url: Some(url.to_string()),
            tls: OutboundTlsConfig {
                verify,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn verify_true_leaves_the_url_alone() {
        let cfg = cfg_with("rediss://redis.internal:6379", true);
        assert_eq!(
            insecure_url("rediss://redis.internal:6379", &cfg),
            "rediss://redis.internal:6379"
        );
    }

    #[test]
    fn verify_false_turns_verification_off_and_changes_nothing_else() {
        for url in [
            "rediss://redis.internal:6379",
            "rediss://redis.internal:6379/2",
            "rediss://redis.internal:6379?protocol=resp3",
        ] {
            let plain = url.into_connection_info().unwrap();
            let info = insecure_url(url, &cfg_with(url, false))
                .as_str()
                .into_connection_info()
                .unwrap_or_else(|e| panic!("{url}: {e}"));
            assert!(
                matches!(
                    &info.addr,
                    redis::ConnectionAddr::TcpTls { host, port: 6379, insecure: true, .. }
                        if host == "redis.internal"
                ),
                "{url}: {:?}",
                info.addr
            );
            assert_eq!(info.redis.db, plain.redis.db, "{url}");
            assert_eq!(info.redis.protocol, plain.redis.protocol, "{url}");
        }
    }

    /// The `tls` block is documented as ignored on plaintext, so its files
    /// are not even read there.
    #[tokio::test]
    async fn a_tls_block_is_ignored_for_plaintext_addresses() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("redis://{}", listener.local_addr().unwrap());
        drop(listener);
        for mode in [RedisMode::Single, RedisMode::Cluster, RedisMode::Sentinel] {
            let cfg = RedisConnConfig {
                mode,
                url: Some(url.clone()),
                nodes: vec![url.clone()],
                sentinels: vec![url.clone()],
                master_name: Some("m".into()),
                tls: OutboundTlsConfig {
                    ca_file: Some("/nonexistent/redis-ca.pem".into()),
                    ..Default::default()
                },
                ..Default::default()
            };
            let Err(err) = connect(&cfg).await else {
                panic!("nothing listens there")
            };
            assert!(!is_boot_fatal(&err), "{mode:?}: {err}");
        }
    }

    /// A plaintext connection never negotiates TLS, and redis-rs rejects
    /// any fragment on a `redis://` URL — adding one would turn "verify
    /// is off" into "the backend does not connect".
    #[test]
    fn verify_false_does_not_touch_a_plaintext_url() {
        let cfg = cfg_with("redis://redis.internal:6379", false);
        assert_eq!(
            insecure_url("redis://redis.internal:6379", &cfg),
            "redis://redis.internal:6379"
        );
    }

    #[test]
    fn no_tls_material_configured_leaves_the_default_trust_store() {
        let cfg = cfg_with("rediss://redis.internal:6379", true);
        assert!(load_tls(&cfg).unwrap().is_none());
    }

    #[test]
    fn an_unreadable_ca_file_names_the_field_and_the_path() {
        let mut cfg = cfg_with("rediss://redis.internal:6379", true);
        cfg.tls.ca_file = Some("/nonexistent/redis-ca.pem".into());
        // `TlsCertificates` is not `Debug`, so `unwrap_err` is out.
        let Err(err) = load_tls(&cfg) else {
            panic!("an unreadable ca_file must fail the connect")
        };
        let err = err.to_string();
        assert!(err.contains("redis.tls.ca_file"), "{err}");
        assert!(err.contains("/nonexistent/redis-ca.pem"), "{err}");
    }
}

/// The two boot-check invariants that no live server can demonstrate:
/// which command each mode proves itself with, and how the explicit
/// settings compose with the ones the URL carried.
#[cfg(test)]
mod boot_check_tests {
    use super::*;

    fn cfg(mode: RedisMode) -> RedisConnConfig {
        RedisConnConfig {
            mode,
            ..Default::default()
        }
    }

    /// redis-rs routes `PING` to every master and fails it unless all of
    /// them answer, so in cluster mode the proof must carry a key and go
    /// to that key's slot owner alone. A cluster running with one master
    /// down is the case this protects, and it is not reproducible here.
    #[test]
    fn cluster_proves_itself_with_a_single_slot_command() {
        let cmd = proof_command(RedisMode::Cluster);
        assert_eq!(
            redis::cluster_routing::RoutingInfo::for_routable(&cmd).and_then(|r| match r {
                redis::cluster_routing::RoutingInfo::SingleNode(_) => Some(()),
                redis::cluster_routing::RoutingInfo::MultiNode(_) => None,
            }),
            Some(()),
            "a fan-out proof fails a cluster that is merely missing one master"
        );
    }

    #[test]
    fn the_other_modes_prove_themselves_with_ping() {
        for mode in [RedisMode::Single, RedisMode::Sentinel] {
            let cmd = proof_command(mode);
            assert_eq!(&cmd.args_iter().count(), &1, "{mode:?} takes no key");
        }
    }

    /// Setting either half of the credential replaces both. Composing a
    /// login from two sources produces one that exists in neither, and
    /// its refusal then points at configuration that reads correctly in
    /// both places.
    #[test]
    fn a_username_override_does_not_keep_the_urls_password() {
        let mut info = redis::RedisConnectionInfo {
            username: Some("alice".into()),
            password: Some("s3cret".into()),
            ..Default::default()
        };
        apply_explicit_settings(
            &mut info,
            &RedisConnConfig {
                username: Some("bob".into()),
                ..cfg(RedisMode::Single)
            },
        );
        assert_eq!(info.username.as_deref(), Some("bob"));
        assert_eq!(info.password, None, "alice's password must not follow bob");
    }

    #[test]
    fn an_unset_or_empty_credential_leaves_the_urls_alone() {
        for empty in [None, Some(String::new())] {
            let mut info = redis::RedisConnectionInfo {
                username: Some("alice".into()),
                password: Some("s3cret".into()),
                ..Default::default()
            };
            let cfg = RedisConnConfig {
                username: empty.clone(),
                password: empty,
                ..cfg(RedisMode::Single)
            };
            apply_explicit_settings(&mut info, &cfg);
            assert_eq!(info.username.as_deref(), Some("alice"));
            assert_eq!(info.password.as_deref(), Some("s3cret"));
        }
    }

    /// The login of an ACL user that needs no password.
    #[test]
    fn an_empty_password_beside_a_username_is_sent() {
        let cfg = RedisConnConfig {
            username: Some("app".into()),
            password: Some(String::new()),
            ..cfg(RedisMode::Single)
        };
        assert_eq!(
            explicit_credential(&cfg),
            (Some("app".into()), Some(String::new()))
        );
    }

    /// Two classifications the operator's next step depends on, and
    /// both were got wrong by matching on `ErrorKind` alone.
    #[test]
    fn a_local_error_is_never_reported_as_the_servers_answer() {
        // What a DNS lookup that resolves to nothing raises, from inside
        // the connect — the same kind the URL parse and the TLS read
        // use, and the only kind that still ends a boot.
        let no_address = redis::RedisError::from((
            redis::ErrorKind::InvalidClientConfig,
            "No address found for host",
        ));
        assert!(is_boot_fatal(&no_address));
        // …which is exactly why the probe must not hand it back as a
        // refusal: doing so would turn a name that momentarily resolves
        // to nothing into a gateway that refuses to start.
        assert_eq!(classify_connect_failure(&no_address), ConnectFailure::Local);
    }

    /// Protected mode is a refusal the server spells out, and it arrives
    /// with no credential configured at all — so nothing else in the
    /// chain would have called it anything but an outage.
    #[test]
    fn protected_mode_reads_as_a_refusal() {
        // Built by parsing the wire form, because that is the only way
        // the error carries a `code()` — the `(kind, desc)` constructor
        // does not, so a hand-built one would pass this test while the
        // real reply failed it.
        let denied = match redis::parse_redis_value(
            b"-DENIED Redis is running in protected mode because protected mode is enabled\r\n",
        ) {
            Ok(redis::Value::ServerError(e)) => redis::RedisError::from(e),
            other => panic!("expected a server error, got {other:?}"),
        };
        assert_eq!(denied.code(), Some("DENIED"));
        assert_eq!(classify_connect_failure(&denied), ConnectFailure::Refused);
        assert_eq!(failure_reason(&denied), "refused");
        assert!(!is_boot_fatal(&denied));
    }

    /// A `password` with no `username` — the documented shape, and what
    /// `AISIX_RATELIMIT__REDIS__PASSWORD` produces — must go out as the
    /// legacy one-argument `AUTH`, which means the username stays
    /// `None` rather than becoming an empty string.
    ///
    /// The cluster builder's own `username`/`password` setters cannot
    /// express this: it fills each from the first node URL
    /// independently when unset, so passing `""` to clear one sent
    /// `AUTH "" <password>` and every `requirepass` server refused it.
    /// Carrying the settings on the nodes themselves is what avoids
    /// that, and this pins the value the nodes end up with.
    #[test]
    fn a_password_with_no_username_stays_a_one_argument_auth() {
        for mode in [RedisMode::Single, RedisMode::Cluster, RedisMode::Sentinel] {
            let mut info = redis::RedisConnectionInfo::default();
            apply_explicit_settings(
                &mut info,
                &RedisConnConfig {
                    password: Some("s3cret".into()),
                    ..cfg(mode)
                },
            );
            assert_eq!(info.password.as_deref(), Some("s3cret"), "{mode:?}");
            assert_eq!(
                info.username, None,
                "{mode:?}: an empty username is sent as a two-argument AUTH and refused"
            );
        }
    }

    /// `SELECT` is rejected outright in Redis Cluster, so sending the
    /// field would make the probe fail on every node and report nothing.
    #[test]
    fn database_is_not_sent_in_cluster_mode() {
        let with_db = |mode| {
            let mut info = redis::RedisConnectionInfo::default();
            apply_explicit_settings(
                &mut info,
                &RedisConnConfig {
                    database: Some(7),
                    ..cfg(mode)
                },
            );
            info.db
        };
        assert_eq!(with_db(RedisMode::Single), 7);
        assert_eq!(with_db(RedisMode::Sentinel), 7);
        assert_eq!(with_db(RedisMode::Cluster), 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn single_mode_bad_url_errors() {
        let cfg = RedisConnConfig {
            mode: RedisMode::Single,
            url: Some("not-a-url".into()),
            ..Default::default()
        };
        // Any error is fine — the point is it returns Err, not panics.
        assert!(connect(&cfg).await.is_err());
    }

    /// The reason is what tells an operator whether to look at the port,
    /// the certificate or the network.
    #[tokio::test]
    async fn a_failed_start_reports_why_and_not_that_time_ran_out() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("redis://{}", listener.local_addr().unwrap());
        drop(listener);
        let cfg = RedisConnConfig {
            url: Some(url),
            timeout_secs: 1,
            ..Default::default()
        };
        let Err(err) = connect_bounded(&cfg, &FailurePolicy::new(&cfg)).await else {
            panic!("nothing listens there")
        };
        assert!(err.is_connection_refusal(), "{err}");
    }
}

/// The failure policy in isolation: what a command does when Redis stops
/// answering, and what the command after it does.
///
/// Exercised here rather than only through a live Redis because the
/// property under test is a *timing* one — that the caller regains
/// control — and a store integration test can only observe it by waiting
/// out the very budget it is meant to prove exists.
#[cfg(test)]
mod guard_tests {
    use super::*;
    use std::future::pending;

    /// A policy with no registered prober, which is the fallback shape
    /// ([`Guard::trip`]): these cases are about the breaker's own
    /// arithmetic, and the prober is covered against a real socket in
    /// `probe_tests`.
    fn guard(timeout_ms: u64, window_ms: u64) -> Arc<Guard> {
        Arc::new(Guard {
            timeout: Duration::from_millis(timeout_ms),
            breaker: Breaker::new(Duration::from_millis(window_ms)),
            links: Default::default(),
            runtime: Default::default(),
        })
    }

    fn dropped_connection() -> redis::RedisError {
        redis::RedisError::from(std::io::Error::from(std::io::ErrorKind::ConnectionReset))
    }

    fn server_side_error() -> redis::RedisError {
        // What a live Redis returns for, say, a bad script: it answered,
        // so it is not a connectivity failure.
        redis::RedisError::from((redis::ErrorKind::ExtensionError, "ERR bad script"))
    }

    /// The bug: with no budget the command never returns, so the caller's
    /// fail-open branch is never reached and the request hangs.
    #[tokio::test]
    async fn a_peer_that_never_answers_gives_the_caller_control_back() {
        let g = guard(80, 5_000);
        let started = Instant::now();
        let err = Guard::run(&g, pending::<RedisResult<()>>())
            .await
            .expect_err("a silent peer must surface as an error, not a hang");
        assert!(err.is_timeout() || err.is_io_error(), "{err:?}");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
    }

    /// Paying the budget on every request during an outage is still a
    /// multi-second latency floor for as long as the outage lasts.
    #[tokio::test]
    async fn the_command_after_a_failure_short_circuits_without_waiting() {
        let g = guard(80, 5_000);
        let _ = Guard::run(&g, pending::<RedisResult<()>>()).await;

        let started = Instant::now();
        let err = Guard::run(&g, pending::<RedisResult<()>>())
            .await
            .expect_err("the breaker is open");
        assert!(
            started.elapsed() < Duration::from_millis(40),
            "short-circuit must not pay the budget, took {:?}",
            started.elapsed()
        );
        assert!(err.is_io_error(), "{err:?}");
        assert!(err.to_string().contains("cool-off"), "{err}");
    }

    /// The window is a cool-off, not a latch: Redis coming back must be
    /// noticed without anything resetting the breaker by hand.
    #[tokio::test]
    async fn the_window_expires_and_the_next_command_probes_for_real() {
        let g = guard(80, 60);
        let _ = Guard::run(&g, pending::<RedisResult<()>>()).await;
        assert!(g.breaker.is_open());

        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(!g.breaker.is_open(), "the window must expire on its own");

        Guard::run(&g, async { Ok::<_, redis::RedisError>(7) })
            .await
            .expect("the probe reaches Redis again");
        assert!(!g.breaker.is_open(), "a success closes the breaker");
    }

    /// The window has to date from when the failing command RETURNED.
    /// Dating it from when the command started would leave it already
    /// expired by the time that command gave up whenever the window is
    /// not longer than the budget — and the next operation of the same
    /// request would then probe and pay the budget all over again, which
    /// is how one request came to pay four.
    #[tokio::test]
    async fn the_window_dates_from_when_the_command_returned() {
        // Window shorter than the budget, so "from start" and "from
        // return" give opposite answers. Both are generous: the margin
        // between them is the whole tolerance for scheduling delay on a
        // loaded CI runner.
        let g = guard(400, 300);
        Guard::run(&g, pending::<RedisResult<()>>())
            .await
            .expect_err("the command spends its budget and gives up");

        let started = Instant::now();
        let err = Guard::run(&g, pending::<RedisResult<()>>())
            .await
            .expect_err("the operation behind it short-circuits");
        assert!(
            started.elapsed() < Duration::from_millis(40),
            "the cool-off must still be open when the failure returns, took {:?}",
            started.elapsed()
        );
        assert!(err.to_string().contains("cool-off"), "{err}");
    }

    /// Two connections of one subsystem share the policy, so the budget a
    /// request spends on the first is not spent again on the second.
    #[tokio::test]
    async fn connections_sharing_a_policy_share_the_cool_off() {
        let policy = FailurePolicy(guard(2_000, 5_000));
        let a = Arc::clone(&policy.0);
        let b = Arc::clone(&policy.0);

        Guard::run(&a, async { Err::<(), _>(dropped_connection()) })
            .await
            .expect_err("the first connection fails");

        let started = Instant::now();
        Guard::run(&b, pending::<RedisResult<()>>())
            .await
            .expect_err("the second connection short-circuits on the shared cool-off");
        assert!(
            started.elapsed() < Duration::from_millis(40),
            "a second connection of the same subsystem must not pay the budget \
             again, took {:?}",
            started.elapsed()
        );
    }

    /// A cool-off that only gates the window itself still lets every
    /// command that arrives while the probe is in flight pay the full
    /// budget — during a sustained outage that is most of them, and no
    /// serial test can see it.
    #[tokio::test]
    async fn only_one_command_probes_when_the_window_expires() {
        let g = guard(2_000, 60);
        Guard::run(&g, async { Err::<(), _>(dropped_connection()) })
            .await
            .expect_err("the failure opens the breaker");
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(!g.breaker.is_open(), "the window has expired");

        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let (admitted_tx, admitted_rx) = tokio::sync::oneshot::channel::<()>();
        let probe = tokio::spawn({
            let g = Arc::clone(&g);
            async move {
                Guard::run(&g, async move {
                    // Sent from inside the guarded future, so receiving it
                    // proves `admit` already ran. Yielding would only
                    // *probably* get the task that far.
                    let _ = admitted_tx.send(());
                    let _ = rx.await;
                    Ok::<_, redis::RedisError>(1)
                })
                .await
            }
        });
        admitted_rx.await.expect("the probe was admitted");

        let started = Instant::now();
        let err = Guard::run(&g, pending::<RedisResult<()>>())
            .await
            .expect_err("only the probe reaches Redis");
        assert!(
            started.elapsed() < Duration::from_millis(40),
            "a command behind the probe must not pay the budget, took {:?}",
            started.elapsed()
        );
        assert!(err.to_string().contains("cool-off"), "{err}");

        tx.send(()).expect("the probe is still waiting");
        probe.await.expect("join").expect("the probe succeeds");
        assert!(
            !g.breaker.is_open(),
            "a successful probe closes the breaker"
        );
    }

    /// A command that was already in flight when the outage began can
    /// land its success *after* another command has opened the breaker.
    /// Closing on that stale evidence puts every request behind it back
    /// on the full budget.
    #[tokio::test]
    async fn a_success_that_started_first_does_not_wipe_a_newer_cool_off() {
        let g = guard(2_000, 5_000);
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();

        let (admitted_tx, admitted_rx) = tokio::sync::oneshot::channel::<()>();
        let inflight = tokio::spawn({
            let g = Arc::clone(&g);
            async move {
                Guard::run(&g, async move {
                    let _ = admitted_tx.send(());
                    let _ = rx.await;
                    Ok::<_, redis::RedisError>(1)
                })
                .await
            }
        });
        // Sent from inside the guarded future, so receiving it proves the
        // generation was read before anything below fails. Yielding would
        // only *probably* get the task that far.
        admitted_rx.await.expect("the in-flight command started");

        Guard::run(&g, async { Err::<(), _>(dropped_connection()) })
            .await
            .expect_err("the concurrent command fails");
        assert!(g.breaker.is_open());

        tx.send(()).expect("the in-flight command is still waiting");
        inflight
            .await
            .expect("join")
            .expect("the in-flight command succeeds");
        assert!(
            g.breaker.is_open(),
            "a success from before the failure must not clear the cool-off"
        );
    }

    /// A prober whose deadline lapsed has its claim taken back by the
    /// caller that got through, and the failure of THAT caller starts a
    /// replacement. The original must find out and stop: renewing the
    /// replacement's window would put two probers on one connection —
    /// each keeping the other alive, and on a sentinel serializing on the
    /// same discovery lock, so probes get slower the longer the outage
    /// runs. A flag cannot tell the two apart; the claim is an id.
    #[tokio::test]
    async fn a_replacement_prober_takes_the_claim_from_the_first() {
        let g = guard(80, 40);
        Guard::run(&g, async { Err::<(), _>(dropped_connection()) })
            .await
            .expect_err("the failure opens the breaker");
        let first = g.breaker.claim_prober().expect("stands in for the task");

        // Nothing renews the deadline, so the caller after it is admitted
        // as the fallback probe and takes the claim back.
        tokio::time::sleep(Duration::from_millis(60)).await;
        Guard::run(&g, async { Err::<(), _>(dropped_connection()) })
            .await
            .expect_err("the fallback probe reaches Redis and fails");
        let second = g
            .breaker
            .claim_prober()
            .expect("the claim is free for a replacement");
        assert_ne!(first, second);

        assert!(
            !g.breaker.hold_off(first, Duration::from_secs(1)),
            "the first prober must not renew the replacement's window"
        );
        assert!(
            !g.breaker.close_from_prober(first, g.breaker.generation()),
            "nor close the breaker on evidence the replacement never asked for"
        );
        assert!(
            g.breaker.hold_off(second, Duration::from_secs(1)),
            "the prober that owns the claim still can"
        );
    }

    /// A reply from a live Redis — a script error, `WRONGTYPE`, an ACL
    /// refusal — is not an outage. Tripping on it would short-circuit
    /// the whole cool-off of healthy traffic every time one command is
    /// wrong.
    #[tokio::test]
    async fn an_error_redis_itself_reported_does_not_open_the_breaker() {
        let g = guard(80, 5_000);
        let err = Guard::run(&g, async { Err::<(), _>(server_side_error()) })
            .await
            .expect_err("the server error is passed through");
        assert!(!err.is_io_error(), "{err:?}");
        assert!(
            !g.breaker.is_open(),
            "a server reply is not a connectivity failure"
        );
    }
}

/// The background prober, against a real socket that can be black-holed
/// and healed. The breaker's own arithmetic is covered in `guard_tests`;
/// what these cases pin is WHO pays for re-testing Redis, which only
/// shows up when a command actually has to cross the network.
#[cfg(test)]
mod probe_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// Command budget. Long enough that paying it is unmistakable next to
    /// a short-circuit, short enough to keep the case quick.
    const BUDGET: Duration = Duration::from_millis(900);
    /// Cool-off window. Stands in for [`BREAKER_WINDOW`], which is 30s and
    /// would make every case here a minute long.
    const WINDOW: Duration = Duration::from_millis(250);

    /// A server that speaks just enough RESP for redis-rs to connect to it
    /// as a Redis, a sentinel or a cluster node, and that can stop
    /// answering without closing the socket — what a dropped-packet policy
    /// or a paused container looks like from the client end. A refusal
    /// would be the cheap failure (the client learns at once and spends no
    /// budget) and would not exercise this.
    struct FakeRedis {
        url: String,
        port: u16,
        answering: Arc<AtomicBool>,
        reset: tokio::sync::broadcast::Sender<()>,
        state: Arc<std::sync::Mutex<FakeState>>,
    }

    struct FakeState {
        auth: &'static str,
        ping: &'static str,
        role: &'static str,
        /// Reply to a command that is not part of a handshake. A connection
        /// keeps the one in force when it was accepted.
        command: &'static str,
        /// Port a sentinel names as the master's, and a cluster node as the
        /// owner of every slot.
        points_at: u16,
        accepted: usize,
    }

    const OK: &str = "+OK\r\n";

    impl FakeRedis {
        async fn start() -> Self {
            Self::start_with(None).await
        }

        async fn start_with(tls: Option<tokio_rustls::TlsAcceptor>) -> Self {
            let scheme = if tls.is_some() { "rediss" } else { "redis" };
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
            let port = listener.local_addr().expect("addr").port();
            let answering = Arc::new(AtomicBool::new(true));
            let (reset, _) = tokio::sync::broadcast::channel(8);
            let state = Arc::new(std::sync::Mutex::new(FakeState {
                auth: OK,
                ping: "+PONG\r\n",
                role: "master",
                command: OK,
                points_at: port,
                accepted: 0,
            }));
            tokio::spawn({
                let answering = Arc::clone(&answering);
                let reset = reset.clone();
                let state = Arc::clone(&state);
                async move {
                    while let Ok((sock, _)) = listener.accept().await {
                        lock(&state).accepted += 1;
                        let answering = Arc::clone(&answering);
                        let reset = reset.subscribe();
                        let state = Arc::clone(&state);
                        let tls = tls.clone();
                        tokio::spawn(async move {
                            match tls {
                                None => serve(sock, answering, reset, state).await,
                                Some(tls) => {
                                    if let Ok(sock) = tls.accept(sock).await {
                                        serve(sock, answering, reset, state).await;
                                    }
                                }
                            }
                        });
                    }
                }
            });
            Self {
                url: format!("{scheme}://127.0.0.1:{port}"),
                port,
                answering,
                reset,
                state,
            }
        }

        fn set(&self, change: impl FnOnce(&mut FakeState)) {
            change(&mut lock(&self.state));
        }

        fn accepted(&self) -> usize {
            lock(&self.state).accepted
        }

        fn blackhole(&self) {
            self.answering.store(false, Ordering::SeqCst);
        }

        /// Answer again, and drop the sockets that were black-holed: a
        /// peer that comes back has not been holding the client's
        /// un-answered commands, and the driver reconnects on its own.
        fn heal(&self) {
            self.answering.store(true, Ordering::SeqCst);
            self.close_connections();
        }

        fn close_connections(&self) {
            let _ = self.reset.send(());
        }
    }

    async fn serve(
        mut sock: impl tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
        answering: Arc<AtomicBool>,
        mut reset: tokio::sync::broadcast::Receiver<()>,
        state: Arc<std::sync::Mutex<FakeState>>,
    ) {
        let command_reply = lock(&state).command;
        let mut buf = [0u8; 4096];
        let mut pending: Vec<u8> = Vec::new();
        loop {
            let read = tokio::select! {
                _ = reset.recv() => return,
                read = sock.read(&mut buf) => read,
            };
            match read {
                Ok(0) | Err(_) => return,
                Ok(n) => {
                    if !answering.load(Ordering::SeqCst) {
                        continue;
                    }
                    pending.extend_from_slice(&buf[..n]);
                    for command in take_commands(&mut pending) {
                        let reply = {
                            let st = lock(&state);
                            let port = st.points_at.to_string();
                            match command.as_str() {
                                "AUTH" => st.auth.to_string(),
                                "PING" => st.ping.to_string(),
                                "CLIENT" => OK.to_string(),
                                "ROLE" => {
                                    format!("*1\r\n${}\r\n{}\r\n", st.role.len(), st.role)
                                }
                                "SENTINEL" => format!(
                                    "*2\r\n$9\r\n127.0.0.1\r\n${}\r\n{port}\r\n",
                                    port.len()
                                ),
                                "CLUSTER" => format!(
                                    "*1\r\n*3\r\n:0\r\n:16383\r\n\
                                     *2\r\n$9\r\n127.0.0.1\r\n:{port}\r\n"
                                ),
                                _ => command_reply.to_string(),
                            }
                        };
                        if sock.write_all(reply.as_bytes()).await.is_err() {
                            return;
                        }
                    }
                }
            }
        }
    }

    /// Consume whole RESP commands from `buf` and return their names: a
    /// `*N\r\n` header followed by N `$len\r\n<bytes>\r\n` bulk strings.
    fn take_commands(buf: &mut Vec<u8>) -> Vec<String> {
        let mut at = 0usize;
        let mut commands = Vec::new();
        let line_end = |buf: &[u8], from: usize| {
            buf[from..]
                .windows(2)
                .position(|w| w == b"\r\n")
                .map(|p| from + p)
        };
        let number = |buf: &[u8], from: usize, to: usize| {
            std::str::from_utf8(&buf[from..to])
                .ok()?
                .parse::<usize>()
                .ok()
        };
        'commands: while let Some(end) = line_end(buf, at) {
            let Some(argc) = number(buf, at + 1, end) else {
                break;
            };
            let mut cursor = end + 2;
            let mut name = None;
            for _ in 0..argc {
                let Some(head) = line_end(buf, cursor) else {
                    break 'commands;
                };
                let Some(len) = number(buf, cursor + 1, head) else {
                    break 'commands;
                };
                let arg = head + 2;
                cursor = arg + len + 2;
                if cursor > buf.len() {
                    break 'commands;
                }
                name.get_or_insert_with(|| String::from_utf8_lossy(&buf[arg..arg + len]).into());
            }
            at = cursor;
            commands.push(name.unwrap_or_default());
        }
        buf.drain(..at);
        commands
    }

    fn policy(timeout: Duration, window: Duration) -> FailurePolicy {
        FailurePolicy(Arc::new(Guard {
            timeout,
            breaker: Breaker::new(window),
            links: Default::default(),
            runtime: Default::default(),
        }))
    }

    /// One business command, timed. Fails open like every consumer does.
    async fn command(conn: &RedisConn) -> (RedisResult<()>, Duration) {
        let started = Instant::now();
        let outcome = match conn.acquire().await {
            Ok(mut handle) => redis::cmd("PING").query_async(&mut handle).await,
            Err(e) => Err(e),
        };
        (outcome, started.elapsed())
    }

    async fn connected(fake: &FakeRedis, policy: &FailurePolicy) -> RedisConn {
        let cfg = RedisConnConfig {
            url: Some(fake.url.clone()),
            ..Default::default()
        };
        connect_with(&cfg, policy).await.expect("connect")
    }

    /// The window expiring must not hand the next caller the bill for
    /// re-testing a Redis that is still down. It used to: the first
    /// command after the window was admitted as the probe and spent the
    /// whole budget discovering what the last one already knew — once per
    /// window, for as long as the outage lasted.
    #[tokio::test]
    async fn a_command_after_the_window_is_not_delayed_while_redis_is_still_down() {
        let fake = FakeRedis::start().await;
        let policy = policy(BUDGET, WINDOW);
        let conn = connected(&fake, &policy).await;

        fake.blackhole();
        let (outcome, elapsed) = command(&conn).await;
        outcome.expect_err("a black-holed Redis must surface as an error");
        assert!(
            elapsed >= BUDGET,
            "the first failure pays the budget: {elapsed:?}"
        );

        // Long enough for the prober to wake, spend the whole budget on a
        // PING that is never answered, and re-arm the window behind it.
        // Waiting only for the window to expire would prove less: the
        // command would still short-circuit, but on the prober being in
        // flight rather than on the window it re-armed.
        tokio::time::sleep(WINDOW + BUDGET + WINDOW).await;

        let (outcome, elapsed) = command(&conn).await;
        let err = outcome.expect_err("Redis is still down");
        assert!(
            elapsed < WINDOW,
            "a command arriving after the window must not pay the budget to \
             re-test a Redis that is still down, took {elapsed:?}"
        );
        assert!(err.to_string().contains("cool-off"), "{err}");
    }

    /// The prober is the only thing that closes the breaker now, so one
    /// that ends without closing it — task dropped, runtime gone — must
    /// not short-circuit the subsystem for the rest of the process. The
    /// window alone used to guarantee recovery; taking the probe off the
    /// request path must not take that guarantee with it.
    ///
    /// Driven through `acquire()`, which is how every consumer reaches
    /// Redis and which short-circuits on its own pre-flight check: a
    /// fallback that only `admit` knew about would never run on this
    /// path, and the subsystem would stay dead with Redis healthy.
    #[tokio::test]
    async fn a_prober_that_stops_without_closing_does_not_wedge_the_subsystem() {
        let fake = FakeRedis::start().await;
        let policy = policy(BUDGET, WINDOW);
        let conn = connected(&fake, &policy).await;

        // Claim the probe before the outage, so the failure below finds
        // the claim taken and starts no task: what is left behind when a
        // prober goes away mid-flight.
        assert!(policy.0.breaker.claim_prober().is_some());

        fake.blackhole();
        command(&conn)
            .await
            .0
            .expect_err("the outage opens the breaker");
        assert!(policy.0.breaker.is_open());

        fake.heal();
        // Past the deadline the failure armed, which nothing is renewing.
        tokio::time::sleep(WINDOW + BUDGET).await;

        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let (outcome, _) = command(&conn).await;
            if outcome.is_ok() {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "with Redis healthy and no prober alive, commands must reach it again"
            );
        }
    }

    /// And the flip side: nothing may have to arrive for the breaker to
    /// close. With the probe on the request path, a gateway seeing no
    /// traffic on that subsystem stayed in cool-off however long ago
    /// Redis came back, and the next request after that paid for the
    /// discovery.
    #[tokio::test]
    async fn redis_coming_back_closes_the_breaker_with_no_command_at_all() {
        let fake = FakeRedis::start().await;
        let policy = policy(BUDGET, WINDOW);
        let conn = connected(&fake, &policy).await;

        fake.blackhole();
        command(&conn)
            .await
            .0
            .expect_err("the outage opens the breaker");
        assert!(policy.0.breaker.is_open());

        fake.heal();

        // No command is issued in this loop: closing the breaker is the
        // prober's job, and the assertion is that it does it alone. The
        // window expiring is not the same thing — that leaves the breaker
        // waiting for evidence it has not got, which is the whole state
        // this change removes.
        let deadline = Instant::now() + Duration::from_secs(10);
        while !policy.0.breaker.is_closed() {
            assert!(
                Instant::now() < deadline,
                "the breaker must close on the prober's evidence, with no traffic"
            );
            tokio::time::sleep(WINDOW / 2).await;
        }

        let (outcome, elapsed) = command(&conn).await;
        outcome.expect("Redis is back, so the command goes through");
        assert!(elapsed < BUDGET, "{elapsed:?}");
    }

    /// A command that is not part of any handshake, so the fake answers it
    /// with what a test configured.
    async fn get(conn: &RedisConn) -> RedisResult<redis::Value> {
        let mut handle = conn.acquire().await?;
        redis::cmd("GET").arg("k").query_async(&mut handle).await
    }

    async fn wait_until_served(conn: &RedisConn, within: Duration) {
        let started = Instant::now();
        while let Err(e) = get(conn).await {
            assert!(
                started.elapsed() < within,
                "commands must reach Redis again within {within:?}: {e}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    fn sentinel_cfg(sentinels: &[&FakeRedis]) -> RedisConnConfig {
        RedisConnConfig {
            mode: RedisMode::Sentinel,
            sentinels: sentinels.iter().map(|s| s.url.clone()).collect(),
            master_name: Some("mymaster".into()),
            ..Default::default()
        }
    }

    /// The sentinels and the master both present a private CA's certificate
    /// and ask for the client's.
    #[tokio::test]
    async fn a_sentinel_deployment_uses_the_configured_certificates() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let mut ca_params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        let ca_key = rcgen::KeyPair::generate().unwrap();
        let ca = ca_params.self_signed(&ca_key).unwrap();
        let key = rcgen::KeyPair::generate().unwrap();
        let cert = rcgen::CertificateParams::new(vec!["127.0.0.1".to_string()])
            .unwrap()
            .signed_by(&key, &ca, &ca_key)
            .unwrap();
        let mut roots = rustls::RootCertStore::empty();
        roots.add(ca.der().clone()).unwrap();
        let server = rustls::ServerConfig::builder()
            .with_client_cert_verifier(
                rustls::server::WebPkiClientVerifier::builder(Arc::new(roots))
                    .build()
                    .unwrap(),
            )
            .with_single_cert(
                vec![cert.der().clone()],
                rustls::pki_types::PrivatePkcs8KeyDer::from(key.serialize_der()).into(),
            )
            .unwrap();
        let fake = FakeRedis::start_with(Some(Arc::new(server).into())).await;

        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str, pem: String| {
            let path = dir.path().join(name);
            std::fs::write(&path, pem).unwrap();
            Some(path.to_str().unwrap().to_string())
        };
        let mut cfg = sentinel_cfg(&[&fake]);
        cfg.tls.ca_file = file("ca.pem", ca.pem());
        cfg.tls.client_cert_file = file("client.pem", cert.pem());
        cfg.tls.client_key_file = file("client.key", key.serialize_pem());

        let conn = connect_with(&cfg, &policy(BUDGET, WINDOW))
            .await
            .expect("connect");
        get(&conn).await.expect("served");
    }

    /// The driver gives up reconnecting for good once an attempt is refused,
    /// so the recovery cannot depend on it.
    #[tokio::test]
    async fn a_credential_refused_for_a_while_does_not_disable_redis_for_good() {
        let fake = FakeRedis::start().await;
        let policy = policy(BUDGET, WINDOW);
        let cfg = RedisConnConfig {
            url: Some(fake.url.clone()),
            password: Some("s3cret".into()),
            ..Default::default()
        };
        let conn = connect_with(&cfg, &policy).await.expect("connect");

        fake.set(|s| s.auth = "-WRONGPASS invalid username-password pair\r\n");
        fake.close_connections();
        get(&conn).await.expect_err("the connection was closed");
        tokio::time::sleep(WINDOW * 6).await;
        assert!(policy.0.breaker.is_open(), "Redis still refuses");

        fake.set(|s| s.auth = OK);
        wait_until_served(&conn, WINDOW * 4).await;
    }

    #[tokio::test]
    async fn a_user_not_allowed_to_ping_recovers_from_an_outage() {
        let fake = FakeRedis::start().await;
        fake.set(|s| s.ping = "-NOPERM this user has no permissions to run the 'ping' command\r\n");
        for cfg in [
            RedisConnConfig {
                url: Some(fake.url.clone()),
                ..Default::default()
            },
            sentinel_cfg(&[&fake]),
        ] {
            let policy = policy(BUDGET, WINDOW);
            let conn = connect_with(&cfg, &policy).await.expect("connect");
            fake.blackhole();
            get(&conn).await.expect_err("Redis does not answer");
            fake.heal();
            wait_until_served(&conn, WINDOW * 8).await;
        }
    }

    /// Redis closes a connection that sat idle past its `timeout`. The
    /// server is there, so that must not cost a whole cool-off window —
    /// also when several commands lose the connection together.
    #[tokio::test]
    async fn a_connection_the_server_closed_is_reopened_at_once() {
        let fake = FakeRedis::start().await;
        for cfg in [
            RedisConnConfig {
                url: Some(fake.url.clone()),
                ..Default::default()
            },
            sentinel_cfg(&[&fake]),
        ] {
            let conn = connect_with(&cfg, &policy(BUDGET, BREAKER_WINDOW))
                .await
                .expect("connect");
            fake.blackhole();
            let mut inflight = tokio::task::JoinSet::new();
            for _ in 0..8 {
                let conn = conn.clone();
                inflight.spawn(async move { get(&conn).await });
            }
            tokio::time::sleep(BUDGET / 4).await;
            fake.heal();
            while let Some(outcome) = inflight.join_next().await {
                outcome
                    .expect("join")
                    .expect_err("the connection was closed");
            }
            wait_until_served(&conn, Duration::from_secs(5)).await;
        }
    }

    /// The address now reaches the new master while the open connection
    /// still ends at the old one, which answers every write `READONLY`.
    #[tokio::test]
    async fn a_connection_left_on_a_demoted_master_is_replaced() {
        for reply in [
            "-READONLY You can't write against a read only replica.\r\n",
            // A script's error before Redis 7.
            "-ERR Error running script (call to f_0): @user_script:1: @user_script: 1: \
             -READONLY You can't write against a read only replica. \r\n",
        ] {
            let fake = FakeRedis::start().await;
            for cfg in [
                RedisConnConfig {
                    url: Some(fake.url.clone()),
                    ..Default::default()
                },
                sentinel_cfg(&[&fake]),
            ] {
                fake.set(|s| s.command = reply);
                let policy = policy(BUDGET, BREAKER_WINDOW);
                let conn = connect_with(&cfg, &policy).await.expect("connect");
                fake.set(|s| s.command = OK);
                get(&conn).await.expect_err("the old master is read-only");
                assert!(!policy.0.breaker.is_open(), "Redis answered");
                wait_until_served(&conn, Duration::from_secs(5)).await;
            }
        }
    }

    /// The old master steps down before any sentinel names a reachable new
    /// one, so the first reconnect finds nothing.
    #[tokio::test]
    async fn a_failed_reconnect_after_a_demotion_is_repeated_soon() {
        let fake = FakeRedis::start().await;
        fake.set(|s| s.command = "-READONLY You can't write against a read only replica.\r\n");
        let conn = connect_with(&sentinel_cfg(&[&fake]), &policy(BUDGET, BREAKER_WINDOW))
            .await
            .expect("connect");
        fake.set(|s| (s.command, s.role) = (OK, "slave"));
        get(&conn).await.expect_err("the old master is read-only");
        tokio::time::sleep(Duration::from_millis(200)).await;
        fake.set(|s| s.role = "master");
        wait_until_served(&conn, REFRESH_RETRY_WAIT * 4).await;
    }

    /// A request runs on a proxy worker's own runtime; what its failure
    /// reopens must not be driven there.
    #[test]
    fn connections_are_reopened_on_the_runtime_that_opened_them() {
        let control = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let (fake, conn) = control.block_on(async {
            let fake = FakeRedis::start().await;
            fake.set(|s| s.command = "-READONLY You can't write against a read only replica.\r\n");
            let conn = connected(&fake, &policy(BUDGET, BREAKER_WINDOW)).await;
            fake.set(|s| s.command = OK);
            (fake, conn)
        });
        let worker = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        worker
            .block_on(get(&conn))
            .expect_err("the old master is read-only");
        // The worker is not polled again, and is gone in the end.
        drop(worker);
        control.block_on(async {
            wait_until_served(&conn, Duration::from_secs(5)).await;
            assert_eq!(fake.accepted(), 2, "reopened though the worker is gone");
        });
    }

    /// A gateway pointed at a read-only replica on purpose keeps being
    /// served from it, and does not reconnect per failed write.
    #[tokio::test]
    async fn a_node_that_stays_read_only_is_reconnected_once_per_window() {
        let fake = FakeRedis::start().await;
        fake.set(|s| s.command = "-READONLY You can't write against a read only replica.\r\n");
        let policy = policy(BUDGET, BREAKER_WINDOW);
        let conn = connected(&fake, &policy).await;
        for _ in 0..20 {
            get(&conn).await.expect_err("read-only");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(fake.accepted(), 2, "the first connection and one more");
        command(&conn).await.0.expect("reads are still served");
    }

    /// Reconnecting cannot change what a full or write-protected master
    /// answers, and in `sentinel` mode it made requests queue behind each
    /// other's master discovery.
    #[tokio::test]
    async fn an_error_another_connection_would_get_too_does_not_reconnect() {
        for reply in [
            "-OOM command not allowed when used memory > 'maxmemory'.\r\n",
            "-MISCONF Redis is configured to save RDB snapshots, but it's currently unable to \
             persist to disk.\r\n",
            "-NOREPLICAS Not enough good replicas to write.\r\n",
        ] {
            let fake = FakeRedis::start().await;
            fake.set(|s| s.command = reply);
            let conn = connect_with(&sentinel_cfg(&[&fake]), &policy(BUDGET, BREAKER_WINDOW))
                .await
                .expect("connect");
            let connected = fake.accepted();
            for _ in 0..20 {
                get(&conn).await.expect_err("the master refuses writes");
            }
            assert_eq!(fake.accepted(), connected, "{reply}");
        }
    }

    #[tokio::test]
    async fn a_sentinel_that_does_not_answer_does_not_hide_the_others() {
        let (silent, healthy) = (FakeRedis::start().await, FakeRedis::start().await);
        let cfg = sentinel_cfg(&[&silent, &healthy]);
        let policy = policy(BUDGET, WINDOW);
        silent.blackhole();
        let conn = connect_with(&cfg, &policy).await.expect("connect");

        healthy.close_connections();
        get(&conn).await.expect_err("the connection was closed");
        wait_until_served(&conn, BUDGET * 4).await;
    }

    /// A sentinel cut off from the others keeps naming the old master,
    /// which is a replica by now or gone.
    #[tokio::test]
    async fn a_sentinel_naming_the_old_master_does_not_hide_the_others() {
        let (old, outdated, healthy) = (
            FakeRedis::start().await,
            FakeRedis::start().await,
            FakeRedis::start().await,
        );
        outdated.set(|s| s.points_at = old.port);
        old.set(|s| s.role = "slave");
        let cfg = sentinel_cfg(&[&outdated, &healthy]);
        for gone in [false, true] {
            if gone {
                old.blackhole();
            }
            let before = healthy.accepted();
            let conn = connect_with(&cfg, &policy(BUDGET, WINDOW))
                .await
                .expect("connect");
            get(&conn).await.expect("served by the new master");
            assert_eq!(healthy.accepted(), before + 2, "asked, then connected to");
        }
    }

    /// The driver keeps sending to a slot owner that went silent: a command
    /// given up on does not make it look at the topology again.
    #[tokio::test]
    async fn a_cluster_whose_slot_owner_went_silent_follows_the_new_owner() {
        let (seed, old, new) = (
            FakeRedis::start().await,
            FakeRedis::start().await,
            FakeRedis::start().await,
        );
        seed.set(|s| s.points_at = old.port);
        let cfg = RedisConnConfig {
            mode: RedisMode::Cluster,
            nodes: vec![seed.url.clone()],
            ..Default::default()
        };
        let conn = connect_with(&cfg, &policy(BUDGET, WINDOW))
            .await
            .expect("connect");
        get(&conn).await.expect("served by the old owner");

        old.blackhole();
        seed.set(|s| s.points_at = new.port);
        get(&conn).await.expect_err("the old owner does not answer");
        wait_until_served(&conn, (WINDOW + BUDGET) * 3).await;
        for _ in 0..5 {
            get(&conn).await.expect("served by the new owner");
        }
    }
}

#[cfg(test)]
mod boot_connect_tests {
    use super::*;

    fn single(url: &str) -> RedisConnConfig {
        RedisConnConfig {
            mode: RedisMode::Single,
            url: Some(url.to_string()),
            ..Default::default()
        }
    }

    // The label goes into a boot WARN, so what it must never carry is the
    // password — which is exactly what the shipped way of supplying one
    // (`AISIX_RATELIMIT__REDIS__URL=redis://user:pass@host`) puts in the
    // URL this is derived from.
    #[test]
    fn names_the_endpoint_as_configured() {
        assert_eq!(
            endpoint_label(&single("rediss://user:p%40ss@10.0.0.1:6379/2")),
            "rediss://user:p%40ss@10.0.0.1:6379/2"
        );
    }

    // A one-budget bound would cut sentinel and cluster discovery short
    // in exactly the deployment those modes exist for — the one with a
    // dead node at the front of the list.
    #[test]
    fn the_connect_budget_pays_for_every_endpoint_the_walk_may_touch() {
        let per_attempt = Duration::from_secs(5);
        let budget =
            |cfg: &RedisConnConfig| discovery_budget(configured_endpoints(cfg), per_attempt);

        assert_eq!(budget(&single("redis://10.0.0.1:6379")), per_attempt);

        let cluster = RedisConnConfig {
            mode: RedisMode::Cluster,
            nodes: vec!["redis://a:6379".into(), "redis://b:6379".into()],
            ..Default::default()
        };
        assert_eq!(budget(&cluster), per_attempt * 3);

        let sentinel = RedisConnConfig {
            mode: RedisMode::Sentinel,
            master_name: Some("mymaster".into()),
            sentinels: vec![
                "redis://s1:26379".into(),
                "redis://s2:26379".into(),
                "redis://s3:26379".into(),
            ],
            ..Default::default()
        };
        assert_eq!(budget(&sentinel), per_attempt * 4);
    }

    // The message is the only place an operator meets the aggregate, and
    // the product is not a number they can find in their config — so it
    // has to name the field it was derived from as well. Pinned because
    // an e2e asserts on this text to prove the CONFIGURED budget, not
    // the default, is what a boot spent.
    #[test]
    fn a_connect_timeout_names_both_the_aggregate_and_the_field() {
        let err = connect_timed_out_error(Duration::from_secs(20), Duration::from_secs(5));
        let msg = format!("{err}");
        assert!(msg.contains("no connection within 20s"), "{msg}");
        assert!(msg.contains("redis.timeout_secs = 5s"), "{msg}");
    }

    // The label goes into a log line, and the thing most likely to make
    // a redis URL unparseable is an unescaped character in the password.
    // So the rule is not "slice carefully" — it is "emit nothing that is
    // not shaped like a host", whatever the input.
    // An entry `validate` tolerates and `connect_with` then filters out
    // must not buy a budget the walk will never spend.
    #[test]
    fn a_blank_endpoint_buys_no_budget() {
        let per_attempt = Duration::from_secs(5);
        let cluster = RedisConnConfig {
            mode: RedisMode::Cluster,
            nodes: vec!["redis://a:6379".into(), "  ".into(), String::new()],
            ..Default::default()
        };
        assert_eq!(
            discovery_budget(configured_endpoints(&cluster), per_attempt),
            per_attempt * 2
        );
    }

    #[test]
    fn names_every_topology() {
        let cluster = RedisConnConfig {
            mode: RedisMode::Cluster,
            nodes: vec!["redis://a:6379".into(), "redis://admin:pw@b:6380".into()],
            ..Default::default()
        };
        assert_eq!(
            endpoint_label(&cluster),
            "redis://a:6379,redis://admin:pw@b:6380"
        );

        let sentinel = RedisConnConfig {
            mode: RedisMode::Sentinel,
            master_name: Some("mymaster".into()),
            sentinels: vec!["redis://s1:26379".into()],
            ..Default::default()
        };
        assert_eq!(
            endpoint_label(&sentinel),
            "master mymaster via redis://s1:26379"
        );
    }
}
