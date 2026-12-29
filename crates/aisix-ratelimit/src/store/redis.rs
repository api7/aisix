//! Redis-backed shared counter store — the fix for api7/AISIX-Cloud#798.
//!
//! Every DP replica points at the same Redis, so one global window is
//! enforced across the cluster instead of one-per-replica. The counter
//! math mirrors [`super::local::LocalStore`] / [`crate::window`] exactly
//! (wall-clock-aligned fixed windows: `window_start = now - now % window`),
//! so swapping `memory ↔ redis` doesn't change observable limits — only
//! whether the count is shared.
//!
//! Key layout (hash-tagged so every key for a bucket shares one Redis
//! Cluster slot, keeping the per-bucket Lua atomic):
//! - `aisix:rl:{<bucket>}:<rps|rpm|rph|rpd|tpm|tpd>:<window_start>` — plain
//!   `INCR`/`GET` counters, `EXPIRE = window + grace`.
//! - `aisix:rl:{<bucket>}:sw:<rpm|rph|rpd|tpm|tpd>` — a `window_type:
//!   sliding` dimension: a HASH of `sub-bucket start → count`, read whole
//!   (`HGETALL`) and summed over the rolling window, pruned of sub-buckets
//!   older than the window on every write, `EXPIRE = window + step +
//!   grace`. At most `window / step + 1` fields, whatever the limit.
//! - `aisix:rl:{<bucket>}:conc` — a ZSET (`member → last-refresh time`) acting
//!   as a crash-safe distributed semaphore: acquire prunes stale entries then
//!   counts, so a slot leaked by a crashed/hung replica is reclaimed after its
//!   `conc_ttl` (with at most one extra second for rolling-upgrade safety).
//!   Live streams renew their member while their `StreamConcurrencyGuard`
//!   exists, so a deliberately long SSE response is not mistaken for a
//!   crashed replica.
//!
//! `now` is read from `redis.call('TIME')` inside every script so window
//! boundaries are identical across replicas regardless of host clock skew.
//!
//! On any Redis error the store fails **open** to a per-process
//! [`LocalStore`] (logged once): traffic keeps flowing with per-replica
//! enforcement during an outage instead of being blocked. Counts may
//! diverge from Redis until it recovers — availability over strict global
//! enforcement, matching the cache's "Redis error → proceed" stance.
//!
//! The connection is the shared [`aisix_redis::RedisConn`], so `single`,
//! `cluster`, and `sentinel` topologies all work. Because every script
//! touches several keys, each `EVAL` declares the bucket key (carrying the
//! `{<bucket>}` hash tag) so Redis Cluster routes it to the slot that owns
//! every key the script reads/writes; on single/sentinel the declared key
//! is simply ignored by the script body, which still reads the prefix from
//! `ARGV[1]`.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use aisix_core::{RateLimit, RateLimitWindowType, RedisConnConfig};
use aisix_obs::metrics::Metrics;
use aisix_redis::{ConnSlot, FailurePolicy};
use async_trait::async_trait;
use dashmap::DashMap;
use parking_lot::Mutex;
use redis::Script;

use super::{
    local::LocalStore, sliding_step_secs, token_dims, AcquireStamp, Dim, RateStore,
    StreamLeaseRefresh, DAY_SECS, MINUTE_SECS,
};
use crate::error::{LimitDetail, RateLimitError};
use crate::limiter::RateLimitStatus;

/// Default key namespace, kept distinct from `aisix:cache` so the same
/// Redis can back both the response cache and the rate limiter.
pub const DEFAULT_PREFIX: &str = "aisix:rl";
/// Default concurrency-slot lifetime ceiling. A slot not released within
/// this many seconds (crashed replica, hung upstream) is pruned from the
/// count. Generous enough to cover a long streaming response.
pub const DEFAULT_CONC_TTL_SECS: u64 = 300;
/// Extra seconds added to each window counter's TTL so a counter doesn't
/// expire a hair before its window mathematically closes.
pub const DEFAULT_GRACE_SECS: u64 = 5;
/// How often a gateway that started without its shared backend re-states
/// that it is still counting per replica. Long enough that a Redis which
/// is merely late says nothing beyond the boot WARN, short enough that a
/// permanent misconfiguration is greppable in any retained log window.
const DEGRADED_REMINDER: std::time::Duration = std::time::Duration::from_secs(300);

/// Maximum concurrent background workers draining detached concurrency-slot
/// `release` batches.
const MAX_RELEASE_BG_WORKERS: usize = 32;
/// Maximum reservation members packed into a single multi-member `ZREM`.
const MAX_ZREM_BATCH: usize = 256;

#[derive(Default)]
struct ReleaseQueueState {
    /// Queued reservation members grouped by Redis `<bucket_prefix>:conc` key.
    /// Queue admission intentionally has no drop-tail cap so burst releases
    /// never abandon live shared concurrency slots; memory stays proportional
    /// to pending members only while releases outpace Redis `ZREM` drain.
    by_conc_key: HashMap<String, VecDeque<String>>,
    /// Round-robin FIFO of `:conc` keys with at least one queued member.
    ready_keys: VecDeque<String>,
    active_workers: usize,
}

impl ReleaseQueueState {
    fn enqueue(&mut self, conc_key: String, member: String, max_workers: usize) -> bool {
        let entry = self.by_conc_key.entry(conc_key.clone()).or_default();
        let was_empty = entry.is_empty();
        entry.push_back(member);
        if was_empty {
            self.ready_keys.push_back(conc_key);
        }
        if self.active_workers < max_workers {
            self.active_workers += 1;
            true
        } else {
            false
        }
    }

    fn pop_next_batch(&mut self, max_batch: usize) -> Option<(String, Vec<String>)> {
        let cap = max_batch.max(1);
        while let Some(conc_key) = self.ready_keys.pop_front() {
            let (batch, empty_now) = match self.by_conc_key.get_mut(&conc_key) {
                Some(members) if !members.is_empty() => {
                    let n = members.len().min(cap);
                    let batch: Vec<String> = members.drain(..n).collect();
                    (batch, members.is_empty())
                }
                _ => {
                    self.by_conc_key.remove(&conc_key);
                    continue;
                }
            };
            if empty_now {
                self.by_conc_key.remove(&conc_key);
            } else {
                self.ready_keys.push_back(conc_key.clone());
            }
            return Some((conc_key, batch));
        }
        None
    }
}

struct ReleaseWorkerGuard {
    queue: Arc<Mutex<ReleaseQueueState>>,
    conn: ConnSlot,
    metrics: Option<Metrics>,
    max_workers: usize,
    max_batch: usize,
    polled_once: bool,
    disarmed: bool,
}

impl ReleaseWorkerGuard {
    fn mark_polled(&mut self) {
        self.polled_once = true;
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }
}

impl Drop for ReleaseWorkerGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let handle = tokio::runtime::Handle::try_current().ok();
        let respawn_handle = {
            let mut q = self.queue.lock();
            q.active_workers = q.active_workers.saturating_sub(1);
            if self.polled_once && !q.ready_keys.is_empty() && q.active_workers < self.max_workers {
                if let Some(handle) = handle {
                    q.active_workers += 1;
                    Some(handle)
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(handle) = respawn_handle {
            spawn_release_worker_on(
                &handle,
                Arc::clone(&self.queue),
                self.conn.clone(),
                self.metrics.clone(),
                self.max_workers,
                self.max_batch,
            );
        }
    }
}

fn spawn_release_worker_on(
    handle: &tokio::runtime::Handle,
    queue: Arc<Mutex<ReleaseQueueState>>,
    conn: ConnSlot,
    metrics: Option<Metrics>,
    max_workers: usize,
    max_batch: usize,
) {
    // Construct the RAII worker guard BEFORE `handle.spawn` so `active_workers`
    // is decremented even if the runtime drops the task before its first poll.
    let mut guard = ReleaseWorkerGuard {
        queue: Arc::clone(&queue),
        conn: conn.clone(),
        metrics: metrics.clone(),
        max_workers,
        max_batch,
        polled_once: false,
        disarmed: false,
    };
    handle.spawn(async move {
        guard.mark_polled();
        loop {
            let (conc_key, batch) = {
                let mut q = queue.lock();
                match q.pop_next_batch(max_batch) {
                    Some(item) => item,
                    None => {
                        q.active_workers = q.active_workers.saturating_sub(1);
                        guard.disarm();
                        return;
                    }
                }
            };
            let mut c = match conn.acquire().await {
                Ok(c) => c,
                Err(_) => {
                    record_failure(&metrics, "release");
                    // Yield cooperatively outside the queue mutex when connection
                    // acquisition fails synchronously (e.g. unattached boot slot or
                    // open circuit breaker) so one worker cannot monopolize a
                    // thread-per-core worker while draining thousands of keys.
                    tokio::task::coop::consume_budget().await;
                    continue;
                }
            };
            let mut cmd = redis::cmd("ZREM");
            cmd.arg(&conc_key);
            for member in &batch {
                cmd.arg(member);
            }
            let res: Result<(), redis::RedisError> = cmd.query_async(&mut c).await;
            if res.is_err() {
                // The detached tasks are the only Redis failures with
                // no log at all — nothing awaits them, so the counter
                // is their only trace.
                record_failure(&metrics, "release");
            }
            tokio::task::coop::consume_budget().await;
        }
    });
}

// Result codes returned by the acquire script's first element.
/// Dimension name reported when the script names an index this build
/// no longer knows — only reachable if the script and the caller ever
/// disagree on the dimension list, which they cannot today (both come
/// from the same `request_dims` / `token_dims` call).
const UNKNOWN_DIMENSION: &str = "unknown";

const CODE_OK: i64 = 0;
const CODE_CONCURRENCY: i64 = 1;
const CODE_TOKENS: i64 = 2;
const CODE_REQUESTS: i64 = 3;

/// What this process knows about one live concurrency member. A Redis command
/// can fail after the server applies its Lua mutation but before the client
/// receives a reply, so "not confirmed" is not always the same as "local
/// only".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LeaseOwnership {
    ConfirmedRedis,
    LocalOnly,
    Unknown,
}

/// Sliding-window arithmetic shared by the scripts below; mirrors
/// [`crate::window::SlidingWindowCounter`] (sub-bucket starts are
/// `now - now % step`, the sum covers starts in `[cur - window, cur]`).
/// A macro rather than a `const` so `concat!` can prepend it.
macro_rules! sliding_lua {
    () => {
        r#"
local function sw_read(key, now, window, step)
  local cur = now - (now % step)
  local lower = cur - window
  local flat = redis.call('HGETALL', key)
  local counts = {}
  local used = 0
  for i = 1, #flat, 2 do
    local start = tonumber(flat[i])
    if start >= lower and start <= cur then
      local n = tonumber(flat[i + 1])
      counts[start] = n
      used = used + n
    end
  end
  return used, counts, cur, lower
end

-- Seconds until the oldest sub-buckets that sum to `need` have expired.
local function sw_release(counts, now, window, step, cur, lower, need)
  local released = 0
  for start = lower, cur, step do
    released = released + (counts[start] or 0)
    if released >= need then
      local r = start + window + step - now
      if r < 1 then r = 1 end
      return r
    end
  end
  return window + step
end

-- Seconds until everything counted now has left the window; 0 if empty.
local function sw_reset(counts, now, window, step, cur, lower)
  for start = cur, lower, -step do
    if (counts[start] or 0) > 0 then
      return start + window + step - now
    end
  end
  return 0
end

local function sw_add(key, now, window, step, delta, grace)
  local cur = now - (now % step)
  redis.call('HINCRBY', key, cur, delta)
  for _, f in ipairs(redis.call('HKEYS', key)) do
    if tonumber(f) < cur - window then
      redis.call('HDEL', key, f)
    end
  end
  redis.call('EXPIRE', key, window + step + grace)
end
"#
    };
}

/// Atomic per-bucket acquire: concurrency gate + token check-only +
/// request check-and-increment, all-or-nothing. See module docs for the
/// key layout. Returns `{code, retry_after}`.
const ACQUIRE_LUA: &str = concat!(
    sliding_lua!(),
    r#"
local prefix = ARGV[1]
local member = ARGV[2]
local conc_max = tonumber(ARGV[3])
local conc_ttl = tonumber(ARGV[4])
local conc_key_ttl = tonumber(ARGV[5])
local grace = tonumber(ARGV[6])
local t = redis.call('TIME')
local now = tonumber(t[1])
-- Keep the score in seconds so rolling upgrades still understand existing
-- integer-second members, but retain Redis TIME's sub-second precision for
-- a live lease.
local conc_now = now + tonumber(t[2]) / 1000000
-- Old nodes wrote integer-second scores. Prune at a whole-second boundary so
-- a new node cannot mistake an old member acquired late in that second for a
-- stale member; the safe cost is at most one extra second of retention.
local conc_prune_before = math.floor(conc_now) - conc_ttl

local conc_key = prefix .. ':conc'
if conc_max >= 0 then
  redis.call('ZREMRANGEBYSCORE', conc_key, 0, '(' .. conc_prune_before)
  local in_flight = redis.call('ZCARD', conc_key)
  if in_flight >= conc_max then
    return {1, 0, 0, conc_max, in_flight}
  end
end

-- Each dimension is {name, window, limit, step}; step 0 is a fixed window.
local idx = 7
local nreq = tonumber(ARGV[idx]); idx = idx + 1
local req = {}
for i = 1, nreq do
  req[i] = {ARGV[idx], tonumber(ARGV[idx+1]), tonumber(ARGV[idx+2]), tonumber(ARGV[idx+3])}
  idx = idx + 4
end
local ntok = tonumber(ARGV[idx]); idx = idx + 1
local tok = {}
for i = 1, ntok do
  tok[i] = {ARGV[idx], tonumber(ARGV[idx+1]), tonumber(ARGV[idx+2]), tonumber(ARGV[idx+3])}
  idx = idx + 4
end

for i = 1, ntok do
  local name, window, limit, step = tok[i][1], tok[i][2], tok[i][3], tok[i][4]
  if step > 0 then
    local used, counts, cur, lower = sw_read(prefix .. ':sw:' .. name, now, window, step)
    if used >= limit then
      return {2, sw_release(counts, now, window, step, cur, lower, used - limit + 1), i, limit, used}
    end
  else
    local ws = now - (now % window)
    local cur = tonumber(redis.call('GET', prefix .. ':' .. name .. ':' .. ws) or '0')
    -- `>=`, matching the local backend: a token window whose committed
    -- usage has reached the cap is spent, not still admissible (#950).
    if cur >= limit then
      local retry = window - (now - ws); if retry < 1 then retry = 1 end
      return {2, retry, i, limit, cur}
    end
  end
end

for i = 1, nreq do
  local name, window, limit, step = req[i][1], req[i][2], req[i][3], req[i][4]
  if step > 0 then
    local used, counts, cur, lower = sw_read(prefix .. ':sw:' .. name, now, window, step)
    if used + 1 > limit then
      return {3, sw_release(counts, now, window, step, cur, lower, used + 1 - limit), i, limit, used}
    end
  else
    local ws = now - (now % window)
    local cur = tonumber(redis.call('GET', prefix .. ':' .. name .. ':' .. ws) or '0')
    if cur + 1 > limit then
      local retry = window - (now - ws); if retry < 1 then retry = 1 end
      return {3, retry, i, limit, cur}
    end
  end
end

for i = 1, nreq do
  local name, window, step = req[i][1], req[i][2], req[i][4]
  if step > 0 then
    sw_add(prefix .. ':sw:' .. name, now, window, step, 1, grace)
  else
    local ws = now - (now % window)
    local k = prefix .. ':' .. name .. ':' .. ws
    if redis.call('INCR', k) == 1 then
      redis.call('EXPIRE', k, window + grace)
    end
  end
end
if conc_max >= 0 then
  redis.call('ZADD', conc_key, conc_now, member)
  redis.call('EXPIRE', conc_key, conc_key_ttl)
end
-- The second element is the clock the increments were counted under, so a
-- refund can find the exact window / sub-bucket they landed in.
return {0, now, 0, 0, 0}
"#
);

/// Undo one acquire: decrement every request dimension in the window /
/// sub-bucket the acquire counted under (`at`), unless it has rolled since,
/// then release the member's concurrency slot. ARGV: prefix, member, at,
/// then the request dims as in [`ACQUIRE_LUA`].
const REFUND_LUA: &str = r#"
local prefix = ARGV[1]
local member = ARGV[2]
local at = tonumber(ARGV[3])
local now = tonumber(redis.call('TIME')[1])
local idx = 4
local nreq = tonumber(ARGV[idx]); idx = idx + 1
for i = 1, nreq do
  local name, window, step = ARGV[idx], tonumber(ARGV[idx+1]), tonumber(ARGV[idx+3])
  idx = idx + 4
  if step > 0 then
    local start = at - (at % step)
    local cur = now - (now % step)
    local key = prefix .. ':sw:' .. name
    if start >= cur - window and tonumber(redis.call('HGET', key, start) or '0') > 0 then
      redis.call('HINCRBY', key, start, -1)
    end
  else
    local ws = at - (at % window)
    if ws == now - (now % window) then
      local key = prefix .. ':' .. name .. ':' .. ws
      if tonumber(redis.call('GET', key) or '0') > 0 then
        redis.call('DECR', key)
      end
    end
  end
end
redis.call('ZREM', prefix .. ':conc', member)
return 1
"#;

/// Refresh one live streaming member's concurrency lease. The member must
/// already exist: refresh racing stream teardown must not resurrect a member
/// after `release` removed it. ARGV: prefix, member, conc_key_ttl.
const REFRESH_CONCURRENCY_LUA: &str = r#"
local prefix = ARGV[1]
local member = ARGV[2]
local conc_key_ttl = tonumber(ARGV[3])
local conc_key = prefix .. ':conc'
if not redis.call('ZSCORE', conc_key, member) then
  return 0
end
local t = redis.call('TIME')
local conc_now = tonumber(t[1]) + tonumber(t[2]) / 1000000
redis.call('ZADD', conc_key, 'XX', conc_now, member)
redis.call('EXPIRE', conc_key, conc_key_ttl)
return 1
"#;

/// Token add shared by the commit and post-stream scripts.
macro_rules! add_tokens_lua {
    () => {
        r#"
-- tpm_step / tpd_step are the sliding sub-bucket lengths; 0 is fixed.
local function add_tokens(prefix, now, tokens, grace, tpm_step, tpd_step)
  if tpm_step > 0 then
    sw_add(prefix .. ':sw:tpm', now, 60, tpm_step, tokens, grace)
    sw_add(prefix .. ':sw:tpd', now, 86400, tpd_step, tokens, grace)
    return
  end
  for _, d in ipairs({{'tpm', 60}, {'tpd', 86400}}) do
    local ws = now - (now % d[2])
    local k = prefix .. ':' .. d[1] .. ':' .. ws
    if redis.call('INCRBY', k, tokens) == tokens then
      redis.call('EXPIRE', k, d[2] + grace)
    end
  end
end
"#
    };
}

/// Post-deduct: add `tokens` to the tpm/tpd windows AND release the
/// concurrency slot held by `member`. Both token windows are always
/// touched (matching the local backend); an unread tpd counter just
/// expires. ARGV: prefix, member, tokens, grace, tpm step, tpd step (0 = fixed).
const COMMIT_LUA: &str = concat!(
    sliding_lua!(),
    add_tokens_lua!(),
    r#"
local prefix = ARGV[1]
local member = ARGV[2]
local tokens = tonumber(ARGV[3])
local grace = tonumber(ARGV[4])
local tpm_step = tonumber(ARGV[5])
local tpd_step = tonumber(ARGV[6])
-- First, so the slot is given back even when a token write fails, which
-- aborts the script.
redis.call('ZREM', prefix .. ':conc', member)
local t = redis.call('TIME')
local now = tonumber(t[1])
if tokens > 0 then
  add_tokens(prefix, now, tokens, grace, tpm_step, tpd_step)
end
return 1
"#
);

/// Post-stream token add only (no concurrency change). ARGV: prefix,
/// tokens, grace, tpm step, tpd step (0 = fixed).
const ADD_TOKENS_LUA: &str = concat!(
    sliding_lua!(),
    add_tokens_lua!(),
    r#"
local prefix = ARGV[1]
local tokens = tonumber(ARGV[2])
local grace = tonumber(ARGV[3])
local tpm_step = tonumber(ARGV[4])
local tpd_step = tonumber(ARGV[5])
local t = redis.call('TIME')
local now = tonumber(t[1])
if tokens > 0 then
  add_tokens(prefix, now, tokens, grace, tpm_step, tpd_step)
end
return 1
"#
);

/// Read-only snapshot for headers: current-minute rpm/tpm counts +
/// pruned concurrency count + seconds until each resets. ARGV: prefix,
/// conc_ttl, minute step (0 = fixed). Returns {rpm_used, tpm_used, in_flight,
/// rpm_reset, tpm_reset}.
const PEEK_LUA: &str = concat!(
    sliding_lua!(),
    r#"
local prefix = ARGV[1]
local conc_ttl = tonumber(ARGV[2])
local step = tonumber(ARGV[3])
local t = redis.call('TIME')
local now = tonumber(t[1])
local conc_now = now + tonumber(t[2]) / 1000000
-- See ACQUIRE_LUA: use the same conservative boundary so header reads do not
-- prune a live member while a rolling upgrade is in progress.
local conc_prune_before = math.floor(conc_now) - conc_ttl
local rpm, tpm, rpm_reset, tpm_reset
if step > 0 then
  local used, counts, cur, lower = sw_read(prefix .. ':sw:rpm', now, 60, step)
  rpm, rpm_reset = used, sw_reset(counts, now, 60, step, cur, lower)
  used, counts, cur, lower = sw_read(prefix .. ':sw:tpm', now, 60, step)
  tpm, tpm_reset = used, sw_reset(counts, now, 60, step, cur, lower)
else
  local ws = now - (now % 60)
  rpm = tonumber(redis.call('GET', prefix .. ':rpm:' .. ws) or '0')
  tpm = tonumber(redis.call('GET', prefix .. ':tpm:' .. ws) or '0')
  rpm_reset = 60 - (now % 60)
  tpm_reset = rpm_reset
end
redis.call('ZREMRANGEBYSCORE', prefix .. ':conc', 0, '(' .. conc_prune_before)
local inflight = redis.call('ZCARD', prefix .. ':conc')
return {rpm, tpm, inflight, rpm_reset, tpm_reset}
"#
);

pub struct RedisStore {
    conn: ConnSlot,
    prefix: String,
    conc_ttl: u64,
    grace: u64,
    /// Per-process fallback used when Redis is unreachable (fail-open).
    local: Arc<LocalStore>,
    /// Per-reservation ownership provenance for stream lease refreshes.
    /// Only a `ConfirmedRedis` member may turn a healthy ZSET miss into a
    /// terminal signal; a timeout after dispatch is deliberately `Unknown`.
    lease_members: DashMap<(String, String), LeaseOwnership>,
    /// One-shot guard so the degradation warning is logged once, not per
    /// request, while Redis stays down. Shared with the boot attach task,
    /// which starts it already set (the boot WARN said it) and clears it
    /// on attach so the NEXT outage still warns even if no store
    /// operation succeeded in between.
    degraded_logged: Arc<AtomicBool>,
    /// Prometheus handle for `aisix_redis_failures_total`. The warning
    /// above fires once per outage by design, so it cannot answer how
    /// long or how hard Redis is failing; the counter can.
    metrics: Option<Metrics>,
    /// Bounded worker pool (`MAX_RELEASE_BG_WORKERS`) and per-key coalescing
    /// queue (`MAX_ZREM_BATCH`) for detached concurrency `ZREM` releases.
    /// Pending queue depth intentionally has no drop-tail cap so burst
    /// releases never leak live shared concurrency slots; Redis connection or
    /// `ZREM` errors preserve single-attempt best-effort semantics
    /// (`aisix_redis_failures_total` and `conc_ttl` expiry) rather than
    /// retaining retry backlogs in memory.
    release_queue: Arc<Mutex<ReleaseQueueState>>,
    release_max_workers: usize,
    release_max_batch: usize,
}

impl std::fmt::Debug for RedisStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RedisStore")
            .field("prefix", &self.prefix)
            .field("conc_ttl", &self.conc_ttl)
            .finish_non_exhaustive()
    }
}

impl RedisStore {
    /// Connect using the operator's `ratelimit.redis` config. The topology
    /// (`single` / `cluster` / `sentinel`) is selected by `mode`; see
    /// [`aisix_redis::connect`].
    pub async fn connect(cfg: &RedisConnConfig) -> Result<Self, redis::RedisError> {
        let conn = aisix_redis::connect(cfg).await?;
        Ok(Self::with_slot(
            ConnSlot::filled(conn),
            Arc::new(AtomicBool::new(false)),
        ))
    }

    /// Connect for the boot path: bounded by `ratelimit.redis.timeout_secs`
    /// and never fatal.
    ///
    /// The gateway must bind its listeners whether or not Redis is up —
    /// the node-reboot case has Redis coming up *after* the gateway, and
    /// a gateway that refuses to serve until its
    /// rate-limit counters are shareable trades an availability outage for
    /// an accuracy one. So a connection that does not land inside the
    /// budget leaves the store in its ordinary degraded state (per-replica
    /// in-memory counting) and a background task attaches the shared
    /// backend the moment Redis answers. The returned error is the boot
    /// diagnostic, not a failure: it is `Some` exactly when the store
    /// started degraded.
    ///
    /// Note what this does NOT do: fall back to the `memory` backend. That
    /// would be permanent, and the operator asked for cluster-wide
    /// counting.
    ///
    /// The outer `Err` is the one failure that is still fatal: a config
    /// the driver can never use, which no amount of retrying fixes and
    /// which the operator needs told loudly rather than degraded around.
    pub async fn connect_or_attach_later(
        cfg: &RedisConnConfig,
    ) -> Result<(Self, Option<redis::RedisError>), redis::RedisError> {
        let policy = FailurePolicy::new(cfg);
        match aisix_redis::connect_bounded(cfg, &policy).await {
            Ok(conn) => Ok((
                Self::with_slot(ConnSlot::filled(conn), Arc::new(AtomicBool::new(false))),
                None,
            )),
            // Only configuration the process rejected by itself. A
            // server that answered and refused is degraded around like
            // an outage: it can be corrected on the server side while
            // this gateway keeps serving, and the re-attach below picks
            // that up without a restart.
            Err(e) if aisix_redis::is_boot_fatal(&e) => Err(e),
            Err(e) => {
                let slot = ConnSlot::empty();
                // Already "logged": the caller WARNs this failure itself,
                // naming the endpoint, so the first degraded request must
                // not repeat it.
                let degraded_logged = Arc::new(AtomicBool::new(true));
                spawn_attach(
                    slot.clone(),
                    Arc::clone(&degraded_logged),
                    cfg.clone(),
                    policy,
                );
                Ok((Self::with_slot(slot, degraded_logged), Some(e)))
            }
        }
    }

    fn with_slot(conn: ConnSlot, degraded_logged: Arc<AtomicBool>) -> Self {
        Self {
            conn,
            prefix: DEFAULT_PREFIX.into(),
            conc_ttl: DEFAULT_CONC_TTL_SECS,
            grace: DEFAULT_GRACE_SECS,
            local: Arc::new(LocalStore::new()),
            lease_members: DashMap::new(),
            degraded_logged,
            metrics: None,
            release_queue: Arc::new(Mutex::new(ReleaseQueueState::default())),
            release_max_workers: MAX_RELEASE_BG_WORKERS,
            release_max_batch: MAX_ZREM_BATCH,
        }
    }

    /// Count Redis operation failures on `metrics`. Without it the
    /// fail-open degradation below is invisible to a scrape — the whole
    /// point of the family (#1060).
    pub fn with_metrics(mut self, metrics: Metrics) -> Self {
        self.metrics = Some(metrics);
        self
    }

    pub fn with_conc_ttl(mut self, secs: u64) -> Self {
        self.conc_ttl = secs.max(1);
        self
    }

    /// Namespace the prefix by the DP's environment id. Most bucket keys are
    /// globally-unique CP UUIDs (api_key / policy ids), but the model inline
    /// limit buckets on the env-local model alias (`model:<name>`), so two
    /// environments sharing one (user-provided) Redis would otherwise merge
    /// their `model:<alias>` counters. Scoping the prefix to `<prefix>:<env_id>`
    /// isolates every bucket. Empty `env_id` (standalone / v2) leaves it
    /// unchanged. The env segment sits before the `{bucket}` hash tag, so
    /// Redis Cluster slot placement (by bucket) is unaffected.
    pub fn with_env_namespace(mut self, env_id: &str) -> Self {
        if !env_id.is_empty() {
            self.prefix = format!("{}:{}", self.prefix, env_id);
        }
        self
    }

    /// `aisix:rl:{<bucket>}` — the hash tag co-locates every key for the
    /// bucket on one Redis Cluster slot.
    fn bucket_prefix(&self, key: &str) -> String {
        format!("{}:{{{}}}", self.prefix, key)
    }

    /// Count the failure and log the fail-open transition once per
    /// outage. Every failed operation counts; only the first logs.
    fn note_failure(&self, op: &str, err: &redis::RedisError) {
        record_failure(&self.metrics, op);
        self.warn_degraded(op, err);
    }

    /// Log the fail-open transition once per outage.
    fn warn_degraded(&self, op: &str, err: &redis::RedisError) {
        if !self.degraded_logged.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                target: "aisix::ratelimit",
                op,
                error = %err,
                "shared rate-limit Redis unavailable; failing open to per-replica \
                 in-memory counting until it recovers (cluster limits not enforced \
                 during the outage)"
            );
        }
    }

    /// Mark Redis healthy again after a successful acquire (re-arms the
    /// warn). Only an acquire says so: a Redis out of memory refuses those
    /// while the calls that free or read a bucket still go through.
    fn mark_ok(&self) {
        self.degraded_logged.store(false, Ordering::Relaxed);
    }
}

/// Keep trying the shared backend until it answers, then attach it.
///
/// The cadence is the configured budget, not the breaker's cool-off
/// window: the reason the request-path prober waits a whole window is
/// that a probe against a still-dead Redis costs a caller its budget,
/// and nothing here is billed to a caller. What it buys instead is the
/// case this exists for — Redis coming up seconds after the gateway on a
/// node reboot — recovering in seconds rather than half a minute.
///
/// One attempt per iteration, and `connect_bounded` bounds each one, so
/// an unreachable Redis costs one connect attempt per sleep-plus-budget
/// for as long as the outage lasts.
///
/// A permanent misconfiguration — a wrong host, a dead Redis, an
/// unreachable subnet — used to announce itself by killing the boot. Now
/// it is a gateway with a healthy `/livez` that quietly never enforces a
/// cluster-wide limit, and the only other trace is
/// `aisix_redis_failures_total`, which moves only while rate-limited
/// traffic actually arrives. So the retry re-states it at WARN on
/// [`DEGRADED_REMINDER`], leaving the individual attempts at debug.
fn spawn_attach(
    slot: ConnSlot,
    degraded_logged: Arc<AtomicBool>,
    cfg: RedisConnConfig,
    policy: FailurePolicy,
) {
    tokio::spawn(async move {
        let retry = std::time::Duration::from_secs(cfg.timeout_secs.max(1));
        let endpoint = aisix_redis::endpoint_label(&cfg);
        let mut last_reminder = std::time::Instant::now();
        loop {
            tokio::time::sleep(retry).await;
            match aisix_redis::connect_bounded(&cfg, &policy).await {
                Ok(conn) => {
                    slot.attach(conn);
                    // Re-arm the store's one-shot degradation warning:
                    // it was set at boot so the first degraded request
                    // would not repeat the boot WARN, and a LATER outage
                    // has to be able to warn again even if no store
                    // operation succeeded in between (which is what
                    // `mark_ok` would otherwise be relied on for).
                    degraded_logged.store(false, Ordering::Relaxed);
                    tracing::info!(
                        target: "aisix::ratelimit",
                        %endpoint,
                        "shared rate-limit backend attached; cluster-wide counting resumes"
                    );
                    return;
                }
                Err(e) => {
                    if last_reminder.elapsed() >= DEGRADED_REMINDER {
                        last_reminder = std::time::Instant::now();
                        // Same `reason` the boot line carried, so the two
                        // read as one story and one filter finds both. A
                        // server that answers and refuses is not an
                        // outage, and saying "unreachable" about it sends
                        // the operator to the network.
                        let reason = aisix_redis::failure_reason(&e);
                        if reason == "refused" {
                            tracing::warn!(
                                target: "aisix::ratelimit",
                                %endpoint,
                                %reason,
                                error = %e,
                                "shared rate-limit backend is still REFUSING the configured \
                                 connection settings; cluster-wide rate limits are NOT \
                                 enforced and counting stays per-replica"
                            );
                        } else {
                            tracing::warn!(
                                target: "aisix::ratelimit",
                                %endpoint,
                                %reason,
                                error = %e,
                                "shared rate-limit backend still unreachable; cluster-wide \
                                 rate limits are NOT enforced and counting stays per-replica"
                            );
                        }
                    } else {
                        tracing::debug!(
                            target: "aisix::ratelimit",
                            %endpoint,
                            error = %e,
                            retry_secs = retry.as_secs(),
                            "shared rate-limit backend still unreachable; per-replica \
                             counting continues"
                        );
                    }
                }
            }
        }
    });
}

/// Bump `aisix_redis_failures_total` for one failed rate-limit store
/// operation. The label is subsystem-qualified because a deployment
/// points the limiter and the caches at the same Redis, and a bare
/// `acquire` could have come from either.
fn record_failure(metrics: &Option<Metrics>, op: &str) {
    if let Some(m) = metrics {
        m.record_redis_failure(&format!("ratelimit_{op}"));
    }
}

/// Sub-bucket length of a minute/day window under `window_type`; 0 tells
/// the scripts to count a fixed window.
fn step_arg(window_type: RateLimitWindowType, window_secs: u64) -> u64 {
    if window_type.is_sliding() {
        sliding_step_secs(window_secs)
    } else {
        0
    }
}

fn push_dims(args: &mut Vec<String>, dims: &[Dim]) {
    args.push(dims.len().to_string());
    for d in dims {
        args.push(d.name.to_string());
        args.push(d.window_secs.to_string());
        args.push(d.limit.to_string());
        args.push(d.step_secs.unwrap_or(0).to_string());
    }
}

impl RedisStore {
    /// Remove `member` from the shared concurrency set via a bounded background
    /// worker pool that coalesces concurrent releases on the same `:conc` key
    /// into multi-member `ZREM` commands. Queue admission never sheds accepted
    /// releases under burst load, while Redis connection or command errors
    /// remain single-attempt best-effort (bounded on the server by `conc_ttl`).
    /// A member that was never added makes this a no-op `ZREM`.
    fn spawn_shared_release(&self, key: &str, member: &str) {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let conc_key = format!("{}:conc", self.bucket_prefix(key));
        let should_spawn = self.release_queue.lock().enqueue(
            conc_key,
            member.to_string(),
            self.release_max_workers,
        );
        if should_spawn {
            spawn_release_worker_on(
                &handle,
                Arc::clone(&self.release_queue),
                self.conn.clone(),
                self.metrics.clone(),
                self.release_max_workers,
                self.release_max_batch,
            );
        }
    }
}

#[async_trait]
impl RateStore for RedisStore {
    async fn acquire(
        &self,
        key: &str,
        limits: &RateLimit,
        member: &str,
    ) -> Result<AcquireStamp, RateLimitError> {
        let prefix = self.bucket_prefix(key);
        let mut args = vec![
            prefix,
            member.to_string(),
            limits.concurrency.map(i64::from).unwrap_or(-1).to_string(),
            self.conc_ttl.to_string(),
            // Pruning retains a pre-upgrade integer-second member through its
            // boundary, so the key must survive for the same extra second.
            self.conc_ttl.saturating_add(1).to_string(),
            self.grace.to_string(),
        ];
        push_dims(&mut args, &super::request_dims(limits));
        push_dims(&mut args, &token_dims(limits));

        let script = Script::new(ACQUIRE_LUA);
        let mut invocation = script.prepare_invoke();
        // KEYS[1] carries the {bucket} hash tag for Redis Cluster routing;
        // args[0] is the same prefix the script reads from ARGV[1].
        invocation.key(&args[0]);
        for a in &args {
            invocation.arg(a);
        }
        let mut conn = match self.conn.acquire().await {
            Ok(c) => c,
            Err(e) => {
                self.note_failure("acquire", &e);
                let acquired = self.local.acquire(key, limits, member).await;
                if acquired.is_ok() && limits.concurrency.is_some() {
                    self.lease_members.insert(
                        (key.to_string(), member.to_string()),
                        LeaseOwnership::LocalOnly,
                    );
                }
                return acquired;
            }
        };
        match invocation.invoke_async::<Vec<i64>>(&mut conn).await {
            Ok(reply) => {
                self.mark_ok();
                let code = reply.first().copied().unwrap_or(CODE_OK);
                let retry = reply.get(1).copied().unwrap_or(0).max(0) as u64;
                // The script reports which dimension refused as its
                // 1-based index into the same `request_dims` /
                // `token_dims` vectors this call pushed into ARGV, so
                // the name never has to cross the wire.
                let refused = |dims: &[super::Dim]| {
                    let idx = reply.get(2).copied().unwrap_or(0);
                    let name = usize::try_from(idx)
                        .ok()
                        .and_then(|i| i.checked_sub(1))
                        .and_then(|i| dims.get(i))
                        .map(|d| d.name)
                        .unwrap_or(UNKNOWN_DIMENSION);
                    let limit = reply.get(3).copied().unwrap_or(0).max(0) as u64;
                    let used = reply.get(4).copied().unwrap_or(0).max(0) as u64;
                    LimitDetail::window(name, limit, used, retry)
                };
                match code {
                    CODE_OK => {
                        if limits.concurrency.is_some() {
                            self.lease_members.insert(
                                (key.to_string(), member.to_string()),
                                LeaseOwnership::ConfirmedRedis,
                            );
                        }
                        Ok(AcquireStamp {
                            at_secs: retry,
                            shared: true,
                        })
                    }
                    CODE_CONCURRENCY => {
                        let limit = reply.get(3).copied().unwrap_or(0).max(0) as u64;
                        let in_flight = reply.get(4).copied().unwrap_or(0).max(0) as u64;
                        Err(RateLimitError::Concurrency {
                            detail: LimitDetail::concurrency(limit, in_flight),
                        })
                    }
                    CODE_TOKENS => Err(RateLimitError::Tokens {
                        scope: aisix_core::RateLimitScope::Tokens,
                        detail: refused(&token_dims(limits)),
                    }),
                    CODE_REQUESTS => Err(RateLimitError::Requests {
                        scope: aisix_core::RateLimitScope::Requests,
                        detail: refused(&super::request_dims(limits)),
                    }),
                    _ => Ok(AcquireStamp {
                        at_secs: retry,
                        shared: true,
                    }),
                }
            }
            Err(e) => {
                self.note_failure("acquire", &e);
                let acquired = self.local.acquire(key, limits, member).await;
                if acquired.is_ok() && limits.concurrency.is_some() {
                    // A reply can be lost after Redis has already applied the
                    // Lua acquire. Probe on refresh rather than assuming the
                    // local fallback was the only reservation.
                    self.lease_members.insert(
                        (key.to_string(), member.to_string()),
                        LeaseOwnership::Unknown,
                    );
                }
                acquired
            }
        }
    }

    async fn commit(&self, key: &str, tokens: u64, member: &str, window_type: RateLimitWindowType) {
        // Only a member that took a concurrency slot has an ownership entry.
        let may_hold_remote_slot = self
            .lease_members
            .remove(&(key.to_string(), member.to_string()))
            .is_some_and(|(_, ownership)| ownership != LeaseOwnership::LocalOnly);
        let prefix = self.bucket_prefix(key);
        let mut conn = match self.conn.acquire().await {
            Ok(c) => c,
            Err(e) => {
                self.note_failure("commit", &e);
                if may_hold_remote_slot {
                    self.spawn_shared_release(key, member);
                }
                return self.local.commit(key, tokens, member, window_type).await;
            }
        };
        let res: Result<i64, redis::RedisError> = Script::new(COMMIT_LUA)
            .key(&prefix)
            .arg(&prefix)
            .arg(member)
            .arg(tokens)
            .arg(self.grace)
            .arg(step_arg(window_type, MINUTE_SECS))
            .arg(step_arg(window_type, DAY_SECS))
            .invoke_async(&mut conn)
            .await;
        match res {
            Ok(_) => {
                // Symmetric with `release`, and for the same reason: a
                // reservation whose `acquire` fell back to the local
                // store still holds a local concurrency slot, and this
                // commit went to the shared backend, whose ZSET never
                // held the member. Without this the slot is never given
                // back — `LocalStore` has no ttl — so the local in-flight
                // baseline for that bucket is permanently raised by the
                // number of requests in flight when the backend
                // attached, and a LATER outage then fails CLOSED on a
                // path whose whole contract is to fail open.
                // `LocalStore::release` is non-inserting and ignores
                // `member` — its `in_flight` is a plain counter — so
                // this is a no-op for a bucket with no local slots at
                // all, and otherwise gives back A slot rather than
                // necessarily THIS member's. During a handover that can
                // return a slot another degraded request is still
                // holding, under-counting local in-flight by one.
                // Accepted: it errs toward admitting traffic on a path
                // whose contract is to fail open, `saturating_sub`
                // bounds it, and the alternative is tracking per-member
                // local ownership that `LocalStore` deliberately does
                // not keep.
                self.local.release(key, member);
            }
            Err(e) => {
                self.note_failure("commit", &e);
                if may_hold_remote_slot {
                    self.spawn_shared_release(key, member);
                }
                self.local.commit(key, tokens, member, window_type).await;
            }
        }
    }

    async fn refund(&self, key: &str, limits: &RateLimit, member: &str, stamp: AcquireStamp) {
        let ownership = self
            .lease_members
            .remove(&(key.to_string(), member.to_string()))
            .map(|(_, v)| v);
        let may_hold_remote_slot =
            limits.concurrency.is_some() && !matches!(ownership, Some(LeaseOwnership::LocalOnly));
        if !stamp.shared {
            self.local.refund(key, limits, member, stamp).await;
            if may_hold_remote_slot {
                // An acquire whose reply was lost may still have added the
                // member on Redis; give it back as `release` would.
                self.spawn_shared_release(key, member);
            }
            return;
        }
        let prefix = self.bucket_prefix(key);
        let mut args = vec![prefix, member.to_string(), stamp.at_secs.to_string()];
        push_dims(&mut args, &super::request_dims(limits));
        let script = Script::new(REFUND_LUA);
        let mut invocation = script.prepare_invoke();
        invocation.key(&args[0]);
        for a in &args {
            invocation.arg(a);
        }
        let mut conn = match self.conn.acquire().await {
            Ok(c) => c,
            Err(e) => {
                // The count stays — an outage errs toward over-counting a
                // refused request — but the slot is still given back.
                self.note_failure("refund", &e);
                if may_hold_remote_slot {
                    self.spawn_shared_release(key, member);
                }
                return;
            }
        };
        match invocation.invoke_async::<i64>(&mut conn).await {
            Ok(_) => {}
            Err(e) => {
                self.note_failure("refund", &e);
                if may_hold_remote_slot {
                    self.spawn_shared_release(key, member);
                }
            }
        }
    }

    fn release(&self, key: &str, member: &str) {
        self.release_reservation(key, member, true);
    }

    fn release_reservation(&self, key: &str, member: &str, has_concurrency_slot: bool) {
        let ownership = self
            .lease_members
            .remove(&(key.to_string(), member.to_string()))
            .map(|(_, v)| v);
        // Drop the local slot first (a cheap no-op when the bucket was
        // never acquired locally); covers the degraded-acquire case.
        self.local.release(key, member);
        if has_concurrency_slot && !matches!(ownership, Some(LeaseOwnership::LocalOnly)) {
            self.spawn_shared_release(key, member);
        }
    }

    /// The `ZREM` reaches Redis after the acquire it undoes: both travel on
    /// the same multiplexed connection, and the acquire was queued first.
    fn release_unanswered(&self, key: &str, member: &str) {
        self.spawn_shared_release(key, member);
    }

    fn add_tokens(&self, key: &str, tokens: u64, window_type: RateLimitWindowType) {
        if tokens == 0 {
            return;
        }
        // Best-effort fire-and-forget to Redis; also record locally so the
        // count is right if a later request falls back during an outage.
        self.local.add_tokens(key, tokens, window_type);
        let prefix = self.bucket_prefix(key);
        let grace = self.grace;
        let conn = self.conn.clone();
        let metrics = self.metrics.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let mut c = match conn.acquire().await {
                    Ok(c) => c,
                    Err(_) => {
                        record_failure(&metrics, "add_tokens");
                        return;
                    }
                };
                let res: Result<i64, redis::RedisError> = Script::new(ADD_TOKENS_LUA)
                    .key(&prefix)
                    .arg(&prefix)
                    .arg(tokens)
                    .arg(grace)
                    .arg(step_arg(window_type, MINUTE_SECS))
                    .arg(step_arg(window_type, DAY_SECS))
                    .invoke_async(&mut c)
                    .await;
                if res.is_err() {
                    record_failure(&metrics, "add_tokens");
                }
            });
        }
    }

    fn stream_lease_refresh_interval(&self) -> Option<std::time::Duration> {
        let millis = self
            .conc_ttl
            .saturating_mul(1_000)
            .saturating_div(3)
            .clamp(100, 60_000);
        Some(std::time::Duration::from_millis(millis))
    }

    async fn refresh_stream_lease(&self, key: &str, member: &str) {
        let _ = self.refresh_stream_lease_outcome(key, member).await;
    }

    async fn refresh_stream_lease_outcome(&self, key: &str, member: &str) -> StreamLeaseRefresh {
        let ownership = self
            .lease_members
            .get(&(key.to_string(), member.to_string()))
            .map(|entry| *entry);
        let Some(ownership) = ownership else {
            // The member was already released, or this store never admitted
            // it. It is not a live shared lease that can be conclusively lost.
            return StreamLeaseRefresh::Unavailable;
        };
        if matches!(ownership, LeaseOwnership::LocalOnly) {
            // `conn.acquire` failed before a command could be dispatched.
            // This member exists solely in the local fail-open fallback.
            return StreamLeaseRefresh::Unavailable;
        }
        let prefix = self.bucket_prefix(key);
        let mut conn = match self.conn.acquire().await {
            Ok(c) => c,
            Err(e) => {
                self.note_failure("refresh", &e);
                // A post-dispatch I/O failure opens the shared Redis breaker.
                // While it short-circuits, Unknown stays fail-open; only a
                // later successful refresh can promote it to confirmed Redis
                // ownership.
                return StreamLeaseRefresh::Unavailable;
            }
        };
        let res: Result<i64, redis::RedisError> = Script::new(REFRESH_CONCURRENCY_LUA)
            .key(&prefix)
            .arg(&prefix)
            .arg(member)
            .arg(self.conc_ttl.saturating_add(1))
            .invoke_async(&mut conn)
            .await;
        match res {
            Ok(1) => {
                if matches!(ownership, LeaseOwnership::Unknown) {
                    self.lease_members.insert(
                        (key.to_string(), member.to_string()),
                        LeaseOwnership::ConfirmedRedis,
                    );
                }
                StreamLeaseRefresh::Renewed
            }
            Ok(0) => {
                // Redis did answer: the member itself is gone. This is not a
                // backend outage, so return the definitive loss to the stream
                // hold.
                if matches!(ownership, LeaseOwnership::ConfirmedRedis) {
                    StreamLeaseRefresh::Missing
                } else {
                    // A command may have failed before Redis ever saw it, so
                    // an Unknown member's absence is fail-open, not proof of
                    // an externally released live lease.
                    StreamLeaseRefresh::Unavailable
                }
            }
            Ok(_) => StreamLeaseRefresh::Unavailable,
            Err(e) => {
                self.note_failure("refresh", &e);
                StreamLeaseRefresh::Unavailable
            }
        }
    }

    async fn peek(&self, key: &str, limits: &RateLimit) -> Option<RateLimitStatus> {
        if limits.is_unrestricted() {
            return None;
        }
        let prefix = self.bucket_prefix(key);
        let mut conn = match self.conn.acquire().await {
            Ok(c) => c,
            Err(e) => {
                self.note_failure("peek", &e);
                return self.local.peek(key, limits).await;
            }
        };
        let reply: Result<Vec<i64>, redis::RedisError> = Script::new(PEEK_LUA)
            .key(&prefix)
            .arg(&prefix)
            .arg(self.conc_ttl)
            .arg(step_arg(limits.window_type, MINUTE_SECS))
            .invoke_async(&mut conn)
            .await;
        match reply {
            Ok(v) => Some(RateLimitStatus {
                rpm_limit: limits.rpm,
                rpm_used: v.first().copied().unwrap_or(0).max(0) as u64,
                rpm_reset_secs: v.get(3).copied().unwrap_or(0).max(0) as u64,
                tpm_limit: limits.tpm,
                tpm_used: v.get(1).copied().unwrap_or(0).max(0) as u64,
                tpm_reset_secs: v.get(4).copied().unwrap_or(0).max(0) as u64,
                concurrency_limit: limits.concurrency,
                in_flight: v.get(2).copied().unwrap_or(0).max(0) as u32,
            }),
            Err(e) => {
                self.note_failure("peek", &e);
                self.local.peek(key, limits).await
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_core::RedisMode;
    use std::collections::HashSet;
    use std::sync::atomic::AtomicUsize;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;
    use tokio::sync::Notify;

    async fn read_resp_frame<R: tokio::io::AsyncBufRead + Unpin>(
        reader: &mut R,
    ) -> std::io::Result<Option<Vec<String>>> {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            return Ok(None);
        }
        let header = line.trim_end_matches(['\r', '\n']);
        let Some(count_str) = header.strip_prefix('*') else {
            return Ok(Some(vec![header.to_string()]));
        };
        let count: usize = count_str.parse().unwrap_or(0);
        let mut args = Vec::with_capacity(count);
        for _ in 0..count {
            line.clear();
            reader.read_line(&mut line).await?;
            let len: usize = line
                .trim_end_matches(['\r', '\n'])
                .strip_prefix('$')
                .unwrap_or("0")
                .parse()
                .unwrap_or(0);
            let mut buf = vec![0u8; len + 2];
            reader.read_exact(&mut buf).await?;
            args.push(String::from_utf8_lossy(&buf[..len]).into_owned());
        }
        Ok(Some(args))
    }

    #[tokio::test]
    async fn slow_redis_coalesces_hot_key_releases_without_dropping_members_or_exceeding_worker_cap(
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        type RecordedZremBatches = Arc<Mutex<Vec<(String, Vec<String>)>>>;
        enum MockReply {
            Immediate(&'static [u8]),
            Zrem(usize),
        }

        let zrem_arrived = Arc::new(Notify::new());
        let unblock_zrems = Arc::new(Notify::new());
        let zrem_batches: RecordedZremBatches = Arc::new(Mutex::new(Vec::new()));
        let in_flight_zrems = Arc::new(AtomicUsize::new(0));
        let peak_in_flight_zrems = Arc::new(AtomicUsize::new(0));

        let srv_arrived = Arc::clone(&zrem_arrived);
        let srv_unblock = Arc::clone(&unblock_zrems);
        let srv_batches = Arc::clone(&zrem_batches);
        let srv_in_flight = Arc::clone(&in_flight_zrems);
        let srv_peak = Arc::clone(&peak_in_flight_zrems);

        let server = tokio::spawn(async move {
            let mut gate_open = false;
            while let Ok((stream, _)) = listener.accept().await {
                let arrived = Arc::clone(&srv_arrived);
                let unblock = Arc::clone(&srv_unblock);
                let batches = Arc::clone(&srv_batches);
                let in_flight = Arc::clone(&srv_in_flight);
                let peak = Arc::clone(&srv_peak);
                let already_open = gate_open;
                gate_open = true;

                let (rd, mut wr) = stream.into_split();
                let (reply_tx, mut reply_rx) = tokio::sync::mpsc::unbounded_channel::<MockReply>();
                let writer_in_flight = Arc::clone(&in_flight);
                tokio::spawn(async move {
                    let mut barrier_open = already_open;
                    while let Some(reply) = reply_rx.recv().await {
                        match reply {
                            MockReply::Immediate(bytes) => {
                                let _ = wr.write_all(bytes).await;
                            }
                            MockReply::Zrem(removed) => {
                                if !barrier_open {
                                    unblock.notified().await;
                                    barrier_open = true;
                                }
                                writer_in_flight.fetch_sub(1, Ordering::SeqCst);
                                let _ = wr.write_all(format!(":{removed}\r\n").as_bytes()).await;
                            }
                        }
                    }
                });

                tokio::spawn(async move {
                    let mut reader = BufReader::new(rd);
                    while let Ok(Some(args)) = read_resp_frame(&mut reader).await {
                        if args.is_empty() {
                            continue;
                        }
                        match args[0].to_ascii_uppercase().as_str() {
                            "PING" => {
                                let _ = reply_tx.send(MockReply::Immediate(b"+PONG\r\n"));
                            }
                            "ZREM" => {
                                let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                                peak.fetch_max(cur, Ordering::SeqCst);
                                let key = args.get(1).cloned().unwrap_or_default();
                                let members = args.into_iter().skip(2).collect::<Vec<_>>();
                                let removed = members.len();
                                batches.lock().push((key, members));
                                let _ = reply_tx.send(MockReply::Zrem(removed));
                                arrived.notify_waiters();
                            }
                            "HELLO" => {
                                let _ = reply_tx.send(MockReply::Immediate(
                                    b"-ERR unknown command 'HELLO'\r\n",
                                ));
                            }
                            _ => {
                                let _ = reply_tx.send(MockReply::Immediate(b"+OK\r\n"));
                            }
                        }
                    }
                });
            }
        });

        let cfg = RedisConnConfig {
            mode: RedisMode::Single,
            url: Some(format!("redis://{addr}")),
            ..Default::default()
        };
        let mut store = RedisStore::connect(&cfg).await.unwrap();
        // Shrink pool to 2 workers and 64-member batch cap so saturation,
        // multi-batch hot-key splitting, and round-robin fairness are deterministic.
        store.release_max_workers = 2;
        store.release_max_batch = 64;

        // First release occupies worker 1 at the server reply barrier.
        store.release("hot", "m-0");
        loop {
            let fut = zrem_arrived.notified();
            if !zrem_batches.lock().is_empty() {
                break;
            }
            fut.await;
        }

        // Enqueue 599 more releases on `hot` plus 40 releases across 8 sibling
        // keys while Redis replies are paused (640 total members).
        for i in 1..600 {
            store.release("hot", &format!("m-{i}"));
        }
        for s in 0..8 {
            for j in 0..5 {
                store.release(&format!("sib-{s}"), &format!("s-{s}-{j}"));
            }
        }
        assert_eq!(store.release_queue.lock().active_workers, 2);

        // Wait for worker 2's pipelined ZREM to arrive while replies are still
        // withheld, then yield briefly so any regressed 3rd+ worker would also
        // pipeline a ZREM and trip the exact in-flight bound check.
        loop {
            let fut = zrem_arrived.notified();
            if zrem_batches.lock().len() >= 2 {
                break;
            }
            fut.await;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        assert_eq!(
            in_flight_zrems.load(Ordering::SeqCst),
            2,
            "expected exactly 2 in-flight ZREMs while reply barrier is closed"
        );

        // Unblock Redis and wait for the queue and worker count to drain to zero.
        unblock_zrems.notify_waiters();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                let done = {
                    let q = store.release_queue.lock();
                    q.active_workers == 0 && q.ready_keys.is_empty() && q.by_conc_key.is_empty()
                };
                if done {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("release queue failed to drain within 5s");

        let recorded = zrem_batches.lock().clone();
        let mut seen_hot = HashSet::new();
        let mut seen_siblings = HashSet::new();
        let mut hot_commands = 0usize;
        for (conc_key, members) in &recorded {
            assert!(
                !members.is_empty() && members.len() <= 64,
                "batch size {} violated [1, 64]",
                members.len()
            );
            if conc_key == "aisix:rl:{hot}:conc" {
                hot_commands += 1;
                for m in members {
                    seen_hot.insert(m.clone());
                }
            } else {
                for m in members {
                    seen_siblings.insert((conc_key.clone(), m.clone()));
                }
            }
        }

        // Zero dropped members: every one of the 600 hot + 40 sibling releases arrived.
        assert_eq!(seen_hot.len(), 600, "hot key lost release members");
        assert_eq!(seen_siblings.len(), 40, "sibling keys lost release members");
        // Coalesced: 600 hot-key releases took <= 12 ZREM commands instead of 600.
        assert!(
            hot_commands <= 12,
            "expected coalesced ZREM batches (<= 12 commands), got {hot_commands}"
        );
        assert_eq!(
            peak_in_flight_zrems.load(Ordering::SeqCst),
            2,
            "concurrent in-flight ZREMs must saturate at and never exceed 2-worker bound"
        );
        let last_hot_pos = recorded
            .iter()
            .rposition(|(k, _)| k == "aisix:rl:{hot}:conc")
            .expect("hot batches recorded");
        let last_sib_pos = recorded
            .iter()
            .rposition(|(k, _)| k != "aisix:rl:{hot}:conc")
            .expect("sibling batches recorded");
        assert!(
            last_sib_pos < last_hot_pos,
            "round-robin fairness violated: sibling batch at {last_sib_pos} trailed final hot batch at {last_hot_pos}"
        );
        server.abort();
    }

    #[tokio::test]
    async fn mid_poll_guard_drop_respawns_worker_and_counts_release_failures() {
        let metrics = Metrics::new(false);
        let queue = Arc::new(Mutex::new(ReleaseQueueState::default()));
        {
            let mut q = queue.lock();
            assert!(q.enqueue("k1:conc".into(), "a1".into(), 1));
            assert!(!q.enqueue("k1:conc".into(), "a2".into(), 1));
            assert!(!q.enqueue("k1:conc".into(), "a3".into(), 1));
            assert!(!q.enqueue("k2:conc".into(), "b1".into(), 1));
            assert_eq!(q.active_workers, 1);
        }

        // Simulate a worker cancelled/aborted after its first poll while 3
        // batches ([a1, a2], [b1], [a3]) remain queued against an unattached slot.
        let polled_guard = ReleaseWorkerGuard {
            queue: Arc::clone(&queue),
            conn: ConnSlot::empty(),
            metrics: Some(metrics.clone()),
            max_workers: 1,
            max_batch: 2,
            polled_once: true,
            disarmed: false,
        };
        drop(polled_guard);

        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                let done = {
                    let q = queue.lock();
                    q.active_workers == 0 && q.ready_keys.is_empty() && q.by_conc_key.is_empty()
                };
                if done {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("replacement worker failed to drain remaining batches");

        // Also verify ZREM server error response increments ratelimit_release.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let err_server = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let (rd, mut wr) = stream.into_split();
                    let mut reader = BufReader::new(rd);
                    while let Ok(Some(args)) = read_resp_frame(&mut reader).await {
                        if args.is_empty() {
                            continue;
                        }
                        match args[0].to_ascii_uppercase().as_str() {
                            "PING" => {
                                let _ = wr.write_all(b"+PONG\r\n").await;
                            }
                            "ZREM" => {
                                let _ = wr.write_all(b"-ERR forced ZREM failure\r\n").await;
                            }
                            "HELLO" => {
                                let _ = wr.write_all(b"-ERR unknown command 'HELLO'\r\n").await;
                            }
                            _ => {
                                let _ = wr.write_all(b"+OK\r\n").await;
                            }
                        }
                    }
                });
            }
        });
        let cfg = RedisConnConfig {
            mode: RedisMode::Single,
            url: Some(format!("redis://{addr}")),
            ..Default::default()
        };
        let err_store = RedisStore::connect(&cfg)
            .await
            .unwrap()
            .with_metrics(metrics.clone());
        err_store.release("err-bucket", "m-err");
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                let done = {
                    let q = err_store.release_queue.lock();
                    q.active_workers == 0 && q.ready_keys.is_empty()
                };
                if done {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("error store failed to drain");
        err_server.abort();

        let rendered = metrics.render();
        let count: f64 = rendered
            .lines()
            .find_map(|l| {
                l.trim()
                    .strip_prefix("aisix_redis_failures_total{operation=\"ratelimit_release\"} ")
            })
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0.0);
        assert_eq!(
            count, 4.0,
            "expected 4 failed release batches (3 acquire + 1 ZREM) counted in ratelimit_release, got {count} in:\n{rendered}"
        );
    }

    #[test]
    fn guard_drop_before_first_poll_and_round_robin_drain_preserve_invariants() {
        let queue = Arc::new(Mutex::new(ReleaseQueueState::default()));
        {
            let mut q = queue.lock();
            assert!(q.enqueue("k1:conc".into(), "a1".into(), 1));
            assert!(!q.enqueue("k1:conc".into(), "a2".into(), 1));
            assert!(!q.enqueue("k1:conc".into(), "a3".into(), 1));
            assert!(!q.enqueue("k2:conc".into(), "b1".into(), 1));
            assert_eq!(q.active_workers, 1);
        }

        // Dropping an unpolled ReleaseWorkerGuard (e.g. runtime shutdown before
        // first poll) decrements active_workers without recursing.
        let unpolled = ReleaseWorkerGuard {
            queue: Arc::clone(&queue),
            conn: ConnSlot::empty(),
            metrics: None,
            max_workers: 1,
            max_batch: 2,
            polled_once: false,
            disarmed: false,
        };
        drop(unpolled);
        assert_eq!(queue.lock().active_workers, 0);

        // Round-robin fairness: max_batch=2 drains 2 from k1, then 1 from k2,
        // then the remaining 1 from k1, cleaning up map entries on empty.
        let mut q = queue.lock();
        assert_eq!(
            q.pop_next_batch(2),
            Some(("k1:conc".into(), vec!["a1".into(), "a2".into()]))
        );
        assert_eq!(
            q.pop_next_batch(2),
            Some(("k2:conc".into(), vec!["b1".into()]))
        );
        assert!(!q.by_conc_key.contains_key("k2:conc"));
        assert_eq!(
            q.pop_next_batch(2),
            Some(("k1:conc".into(), vec!["a3".into()]))
        );
        assert!(q.pop_next_batch(2).is_none());
        assert!(q.by_conc_key.is_empty());
        assert!(q.ready_keys.is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn rpm_only_and_local_only_streams_skip_remote_zrem_while_releasing_local_in_flight() {
        let metrics = Metrics::new(false);
        let store = Arc::new(
            RedisStore::with_slot(ConnSlot::empty(), Arc::new(AtomicBool::new(false)))
                .with_metrics(metrics.clone()),
        );
        let limiter = crate::Limiter::with_store(store.clone());
        let rpm_only = RateLimit {
            rpm: Some(100),
            ..RateLimit::default()
        };
        for i in 0..2048 {
            let key = format!("rpm-only-{i}");
            let pre = limiter.pre_commit(&key, &rpm_only).await.unwrap();
            let hold = crate::MultiReservation::new(vec![pre]).into_stream_hold();
            drop(hold);
        }
        {
            let q = store.release_queue.lock();
            assert_eq!(q.active_workers, 0);
            assert!(
                q.by_conc_key.is_empty(),
                "RPM-only reservations never ZADD a shared slot and must enqueue zero ZREMs"
            );
            assert!(store.lease_members.is_empty());
        }
        assert_eq!(
            store
                .local
                .peek("rpm-only-0", &rpm_only)
                .await
                .unwrap()
                .in_flight,
            0,
            "local fallback in_flight must still return to 0 on stream teardown"
        );

        // A degraded concurrency-limited acquire where `conn.acquire()` failed
        // before dispatching any command (`LocalOnly`) must also release its
        // local concurrency slot without queueing an unreachable remote ZREM,
        // whereas an `Unknown` post-dispatch lease MUST still enqueue ZREM.
        let conc_one = RateLimit {
            concurrency: Some(1),
            ..RateLimit::default()
        };
        let pre_local = limiter
            .pre_commit("degraded-conc", &conc_one)
            .await
            .unwrap();
        let hold_local = crate::MultiReservation::new(vec![pre_local]).into_stream_hold();
        drop(hold_local);
        assert!(
            store.release_queue.lock().by_conc_key.is_empty(),
            "LocalOnly degraded concurrency reservation never dispatched to Redis"
        );
        // Subsequent acquire succeeds because local `in_flight` was released.
        let pre_again = limiter
            .pre_commit("degraded-conc", &conc_one)
            .await
            .unwrap();
        drop(pre_again);

        let release_failures = || -> f64 {
            metrics
                .render()
                .lines()
                .find_map(|l| {
                    l.trim().strip_prefix(
                        "aisix_redis_failures_total{operation=\"ratelimit_release\"} ",
                    )
                })
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0.0)
        };
        assert_eq!(
            release_failures(),
            0.0,
            "RPM-only and LocalOnly releases must not dispatch remote ZREMs"
        );

        // Simulate `Unknown` provenance (command dispatched, reply lost): must still queue ZREM.
        store.lease_members.insert(
            ("unknown-conc".into(), "m-unknown".into()),
            LeaseOwnership::Unknown,
        );
        store.release_reservation("unknown-conc", "m-unknown", true);
        {
            let q = store.release_queue.lock();
            assert_eq!(
                q.active_workers, 1,
                "Unknown lease must spawn release worker"
            );
            assert!(
                q.by_conc_key.contains_key("aisix:rl:{unknown-conc}:conc"),
                "Unknown lease must enqueue remote ZREM member"
            );
        }
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while store.release_queue.lock().active_workers > 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("Unknown release worker did not drain");
        assert_eq!(
            release_failures(),
            1.0,
            "Unknown lease release must attempt remote ZREM"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn fast_fail_release_worker_cooperatively_yields_to_ready_tasks() {
        let store = Arc::new(RedisStore::with_slot(
            ConnSlot::empty(),
            Arc::new(AtomicBool::new(false)),
        ));
        let q = Arc::clone(&store.release_queue);
        store.release("k-0", "m0");
        let other = tokio::spawn(async move {
            let q = q.lock();
            (q.active_workers, q.by_conc_key.len())
        });
        for i in 1..4096 {
            store.release(&format!("k-{i}"), &format!("m{i}"));
        }
        let (workers, pending) = other.await.unwrap();
        assert!(
            workers > 0 && pending > 0,
            "first release worker drained every fast-fail key without yielding (workers={workers}, pending={pending})"
        );
        // Allow remaining workers to finish draining cleanly.
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                let done = {
                    let q = store.release_queue.lock();
                    q.active_workers == 0 && q.by_conc_key.is_empty()
                };
                if done {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("fast-fail release queue did not finish draining");
    }
}
