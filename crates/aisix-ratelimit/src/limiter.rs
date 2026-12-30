//! Two-phase limiter keyed on an opaque `key` (the caller's ApiKey id /
//! policy bucket in production), backed by a pluggable [`RateStore`].
//!
//! Phase 1 — **pre-commit**, called before the upstream request fires:
//! - check concurrency (acquire a slot or fail)
//! - check + increment RPS / RPM / RPH / RPD counters
//! - *check-only* TPM / TPD (we don't know the token cost yet)
//!
//! Phase 2 — **post-deduct**, called after the upstream response
//! completes:
//! - add actual `prompt_tokens + completion_tokens` to TPM / TPD
//! - release the concurrency slot
//!
//! The returned [`Reservation`] handle releases the concurrency slot on
//! drop if `commit_tokens` isn't called, so callers can't forget on the
//! error path.
//!
//! The counters live wherever the [`RateStore`] keeps them: the default
//! [`crate::store::local::LocalStore`] is per-process (historical
//! behaviour), while [`crate::store::redis::RedisStore`] shares them
//! across every DP replica so a cluster enforces one global window
//! (api7/AISIX-Cloud#798).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use aisix_core::models::RateLimitPolicy;
use aisix_core::{RateLimit, RateLimitWindowType, ResourceEntry};

use crate::clock::Clock;
use crate::error::RateLimitError;
use crate::store::local::LocalStore;
use crate::store::{AcquireStamp, RateStore, StreamLeaseRefresh};

/// Current window state for a single key, returned by [`Limiter::peek`].
/// Used by the proxy handlers to inject the `x-ratelimit-*` response
/// headers that OpenAI SDK clients expect.
#[derive(Debug, Clone)]
pub struct RateLimitStatus {
    pub rpm_limit: Option<u64>,
    pub rpm_used: u64,
    pub rpm_reset_secs: u64,
    pub tpm_limit: Option<u64>,
    pub tpm_used: u64,
    pub tpm_reset_secs: u64,
    pub concurrency_limit: Option<u32>,
    pub in_flight: u32,
}

impl RateLimitStatus {
    pub fn rpm_remaining(&self) -> Option<u64> {
        self.rpm_limit.map(|lim| lim.saturating_sub(self.rpm_used))
    }
    pub fn tpm_remaining(&self) -> Option<u64> {
        self.tpm_limit.map(|lim| lim.saturating_sub(self.tpm_used))
    }
}

/// One reserved bucket, as the post-stream token accounting needs it: the
/// bucket key and the window type its limits were reserved under, which
/// selects the counters the streamed tokens land in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BucketKey {
    pub key: String,
    pub window_type: RateLimitWindowType,
    /// Carried over from the reservation (see
    /// [`Reservation::excluding_estimated`]).
    pub exclude_estimated: bool,
}

/// The token cost a finished call charges to TPM/TPD, and whether the
/// gateway estimated it because the upstream reported no usage. Every
/// commit site states both, so the environment's choice to keep estimated
/// usage out of token limits is applied here, in one place, for every
/// endpoint and both stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenCharge {
    pub tokens: u64,
    pub estimated: bool,
}

impl TokenCharge {
    /// Nothing to charge: the call produced no billable tokens.
    pub const NONE: Self = Self {
        tokens: 0,
        estimated: false,
    };

    pub fn new(tokens: u64, estimated: bool) -> Self {
        Self { tokens, estimated }
    }

    /// A cost the upstream reported itself.
    pub fn reported(tokens: u64) -> Self {
        Self::new(tokens, false)
    }

    /// What a layer that does or does not exclude estimated usage counts.
    fn counted(self, exclude_estimated: bool) -> u64 {
        if exclude_estimated && self.estimated {
            0
        } else {
            self.tokens
        }
    }
}

/// Two-phase limiter over a shared or local [`RateStore`].
pub struct Limiter {
    store: Arc<dyn RateStore>,
    /// Process-unique reservation id prefix (`<uuid>:`), so concurrency
    /// members are globally distinct across replicas in the shared store.
    member_prefix: String,
    seq: AtomicU64,
}

impl Limiter {
    /// Default per-process limiter (in-memory `LocalStore`).
    pub fn new() -> Self {
        Self::with_store(Arc::new(LocalStore::new()))
    }

    /// Build over a specific store — the server bootstrap passes a
    /// `RedisStore` when a shared backend is configured.
    pub fn with_store(store: Arc<dyn RateStore>) -> Self {
        Self {
            store,
            member_prefix: format!("{}:", uuid::Uuid::new_v4().simple()),
            seq: AtomicU64::new(0),
        }
    }

    /// Test helper: a local store driven by an injectable clock.
    pub fn local_with_clock<C: Clock>(clock: C) -> Self {
        Self::with_store(Arc::new(LocalStore::with_clock(clock)))
    }

    /// Rate-limit keys counted in this process (the in-memory backend);
    /// `0` when a shared store holds the counters.
    pub fn local_key_count(&self) -> u64 {
        self.store.local_key_count().unwrap_or(0)
    }

    fn next_member(&self) -> String {
        let n = self.seq.fetch_add(1, Ordering::Relaxed);
        format!("{}{n}", self.member_prefix)
    }

    /// Pre-commit phase. Returns a [`Reservation`] that must be finalised
    /// via [`Reservation::commit_tokens`] or dropped to release the
    /// concurrency slot automatically.
    pub async fn pre_commit(
        &self,
        key: &str,
        limits: &RateLimit,
    ) -> Result<Reservation, RateLimitError> {
        let member = self.next_member();
        let mut pending = PendingAcquire {
            store: limits.concurrency.is_some().then_some(&*self.store),
            key,
            member: &member,
        };
        let acquired = self.store.acquire(key, limits, &member).await;
        pending.store = None;
        drop(pending);
        let stamp = acquired?;
        let has_concurrency_slot = limits.concurrency.is_some();
        // Keep this state from acquire onward. A slow upstream-header phase
        // can discover a missing Redis member before the response is known
        // to be SSE; `into_stream_hold` forwards the stored value later.
        let (lease_loss, _) = tokio::sync::watch::channel(false);
        let refresh_task = spawn_lease_refresh(
            Arc::clone(&self.store),
            key.to_string(),
            member.clone(),
            has_concurrency_slot,
            Some(lease_loss.clone()),
        );
        Ok(Reservation {
            store: Arc::clone(&self.store),
            key: key.to_string(),
            window_type: limits.window_type,
            limits: limits.clone(),
            stamp,
            member,
            has_concurrency_slot,
            refresh_task,
            lease_loss,
            exclude_estimated: false,
            layer: "",
            policy: None,
            committed: false,
        })
    }

    /// Add `tokens` to the post-deduct TPM/TPD counters for `key` without
    /// going through a [`Reservation`]. Used by the streaming chat path:
    /// at pre_commit time the upstream token cost isn't known, so the
    /// concurrency slot is held by a [`StreamConcurrencyGuard`] and the
    /// tokens are accounted here when the terminal SSE usage frame lands
    /// (issue #108). No-op on zero tokens.
    pub fn add_tokens_post_stream(&self, bucket: &BucketKey, charge: TokenCharge) {
        let tokens = charge.counted(bucket.exclude_estimated);
        if tokens == 0 {
            return;
        }
        self.store
            .add_tokens(&bucket.key, tokens, bucket.window_type);
    }

    /// Snapshot of the current rate-limit state for a key, used to inject
    /// `x-ratelimit-*` response headers. Returns `None` when there is
    /// nothing meaningful to report. Read-only — affects no counters.
    pub async fn peek(&self, key: &str, limits: &RateLimit) -> Option<RateLimitStatus> {
        self.store.peek(key, limits).await
    }
}

/// Gives back the concurrency slot of an acquire whose answer nobody waited
/// for: the caller went away while a shared store was still replying, so the
/// slot may have been taken with no [`Reservation`] to release it.
struct PendingAcquire<'a> {
    /// `None` once the acquire has answered.
    store: Option<&'a dyn RateStore>,
    key: &'a str,
    member: &'a str,
}

impl Drop for PendingAcquire<'_> {
    fn drop(&mut self) {
        if let Some(store) = self.store {
            store.release_unanswered(self.key, self.member);
        }
    }
}

/// Keep a distributed concurrency member alive from acquisition until the
/// request either commits, drops, or transfers the member to a stream hold.
///
/// A request can spend longer than the Redis concurrency TTL waiting for
/// upstream response headers. Starting at acquire, rather than only after
/// the SSE handoff, keeps that still-live request from being pruned first.
/// Local stores opt out, and callers outside a Tokio runtime retain the
/// backend's normal stale-lease recovery behavior.
fn spawn_lease_refresh(
    store: Arc<dyn RateStore>,
    key: String,
    member: String,
    has_concurrency_slot: bool,
    lease_loss: Option<tokio::sync::watch::Sender<bool>>,
) -> Option<tokio::task::JoinHandle<()>> {
    if !has_concurrency_slot {
        return None;
    }
    let interval = store.stream_lease_refresh_interval()?;
    tokio::runtime::Handle::try_current().ok().map(|handle| {
        handle.spawn(async move {
            loop {
                tokio::time::sleep(interval).await;
                if matches!(
                    store.refresh_stream_lease_outcome(&key, &member).await,
                    StreamLeaseRefresh::Missing
                ) {
                    if let Some(lease_loss) = &lease_loss {
                        // The response body may not have been polled yet, so
                        // no receiver may be subscribed at the exact moment
                        // Redis proves the member disappeared. Preserve this
                        // one-way state for the later body handoff instead of
                        // dropping a `watch::send` notification with zero
                        // receivers.
                        lease_loss.send_replace(true);
                    }
                    return;
                }
            }
        })
    })
}

/// Relay each reservation's durable lease-loss state into the one receiver a
/// streamed response selects on. A multi-layer reservation must stop when any
/// of its shared concurrency members disappears.
fn spawn_lease_loss_forwarder(
    mut source: tokio::sync::watch::Receiver<bool>,
    target: tokio::sync::watch::Sender<bool>,
) -> Option<tokio::task::JoinHandle<()>> {
    tokio::runtime::Handle::try_current().ok().map(|handle| {
        handle.spawn(async move {
            loop {
                if *source.borrow_and_update() {
                    target.send_replace(true);
                    return;
                }
                if source.changed().await.is_err() {
                    return;
                }
            }
        })
    })
}

impl Default for Limiter {
    fn default() -> Self {
        Self::new()
    }
}

/// Reservation guard. Dropping without a `commit_tokens` call is still
/// safe — the concurrency slot is released, just no tokens are counted.
pub struct Reservation {
    store: Arc<dyn RateStore>,
    key: String,
    window_type: RateLimitWindowType,
    /// The limits the acquire counted, so a refund knows which request
    /// windows it incremented.
    limits: RateLimit,
    stamp: AcquireStamp,
    member: String,
    has_concurrency_slot: bool,
    /// Starts at successful acquire, rather than at the later SSE handoff:
    /// a slow header phase is still an active request that owns this slot.
    refresh_task: Option<tokio::task::JoinHandle<()>>,
    /// Durable across the response-header / streaming-body handoff. A
    /// `watch::send` would drop a pre-body notification with no subscriber,
    /// while `send_replace` keeps the terminal state for the later hold.
    lease_loss: tokio::sync::watch::Sender<bool>,
    /// Whether an estimated [`TokenCharge`] counts as zero here.
    exclude_estimated: bool,
    /// Which limit this is, for a refusal reported after the reservation.
    layer: &'static str,
    policy: Option<Arc<ResourceEntry<RateLimitPolicy>>>,
    committed: bool,
}

impl std::fmt::Debug for Reservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reservation")
            .field("key", &self.key)
            .field("committed", &self.committed)
            .finish()
    }
}

impl Reservation {
    fn stop_refresh(&mut self) {
        if let Some(task) = self.refresh_task.take() {
            task.abort();
        }
    }

    /// Count an estimated [`TokenCharge`] as zero tokens at commit, as the
    /// environment's `usage_accounting` asks. The request windows and the
    /// concurrency slot are unaffected.
    pub fn excluding_estimated(mut self, exclude: bool) -> Self {
        self.exclude_estimated = exclude;
        self
    }

    /// Name the limit this reservation counts against, for a later
    /// [`MultiReservation::check_tokens`] refusal.
    pub fn for_limit(
        mut self,
        layer: &'static str,
        policy: Option<Arc<ResourceEntry<RateLimitPolicy>>>,
    ) -> Self {
        self.layer = layer;
        self.policy = policy;
        self
    }

    pub fn layer(&self) -> &'static str {
        self.layer
    }

    pub fn policy(&self) -> Option<&ResourceEntry<RateLimitPolicy>> {
        self.policy.as_deref()
    }

    fn limits_tokens(&self) -> bool {
        self.limits.tpm.is_some() || self.limits.tpd.is_some()
    }

    /// Post-deduct phase. Records the actual token cost against TPM/TPD
    /// and releases the concurrency slot.
    pub async fn commit_tokens(mut self, charge: TokenCharge) {
        self.stop_refresh();
        let tokens = charge.counted(self.exclude_estimated);
        if tokens == 0 && !self.has_concurrency_slot {
            // A shared store has nothing to write, so the caller does not
            // wait for it. The drop settles what this process counted.
            return;
        }
        self.store
            .commit(&self.key, tokens, &self.member, self.window_type)
            .await;
        self.committed = true;
    }

    /// Give back everything this reservation counted: its request-window
    /// increments (in the window they landed in, a no-op once that has
    /// rolled) and its concurrency slot. Pre-commit charges no tokens, so
    /// there are none to return. For a request the gateway itself refused
    /// before any upstream saw it; a dispatched request is never refunded.
    pub async fn refund(mut self) {
        self.stop_refresh();
        self.store
            .refund(&self.key, &self.limits, &self.member, self.stamp)
            .await;
        self.committed = true;
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.stop_refresh();
        if self.committed {
            return;
        }
        self.store
            .release_reservation(&self.key, &self.member, self.has_concurrency_slot);
    }
}

/// Wraps multiple [`Reservation`]s across rate-limit layers (api_key,
/// model, team, member). Commits all with the same token count; dropping
/// releases all concurrency slots.
#[derive(Default)]
pub struct MultiReservation {
    reservations: Vec<Reservation>,
}

impl MultiReservation {
    pub fn new(reservations: Vec<Reservation>) -> Self {
        Self { reservations }
    }

    /// Add one more layer.
    pub fn push(&mut self, reservation: Reservation) {
        self.reservations.push(reservation);
    }

    /// [`Reservation::refund`] every layer.
    pub async fn refund(self) {
        for r in self.reservations {
            r.refund().await;
        }
    }

    /// Commit the actual token cost to every layer.
    pub async fn commit_tokens(self, charge: TokenCharge) {
        for r in self.reservations {
            r.commit_tokens(charge).await;
        }
    }

    /// Whether any layer carries a token limit.
    pub fn limits_tokens(&self) -> bool {
        self.reservations.iter().any(Reservation::limits_tokens)
    }

    /// Charge tokens to every layer while keeping the reservation, for a
    /// call that reports usage more than once. The final
    /// [`Self::commit_tokens`] then takes only what was not charged here.
    pub fn add_tokens(&self, charge: TokenCharge) {
        for r in &self.reservations {
            let tokens = charge.counted(r.exclude_estimated);
            if tokens > 0 {
                r.store.add_tokens(&r.key, tokens, r.window_type);
            }
        }
    }

    /// The first layer whose token window has reached its cap, if any.
    /// Counts nothing.
    pub async fn check_tokens(&self) -> Result<(), (RateLimitError, &Reservation)> {
        for r in self.reservations.iter().filter(|r| r.limits_tokens()) {
            r.store
                .check_tokens(&r.key, &r.limits)
                .await
                .map_err(|e| (e, r))?;
        }
        Ok(())
    }

    /// Return owned keys for post-stream token accounting.
    pub fn keys(&self) -> Vec<BucketKey> {
        self.reservations
            .iter()
            .map(|r| BucketKey {
                key: r.key.clone(),
                window_type: r.window_type,
                exclude_estimated: r.exclude_estimated,
            })
            .collect()
    }

    /// Absorb another reservation's layers into this one, so a single
    /// `commit_tokens` / `into_stream_hold` finalises both. Used by the
    /// routing dispatch to fold the winning target's model-layer
    /// reservation into the request-level reservation once the winner
    /// is known.
    pub fn merge(&mut self, other: MultiReservation) {
        self.reservations.extend(other.reservations);
    }

    /// Convert into an owned [`StreamConcurrencyGuard`] for the streaming
    /// path. The per-layer concurrency slots stay held — they are NOT
    /// released here — and are released only when the returned guard drops,
    /// i.e. at stream completion or cancellation. Shared stores renew their
    /// live leases while the guard exists. Token accounting still happens via
    /// [`Limiter::add_tokens_post_stream`].
    ///
    /// A borrow-based reservation couldn't outlive the request handler, so
    /// the pre-fix streaming path dropped it at handler return; that
    /// released the slot before the stream finished, letting a key capped
    /// at N run many more than N simultaneous streams (#450).
    #[must_use = "dropping the returned guard immediately releases the concurrency \
                  slot, recreating the early-release bug this fixes"]
    pub fn into_stream_hold(mut self) -> StreamConcurrencyGuard {
        let mut refresh_tasks = Vec::new();
        let mut lease_loss_tasks = Vec::new();
        let (lease_loss, _) = tokio::sync::watch::channel(false);
        let holds = self
            .reservations
            .iter_mut()
            .map(|r| {
                // Defuse each reservation's Drop so it doesn't release the
                // slot now; the returned guard owns release from here on.
                r.committed = true;
                let store = Arc::clone(&r.store);
                // Keep the acquisition-time worker: it may already have
                // observed a missing lease while upstream response headers
                // were pending. A per-layer watcher forwards that durable
                // state into the one response-body receiver below.
                if let Some(task) = r.refresh_task.take().or_else(|| {
                    spawn_lease_refresh(
                        Arc::clone(&store),
                        r.key.clone(),
                        r.member.clone(),
                        r.has_concurrency_slot,
                        Some(r.lease_loss.clone()),
                    )
                }) {
                    refresh_tasks.push(task);
                }
                let mut source = r.lease_loss.subscribe();
                if *source.borrow_and_update() {
                    lease_loss.send_replace(true);
                } else if let Some(task) = spawn_lease_loss_forwarder(source, lease_loss.clone()) {
                    lease_loss_tasks.push(task);
                }
                (
                    store,
                    r.key.clone(),
                    r.member.clone(),
                    r.has_concurrency_slot,
                )
            })
            .collect();
        StreamConcurrencyGuard {
            holds,
            refresh_tasks,
            lease_loss_tasks,
            lease_loss,
            released: false,
        }
    }
}

impl std::fmt::Debug for MultiReservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiReservation")
            .field("layers", &self.reservations.len())
            .finish()
    }
}

/// Owned concurrency hold for the streaming path. Releases the
/// concurrency slot(s) on drop — i.e. when the stream completes or is
/// cancelled — instead of at handler return. See
/// [`MultiReservation::into_stream_hold`].
pub struct StreamConcurrencyGuard {
    /// `(store, key, member, has_concurrency_slot)` per held layer.
    holds: Vec<(Arc<dyn RateStore>, String, String, bool)>,
    /// Renews the lease used by shared stores while this guard owns a live
    /// stream. These tasks began at reservation acquisition and are stopped
    /// before terminal release to prevent a late renewal from racing teardown.
    refresh_tasks: Vec<tokio::task::JoinHandle<()>>,
    /// Bridges each held layer's pre-handoff watch into `lease_loss`.
    lease_loss_tasks: Vec<tokio::task::JoinHandle<()>>,
    /// One-way notification that a Redis refresh found one of this stream's
    /// members missing. Passthrough SSE response bodies use it to stop before
    /// another replica can reuse the now-free shared concurrency slot.
    lease_loss: tokio::sync::watch::Sender<bool>,
    released: bool,
}

impl StreamConcurrencyGuard {
    /// Subscribe from a passthrough SSE response body before moving this hold
    /// into it. Local stores keep the channel at `false`, so the receiver
    /// remains pending without changing their historical behavior.
    pub fn lease_loss_receiver(&self) -> tokio::sync::watch::Receiver<bool> {
        self.lease_loss.subscribe()
    }

    fn release_now(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        for task in self.refresh_tasks.drain(..) {
            task.abort();
        }
        for task in self.lease_loss_tasks.drain(..) {
            task.abort();
        }
        for (store, key, member, has_concurrency_slot) in &self.holds {
            store.release_reservation(key, member, *has_concurrency_slot);
        }
    }
}

impl std::fmt::Debug for StreamConcurrencyGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamConcurrencyGuard")
            .field("layers", &self.holds.len())
            .field("refreshing", &!self.refresh_tasks.is_empty())
            .field("lease_loss_watchers", &self.lease_loss_tasks.len())
            .field("released", &self.released)
            .finish()
    }
}

impl Drop for StreamConcurrencyGuard {
    fn drop(&mut self) {
        self.release_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::TestClock;
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    struct LeaseRefreshStore {
        inner: LocalStore<TestClock>,
        refreshes: AtomicU64,
        commits: AtomicU64,
        outcome: StreamLeaseRefresh,
    }

    impl LeaseRefreshStore {
        fn new(outcome: StreamLeaseRefresh) -> Self {
            Self {
                inner: LocalStore::with_clock(TestClock::new(100)),
                refreshes: AtomicU64::new(0),
                commits: AtomicU64::new(0),
                outcome,
            }
        }
    }

    #[async_trait]
    impl RateStore for LeaseRefreshStore {
        async fn acquire(
            &self,
            key: &str,
            limits: &RateLimit,
            member: &str,
        ) -> Result<AcquireStamp, RateLimitError> {
            self.inner.acquire(key, limits, member).await
        }

        async fn refund(&self, key: &str, limits: &RateLimit, member: &str, stamp: AcquireStamp) {
            self.inner.refund(key, limits, member, stamp).await;
        }

        async fn commit(
            &self,
            key: &str,
            tokens: u64,
            member: &str,
            window_type: RateLimitWindowType,
        ) {
            self.commits.fetch_add(1, Ordering::Relaxed);
            self.inner.commit(key, tokens, member, window_type).await;
        }

        fn release(&self, key: &str, member: &str) {
            self.inner.release(key, member);
        }

        fn add_tokens(&self, key: &str, tokens: u64, window_type: RateLimitWindowType) {
            self.inner.add_tokens(key, tokens, window_type);
        }

        fn stream_lease_refresh_interval(&self) -> Option<Duration> {
            Some(Duration::from_millis(5))
        }

        async fn refresh_stream_lease_outcome(
            &self,
            _key: &str,
            _member: &str,
        ) -> StreamLeaseRefresh {
            self.refreshes.fetch_add(1, Ordering::Relaxed);
            self.outcome
        }

        async fn peek(&self, key: &str, limits: &RateLimit) -> Option<RateLimitStatus> {
            self.inner.peek(key, limits).await
        }
    }

    fn limits(rpm: Option<u64>, tpm: Option<u64>, concurrency: Option<u32>) -> RateLimit {
        RateLimit {
            rps: None,
            rpm,
            rph: None,
            rpd: None,
            tpm,
            tpd: None,
            concurrency,
            window_type: RateLimitWindowType::Fixed,
        }
    }

    fn fixed_bucket(key: &str) -> BucketKey {
        BucketKey {
            key: key.to_string(),
            window_type: RateLimitWindowType::Fixed,
            exclude_estimated: false,
        }
    }

    fn key_names(keys: &[BucketKey]) -> Vec<&str> {
        keys.iter().map(|b| b.key.as_str()).collect()
    }

    /// Helper for the rps/rph/compensator tests added by #426.
    fn limits_full(
        rps: Option<u64>,
        rpm: Option<u64>,
        rph: Option<u64>,
        rpd: Option<u64>,
    ) -> RateLimit {
        RateLimit {
            rps,
            rpm,
            rph,
            rpd,
            tpm: None,
            tpd: None,
            concurrency: None,
            window_type: RateLimitWindowType::Fixed,
        }
    }

    #[tokio::test]
    async fn a_commit_asks_the_store_only_for_tokens_or_a_slot() {
        for (limits, tokens, commits) in [
            (limits(Some(9), Some(9), None), 0, 0),
            (limits(Some(9), Some(9), None), 5, 1),
            (limits(Some(9), Some(9), Some(1)), 0, 1),
        ] {
            let store = Arc::new(LeaseRefreshStore::new(StreamLeaseRefresh::Renewed));
            let limiter = Limiter::with_store(store.clone());
            let reservation = limiter.pre_commit("k", &limits).await.unwrap();
            reservation
                .commit_tokens(TokenCharge::reported(tokens))
                .await;
            assert_eq!(store.commits.load(Ordering::Relaxed), commits);
            let status = limiter.peek("k", &limits).await.unwrap();
            // The request still counts, and nothing is in flight any more.
            let is = (status.rpm_used, status.tpm_used, status.in_flight);
            assert_eq!(is, (1, tokens, 0));
        }
    }

    #[tokio::test]
    async fn rpm_caps_request_count_in_window() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(Some(2), None, None);

        let _r1 = limiter.pre_commit("k1", &l).await.unwrap();
        let _r2 = limiter.pre_commit("k1", &l).await.unwrap();
        let err = limiter.pre_commit("k1", &l).await.unwrap_err();
        match err {
            RateLimitError::Requests { detail, .. } => {
                assert!(detail.reset_secs > 0);
                // The refusal names the exact window that fired, not
                // just "some request limit" — the 429's headers report
                // this dimension.
                assert_eq!(detail.dimension, "rpm");
                assert_eq!(detail.limit, 2);
                assert_eq!(detail.remaining, 0);
            }
            other => panic!("expected Requests, got {other:?}"),
        }
    }

    /// The 429's `x-ratelimit-*` headers name ONE dimension, so which
    /// one a multi-dimension key reports has to be pinned: it is the
    /// dimension that actually refused, which is the first one the
    /// acquire order reaches. rps is tighter than rpm here, so a burst
    /// must be attributed to rps even though rpm is also configured.
    #[tokio::test]
    async fn refusal_names_the_dimension_that_actually_fired() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits_full(Some(1), Some(100), None, None);

        let _r1 = limiter.pre_commit("k", &l).await.unwrap();
        let detail = limiter.pre_commit("k", &l).await.unwrap_err().detail();
        assert_eq!(detail.dimension, "rps");
        assert_eq!(detail.limit, 1);
        assert_eq!(detail.remaining, 0);

        // Move past the second but stay inside the minute, and exhaust
        // rpm instead: the same key now reports the other dimension.
        let l = limits_full(Some(100), Some(1), None, None);
        clock.advance(1);
        let _r2 = limiter.pre_commit("k2", &l).await.unwrap();
        let detail = limiter.pre_commit("k2", &l).await.unwrap_err().detail();
        assert_eq!(detail.dimension, "rpm");
        assert_eq!(detail.limit, 1);
    }

    /// A token refusal reports the token window and its cap, not the
    /// request one — the two carry different units, which is why the
    /// wire names the dimension alongside the number.
    #[tokio::test]
    async fn token_refusal_reports_the_token_window() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(Some(100), Some(50), None);

        // Overrun tpm: checked-but-not-incremented means the refusal
        // lands on the NEXT request after the commit.
        let r = limiter.pre_commit("k", &l).await.unwrap();
        r.commit_tokens(TokenCharge::reported(1_000)).await;

        let detail = limiter.pre_commit("k", &l).await.unwrap_err().detail();
        assert_eq!(detail.dimension, "tpm");
        assert_eq!(detail.limit, 50);
        // The counter overran the cap; remaining floors at zero.
        assert_eq!(detail.remaining, 0);
    }

    /// `x-ratelimit-reset` is delta-seconds to the window boundary, and
    /// it must never reach zero — a client that reads `0` and retries
    /// immediately is exactly the retry storm the header exists to
    /// prevent. Walks the whole minute rather than sampling one point.
    #[tokio::test]
    async fn reset_counts_down_to_the_window_boundary_and_never_hits_zero() {
        // Window [60, 120): the counter is exhausted at t=60 and every
        // later second inside it must report the remaining distance.
        let clock = TestClock::new(60);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(Some(1), None, None);
        let _r = limiter.pre_commit("k", &l).await.unwrap();

        for offset in 0..60u64 {
            let detail = limiter.pre_commit("k", &l).await.unwrap_err().detail();
            assert_eq!(
                detail.reset_secs,
                60 - offset,
                "at t=60+{offset} the minute window has {} s left",
                60 - offset
            );
            assert!(detail.reset_secs >= 1, "reset must never be zero");
            clock.advance(1);
        }

        // t=120 rolls the window: the request is admitted again, which
        // is what the last reported reset (1 s) promised.
        assert!(limiter.pre_commit("k", &l).await.is_ok());
    }

    /// A concurrency refusal has no window to count down, so it reports
    /// the fixed hint plus the gauge's own state.
    #[tokio::test]
    async fn concurrency_refusal_reports_the_gauge_and_the_fixed_hint() {
        let clock = TestClock::new(0);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(None, None, Some(2));

        let _r1 = limiter.pre_commit("k", &l).await.unwrap();
        let _r2 = limiter.pre_commit("k", &l).await.unwrap();
        let detail = limiter.pre_commit("k", &l).await.unwrap_err().detail();

        assert_eq!(detail.dimension, "concurrency");
        assert_eq!(detail.limit, 2);
        assert_eq!(detail.remaining, 0);
        assert_eq!(detail.reset_secs, 60);
    }

    #[tokio::test]
    async fn rpm_resets_after_window_rollover() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(Some(1), None, None);

        let _r1 = limiter.pre_commit("k1", &l).await.unwrap();
        assert!(limiter.pre_commit("k1", &l).await.is_err());

        // Jump past the minute boundary.
        clock.advance(61);
        let _r2 = limiter.pre_commit("k1", &l).await.unwrap();
    }

    #[tokio::test]
    async fn concurrency_limit_blocks_new_reservations() {
        let clock = TestClock::new(0);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(None, None, Some(2));

        let r1 = limiter.pre_commit("k1", &l).await.unwrap();
        let r2 = limiter.pre_commit("k1", &l).await.unwrap();
        assert!(matches!(
            limiter.pre_commit("k1", &l).await.unwrap_err(),
            RateLimitError::Concurrency { .. },
        ));

        // Drop r1 — concurrency should free up.
        drop(r1);
        let _r3 = limiter.pre_commit("k1", &l).await.unwrap();
        drop(r2);
    }

    #[tokio::test]
    async fn token_commit_updates_post_deduct_counters() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(Some(10), Some(1_000), None);

        let r1 = limiter.pre_commit("k1", &l).await.unwrap();
        r1.commit_tokens(TokenCharge::reported(600)).await;

        // TPM now at 600. Next pre_commit with a strict TPM should still
        // succeed because 600 <= 1000.
        let _r2 = limiter.pre_commit("k1", &l).await.unwrap();
    }

    #[tokio::test]
    async fn tpm_blocks_next_request_once_previous_exhausted_the_window() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(Some(10), Some(1_000), None);

        let r1 = limiter.pre_commit("k1", &l).await.unwrap();
        r1.commit_tokens(TokenCharge::reported(1_500)).await; // overshoot — allowed for a request already admitted

        // Next pre_commit sees tpm > 1000 and refuses.
        let err = limiter.pre_commit("k1", &l).await.unwrap_err();
        assert!(matches!(err, RateLimitError::Tokens { .. }));

        clock.advance(61); // roll the window
        let _r2 = limiter.pre_commit("k1", &l).await.unwrap();
    }

    /// #950: the boundary case the overshoot test above does not reach.
    /// Committed usage landing EXACTLY on the cap means the budget is
    /// gone; admitting there let the next request spend a further whole
    /// response on top of the overshoot post-paid accounting already
    /// implies.
    #[tokio::test]
    async fn tpm_blocks_the_next_request_at_exactly_the_limit() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(Some(10), Some(1_000), None);

        let r1 = limiter.pre_commit("k1", &l).await.unwrap();
        r1.commit_tokens(TokenCharge::reported(1_000)).await; // the whole minute's budget, exactly

        let err = limiter.pre_commit("k1", &l).await.unwrap_err();
        match err {
            RateLimitError::Tokens { detail, .. } => {
                assert_eq!(detail.dimension, "tpm");
                assert_eq!(detail.limit, 1_000);
                assert_eq!(detail.remaining, 0);
            }
            other => panic!("expected Tokens, got {other:?}"),
        }

        // One token short of the cap still admits — the check is the
        // budget being spent, not merely being close.
        let r2 = limiter.pre_commit("k2", &l).await.unwrap();
        r2.commit_tokens(TokenCharge::reported(999)).await;
        let _r3 = limiter.pre_commit("k2", &l).await.unwrap();
    }

    #[tokio::test]
    async fn reservations_for_different_keys_do_not_collide() {
        let clock = TestClock::new(0);
        let limiter = Limiter::local_with_clock(clock);
        let l = limits(Some(1), None, None);

        let _r_a = limiter.pre_commit("alpha", &l).await.unwrap();
        let _r_b = limiter.pre_commit("beta", &l).await.unwrap();
    }

    #[tokio::test]
    async fn drop_without_commit_still_releases_concurrency_permit() {
        let clock = TestClock::new(0);
        let limiter = Limiter::local_with_clock(clock);
        let l = limits(None, None, Some(1));

        {
            let _r = limiter.pre_commit("k1", &l).await.unwrap();
        } // dropped
        let _r2 = limiter.pre_commit("k1", &l).await.unwrap();
    }

    #[tokio::test]
    async fn peek_returns_none_for_unknown_key() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock);
        assert!(limiter
            .peek("unknown", &RateLimit::default())
            .await
            .is_none());
    }

    #[tokio::test]
    async fn peek_reports_current_window_counts() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(Some(60), Some(100_000), Some(10));

        let r = limiter.pre_commit("k1", &l).await.unwrap();
        r.commit_tokens(TokenCharge::reported(500)).await;

        let status = limiter.peek("k1", &l).await.unwrap();
        assert_eq!(status.rpm_limit, Some(60));
        assert_eq!(status.rpm_used, 1);
        assert_eq!(status.rpm_remaining(), Some(59));
        assert_eq!(status.tpm_limit, Some(100_000));
        assert_eq!(status.tpm_used, 500);
        assert_eq!(status.tpm_remaining(), Some(99_500));
        assert_eq!(status.in_flight, 0); // committed → released
    }

    #[tokio::test]
    async fn peek_reflects_in_flight_count_during_dispatch() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock);
        let l = limits(None, None, Some(5));

        let _r1 = limiter.pre_commit("k1", &l).await.unwrap();
        let _r2 = limiter.pre_commit("k1", &l).await.unwrap();
        let status = limiter.peek("k1", &l).await.unwrap();
        assert_eq!(status.in_flight, 2);
        assert_eq!(status.concurrency_limit, Some(5));
    }

    #[tokio::test]
    async fn no_limits_means_no_rejections() {
        let clock = TestClock::new(0);
        let limiter = Limiter::local_with_clock(clock);
        let l = RateLimit::default();

        for _ in 0..100 {
            let r = limiter.pre_commit("k1", &l).await.unwrap();
            r.commit_tokens(TokenCharge::reported(1_000)).await;
        }
    }

    // ---- regression coverage for issue #109 -------------------------
    // The previous compensation path overwrote `s.rpm` with a fresh
    // counter, wiping concurrent siblings' increments. The fix replaces
    // the reset with a precise -1 decrement; these tests pin both the
    // "siblings are preserved" and "fresh window is not granted"
    // properties at the level the exploit happens.

    #[tokio::test]
    async fn rpd_rejection_does_not_grant_fresh_rpm_window() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = RateLimit {
            rps: None,
            rpm: Some(10),
            rph: None,
            rpd: Some(20),
            tpm: None,
            tpd: None,
            concurrency: None,
            window_type: RateLimitWindowType::Fixed,
        };
        // Soak up 19 RPM = 19 RPD across two minutes so RPD is at 19.
        for i in 0..19 {
            if i == 10 {
                clock.advance(61); // roll RPM, keep RPD
            }
            let _r = limiter.pre_commit("k1", &l).await.unwrap();
        }
        // RPM in current minute = 9 (after rollover), RPD = 19. One more
        // goes through (RPM 10/10, RPD 20/20).
        let _r = limiter.pre_commit("k1", &l).await.unwrap();
        // The 21st request must fail — RPD is full.
        let err = limiter.pre_commit("k1", &l).await.unwrap_err();
        assert!(
            matches!(err, RateLimitError::Requests { .. }),
            "expected RPD rejection, got {err:?}"
        );
        // The next request must STILL fail RPM — proving RPM wasn't wiped.
        let err2 = limiter.pre_commit("k1", &l).await.unwrap_err();
        assert!(
            matches!(err2, RateLimitError::Requests { .. }),
            "RPM should still be capped after RPD rejection; got {err2:?}"
        );
        let status = limiter.peek("k1", &l).await.unwrap();
        assert_eq!(status.rpm_used, 10, "RPM should not have been reset");
    }

    #[tokio::test]
    async fn rpd_rejection_preserves_concurrent_rpm_increments() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = RateLimit {
            rps: None,
            rpm: Some(100), // very high — RPM never trips here
            rph: None,
            rpd: Some(5),
            tpm: None,
            tpd: None,
            concurrency: None,
            window_type: RateLimitWindowType::Fixed,
        };
        for _ in 0..5 {
            let _r = limiter.pre_commit("k1", &l).await.unwrap();
        }
        // RPM=5, RPD=5/5. Sixth request fails RPD.
        let err = limiter.pre_commit("k1", &l).await.unwrap_err();
        assert!(matches!(err, RateLimitError::Requests { .. }));
        let status = limiter.peek("k1", &l).await.unwrap();
        assert_eq!(
            status.rpm_used, 5,
            "rpd rejection wiped concurrent rpm increments"
        );
    }

    // ---- regression coverage for issue #108 -------------------------

    #[tokio::test]
    async fn add_tokens_post_stream_increments_tpm() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock);
        let l = limits(Some(10), Some(1_000), None);

        {
            let _r = limiter.pre_commit("k1", &l).await.unwrap();
        }
        assert_eq!(
            limiter.peek("k1", &l).await.unwrap().tpm_used,
            0,
            "TPM should be 0 right after pre_commit + drop",
        );

        limiter.add_tokens_post_stream(&fixed_bucket("k1"), TokenCharge::reported(750));
        assert_eq!(
            limiter.peek("k1", &l).await.unwrap().tpm_used,
            750,
            "TPM should reflect the post-stream commit",
        );
    }

    #[tokio::test]
    async fn add_tokens_post_stream_zero_is_a_noop() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock);
        limiter.add_tokens_post_stream(&fixed_bucket("never-seen"), TokenCharge::reported(0));
        assert!(
            limiter
                .peek("never-seen", &RateLimit::default())
                .await
                .is_none(),
            "add_tokens_post_stream(0) should not lazily-create state",
        );
    }

    #[tokio::test]
    async fn streaming_path_tpm_cap_blocks_next_request_after_post_stream_commit() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock);
        let l = limits(Some(100), Some(1_000), None);

        {
            let _r = limiter.pre_commit("k1", &l).await.unwrap();
        }
        limiter.add_tokens_post_stream(&fixed_bucket("k1"), TokenCharge::reported(1_500));

        let err = limiter.pre_commit("k1", &l).await.unwrap_err();
        assert!(
            matches!(err, RateLimitError::Tokens { .. }),
            "TPM cap should block the next request after streaming over-shoot; got {err:?}",
        );
    }

    #[tokio::test]
    async fn an_excluding_layer_counts_estimated_tokens_as_zero_on_both_commit_paths() {
        let limiter = Limiter::local_with_clock(TestClock::new(100));
        let l = limits(Some(100), Some(1_000), None);

        let excluding = limiter
            .pre_commit("excl", &l)
            .await
            .unwrap()
            .excluding_estimated(true);
        let buckets = MultiReservation::new(vec![excluding]).keys();
        let excluding = limiter
            .pre_commit("excl", &l)
            .await
            .unwrap()
            .excluding_estimated(true);
        excluding.commit_tokens(TokenCharge::new(400, true)).await;
        limiter.add_tokens_post_stream(&buckets[0], TokenCharge::new(300, true));
        assert_eq!(limiter.peek("excl", &l).await.unwrap().tpm_used, 0);

        let excluding = limiter
            .pre_commit("excl", &l)
            .await
            .unwrap()
            .excluding_estimated(true);
        excluding.commit_tokens(TokenCharge::new(400, false)).await;
        limiter.add_tokens_post_stream(&buckets[0], TokenCharge::new(300, false));
        assert_eq!(limiter.peek("excl", &l).await.unwrap().tpm_used, 700);

        let counting = limiter.pre_commit("count", &l).await.unwrap();
        let buckets = MultiReservation::new(vec![counting]).keys();
        let counting = limiter.pre_commit("count", &l).await.unwrap();
        counting.commit_tokens(TokenCharge::new(400, true)).await;
        limiter.add_tokens_post_stream(&buckets[0], TokenCharge::new(300, true));
        assert_eq!(limiter.peek("count", &l).await.unwrap().tpm_used, 700);
    }

    // --- MultiReservation tests ----------------------------------------

    #[tokio::test]
    async fn multi_reservation_commit_tokens_updates_all_layers() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(None, Some(1000), None);

        let r1 = limiter.pre_commit("api_key:k1", &l).await.unwrap();
        let r2 = limiter.pre_commit("model:gpt-4o", &l).await.unwrap();
        let multi = MultiReservation::new(vec![r1, r2]);

        multi.commit_tokens(TokenCharge::reported(500)).await;

        let s1 = limiter.peek("api_key:k1", &l).await.unwrap();
        let s2 = limiter.peek("model:gpt-4o", &l).await.unwrap();
        assert_eq!(s1.tpm_used, 500);
        assert_eq!(s2.tpm_used, 500);
    }

    #[tokio::test]
    async fn multi_reservation_drop_releases_all_concurrency() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(None, None, Some(1));

        let r1 = limiter.pre_commit("k1", &l).await.unwrap();
        let r2 = limiter.pre_commit("k2", &l).await.unwrap();
        let multi = MultiReservation::new(vec![r1, r2]);

        assert!(limiter.pre_commit("k1", &l).await.is_err());
        assert!(limiter.pre_commit("k2", &l).await.is_err());

        drop(multi);

        assert!(limiter.pre_commit("k1", &l).await.is_ok());
        assert!(limiter.pre_commit("k2", &l).await.is_ok());
    }

    #[tokio::test]
    async fn stream_hold_keeps_concurrency_until_guard_drop() {
        // #450: a streaming request must keep its concurrency slot for the
        // stream's full lifetime, not release it at handler return.
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(None, None, Some(1));

        let r = limiter.pre_commit("k", &l).await.unwrap();
        let hold = MultiReservation::new(vec![r]).into_stream_hold();

        // Slot still held while the stream runs — a second concurrent
        // request is rejected.
        assert!(matches!(
            limiter.pre_commit("k", &l).await.unwrap_err(),
            RateLimitError::Concurrency { .. }
        ));

        // Stream completes/cancels → guard drops → slot released.
        drop(hold);
        assert!(limiter.pre_commit("k", &l).await.is_ok());
    }

    #[tokio::test(start_paused = true)]
    async fn unavailable_stream_lease_refresh_keeps_the_stream_hold_open() {
        let store = Arc::new(LeaseRefreshStore::new(StreamLeaseRefresh::Unavailable));
        let limiter = Limiter::with_store(store.clone());
        let limits = limits(None, None, Some(1));
        let hold = MultiReservation::new(vec![limiter.pre_commit("k", &limits).await.unwrap()])
            .into_stream_hold();
        let mut lost = hold.lease_loss_receiver();

        // Let the replacement stream worker register its first timer before
        // advancing paused time. Two unavailable results prove it keeps
        // retrying, rather than treating an outage as a confirmed loss.
        tokio::task::yield_now().await;
        for expected in 1..=2 {
            tokio::time::advance(Duration::from_millis(5)).await;
            tokio::task::yield_now().await;
            assert_eq!(store.refreshes.load(Ordering::Relaxed), expected);
        }
        assert!(
            !*lost.borrow_and_update(),
            "an unavailable backend is fail-open, not a definitive lost lease"
        );
        assert!(
            !lost
                .has_changed()
                .expect("the hold retains the watch sender"),
            "unavailable refreshes must not terminate a live stream"
        );

        drop(hold);
    }

    #[tokio::test(start_paused = true)]
    async fn missing_lease_before_stream_handoff_is_preserved() {
        let store = Arc::new(LeaseRefreshStore::new(StreamLeaseRefresh::Missing));
        let limiter = Limiter::with_store(store.clone());
        let limits = limits(None, None, Some(1));
        let reservation = limiter.pre_commit("k", &limits).await.unwrap();

        // The worker observes Missing before anyone knows the upstream is
        // streaming. The later handoff must see that stored state without
        // waiting for another refresh interval.
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(5)).await;
        tokio::task::yield_now().await;
        assert_eq!(store.refreshes.load(Ordering::Relaxed), 1);

        let hold = MultiReservation::new(vec![reservation]).into_stream_hold();
        let mut lost = hold.lease_loss_receiver();
        assert!(
            *lost.borrow_and_update(),
            "the response-body handoff must retain a pre-header Missing result"
        );
        drop(hold);
    }

    #[tokio::test]
    async fn multi_reservation_keys_returns_all_held_keys() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(Some(10), None, None);

        let r1 = limiter.pre_commit("api_key:k1", &l).await.unwrap();
        let r2 = limiter.pre_commit("model:m1", &l).await.unwrap();
        let r3 = limiter.pre_commit("team:t1", &l).await.unwrap();
        let multi = MultiReservation::new(vec![r1, r2, r3]);

        let keys = multi.keys();
        assert_eq!(key_names(&keys), vec!["api_key:k1", "model:m1", "team:t1"]);
    }

    #[tokio::test]
    async fn multi_reservation_merge_commits_and_releases_absorbed_layers() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(None, Some(1000), Some(1));

        let main = limiter.pre_commit("api_key:k1", &l).await.unwrap();
        let member = limiter.pre_commit("model:target", &l).await.unwrap();

        let mut multi = MultiReservation::new(vec![main]);
        multi.merge(MultiReservation::new(vec![member]));
        assert_eq!(key_names(&multi.keys()), vec!["api_key:k1", "model:target"]);

        // One commit finalises both layers: tokens land on each and the
        // absorbed layer's concurrency slot is released.
        multi.commit_tokens(TokenCharge::reported(300)).await;
        let s = limiter.peek("model:target", &l).await.unwrap();
        assert_eq!(s.tpm_used, 300);
        assert!(limiter.pre_commit("model:target", &l).await.is_ok());
    }

    #[tokio::test]
    async fn multi_reservation_partial_failure_releases_acquired_layers() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l_key = limits(None, None, Some(1));
        let l_team = limits(None, None, Some(1));
        let l_model = limits(Some(1), None, None);

        // Exhaust model RPM so the third layer will fail.
        let _exhaust = limiter.pre_commit("model:m1", &l_model).await.unwrap();

        let r_key = limiter.pre_commit("k1", &l_key).await.unwrap();
        let r_team = limiter.pre_commit("team:t1", &l_team).await.unwrap();
        let acquired = vec![r_key, r_team];

        assert!(limiter.pre_commit("k1", &l_key).await.is_err());
        assert!(limiter.pre_commit("team:t1", &l_team).await.is_err());

        // Model layer fails — drop the partially-built reservations.
        assert!(limiter.pre_commit("model:m1", &l_model).await.is_err());
        drop(MultiReservation::new(acquired));

        assert!(limiter.pre_commit("k1", &l_key).await.is_ok());
        assert!(limiter.pre_commit("team:t1", &l_team).await.is_ok());
    }

    // ───────────────────────── #426 rps / rph coverage ─────────────────────────

    #[tokio::test]
    async fn rps_caps_request_count_within_one_second() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits_full(Some(5), None, None, None);

        for i in 0..5 {
            limiter
                .pre_commit("k1", &l)
                .await
                .unwrap_or_else(|e| panic!("request {i}: {e:?}"));
        }
        let err = limiter.pre_commit("k1", &l).await.unwrap_err();
        assert!(
            matches!(err, RateLimitError::Requests { .. }),
            "expected rps rejection, got {err:?}"
        );
    }

    #[tokio::test]
    async fn rps_window_rolls_at_one_second_boundary() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits_full(Some(3), None, None, None);

        for _ in 0..3 {
            limiter.pre_commit("k1", &l).await.unwrap();
        }
        assert!(limiter.pre_commit("k1", &l).await.is_err());

        clock.advance(1);
        for _ in 0..3 {
            limiter.pre_commit("k1", &l).await.unwrap();
        }
        assert!(limiter.pre_commit("k1", &l).await.is_err());
    }

    #[tokio::test]
    async fn rph_caps_request_count_within_one_hour() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits_full(None, None, Some(10), None);

        for i in 0..10 {
            limiter
                .pre_commit("k1", &l)
                .await
                .unwrap_or_else(|e| panic!("request {i}: {e:?}"));
        }
        let err = limiter.pre_commit("k1", &l).await.unwrap_err();
        assert!(
            matches!(err, RateLimitError::Requests { .. }),
            "expected rph rejection, got {err:?}"
        );

        clock.advance(3601);
        limiter.pre_commit("k1", &l).await.unwrap();
    }

    #[tokio::test]
    async fn rpd_rejection_rolls_back_rps_and_rph_increments() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits_full(Some(1000), Some(1000), Some(1000), Some(2));

        limiter.pre_commit("k1", &l).await.unwrap();
        limiter.pre_commit("k1", &l).await.unwrap();
        let err = limiter.pre_commit("k1", &l).await.unwrap_err();
        assert!(matches!(err, RateLimitError::Requests { .. }));

        let status = limiter.peek("k1", &l).await.unwrap();
        assert_eq!(
            status.rpm_used, 2,
            "rpd rejection must roll back rpm by exactly 1, leaving the two earlier accepts"
        );
    }

    #[tokio::test]
    async fn rph_rejection_rolls_back_rps_and_rpm_increments() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits_full(Some(1000), Some(1000), Some(2), None);

        limiter.pre_commit("k1", &l).await.unwrap();
        limiter.pre_commit("k1", &l).await.unwrap();
        let err = limiter.pre_commit("k1", &l).await.unwrap_err();
        assert!(matches!(err, RateLimitError::Requests { .. }));
        let status = limiter.peek("k1", &l).await.unwrap();
        assert_eq!(
            status.rpm_used, 2,
            "rph rejection must roll back rpm by exactly 1, leaving the two earlier accepts"
        );
    }

    #[tokio::test]
    async fn rps_layer_disabled_when_field_unset() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits_full(None, Some(5), None, None);

        for _ in 0..5 {
            limiter.pre_commit("k1", &l).await.unwrap();
        }
        let err = limiter.pre_commit("k1", &l).await.unwrap_err();
        assert!(matches!(err, RateLimitError::Requests { .. }));
    }

    // --- window_type: sliding ------------------------------------------

    /// Top of an hour, UTC, far from epoch zero.
    const HOUR0: u64 = 1_700_000_000 - 1_700_000_000 % 3_600;

    fn sliding(mut l: RateLimit) -> RateLimit {
        l.window_type = RateLimitWindowType::Sliding;
        l
    }

    fn rph(limit: u64) -> RateLimit {
        limits_full(None, None, Some(limit), None)
    }

    /// The reported shape: one request at 14:59:37, nine between 15:00:32
    /// and 15:07:16, one at 15:23:10, against `rph: 10`. Any hour-long
    /// interval ending at 15:23:10 already holds ten, so a rolling window
    /// must refuse it; the fixed window counts only the nine since 15:00.
    async fn replay_reported_timeline(l: &RateLimit) -> Result<(), RateLimitError> {
        let clock = TestClock::new(0);
        let limiter = Limiter::local_with_clock(clock.clone());
        // HOUR0 plays 15:00:00.
        let at = |h: u64, m: u64, s: u64| HOUR0 + h * 3_600 + m * 60 + s - 15 * 3_600;
        let admitted = [
            at(14, 59, 37),
            at(15, 0, 32),
            at(15, 1, 20),
            at(15, 2, 5),
            at(15, 3, 0),
            at(15, 4, 12),
            at(15, 5, 1),
            at(15, 5, 50),
            at(15, 6, 30),
            at(15, 7, 16),
        ];
        for t in admitted {
            clock.set(t);
            limiter
                .pre_commit("timeline", l)
                .await
                .expect("within the limit");
        }
        clock.set(at(15, 23, 10));
        limiter.pre_commit("timeline", l).await.map(|_| ())
    }

    #[tokio::test]
    async fn sliding_rph_refuses_the_reported_timeline_that_fixed_admits() {
        replay_reported_timeline(&rph(10))
            .await
            .expect("fixed: 15:23:10 is the 10th request since 15:00");

        let err = replay_reported_timeline(&sliding(rph(10)))
            .await
            .expect_err("sliding: the past hour already holds 10");
        let RateLimitError::Requests { detail, .. } = err else {
            panic!("expected a request refusal, got {err:?}");
        };
        assert_eq!(detail.dimension, "rph");
        assert_eq!(detail.limit, 10);
        assert_eq!(detail.remaining, 0);
        // 14:59:37 sits in the 14:55 sub-bucket, which leaves the sum at
        // 14:55 + 1h + 5min = 16:00:00 — 36m50s after 15:23:10.
        assert_eq!(detail.reset_secs, 36 * 60 + 50);
    }

    #[tokio::test]
    async fn sliding_rph_refuses_a_burst_right_after_the_top_of_the_hour() {
        for (l, expect_admitted) in [(rph(10), true), (sliding(rph(10)), false)] {
            let clock = TestClock::new(HOUR0 - 20);
            let limiter = Limiter::local_with_clock(clock.clone());
            for _ in 0..10 {
                limiter.pre_commit("edge", &l).await.unwrap();
            }
            clock.set(HOUR0 + 1);
            assert_eq!(
                limiter.pre_commit("edge", &l).await.is_ok(),
                expect_admitted,
                "{:?}",
                l.window_type
            );
        }
    }

    #[tokio::test]
    async fn sliding_refusal_reports_the_exact_wait_and_admits_then() {
        let clock = TestClock::new(HOUR0 + 3);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = sliding(limits(Some(2), None, None));
        limiter.pre_commit("k", &l).await.unwrap(); // sub-bucket HOUR0
        clock.set(HOUR0 + 27);
        limiter.pre_commit("k", &l).await.unwrap(); // sub-bucket HOUR0+20
        clock.set(HOUR0 + 41);
        let err = limiter.pre_commit("k", &l).await.unwrap_err();
        // The HOUR0 sub-bucket leaves at HOUR0+70.
        assert_eq!(err.retry_after_secs(), Some(29));
        assert_eq!(err.detail().dimension, "rpm");
        clock.set(HOUR0 + 69);
        assert_eq!(
            limiter
                .pre_commit("k", &l)
                .await
                .unwrap_err()
                .retry_after_secs(),
            Some(1)
        );
        clock.set(HOUR0 + 70);
        limiter.pre_commit("k", &l).await.unwrap();
    }

    #[tokio::test]
    async fn sliding_tokens_count_where_they_were_committed() {
        let clock = TestClock::new(HOUR0 + 5);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = sliding(limits(None, Some(1_000), None));

        let r = limiter.pre_commit("k", &l).await.unwrap();
        r.commit_tokens(TokenCharge::reported(600)).await; // sub-bucket HOUR0
        clock.set(HOUR0 + 35);
        let held = MultiReservation::new(vec![limiter.pre_commit("k", &l).await.unwrap()]);
        let buckets = held.keys();
        drop(held.into_stream_hold());
        clock.set(HOUR0 + 45);
        // A streamed response lands where the stream completed: HOUR0+40.
        limiter.add_tokens_post_stream(&buckets[0], TokenCharge::reported(500));

        clock.set(HOUR0 + 65);
        let err = limiter.pre_commit("k", &l).await.unwrap_err();
        let RateLimitError::Tokens { detail, .. } = err else {
            panic!("expected a token refusal, got {err:?}");
        };
        assert_eq!(detail.dimension, "tpm");
        assert_eq!(detail.remaining, 0);
        // 1100 ≥ 1000; dropping below needs the 600 at HOUR0 gone (HOUR0+70).
        assert_eq!(detail.reset_secs, 5);

        clock.set(HOUR0 + 70);
        limiter.pre_commit("k", &l).await.unwrap();
        // ...and a fixed window would have reset at HOUR0+60 instead.
        let fixed = Limiter::local_with_clock(TestClock::new(HOUR0 + 5));
        let lf = limits(None, Some(1_000), None);
        fixed
            .pre_commit("k", &lf)
            .await
            .unwrap()
            .commit_tokens(TokenCharge::reported(1_100))
            .await;
        assert!(fixed.pre_commit("k", &lf).await.is_err());
    }

    #[tokio::test]
    async fn rps_stays_a_one_second_fixed_window_under_sliding() {
        let clock = TestClock::new(HOUR0 + 7);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = sliding(limits_full(Some(1), Some(100), None, None));
        limiter.pre_commit("k", &l).await.unwrap();
        let err = limiter.pre_commit("k", &l).await.unwrap_err();
        assert_eq!(err.detail().dimension, "rps");
        assert_eq!(err.retry_after_secs(), Some(1));
        clock.advance(1);
        limiter.pre_commit("k", &l).await.unwrap();
    }

    #[tokio::test]
    async fn sliding_rph_rejection_rolls_back_the_sliding_rpm_increment() {
        let clock = TestClock::new(HOUR0 + 7);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = sliding(limits_full(None, Some(2), Some(1), None));
        limiter.pre_commit("k", &l).await.unwrap();
        let err = limiter.pre_commit("k", &l).await.unwrap_err();
        assert_eq!(err.detail().dimension, "rph");
        let s = limiter.peek("k", &l).await.unwrap();
        assert_eq!(s.rpm_used, 1, "the refused request left no rpm count");
    }

    #[tokio::test]
    async fn sliding_peek_reports_the_rolling_usage_and_full_reset() {
        let clock = TestClock::new(HOUR0 + 3);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = sliding(limits(Some(5), Some(1_000), None));
        limiter
            .pre_commit("k", &l)
            .await
            .unwrap()
            .commit_tokens(TokenCharge::reported(100))
            .await;
        clock.set(HOUR0 + 52);
        limiter
            .pre_commit("k", &l)
            .await
            .unwrap()
            .commit_tokens(TokenCharge::reported(50))
            .await;
        clock.set(HOUR0 + 61);
        let s = limiter.peek("k", &l).await.unwrap();
        assert_eq!(s.rpm_used, 2);
        assert_eq!(s.rpm_remaining(), Some(3));
        assert_eq!(s.tpm_used, 150);
        // Back to empty once the HOUR0+50 sub-bucket leaves at HOUR0+120.
        assert_eq!(s.rpm_reset_secs, 59);
        assert_eq!(s.tpm_reset_secs, 59);
    }

    #[tokio::test]
    async fn switching_window_type_starts_the_count_from_zero() {
        let clock = TestClock::new(HOUR0 + 3);
        let limiter = Limiter::local_with_clock(clock.clone());
        let fixed = limits(Some(1), None, None);
        limiter.pre_commit("k", &fixed).await.unwrap();
        assert!(limiter.pre_commit("k", &fixed).await.is_err());
        let slid = sliding(fixed.clone());
        limiter.pre_commit("k", &slid).await.unwrap();
        assert!(limiter.pre_commit("k", &slid).await.is_err());
    }

    #[tokio::test]
    async fn refund_gives_back_every_request_window_and_the_concurrency_slot() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = RateLimit {
            rph: Some(1),
            concurrency: Some(1),
            ..limits(Some(1), None, None)
        };
        let r = limiter.pre_commit("k", &l).await.unwrap();
        assert!(limiter.pre_commit("k", &l).await.is_err());
        r.refund().await;
        let status = limiter.peek("k", &l).await.unwrap();
        assert_eq!((status.rpm_used, status.in_flight), (0, 0));
        // Every window (rpm AND rph) and the slot are free again.
        limiter.pre_commit("k", &l).await.unwrap().refund().await;
        let kept = limiter.pre_commit("k", &l).await.unwrap();
        assert!(limiter.pre_commit("k", &l).await.is_err());
        drop(kept);
    }

    /// A refund lands in the window its acquire counted under; after that
    /// window has rolled it must not eat a newer request's count.
    #[tokio::test]
    async fn refund_after_the_fixed_window_rolled_leaves_the_new_window_alone() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = limits(Some(1), None, None);
        let old = limiter.pre_commit("k", &l).await.unwrap();
        clock.advance(60);
        let _fresh = limiter.pre_commit("k", &l).await.unwrap();
        old.refund().await;
        assert!(limiter.pre_commit("k", &l).await.is_err());
    }

    #[tokio::test]
    async fn sliding_refund_decrements_the_sub_bucket_it_was_counted_in() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = sliding(limits(Some(2), None, None));
        let first = limiter.pre_commit("k", &l).await.unwrap();
        clock.advance(10);
        let _second = limiter.pre_commit("k", &l).await.unwrap();
        assert!(limiter.pre_commit("k", &l).await.is_err());
        // The refund comes from the OLDER sub-bucket, so the one counted
        // now keeps its unit and only one slot reopens.
        first.refund().await;
        let _third = limiter.pre_commit("k", &l).await.unwrap();
        assert!(limiter.pre_commit("k", &l).await.is_err());
        // Once the first sub-bucket has left the window the newer one still
        // holds both of its units: the refund did not take one from there.
        clock.advance(60);
        assert!(limiter.pre_commit("k", &l).await.is_err());
    }

    #[tokio::test]
    async fn sliding_refund_after_its_sub_bucket_was_reused_is_a_no_op() {
        let clock = TestClock::new(100);
        let limiter = Limiter::local_with_clock(clock.clone());
        let l = sliding(limits(Some(1), None, None));
        let old = limiter.pre_commit("k", &l).await.unwrap();
        // 70s later the 60s/10s ring has wrapped onto the same slot.
        clock.advance(70);
        let _fresh = limiter.pre_commit("k", &l).await.unwrap();
        old.refund().await;
        assert!(limiter.pre_commit("k", &l).await.is_err());
    }

    #[tokio::test]
    async fn a_session_charges_and_checks_tokens_without_counting_requests() {
        let limiter = Limiter::local_with_clock(TestClock::new(0));
        let limits = RateLimit {
            rpm: Some(2),
            tpm: Some(10),
            concurrency: Some(2),
            ..Default::default()
        };
        let session = MultiReservation::new(vec![limiter.pre_commit("k", &limits).await.unwrap()]);
        for _ in 0..5 {
            assert!(session.check_tokens().await.is_ok());
        }
        session.add_tokens(TokenCharge::reported(12));
        let (err, _) = session.check_tokens().await.unwrap_err();
        assert_eq!(err.detail().dimension, "tpm");
        let status = limiter.peek("k", &limits).await.unwrap();
        assert_eq!(
            (status.rpm_used, status.tpm_used, status.in_flight),
            (1, 12, 1)
        );

        session.commit_tokens(TokenCharge::NONE).await;
        let status = limiter.peek("k", &limits).await.unwrap();
        assert_eq!((status.tpm_used, status.in_flight), (12, 0));
    }
}
