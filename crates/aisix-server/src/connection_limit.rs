//! How many client connections one proxy worker holds open
//! (`proxy.max_connections_per_worker`), and what happens to the rest.
//!
//! A worker has a fixed number of places. Every connection takes one, from
//! the moment it is accepted until its socket is closed, whatever version it
//! speaks and however many requests it carries.
//!
//! When the places are all taken, the connection that has been idle longest
//! is closed, and its place goes to the new one. If none is idle, the new
//! connection has no place. A connection without a place, which also is one
//! that has been told to close, uses one of [`EXTRA_PLACES`] for a few
//! seconds. Every request on it is answered with 503, except for the health
//! probes, which are always answered.
//!
//! A worker without a free moment gets around to each of its requests only
//! every few seconds, when thousands are in progress. A client that is to
//! hear 503, or a health probe, cannot wait for that. So a new connection is
//! served ahead of the requests in progress ([`arrive`]), and joins them once
//! it has a request that gets a place.
//!
//! Every worker has a limit of its own, and everything here happens on the
//! worker's thread. The locks only make the types shareable; nobody waits
//! for them.

use std::collections::BTreeMap;
use std::future::{poll_fn, Future};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll};
use std::time::Duration;

use aisix_obs::connections::{ConnectionReading, WorkerConnections};
use aisix_obs::memory::LocalTask;
use futures::task::AtomicWaker;
use tokio::time::Instant;

/// The places a worker has beside its limit.
const EXTRA_PLACES: usize = 256;

/// How long a connection keeps an extra place while no byte moves on it.
const EXTRA_PLACE_TIME: Duration = Duration::from_secs(5);

/// How long a new connection has for its first request head before it counts
/// as idle. A TLS client that is 300 ms away needs half a second.
const FIRST_REQUEST_GRACE: Duration = Duration::from_secs(1);

/// How often the log says that a worker was full, at most.
const REPORT_INTERVAL: Duration = Duration::from_secs(60);

/// One worker's places.
pub(crate) struct ConnectionLimit {
    max: usize,
    places: Mutex<Places>,
    numbers: Arc<WorkerConnections>,
}

/// The keys grow, so the first connection of each map has been there longest.
#[derive(Default)]
struct Places {
    /// Places taken, never more than the limit.
    used: usize,
    /// Connections with a place and no request yet.
    new: BTreeMap<u64, Arc<Connection>>,
    /// Connections with a place that have answered every request so far.
    idle: BTreeMap<u64, Arc<Connection>>,
    /// Connections without a place.
    extra: BTreeMap<u64, Arc<Connection>>,
    last_key: u64,
}

impl Places {
    fn next_key(&mut self) -> u64 {
        self.last_key += 1;
        self.last_key
    }
}

/// One accepted connection.
pub(crate) struct Connection {
    limit: Arc<ConnectionLimit>,
    state: Mutex<State>,
    /// To be closed in the way HTTP has for it.
    closing: AtomicBool,
    /// To be dropped on the spot.
    dropped: AtomicBool,
    /// The task that serves the connection, woken when it is told either.
    task: AtomicWaker,
    /// Still served ahead of the requests in progress, see [`arrive`].
    arriving: AtomicBool,
    /// Every request is answered, but the last answer is not yet handed to
    /// the kernel in full.
    flushing: AtomicBool,
    /// The kernel had no room for the last thing written.
    blocked: AtomicBool,
    /// Bytes read from the socket and written to it.
    moved: AtomicU64,
}

struct State {
    standing: Standing,
    /// Requests that have begun and are not answered yet.
    requests: usize,
    /// When the connection was accepted. On an extra place, when a byte was
    /// last seen to have moved.
    since: Instant,
    /// `moved` at that time.
    moved: u64,
}

/// Where a connection stands, with its key in the map it is in.
#[derive(Clone, Copy)]
enum Standing {
    New(u64),
    Idle(u64),
    /// Has a place and requests in progress.
    Busy,
    Extra(u64),
    /// Closed, or about to be dropped.
    Gone,
}

impl ConnectionLimit {
    pub(crate) fn new(max: usize, numbers: Arc<WorkerConnections>) -> Arc<Self> {
        Arc::new(Self {
            max,
            places: Mutex::default(),
            numbers,
        })
    }

    /// Take a new connection in. It lasts as long as the [`Socket`], which
    /// belongs into whatever owns the accepted socket.
    pub(crate) fn accept(self: &Arc<Self>) -> Socket {
        let connection = Arc::new(Connection {
            limit: self.clone(),
            state: Mutex::new(State {
                standing: Standing::Gone,
                requests: 0,
                since: Instant::now(),
                moved: 0,
            }),
            closing: AtomicBool::new(false),
            dropped: AtomicBool::new(false),
            task: AtomicWaker::new(),
            arriving: AtomicBool::new(true),
            flushing: AtomicBool::new(false),
            blocked: AtomicBool::new(false),
            moved: AtomicU64::new(0),
        });
        let places = &mut *self.places();
        if self.take_place(places) {
            let key = places.next_key();
            places.new.insert(key, connection.clone());
            connection.state().standing = Standing::New(key);
        } else {
            self.enter_extra_place(places, &connection);
        }
        self.publish(places);
        Socket(connection)
    }

    fn places(&self) -> MutexGuard<'_, Places> {
        self.places.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn publish(&self, places: &Places) {
        let (idle, new) = (places.idle.len(), places.new.len());
        let busy = places.used.saturating_sub(idle + new);
        self.numbers.set_open(busy, idle, new);
    }

    /// Take a place that is free, or that an idle connection gives up.
    fn take_place(&self, places: &mut Places) -> bool {
        if places.used < self.max {
            places.used += 1;
            return true;
        }
        self.close_longest_idle(places)
    }

    /// Close the connection that has been idle longest, and leave its place
    /// to the caller. False if none is idle.
    fn close_longest_idle(&self, places: &mut Places) -> bool {
        let silent = places.new.first_key_value();
        let silent = silent
            .filter(|(_, new)| new.state().since.elapsed() >= FIRST_REQUEST_GRACE)
            .map_or(u64::MAX, |(key, _)| *key);
        let idle = places.idle.first_key_value();
        if idle.is_none_or(|(key, _)| silent < *key) {
            let Some(connection) = places.new.remove(&silent) else {
                return false;
            };
            // Without a request there is nobody to say anything to.
            connection.drop_now();
        } else if let Some((_, connection)) = places.idle.pop_first() {
            self.enter_extra_place(places, &connection);
            connection.tell(&connection.closing);
        }
        self.numbers.count_idle_closed();
        true
    }

    /// Give `connection` an extra place. If none is left, the connection that
    /// has held one longest is dropped.
    fn enter_extra_place(&self, places: &mut Places, connection: &Arc<Connection>) {
        if places.extra.len() >= EXTRA_PLACES {
            if let Some((_, oldest)) = places.extra.pop_first() {
                if !oldest.closing.load(Relaxed) || oldest.state().requests > 0 {
                    self.numbers.count_closed_without_answer();
                }
                oldest.drop_now();
            }
        }
        let key = places.next_key();
        places.extra.insert(key, connection.clone());
        let mut state = connection.state();
        state.standing = Standing::Extra(key);
        state.since = Instant::now();
        state.moved = connection.moved.load(Relaxed);
    }

    /// Look after the extra places for as long as the worker runs.
    pub(crate) async fn watch_extra_places(self: Arc<Self>) {
        let mut looks = tokio::time::interval(Duration::from_secs(1));
        looks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            looks.tick().await;
            self.look_after_extra_places();
        }
    }

    /// Drop every connection on which nothing has moved for a while, and give
    /// the places that have come free to those that wait for one.
    fn look_after_extra_places(&self) {
        let places = &mut *self.places();
        let Places {
            used, new, extra, ..
        } = places;
        extra.retain(|key, connection| {
            let mut state = connection.state();
            let waits_for_place = !connection.closing.load(Relaxed);
            if waits_for_place && *used < self.max {
                *used += 1;
                new.insert(*key, connection.clone());
                state.standing = Standing::New(*key);
                return false;
            }
            let moved = connection.moved.load(Relaxed);
            if moved != state.moved {
                (state.moved, state.since) = (moved, Instant::now());
            }
            if state.since.elapsed() < EXTRA_PLACE_TIME {
                return true;
            }
            if waits_for_place {
                self.numbers.count_idle_closed();
            } else if state.requests > 0 {
                self.numbers.count_closed_without_answer();
            }
            drop(state);
            connection.drop_now();
            false
        });
        self.publish(places);
    }
}

impl Connection {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn drop_now(&self) {
        self.state().standing = Standing::Gone;
        self.tell(&self.dropped);
    }

    fn tell(&self, what: &AtomicBool) {
        what.store(true, Relaxed);
        self.task.wake();
    }

    /// Ready once the connection is told `what`, for the task that serves it.
    fn poll_told(&self, what: &AtomicBool, cx: &mut Context<'_>) -> Poll<()> {
        self.task.register(cx.waker());
        match what.load(Relaxed) {
            true => Poll::Ready(()),
            false => Poll::Pending,
        }
    }

    /// Ready once the connection is to close, after whatever it has begun.
    pub(crate) async fn told_to_close(&self) {
        poll_fn(|cx| self.poll_told(&self.closing, cx)).await
    }

    pub(crate) fn is_arriving(&self) -> bool {
        self.arriving.load(Relaxed)
    }

    /// A request head has arrived.
    pub(crate) fn request(self: &Arc<Self>, is_probe: bool) -> Request {
        let places = &mut *self.limit.places();
        let mut state = self.state();
        let has_place = match state.standing {
            Standing::New(key) => places.new.remove(&key).is_some(),
            Standing::Idle(key) => places.idle.remove(&key).is_some(),
            Standing::Busy => true,
            // There was no place when it came. There may be one now.
            Standing::Extra(key) if !self.closing.load(Relaxed) => {
                // Out of the map while others move into it, so that this
                // connection is not the one to go.
                places.extra.remove(&key);
                let has_place = self.limit.take_place(places);
                if !has_place {
                    places.extra.insert(key, self.clone());
                    self.tell(&self.closing);
                }
                has_place
            }
            Standing::Extra(_) | Standing::Gone => false,
        };
        if has_place {
            state.standing = Standing::Busy;
        }
        state.requests += 1;
        self.flushing.store(false, Relaxed);
        self.limit.publish(places);
        Request {
            connection: Some(self.clone()),
            has_place,
            joins_others: has_place && !is_probe && self.arriving.swap(false, Relaxed),
        }
    }

    fn request_done(&self) {
        let mut state = self.state();
        state.requests -= 1;
        if state.requests == 0 {
            // hyper writes the end of the answer next.
            self.flushing.store(true, Relaxed);
        }
    }

    /// The connection has done all that it can do for now.
    fn paused(self: &Arc<Self>) {
        if !self.flushing.load(Relaxed) || self.blocked.load(Relaxed) {
            return;
        }
        self.flushing.store(false, Relaxed);
        let places = &mut *self.limit.places();
        let mut state = self.state();
        if let Standing::Busy = state.standing {
            let key = places.next_key();
            places.idle.insert(key, self.clone());
            state.standing = Standing::Idle(key);
            self.limit.publish(places);
        }
    }
}

/// Serve a new connection, on the worker's `LocalSet`. That gets a turn after
/// every 61 tasks of the runtime, however many are waiting there, so the
/// connection is accepted, read and, if its request gets a 503 or is a health
/// probe, answered without waiting for them. With the first other request it
/// becomes a task of the runtime.
///
/// `served` is all that the connection does. It is boxed, or the task would
/// hold it twice.
pub(crate) async fn arrive<F>(connection: Arc<Connection>, mut served: Pin<Box<F>>)
where
    F: Future<Output = ()> + Send + 'static,
{
    let _alive = LocalTask::new();
    let its = connection.clone();
    let mut served = poll_fn(move |cx| {
        if its.poll_told(&its.dropped, cx).is_ready() {
            return Poll::Ready(());
        }
        let polled = served.as_mut().poll(cx);
        its.paused();
        polled
    });
    let ended = poll_fn(|cx| match Pin::new(&mut served).poll(cx) {
        Poll::Pending if connection.is_arriving() => Poll::Pending,
        polled => Poll::Ready(polled.is_ready()),
    });
    if !ended.await {
        tokio::spawn(served);
    }
}

/// The accepted socket's share in its [`Connection`]: the place of a
/// connection is free when its socket is closed, never before.
pub(crate) struct Socket(Arc<Connection>);

impl Socket {
    pub(crate) fn connection(&self) -> &Arc<Connection> {
        &self.0
    }

    /// Bytes were read from the socket or written to it.
    pub(crate) fn moved(&self, bytes: usize) {
        self.0.moved.fetch_add(bytes as u64, Relaxed);
    }

    /// Whether the kernel had room for a write.
    pub(crate) fn wrote(&self, had_room: bool) {
        self.0.blocked.store(!had_room, Relaxed);
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        let places = &mut *self.0.limit.places();
        let mut state = self.0.state();
        match std::mem::replace(&mut state.standing, Standing::Gone) {
            Standing::New(key) => drop(places.new.remove(&key)),
            Standing::Idle(key) => drop(places.idle.remove(&key)),
            Standing::Busy => {}
            Standing::Extra(key) => return drop(places.extra.remove(&key)),
            Standing::Gone => return,
        }
        places.used -= 1;
        self.0.limit.publish(places);
    }
}

/// A request in progress, until the body of its answer is dropped.
pub(crate) struct Request {
    /// `None` once the connection is a WebSocket session: that is its last
    /// request, and lasts until the socket closes.
    connection: Option<Arc<Connection>>,
    pub(crate) has_place: bool,
    /// The connection becomes a task of the runtime with this request, which
    /// has to wait for that (see [`arrive`]).
    pub(crate) joins_others: bool,
}

impl Request {
    /// The mark for the proxy of a request that is to be answered with 503.
    pub(crate) fn over_limit(&self) -> Option<aisix_proxy::OverConnectionLimit> {
        let connection = self.connection.as_ref().filter(|_| !self.has_place)?;
        Some(aisix_proxy::OverConnectionLimit {
            numbers: connection.limit.numbers.clone(),
        })
    }

    pub(crate) fn upgraded(&mut self) {
        self.connection = None;
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        if let Some(connection) = &self.connection {
            connection.request_done();
        }
    }
}

/// Warn when the open-file limit is reached before the connection limit is.
/// A connection with one request in progress takes two files, one for the
/// client and one for the upstream.
#[cfg(unix)]
pub(crate) fn warn_if_files_run_out_first(max_per_worker: usize, workers: usize) {
    let needed = files_needed(max_per_worker, workers);
    if let Some(limit) = aisix_core::fd_limit::soft().filter(|limit| *limit < needed) {
        tracing::warn!(
            needed,
            limit,
            "the open-file limit is below what proxy.max_connections_per_worker can use; raise \
             the open-file limit (nofile), or lower proxy.max_connections_per_worker"
        );
    }
}

#[cfg(unix)]
fn files_needed(max_per_worker: usize, workers: usize) -> u64 {
    let per_worker = max_per_worker
        .saturating_mul(2)
        .saturating_add(EXTRA_PLACES);
    u64::try_from(per_worker.saturating_mul(workers)).unwrap_or(u64::MAX)
}

/// Say in the log what the limit did, in one line for all workers: within a
/// second when it begins, and then once in [`REPORT_INTERVAL`] while it goes
/// on.
pub(crate) async fn report(workers: Vec<Arc<WorkerConnections>>) {
    let mut report = Report::default();
    let mut looks = tokio::time::interval(Duration::from_secs(1));
    looks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        looks.tick().await;
        let now: Vec<_> = workers.iter().map(|worker| worker.read()).collect();
        if let Some(line) = report.due(&now, Instant::now()) {
            tracing::warn!(
                workers_full = line.workers_full,
                limit = line.limit,
                open = line.open,
                refused_503 = line.over_limit[0],
                idle_closed = line.over_limit[1],
                closed_without_answer = line.over_limit[2],
                "connection limit reached; raise proxy.max_connections_per_worker if there is \
                 memory for it, or add a gateway"
            );
        }
    }
}

/// What the log has said so far.
#[derive(Default)]
struct Report {
    at: Option<Instant>,
    /// Each worker's counts at the time.
    said: Vec<[u64; 3]>,
}

#[derive(Debug, PartialEq)]
struct Line {
    workers_full: String,
    limit: u64,
    /// Connections open on all workers.
    open: u64,
    /// In the order of [`ConnectionReading::over_limit`].
    over_limit: [u64; 3],
}

impl Report {
    fn due(&mut self, workers: &[ConnectionReading], now: Instant) -> Option<Line> {
        if self.at.is_some_and(|at| now < at + REPORT_INTERVAL) {
            return None;
        }
        self.said.resize(workers.len(), [0; 3]);
        let mut over_limit = [0; 3];
        let mut full = Vec::new();
        for (worker, said) in workers.iter().zip(&mut self.said) {
            let counts = worker.over_limit().map(|(_, count)| count);
            if counts != *said {
                full.push(worker.worker.to_string());
            }
            for i in 0..counts.len() {
                over_limit[i] += counts[i] - said[i];
            }
            *said = counts;
        }
        if full.is_empty() {
            return None;
        }
        self.at = Some(now);
        Some(Line {
            workers_full: full.join(","),
            limit: workers.first().map_or(0, |worker| worker.limit),
            open: workers.iter().map(|worker| worker.open()).sum(),
            over_limit,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    fn worker(max: usize) -> (Arc<ConnectionLimit>, Arc<WorkerConnections>) {
        let numbers = Arc::new(WorkerConnections::new(0, max as u64));
        (ConnectionLimit::new(max, numbers.clone()), numbers)
    }

    /// Busy, idle, without a first request.
    fn open(numbers: &WorkerConnections) -> [u64; 3] {
        let now = numbers.read();
        [now.busy, now.idle, now.no_request]
    }

    fn request(socket: &Socket) -> Request {
        socket.connection().request(false)
    }

    /// Answer one request in full.
    fn answer(socket: &Socket) {
        assert!(request(socket).has_place);
        socket.connection().paused();
    }

    fn told_to_close(socket: &Socket) -> bool {
        socket.connection().closing.load(Relaxed)
    }

    fn dropped(socket: &Socket) -> bool {
        socket.connection().dropped.load(Relaxed)
    }

    #[tokio::test(start_paused = true)]
    async fn a_connection_takes_one_place_from_accept_to_close() {
        let (limit, numbers) = worker(2);
        let socket = limit.accept();
        assert_eq!(open(&numbers), [0, 0, 1]);
        let first = request(&socket);
        assert_eq!(open(&numbers), [1, 0, 0]);
        socket.connection().paused();
        assert_eq!(open(&numbers), [1, 0, 0], "a part of the answer is sent");
        drop(first);
        assert_eq!(open(&numbers), [1, 0, 0], "the rest of it is not");
        socket.wrote(false);
        socket.connection().paused();
        assert_eq!(open(&numbers), [1, 0, 0], "the kernel had no room for it");
        socket.wrote(true);
        socket.connection().paused();
        assert_eq!(open(&numbers), [0, 1, 0]);
        answer(&socket);
        assert_eq!(open(&numbers), [0, 1, 0]);
        drop(socket);
        assert_eq!(open(&numbers), [0, 0, 0]);
    }

    #[tokio::test(start_paused = true)]
    async fn all_requests_of_a_connection_share_its_place() {
        let (limit, numbers) = worker(1);
        let socket = limit.accept();
        let mut requests: Vec<_> = (0..100).map(|_| request(&socket)).collect();
        assert!(requests.iter().all(|request| request.has_place));
        assert_eq!(open(&numbers), [1, 0, 0]);
        requests.truncate(1);
        socket.connection().paused();
        assert_eq!(open(&numbers), [1, 0, 0], "one is in progress still");
        let other = limit.accept();
        assert!(
            !request(&other).has_place,
            "another connection needs its own"
        );
        assert!(request(&socket).has_place);
        requests.clear();
        socket.connection().paused();
        assert_eq!(open(&numbers), [0, 1, 0]);

        // The connection can go before hyper has dropped its requests.
        let last = request(&socket);
        drop(socket);
        assert_eq!(open(&numbers), [0, 0, 0]);
        drop(last);
        assert_eq!(open(&numbers), [0, 0, 0]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_websocket_session_is_never_idle() {
        let (limit, numbers) = worker(1);
        let socket = limit.accept();
        let mut session = request(&socket);
        session.upgraded();
        drop(session);
        socket.connection().paused();
        assert_eq!(open(&numbers), [1, 0, 0]);
        tokio::time::advance(Duration::from_secs(60)).await;
        let next = limit.accept();
        assert!(!request(&next).has_place);
        drop(socket);
        assert_eq!(open(&numbers), [0, 0, 0]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_connection_that_was_idle_longest_makes_room() {
        let (limit, numbers) = worker(4);
        let [first, second, silent, busy] = [(); 4].map(|()| limit.accept());
        let _request = request(&busy);
        answer(&second);
        answer(&first);
        tokio::time::advance(FIRST_REQUEST_GRACE).await;

        // Connected before the others became idle.
        let _a = limit.accept();
        assert!(dropped(&silent));
        assert!(!told_to_close(&second));
        let _b = limit.accept();
        assert!(told_to_close(&second));
        assert!(!dropped(&second), "it closes in its own way");
        assert!(!told_to_close(&first));
        let _c = limit.accept();
        assert!(told_to_close(&first));
        assert!(!told_to_close(&busy));
        assert_eq!(numbers.read().idle_closed, 3);
        assert_eq!(open(&numbers), [1, 0, 3]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_new_connection_has_a_second_for_its_first_request() {
        let (limit, numbers) = worker(1);
        let silent = limit.accept();
        let early = limit.accept();
        assert!(!request(&early).has_place);
        assert!(!dropped(&silent));
        tokio::time::advance(FIRST_REQUEST_GRACE).await;
        let late = limit.accept();
        assert!(dropped(&silent));
        assert!(request(&late).has_place);
        assert_eq!(numbers.read().idle_closed, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_connection_that_came_too_early_gets_the_place_that_is_free_later() {
        for asks in [true, false] {
            let (limit, numbers) = worker(1);
            let busy = limit.accept();
            let _request = request(&busy);
            let waiting = limit.accept();
            drop(busy);
            assert_eq!(open(&numbers), [0, 0, 0]);
            if asks {
                assert!(request(&waiting).has_place);
                assert_eq!(open(&numbers), [1, 0, 0]);
            } else {
                limit.look_after_extra_places();
                assert_eq!(open(&numbers), [0, 0, 1]);
            }
            assert_eq!(limit.places().extra.len(), 0);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn every_request_without_a_place_is_refused() {
        let (limit, numbers) = worker(1);
        let old = limit.accept();
        answer(&old);
        let new = limit.accept();
        let new_request = request(&new);
        assert!(told_to_close(&old));
        let newest = limit.accept();
        assert!(!told_to_close(&newest));
        for socket in [&old, &newest] {
            let [a, b] = [(); 2].map(|()| request(socket));
            assert!(!a.has_place && !b.has_place);
            assert!(a.over_limit().is_some());
            assert!(told_to_close(socket));
        }
        assert_eq!(open(&numbers), [1, 0, 0]);
        assert!(new_request.over_limit().is_none());

        // It has been told to close, and does not come back.
        drop(new);
        assert!(!request(&old).has_place);
        limit.look_after_extra_places();
        assert_eq!(open(&numbers), [0, 0, 0]);
        drop((old, newest));
        assert_eq!(limit.places().extra.len(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn the_extra_places_go_to_the_newest() {
        let (limit, numbers) = worker(1);
        let busy = limit.accept();
        let _request = request(&busy);
        let mut waiting: Vec<_> = (0..EXTRA_PLACES).map(|_| limit.accept()).collect();
        assert!(!dropped(&waiting[0]));
        let probe = limit.accept();
        assert!(dropped(&waiting[0]));
        assert!(!dropped(&waiting[1]) && !dropped(&probe));
        assert_eq!(numbers.read().closed_without_answer, 1);

        waiting.remove(1);
        let _in_its_place = limit.accept();
        assert!(!dropped(&waiting[1]));
    }

    #[tokio::test(start_paused = true)]
    async fn an_extra_place_is_kept_only_while_something_moves() {
        let (limit, numbers) = worker(1);
        let old = limit.accept();
        answer(&old);
        let busy = limit.accept();
        let _request = request(&busy);
        let silent = limit.accept();
        let almost = EXTRA_PLACE_TIME - Duration::from_millis(1);
        for _ in 0..3 {
            old.moved(1);
            limit.look_after_extra_places();
            tokio::time::advance(almost).await;
            limit.look_after_extra_places();
            assert!(!dropped(&old));
        }
        assert!(dropped(&silent));
        tokio::time::advance(EXTRA_PLACE_TIME).await;
        limit.look_after_extra_places();
        assert!(dropped(&old));
        assert_eq!(limit.places().extra.len(), 0);
        assert_eq!(numbers.read().idle_closed, 2);
        assert_eq!(numbers.read().closed_without_answer, 0);
    }

    #[tokio::test(flavor = "local")]
    async fn a_connection_ends_when_it_is_dropped() {
        for has_joined_the_others in [false, true] {
            let (limit, _) = worker(1);
            let socket = limit.accept();
            let connection = socket.connection().clone();
            if has_joined_the_others {
                assert!(request(&socket).joins_others);
            }
            let served = Box::pin(async move {
                let _socket = socket;
                std::future::pending().await
            });
            tokio::task::spawn_local(arrive(connection.clone(), served));
            tokio::time::sleep(Duration::from_millis(10)).await;
            assert_eq!(limit.places().used, 1);
            // As if it made room.
            limit.places().new.clear();
            limit.places().idle.clear();
            connection.drop_now();
            tokio::time::sleep(Duration::from_millis(10)).await;
            assert_eq!(Arc::strong_count(&connection), 1);
        }
    }

    /// How often a worker gets around to every request in progress while a
    /// new connection, or an HTTP/2 stream of it, does ten steps.
    fn rounds_of_a_new_connection(is_probe: bool, is_stream: bool) -> usize {
        const IN_PROGRESS: usize = 1000;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime");
        tokio::task::LocalSet::new().block_on(&runtime, async move {
            let steps = Arc::new(AtomicUsize::new(0));
            for _ in 0..IN_PROGRESS {
                let steps = steps.clone();
                tokio::spawn(async move {
                    loop {
                        steps.fetch_add(1, Relaxed);
                        tokio::task::yield_now().await;
                    }
                });
            }
            let (limit, _) = worker(1);
            let socket = limit.accept();
            let connection = socket.connection().clone();
            let (done, is_done) = tokio::sync::oneshot::channel();
            let served = Box::pin(async move {
                let _request = socket.connection().request(is_probe);
                let steps = async move {
                    for _ in 0..10 {
                        tokio::task::yield_now().await;
                    }
                    let _ = done.send(());
                };
                if is_stream {
                    let streams = crate::downstream_io::StreamExecutor {
                        write_stall: None,
                        connection: Some(socket.connection().clone()),
                    };
                    hyper::rt::Executor::execute(&streams, steps);
                    std::future::pending().await
                } else {
                    steps.await;
                }
            });
            tokio::task::spawn_local(arrive(connection, served));
            is_done.await.expect("it ends");
            steps.load(Relaxed) / IN_PROGRESS
        })
    }

    #[test]
    fn a_new_connection_goes_ahead_until_it_has_a_request_with_a_place() {
        for is_stream in [false, true] {
            assert_eq!(rounds_of_a_new_connection(true, is_stream), 0);
            assert!(rounds_of_a_new_connection(false, is_stream) >= 9);
        }
    }

    #[test]
    fn the_log_gets_one_line_a_minute_and_only_for_something_new() {
        let start = Instant::now();
        let after = |seconds| start + Duration::from_secs(seconds);
        let mut report = Report::default();
        let workers = [0, 1].map(|worker| WorkerConnections::new(worker, 100));
        let mut due = |seconds| {
            let now: Vec<_> = workers.iter().map(|worker| worker.read()).collect();
            report.due(&now, after(seconds))
        };
        assert_eq!(due(0), None);
        workers[0].set_open(1, 2, 3);
        workers[1].set_open(100, 0, 0);
        workers[1].count_refused();
        let line = due(1).expect("the first event is told at once");
        assert_eq!((line.workers_full.as_str(), line.limit), ("1", 100));
        assert_eq!((line.open, line.over_limit), (106, [1, 0, 0]));

        workers[0].count_idle_closed();
        workers[1].count_refused();
        workers[1].count_refused();
        workers[1].count_closed_without_answer();
        assert_eq!(due(60), None);
        let line = due(61).expect("a minute later");
        assert_eq!(line.workers_full, "0,1");
        assert_eq!(line.over_limit, [2, 1, 1], "only what is new");
        assert_eq!(due(200), None);
        workers[0].count_refused();
        assert!(due(201).is_some(), "quiet before, so told at once");
    }

    #[cfg(unix)]
    #[test]
    fn a_connection_needs_two_files() {
        assert_eq!(files_needed(2048, 1), 4352);
        assert_eq!(files_needed(100, 4), 1824);
        assert_eq!(files_needed(usize::MAX, 2), u64::MAX);
    }
}
