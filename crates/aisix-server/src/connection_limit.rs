//! How many client connections one proxy worker holds open
//! (`proxy.max_connections_per_worker`), and which make room for others.
//!
//! This follows NGINX's `worker_connections`. The places named here are those
//! of its version 1.29.4.
//!
//! A worker has a fixed number of places. Every connection takes one, from
//! the moment it is accepted until its socket is closed, whatever version it
//! speaks and however many requests it carries (`ngx_get_connection`,
//! ngx_connection.c:1179). Connections with nothing in progress wait in a
//! queue (`ngx_reusable_connection`, :1346), and once no more than 1/16 of the
//! places are free, each new connection closes some of those that have waited
//! longest ([`ConnectionLimit::drain`]).
//!
//! Three things are not as in NGINX:
//!
//! - NGINX closes a new connection without an answer when no place is left.
//!   Here it gets one of [`EXTRA_PLACES`]. Its requests are answered with 503,
//!   except for the health probes, which are always answered.
//! - A worker without a free moment gets around to each of its requests only
//!   every few seconds, when thousands are in progress. A client that is to
//!   hear 503, or a health probe, cannot wait for that. So a new connection is
//!   served ahead of the requests in progress ([`arrive`]), and joins them
//!   once it has a request that gets a place.
//! - From its second request on, an HTTP/1.1 connection is idle until it has
//!   sent a whole request head. In NGINX the first byte ends that, and the
//!   head has 60 seconds to follow. Here nothing bounds it by default
//!   (`idle_timeout_secs`), so one byte would hold a place for good.
//!
//! Every worker has a limit of its own, and everything here happens on the
//! worker's thread. The locks only make the types shareable; nobody waits
//! for them.

use std::collections::BTreeMap;
use std::future::{poll_fn, Future};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use aisix_obs::connections::{ConnectionReading, WorkerConnections};
use aisix_obs::memory::LocalTask;
use tokio::time::{Instant, Sleep};

/// The places a worker has beside its limit.
const EXTRA_PLACES: usize = 256;

/// How long a connection that is closing is read on without anything coming
/// (`lingering_timeout`, ngx_http_core_module.c:3906).
const LINGERING_TIMEOUT: Duration = Duration::from_secs(5);

/// How long it is read on at all (`lingering_time`, the same place).
const LINGERING_TIME: Duration = Duration::from_secs(30);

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
    /// Connections with a place and nothing in progress. One that is closing
    /// stays in the queue, at its end.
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

    /// Take a connection out, wherever it stands.
    fn leave(&mut self, standing: &mut Standing) {
        match std::mem::replace(standing, Standing::Gone) {
            Standing::Place(idle) => {
                self.used -= 1;
                idle.and_then(|key| self.idle.remove(&key));
            }
            Standing::Extra(key) => drop(self.extra.remove(&key)),
            Standing::Gone => {}
        }
    }
}

/// One accepted connection.
pub(crate) struct Connection {
    limit: Arc<ConnectionLimit>,
    state: Mutex<State>,
    /// It speaks HTTP/2, and can be told that it is to close.
    http2: AtomicBool,
    /// No request has begun on it, and it does not speak HTTP/2 yet.
    is_new: AtomicBool,
    /// Nothing is in progress on it, so it is idle once it pauses and the
    /// kernel has taken everything.
    rests: AtomicBool,
    /// The kernel had no room for the last thing written.
    blocked: AtomicBool,
    /// To be closed in the way HTTP has for it.
    closing: AtomicBool,
    /// To be closed on the spot.
    cut: AtomicBool,
    /// It was closed while its client may still have been sending.
    unread: AtomicBool,
    /// Something was read since [`Lingering`] last looked.
    heard: AtomicBool,
    /// Wakes the task that serves the connection, for when it is to close.
    task: Mutex<Waker>,
    /// Still served ahead of the requests in progress, see [`arrive`].
    arriving: AtomicBool,
}

struct State {
    standing: Standing,
    /// Requests that have begun and are not answered yet.
    requests: usize,
}

/// Where a connection stands, with its key in the map it is in.
#[derive(Clone, Copy)]
enum Standing {
    /// It has a place, and a key while it is idle.
    Place(Option<u64>),
    Extra(u64),
    /// Closed, or about to be.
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
    ///
    /// It is idle once it was read and had nothing to say
    /// (ngx_http_request.c:432), and not before: the accept loop takes in all
    /// connections that wait, before it reads from any of them.
    pub(crate) fn accept(self: &Arc<Self>) -> Socket {
        let connection = Arc::new(Connection {
            limit: self.clone(),
            state: Mutex::new(State {
                standing: Standing::Place(None),
                requests: 0,
            }),
            http2: AtomicBool::new(false),
            is_new: AtomicBool::new(true),
            rests: AtomicBool::new(true),
            blocked: AtomicBool::new(false),
            closing: AtomicBool::new(false),
            cut: AtomicBool::new(false),
            unread: AtomicBool::new(false),
            heard: AtomicBool::new(false),
            task: Mutex::new(Waker::noop().clone()),
            arriving: AtomicBool::new(true),
        });
        let places = &mut *self.places();
        if !self.take_place(places) {
            self.enter_extra_place(places, &connection);
        }
        self.publish(places);
        Socket(connection)
    }

    fn places(&self) -> MutexGuard<'_, Places> {
        self.places.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn publish(&self, places: &Places) {
        let idle = places.idle.len();
        self.numbers.set_open(places.used - idle, idle);
    }

    fn take_place(&self, places: &mut Places) -> bool {
        self.drain(places);
        let is_free = places.used < self.max;
        places.used += usize::from(is_free);
        is_free
    }

    /// Close idle connections when few places are free
    /// (`ngx_drain_connections`, ngx_connection.c:1377): 1/8 of them, 1 at
    /// least and 32 at most, those first that have been idle longest.
    ///
    /// HTTP/1.1 has no way to say it, so the connection is closed on the spot
    /// (`ngx_http_keepalive_handler`). An HTTP/2 client is told with GOAWAY,
    /// and the connection keeps its place until the client has closed it too
    /// (`ngx_http_v2_finalize_connection`). It is closed on the spot when it
    /// is chosen again, and at once if no place is free otherwise.
    fn drain(&self, places: &mut Places) {
        if self.max - places.used > self.max / 16 {
            return;
        }
        let mut told = None;
        for _ in 0..(places.idle.len() / 8).clamp(1, 32) {
            let Some((_, connection)) = places.idle.first_key_value() else {
                break;
            };
            let connection = connection.clone();
            let is_told = connection.closing.load(Relaxed);
            if !is_told {
                self.numbers.count_idle_closed();
            }
            if is_told || !connection.http2.load(Relaxed) {
                self.cut(places, &connection);
            } else {
                connection.set_idle(places, true);
                connection.tell(&connection.closing);
                told = Some(connection);
            }
        }
        if let Some(connection) = told.filter(|_| places.used == self.max) {
            self.cut(places, &connection);
        }
    }

    /// Close `connection` as soon as it has its turn. Others can have its
    /// place from now on.
    fn cut(&self, places: &mut Places, connection: &Connection) {
        places.leave(&mut connection.state().standing);
        connection.closing.store(true, Relaxed);
        connection.tell(&connection.cut);
    }

    /// Give `connection` an extra place. If none is left, the connection that
    /// has held one longest is closed.
    fn enter_extra_place(&self, places: &mut Places, connection: &Arc<Connection>) {
        if places.extra.len() >= EXTRA_PLACES {
            if let Some(oldest) = places.extra.values().next().cloned() {
                if !oldest.closing.load(Relaxed) || oldest.state().requests > 0 {
                    self.numbers.count_closed_without_answer();
                }
                self.cut(places, &oldest);
            }
        }
        let key = places.next_key();
        places.extra.insert(key, connection.clone());
        connection.state().standing = Standing::Extra(key);
    }
}

impl Connection {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn tell(&self, what: &AtomicBool) {
        what.store(true, Relaxed);
        self.task().wake_by_ref();
    }

    fn task(&self) -> MutexGuard<'_, Waker> {
        self.task.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Ready once the connection is to close, after whatever it has begun.
    /// [`arrive`] sees to it that this is asked again then.
    pub(crate) fn poll_closing(&self) -> Poll<()> {
        match self.closing.load(Relaxed) {
            true => Poll::Ready(()),
            false => Poll::Pending,
        }
    }

    pub(crate) fn is_arriving(&self) -> bool {
        self.arriving.load(Relaxed)
    }

    /// Put a connection that has a place at the end of the queue of idle
    /// ones, or take it out of that.
    fn set_idle(self: &Arc<Self>, places: &mut Places, is_idle: bool) {
        if let Standing::Place(key) = &mut self.state().standing {
            if let Some(key) = key.take() {
                places.idle.remove(&key);
            }
            if is_idle {
                let new = places.next_key();
                places.idle.insert(new, self.clone());
                *key = Some(new);
            }
        }
    }

    /// The client has done what it had begun, a TLS handshake for example, and
    /// owes the first request now (ngx_http_request.c:858).
    pub(crate) fn awaits_first_request(&self) {
        self.rests.store(true, Relaxed);
    }

    /// Only requests count from now on, not what is read (ngx_http_v2.c:622).
    pub(crate) fn speaks_http2(&self) {
        self.http2.store(true, Relaxed);
        self.is_new.store(false, Relaxed);
        self.rests.store(true, Relaxed);
    }

    /// A request head has arrived.
    pub(crate) fn request(self: &Arc<Self>, is_probe: bool, has_body: bool) -> Request {
        let places = &mut *self.limit.places();
        self.set_idle(places, false);
        let mut state = self.state();
        let has_place = match state.standing {
            Standing::Place(_) => true,
            // There was no place when it came. There may be one now.
            Standing::Extra(key) if !self.closing.load(Relaxed) => {
                let has_place = self.limit.take_place(places);
                if has_place {
                    places.extra.remove(&key);
                    state.standing = Standing::Place(None);
                } else {
                    self.tell(&self.closing);
                }
                has_place
            }
            Standing::Extra(_) | Standing::Gone => false,
        };
        state.requests += 1;
        self.is_new.store(false, Relaxed);
        self.rests.store(false, Relaxed);
        self.unread.store(!has_place && has_body, Relaxed);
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
        self.rests.store(state.requests == 0, Relaxed);
    }

    /// The connection has done all that it can do for now. When its last
    /// request is done, hyper writes the end of the answer, and only then does
    /// it pause.
    fn paused(self: &Arc<Self>) {
        if !self.rests.load(Relaxed) || self.blocked.load(Relaxed) {
            return;
        }
        let places = &mut *self.limit.places();
        let has_place = matches!(self.state().standing, Standing::Place(None));
        if has_place {
            self.set_idle(places, true);
            self.limit.publish(places);
        }
    }

    /// Ready once a connection that is to close was read on for long enough
    /// (`ngx_http_v2_lingering_close_handler`, ngx_http_v2.c:779). The time
    /// begins when it is told, so it also ends the wait for a client that is
    /// no longer there, and begins anew when a request is on its way still.
    fn poll_lingered(&self, lingering: &mut Option<Lingering>, cx: &mut Context<'_>) -> Poll<()> {
        if !self.closing.load(Relaxed) {
            return Poll::Pending;
        }
        if !self.rests.load(Relaxed) || self.blocked.load(Relaxed) {
            *lingering = None;
            return Poll::Pending;
        }
        let now = Instant::now();
        let has_heard = self.heard.swap(false, Relaxed);
        let lingering = lingering.get_or_insert_with(|| Lingering {
            until: now + LINGERING_TIME,
            timer: Box::pin(tokio::time::sleep(LINGERING_TIMEOUT)),
        });
        if has_heard {
            let next = (now + LINGERING_TIMEOUT).min(lingering.until);
            lingering.timer.as_mut().reset(next);
        }
        lingering.timer.as_mut().poll(cx)
    }
}

struct Lingering {
    until: Instant,
    timer: Pin<Box<Sleep>>,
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
    let mut lingering = None;
    let mut served = poll_fn(move |cx| {
        its.task().clone_from(cx.waker());
        let is_cut = its.cut.load(Relaxed);
        // One that is cut has its last turn, for the GOAWAY.
        let polled = served.as_mut().poll(cx);
        its.paused();
        if is_cut || its.poll_lingered(&mut lingering, cx).is_ready() {
            return Poll::Ready(());
        }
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
/// connection is free when its socket is closed.
pub(crate) struct Socket(Arc<Connection>);

impl Socket {
    pub(crate) fn connection(&self) -> &Arc<Connection> {
        &self.0
    }

    /// Something was read from the socket. The first of it ends the time in
    /// which a new connection is idle (ngx_http_request.c:515, and :778 for
    /// the TLS handshake).
    pub(crate) fn received(&self) {
        let connection = &self.0;
        connection.heard.store(true, Relaxed);
        if connection.is_new.load(Relaxed) {
            connection.rests.store(false, Relaxed);
            let places = &mut *connection.limit.places();
            connection.set_idle(places, false);
            connection.limit.publish(places);
        }
    }

    /// Whether the kernel had room for a write.
    pub(crate) fn wrote(&self, had_room: bool) {
        self.0.blocked.store(!had_room, Relaxed);
    }

    /// Whether to read on after the end is sent, until the client closes too,
    /// and throw away what comes. A socket that is closed while something from
    /// the client is on its way is reset, and that can cost the client the
    /// answer it was about to read. HTTP/2 always does (ngx_http_v2.c:703),
    /// HTTP/1.1 if the client may still be sending (ngx_http_request.c:2955).
    /// [`Connection::poll_lingered`] ends it.
    pub(crate) fn lingers(&self) -> bool {
        let connection = &self.0;
        connection.closing.load(Relaxed)
            && (connection.http2.load(Relaxed) || connection.unread.load(Relaxed))
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        let places = &mut *self.0.limit.places();
        places.leave(&mut self.0.state().standing);
        self.0.limit.publish(places);
    }
}

/// A request in progress, until the body of its answer is dropped. Over
/// HTTP/2, every piece of the body is as well.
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

    /// The client does not take the end of its answer, and nothing else may
    /// happen on the connection.
    pub(crate) fn give_up(self) {
        let connection = self.connection.clone();
        drop(self);
        if let Some(connection) = connection {
            connection.task().wake_by_ref();
        }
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
                workers = line.workers,
                limit = line.limit,
                open = line.open,
                idle_closed = line.over_limit[1],
                refused_503 = line.over_limit[0],
                closed_without_answer = line.over_limit[2],
                "proxy.max_connections_per_worker connections are not enough: idle ones are \
                 closed to make room, and requests are refused where none is idle; raise it if \
                 there is memory for it, or add a gateway"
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
    /// Those with something new.
    workers: String,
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
            workers: full.join(","),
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

    /// Busy, idle.
    fn open(numbers: &WorkerConnections) -> [u64; 2] {
        let now = numbers.read();
        [now.busy, now.idle]
    }

    fn request(socket: &Socket) -> Request {
        socket.connection().request(false, false)
    }

    /// A connection that was read once and had nothing to say.
    fn silent(limit: &Arc<ConnectionLimit>) -> Socket {
        let socket = limit.accept();
        socket.connection().paused();
        socket
    }

    fn busy(limit: &Arc<ConnectionLimit>) -> (Socket, Request) {
        let socket = limit.accept();
        let request = request(&socket);
        assert!(request.has_place);
        (socket, request)
    }

    /// Answer one request in full.
    fn answer(socket: &Socket) {
        assert!(request(socket).has_place);
        socket.connection().paused();
    }

    fn idle_http2(limit: &Arc<ConnectionLimit>) -> Socket {
        let socket = limit.accept();
        socket.connection().speaks_http2();
        answer(&socket);
        socket
    }

    fn told_to_close(socket: &Socket) -> bool {
        socket.connection().closing.load(Relaxed)
    }

    fn is_cut(socket: &Socket) -> bool {
        socket.connection().cut.load(Relaxed)
    }

    #[test]
    fn a_connection_takes_one_place_from_accept_to_close() {
        let (limit, numbers) = worker(2);
        let socket = limit.accept();
        let first = request(&socket);
        assert_eq!(open(&numbers), [1, 0]);
        socket.connection().paused();
        assert_eq!(open(&numbers), [1, 0], "a part of the answer is sent");
        drop(first);
        assert_eq!(open(&numbers), [1, 0], "the rest of it is not");
        socket.wrote(false);
        socket.connection().paused();
        assert_eq!(open(&numbers), [1, 0], "the kernel had no room for it");
        socket.wrote(true);
        socket.connection().paused();
        assert_eq!(open(&numbers), [0, 1]);
        answer(&socket);
        assert_eq!(open(&numbers), [0, 1]);
        drop(socket);
        assert_eq!(open(&numbers), [0, 0]);
    }

    #[test]
    fn a_new_connection_is_idle_while_its_client_says_nothing() {
        let (limit, numbers) = worker(2);
        let socket = limit.accept();
        assert_eq!(open(&numbers), [1, 0], "nobody has read from it");
        socket.connection().paused();
        assert_eq!(open(&numbers), [0, 1]);
        socket.received();
        socket.connection().paused();
        assert_eq!(open(&numbers), [1, 0], "a TLS handshake has begun");
        socket.connection().awaits_first_request();
        socket.connection().paused();
        assert_eq!(open(&numbers), [0, 1], "and is done");
        socket.received();
        assert_eq!(open(&numbers), [1, 0], "a request has begun");
        answer(&socket);
        assert_eq!(open(&numbers), [0, 1]);
        socket.received();
        socket.connection().paused();
        assert_eq!(
            open(&numbers),
            [0, 1],
            "the next one counts once it is whole"
        );
    }

    #[test]
    fn an_http2_connection_is_idle_without_a_request_whatever_else_it_sends() {
        let (limit, numbers) = worker(2);
        let socket = limit.accept();
        socket.received();
        socket.connection().speaks_http2();
        socket.connection().paused();
        assert_eq!(open(&numbers), [0, 1], "its preface has arrived");
        socket.received();
        socket.connection().paused();
        assert_eq!(open(&numbers), [0, 1], "a PING has");
    }

    #[test]
    fn all_requests_of_a_connection_share_its_place() {
        let (limit, numbers) = worker(1);
        let socket = limit.accept();
        let mut requests: Vec<_> = (0..100).map(|_| request(&socket)).collect();
        assert!(requests.iter().all(|request| request.has_place));
        assert_eq!(open(&numbers), [1, 0]);
        requests.truncate(1);
        socket.connection().paused();
        assert_eq!(open(&numbers), [1, 0], "one is in progress still");
        let other = limit.accept();
        assert!(
            !request(&other).has_place,
            "another connection needs its own"
        );
        assert!(request(&socket).has_place);
        requests.clear();
        socket.connection().paused();
        assert_eq!(open(&numbers), [0, 1]);

        // The connection can go before hyper has dropped its requests.
        let last = request(&socket);
        drop(socket);
        assert_eq!(open(&numbers), [0, 0]);
        drop(last);
        assert_eq!(open(&numbers), [0, 0]);
    }

    #[test]
    fn a_websocket_session_is_never_idle() {
        let (limit, numbers) = worker(1);
        let (socket, mut session) = busy(&limit);
        session.upgraded();
        drop(session);
        socket.connection().paused();
        assert_eq!(open(&numbers), [1, 0]);
        let next = limit.accept();
        assert!(!request(&next).has_place);
        drop(socket);
        assert_eq!(open(&numbers), [0, 0]);
    }

    /// The numbers of `ngx_drain_connections`.
    #[test]
    fn idle_connections_are_closed_as_nginx_does() {
        // Of 160 places, 10 are 1/16.
        for (idle, closed) in [(0, 0), (1, 1), (15, 1), (16, 2), (80, 10), (149, 18)] {
            let (limit, numbers) = worker(160);
            let _busy: Vec<_> = (0..149 - idle).map(|_| busy(&limit)).collect();
            let waiting: Vec<_> = (0..idle).map(|_| silent(&limit)).collect();
            let _first = busy(&limit);
            assert_eq!(numbers.read().idle_closed, 0, "11 places were free");
            let _next = busy(&limit);
            assert_eq!(numbers.read().idle_closed, closed);
            assert_eq!(numbers.read().open(), 151 - closed);
            // Those that have been idle longest.
            let cut: Vec<_> = waiting.iter().map(is_cut).collect();
            let expected: Vec<_> = (0..idle).map(|i| i < closed).collect();
            assert_eq!(cut, expected);
        }
        let (limit, numbers) = worker(1600);
        let _waiting: Vec<_> = (0..1500).map(|_| silent(&limit)).collect();
        let _next = busy(&limit);
        assert_eq!(numbers.read().idle_closed, 32);
    }

    #[test]
    fn the_connection_that_was_idle_longest_makes_room() {
        let (limit, numbers) = worker(4);
        let [first, second] = [(); 2].map(|()| limit.accept());
        let silent = silent(&limit);
        let (busy, _request) = busy(&limit);
        answer(&second);
        answer(&first);

        let _a = limit.accept();
        assert!(is_cut(&silent), "there is one queue for all");
        assert!(!is_cut(&second));
        let _b = limit.accept();
        assert!(is_cut(&second) && !is_cut(&first));
        let _c = limit.accept();
        assert!(is_cut(&first));
        assert!(!is_cut(&busy));
        assert_eq!(numbers.read().idle_closed, 3);
        assert_eq!(open(&numbers), [4, 0], "the new ones have the places");
    }

    #[test]
    fn an_http2_client_is_told_before_its_connection_is_closed() {
        // 4 free places are 1/16.
        let (limit, numbers) = worker(64);
        let _busy: Vec<_> = (0..58).map(|_| busy(&limit)).collect();
        let [first, second] = [(); 2].map(|()| idle_http2(&limit));
        let _a = busy(&limit);
        assert!(told_to_close(&first) && !told_to_close(&second));
        let _b = busy(&limit);
        assert!(told_to_close(&second));
        assert!(!is_cut(&first) && !is_cut(&second));
        assert_eq!(open(&numbers), [60, 2], "they keep their places for now");
        assert_eq!(numbers.read().idle_closed, 2);

        // It has been idle longest still, and is chosen again.
        let _c = busy(&limit);
        assert!(is_cut(&first) && !is_cut(&second));
        assert_eq!(open(&numbers), [61, 1]);
        drop(first);
        assert_eq!(
            open(&numbers),
            [61, 1],
            "its place was not its own any more"
        );

        // A request that was on its way is served as any other.
        let crossing = request(&second);
        assert!(crossing.has_place);
        let _the_last_places = [busy(&limit), busy(&limit)];
        let none_left = limit.accept();
        assert!(!request(&none_left).has_place);
        assert!(!is_cut(&second));
        drop(crossing);
        second.connection().paused();
        assert_eq!(open(&numbers), [63, 1]);
        let _d = busy(&limit);
        assert!(is_cut(&second));
        assert_eq!(numbers.read().idle_closed, 2, "each counts once");
    }

    #[test]
    fn an_http2_connection_is_closed_at_once_when_no_place_is_free() {
        let (limit, numbers) = worker(2);
        let [first, second] = [(); 2].map(|()| idle_http2(&limit));
        let _new = busy(&limit);
        assert!(told_to_close(&first) && is_cut(&first));
        assert!(!told_to_close(&second));
        assert_eq!(open(&numbers), [1, 1]);
        assert_eq!(numbers.read().idle_closed, 1);
    }

    #[test]
    fn a_connection_that_came_too_early_gets_the_place_that_is_free_later() {
        let (limit, numbers) = worker(1);
        let (busy, _request) = busy(&limit);
        let waiting = silent(&limit);
        assert_eq!(limit.places().extra.len(), 1);
        drop(busy);
        assert_eq!(open(&numbers), [0, 0]);
        assert!(request(&waiting).has_place);
        assert_eq!(open(&numbers), [1, 0]);
        assert_eq!(limit.places().extra.len(), 0);
    }

    #[test]
    fn every_request_without_a_place_is_refused() {
        let (limit, numbers) = worker(1);
        let (busy, in_progress) = busy(&limit);
        let newest = limit.accept();
        assert!(!told_to_close(&newest));
        for _ in 0..2 {
            let refused = request(&newest);
            assert!(!refused.has_place && refused.over_limit().is_some());
            assert!(told_to_close(&newest) && !is_cut(&newest));
        }
        assert!(in_progress.over_limit().is_none());

        // It has been told to close, and does not come back.
        drop(busy);
        assert!(!request(&newest).has_place);
        assert_eq!(open(&numbers), [0, 0]);
        drop(newest);
        assert_eq!(limit.places().extra.len(), 0);
    }

    #[test]
    fn a_connection_that_closes_is_read_on_where_its_client_may_be_sending() {
        let (limit, _) = worker(2);
        let http2 = idle_http2(&limit);
        let http1 = silent(&limit);
        assert!(!http2.lingers() && !http1.lingers());
        let _new = [busy(&limit), busy(&limit)];
        assert!(told_to_close(&http2) && http2.lingers());
        assert!(told_to_close(&http1) && !http1.lingers());

        for has_body in [true, false] {
            let refused = limit.accept();
            drop(refused.connection().request(false, has_body));
            assert_eq!(refused.lingers(), has_body);
        }
    }

    #[test]
    fn the_extra_places_go_to_the_newest() {
        let (limit, numbers) = worker(1);
        let (_busy, _request) = busy(&limit);
        let mut waiting: Vec<_> = (0..EXTRA_PLACES).map(|_| silent(&limit)).collect();
        assert!(!is_cut(&waiting[0]));
        let probe = limit.accept();
        assert!(is_cut(&waiting[0]));
        assert!(!is_cut(&waiting[1]) && !is_cut(&probe));
        assert_eq!(numbers.read().closed_without_answer, 1);

        waiting.remove(1);
        let _in_its_place = limit.accept();
        assert!(!is_cut(&waiting[1]));

        drop(request(&waiting[1]));
        let _next = limit.accept();
        assert!(is_cut(&waiting[1]));
        assert_eq!(numbers.read().closed_without_answer, 1, "it had its 503");
        assert_eq!(numbers.read().idle_closed, 0);
    }

    /// How long a connection lasts after it is told to close, when `talks` is
    /// called for it each second.
    async fn lingers_for(talks: impl Fn(u64, &Socket)) -> Duration {
        let (limit, _) = worker(1);
        let socket = Arc::new(idle_http2(&limit));
        let connection = socket.connection().clone();
        let its = socket.clone();
        let served = Box::pin(async move {
            let _socket = its;
            std::future::pending().await
        });
        // Or it would go on as a task of its own.
        connection.arriving.store(true, Relaxed);
        let started = Instant::now();
        let mut served = std::pin::pin!(arrive(connection.clone(), served));
        connection.tell(&connection.closing);
        for second in 0..100 {
            talks(second, &socket);
            connection.task().wake_by_ref();
            let step = Duration::from_secs(1);
            if tokio::time::timeout(step, &mut served).await.is_ok() {
                break;
            }
        }
        started.elapsed()
    }

    /// `lingering_timeout` and `lingering_time`.
    #[tokio::test(start_paused = true)]
    async fn a_connection_that_closes_is_read_on_as_long_as_in_nginx() {
        let within = |time: Duration, seconds| time.as_secs_f64().round() as u64 == seconds;
        let silent = lingers_for(|_, _| {}).await;
        assert!(within(silent, 5), "{silent:?}");
        let talks = lingers_for(|_, socket| socket.received()).await;
        assert!(within(talks, 30), "{talks:?}");
        let stops = lingers_for(|second, socket| {
            if second <= 10 {
                socket.received();
            }
        })
        .await;
        assert!(within(stops, 15), "{stops:?}");

        // Not while a request that has crossed the notice is in progress.
        let crossing = Mutex::new(None);
        let serves = lingers_for(|second, socket| match second {
            2 => *crossing.lock().unwrap() = Some(socket.connection().request(true, false)),
            60 => drop(crossing.lock().unwrap().take()),
            _ => {}
        })
        .await;
        assert!(within(serves, 65), "{serves:?}");
    }

    #[tokio::test(flavor = "local")]
    async fn a_connection_ends_when_it_is_cut() {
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
            limit.cut(&mut limit.places(), &connection);
            assert_eq!(limit.places().used, 0);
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
                let _request = socket.connection().request(is_probe, false);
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
        workers[0].set_open(1, 5);
        workers[1].set_open(100, 0);
        workers[1].count_refused();
        let line = due(1).expect("the first event is told at once");
        assert_eq!((line.workers.as_str(), line.limit), ("1", 100));
        assert_eq!((line.open, line.over_limit), (106, [1, 0, 0]));

        workers[0].count_idle_closed();
        workers[1].count_refused();
        workers[1].count_refused();
        workers[1].count_closed_without_answer();
        assert_eq!(due(60), None);
        let line = due(61).expect("a minute later");
        assert_eq!(line.workers, "0,1");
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
