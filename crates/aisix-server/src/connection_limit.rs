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
//! If all are taken even so, the new connection is closed at once: nothing is
//! read from it and nothing sent (`ngx_event_accept`, ngx_event_accept.c:142).
//!
//! One thing is not as in NGINX: from its second request on, an HTTP/1.1
//! connection is idle until it has sent a whole request head. In NGINX the
//! first byte ends that, and the head has 60 seconds to follow. Here nothing
//! bounds it by default (`idle_timeout_secs`), so one byte would hold a place
//! for good.
//!
//! Every worker has a limit of its own, and everything here happens on the
//! worker's thread. The locks only make the types shareable; nobody waits
//! for them.

use std::collections::BTreeMap;
use std::future::{poll_fn, Future};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Poll, Waker};
use std::time::Duration;

use aisix_obs::connections::{ConnectionReading, WorkerConnections};
use tokio::time::Instant;

/// How often the log says that a worker was full, at most.
const REPORT_INTERVAL: Duration = Duration::from_secs(60);

/// One worker's places.
pub(crate) struct ConnectionLimit {
    max: usize,
    places: Mutex<Places>,
    numbers: Arc<WorkerConnections>,
}

#[derive(Default)]
struct Places {
    /// Places taken, never more than the limit.
    used: usize,
    /// Connections with nothing in progress. One that is closing stays in the
    /// queue, at its end. The keys grow, so the first has been idle longest.
    idle: BTreeMap<u64, Arc<Connection>>,
    last_key: u64,
}

impl Places {
    /// Give the connection's place back.
    fn leave(&mut self, standing: &mut Standing) {
        if let Standing::Place(idle) = std::mem::replace(standing, Standing::Gone) {
            self.used -= 1;
            idle.and_then(|key| self.idle.remove(&key));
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
    /// Wakes the task that serves the connection, for when it is to close.
    task: Mutex<Waker>,
}

struct State {
    standing: Standing,
    /// Requests that have begun and are not answered yet.
    requests: usize,
}

#[derive(Clone, Copy)]
enum Standing {
    /// It has a place, and a key in the queue while it is idle.
    Place(Option<u64>),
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

    /// Take a new connection in, or none if every place is taken. It lasts as
    /// long as the [`Socket`], which belongs into whatever owns the accepted
    /// socket.
    ///
    /// It is idle once it was read and had nothing to say
    /// (ngx_http_request.c:432), and not before: the accept loop takes in all
    /// connections that wait, before it reads from any of them.
    pub(crate) fn accept(self: &Arc<Self>) -> Option<Socket> {
        let places = &mut *self.places();
        self.drain(places);
        let has_place = places.used < self.max;
        if has_place {
            places.used += 1;
        } else {
            self.numbers.count_rejected();
        }
        self.publish(places);
        has_place.then(|| {
            Socket(Arc::new(Connection {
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
                task: Mutex::new(Waker::noop().clone()),
            }))
        })
    }

    fn places(&self) -> MutexGuard<'_, Places> {
        self.places.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn publish(&self, places: &Places) {
        let idle = places.idle.len();
        self.numbers.set_open(places.used - idle, idle);
    }

    /// Close idle connections when few places are free
    /// (`ngx_drain_connections`, ngx_connection.c:1377): 1/8 of them, 1 at
    /// least and 32 at most, those first that have been idle longest.
    ///
    /// HTTP/1.1 has no way to say it, so the connection is closed on the spot
    /// (`ngx_http_keepalive_handler`). An HTTP/2 client is told with GOAWAY,
    /// and the connection keeps its place until the client has closed it too
    /// (`ngx_http_v2_finalize_connection`). It is closed on the spot when it
    /// is chosen again, and at once if no place is free otherwise, which the
    /// client is not told.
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
            // Whoever has had no answer yet is turned away, as with a full
            // worker. Its request may well be on its way.
            if connection.is_new.load(Relaxed) {
                self.numbers.count_rejected();
            } else if !is_told {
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
    /// [`serve`] sees to it that this is asked again then.
    pub(crate) fn poll_closing(&self) -> Poll<()> {
        match self.closing.load(Relaxed) {
            true => Poll::Ready(()),
            false => Poll::Pending,
        }
    }

    /// Put a connection that has a place at the end of the queue of idle
    /// ones, or take it out of that.
    fn set_idle(self: &Arc<Self>, places: &mut Places, is_idle: bool) {
        if let Standing::Place(key) = &mut self.state().standing {
            if let Some(key) = key.take() {
                places.idle.remove(&key);
            }
            if is_idle {
                places.last_key += 1;
                places.idle.insert(places.last_key, self.clone());
                *key = Some(places.last_key);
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
    pub(crate) fn request(self: &Arc<Self>) -> Request {
        let places = &mut *self.limit.places();
        self.set_idle(places, false);
        self.state().requests += 1;
        self.is_new.store(false, Relaxed);
        self.rests.store(false, Relaxed);
        self.limit.publish(places);
        Request(Some(self.clone()))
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
}

/// Serve a connection, whose limit has to know when it pauses. `served` is
/// all that it does.
pub(crate) fn serve(
    connection: Arc<Connection>,
    served: impl Future<Output = ()> + Send,
) -> impl Future<Output = ()> + Send {
    let mut served = Box::pin(served);
    poll_fn(move |cx| {
        connection.task().clone_from(cx.waker());
        // Nothing is read any more: a request must not begin that gets no answer.
        if connection.cut.load(Relaxed) {
            return Poll::Ready(());
        }
        let polled = served.as_mut().poll(cx);
        connection.paused();
        polled
    })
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
    /// the TLS handshake). Over HTTP/2, whatever comes puts an idle connection
    /// back to the end of the queue (ngx_http_v2.c:625).
    pub(crate) fn received(&self) {
        let connection = &self.0;
        let is_new = connection.is_new.load(Relaxed);
        if is_new {
            connection.rests.store(false, Relaxed);
        }
        if is_new || connection.http2.load(Relaxed) {
            let places = &mut *connection.limit.places();
            connection.set_idle(places, false);
            connection.limit.publish(places);
        }
    }

    /// Whether the kernel had room for a write.
    pub(crate) fn wrote(&self, had_room: bool) {
        self.0.blocked.store(!had_room, Relaxed);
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
/// HTTP/2, every piece of the body is as well. It holds nothing once the
/// connection is a WebSocket session: that is its last request, and lasts until
/// the socket closes.
pub(crate) struct Request(Option<Arc<Connection>>);

impl Request {
    pub(crate) fn upgraded(&mut self) {
        self.0 = None;
    }

    /// The client does not take the end of its answer, and nothing else may
    /// happen on the connection.
    pub(crate) fn give_up(self) {
        let connection = self.0.clone();
        drop(self);
        if let Some(connection) = connection {
            connection.task().wake_by_ref();
        }
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        if let Some(connection) = &self.0 {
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
    let files = max_per_worker.saturating_mul(2).saturating_mul(workers);
    u64::try_from(files).unwrap_or(u64::MAX)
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
                idle_closed = line.over_limit[0],
                rejected = line.over_limit[1],
                "proxy.max_connections_per_worker connections are not enough: idle ones are \
                 closed to make room, and new ones are rejected; raise it if there is \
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
    said: Vec<[u64; 2]>,
}

#[derive(Debug, PartialEq)]
struct Line {
    /// Those with something new.
    workers: String,
    limit: u64,
    /// Connections open on all workers.
    open: u64,
    /// In the order of [`ConnectionReading::over_limit`].
    over_limit: [u64; 2],
}

impl Report {
    fn due(&mut self, workers: &[ConnectionReading], now: Instant) -> Option<Line> {
        if self.at.is_some_and(|at| now < at + REPORT_INTERVAL) {
            return None;
        }
        self.said.resize(workers.len(), [0; 2]);
        let mut over_limit = [0; 2];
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
        socket.connection().request()
    }

    fn accept(limit: &Arc<ConnectionLimit>) -> Socket {
        limit.accept().expect("a place")
    }

    /// A connection that was read once and had nothing to say.
    fn silent(limit: &Arc<ConnectionLimit>) -> Socket {
        let socket = accept(limit);
        socket.connection().paused();
        socket
    }

    fn busy(limit: &Arc<ConnectionLimit>) -> (Socket, Request) {
        let socket = accept(limit);
        let request = request(&socket);
        (socket, request)
    }

    /// Answer one request in full.
    fn answer(socket: &Socket) {
        drop(request(socket));
        socket.connection().paused();
    }

    /// A connection that waits for its next request.
    fn kept_alive(limit: &Arc<ConnectionLimit>) -> Socket {
        let socket = accept(limit);
        answer(&socket);
        socket
    }

    fn idle_http2(limit: &Arc<ConnectionLimit>) -> Socket {
        let socket = accept(limit);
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
        let socket = accept(&limit);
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
        let socket = accept(&limit);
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
        let socket = accept(&limit);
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
        let socket = accept(&limit);
        let mut requests: Vec<_> = (0..100).map(|_| request(&socket)).collect();
        assert_eq!(open(&numbers), [1, 0]);
        requests.truncate(1);
        socket.connection().paused();
        assert_eq!(open(&numbers), [1, 0], "one is in progress still");
        assert!(limit.accept().is_none(), "another needs its own");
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
        assert!(limit.accept().is_none());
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
            let waiting: Vec<_> = (0..idle).map(|_| kept_alive(&limit)).collect();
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
        let _waiting: Vec<_> = (0..1500).map(|_| kept_alive(&limit)).collect();
        let _next = busy(&limit);
        assert_eq!(numbers.read().idle_closed, 32);
    }

    #[test]
    fn the_connection_that_was_idle_longest_makes_room() {
        let (limit, numbers) = worker(4);
        let [first, second] = [(); 2].map(|()| accept(&limit));
        let silent = silent(&limit);
        let (busy, _request) = busy(&limit);
        answer(&second);
        answer(&first);

        let _a = accept(&limit);
        assert!(is_cut(&silent), "there is one queue for all");
        assert!(!is_cut(&second));
        let _b = accept(&limit);
        assert!(is_cut(&second) && !is_cut(&first));
        let _c = accept(&limit);
        assert!(is_cut(&first));
        assert!(!is_cut(&busy));
        let now = numbers.read();
        assert_eq!((now.idle_closed, now.rejected), (2, 1), "one was new");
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
        let _the_last_places = [busy(&limit), busy(&limit)];
        assert!(limit.accept().is_none());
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
    fn a_new_connection_is_rejected_when_every_place_is_busy() {
        let (limit, numbers) = worker(2);
        let [first, _second] = [(); 2].map(|()| busy(&limit));
        for _ in 0..3 {
            assert!(limit.accept().is_none());
        }
        let now = numbers.read();
        assert_eq!((now.rejected, now.idle_closed), (3, 0));
        assert_eq!(open(&numbers), [2, 0], "it takes no place");
        drop(first);
        let _new = accept(&limit);
        assert_eq!(open(&numbers), [2, 0]);
        assert_eq!(numbers.read().rejected, 3);
    }

    /// Whatever comes makes it the last in the queue again.
    #[test]
    fn an_http2_client_that_sends_a_ping_was_not_idle_longest() {
        let (limit, _) = worker(2);
        let [first, second] = [(); 2].map(|()| idle_http2(&limit));
        first.received();
        first.connection().paused();
        let _new = busy(&limit);
        assert!(is_cut(&second) && !told_to_close(&first));
    }

    #[tokio::test]
    async fn a_connection_ends_when_it_is_cut() {
        for is_http2 in [false, true] {
            let (limit, _) = worker(1);
            let socket = accept(&limit);
            let connection = socket.connection().clone();
            if is_http2 {
                connection.speaks_http2();
            }
            tokio::spawn(serve(connection.clone(), async move {
                let _socket = socket;
                std::future::pending().await
            }));
            tokio::task::yield_now().await;
            assert_eq!(limit.places().used, 1);
            limit.cut(&mut limit.places(), &connection);
            assert_eq!(limit.places().used, 0);
            tokio::task::yield_now().await;
            assert_eq!(Arc::strong_count(&connection), 1, "the socket is closed");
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
        workers[1].count_rejected();
        let line = due(1).expect("the first event is told at once");
        assert_eq!((line.workers.as_str(), line.limit), ("1", 100));
        assert_eq!((line.open, line.over_limit), (106, [0, 1]));

        workers[0].count_idle_closed();
        workers[1].count_rejected();
        workers[1].count_rejected();
        assert_eq!(due(60), None);
        let line = due(61).expect("a minute later");
        assert_eq!(line.workers, "0,1");
        assert_eq!(line.over_limit, [1, 2], "only what is new");
        assert_eq!(due(200), None);
        workers[0].count_rejected();
        assert!(due(201).is_some(), "quiet before, so told at once");
    }

    #[cfg(unix)]
    #[test]
    fn a_connection_needs_two_files() {
        assert_eq!(files_needed(2048, 1), 4096);
        assert_eq!(files_needed(100, 4), 800);
        assert_eq!(files_needed(usize::MAX, 2), u64::MAX);
    }
}
