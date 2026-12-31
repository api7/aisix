//! How many connections and requests in progress one proxy worker holds
//! (`proxy.max_connections_per_worker`), and what happens to the rest.
//!
//! A worker has a fixed number of places. Every request in progress takes
//! one, until the last byte of its answer is sent, and so does every
//! connection without a request. An HTTP/1.1 connection therefore always
//! takes one, and an HTTP/2 connection as many as it has requests in
//! progress, one at the least.
//!
//! When the places are all taken, the connection that has waited longest
//! without a request is closed, and its place goes to whoever came. If no
//! connection waits, the request is answered with 503. The answers that no
//! place is left for (503s, and the health probes, which are always
//! answered) and the connections being closed use [`EXTRA_PLACES`] instead,
//! each for a few seconds.
//!
//! A client can send a request at the moment its connection is closed. Such
//! a request is lost, and the client's library sends it again or reports a
//! broken connection. So a closed connection is read on for a while
//! ([`Watched`]): whatever still arrives is a request that was lost, and is
//! counted.
//!
//! A worker without a free moment gets around to each of its requests only
//! every few seconds, when thousands are in progress. A client that is to
//! hear 503, or a health probe, cannot wait for that. So a new connection is
//! served ahead of the requests in progress ([`Arriving`]), and joins them
//! once it has a request that gets a place.
//!
//! Every worker has a limit of its own, and everything here happens on the
//! worker's thread. The locks only make the types shareable; nobody waits
//! for them.

use std::collections::BTreeMap;
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use aisix_obs::connections::{ConnectionReading, WorkerConnections};
use aisix_obs::memory::LocalTask;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::sync::watch;
use tokio::time::{Instant, Sleep};

use crate::Downstream;

/// The places a worker has beside its limit.
pub(crate) const EXTRA_PLACES: usize = 256;

/// How long an extra place may be held for one thing: a request head to
/// arrive, a refused request to be read, its answer to be taken, a closed
/// connection to end or to be watched. An HTTP/2 connection ends once its
/// client has taken the last answers, and has as long again each time the
/// client took some of them.
pub(crate) const EXTRA_PLACE_TIME: Duration = Duration::from_secs(5);

/// How long a new connection has for its first request head before it counts
/// as waiting. A TLS client that is 300 ms away needs half a second.
const FIRST_REQUEST_GRACE: Duration = Duration::from_secs(1);

/// How often the log says that a worker was full, at most.
const REPORT_INTERVAL: Duration = Duration::from_secs(60);

/// One worker's places.
pub(crate) struct ConnectionLimit {
    max: usize,
    places: Mutex<Places>,
    numbers: Arc<WorkerConnections>,
}

/// Each queue and map is in the order of arrival: the first one has been
/// there longest.
#[derive(Default)]
struct Places {
    /// Places taken, never more than the limit.
    used: usize,
    /// Connections that have answered every request so far.
    idle: Queue,
    /// Connections without a first request.
    new: Queue,
    extra: BTreeMap<u64, Extra>,
    /// Closed connections that are read on. They use extra places too, but
    /// give way to everything else.
    watched: BTreeMap<u64, Arc<Connection>>,
    last_key: u64,
}

/// Connections that wait for a request, linked in the order in which they
/// began to. Every request takes its connection out and puts it back at the
/// end, so neither may cost more with many connections.
#[derive(Default)]
struct Queue {
    slots: Vec<Waiting>,
    free: Vec<usize>,
    first: Option<usize>,
    last: Option<usize>,
}

struct Waiting {
    /// `None` while the slot is free.
    connection: Option<Arc<Connection>>,
    key: u64,
    before: Option<usize>,
    after: Option<usize>,
}

impl Queue {
    fn len(&self) -> usize {
        self.slots.len() - self.free.len()
    }

    /// Returns the slot, by which the connection is taken out again.
    fn push(&mut self, key: u64, connection: Arc<Connection>) -> usize {
        let waiting = Waiting {
            connection: Some(connection),
            key,
            before: self.last,
            after: None,
        };
        let slot = match self.free.pop() {
            Some(slot) => {
                self.slots[slot] = waiting;
                slot
            }
            None => {
                self.slots.push(waiting);
                self.slots.len() - 1
            }
        };
        match self.last.replace(slot) {
            Some(last) => self.slots[last].after = Some(slot),
            None => self.first = Some(slot),
        }
        slot
    }

    fn remove(&mut self, slot: usize) -> Option<Arc<Connection>> {
        let waiting = &mut self.slots[slot];
        let connection = waiting.connection.take()?;
        let (before, after) = (waiting.before, waiting.after);
        match before {
            Some(before) => self.slots[before].after = after,
            None => self.first = after,
        }
        match after {
            Some(after) => self.slots[after].before = before,
            None => self.last = before,
        }
        self.free.push(slot);
        Some(connection)
    }

    fn first(&self) -> Option<&Waiting> {
        Some(&self.slots[self.first?])
    }

    fn pop_first(&mut self) -> Option<Arc<Connection>> {
        self.remove(self.first?)
    }
}

/// Who holds an extra place.
enum Extra {
    Connection(Arc<Connection>),
    /// A refused request of an HTTP/2 connection. It is told here that it has
    /// lost its place.
    Stream(Arc<watch::Sender<bool>>),
}

impl Places {
    fn next_key(&mut self) -> u64 {
        self.last_key += 1;
        self.last_key
    }

    fn extra_place_left(&self) -> bool {
        self.extra.len() + self.watched.len() < EXTRA_PLACES
    }

    /// Give up on the connection that has been read on longest.
    fn stop_watching_one(&mut self) -> bool {
        let Some((_, oldest)) = self.watched.pop_first() else {
            return false;
        };
        oldest.state().drop_now(&oldest);
        true
    }
}

/// One accepted connection.
pub(crate) struct Connection {
    limit: Arc<ConnectionLimit>,
    accepted: Instant,
    state: Mutex<State>,
    /// The answer to an HTTP/1.1 request is complete, but not yet handed to
    /// the kernel in full.
    flushing: AtomicBool,
    /// Bytes arrived since the last request began: a part of the next one.
    partial_request: AtomicBool,
    /// The connection is to close, once whatever it has begun is done.
    told_to_close: AtomicBool,
    /// Tells [`Served`] to look at the state again.
    changed: AtomicBool,
    /// Served ahead of the requests in progress, see [`Arriving`].
    ahead: AtomicBool,
    /// Has had a request that is to wait for its turn like all others.
    has_work: AtomicBool,
    /// A request that may become a WebSocket session came before the
    /// connection could close, which waits for its answer.
    upgrading: AtomicBool,
    /// Bytes written to the socket.
    written: AtomicU64,
    /// The socket, for as long as it is open.
    socket: AtomicI32,
}

struct State {
    standing: Standing,
    /// The version, once HTTP is spoken.
    version: Option<Downstream>,
    /// Requests in progress that have a place.
    requests: usize,
    /// Requests in progress that have none, and are being refused.
    refused: usize,
    had_request: bool,
    /// Over HTTP/1.1, a request was refused. The 503 says that the connection
    /// closes, so the client sends no other request that could be lost.
    last_refused: bool,
    /// The connection has been told to close, to make room.
    closing: bool,
    /// The connection has become a WebSocket session, which is its last
    /// request and lasts until the socket closes.
    upgraded: bool,
    socket_open: bool,
    /// When the extra place has been held long enough.
    due: Instant,
    /// What the client had taken when that was set.
    taken: u64,
    /// Wakes the task that serves the connection.
    task: Option<Waker>,
}

/// Where a connection stands, with its slot in the queue or its key in the
/// map that it is in.
#[derive(Clone, Copy)]
enum Standing {
    /// Has a place, and no request yet.
    New(usize),
    /// Has a place, and answered its last request.
    Idle(usize),
    /// Has a place for every request in progress, or one place while the
    /// last answer is being flushed.
    InUse,
    /// Has an extra place.
    Extra(u64),
    /// Closed, and read on.
    Watched(u64),
    /// To be dropped on the spot.
    Dropped,
}

impl State {
    fn drop_now(&mut self, connection: &Connection) {
        self.standing = Standing::Dropped;
        self.tell(connection);
    }

    fn hold_extra_place(&mut self, key: u64, connection: &Connection) {
        self.standing = Standing::Extra(key);
        self.due = Instant::now() + EXTRA_PLACE_TIME;
        if self.ends_its_answers() {
            self.taken = connection.taken();
        }
        self.tell(connection);
    }

    /// Whether answers may still be on their way that were in progress no
    /// more: over HTTP/2 those are complete once they are handed over to be
    /// sent, which waits for the client.
    fn ends_its_answers(&self) -> bool {
        self.closing && self.version == Some(Downstream::Http2)
    }

    /// Have the connection's task look at what has changed.
    fn tell(&self, connection: &Connection) {
        connection.changed.store(true, Relaxed);
        if let Some(task) = &self.task {
            task.wake_by_ref();
        }
    }
}

impl ConnectionLimit {
    pub(crate) fn new(max: usize, numbers: Arc<WorkerConnections>) -> Arc<Self> {
        Arc::new(Self {
            max,
            places: Mutex::new(Places::default()),
            numbers,
        })
    }

    /// Take a new connection in. It lives as long as the [`Socket`], which
    /// belongs into whatever owns the accepted socket.
    pub(crate) fn accept(self: &Arc<Self>) -> Socket {
        let now = Instant::now();
        let connection = Arc::new(Connection {
            limit: self.clone(),
            accepted: now,
            state: Mutex::new(State {
                standing: Standing::Dropped,
                version: None,
                requests: 0,
                refused: 0,
                had_request: false,
                last_refused: false,
                closing: false,
                upgraded: false,
                socket_open: true,
                due: now,
                taken: 0,
                task: None,
            }),
            flushing: AtomicBool::new(false),
            partial_request: AtomicBool::new(false),
            told_to_close: AtomicBool::new(false),
            changed: AtomicBool::new(false),
            ahead: AtomicBool::new(false),
            has_work: AtomicBool::new(false),
            upgrading: AtomicBool::new(false),
            written: AtomicU64::new(0),
            socket: AtomicI32::new(-1),
        });
        let places = &mut *self.places();
        if self.take_place(places) {
            let key = places.next_key();
            let slot = places.new.push(key, connection.clone());
            connection.state().standing = Standing::New(slot);
        } else {
            let key = self.enter_extra(places, Extra::Connection(connection.clone()));
            connection.state().hold_extra_place(key, &connection);
        }
        self.publish(places);
        Socket(connection)
    }

    fn places(&self) -> MutexGuard<'_, Places> {
        self.places.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn publish(&self, places: &Places) {
        let (idle, new) = (places.idle.len(), places.new.len());
        self.numbers
            .set_places(places.used.saturating_sub(idle + new), idle, new);
    }

    /// A place that is free, or that a waiting connection gives up.
    fn take_place(&self, places: &mut Places) -> bool {
        if places.used < self.max {
            places.used += 1;
            return true;
        }
        self.close_longest_waiting(places)
    }

    /// Close the connection that has waited longest without a request, and
    /// leave its place to the caller. False if none waits.
    fn close_longest_waiting(&self, places: &mut Places) -> bool {
        let had_its_time = |new: &&Waiting| {
            let accepted = new.connection.as_ref().map(|new| new.accepted);
            accepted.is_some_and(|accepted| accepted.elapsed() >= FIRST_REQUEST_GRACE)
        };
        let new = places.new.first().filter(had_its_time).map(|new| new.key);
        let idle = places.idle.first().map(|idle| idle.key);
        let waiting = match (new, idle) {
            (Some(new), Some(idle)) if idle < new => places.idle.pop_first(),
            (Some(_), _) => places.new.pop_first(),
            (None, _) => places.idle.pop_first(),
        };
        let Some(connection) = waiting else {
            return false;
        };
        self.numbers.count_idle_closed();
        let speaks_http = {
            let mut state = connection.state();
            state.closing = true;
            if state.version.is_none() {
                state.drop_now(&connection);
            }
            state.version.is_some()
        };
        if speaks_http {
            let key = self.enter_extra(places, Extra::Connection(connection.clone()));
            connection.told_to_close.store(true, Relaxed);
            connection.state().hold_extra_place(key, &connection);
        }
        true
    }

    /// Give `who` an extra place. If none is left, whoever has held one
    /// longest loses it. Connections that may still be sending answers are
    /// spared as long as they hold no more than half of the places: a client
    /// can keep such a one going for as long as it likes.
    fn enter_extra(&self, places: &mut Places, who: Extra) -> u64 {
        if !places.extra_place_left() && !places.stop_watching_one() {
            let ends_its_answers = |extra: &Extra| match extra {
                Extra::Connection(connection) => connection.state().ends_its_answers(),
                Extra::Stream(_) => false,
            };
            let extras = places.extra.values();
            let ending = extras.filter(|extra| ends_its_answers(extra)).count();
            let one_of_these_goes = ending > EXTRA_PLACES / 2;
            let mut extras = places.extra.iter();
            let first = extras.find(|(_, extra)| ends_its_answers(extra) == one_of_these_goes);
            let first = first.map(|(key, _)| *key);
            match first.and_then(|key| places.extra.remove_entry(&key)) {
                Some((_, Extra::Connection(oldest))) => {
                    let mut state = oldest.state();
                    if !state.closing {
                        self.numbers.count_closed_without_answer();
                    }
                    state.drop_now(&oldest);
                }
                Some((_, Extra::Stream(place_lost))) => drop(place_lost.send_replace(true)),
                None => {}
            }
        }
        let key = places.next_key();
        places.extra.insert(key, who);
        key
    }
}

impl Connection {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// HTTP is spoken from here on, so the connection can be closed in the
    /// way its version has for it.
    pub(crate) fn speaks(&self, version: Downstream) {
        self.state().version = Some(version);
    }

    /// Whether the connection is to close, once whatever it has begun is
    /// done. [`Served`] is polled when it is told.
    pub(crate) fn is_told_to_close(&self) -> bool {
        self.told_to_close.load(Relaxed) && !self.upgrading.load(Relaxed)
    }

    /// The request that begins may become a WebSocket session. An answer
    /// that says so cannot say as well that the connection is to close.
    pub(crate) fn may_upgrade(&self) {
        self.upgrading.store(true, Relaxed);
    }

    /// Bytes the client has taken of what was written to the socket.
    fn taken(&self) -> u64 {
        let waiting = crate::downstream_io::unacknowledged(self.socket.load(Relaxed));
        self.written.load(Relaxed).saturating_sub(waiting)
    }

    /// Whether the connection is served ahead of the requests in progress, and
    /// all it has been asked so far is too.
    pub(crate) fn is_ahead(&self) -> bool {
        self.ahead.load(Relaxed) && !self.has_work.load(Relaxed)
    }

    /// A request with a place begins, other than a health probe. From here on
    /// the connection is not served ahead of others.
    pub(crate) fn work_begins(&self) {
        if self.ahead.load(Relaxed) {
            self.has_work.store(true, Relaxed);
        }
    }

    /// The connection has held its extra place long enough.
    fn extra_place_is_due(self: &Arc<Self>) {
        let limit = &self.limit;
        let places = &mut *limit.places();
        let mut state = self.state();
        let Standing::Extra(key) = state.standing else {
            return;
        };
        if state.refused > 0 || Instant::now() < state.due {
            return;
        }
        if !state.closing {
            if places.used < limit.max {
                places.extra.remove(&key);
                places.used += 1;
                let key = places.next_key();
                state.standing = if state.had_request {
                    Standing::Idle(places.idle.push(key, self.clone()))
                } else {
                    Standing::New(places.new.push(key, self.clone()))
                };
                limit.publish(places);
                return;
            }
            state.closing = true;
            limit.numbers.count_idle_closed();
            if state.version == Some(Downstream::Http2) {
                self.told_to_close.store(true, Relaxed);
                state.hold_extra_place(key, self);
                return;
            }
        } else if state.ends_its_answers() && self.taken() != state.taken {
            state.hold_extra_place(key, self);
            return;
        }
        places.extra.remove(&key);
        state.drop_now(self);
    }

    /// A request head has arrived.
    pub(crate) fn request(self: &Arc<Self>) -> Request {
        let limit = &self.limit;
        let places = &mut *limit.places();
        let mut state = self.state();
        self.partial_request.store(false, Relaxed);
        self.flushing.store(false, Relaxed);
        state.had_request = true;
        let has_place = match state.standing {
            Standing::New(slot) => places.new.remove(slot).is_some(),
            Standing::Idle(slot) => places.idle.remove(slot).is_some(),
            // The next request, before the last answer was flushed.
            Standing::InUse if state.requests == 0 => true,
            Standing::InUse => limit.take_place(places),
            // A request that crosses the closing of its connection is no
            // exception.
            Standing::Extra(key) => {
                // Out of the map while others are looked at, so that this
                // connection is not the one to go.
                let me = places.extra.remove(&key);
                let has_place = limit.take_place(places);
                if let (false, Some(me)) = (has_place, me) {
                    places.extra.insert(key, me);
                }
                has_place
            }
            Standing::Watched(_) | Standing::Dropped => false,
        };
        if has_place {
            state.standing = Standing::InUse;
            state.requests += 1;
            limit.publish(places);
            return Request::Placed(Placed(Some(self.clone())));
        }
        state.refused += 1;
        let mut place_lost = false;
        let mut extra_key = None;
        // Over HTTP/1.1 the extra place is the connection's own.
        if state.version == Some(Downstream::Http2) {
            if places.extra_place_left() || places.stop_watching_one() {
                extra_key = Some(places.next_key());
            } else {
                place_lost = true;
            }
        } else {
            state.last_refused = true;
        }
        let place_lost = Arc::new(watch::Sender::new(place_lost));
        if let Some(key) = extra_key {
            places.extra.insert(key, Extra::Stream(place_lost.clone()));
        }
        Request::Refused(Box::new(Refused {
            connection: self.clone(),
            place_lost,
            extra_key,
        }))
    }

    /// A request that has a place ended.
    fn request_done(self: &Arc<Self>) {
        let places = &mut *self.limit.places();
        let mut state = self.state();
        state.requests -= 1;
        self.upgrading.store(false, Relaxed);
        if !state.socket_open || state.requests > 0 {
            places.used -= 1;
        } else if state.version == Some(Downstream::Http2) {
            self.rest(places, state);
        } else {
            // hyper hands the end of the answer over next.
            self.flushing.store(true, Relaxed);
        }
        self.limit.publish(places);
    }

    /// Everything written so far has been handed to the kernel.
    fn flushed(self: &Arc<Self>) {
        if !self.flushing.load(Relaxed) {
            return;
        }
        self.flushing.store(false, Relaxed);
        let places = &mut *self.limit.places();
        self.rest(places, self.state());
        self.limit.publish(places);
    }

    /// The last request in progress is answered.
    fn rest(self: &Arc<Self>, places: &mut Places, mut state: MutexGuard<'_, State>) {
        self.partial_request.store(false, Relaxed);
        if state.closing {
            places.used -= 1;
            let key = self
                .limit
                .enter_extra(places, Extra::Connection(self.clone()));
            state.hold_extra_place(key, self);
            return;
        }
        let key = places.next_key();
        state.standing = Standing::Idle(places.idle.push(key, self.clone()));
    }

    /// The socket is closed.
    fn socket_closed(&self) {
        let places = &mut *self.limit.places();
        let mut state = self.state();
        state.socket_open = false;
        match state.standing {
            Standing::New(slot) => {
                places.new.remove(slot);
                places.used -= 1;
            }
            Standing::Idle(slot) => {
                places.idle.remove(slot);
                places.used -= 1;
            }
            Standing::InUse if state.requests == 0 => places.used -= 1,
            Standing::InUse if state.upgraded => {
                state.requests -= 1;
                places.used -= 1;
            }
            // Every request gives its own place back.
            Standing::InUse => {}
            Standing::Extra(key) => {
                places.extra.remove(&key);
            }
            Standing::Watched(key) => {
                places.watched.remove(&key);
            }
            Standing::Dropped => {}
        }
        state.standing = Standing::Dropped;
        self.limit.publish(places);
    }

    /// hyper is done with the connection. Whether to read on, because it was
    /// closed while its client may have been sending a request.
    fn watch(self: &Arc<Self>) -> bool {
        let places = &mut *self.limit.places();
        let mut state = self.state();
        // Over HTTP/2 the client says when it has understood that no more
        // requests are taken, so none is lost.
        let is_http2 = state.version == Some(Downstream::Http2);
        if !state.closing || state.requests > 0 || state.last_refused || is_http2 {
            return false;
        }
        if self.partial_request.load(Relaxed) {
            self.limit.numbers.count_request_lost();
            return false;
        }
        match state.standing {
            Standing::Extra(key) => {
                places.extra.remove(&key);
            }
            Standing::InUse => places.used -= 1,
            _ => {}
        }
        state.standing = Standing::Dropped;
        self.limit.publish(places);
        if !places.extra_place_left() && !places.stop_watching_one() {
            return false;
        }
        let key = places.next_key();
        places.watched.insert(key, self.clone());
        state.standing = Standing::Watched(key);
        true
    }

    async fn read_on<S>(self: Arc<Self>, mut io: S)
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let request = async {
            let _ = io.shutdown().await;
            matches!(io.read(&mut [0; 64]).await, Ok(read) if read > 0)
        };
        if tokio::time::timeout(EXTRA_PLACE_TIME, request).await == Ok(true) {
            self.limit.numbers.count_request_lost();
        }
    }
}

/// What a connection does, until that ends or the connection is to be
/// dropped as it is. It must be all that its task does, because the
/// connection wakes the task whenever there is something new to it. It is
/// polled for every piece of an answer, so it looks at no more than it has
/// to.
pub(crate) struct Served<F> {
    /// Boxed, or the task would hold it twice.
    served: Pin<Box<F>>,
    connection: Arc<Connection>,
    task: Option<Waker>,
    /// When the extra place has been held long enough.
    due: Option<Pin<Box<Sleep>>>,
}

impl<F> Served<F> {
    pub(crate) fn new(served: F, connection: Arc<Connection>) -> Self {
        Self {
            served: Box::pin(served),
            connection,
            task: None,
            due: None,
        }
    }
}

impl<F: Future<Output = ()>> Future for Served<F> {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let me = &mut *self;
        if me.served.as_mut().poll(cx).is_ready() {
            return Poll::Ready(());
        }
        let connection = &me.connection;
        if !(me.task.as_ref()).is_some_and(|task| task.will_wake(cx.waker())) {
            me.task = Some(cx.waker().clone());
            connection.state().task = me.task.clone();
            connection.changed.store(true, Relaxed);
        }
        loop {
            if connection.changed.load(Relaxed) {
                connection.changed.store(false, Relaxed);
                let state = connection.state();
                let due = match state.standing {
                    Standing::Dropped => return Poll::Ready(()),
                    Standing::Extra(_) if state.refused == 0 => Some(state.due),
                    _ => None,
                };
                me.due = due.map(|due| Box::pin(tokio::time::sleep_until(due)));
            }
            let due = me.due.as_mut().map(|due| due.as_mut().poll(cx));
            if !due.is_some_and(|due| due.is_ready()) {
                return Poll::Pending;
            }
            connection.extra_place_is_due();
            connection.changed.store(true, Relaxed);
        }
    }
}

/// A new connection, spawned on the worker's `LocalSet`. That gets a turn
/// after every 61 tasks of the runtime, however many are waiting there, so
/// the connection is accepted, read and, if its request is refused or a
/// health probe, answered without waiting for them. With the first other
/// request it becomes a task of the runtime.
pub(crate) struct Arriving<F> {
    served: Option<Served<F>>,
    _alive: LocalTask,
}

impl<F> Arriving<F> {
    pub(crate) fn new(served: F, connection: Arc<Connection>) -> Self {
        connection.ahead.store(true, Relaxed);
        Self {
            served: Some(Served::new(served, connection)),
            _alive: LocalTask::new(),
        }
    }
}

impl<F: Future<Output = ()> + Send + 'static> Future for Arriving<F> {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let Some(mut served) = self.served.take() else {
            return Poll::Ready(());
        };
        if Pin::new(&mut served).poll(cx).is_ready() {
            return Poll::Ready(());
        }
        if served.connection.has_work.load(Relaxed) {
            served.connection.ahead.store(false, Relaxed);
            tokio::spawn(served);
            return Poll::Ready(());
        }
        self.served = Some(served);
        Poll::Pending
    }
}

/// The accepted socket's share in its [`Connection`]: the place of a
/// connection is free when its socket is closed, never before.
pub(crate) struct Socket(Arc<Connection>);

impl Socket {
    pub(crate) fn connection(&self) -> &Arc<Connection> {
        &self.0
    }

    /// The accepted socket itself.
    pub(crate) fn belongs_to(&self, socket: i32) {
        self.0.socket.store(socket, Relaxed);
    }

    pub(crate) fn written(&self, bytes: usize) {
        // Only the connection's own thread writes it.
        let written = self.0.written.load(Relaxed) + bytes as u64;
        self.0.written.store(written, Relaxed);
    }

    pub(crate) fn flushed(&self) {
        self.0.flushed();
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        self.0.socket_closed();
    }
}

/// One request, until its answer is sent in full or it is given up.
pub(crate) enum Request {
    Placed(Placed),
    /// Boxed, because the answer to every request carries a `Request`.
    Refused(Box<Refused>),
}

impl Request {
    /// The mark of a refused request for the proxy.
    pub(crate) fn over_limit(&self) -> Option<aisix_proxy::OverConnectionLimit> {
        match self {
            Self::Placed(_) => None,
            Self::Refused(refused) => Some(aisix_proxy::OverConnectionLimit {
                numbers: refused.connection.limit.numbers.clone(),
                stop_reading: refused.place_lost.subscribe(),
            }),
        }
    }

    /// Ready once the connection's task is one of the runtime's, if it has to
    /// become one for this request. That polls the request again.
    pub(crate) async fn turn(&self) {
        std::future::poll_fn(|_| match self {
            Self::Placed(Placed(Some(connection)))
                if connection.ahead.load(Relaxed) && connection.has_work.load(Relaxed) =>
            {
                Poll::Pending
            }
            _ => Poll::Ready(()),
        })
        .await
    }

    /// The connection has become a WebSocket session: the request ends when
    /// the socket closes.
    pub(crate) fn upgraded(&mut self) {
        if let Self::Placed(Placed(connection)) = self {
            if let Some(connection) = connection.take() {
                connection.state().upgraded = true;
            }
        }
    }
}

pub(crate) struct Placed(Option<Arc<Connection>>);

impl Drop for Placed {
    fn drop(&mut self) {
        if let Some(connection) = &self.0 {
            connection.request_done();
        }
    }
}

pub(crate) struct Refused {
    connection: Arc<Connection>,
    /// True once a request over HTTP/2 has no extra place any more.
    place_lost: Arc<watch::Sender<bool>>,
    /// The extra place of a request over HTTP/2.
    extra_key: Option<u64>,
}

impl Refused {
    /// Ready when the request has lost its extra place, or never got one.
    pub(crate) fn place_lost(&self) -> impl Future<Output = ()> + Send + 'static {
        let mut place_lost = self.place_lost.subscribe();
        async move { drop(place_lost.wait_for(|lost| *lost).await) }
    }
}

impl Drop for Refused {
    fn drop(&mut self) {
        let mut places = self.connection.limit.places();
        if let Some(key) = &self.extra_key {
            places.extra.remove(key);
        }
        let mut state = self.connection.state();
        self.connection.upgrading.store(false, Relaxed);
        state.refused -= 1;
        if let (0, Standing::Extra(key)) = (state.refused, state.standing) {
            state.hold_extra_place(key, &self.connection);
        }
    }
}

/// The body of an answer, which keeps its request in progress.
pub(crate) struct Answer<B> {
    body: B,
    request: Option<Request>,
}

impl<B> Answer<B> {
    pub(crate) fn new(body: B, request: Option<Request>) -> Self {
        Self { body, request }
    }

    /// Whether the worker had no place for the request.
    pub(crate) fn is_over_limit(&self) -> bool {
        matches!(self.request, Some(Request::Refused(_)))
    }
}

impl<B: http_body::Body + Unpin> http_body::Body for Answer<B> {
    type Data = B::Data;
    type Error = B::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.body).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.body.size_hint()
    }
}

/// What HTTP is read from and written to, TLS included. When it is dropped
/// although its client may have been sending a request, it is read on for a
/// while, only to count that request.
pub(crate) struct Watched<S: AsyncRead + AsyncWrite + Unpin + Send + 'static> {
    /// `None` only while it is dropped.
    io: Option<S>,
    connection: Option<Arc<Connection>>,
}

impl<S: AsyncRead + AsyncWrite + Unpin + Send + 'static> Watched<S> {
    pub(crate) fn new(io: S, connection: Option<Arc<Connection>>) -> Self {
        Self {
            io: Some(io),
            connection,
        }
    }

    pub(crate) fn inner(&mut self) -> &mut S {
        self.io.as_mut().expect("taken only when dropped")
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin + Send + 'static> Drop for Watched<S> {
    fn drop(&mut self) {
        let (Some(io), Some(connection)) = (self.io.take(), self.connection.take()) else {
            return;
        };
        // No runtime: the worker has ended, and the socket with it.
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        if connection.watch() {
            let reading = connection.clone().read_on(io);
            runtime.spawn(Served::new(reading, connection));
        }
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin + Send + 'static> AsyncRead for Watched<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let before = buf.filled().len();
        let read = Pin::new(self.inner()).poll_read(cx, buf);
        if let (true, Some(connection)) = (buf.filled().len() > before, &self.connection) {
            connection.partial_request.store(true, Relaxed);
        }
        read
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin + Send + 'static> AsyncWrite for Watched<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(self.inner()).poll_write(cx, buf)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(self.inner()).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.io.as_ref().is_some_and(|io| io.is_write_vectored())
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(self.inner()).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(self.inner()).poll_shutdown(cx)
    }
}

/// Warn when the open-file limit is reached before the connection limit is.
/// A request takes two files, one for the client and one for the upstream.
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
                in_flight = line.in_flight,
                refused_503 = line.over_limit[0],
                requests_lost = line.over_limit[1],
                idle_closed = line.over_limit[2],
                closed_without_answer = line.over_limit[3],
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
    said: Vec<[u64; 4]>,
}

#[derive(Debug, PartialEq)]
struct Line {
    workers_full: String,
    limit: u64,
    in_flight: u64,
    /// In the order of [`ConnectionReading::over_limit`].
    over_limit: [u64; 4],
}

impl Report {
    fn due(&mut self, workers: &[ConnectionReading], now: Instant) -> Option<Line> {
        if self.at.is_some_and(|at| now < at + REPORT_INTERVAL) {
            return None;
        }
        self.said.resize(workers.len(), [0; 4]);
        let mut over_limit = [0; 4];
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
            in_flight: workers.iter().map(|worker| worker.in_progress).sum(),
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

    /// In progress, idle, without a first request.
    fn places(numbers: &WorkerConnections) -> [u64; 3] {
        let now = numbers.read();
        [now.in_progress, now.idle, now.no_request]
    }

    fn accept(limit: &Arc<ConnectionLimit>, version: Downstream) -> Socket {
        let socket = limit.accept();
        socket.connection().speaks(version);
        socket
    }

    /// Answer one request over HTTP/1.1 in full.
    fn answer(socket: &Socket) {
        let request = socket.connection().request();
        assert!(matches!(request, Request::Placed(_)));
        drop(request);
        socket.flushed();
    }

    fn placed(request: &Request) -> bool {
        matches!(request, Request::Placed(_))
    }

    fn told(socket: &Socket) -> bool {
        socket.connection().is_told_to_close()
    }

    /// Whether the connection is to be dropped, looked at once.
    async fn dropped(socket: &Socket) -> bool {
        let connection = socket.connection().clone();
        let served = Served::new(std::future::pending(), connection);
        tokio::time::timeout(Duration::ZERO, served).await.is_ok()
    }

    #[tokio::test(start_paused = true)]
    async fn a_connection_takes_one_place_from_accept_to_close() {
        let (limit, numbers) = worker(2);
        let socket = accept(&limit, Downstream::Http1);
        assert_eq!(places(&numbers), [0, 0, 1]);
        let request = socket.connection().request();
        assert_eq!(places(&numbers), [1, 0, 0]);
        drop(request);
        assert_eq!(places(&numbers), [1, 0, 0], "the answer is not flushed yet");
        socket.flushed();
        assert_eq!(places(&numbers), [0, 1, 0]);
        answer(&socket);
        assert_eq!(places(&numbers), [0, 1, 0]);
        drop(socket);
        assert_eq!(places(&numbers), [0, 0, 0]);
    }

    #[tokio::test(start_paused = true)]
    async fn an_http2_connection_takes_a_place_for_each_request() {
        let (limit, numbers) = worker(3);
        let socket = accept(&limit, Downstream::Http2);
        let connection = socket.connection();
        let mut requests: Vec<_> = (0..4).map(|_| connection.request()).collect();
        assert_eq!(
            requests.iter().map(placed).collect::<Vec<_>>(),
            [true, true, true, false]
        );
        assert_eq!(places(&numbers), [3, 0, 0]);
        requests.remove(0);
        assert!(
            placed(&connection.request()),
            "a request that ended makes room"
        );
        requests.clear();
        assert_eq!(
            places(&numbers),
            [0, 1, 0],
            "idle at once: no flush to wait for"
        );

        // The connection can go before hyper has dropped its requests.
        let requests: Vec<_> = (0..2).map(|_| connection.request()).collect();
        drop(socket);
        assert_eq!(places(&numbers), [2, 0, 0]);
        drop(requests);
        assert_eq!(places(&numbers), [0, 0, 0]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_websocket_session_is_in_progress_until_its_socket_closes() {
        let (limit, numbers) = worker(1);
        let socket = accept(&limit, Downstream::Http1);
        let mut request = socket.connection().request();
        request.upgraded();
        drop(request);
        socket.flushed();
        assert_eq!(places(&numbers), [1, 0, 0]);
        tokio::time::advance(Duration::from_secs(60)).await;
        let next = accept(&limit, Downstream::Http1);
        assert!(!placed(&next.connection().request()));
        drop(socket);
        assert_eq!(places(&numbers), [0, 0, 0]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_connection_that_waited_longest_makes_room() {
        let (limit, numbers) = worker(4);
        let first = accept(&limit, Downstream::Http1);
        let second = accept(&limit, Downstream::Http1);
        let silent = accept(&limit, Downstream::Http1);
        let busy = accept(&limit, Downstream::Http1);
        let request = busy.connection().request();
        answer(&second);
        answer(&first);
        tokio::time::advance(FIRST_REQUEST_GRACE).await;

        // Connected before the others became idle.
        let _a = accept(&limit, Downstream::Http1);
        assert!(told(&silent));
        assert!(!told(&second));
        let _b = accept(&limit, Downstream::Http1);
        assert!(told(&second));
        assert!(!told(&first));
        let _c = accept(&limit, Downstream::Http1);
        assert!(told(&first));
        assert!(!told(&busy));
        assert_eq!(numbers.read().idle_closed, 3);
        assert_eq!(places(&numbers), [1, 0, 3]);
        drop(request);
    }

    #[tokio::test(start_paused = true)]
    async fn a_connection_leaves_the_queue_from_anywhere() {
        let (limit, _) = worker(5);
        let sockets: Vec<_> = (0..5).map(|_| limit.accept()).collect();
        let connections: Vec<_> = sockets.iter().map(Socket::connection).collect();
        let is = |a: &Arc<Connection>, b: &Arc<Connection>| Arc::ptr_eq(a, b);
        let mut queue = Queue::default();
        for all in [[0, 1, 2, 3, 4], [4, 2, 0, 1, 3]] {
            let slots = all.map(|i| queue.push(i as u64, connections[i].clone()));
            // The middle, the first and the last one.
            for (at, left) in [(2, 4), (0, 3), (4, 2)] {
                let removed = queue.remove(slots[at]).expect("it is there");
                assert!(is(&removed, connections[all[at]]));
                assert_eq!(queue.len(), left);
            }
            for i in [all[1], all[3]] {
                assert_eq!(queue.first().expect("one is left").key, i as u64);
                assert!(is(&queue.pop_first().expect("one is left"), connections[i]));
            }
            assert!(queue.pop_first().is_none());
        }
        assert_eq!(queue.slots.len(), 5, "slots are used again");
    }

    /// How often a worker gets around to every request in progress while a
    /// new connection, or an HTTP/2 stream of it, does ten steps.
    fn rounds_of_a_new_connection(has_work: bool, is_stream: bool) -> usize {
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
            let socket = accept(&limit, Downstream::Http1);
            let connection = socket.connection().clone();
            let (done, is_done) = tokio::sync::oneshot::channel();
            let served = async move {
                let request = socket.connection().request();
                if has_work {
                    socket.connection().work_begins();
                }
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
                    request.turn().await;
                    steps.await;
                }
            };
            tokio::task::spawn_local(Arriving::new(served, connection));
            is_done.await.expect("it ends");
            steps.load(Relaxed) / IN_PROGRESS
        })
    }

    #[test]
    fn a_new_connection_goes_ahead_until_it_has_a_request_with_a_place() {
        for is_stream in [false, true] {
            assert_eq!(rounds_of_a_new_connection(false, is_stream), 0);
            assert!(rounds_of_a_new_connection(true, is_stream) >= 9);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_new_connection_has_a_second_for_its_first_request() {
        let (limit, numbers) = worker(1);
        let silent = limit.accept();
        let early = accept(&limit, Downstream::Http1);
        assert!(!placed(&early.connection().request()));
        assert!(!dropped(&silent).await);
        tokio::time::advance(FIRST_REQUEST_GRACE).await;
        let late = accept(&limit, Downstream::Http1);
        // It spoke no HTTP yet, so there is nothing to tell it.
        assert!(dropped(&silent).await);
        assert!(placed(&late.connection().request()));
        assert_eq!(numbers.read().idle_closed, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_connection_that_came_too_early_gets_the_place_that_is_free_by_its_request() {
        let (limit, _) = worker(1);
        let busy = accept(&limit, Downstream::Http1);
        let request = busy.connection().request();
        let waiting = accept(&limit, Downstream::Http1);
        drop(request);
        drop(busy);
        assert!(placed(&waiting.connection().request()));
    }

    #[tokio::test(start_paused = true)]
    async fn a_request_that_crosses_the_closing_needs_a_place_like_any_other() {
        let (limit, numbers) = worker(1);
        for version in [Downstream::Http1, Downstream::Http2] {
            let old = accept(&limit, version);
            answer(&old);
            let new = accept(&limit, Downstream::Http1);
            let new_request = new.connection().request();
            assert!(told(&old));
            let late = old.connection().request();
            assert!(!placed(&late), "{version:?}");
            assert_eq!(places(&numbers), [1, 0, 0]);
            drop(late);
            assert!(!told(&new));

            // The place comes free before the next one.
            drop(new_request);
            new.flushed();
            drop(new);
            assert_eq!(places(&numbers), [0, 0, 0]);
            let late = old.connection().request();
            assert!(placed(&late), "{version:?}");
            assert_eq!(places(&numbers), [1, 0, 0]);
            drop(late);
            old.flushed();
            assert_eq!(places(&numbers), [0, 0, 0]);
            assert!(!dropped(&old).await);
            tokio::time::advance(EXTRA_PLACE_TIME).await;
            assert!(dropped(&old).await, "it had time to end by itself");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_request_that_crosses_the_closing_takes_the_place_of_another_idle_connection() {
        let (limit, numbers) = worker(2);
        let old = accept(&limit, Downstream::Http1);
        answer(&old);
        let idle = accept(&limit, Downstream::Http1);
        answer(&idle);
        let _new = accept(&limit, Downstream::Http1);
        assert!(told(&old));
        assert!(!told(&idle));
        let late = old.connection().request();
        assert!(placed(&late));
        assert!(told(&idle));
        assert_eq!(places(&numbers), [1, 0, 1]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_extra_places_go_to_the_newest() {
        let (limit, numbers) = worker(1);
        let busy = accept(&limit, Downstream::Http1);
        let _request = busy.connection().request();
        let mut waiting: Vec<_> = (0..EXTRA_PLACES)
            .map(|_| accept(&limit, Downstream::Http1))
            .collect();
        assert!(!dropped(&waiting[0]).await);
        let probe = accept(&limit, Downstream::Http1);
        assert!(dropped(&waiting[0]).await);
        assert!(!dropped(&waiting[1]).await);
        assert!(!dropped(&probe).await);
        assert_eq!(numbers.read().closed_without_answer, 1);

        waiting.remove(1);
        let _in_its_place = accept(&limit, Downstream::Http1);
        assert!(!dropped(&waiting[1]).await);

        // What nobody uses within its time is closed.
        tokio::time::advance(EXTRA_PLACE_TIME).await;
        assert!(dropped(&probe).await);
        assert_eq!(numbers.read().closed_without_answer, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn answers_that_a_slow_client_still_takes_are_not_cut_off_for_others() {
        let (limit, numbers) = worker(1);
        let slow = accept(&limit, Downstream::Http2);
        drop(slow.connection().request());
        // The place goes to the first of these, and an extra one to the rest.
        let waiting: Vec<_> = (0..=EXTRA_PLACES)
            .map(|_| accept(&limit, Downstream::Http1))
            .collect();
        assert!(told(&slow));
        assert!(!dropped(&slow).await);
        assert!(!dropped(&waiting[0]).await);
        assert!(dropped(&waiting[1]).await);
        assert_eq!(numbers.read().closed_without_answer, 1);

        // It has as long again, but only if its client took something.
        slow.written(1);
        tokio::time::advance(EXTRA_PLACE_TIME).await;
        assert!(!dropped(&slow).await);
        tokio::time::advance(EXTRA_PLACE_TIME).await;
        assert!(dropped(&slow).await);
    }

    #[tokio::test(start_paused = true)]
    async fn slow_clients_leave_half_of_the_extra_places_to_others() {
        let (limit, _) = worker(1);
        let slow: Vec<_> = (0..=EXTRA_PLACES)
            .map(|_| {
                let socket = accept(&limit, Downstream::Http2);
                drop(socket.connection().request());
                socket
            })
            .collect();
        let busy = accept(&limit, Downstream::Http1);
        let _request = busy.connection().request();
        // A PING now and then is enough for this.
        slow.iter().for_each(|slow| slow.written(1));
        tokio::time::advance(EXTRA_PLACE_TIME).await;
        for slow in &slow[1..] {
            assert!(!dropped(slow).await);
        }

        let probes: Vec<_> = (0..EXTRA_PLACES / 2)
            .map(|_| accept(&limit, Downstream::Http1))
            .collect();
        for probe in &probes {
            assert!(!dropped(probe).await);
        }
        // The oldest have made room, and the others keep their places.
        assert!(dropped(&slow[EXTRA_PLACES / 2]).await);
        assert!(!dropped(&slow[EXTRA_PLACES / 2 + 1]).await);
        let _one_more = accept(&limit, Downstream::Http1);
        assert!(dropped(&probes[0]).await);
        assert!(!dropped(&slow[EXTRA_PLACES / 2 + 1]).await);
    }

    #[tokio::test(start_paused = true)]
    async fn a_connection_is_kept_if_a_place_came_free_meanwhile() {
        let (limit, numbers) = worker(1);
        let busy = accept(&limit, Downstream::Http1);
        let request = busy.connection().request();
        let waiting = accept(&limit, Downstream::Http1);
        drop(request);
        drop(busy);
        assert_eq!(places(&numbers), [0, 0, 0]);
        tokio::time::advance(EXTRA_PLACE_TIME).await;
        assert!(!dropped(&waiting).await);
        assert_eq!(places(&numbers), [0, 0, 1]);
    }

    /// A connection being read on after its closing: the client's end, and
    /// the socket's share that a real socket would hold.
    fn close_while_client_is_there(
        limit: &Arc<ConnectionLimit>,
    ) -> (tokio::io::DuplexStream, Watched<tokio::io::DuplexStream>) {
        let socket = accept(limit, Downstream::Http1);
        answer(&socket);
        let (client, server) = tokio::io::duplex(64);
        let io = Watched::new(server, Some(socket.connection().clone()));
        // Takes its place.
        let next = accept(limit, Downstream::Http1);
        answer(&next);
        std::mem::forget(socket);
        std::mem::forget(next);
        (client, io)
    }

    #[tokio::test(start_paused = true)]
    async fn a_request_that_comes_after_the_closing_is_counted_as_lost() {
        for (sends, lost) in [(true, 1), (false, 0)] {
            let (limit, numbers) = worker(1);
            let (mut client, io) = close_while_client_is_there(&limit);
            drop(io);
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert_eq!(client.read(&mut [0]).await.unwrap(), 0, "told at once");
            if sends {
                client.write_all(b"POST /v1/messages").await.unwrap();
            }
            drop(client);
            tokio::time::sleep(EXTRA_PLACE_TIME).await;
            assert_eq!(numbers.read().requests_lost, lost);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn half_a_request_head_at_the_closing_is_counted_as_lost() {
        let (limit, numbers) = worker(1);
        let (mut client, mut io) = close_while_client_is_there(&limit);
        client.write_all(b"POST /v1/mess").await.unwrap();
        assert!(io.read(&mut [0; 64]).await.unwrap() > 0);
        drop(io);
        assert_eq!(numbers.read().requests_lost, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_request_that_got_its_503_is_not_counted_as_lost() {
        let (limit, numbers) = worker(1);
        let (mut client, mut io) = close_while_client_is_there(&limit);
        client.write_all(b"POST /v1/messages").await.unwrap();
        assert!(io.read(&mut [0; 64]).await.unwrap() > 0);
        let connection = io.connection.clone().unwrap();
        let busy = accept(&limit, Downstream::Http1);
        let _request = busy.connection().request();
        let refused = connection.request();
        assert!(!placed(&refused));
        client.write_all(b"the rest of it").await.unwrap();
        assert!(io.read(&mut [0; 64]).await.unwrap() > 0);
        drop(refused);
        drop(io);
        assert_eq!(numbers.read().requests_lost, 0);
        assert_eq!(limit.places().watched.len(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn watching_a_closed_connection_gives_way_to_everything_else() {
        let (limit, numbers) = worker(1);
        let (mut client, io) = close_while_client_is_there(&limit);
        drop(io);
        assert_eq!(limit.places().watched.len(), 1);
        let busy = accept(&limit, Downstream::Http1);
        let _request = busy.connection().request();
        let waiting: Vec<_> = (0..EXTRA_PLACES)
            .map(|_| accept(&limit, Downstream::Http1))
            .collect();
        assert_eq!(limit.places().watched.len(), 0);
        assert!(!dropped(&waiting[0]).await);
        tokio::time::sleep(Duration::from_millis(1)).await;
        assert!(client.write_all(b"GET").await.is_err(), "closed for good");
        assert_eq!(numbers.read().requests_lost, 0);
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
        workers[1].set_places(100, 0, 0);
        workers[1].count_refused();
        let line = due(1).expect("the first event is told at once");
        assert_eq!((line.workers_full.as_str(), line.limit), ("1", 100));
        assert_eq!((line.in_flight, line.over_limit), (100, [1, 0, 0, 0]));

        workers[0].count_idle_closed();
        workers[1].count_refused();
        workers[1].count_refused();
        workers[1].count_request_lost();
        workers[1].count_closed_without_answer();
        assert_eq!(due(60), None);
        let line = due(61).expect("a minute later");
        assert_eq!(line.workers_full, "0,1");
        assert_eq!(line.over_limit, [2, 1, 1, 1], "only what is new");
        assert_eq!(due(200), None);
        workers[0].count_refused();
        assert!(due(201).is_some(), "quiet before, so told at once");
    }

    #[cfg(unix)]
    #[test]
    fn a_request_needs_two_files() {
        assert_eq!(files_needed(4096, 1), 8448);
        assert_eq!(files_needed(100, 4), 1824);
        assert_eq!(files_needed(usize::MAX, 2), u64::MAX);
    }
}
