//! What an accepted connection does when its client stops taking part: a
//! client that takes none of the response data waiting for it
//! (`downstream.write_stall_timeout_secs`), and an HTTP/2 client that is no
//! longer there at all.
//!
//! [`DownstreamIo`] is the accepted socket. It sees every byte in both
//! directions, so it decides both questions for a whole connection.
//! HTTP/2 also needs the first one answered per stream: a client can stop
//! taking one stream while it keeps the connection busy with others, and
//! the socket then never blocks. [`StreamExecutor`] and [`StreamBody`] do
//! that half.

use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::{Arc, Mutex, Weak};
use std::task::{ready, Context, Poll};
use std::time::Duration;

use aisix_obs::memory::LocalTask;
use axum::body::{Body, Bytes, HttpBody};
use http_body::Frame;
use hyper::body::Buf;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio::sync::Notify;
use tokio::time::{Instant, Sleep};

use crate::connection_limit;

/// How long an HTTP/2 connection may go without a byte from the client
/// before the gateway sends it a PING.
pub(crate) const HTTP2_PING_INTERVAL: Duration = Duration::from_secs(60);

/// How long the client then has to answer.
///
/// Not handed to hyper as its keep-alive timeout, which counts only the
/// PING's own answer: a PING queues in the socket behind the response data
/// already written, so a client downloading slowly answers it minutes later
/// and would be cut mid-download. [`DownstreamIo`] applies it instead, and
/// takes data leaving the socket for the sign of life it is.
const HTTP2_PING_TIMEOUT: Duration = Duration::from_secs(60);

/// hyper's own keep-alive timeout, which must never fire (see
/// [`HTTP2_PING_TIMEOUT`]).
pub(crate) const HTTP2_PING_TIMEOUT_UNUSED: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// An accepted downstream socket.
pub(crate) struct DownstreamIo {
    io: TcpStream,
    /// Bytes the kernel has accepted for sending.
    written: u64,
    last_read: Instant,
    write_stall: Option<Duration>,
    blocked_write: Option<BlockedWrite>,
    liveness: Option<Liveness>,
    /// On the proxy's listeners. After `io`, so that the socket is closed
    /// when its place is given back.
    limited: Option<connection_limit::Socket>,
}

struct BlockedWrite {
    timer: Pin<Box<Sleep>>,
    /// [`DownstreamIo::taken`] when the timer was last set.
    taken: u64,
}

struct Liveness {
    timer: Pin<Box<Sleep>>,
    /// Set while a PING is owed an answer: what had been read and taken
    /// when the wait began.
    waiting_since: Option<(Instant, u64)>,
}

impl DownstreamIo {
    pub(crate) fn new(
        io: TcpStream,
        write_stall: Option<Duration>,
        limited: Option<connection_limit::Socket>,
    ) -> Self {
        Self {
            io,
            written: 0,
            last_read: Instant::now(),
            write_stall,
            blocked_write: None,
            liveness: None,
            limited,
        }
    }

    /// Fail the connection's next read once an HTTP/2 client has neither
    /// sent a byte nor taken one for the length of a PING and its timeout.
    /// The PINGs themselves are hyper's, at [`HTTP2_PING_INTERVAL`].
    pub(crate) fn close_when_http2_peer_is_lost(&mut self) {
        self.liveness = Some(Liveness {
            timer: Box::pin(tokio::time::sleep_until(
                self.last_read + HTTP2_PING_INTERVAL,
            )),
            waiting_since: None,
        });
    }

    /// Bytes the client's side has acknowledged. A blocked write says only
    /// that the socket buffer is full, which a slow reader keeps it for
    /// minutes at a time; this moves whenever the client takes anything.
    fn taken(&self) -> u64 {
        self.written.saturating_sub(unacknowledged(&self.io))
    }

    fn poll_write_stalled(&mut self, cx: &mut Context<'_>) -> Poll<io::Error> {
        let Some(limit) = self.write_stall else {
            return Poll::Pending;
        };
        let mut blocked = match self.blocked_write.take() {
            Some(blocked) => blocked,
            None => BlockedWrite {
                timer: Box::pin(tokio::time::sleep(limit)),
                taken: self.taken(),
            },
        };
        while blocked.timer.as_mut().poll(cx).is_ready() {
            let taken = self.taken();
            if taken == blocked.taken {
                return Poll::Ready(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "the client stopped reading the response",
                ));
            }
            blocked.taken = taken;
            blocked.timer.as_mut().reset(Instant::now() + limit);
        }
        self.blocked_write = Some(blocked);
        Poll::Pending
    }

    fn poll_peer_lost(&mut self, cx: &mut Context<'_>) -> Poll<io::Error> {
        let Some(mut liveness) = self.liveness.take() else {
            return Poll::Pending;
        };
        while liveness.timer.as_mut().poll(cx).is_ready() {
            let now = Instant::now();
            let ping_due = self.last_read + HTTP2_PING_INTERVAL;
            if ping_due > now {
                liveness.waiting_since = None;
                liveness.timer.as_mut().reset(ping_due);
                continue;
            }
            let state = (self.last_read, self.taken());
            if liveness.waiting_since == Some(state) {
                return Poll::Ready(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "the HTTP/2 client no longer answers",
                ));
            }
            liveness.waiting_since = Some(state);
            liveness.timer.as_mut().reset(now + HTTP2_PING_TIMEOUT);
        }
        self.liveness = Some(liveness);
        Poll::Pending
    }

    fn on_write(
        &mut self,
        cx: &mut Context<'_>,
        written: Poll<io::Result<usize>>,
    ) -> Poll<io::Result<usize>> {
        if let Some(limited) = &self.limited {
            limited.wrote(written.is_ready());
        }
        match written {
            Poll::Ready(result) => {
                self.blocked_write = None;
                if let Ok(n) = result {
                    self.written += n as u64;
                }
                Poll::Ready(result)
            }
            Poll::Pending => self.poll_write_stalled(cx).map(Err),
        }
    }
}

/// Bytes written to `io` that the peer has not acknowledged yet.
#[cfg(target_os = "linux")]
fn unacknowledged(io: &TcpStream) -> u64 {
    use std::os::fd::AsRawFd;

    let mut queued: libc::c_int = 0;
    // SAFETY: the descriptor is open for as long as `io` is borrowed, and
    // SIOCOUTQ (the socket name of TIOCOUTQ) writes one int.
    let rc = unsafe { libc::ioctl(io.as_raw_fd(), libc::TIOCOUTQ, &mut queued) };
    if rc == 0 {
        u64::try_from(queued).unwrap_or(0)
    } else {
        0
    }
}

/// Elsewhere only what the socket buffer accepted counts as taken.
#[cfg(not(target_os = "linux"))]
fn unacknowledged(_io: &TcpStream) -> u64 {
    0
}

impl AsyncRead for DownstreamIo {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let me = &mut *self;
        let before = buf.filled().len();
        match Pin::new(&mut me.io).poll_read(cx, buf) {
            Poll::Ready(result) => {
                let read = buf.filled().len() - before;
                if read > 0 {
                    me.last_read = Instant::now();
                    if let Some(limited) = &me.limited {
                        limited.received();
                    }
                }
                Poll::Ready(result)
            }
            Poll::Pending => me.poll_peer_lost(cx).map(Err),
        }
    }
}

impl AsyncWrite for DownstreamIo {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let written = Pin::new(&mut self.io).poll_write(cx, buf);
        self.on_write(cx, written)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let written = Pin::new(&mut self.io).poll_write_vectored(cx, bufs);
        self.on_write(cx, written)
    }

    fn is_write_vectored(&self) -> bool {
        self.io.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        ready!(Pin::new(&mut self.io).poll_shutdown(cx))?;
        if (self.limited.as_ref()).is_some_and(|limited| limited.lingers()) {
            let mut thrown_away = [std::mem::MaybeUninit::uninit(); 4096];
            loop {
                let mut buf = ReadBuf::uninit(&mut thrown_away);
                ready!(self.as_mut().poll_read(cx, &mut buf))?;
                if buf.filled().is_empty() {
                    break;
                }
            }
        }
        Poll::Ready(Ok(()))
    }
}

tokio::task_local! {
    /// The HTTP/2 stream the current task serves.
    static STREAM: Arc<StreamWatch>;
}

/// Watches how the client takes the answer on one HTTP/2 stream.
#[derive(Default)]
struct StreamWatch {
    /// Since when hyper has had an answer to send without asking its body for
    /// more. hyper polls a response body only while the stream has send
    /// capacity, so an unpolled body is a client whose flow control is
    /// closed. A body that was polled and had nothing yet is an upstream that
    /// is silent, and is not timed.
    waiting: Mutex<Option<Instant>>,
    answer: Mutex<Weak<Answer>>,
    answered: Notify,
}

impl StreamWatch {
    fn set(&self, waiting: bool) {
        *self.waiting.lock().unwrap() = waiting.then(Instant::now);
    }

    /// The client has taken some of what waited for it.
    fn moved(&self) {
        if let Some(since) = &mut *self.waiting.lock().unwrap() {
            *since = Instant::now();
        }
    }

    /// Resolves once h2 has written the whole answer, or never will. hyper is
    /// done with the stream before that, when it has handed over the end.
    async fn answered(&self) {
        while self.answer.lock().unwrap().strong_count() > 0 {
            self.answered.notified().await;
        }
    }

    /// Resolves once the client has taken nothing for `limit`.
    async fn stalled(&self, limit: Duration) {
        loop {
            let since = *self.waiting.lock().unwrap();
            let now = Instant::now();
            match since {
                Some(since) if now >= since + limit => return,
                since => tokio::time::sleep_until(since.unwrap_or(now) + limit).await,
            }
        }
    }
}

/// The answer on an HTTP/2 stream, until h2 has written all of it.
struct Answer {
    request: Mutex<Option<connection_limit::Request>>,
    watch: Option<Arc<StreamWatch>>,
}

impl Drop for Answer {
    fn drop(&mut self) {
        if let Some(watch) = &self.watch {
            watch.answered.notify_one();
        }
    }
}

/// Runs each HTTP/2 stream hyper hands it, and drops the one whose client
/// has stopped taking the response, which resets that stream and leaves the
/// connection's others alone. When only the end is left, the stream can no
/// longer be reset, but its request is over then as well: as with NGINX's
/// `send_timeout` (ngx_http_request.c:3033), it does not keep the connection
/// busy for good.
#[derive(Clone)]
pub(crate) struct StreamExecutor {
    pub(crate) write_stall: Option<Duration>,
    /// On the proxy's listeners.
    pub(crate) connection: Option<Arc<connection_limit::Connection>>,
}

impl StreamExecutor {
    /// A stream is served ahead of the requests in progress as long as its
    /// connection is.
    fn spawn(&self, stream: impl Future<Output = ()> + Send + 'static) {
        if (self.connection.as_ref()).is_some_and(|connection| connection.is_arriving()) {
            let alive = LocalTask::new();
            tokio::task::spawn_local(async move {
                let _alive = alive;
                stream.await;
            });
        } else {
            tokio::spawn(stream);
        }
    }
}

impl<F> hyper::rt::Executor<F> for StreamExecutor
where
    F: Future<Output = ()> + Send + 'static,
{
    fn execute(&self, stream: F) {
        let Some(limit) = self.write_stall else {
            self.spawn(stream);
            return;
        };
        let watch = Arc::new(StreamWatch::default());
        self.spawn(async move {
            tokio::select! {
                biased;
                () = async {
                    STREAM.scope(watch.clone(), stream).await;
                    watch.answered().await;
                } => {}
                () = watch.stalled(limit) => {
                    tracing::debug!("the client stopped reading an HTTP/2 response; giving the stream up");
                    let answer = watch.answer.lock().unwrap().upgrade();
                    if let Some(request) = answer.and_then(|answer| answer.request.lock().unwrap().take()) {
                        request.give_up();
                    }
                }
            }
        });
    }
}

/// The most a [`StreamBody`] hands hyper at once: HTTP/2's default maximum
/// frame, so splitting adds no frames.
const STREAM_CHUNK: usize = 16 * 1024;

/// A response body on an HTTP/2 stream, telling [`StreamExecutor`] when the
/// client is not taking it.
///
/// Large chunks are split, because hyper asks for the next one only once the
/// client has made room for all of the last: a slow client would look
/// stalled for as long as one large chunk takes it.
pub(crate) struct StreamBody {
    inner: Body,
    rest: Bytes,
    answer: Arc<Answer>,
}

/// A piece of a [`StreamBody`]. h2 drops it when it has written all of it, or
/// never will, and that can be long after it has taken the end of the body.
pub(crate) struct Piece {
    bytes: Bytes,
    answer: Arc<Answer>,
}

impl Buf for Piece {
    fn remaining(&self) -> usize {
        self.bytes.remaining()
    }

    fn chunk(&self) -> &[u8] {
        self.bytes.chunk()
    }

    fn advance(&mut self, count: usize) {
        self.bytes.advance(count);
        if let Some(watch) = &self.answer.watch {
            watch.moved();
        }
    }
}

impl StreamBody {
    /// Must be called on the stream's own task.
    pub(crate) fn new(inner: Body, request: Option<connection_limit::Request>) -> Self {
        let answer = Arc::new(Answer {
            request: Mutex::new(request),
            watch: STREAM.try_with(Arc::clone).ok(),
        });
        if let Some(watch) = &answer.watch {
            watch.set(!inner.is_end_stream());
            *watch.answer.lock().unwrap() = Arc::downgrade(&answer);
        }
        Self {
            inner,
            rest: Bytes::new(),
            answer,
        }
    }
}

impl HttpBody for StreamBody {
    type Data = Piece;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Piece>, axum::Error>>> {
        let me = &mut *self;
        let polled = if me.rest.is_empty() {
            Pin::new(&mut me.inner).poll_frame(cx)
        } else {
            Poll::Ready(Some(Ok(Frame::data(std::mem::take(&mut me.rest)))))
        };
        if let Some(watch) = &me.answer.watch {
            watch.set(matches!(&polled, Poll::Ready(Some(Ok(_)))));
        }
        polled.map_ok(|frame| {
            frame.map_data(|mut bytes| {
                if me.answer.watch.is_some() && bytes.len() > STREAM_CHUNK {
                    me.rest = bytes.split_off(STREAM_CHUNK);
                }
                Piece {
                    bytes,
                    answer: me.answer.clone(),
                }
            })
        })
    }

    fn is_end_stream(&self) -> bool {
        self.rest.is_empty() && self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        // hyper reads it once, before the first frame.
        self.inner.size_hint()
    }
}
