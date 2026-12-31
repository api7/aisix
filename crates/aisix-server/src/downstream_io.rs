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
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use aisix_obs::memory::LocalTask;
use axum::body::{Body, Bytes, HttpBody};
use http_body::Frame;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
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
        if let Some(limited) = &limited {
            limited.belongs_to(descriptor(&io));
        }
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
        self.written
            .saturating_sub(unacknowledged(descriptor(&self.io)))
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
        match written {
            Poll::Ready(result) => {
                self.blocked_write = None;
                if let Ok(n) = result {
                    self.written += n as u64;
                    if let Some(limited) = &self.limited {
                        limited.written(n);
                    }
                }
                Poll::Ready(result)
            }
            Poll::Pending => self.poll_write_stalled(cx).map(Err),
        }
    }
}

#[cfg(target_os = "linux")]
fn descriptor(io: &TcpStream) -> i32 {
    std::os::fd::AsRawFd::as_raw_fd(io)
}

#[cfg(not(target_os = "linux"))]
fn descriptor(_io: &TcpStream) -> i32 {
    -1
}

/// Bytes written to the open `socket` that the peer has not acknowledged yet.
#[cfg(target_os = "linux")]
pub(crate) fn unacknowledged(socket: i32) -> u64 {
    let mut queued: libc::c_int = 0;
    // SAFETY: SIOCOUTQ (the socket name of TIOCOUTQ) writes one int, and
    // fails on what is not an open descriptor.
    let rc = unsafe { libc::ioctl(socket, libc::TIOCOUTQ, &mut queued) };
    if rc == 0 {
        u64::try_from(queued).unwrap_or(0)
    } else {
        0
    }
}

/// Elsewhere only what the socket buffer accepted counts as taken.
#[cfg(not(target_os = "linux"))]
pub(crate) fn unacknowledged(_socket: i32) -> u64 {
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
                if buf.filled().len() > before {
                    me.last_read = Instant::now();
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
        let flushed = Pin::new(&mut self.io).poll_flush(cx);
        if let (Poll::Ready(Ok(())), Some(limited)) = (&flushed, &self.limited) {
            limited.flushed();
        }
        flushed
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_shutdown(cx)
    }
}

tokio::task_local! {
    /// The HTTP/2 stream the current task serves.
    static STREAM: Arc<StreamWatch>;
}

/// Since when hyper has had an answer to send on one HTTP/2 stream without
/// asking its body for more. hyper polls a response body only while the
/// stream has send capacity, so an unpolled body is a client whose flow
/// control is closed. A body that was polled and had nothing yet is an
/// upstream that is silent, and is not timed.
#[derive(Default)]
struct StreamWatch {
    waiting: Mutex<Option<Instant>>,
    /// For a refused request, ready when it has lost its place.
    refused: Mutex<Option<Pin<Box<dyn Future<Output = ()> + Send>>>>,
}

impl StreamWatch {
    fn set(&self, waiting: bool) {
        *self.waiting.lock().unwrap() = waiting.then(Instant::now);
    }

    /// Resolves once the stream is to be dropped. Polled only after the
    /// stream itself, which says in its first poll whether it is refused.
    async fn given_up(&self, write_stall: Option<Duration>) {
        let refused = self.refused.lock().unwrap().take();
        match (refused, write_stall) {
            (Some(place_lost), _) => tokio::select! {
                () = place_lost => {}
                () = self.stalled(connection_limit::EXTRA_PLACE_TIME) => {}
            },
            (None, Some(limit)) => self.stalled(limit).await,
            (None, None) => std::future::pending().await,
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

/// Runs each HTTP/2 stream hyper hands it, and drops the one whose client
/// has stopped taking the response, which resets that stream and leaves the
/// connection's others alone.
#[derive(Clone)]
pub(crate) struct StreamExecutor {
    pub(crate) write_stall: Option<Duration>,
    /// On the proxy's listeners.
    pub(crate) connection: Option<Arc<connection_limit::Connection>>,
}

impl<F> hyper::rt::Executor<F> for StreamExecutor
where
    F: Future<Output = ()> + Send + 'static,
{
    fn execute(&self, stream: F) {
        let watch = Arc::new(StreamWatch::default());
        let write_stall = self.write_stall;
        let stream = async move {
            tokio::select! {
                biased;
                () = STREAM.scope(watch.clone(), stream) => {}
                () = watch.given_up(write_stall) => {
                    tracing::debug!("the client stopped reading an HTTP/2 response; resetting the stream");
                }
            }
        };
        if (self.connection.as_ref()).is_some_and(|connection| connection.is_ahead()) {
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

/// The current task serves an HTTP/2 stream whose request is refused. Such a
/// stream has an extra place, for a short time, and is dropped when it loses
/// it. A client that takes the answer never notices: what is sent of it when
/// the stream is first polled needs no place.
pub(crate) fn stream_is_refused(refused: &connection_limit::Refused) {
    let place_lost = Box::pin(refused.place_lost());
    let _ = STREAM.try_with(|watch| *watch.refused.lock().unwrap() = Some(place_lost));
}

/// The most a [`StreamBody`] hands hyper at once: HTTP/2's default maximum
/// frame, so splitting there adds no frames.
const STREAM_CHUNK: usize = 16 * 1024;

/// A response body on an HTTP/2 stream, telling [`StreamExecutor`] when the
/// client is not taking it.
///
/// Large chunks are split, because hyper asks for the next one only once the
/// client has made room for all of the last: a slow client would look
/// stalled for as long as one large chunk takes it.
///
/// For the same reason the last byte of an answer is a chunk of its own.
/// hyper drops the body with its last chunk, however much of that the client
/// has room for. Like this, the body is there until the client has made room
/// for the whole answer, and so is the place that the request takes.
pub(crate) struct StreamBody {
    inner: Body,
    rest: Bytes,
    watch: Option<Arc<StreamWatch>>,
}

impl StreamBody {
    /// Must be called on the stream's own task.
    pub(crate) fn new(inner: Body) -> Self {
        let watch = STREAM.try_with(Arc::clone).ok();
        if let Some(watch) = &watch {
            watch.set(!inner.is_end_stream());
        }
        Self {
            inner,
            rest: Bytes::new(),
            watch,
        }
    }
}

impl HttpBody for StreamBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let me = &mut *self;
        let polled = if me.rest.is_empty() {
            Pin::new(&mut me.inner).poll_frame(cx)
        } else {
            Poll::Ready(Some(Ok(Frame::data(std::mem::take(&mut me.rest)))))
        };
        let Some(watch) = &me.watch else {
            return polled;
        };
        watch.set(matches!(&polled, Poll::Ready(Some(Ok(_)))));
        polled.map_ok(|frame| match frame.into_data() {
            Ok(mut data) => {
                if data.len() > STREAM_CHUNK {
                    me.rest = data.split_off(STREAM_CHUNK);
                } else if data.len() > 1 && me.inner.is_end_stream() {
                    me.rest = data.split_off(data.len() - 1);
                }
                Frame::data(data)
            }
            Err(frame) => frame,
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
