//! Puts the pieces of a stream that have already arrived into one write.
//!
//! Under load the pieces of many streams pile up in the gateway, and writing
//! each one alone is what costs the most. This sits outside everything that
//! counts or times a piece, so what is recorded about a stream stays the same.

use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes, HttpBody};
use axum::Error;
use bytes::BytesMut;
use http_body::Frame;

/// A write gets no larger than this, apart from its last piece.
const FULL: usize = 16 * 1024;
/// How many times the task gives way before it writes what it has, so that the
/// one that reads the upstream can bring what the socket already holds.
const ROUNDS: u8 = 3;
/// A piece is never held for longer.
const LONGEST: Duration = Duration::from_millis(5);
/// After giving way has brought nothing, so many pieces go out at once before
/// it is tried again.
const PAUSE: u8 = 16;

pub(crate) struct Coalesce {
    inner: Body,
    first: Option<Bytes>,
    more: BytesMut,
    /// What came after the pieces that are held: an error, or trailers.
    next: Option<Result<Frame<Bytes>, Error>>,
    is_over: bool,
    flush: bool,
    pieces: u32,
    rounds: u8,
    /// When the first of the held pieces came, once the task gives way for it.
    since: Option<Instant>,
    pays_off: bool,
    pause: u8,
}

impl Coalesce {
    pub(crate) fn new(inner: Body) -> Self {
        Self {
            inner,
            first: None,
            more: BytesMut::new(),
            next: None,
            is_over: false,
            flush: false,
            pieces: 0,
            rounds: 0,
            since: None,
            pays_off: false,
            // The first piece never waits.
            pause: 1,
        }
    }

    fn hold(&mut self, piece: Bytes) {
        self.pieces += 1;
        self.rounds = 0;
        if self.first.is_none() && self.more.is_empty() {
            self.first = Some(piece);
            return;
        }
        if let Some(first) = self.first.take() {
            self.more.reserve(first.len() + piece.len());
            self.more.extend_from_slice(&first);
        }
        self.more.extend_from_slice(&piece);
    }

    fn is_empty(&self) -> bool {
        self.first.is_none() && self.more.is_empty()
    }

    fn held(&mut self) -> Option<Bytes> {
        self.pieces = 0;
        self.rounds = 0;
        self.since = None;
        let first = self.first.take();
        first.or_else(|| (!self.more.is_empty()).then(|| self.more.split().freeze()))
    }
}

impl HttpBody for Coalesce {
    type Data = Bytes;
    type Error = Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Error>>> {
        let this = &mut *self;
        loop {
            if this.is_over || this.next.is_some() {
                if let Some(held) = this.held() {
                    this.flush = matches!(this.next, Some(Err(_)));
                    return Poll::Ready(Some(Ok(Frame::data(held))));
                }
                // An error ends the connection at once, also for what was
                // handed out but not sent yet.
                if std::mem::take(&mut this.flush) {
                    cx.waker().wake_by_ref();
                    return Poll::Pending;
                }
                return Poll::Ready(this.next.take());
            }
            match Pin::new(&mut this.inner).poll_frame(cx) {
                Poll::Ready(Some(Ok(frame))) => match frame.into_data() {
                    Ok(piece) => {
                        this.hold(piece);
                        if this.inner.is_end_stream() {
                            this.is_over = true;
                        } else if this.more.len() >= FULL {
                            return Poll::Ready(this.held().map(|held| Ok(Frame::data(held))));
                        }
                    }
                    Err(trailers) => this.next = Some(Ok(trailers)),
                },
                Poll::Ready(Some(Err(error))) => this.next = Some(Err(error)),
                Poll::Ready(None) => this.is_over = true,
                Poll::Pending => {
                    if this.is_empty() {
                        return Poll::Pending;
                    }
                    if !this.pays_off && this.pause > 0 {
                        this.pause -= 1;
                    } else if this.rounds < ROUNDS
                        && this.since.get_or_insert_with(Instant::now).elapsed() < LONGEST
                    {
                        this.rounds += 1;
                        cx.waker().wake_by_ref();
                        return Poll::Pending;
                    } else {
                        this.pays_off = this.pieces > 1;
                        this.pause = PAUSE;
                    }
                    return Poll::Ready(this.held().map(|held| Ok(Frame::data(held))));
                }
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        self.is_empty() && self.next.is_none() && (self.is_over || self.inner.is_end_stream())
    }
}
