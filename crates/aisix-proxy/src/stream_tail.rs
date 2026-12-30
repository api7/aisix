//! What a live-forwarded stream still does once its answer is out: the
//! end-of-stream output check of a chain that only observes, then the usage
//! record that carries the result.
//!
//! The relay generator runs that work after its last frame, where the client
//! would wait for it to see the response end, and a client that closes on the
//! terminal event would cancel it. [`StreamTail`] moves it off the connection
//! instead: the response ends as soon as the generator has nothing left to
//! send, and the generator is driven to its end on a task of its own.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::Duration;

use futures::{Stream, StreamExt};
use tracing::Instrument;

use crate::health::LivezState;

/// How long the detached work may take. Every remote rule has its own timeout
/// and this only bounds their sum; past it the usage record goes out with the
/// observations made so far.
const TAIL_BOUND: Duration = Duration::from_secs(30);

/// Frames are still to come: an abandoned stream is dropped.
const SENDING: u8 = 0;
/// The terminal event is out; the upstream may not have closed yet.
const TERMINAL: u8 = 1;
/// Nothing more goes to the client.
const OVER: u8 = 2;

/// One stream's handle, shared by its generator, its body and its completion.
#[derive(Clone)]
pub(crate) struct StreamTail(Arc<Inner>);

struct Inner {
    state: AtomicU8,
    livez: Arc<LivezState>,
    /// The request's, for what the detached work logs.
    span: tracing::Span,
    holds: Mutex<Option<Box<dyn Send>>>,
}

impl StreamTail {
    /// `holds` lives as long as the response does: until the completion runs
    /// ([`Self::release`]), or until the answer is out and only the check is
    /// left. The caller's next request must not find its concurrency slot
    /// taken by a check it is not waiting for.
    pub(crate) fn new(livez: &Arc<LivezState>, holds: impl Send + 'static) -> Self {
        Self(Arc::new(Inner {
            state: AtomicU8::new(SENDING),
            livez: Arc::clone(livez),
            span: tracing::Span::current(),
            holds: Mutex::new(Some(Box::new(holds))),
        }))
    }

    /// The next frame ends the answer: a client that leaves after it no
    /// longer cancels the rest.
    pub(crate) fn terminal(&self) {
        self.0.state.fetch_max(TERMINAL, Ordering::Relaxed);
    }

    /// The generator sends nothing after this, so the response can end
    /// without it.
    pub(crate) fn over(&self) {
        self.0.state.store(OVER, Ordering::Relaxed);
    }

    pub(crate) fn release(&self) {
        let holds = self
            .0
            .holds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        drop(holds);
    }

    pub(crate) fn wrap<S>(&self, stream: S) -> TailedStream<S::Item>
    where
        S: Stream + Send + 'static,
        S::Item: 'static,
    {
        TailedStream {
            inner: Some(Box::pin(stream)),
            tail: self.clone(),
        }
    }

    fn state(&self) -> u8 {
        self.0.state.load(Ordering::Relaxed)
    }

    /// Drive `rest` to its end off the connection, discarding what it yields.
    fn finish_detached<T: 'static>(&self, mut rest: Pin<Box<dyn Stream<Item = T> + Send>>) {
        self.release();
        crate::attribution::note_response_over();
        // Outside a runtime the drop itself is the end of the stream.
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        // The request stays counted: a drain waits for its usage record.
        let drain = crate::DrainGuard::new(Arc::clone(&self.0.livez));
        let work = async move {
            let drained =
                tokio::time::timeout(TAIL_BOUND, async { while rest.next().await.is_some() {} })
                    .await;
            if drained.is_err() {
                tracing::warn!(
                    guardrail_hook = "output",
                    bound_secs = TAIL_BOUND.as_secs(),
                    "the output check of a finished stream took too long; \
                     its observations are incomplete",
                );
            }
            // The generator's completion, when the bound cut it, runs here.
            drop(rest);
            drop(drain);
        }
        .instrument(self.0.span.clone());
        let work: Pin<Box<dyn Future<Output = ()> + Send>> = match crate::attribution::handle() {
            Some(cell) => Box::pin(crate::attribution::scope(cell, work)),
            None => Box::pin(work),
        };
        self.0.livez.spawn_background(work);
    }
}

pub(crate) struct TailedStream<T: 'static> {
    /// `None` once the stream ended or went on without the connection.
    inner: Option<Pin<Box<dyn Stream<Item = T> + Send>>>,
    tail: StreamTail,
}

impl<T: 'static> Stream for TailedStream<T> {
    type Item = T;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<T>> {
        let Some(inner) = self.inner.as_mut() else {
            return Poll::Ready(None);
        };
        match inner.as_mut().poll_next(cx) {
            Poll::Ready(None) => {
                self.inner = None;
                Poll::Ready(None)
            }
            Poll::Pending if self.tail.state() == OVER => {
                if let Some(rest) = self.inner.take() {
                    self.tail.finish_detached(rest);
                }
                Poll::Ready(None)
            }
            other => other,
        }
    }
}

impl<T: 'static> Drop for TailedStream<T> {
    fn drop(&mut self) {
        let Some(rest) = self.inner.take() else {
            return;
        };
        if self.tail.state() >= TERMINAL {
            self.tail.finish_detached(rest);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::oneshot;

    /// Two frames, a wait on `gate`, then `done`.
    fn relay(
        tail: &StreamTail,
        gate: oneshot::Receiver<()>,
        done: oneshot::Sender<()>,
    ) -> TailedStream<u8> {
        let generator = tail.clone();
        tail.wrap(async_stream::stream! {
            yield 1;
            generator.terminal();
            yield 2;
            generator.over();
            let _ = gate.await;
            let _ = done.send(());
        })
    }

    struct Hold(Option<oneshot::Sender<()>>);
    impl Drop for Hold {
        fn drop(&mut self) {
            let _ = self.0.take().map(|tx| tx.send(()));
        }
    }

    #[tokio::test]
    async fn the_response_ends_and_frees_its_holds_while_the_tail_goes_on() {
        for read_to_end in [true, false] {
            let (held, freed) = oneshot::channel();
            let livez = Arc::new(LivezState::default());
            let tail = StreamTail::new(&livez, Hold(Some(held)));
            let (open, gate) = oneshot::channel();
            let (done, finished) = oneshot::channel();
            let mut stream = relay(&tail, gate, done);
            assert_eq!(stream.next().await, Some(1));
            assert_eq!(stream.next().await, Some(2));
            if read_to_end {
                assert_eq!(stream.next().await, None);
            }
            drop(stream);
            freed.await.unwrap();
            assert_eq!(livez.in_flight(), 1, "a drain waits for the tail");
            open.send(()).unwrap();
            finished.await.expect("the tail ran to its end");
            assert!(livez.finish_background().await);
            assert_eq!(livez.in_flight(), 0);
        }
    }

    #[tokio::test]
    async fn a_client_that_leaves_before_the_terminal_event_ends_the_stream() {
        let livez = Arc::new(LivezState::default());
        let tail = StreamTail::new(&livez, ());
        let (_open, gate) = oneshot::channel();
        let (done, finished) = oneshot::channel();
        let mut stream = relay(&tail, gate, done);
        assert_eq!(stream.next().await, Some(1));
        drop(stream);
        assert!(finished.await.is_err());
    }
}
