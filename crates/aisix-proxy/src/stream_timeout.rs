//! Per-chunk read-timeout combinators for streaming upstreams (#554).
//!
//! Per-chunk streaming read-timeout: the deadline bounds the
//! wait for EACH chunk — the first one and every inter-chunk gap — and
//! resets after each successful read. Once a converted stream has given its
//! first chunk, anything the upstream sends is such a read, a heartbeat that
//! converts to no chunk included, as it is on a stream relayed as bytes. A *first-chunk* timeout lets the
//! caller fail over before any bytes reach the client (issue AC2); a
//! *mid-stream* timeout terminates the stream like any other upstream
//! error, because once the `200` is committed a clean fallback is no
//! longer possible.
//!
//! Two flavours:
//! - [`with_read_timeout`] for the typed [`ChatChunkStream`] path
//!   (`/v1/chat/completions`, cross-provider `/v1/messages`): a read
//!   timeout surfaces as [`BridgeError::Timeout`], which the SSE pump
//!   already renders as an error frame.
//! - [`with_read_timeout_bytes`] for the raw byte passthroughs
//!   (`/v1/responses`, native-Anthropic `/v1/messages`): a read timeout
//!   simply ends the forwarded byte stream (the client sees a truncated
//!   response); there is no in-band error frame to inject into an opaque
//!   passthrough.
//!
//! [`send_with_deadline`] bounds the connect phase of a raw passthrough so
//! a slow upstream that never returns response headers also fails over.

use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

use aisix_gateway::BridgeError;
use bytes::Bytes;
use futures::{Stream, StreamExt};

/// A typed upstream stream: [`ChatChunkStream`], or a native relay's frames.
pub(crate) type TypedStream<T> =
    std::pin::Pin<Box<dyn Stream<Item = Result<T, BridgeError>> + Send>>;

/// Wrap a [`TypedStream`] so each `next()` is bounded by `per_chunk`,
/// counted after the first item from the last thing the upstream sent.
/// On elapse, yield a single [`BridgeError::Timeout`] and end the stream.
/// `None` returns the stream unchanged (zero overhead on the hot path).
pub(crate) fn with_read_timeout<T: Send + 'static>(
    upstream: TypedStream<T>,
    per_chunk: Option<Duration>,
) -> TypedStream<T> {
    let Some(d) = per_chunk else {
        return upstream;
    };
    Box::pin(async_stream::stream! {
        // `ChatChunkStream` is a `Pin<Box<..>>`, hence `Unpin`; a plain
        // `mut` binding is enough to poll it via `StreamExt::next`.
        let mut upstream = upstream;
        let read = Arc::new(AtomicBool::new(false));
        let mut answering = false;
        loop {
            let mut idle = std::pin::pin!(tokio::time::sleep(d));
            let next = std::future::poll_fn(|cx| {
                let polled = aisix_gateway::response_tap::noting_reads(&read, || {
                    upstream.poll_next_unpin(cx)
                });
                if let Poll::Ready(item) = polled {
                    return Poll::Ready(Ok(item));
                }
                if read.swap(false, Ordering::Relaxed) && answering {
                    idle.as_mut().reset(tokio::time::Instant::now() + d);
                }
                idle.as_mut().poll(cx).map(Err)
            });
            match next.await {
                Ok(Some(item)) => {
                    answering = true;
                    yield item;
                }
                Ok(None) => break,
                Err(()) => {
                    yield Err(BridgeError::Timeout {
                        elapsed_ms: d.as_millis() as u64,
                        cause: String::new(),
                    });
                    break;
                }
            }
        }
    })
}

/// Sample `least_latency` with the time to the stream's first chunk, for a
/// stream committed to the caller before that chunk was awaited. `is_first`
/// tells the first chunk from a frame that precedes the answer. A stream that
/// fails earlier is counted by the failure it reports.
pub(crate) fn feed_first_chunk_latency<T: Send + 'static, E: Send + 'static>(
    upstream: std::pin::Pin<Box<dyn Stream<Item = Result<T, E>> + Send>>,
    runtime_status: &Arc<crate::health::ModelRuntimeStatusTracker>,
    model_id: &str,
    attempt_started: Instant,
    is_first: fn(&T) -> bool,
) -> std::pin::Pin<Box<dyn Stream<Item = Result<T, E>> + Send>> {
    if !runtime_status.bookkeeping_active() {
        return upstream;
    }
    let runtime_status = Arc::clone(runtime_status);
    let model_id = model_id.to_string();
    let mut waiting = true;
    Box::pin(upstream.inspect(move |item| {
        if waiting && item.as_ref().is_ok_and(is_first) {
            waiting = false;
            let latency_ms = crate::attempt::measured_ms(attempt_started.elapsed());
            runtime_status.record_latency(&model_id, latency_ms);
        }
    }))
}

/// Whether [`with_read_timeout_bytes`] ended its stream on a read
/// timeout. The truncated byte stream looks like a clean end to whoever
/// relays it, so this is how the relay's usage record learns the upstream
/// stalled.
#[derive(Clone, Default)]
pub(crate) struct ReadTimeoutSignal(Arc<AtomicU64>);

impl ReadTimeoutSignal {
    /// The elapsed read timeout, as the error it would have been on the
    /// typed path; `None` if the stream did not end on one.
    pub(crate) fn fired(&self) -> Option<BridgeError> {
        match self.0.load(Ordering::Relaxed) {
            0 => None,
            elapsed_ms => Some(BridgeError::Timeout {
                elapsed_ms,
                cause: String::new(),
            }),
        }
    }

    /// Take back an elapsed timeout that turned out not to be a failure.
    pub(crate) fn clear(&self) {
        self.0.store(0, Ordering::Relaxed);
    }
}

/// Wrap a raw byte stream (`reqwest::Response::bytes_stream()`) so each
/// `next()` is bounded by `per_chunk`. On elapse, end the stream and record
/// it on `signal`, from which the relay breaks the client's body off. `None`
/// is a pass-through.
pub(crate) fn with_read_timeout_bytes<S>(
    upstream: S,
    per_chunk: Option<Duration>,
    signal: ReadTimeoutSignal,
) -> impl Stream<Item = reqwest::Result<Bytes>> + Send
where
    S: Stream<Item = reqwest::Result<Bytes>> + Send + 'static,
{
    async_stream::stream! {
        let mut upstream = std::pin::pin!(upstream);
        loop {
            match per_chunk {
                Some(d) => match tokio::time::timeout(d, upstream.next()).await {
                    Ok(Some(item)) => yield item,
                    Ok(None) => break,
                    // Read timeout mid-passthrough: truncate the forwarded
                    // stream. We can't inject a typed error into opaque bytes.
                    Err(_) => {
                        signal.0.store((d.as_millis() as u64).max(1), Ordering::Relaxed);
                        break;
                    }
                },
                None => match upstream.next().await {
                    Some(item) => yield item,
                    None => break,
                },
            }
        }
    }
}

/// Send a raw-passthrough request, optionally bounding the connect phase
/// (everything up to and including response headers) by `deadline`. Maps
/// both reqwest's own timeout and the outer deadline to
/// [`BridgeError::Timeout`] so a slow connect fails over like the
/// Bridge-trait path. `started` anchors the reported elapsed time.
pub(crate) async fn send_with_deadline(
    req: reqwest::RequestBuilder,
    deadline: Option<Duration>,
    started: Instant,
) -> Result<reqwest::Response, BridgeError> {
    resolve_send(
        async {
            req.send()
                .await
                .map_err(|e| crate::dispatch::reqwest_error_to_bridge(&e, started))
        },
        deadline,
        started,
    )
    .await
}

pub(crate) fn send_prepared(
    request: aisix_gateway::headroom::Prepared,
    deadline: Option<Duration>,
    started: Instant,
) -> impl Future<Output = Result<reqwest::Response, BridgeError>> {
    resolve_send(
        request.send_with(move |e| crate::dispatch::reqwest_error_to_bridge(&e, started)),
        deadline,
        started,
    )
}

/// Not an `async fn`: that would store `send` once more for each branch.
fn resolve_send(
    send: impl Future<Output = Result<reqwest::Response, BridgeError>>,
    deadline: Option<Duration>,
    started: Instant,
) -> impl Future<Output = Result<reqwest::Response, BridgeError>> {
    use futures::future::{Either, FutureExt};
    match deadline {
        Some(d) => Either::Left(tokio::time::timeout(d, send).map(move |sent| match sent {
            Ok(res) => res,
            Err(_) => Err(BridgeError::Timeout {
                elapsed_ms: started.elapsed().as_millis() as u64,
                cause: String::new(),
            }),
        })),
        None => Either::Right(send),
    }
    .map(|sent| sent.map(aisix_gateway::tap_upstream_response))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stall past the per-chunk budget ends the byte stream exactly as it
    /// always did, and now also says so, carrying the budget it hit.
    #[tokio::test]
    async fn a_read_timeout_is_signalled() {
        let signal = ReadTimeoutSignal::default();
        let stalled = futures::stream::once(async { Ok::<_, reqwest::Error>(Bytes::from("a")) })
            .chain(futures::stream::pending());
        let out: Vec<_> =
            with_read_timeout_bytes(stalled, Some(Duration::from_millis(20)), signal.clone())
                .collect()
                .await;
        assert_eq!(out.len(), 1);
        match signal.fired() {
            Some(BridgeError::Timeout { elapsed_ms, .. }) => assert_eq!(elapsed_ms, 20),
            other => panic!("expected a timeout, got {other:?}"),
        }
    }

    /// A stream that ends on its own leaves the signal unset.
    #[tokio::test]
    async fn a_clean_end_is_not_a_read_timeout() {
        let signal = ReadTimeoutSignal::default();
        let done = futures::stream::iter([Ok::<_, reqwest::Error>(Bytes::from("a"))]);
        let _: Vec<_> = with_read_timeout_bytes(done, Some(Duration::from_secs(5)), signal.clone())
            .collect()
            .await;
        assert!(signal.fired().is_none());
    }
}
