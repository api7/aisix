//! Downstream SSE heartbeat for streaming responses (AISIX-Cloud#1126).
//!
//! A model that takes a long time to produce its first token leaves the
//! response connection silent, and a proxy between the client and the
//! gateway can decide the connection is idle and drop it. Emitting an SSE
//! comment on that silence keeps bytes moving without changing what the
//! client parses.
//!
//! The interval is a deployment property — it depends on what sits in
//! front of the gateway, not on which model was asked — so it is process-
//! wide, installed once at boot by [`init`], the same shape
//! `aisix_gateway::upstream_http` uses for the outbound connection layer.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use bytes::Bytes;
use futures::{Stream, StreamExt};

/// An SSE comment line. Valid mid-stream, ignored by every conforming
/// client, and the same bytes axum's `Sse` keep-alive writes by default,
/// so a bridged and a passthrough stream heartbeat identically.
const HEARTBEAT: &[u8] = b":\n\n";

/// The heartbeat of a Gemini stream: a response with no candidates. Google's
/// Python and Go SDKs fail the stream on a comment line.
pub(crate) const GEMINI_HEARTBEAT_DATA: &str = r#"{"candidates":[]}"#;

static INTERVAL: OnceLock<Option<Duration>> = OnceLock::new();

/// Install the process-wide heartbeat interval. `None` disables it.
/// Called once during boot, before any streaming response is built; later
/// calls are ignored.
pub fn init(interval: Option<Duration>) {
    let _ = INTERVAL.set(interval);
}

/// The active interval, defaulting to `DownstreamConfig`'s 15s when
/// [`init`] was never called (unit tests, embedded uses).
pub(crate) fn interval() -> Option<Duration> {
    *INTERVAL.get_or_init(|| Some(Duration::from_secs(15)))
}

/// Wrap an SSE byte stream so a silence longer than `interval` emits a
/// heartbeat comment instead of nothing. `None` returns a pass-through.
///
/// Only for streams the client parses as `text/event-stream`; injecting a
/// comment into an opaque binary passthrough (audio, images) would corrupt
/// it.
///
/// Unlike [`crate::stream_timeout::with_read_timeout_bytes`], which ends
/// the stream when the upstream goes quiet for too long, this keeps
/// waiting — the two compose, with the read timeout deciding when a silent
/// upstream has failed and this one keeping the connection warm until then.
pub(crate) fn with_heartbeat<S, E>(
    upstream: S,
    interval: Option<Duration>,
) -> impl Stream<Item = Result<Bytes, E>> + Send
where
    S: Stream<Item = Result<Bytes, E>> + Send + 'static,
    E: Send + 'static,
{
    heartbeat(upstream, interval, Arc::default(), HEARTBEAT.into())
}

/// [`with_heartbeat`] for a Gemini stream ([`GEMINI_HEARTBEAT_DATA`]).
pub(crate) fn with_gemini_heartbeat<S, E>(
    upstream: S,
    interval: Option<Duration>,
) -> impl Stream<Item = Result<Bytes, E>> + Send
where
    S: Stream<Item = Result<Bytes, E>> + Send + 'static,
    E: Send + 'static,
{
    let frame = format!("data: {GEMINI_HEARTBEAT_DATA}\n\n");
    heartbeat(upstream, interval, Arc::default(), frame.into())
}

/// [`with_heartbeat`] for a relay that strips bytes off the stream, and so
/// knows better than its output does whether the last chunk ended inside an
/// event (`mid_event`). Neither sends a heartbeat inside an event, where the
/// comment would land in the middle of its data.
pub(crate) fn with_heartbeat_between_events<S, E>(
    upstream: S,
    interval: Option<Duration>,
    mid_event: Arc<AtomicBool>,
) -> impl Stream<Item = Result<Bytes, E>> + Send
where
    S: Stream<Item = Result<Bytes, E>> + Send + 'static,
    E: Send + 'static,
{
    heartbeat(upstream, interval, mid_event, HEARTBEAT.into())
}

fn heartbeat<S, E>(
    upstream: S,
    interval: Option<Duration>,
    mid_event: Arc<AtomicBool>,
    frame: Bytes,
) -> impl Stream<Item = Result<Bytes, E>> + Send
where
    S: Stream<Item = Result<Bytes, E>> + Send + 'static,
    E: Send + 'static,
{
    async_stream::stream! {
        let mut upstream = std::pin::pin!(upstream);
        let mut tail = EventTail::default();
        loop {
            match interval {
                None => match upstream.next().await {
                    Some(item) => yield item,
                    None => break,
                },
                Some(d) => match tokio::time::timeout(d, upstream.next()).await {
                    Ok(Some(item)) => {
                        if let Ok(chunk) = &item {
                            tail.push(chunk);
                        }
                        yield item;
                    }
                    Ok(None) => break,
                    Err(_) if tail.is_mid_event() || mid_event.load(Ordering::Relaxed) => {}
                    Err(_) => yield Ok(frame.clone()),
                },
            }
        }
    }
}

/// The last bytes sent, enough to tell whether they end an event: a blank line
/// in any of the three line endings.
#[derive(Default)]
struct EventTail {
    last: [u8; 3],
    len: usize,
}

impl EventTail {
    fn push(&mut self, chunk: &[u8]) {
        for byte in &chunk[chunk.len().saturating_sub(self.last.len())..] {
            self.last.rotate_left(1);
            self.last[2] = *byte;
            self.len += 1;
        }
    }

    fn is_mid_event(&self) -> bool {
        self.len > 0
            && !matches!(
                self.last,
                [_, b'\n', b'\n'] | [_, b'\r', b'\r'] | [b'\n', b'\r', b'\n']
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A relay that passes bytes on as they arrive can stop inside an event;
    /// a comment there would cut its data in two.
    #[tokio::test(start_paused = true)]
    async fn a_pause_inside_an_event_emits_nothing() {
        for (first, rest) in [
            ("data: {\"text\": \"he", "llo\"}\n\n"),
            ("data: 1\n", "\n"),
            ("data: 1\r\n\r", "\n"),
        ] {
            let upstream = async_stream::stream! {
                yield Ok::<_, std::io::Error>(Bytes::from_static(first.as_bytes()));
                tokio::time::sleep(Duration::from_millis(250)).await;
                yield Ok(Bytes::from_static(rest.as_bytes()));
                tokio::time::sleep(Duration::from_millis(150)).await;
            };
            let out: Vec<_> = with_heartbeat(upstream, Some(Duration::from_millis(100)))
                .map(|r| String::from_utf8(r.unwrap().to_vec()).unwrap())
                .collect()
                .await;
            assert_eq!(out.concat(), format!("{first}{rest}:\n\n"));
        }
    }

    /// The point of the module: an upstream that says nothing for longer
    /// than the interval still puts bytes on the wire.
    #[tokio::test(start_paused = true)]
    async fn silence_emits_heartbeats_until_the_chunk_arrives() {
        let upstream = async_stream::stream! {
            tokio::time::sleep(Duration::from_millis(250)).await;
            yield Ok::<_, std::io::Error>(Bytes::from_static(b"data: hi\n\n"));
        };
        let out: Vec<_> = with_heartbeat(upstream, Some(Duration::from_millis(100)))
            .collect()
            .await;
        let frames: Vec<Bytes> = out.into_iter().map(|r| r.unwrap()).collect();
        assert_eq!(
            frames,
            vec![
                Bytes::from_static(HEARTBEAT),
                Bytes::from_static(HEARTBEAT),
                Bytes::from_static(b"data: hi\n\n"),
            ],
        );
    }

    #[tokio::test(start_paused = true)]
    async fn silence_inside_an_event_emits_nothing_until_it_ends() {
        let mid_event = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&mid_event);
        let upstream = async_stream::stream! {
            flag.store(true, Ordering::Relaxed);
            yield Ok::<_, std::io::Error>(Bytes::from_static(b"data: {\"a\":"));
            tokio::time::sleep(Duration::from_millis(250)).await;
            flag.store(false, Ordering::Relaxed);
            yield Ok(Bytes::from_static(b"1}\n\n"));
            tokio::time::sleep(Duration::from_millis(150)).await;
        };
        let out: Vec<_> =
            with_heartbeat_between_events(upstream, Some(Duration::from_millis(100)), mid_event)
                .collect()
                .await;
        let sent: Vec<Bytes> = out.into_iter().map(|r| r.unwrap()).collect();
        assert_eq!(sent.concat(), b"data: {\"a\":1}\n\n:\n\n");
    }

    /// A stream that keeps producing must not have anything injected —
    /// the heartbeat exists for silence only.
    #[tokio::test(start_paused = true)]
    async fn a_busy_stream_is_forwarded_verbatim() {
        let upstream = async_stream::stream! {
            for i in 0..3u8 {
                tokio::time::sleep(Duration::from_millis(10)).await;
                yield Ok::<_, std::io::Error>(Bytes::from(vec![i]));
            }
        };
        let out: Vec<_> = with_heartbeat(upstream, Some(Duration::from_millis(100)))
            .collect()
            .await;
        let frames: Vec<Vec<u8>> = out.into_iter().map(|r| r.unwrap().to_vec()).collect();
        assert_eq!(frames, vec![vec![0], vec![1], vec![2]]);
    }

    #[tokio::test(start_paused = true)]
    async fn disabled_interval_is_a_pass_through() {
        let upstream = async_stream::stream! {
            tokio::time::sleep(Duration::from_secs(60)).await;
            yield Ok::<_, std::io::Error>(Bytes::from_static(b"data: hi\n\n"));
        };
        let out: Vec<_> = with_heartbeat(upstream, None).collect().await;
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].as_ref().unwrap(),
            &Bytes::from_static(b"data: hi\n\n")
        );
    }

    /// The heartbeat must not swallow the stream's terminal error — that
    /// is what tells the client the response ended badly.
    #[tokio::test(start_paused = true)]
    async fn a_terminal_error_still_reaches_the_client() {
        let upstream = async_stream::stream! {
            tokio::time::sleep(Duration::from_millis(150)).await;
            yield Err(std::io::Error::other("upstream died"));
        };
        let out: Vec<_> = with_heartbeat(upstream, Some(Duration::from_millis(100)))
            .collect()
            .await;
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].as_ref().unwrap(), &Bytes::from_static(HEARTBEAT));
        assert!(out[1].is_err());
    }
}
