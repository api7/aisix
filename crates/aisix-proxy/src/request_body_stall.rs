//! `downstream.request_body_stall_timeout_secs`: a client that stops sending
//! its request body part-way holds the connection and everything the request
//! has reserved, because the handler waits for the rest of the body.
//!
//! The time runs only while something is waiting for the body, and starts
//! over with every arrival, so the length of an upload is not bounded.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes, HttpBody};
use tokio::sync::oneshot;
use tokio::time::Sleep;

struct StallBody {
    inner: Body,
    limit: Duration,
    timer: Option<Pin<Box<Sleep>>>,
    stalled: Option<oneshot::Sender<()>>,
}

/// Watch `body`, returning it with a future that resolves when it stalls
/// (and never otherwise). Whoever holds the future answers the client and
/// drops the handler; the body itself fails only if nobody does.
pub(crate) fn watched(body: Body, limit: Duration) -> (Body, impl Future<Output = ()>) {
    let (tx, rx) = oneshot::channel();
    let body = Body::new(StallBody {
        inner: body,
        limit,
        timer: None,
        stalled: Some(tx),
    });
    let stalled = async {
        if rx.await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    (body, stalled)
}

impl HttpBody for StallBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Bytes>, axum::Error>>> {
        let me = &mut *self;
        if let Poll::Ready(frame) = Pin::new(&mut me.inner).poll_frame(cx) {
            me.timer = None;
            return Poll::Ready(frame);
        }
        let limit = me.limit;
        let timer = me
            .timer
            .get_or_insert_with(|| Box::pin(tokio::time::sleep(limit)));
        if timer.as_mut().poll(cx).is_pending() {
            return Poll::Pending;
        }
        me.timer = None;
        match me.stalled.take().map(|tx| tx.send(())) {
            Some(Ok(())) => Poll::Pending,
            _ => Poll::Ready(Some(Err(axum::Error::new(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "no request body data arrived in time",
            ))))),
        }
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}
