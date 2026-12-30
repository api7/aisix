//! The WebSocket transport of the realtime sessions, on both legs.
//!
//! tungstenite reads and writes through two buffers that grow to the largest
//! message they have carried and never shrink, so a session that relayed one
//! image keeps a multiple of its size until it ends. [`Socket`] replaces the
//! protocol state, buffers included, once such a message has gone through.
//! That is lossless only while tungstenite holds no byte of a later frame,
//! which [`FrameAligned`] ensures by never letting one read cross a frame's
//! end.

use std::io;
use std::pin::Pin;
use std::task::{ready, Context, Poll};

use axum::extract::ws::rejection::WebSocketUpgradeRejection;
use axum::extract::ws::WebSocketUpgrade;
use axum::extract::FromRequestParts;
use axum::http::{header, request::Parts, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use futures::{FutureExt as _, Sink, SinkExt as _, Stream, StreamExt as _};
use hyper::upgrade::{OnUpgrade, Upgraded};
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio_tungstenite::tungstenite::handshake::derive_accept_key;
use tokio_tungstenite::tungstenite::protocol::{Role, WebSocketConfig};
use tokio_tungstenite::tungstenite::{Error, Message};
use tokio_tungstenite::WebSocketStream;

/// The largest message a session relays, in one frame or several.
const MAX_MESSAGE_BYTES: usize = 64 << 20;

/// The message size above which the transport's buffers are given back.
const LARGE_MESSAGE_BYTES: usize = 64 << 10;

const READ_BUFFER_BYTES: usize = 4096;

fn config() -> WebSocketConfig {
    WebSocketConfig {
        max_message_size: Some(MAX_MESSAGE_BYTES),
        max_frame_size: Some(MAX_MESSAGE_BYTES),
        ..Default::default()
    }
}

/// The caller's end of a session.
pub(super) type ClientSocket = Socket<TokioIo<Upgraded>>;

/// A WebSocket upgrade request axum's own extractor accepts.
pub(crate) struct Upgrade {
    on_upgrade: OnUpgrade,
    headers: HeaderMap,
}

#[axum::async_trait]
impl<S: Send + Sync> FromRequestParts<S> for Upgrade {
    type Rejection = WebSocketUpgradeRejection;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        let on_upgrade = parts.extensions.get::<OnUpgrade>().cloned();
        WebSocketUpgrade::from_request_parts(parts, state).await?;
        Ok(Self {
            on_upgrade: on_upgrade.expect("the extractor accepts no request without one"),
            headers: parts.headers.clone(),
        })
    }
}

impl Upgrade {
    /// Accept the upgrade and run `session` on a task of its own. `protocol` is
    /// echoed when the caller offered it.
    pub(super) fn accept<F>(
        self,
        protocol: Option<&'static str>,
        session: impl FnOnce(ClientSocket) -> F + Send + 'static,
    ) -> Response
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let Self {
            on_upgrade,
            headers,
        } = self;
        let key = headers
            .get(header::SEC_WEBSOCKET_KEY)
            .map(HeaderValue::as_bytes)
            .unwrap_or_default();
        let accept = HeaderValue::from_str(&derive_accept_key(key)).expect("base64 is a header");
        let offered = |name: &&str| {
            headers
                .get_all(header::SEC_WEBSOCKET_PROTOCOL)
                .iter()
                .filter_map(|value| value.to_str().ok())
                .flat_map(|value| value.split(','))
                .any(|item| item.trim() == *name)
        };
        let mut response = (
            StatusCode::SWITCHING_PROTOCOLS,
            [
                (header::CONNECTION, HeaderValue::from_static("upgrade")),
                (header::UPGRADE, HeaderValue::from_static("websocket")),
                (header::SEC_WEBSOCKET_ACCEPT, accept),
            ],
        )
            .into_response();
        if let Some(name) = protocol.filter(offered) {
            response.headers_mut().insert(
                header::SEC_WEBSOCKET_PROTOCOL,
                HeaderValue::from_static(name),
            );
        }
        tokio::spawn(async move {
            if let Ok(upgraded) = on_upgrade.await {
                let io = FrameAligned::after_handshake(TokioIo::new(upgraded));
                session(Socket::new(io, Role::Server)).await;
            }
        });
        response
    }
}

/// A WebSocket whose buffers go back to the allocator after a large message.
pub(super) struct Socket<S> {
    inner: WebSocketStream<FrameAligned<S>>,
    role: Role,
    /// A large message went through since the buffers were last replaced.
    grown: bool,
    /// A Close went either way, or the stream failed: the protocol state is no
    /// longer the initial one.
    ending: bool,
}

impl<S: AsyncRead + AsyncWrite + Unpin> Socket<S> {
    /// `io` stands right after the handshake.
    pub(super) fn new(io: FrameAligned<S>, role: Role) -> Self {
        Self {
            inner: open(io, role),
            role,
            grown: false,
            ending: false,
        }
    }

    fn note(&mut self, message: &Message) {
        self.grown |= message.len() > LARGE_MESSAGE_BYTES;
        self.ending |= message.is_close();
    }

    fn release_buffers(&mut self, cx: &mut Context<'_>) {
        if !self.grown || self.ending || !self.inner.get_ref().between_messages() {
            return;
        }
        // What is still queued is written by the caller's own flush, or by a
        // later call here.
        if !matches!(self.inner.poll_flush_unpin(cx), Poll::Ready(Ok(()))) {
            return;
        }
        let io = self.inner.get_mut().take();
        self.inner = open(io, self.role);
        self.grown = false;
    }
}

fn open<S: AsyncRead + AsyncWrite + Unpin>(
    io: FrameAligned<S>,
    role: Role,
) -> WebSocketStream<FrameAligned<S>> {
    WebSocketStream::from_raw_socket(io, role, Some(config()))
        .now_or_never()
        .expect("wrapping an open stream waits for nothing")
}

impl<S: AsyncRead + AsyncWrite + Unpin> Stream for Socket<S> {
    type Item = Result<Message, Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.release_buffers(cx);
        let item = ready!(self.inner.poll_next_unpin(cx));
        match &item {
            Some(Ok(message)) => self.note(message),
            Some(Err(_)) | None => self.ending = true,
        }
        Poll::Ready(item)
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin> Sink<Message> for Socket<S> {
    type Error = Error;

    fn poll_ready(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        self.inner.poll_ready_unpin(cx)
    }

    fn start_send(mut self: Pin<&mut Self>, message: Message) -> Result<(), Error> {
        self.note(&message);
        self.inner.start_send_unpin(message)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        self.inner.poll_flush_unpin(cx)
    }

    fn poll_close(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        self.ending = true;
        self.inner.poll_close_unpin(cx)
    }
}

/// Where the next byte of the inbound stream falls.
enum Position {
    /// In the HTTP response head; `line_empty` while the current line has no
    /// byte yet.
    Head {
        line_empty: bool,
    },
    FrameHeader,
    /// In a frame's payload, with this many bytes left.
    Payload(u64),
}

/// A byte stream that hands out inbound bytes up to the end of a frame at a
/// time. It changes no byte, so what is not WebSocket framing (the body of a
/// refused upgrade) reads through it as it came.
pub(super) struct FrameAligned<S> {
    /// `None` once taken.
    io: Option<S>,
    buf: Vec<u8>,
    /// The part of `buf` not handed out yet.
    unread: std::ops::Range<usize>,
    position: Position,
    header: [u8; 14],
    header_len: usize,
    /// Between the fragments of a message.
    fragmented: bool,
}

impl<S> FrameAligned<S> {
    /// A stream whose next inbound byte starts a frame.
    pub(super) fn after_handshake(io: S) -> Self {
        Self::at(io, Position::FrameHeader)
    }

    /// A stream whose next inbound byte starts the handshake's HTTP response.
    pub(super) fn before_response(io: S) -> Self {
        Self::at(io, Position::Head { line_empty: false })
    }

    fn at(io: S, position: Position) -> Self {
        Self {
            io: Some(io),
            buf: vec![0; READ_BUFFER_BYTES],
            unread: 0..0,
            position,
            header: [0; 14],
            header_len: 0,
            fragmented: false,
        }
    }

    pub(super) fn take(&mut self) -> Self {
        Self {
            io: self.io.take(),
            buf: std::mem::take(&mut self.buf),
            unread: std::mem::take(&mut self.unread),
            position: std::mem::replace(&mut self.position, Position::FrameHeader),
            header: self.header,
            header_len: std::mem::take(&mut self.header_len),
            fragmented: std::mem::take(&mut self.fragmented),
        }
    }

    /// Whether everything handed out so far ends with a complete message.
    fn between_messages(&self) -> bool {
        matches!(self.position, Position::FrameHeader) && self.header_len == 0 && !self.fragmented
    }

    fn io(&mut self) -> Pin<&mut S>
    where
        S: Unpin,
    {
        Pin::new(self.io.as_mut().expect("a taken stream is not used"))
    }

    /// Follow `bytes` up to the end of the head or frame they are in; returns
    /// how many of them that is.
    fn advance(&mut self, bytes: &[u8]) -> usize {
        let mut n = 0;
        while n < bytes.len() {
            match &mut self.position {
                Position::Head { line_empty } => {
                    let byte = bytes[n];
                    n += 1;
                    match byte {
                        b'\n' if *line_empty => {
                            self.position = Position::FrameHeader;
                            return n;
                        }
                        b'\n' => *line_empty = true,
                        b'\r' => {}
                        _ => *line_empty = false,
                    }
                }
                Position::FrameHeader => {
                    self.header[self.header_len] = bytes[n];
                    self.header_len += 1;
                    n += 1;
                    let Some(payload) = self.end_header() else {
                        continue;
                    };
                    if payload == 0 {
                        return n;
                    }
                    self.position = Position::Payload(payload);
                }
                Position::Payload(left) => {
                    let taken = (bytes.len() - n).min(usize::try_from(*left).unwrap_or(usize::MAX));
                    n += taken;
                    *left -= taken as u64;
                    if *left == 0 {
                        self.position = Position::FrameHeader;
                        return n;
                    }
                }
            }
        }
        n
    }

    /// The payload length, once the header (RFC 6455 §5.2) is complete.
    fn end_header(&mut self) -> Option<u64> {
        let header = &self.header[..self.header_len];
        let (&first, &second) = (header.first()?, header.get(1)?);
        let extended = match second & 0x7f {
            126 => 2,
            127 => 8,
            _ => 0,
        };
        let mask = if second & 0x80 != 0 { 4 } else { 0 };
        if header.len() < 2 + extended + mask {
            return None;
        }
        let payload = match extended {
            0 => u64::from(second & 0x7f),
            _ => header[2..2 + extended]
                .iter()
                .fold(0, |len, byte| len << 8 | u64::from(*byte)),
        };
        // Control frames (opcode 8 and up) may come between fragments.
        if first & 0x0f < 8 {
            self.fragmented = first & 0x80 == 0;
        }
        self.header_len = 0;
        Some(payload)
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for FrameAligned<S> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        out: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if this.unread.is_empty() {
            // Within a long payload there is no boundary to look for.
            if matches!(this.position, Position::Payload(left) if left >= out.remaining() as u64) {
                let before = out.filled().len();
                ready!(this.io().poll_read(cx, out))?;
                this.advance(&out.filled()[before..]);
                return Poll::Ready(Ok(()));
            }
            let mut buf = std::mem::take(&mut this.buf);
            let mut read = ReadBuf::new(&mut buf);
            let outcome = this.io().poll_read(cx, &mut read);
            let filled = read.filled().len();
            this.buf = buf;
            ready!(outcome)?;
            this.unread = 0..filled;
        }
        let start = this.unread.start;
        let end = this.unread.end.min(start + out.remaining());
        let buf = std::mem::take(&mut this.buf);
        let taken = this.advance(&buf[start..end]);
        out.put_slice(&buf[start..start + taken]);
        this.buf = buf;
        this.unread.start += taken;
        Poll::Ready(Ok(()))
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for FrameAligned<S> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.get_mut().io().poll_write(cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.get_mut().io().poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.get_mut().io().poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_tungstenite::tungstenite::protocol::frame::coding::{Data, OpCode};
    use tokio_tungstenite::tungstenite::protocol::frame::Frame;

    /// Messages around every length encoding and the size that replaces the
    /// buffers, sent back to back, with one split around a ping.
    #[tokio::test]
    async fn every_message_survives_the_buffers_being_replaced() {
        let (near, far) = tokio::io::duplex(1000);
        let mut socket = Socket::new(FrameAligned::after_handshake(near), Role::Server);
        let mut peer = WebSocketStream::from_raw_socket(far, Role::Client, None).await;

        let fragment = |text: &str, op, last| {
            Message::Frame(Frame::message(
                text.as_bytes().to_vec(),
                OpCode::Data(op),
                last,
            ))
        };
        let text = |n: usize| Message::Text("x".repeat(n));
        let mut sent = Vec::new();
        let mut expected = Vec::new();
        for n in [
            0,
            1,
            125,
            126,
            LARGE_MESSAGE_BYTES + 1,
            0,
            65_535,
            65_536,
            200_000,
            3,
        ] {
            sent.push(text(n));
            expected.push(text(n));
        }
        let large = "y".repeat(LARGE_MESSAGE_BYTES);
        sent.extend([
            fragment(&large, Data::Text, false),
            Message::Ping(b"mid".to_vec()),
            fragment(&large, Data::Continue, false),
            fragment("", Data::Continue, true),
            text(7),
        ]);
        expected.extend([
            Message::Ping(b"mid".to_vec()),
            Message::Text(large.repeat(2)),
            text(7),
        ]);

        let peer = async {
            for message in sent {
                peer.send(message).await.unwrap();
            }
            let mut replies = Vec::new();
            while replies.len() < 14 {
                replies.push(peer.next().await.unwrap().unwrap());
            }
            replies
        };
        let relay = async {
            let mut read = Vec::new();
            while read.len() < expected.len() {
                read.push(socket.next().await.unwrap().unwrap());
            }
            // Large ones on the way out too, with a pong already queued.
            for n in 0..13 {
                socket.send(text(n * 20_000)).await.unwrap();
            }
            (read, socket)
        };
        let ((read, mut socket), replies) = tokio::join!(relay, peer);
        assert!(read == expected, "a message was lost or altered");
        let texts: Vec<usize> = replies
            .iter()
            .filter(|m| m.is_text())
            .map(Message::len)
            .collect();
        assert_eq!(texts, (0..13).map(|n| n * 20_000).collect::<Vec<_>>());
        assert_eq!(
            replies.iter().filter(|m| m.is_pong()).count(),
            1,
            "the ping between two fragments is answered"
        );
        assert!(socket.grown);
        assert!(socket.next().now_or_never().is_none());
        assert!(!socket.grown, "the buffers are replaced while idle");
    }

    #[tokio::test]
    async fn a_response_head_and_the_frame_behind_it_are_read_apart() {
        use tokio::io::AsyncReadExt as _;
        let head: &[u8] = b"HTTP/1.1 101 Switching Protocols\r\na: b\r\n\r\n";
        let stream = [head, b"\x81\x02hi\x89\x00"].concat();
        let mut aligned = FrameAligned::before_response(&stream[..]);
        let mut buf = [0; 256];
        for expected in [head, b"\x81\x02hi", b"\x89\x00", b""] {
            let n = aligned.read(&mut buf).await.unwrap();
            assert_eq!(&buf[..n], expected);
        }
    }
}
