//! Server-Sent Events framing, shared by every stream reader in the gateway.
//!
//! One implementation of the event-stream rules
//! (<https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation>),
//! at two levels:
//!
//! - **Framing** — [`find_frame_end`], [`split_frame_end`] and the
//!   incremental [`SseFrameSplitter`] cut a byte stream into frames. A line
//!   ends in `\r\n`, `\n` or a bare `\r`, and a blank line ends a frame. A
//!   frame is handed back as the upstream's own bytes, terminator included,
//!   so a relay that forwards frames forwards the stream unchanged.
//! - **Fields** — [`lines`], [`parse_field`], [`data_ranges`] and
//!   [`parse_frame`] read one frame: `:` comment lines, `field: value` with
//!   one leading space stripped, a line without a colon as a field with an
//!   empty value, `data` lines joined with `\n` (an empty one included), and
//!   the last `event` / `id` / `retry`.
//!
//! Both work on bytes. Nothing here decodes UTF-8: a caller decodes a
//! complete frame or payload, never a network chunk, under its own policy.
//! Nor does anything here know `[DONE]` — that sentinel is OpenAI's payload,
//! not SSE framing, and [`SseDecoder`] is the layer that recognises it.
//!
//! Two liberties, both only reachable by a non-conformant upstream:
//!
//! - A leading UTF-8 BOM is skipped at the start of ANY frame, not only the
//!   stream's first: a frame parsed on its own cannot know whether it opened
//!   the stream, and a BOM mid-stream has no other reading.
//! - When the blank line that ends a frame is a `\r` that is the last
//!   buffered byte, the frame is complete — the spec reads a lone `\r` as a
//!   line — so it is released rather than held for a `\n` that may never
//!   come. If that `\n` does follow, it is the tail of the same `\r\n`: the
//!   splitter keeps it at the head of the next frame's bytes (so forwarded
//!   bytes are unchanged) without reading it as a blank line. The stateless
//!   [`find_frame_end`] cannot know, and returns it as an empty frame of its
//!   own, which parses to nothing.

use std::borrow::Cow;
use std::ops::Range;

/// Default bound on the bytes one frame may buffer before its terminating
/// blank line arrives. A stream has no total size, so the bound is per
/// frame: it is the only thing an upstream that never ends a frame can grow.
/// Generous on purpose — a terminal Responses-API event carries the whole
/// response, and an image model can stream base64 — so only a stream that
/// has stopped framing reaches it.
pub const MAX_SSE_FRAME_BYTES: usize = 16 * 1024 * 1024;

const UTF8_BOM: &[u8] = b"\xEF\xBB\xBF";

/// A frame outgrew its bound before its terminating blank line arrived.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("SSE frame exceeded {limit} bytes without a terminating blank line")]
pub struct SseFrameTooLarge {
    pub limit: usize,
}

/// The offset of the first line terminator byte in `bytes`.
pub(crate) fn line_end(bytes: &[u8]) -> Option<usize> {
    memchr::memchr2(b'\r', b'\n', bytes)
}

/// Scan `buf` from `from` for the blank line that ends a frame. Returns
/// `(blank_start, frame_end)`: where that blank line begins, and the offset
/// just past it.
///
/// The line state at `from` is read off the byte before it, which is all a
/// resumed scan needs: `from` is at a line start iff that byte ended a line,
/// and a `\n` at `from` is the tail of a `\r\n` iff that byte was `\r`.
fn scan(buf: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    let mut at_line_start = match from.checked_sub(1).map(|p| buf[p]) {
        None | Some(b'\n') => true,
        Some(b'\r') => {
            if buf.get(i) == Some(&b'\n') {
                i += 1;
            }
            true
        }
        Some(_) => false,
    };
    while let Some(off) = line_end(&buf[i..]) {
        let at = i + off;
        if off > 0 {
            at_line_start = false;
        }
        let len = if buf[at] == b'\r' && buf.get(at + 1) == Some(&b'\n') {
            2
        } else {
            1
        };
        if at_line_start {
            return Some((at, at + len));
        }
        at_line_start = true;
        i = at + len;
    }
    None
}

/// The offset just past the blank line that ends the first frame in `buf`
/// — the number of bytes to take as that frame — or `None` while no frame
/// is complete.
pub fn find_frame_end(buf: &[u8]) -> Option<usize> {
    scan(buf, 0).map(|(_, end)| end)
}

/// Like [`find_frame_end`], also saying where the frame's content ends:
/// `buf[..content_end]` is its lines without the last one's terminator, and
/// `buf[content_end..frame_end]` is that terminator plus the blank line —
/// the frame's separator, as the upstream wrote it.
pub fn split_frame_end(buf: &[u8]) -> Option<(usize, usize)> {
    let (blank, end) = scan(buf, 0)?;
    let content_end = if blank >= 2 && &buf[blank - 2..blank] == b"\r\n" {
        blank - 2
    } else {
        blank.saturating_sub(1)
    };
    Some((content_end, end))
}

/// Continue finding frame boundaries even when the caller no longer holds
/// the frame's earlier bytes. The capture advances past an oversized event
/// this way without buffering its payload or giving up on later events.
#[derive(Debug)]
pub(crate) struct FrameBoundary {
    line_start: bool,
    // A CR at the end of a chunk may be the first byte of CRLF. Keep it
    // with its LF, if one follows, so the captured separator stays intact.
    trailing_cr: Option<bool>,
}

impl Default for FrameBoundary {
    fn default() -> Self {
        Self {
            line_start: true,
            trailing_cr: None,
        }
    }
}

impl FrameBoundary {
    pub(crate) fn next_end(&mut self, bytes: &[u8]) -> Option<usize> {
        let mut from = 0;
        if let Some(blank) = self.trailing_cr.take() {
            from = usize::from(bytes.first() == Some(&b'\n'));
            if blank {
                return Some(from);
            }
        }
        while let Some(at) = line_end(&bytes[from..]) {
            let blank = self.line_start && at == 0;
            self.line_start = true;
            from += at + 1;
            if bytes[from - 1] == b'\r' {
                if from == bytes.len() {
                    self.trailing_cr = Some(blank);
                    return None;
                }
                from += usize::from(bytes[from] == b'\n');
            }
            if blank {
                return Some(from);
            }
        }
        if from < bytes.len() {
            self.line_start = false;
        }
        None
    }

    pub(crate) fn ends_with_blank_cr(&self) -> bool {
        self.trailing_cr == Some(true)
    }
}

/// Incremental splitter: push network chunks in, take complete frames out.
///
/// The scan resumes where the previous one stopped, so a frame that arrives
/// in many chunks costs one pass over its bytes, not one per chunk.
#[derive(Debug)]
pub struct SseFrameSplitter {
    buf: Vec<u8>,
    /// Bytes at the front of `buf` already taken as frames. Dropping them
    /// waits until no complete frame is left, so splitting a chunk of many
    /// frames moves its unconsumed tail once rather than once per frame.
    start: usize,
    /// Bytes of `buf[start..]` already scanned without finding a frame end.
    scanned: usize,
    /// The last frame ended on a `\r` at the end of a chunk. Stays set
    /// while its optional `\n` is the first buffered byte of the next frame.
    after_cr: bool,
    max_frame_bytes: usize,
}

impl SseFrameSplitter {
    pub fn new(max_frame_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            start: 0,
            scanned: 0,
            after_cr: false,
            max_frame_bytes,
        }
    }

    pub fn push(&mut self, chunk: &[u8]) {
        self.compact();
        self.buf.extend_from_slice(chunk);
    }

    /// The next complete frame, as the upstream's bytes up to and including
    /// its blank line. `Ok(None)` while the next frame is incomplete; `Err`
    /// once the incomplete frame has outgrown the bound. The bytes stay
    /// buffered either way — [`Self::take_rest`] hands them over.
    pub fn next_frame(&mut self) -> Result<Option<Vec<u8>>, SseFrameTooLarge> {
        let pending = &self.buf[self.start..];
        if self.after_cr && self.scanned == 0 && !pending.is_empty() {
            self.after_cr = pending[0] == b'\n';
            self.scanned = usize::from(self.after_cr);
        }
        match scan(pending, self.scanned) {
            Some((_, end)) => {
                // A frame that is most of the buffer takes the allocation
                // with it, and only the rest is copied.
                let frame = if self.start == 0 && end >= pending.len() - end {
                    let rest = self.buf[end..].to_vec();
                    self.buf.truncate(end);
                    let mut frame = std::mem::replace(&mut self.buf, rest);
                    frame.shrink_to_fit();
                    frame
                } else {
                    let frame = pending[..end].to_vec();
                    self.start += end;
                    frame
                };
                self.scanned = 0;
                self.after_cr = self.start == self.buf.len() && frame.last() == Some(&b'\r');
                Ok(Some(frame))
            }
            None => {
                self.compact();
                self.scanned = self.buf.len();
                if self.buf.len() > self.max_frame_bytes {
                    return Err(SseFrameTooLarge {
                        limit: self.max_frame_bytes,
                    });
                }
                Ok(None)
            }
        }
    }

    /// Drop the bytes already taken as frames.
    fn compact(&mut self) {
        if self.start > 0 {
            self.buf.drain(..self.start);
            self.start = 0;
        }
    }

    /// Whether nothing of a frame is buffered.
    pub fn at_frame_boundary(&self) -> bool {
        let pending = self.buffered();
        pending.is_empty() || (self.after_cr && pending == b"\n")
    }

    /// Raw buffered bytes, including any retained LF from the previous delimiter.
    pub fn buffered(&self) -> &[u8] {
        &self.buf[self.start..]
    }

    /// Take the buffered bytes — the unterminated tail at end-of-stream, or
    /// an oversized frame a caller releases rather than refuses.
    pub fn take_rest(&mut self) -> Vec<u8> {
        self.compact();
        self.scanned = 0;
        self.after_cr = false;
        std::mem::take(&mut self.buf)
    }
}

/// One line of a frame: `frame[start..end]` is its content,
/// `frame[end..term_end]` its terminator (empty on an unterminated last
/// line).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseLine {
    pub start: usize,
    pub end: usize,
    pub term_end: usize,
}

/// The lines of one frame, blank lines included. A leading BOM belongs to
/// no line; an empty unterminated tail is not a line.
pub fn lines(frame: &[u8]) -> impl Iterator<Item = SseLine> + '_ {
    let mut pos = if frame.starts_with(UTF8_BOM) {
        UTF8_BOM.len()
    } else {
        0
    };
    std::iter::from_fn(move || {
        if pos >= frame.len() {
            return None;
        }
        let start = pos;
        let (end, term_end) = match line_end(&frame[start..]) {
            Some(off) => {
                let end = start + off;
                let len = if frame[end] == b'\r' && frame.get(end + 1) == Some(&b'\n') {
                    2
                } else {
                    1
                };
                (end, end + len)
            }
            None => (frame.len(), frame.len()),
        };
        pos = term_end;
        Some(SseLine {
            start,
            end,
            term_end,
        })
    })
}

/// A line's field name and value. `None` for a blank line and a `:`
/// comment. A line with no colon is a field with an empty value; one space
/// after the colon is framing, not value.
pub fn parse_field(line: &[u8]) -> Option<(&[u8], &[u8])> {
    if line.is_empty() || line[0] == b':' {
        return None;
    }
    match memchr::memchr(b':', line) {
        Some(colon) => {
            let value = &line[colon + 1..];
            Some((&line[..colon], value.strip_prefix(b" ").unwrap_or(value)))
        }
        None => Some((line, &[])),
    }
}

/// Each `data` field's value in `frame`, as a byte range, in order — for a
/// caller that writes back into the frame rather than only reading it.
pub fn data_ranges(frame: &[u8]) -> Vec<Range<usize>> {
    lines(frame)
        .filter_map(|l| {
            let (name, value) = parse_field(&frame[l.start..l.end])?;
            (name == b"data").then(|| {
                let from = l.end - value.len();
                from..l.end
            })
        })
        .collect()
}

/// The fields of one frame.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct SseFields<'a> {
    /// The `data` values joined with `\n`. `None` when the frame has no
    /// `data` field — the spec dispatches no event then — and `Some` of an
    /// empty value when it has one that is empty. Borrowed from the frame
    /// when there is a single `data` line.
    pub data: Option<Cow<'a, [u8]>>,
    /// The last `event` value.
    pub event: Option<&'a [u8]>,
    /// The last `id` value; one containing NUL is ignored.
    pub id: Option<&'a [u8]>,
    /// The last `retry` value that is all ASCII digits.
    pub retry: Option<u64>,
}

/// Read one frame's fields. Unknown fields are ignored.
pub fn parse_frame(frame: &[u8]) -> SseFields<'_> {
    let mut f = SseFields::default();
    for l in lines(frame) {
        let Some((name, value)) = parse_field(&frame[l.start..l.end]) else {
            continue;
        };
        match name {
            b"data" => {
                f.data = Some(match f.data.take() {
                    None => Cow::Borrowed(value),
                    Some(prev) => {
                        let mut joined = prev.into_owned();
                        joined.push(b'\n');
                        joined.extend_from_slice(value);
                        Cow::Owned(joined)
                    }
                });
            }
            b"event" => f.event = Some(value),
            b"id" if !value.contains(&0) => f.id = Some(value),
            b"retry" if !value.is_empty() && value.iter().all(u8::is_ascii_digit) => {
                f.retry = std::str::from_utf8(value).ok().and_then(|s| s.parse().ok());
            }
            _ => {}
        }
    }
    f
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SseEvent {
    /// A frame's `data` payload — its `data` lines joined with `\n`.
    Data(String),
    /// The OpenAI-style sentinel `[DONE]`. Called out separately so
    /// Bridges don't have to string-match.
    Done,
}

/// Feed-driven decoder for the provider Bridges: push raw chunks from the
/// HTTP body, pull [`SseEvent`]s out.
///
/// UTF-8 is decoded per complete frame, lossily: an invalid sequence
/// becomes U+FFFD and the stream goes on. A frame with no `data`, or only
/// empty `data`, yields nothing — no Bridge has a use for an empty payload.
#[derive(Debug)]
pub struct SseDecoder {
    frames: SseFrameSplitter,
    /// A frame outgrew the bound: what was buffered of it is released, and
    /// every later feed reports it.
    overflow: Option<SseFrameTooLarge>,
    bare_errors: bool,
}

impl Default for SseDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SseDecoder {
    pub fn new() -> Self {
        Self::with_max_frame_bytes(MAX_SSE_FRAME_BYTES)
    }

    pub fn with_max_frame_bytes(max_frame_bytes: usize) -> Self {
        Self {
            frames: SseFrameSplitter::new(max_frame_bytes),
            overflow: None,
            bare_errors: false,
        }
    }

    /// Also yield, as [`SseEvent::Data`], a frame that is no SSE event but a
    /// JSON error body: Google reports a failure inside a stream it already
    /// answered 200 that way, without `data:`.
    pub(crate) fn with_bare_errors(mut self) -> Self {
        self.bare_errors = true;
        self
    }

    fn decode(&self, frame: &[u8]) -> Option<SseEvent> {
        decode_event(frame).or_else(|| {
            (self.bare_errors && crate::bridge::in_band_error_body(frame).is_some())
                .then(|| SseEvent::Data(String::from_utf8_lossy(frame).into_owned()))
        })
    }

    /// Whether nothing of a frame is buffered.
    pub fn at_frame_boundary(&self) -> bool {
        self.overflow.is_none() && self.frames.at_frame_boundary()
    }

    /// Feed a chunk of bytes. Returns every event this feed completed, or
    /// the error that ends the stream: a frame outgrew the bound. Events
    /// completed ahead of the oversized frame are returned first, and the
    /// error on the next call.
    pub fn feed<'a>(
        &mut self,
        bytes: impl Into<Cow<'a, [u8]>>,
    ) -> Result<Vec<SseEvent>, SseFrameTooLarge> {
        if let Some(err) = self.overflow.clone() {
            return Err(err);
        }
        self.frames.push(&bytes.into());
        let mut events = Vec::new();
        loop {
            match self.frames.next_frame() {
                Ok(Some(frame)) => events.extend(self.decode(&frame)),
                Ok(None) => return Ok(events),
                Err(err) => {
                    self.frames.take_rest();
                    self.overflow = Some(err.clone());
                    return if events.is_empty() {
                        Err(err)
                    } else {
                        Ok(events)
                    };
                }
            }
        }
    }

    /// Flush the unterminated trailing frame, if any. Call once the body
    /// has ended. A frame that outgrew the bound is the error a later feed
    /// would have reported, never flushed.
    pub fn finish(&mut self) -> Result<Option<SseEvent>, SseFrameTooLarge> {
        match self.overflow.take() {
            Some(err) => Err(err),
            None => {
                let rest = self.frames.take_rest();
                Ok(self.decode(&rest))
            }
        }
    }
}

/// [`String::from_utf8_lossy`], fast for the text that is valid: that one
/// reads byte by byte, `from_utf8` many at once.
pub fn utf8_lossy(bytes: &[u8]) -> Cow<'_, str> {
    match std::str::from_utf8(bytes) {
        Ok(text) => Cow::Borrowed(text),
        Err(_) => String::from_utf8_lossy(bytes),
    }
}

/// The event one complete frame carries, as [`SseDecoder`] reads it:
/// `None` for a frame with no `data`, or only empty `data`.
pub fn decode_event(frame: &[u8]) -> Option<SseEvent> {
    let data = parse_frame(frame).data?;
    if data.is_empty() {
        return None;
    }
    let text = utf8_lossy(&data);
    Some(if text.trim() == "[DONE]" {
        SseEvent::Done
    } else {
        SseEvent::Data(text.into_owned())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_lossy_reads_what_the_standard_one_does() {
        for bytes in [
            &b""[..],
            b"plain",
            "你好 🦀".as_bytes(),
            b"cut \xf0\x9f\xa6",
            b"\xff in \xc3\x28 between",
        ] {
            assert_eq!(utf8_lossy(bytes), String::from_utf8_lossy(bytes));
        }
    }

    #[test]
    fn single_event_is_emitted_on_terminator() {
        let mut d = SseDecoder::new();
        let ev = d.feed(b"data: {\"x\":1}\n\n".as_slice()).unwrap();
        assert_eq!(ev, vec![SseEvent::Data(r#"{"x":1}"#.into())]);
    }

    /// OpenAI's streamed transcription is CRLF-framed. A decoder that
    /// only knows `\n\n` unlocks nothing on it until end-of-stream, which
    /// is how a streamed transcription came to bill zero tokens (#998
    /// follow-up): the terminal event carrying `usage` was never decoded.
    #[test]
    fn crlf_framed_events_are_decoded_as_they_arrive() {
        let raw = [
            "data: {\"type\":\"transcript.text.delta\",\"delta\":\"hello\"}\r\n\r\n",
            "data: {\"type\":\"transcript.text.done\",\"usage\":{\"input_tokens\":26}}\r\n\r\n",
            "data: [DONE]\r\n\r\n",
        ]
        .concat();
        let mut d = SseDecoder::new();
        assert_eq!(
            d.feed(raw.as_bytes()).unwrap(),
            vec![
                SseEvent::Data(r#"{"type":"transcript.text.delta","delta":"hello"}"#.into()),
                SseEvent::Data(
                    r#"{"type":"transcript.text.done","usage":{"input_tokens":26}}"#.into()
                ),
                SseEvent::Done,
            ],
        );
    }

    /// The spec allows a bare `\r` as a line terminator too, and nothing
    /// stops a stream from mixing the three.
    #[test]
    fn cr_only_and_mixed_terminators_are_decoded() {
        let mut d = SseDecoder::new();
        assert_eq!(
            d.feed("data: {\"a\":1}\r\r".as_bytes()).unwrap(),
            vec![SseEvent::Data(r#"{"a":1}"#.into())],
        );
        assert_eq!(
            d.feed("data: {\"b\":2}\n\r\n".as_bytes()).unwrap(),
            vec![SseEvent::Data(r#"{"b":2}"#.into())],
        );
        assert_eq!(
            d.feed("data: {\"c\":3}\r\n\n".as_bytes()).unwrap(),
            vec![SseEvent::Data(r#"{"c":3}"#.into())],
        );
    }

    /// A chunk boundary can fall inside a `\r\n` pair. However the halves
    /// are framed, the caller must see each event exactly once and never
    /// a spurious empty one.
    #[test]
    fn a_terminator_split_across_feeds_yields_each_event_once() {
        let mut d = SseDecoder::new();
        let mut seen = Vec::new();
        for chunk in ["data: {\"x\":1}\r", "\n\r", "\ndata: {\"y\":2}\r\n", "\r\n"] {
            seen.extend(d.feed(chunk.as_bytes()).unwrap());
        }
        seen.extend(d.finish().unwrap());
        assert_eq!(
            seen,
            vec![
                SseEvent::Data(r#"{"x":1}"#.into()),
                SseEvent::Data(r#"{"y":2}"#.into()),
            ],
        );
    }

    #[test]
    fn retained_delimiter_lf_leaves_the_decoder_at_a_frame_boundary() {
        let mut decoder = SseDecoder::new();
        assert_eq!(
            decoder.feed(b"data: complete\r\n\r".as_slice()).unwrap(),
            vec![SseEvent::Data("complete".into())]
        );
        assert!(decoder.at_frame_boundary());
        assert!(decoder.feed(b"\n".as_slice()).unwrap().is_empty());
        assert_eq!(decoder.frames.buffered(), b"\n");
        assert!(decoder.at_frame_boundary());
        assert!(decoder
            .feed(b"data: partial".as_slice())
            .unwrap()
            .is_empty());
        assert!(!decoder.at_frame_boundary());
    }

    #[test]
    fn a_bare_json_error_is_yielded_only_when_asked_for() {
        let error =
            "{\n  \"error\": {\n    \"code\": 503,\n    \"message\": \"overloaded\"\n  }\n}\n";
        let mut decoder = SseDecoder::new().with_bare_errors();
        assert_eq!(decoder.feed(error.as_bytes()).unwrap(), []);
        assert_eq!(
            decoder.finish().unwrap(),
            Some(SseEvent::Data(error.into()))
        );
        assert_eq!(
            decoder
                .feed(b": ping\n\n{\"a\": 1}\n\n".as_slice())
                .unwrap(),
            []
        );
        let mut plain = SseDecoder::new();
        plain.feed(error.as_bytes()).unwrap();
        assert_eq!(plain.finish().unwrap(), None);
    }

    #[test]
    fn done_sentinel_is_decoded_separately() {
        let mut d = SseDecoder::new();
        let ev = d.feed(b"data: [DONE]\n\n".as_slice()).unwrap();
        assert_eq!(ev, vec![SseEvent::Done]);
    }

    #[test]
    fn events_split_across_feeds_are_reassembled() {
        let mut d = SseDecoder::new();
        let first = d.feed(b"data: {\"x".as_slice()).unwrap();
        let second = d.feed(b"\":1}\n\n".as_slice()).unwrap();
        assert!(first.is_empty());
        assert_eq!(second, vec![SseEvent::Data(r#"{"x":1}"#.into())]);
    }

    #[test]
    fn multiple_data_lines_concatenate_with_newline() {
        let mut d = SseDecoder::new();
        let ev = d.feed(b"data: line1\ndata: line2\n\n".as_slice()).unwrap();
        assert_eq!(ev, vec![SseEvent::Data("line1\nline2".into())]);
    }

    #[test]
    fn non_data_fields_are_skipped() {
        let mut d = SseDecoder::new();
        let ev = d
            .feed(b"event: ping\ndata: payload\nid: 42\n\n".as_slice())
            .unwrap();
        assert_eq!(ev, vec![SseEvent::Data("payload".into())]);
    }

    #[test]
    fn multiple_events_in_one_feed() {
        let mut d = SseDecoder::new();
        let ev = d
            .feed(b"data: a\n\ndata: b\n\ndata: [DONE]\n\n".as_slice())
            .unwrap();
        assert_eq!(
            ev,
            vec![
                SseEvent::Data("a".into()),
                SseEvent::Data("b".into()),
                SseEvent::Done,
            ]
        );
    }

    #[test]
    fn crlf_line_endings_are_tolerated() {
        let mut d = SseDecoder::new();
        // A stray \r at end-of-line must not leak into the payload.
        let ev = d.feed(b"data: hello\r\n\n".as_slice()).unwrap();
        assert_eq!(ev, vec![SseEvent::Data("hello".into())]);
    }

    #[test]
    fn finish_emits_trailing_unterminated_event() {
        let mut d = SseDecoder::new();
        let mid = d.feed(b"data: tail-only".as_slice()).unwrap();
        assert!(mid.is_empty());
        let finale = d.finish().unwrap();
        assert_eq!(finale, Some(SseEvent::Data("tail-only".into())));
    }

    #[test]
    fn finish_on_empty_buffer_returns_none() {
        let mut d = SseDecoder::new();
        assert!(d.finish().unwrap().is_none());
    }

    // ---- regression coverage for issue #111 -------------------------
    // Multi-byte UTF-8 (CJK = 3 bytes, emoji = 4 bytes) split across
    // HTTP chunk boundaries used to surface as U+FFFD because each
    // chunk got passed through `from_utf8_lossy` independently. The
    // tests below split a known-good payload at every internal byte
    // index — only an actual byte-buffered decoder passes all of them.

    #[test]
    fn cjk_split_across_feeds_round_trips_intact() {
        // "你好世界" — 12 bytes in UTF-8, every codepoint is 3 bytes.
        let payload = "你好世界";
        let event = format!("data: {{\"content\":\"{payload}\"}}\n\n");
        let raw = event.as_bytes();
        // Split at every interior byte; every split must produce the
        // same final event. The bug: splitting between bytes 2-3 of any
        // codepoint corrupts that codepoint into U+FFFD.
        for split in 1..raw.len() {
            let mut d = SseDecoder::new();
            d.feed(&raw[..split]).unwrap();
            let events = d.feed(&raw[split..]).unwrap();
            assert_eq!(events.len(), 1, "split={split}");
            let SseEvent::Data(s) = &events[0] else {
                panic!("expected Data event at split={split}");
            };
            assert_eq!(
                s,
                &format!("{{\"content\":\"{payload}\"}}"),
                "split={split} corrupted CJK",
            );
            assert!(
                !s.contains('\u{FFFD}'),
                "split={split} produced U+FFFD: {s}",
            );
        }
    }

    #[test]
    fn emoji_split_across_feeds_round_trips_intact() {
        // 4-byte emoji per codepoint.
        let payload = "🙂🚀";
        let event = format!("data: {{\"content\":\"{payload}\"}}\n\n");
        let raw = event.as_bytes();
        for split in 1..raw.len() {
            let mut d = SseDecoder::new();
            d.feed(&raw[..split]).unwrap();
            let events = d.feed(&raw[split..]).unwrap();
            assert_eq!(events.len(), 1, "split={split}");
            let SseEvent::Data(s) = &events[0] else {
                panic!("expected Data event at split={split}");
            };
            assert_eq!(s, &format!("{{\"content\":\"{payload}\"}}"));
            assert!(!s.contains('\u{FFFD}'), "split={split} produced U+FFFD");
        }
    }

    #[test]
    fn truncated_multibyte_at_eof_is_replaced_on_finish() {
        // Stream ends mid-codepoint (e.g. upstream connection dropped).
        // The pending byte cannot complete; finish() must surface what
        // we have (U+FFFD for the truncated bytes) rather than dropping
        // them silently.
        let mut d = SseDecoder::new();
        d.feed(b"data: ".as_slice()).unwrap();
        // First two bytes of the 3-byte sequence for "你" — no third byte ever arrives.
        d.feed(&[0xE4_u8, 0xBD][..]).unwrap();
        let final_event = d.finish().unwrap().expect("trailing bytes should surface");
        let SseEvent::Data(s) = final_event else {
            panic!("expected Data event");
        };
        assert!(
            s.contains('\u{FFFD}'),
            "truncated tail at EOF should be replaced with U+FFFD: {s:?}"
        );
    }

    #[test]
    fn invalid_utf8_is_lossily_decoded() {
        let mut d = SseDecoder::new();
        let bytes: Vec<u8> = b"data: "
            .iter()
            .copied()
            .chain([0xff_u8, b'\n', b'\n'])
            .collect();
        let ev = d.feed(bytes.as_slice()).unwrap();
        // 0xff becomes U+FFFD.
        assert_eq!(ev.len(), 1);
        if let SseEvent::Data(payload) = &ev[0] {
            assert!(payload.contains('\u{FFFD}'));
        } else {
            panic!("expected Data event");
        }
    }

    // ---- the shared frame splitter -----------------------------------

    /// Every frame `SseFrameSplitter` yields for `chunks`, plus the
    /// unterminated tail.
    fn split_all(chunks: &[&[u8]]) -> (Vec<Vec<u8>>, Vec<u8>) {
        let mut s = SseFrameSplitter::new(MAX_SSE_FRAME_BYTES);
        let mut frames = Vec::new();
        for c in chunks {
            s.push(c);
            while let Some(f) = s.next_frame().unwrap() {
                frames.push(f);
            }
        }
        (frames, s.take_rest())
    }

    fn data_of(frame: &[u8]) -> Option<Vec<u8>> {
        parse_frame(frame).data.map(Cow::into_owned)
    }

    #[test]
    fn any_line_terminator_in_any_mix_ends_lines_and_frames() {
        for (raw, content_end, frame_end) in [
            (&b"data: a\n\nrest"[..], 7, 9),
            (b"data: a\r\n\r\nrest", 7, 11),
            (b"data: a\r\rrest", 7, 9),
            (b"data: a\n\r\nrest", 7, 10),
            (b"data: a\r\n\nrest", 7, 10),
            (b"data: a\r\r\nrest", 7, 10),
            (b"event: x\rdata: a\r\rrest", 16, 18),
            // A blank line with nothing before it is an (empty) frame.
            (b"\ndata: a\n\n", 0, 1),
        ] {
            assert_eq!(
                split_frame_end(raw),
                Some((content_end, frame_end)),
                "{:?}",
                String::from_utf8_lossy(raw)
            );
        }
        assert_eq!(find_frame_end(b"data: a\r\ndata: b\r\n"), None);
        assert_eq!(find_frame_end(b"data: a\r"), None);
    }

    /// A chunk boundary at every byte of a CRLF stream: the frames always
    /// concatenate back to the input, each event is read exactly once, and
    /// no blank line is invented from the halves of a split `\r\n`.
    #[test]
    fn crlf_split_across_chunks_at_every_offset() {
        let raw: &[u8] = b"event: a\r\ndata: 1\r\n\r\nevent: b\r\ndata: 2\r\n\r\n";
        for cut in 0..=raw.len() {
            let (frames, rest) = split_all(&[&raw[..cut], &raw[cut..]]);
            assert_eq!([frames.concat(), rest.clone()].concat(), raw, "cut={cut}");
            // At most the `\n` of a `\r\n` whose `\r` ended the last frame.
            assert!(rest.is_empty() || rest == b"\n", "cut={cut}");
            let data: Vec<_> = frames.iter().filter_map(|f| data_of(f)).collect();
            assert_eq!(data, vec![b"1".to_vec(), b"2".to_vec()], "cut={cut}");
        }
    }

    /// A frame whose blank line is a `\r` at the end of the buffer is
    /// complete; a `\n` arriving next is the rest of that `\r\n` and stays
    /// in the byte stream without reading as a blank line.
    #[test]
    fn a_frame_ending_on_a_buffered_cr_is_released_and_its_lf_is_not_a_blank_line() {
        let (frames, rest) = split_all(&[b"data: a\r\n\r", b"\ndata: b\r\n\r\n"]);
        assert!(rest.is_empty());
        assert_eq!(
            frames,
            vec![b"data: a\r\n\r".to_vec(), b"\ndata: b\r\n\r\n".to_vec()]
        );
        assert_eq!(data_of(&frames[1]).as_deref(), Some(&b"b"[..]));
    }

    #[test]
    fn byte_at_a_time_matches_whole_buffer() {
        let raw: &[u8] =
            b"\xEF\xBB\xBF: hi\rdata: a\r\rdata:\ndata: b\n\nevent: e\r\ndata\r\n\r\ndata: \xE4\xBD\xA0\r\n\r\ndata: tail";
        let bytes: Vec<&[u8]> = raw.chunks(1).collect();
        for (frames, rest) in [split_all(&[raw]), split_all(&bytes)] {
            // Trickled, a frame whose blank line is `\r\n` is released at
            // the `\r`, so the `\n` rides at the head of the next frame:
            // boundaries may move, the bytes and the events may not.
            assert_eq!([frames.concat(), rest.clone()].concat(), raw);
            let data: Vec<_> = frames.iter().filter_map(|f| data_of(f)).collect();
            assert_eq!(
                data,
                vec![
                    b"a".to_vec(),
                    b"\nb".to_vec(),
                    b"".to_vec(),
                    "你".as_bytes().to_vec()
                ]
            );
            assert_eq!(data_of(&rest).as_deref(), Some(&b"tail"[..]));
        }
    }

    #[test]
    fn one_leading_bom_is_skipped() {
        let mut d = SseDecoder::new();
        assert_eq!(
            d.feed(&b"\xEF\xBB\xBFdata: first\n\n"[..]).unwrap(),
            vec![SseEvent::Data("first".into())]
        );
        // Only one: a second BOM is part of the field name.
        assert_eq!(
            parse_frame(b"\xEF\xBB\xBF\xEF\xBB\xBFdata: x\n\n").data,
            None
        );
    }

    #[test]
    fn comments_and_unknown_fields_are_ignored() {
        let f = parse_frame(b": keep-alive\rfoo: bar\rdata: x\r\r");
        assert_eq!(f.data.as_deref(), Some(&b"x"[..]));
        assert_eq!(parse_frame(b": only a comment\n\n"), SseFields::default());
    }

    /// Every `data` line appends its value and a `\n` — an empty value too
    /// — and the final `\n` is dropped at dispatch.
    #[test]
    fn empty_data_lines_still_contribute_their_newline() {
        assert_eq!(data_of(b"data:\ndata: x\n\n").as_deref(), Some(&b"\nx"[..]));
        assert_eq!(data_of(b"data: x\ndata:\n\n").as_deref(), Some(&b"x\n"[..]));
        assert_eq!(data_of(b"data\ndata\n\n").as_deref(), Some(&b"\n"[..]));
        assert_eq!(data_of(b"data:\n\n").as_deref(), Some(&b""[..]));
        assert_eq!(data_of(b"event: x\n\n"), None);
        // The decoder hands no Bridge an empty payload.
        let mut d = SseDecoder::new();
        assert!(d.feed(&b"data:\n\n"[..]).unwrap().is_empty());
        assert_eq!(
            d.feed(&b"data:\ndata: x\n\n"[..]).unwrap(),
            vec![SseEvent::Data("\nx".into())]
        );
    }

    #[test]
    fn a_field_without_a_colon_has_an_empty_value() {
        assert_eq!(parse_field(b"data"), Some((&b"data"[..], &b""[..])));
        assert_eq!(parse_frame(b"event\ndata: x\n\n").event, Some(&b""[..]));
    }

    #[test]
    fn exactly_one_space_after_the_colon_is_stripped() {
        assert_eq!(parse_field(b"data:x"), Some((&b"data"[..], &b"x"[..])));
        assert_eq!(parse_field(b"data: x"), Some((&b"data"[..], &b"x"[..])));
        assert_eq!(parse_field(b"data:  x"), Some((&b"data"[..], &b" x"[..])));
        assert_eq!(
            parse_field(b"data: x: y"),
            Some((&b"data"[..], &b"x: y"[..]))
        );
    }

    #[test]
    fn event_id_and_retry_take_the_last_valid_value() {
        let f = parse_frame(
            b"event: a\nevent: b\nid: 1\nid: 2\x00\nretry: 100\nretry: 5s\ndata: x\n\n",
        );
        assert_eq!(f.event, Some(&b"b"[..]));
        assert_eq!(f.id, Some(&b"1"[..]));
        assert_eq!(f.retry, Some(100));
    }

    #[test]
    fn data_ranges_point_at_each_value_in_place() {
        let frame: &[u8] = b"\xEF\xBB\xBFevent: m\rdata: {\"a\":\r\ndata\ndata:1}\r\n\r\n";
        let got: Vec<&[u8]> = data_ranges(frame).into_iter().map(|r| &frame[r]).collect();
        assert_eq!(got, vec![&b"{\"a\":"[..], b"", b"1}"]);
    }

    #[test]
    fn an_unterminated_frame_past_the_bound_is_an_error() {
        let mut s = SseFrameSplitter::new(16);
        s.push(b"data: 0123456789");
        assert_eq!(s.next_frame(), Ok(None));
        s.push(b"a");
        assert_eq!(s.next_frame(), Err(SseFrameTooLarge { limit: 16 }));
        // The bytes stay for a caller that releases rather than refuses.
        assert_eq!(s.take_rest(), b"data: 0123456789a");

        // Complete frames drain before the bound is judged.
        let mut s = SseFrameSplitter::new(16);
        s.push(b"data: 0123456789\n\ndata: 1\n\n");
        assert!(s.next_frame().unwrap().is_some());
        assert!(s.next_frame().unwrap().is_some());
        assert_eq!(s.next_frame(), Ok(None));

        let mut d = SseDecoder::with_max_frame_bytes(16);
        assert_eq!(
            d.feed(&b"data: 0123456789abc"[..]),
            Err(SseFrameTooLarge { limit: 16 })
        );
    }

    /// A chunk of many frames comes out frame by frame, and a caller that
    /// stops partway still finds every unread byte in `buffered` and
    /// `take_rest`, in order.
    #[test]
    fn many_frames_in_one_push_and_take_rest_after_partial_consumption() {
        let raw: Vec<u8> = (0..50)
            .flat_map(|i| format!("data: {i}\n\n").into_bytes())
            .chain(b"data: tail".iter().copied())
            .collect();
        let mut s = SseFrameSplitter::new(MAX_SSE_FRAME_BYTES);
        s.push(&raw);
        let mut taken = Vec::new();
        for i in 0..20 {
            let f = s.next_frame().unwrap().expect("a complete frame");
            assert_eq!(f, format!("data: {i}\n\n").into_bytes());
            taken.extend(f);
        }
        assert_eq!(s.buffered(), &raw[taken.len()..]);
        assert!(!s.at_frame_boundary());
        assert_eq!(s.take_rest(), &raw[taken.len()..]);
        assert!(s.buffered().is_empty());
        assert!(s.at_frame_boundary());
        assert_eq!(s.next_frame(), Ok(None));
    }

    /// Pushing while earlier frames are still unread keeps every byte in
    /// order, and a frame split across those pushes is reassembled.
    #[test]
    fn frames_split_across_pushes_with_unread_frames_buffered() {
        let mut s = SseFrameSplitter::new(MAX_SSE_FRAME_BYTES);
        s.push(b"data: 1\n\ndata: 2\n\ndata: 3");
        assert_eq!(
            s.next_frame().unwrap().as_deref(),
            Some(&b"data: 1\n\n"[..])
        );
        s.push(b"4\n");
        assert_eq!(s.buffered(), b"data: 2\n\ndata: 34\n");
        assert_eq!(
            s.next_frame().unwrap().as_deref(),
            Some(&b"data: 2\n\n"[..])
        );
        assert_eq!(s.next_frame(), Ok(None));
        s.push(b"\ndata: 5\n\n");
        assert_eq!(
            s.next_frame().unwrap().as_deref(),
            Some(&b"data: 34\n\n"[..])
        );
        assert_eq!(
            s.next_frame().unwrap().as_deref(),
            Some(&b"data: 5\n\n"[..])
        );
        assert_eq!(s.next_frame(), Ok(None));
        assert!(s.at_frame_boundary());
    }

    /// A frame whose `\r` blank line ends the buffer after other frames in
    /// the same chunk still owns the `\n` that arrives next; one whose `\r`
    /// is followed by more bytes does not.
    #[test]
    fn a_cr_ended_frame_after_others_in_the_chunk_keeps_its_lf() {
        let mut s = SseFrameSplitter::new(MAX_SSE_FRAME_BYTES);
        s.push(b"data: a\n\ndata: b\r\n\r");
        assert_eq!(
            s.next_frame().unwrap().as_deref(),
            Some(&b"data: a\n\n"[..])
        );
        assert_eq!(
            s.next_frame().unwrap().as_deref(),
            Some(&b"data: b\r\n\r"[..])
        );
        assert_eq!(s.next_frame(), Ok(None));
        s.push(b"\n");
        assert!(s.at_frame_boundary());
        s.push(b"data: c\r\n\r\n");
        let f = s.next_frame().unwrap().expect("a complete frame");
        assert_eq!(f, b"\ndata: c\r\n\r\n");
        assert_eq!(data_of(&f).as_deref(), Some(&b"c"[..]));

        let (frames, rest) = split_all(&[b"data: a\r\rdata: b\r\r", b"\ndata: c\n\n"]);
        assert!(rest.is_empty());
        assert_eq!(
            frames,
            vec![
                b"data: a\r\r".to_vec(),
                b"data: b\r\r".to_vec(),
                b"\ndata: c\n\n".to_vec()
            ]
        );
    }

    /// The bound applies to the unfinished frame alone, never to frames
    /// already taken from the same chunk.
    #[test]
    fn the_bound_counts_only_the_unfinished_frame() {
        let mut s = SseFrameSplitter::new(16);
        s.push(b"data: 0123456789\n\ndata: 0123456789\n\ndata: 012345678");
        assert!(s.next_frame().unwrap().is_some());
        assert!(s.next_frame().unwrap().is_some());
        assert_eq!(s.next_frame(), Ok(None));
        assert_eq!(s.buffered(), b"data: 012345678");
        s.push(b"9a");
        assert_eq!(s.next_frame(), Err(SseFrameTooLarge { limit: 16 }));
        assert_eq!(s.take_rest(), b"data: 0123456789a");
    }

    /// Splitting is linear in the bytes pushed. A splitter that shifted the
    /// remaining buffer down for every frame it took would move ~n²/2
    /// bytes here — terabytes, many minutes of work — where a linear one
    /// needs about a second even unoptimised.
    #[test]
    fn splitting_one_large_chunk_is_linear() {
        let frame = b"data: {\"delta\":\"ab\"}\n\n";
        let count = 1_000_000;
        let raw = frame.repeat(count);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut s = SseFrameSplitter::new(MAX_SSE_FRAME_BYTES);
            s.push(&raw);
            let mut n = 0;
            while s.next_frame().unwrap().is_some() {
                n += 1;
            }
            let _ = tx.send(n);
        });
        let n = rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("splitting a large chunk did not finish in linear time");
        assert_eq!(n, count);
    }

    #[test]
    fn an_overflowing_frame_is_released_and_ends_the_decoder() {
        for complete in ["", "data: a\n\n"] {
            let mut decoder = SseDecoder::with_max_frame_bytes(16);
            let input = format!("{complete}data: {}", "b".repeat(64));
            assert_eq!(decoder.feed(input.as_bytes()).is_err(), complete.is_empty());
            assert!(decoder.frames.at_frame_boundary());
            let too_large = SseFrameTooLarge { limit: 16 };
            assert_eq!(decoder.feed(b"bbb\n\n"), Err(too_large.clone()));
            assert_eq!(decoder.finish(), Err(too_large));
        }
    }

    /// Events completed in the same chunk as an oversized tail are returned
    /// before the overflow is reported — by the next feed, or by `finish`
    /// when the body ends there — and the oversized frame is never flushed.
    #[test]
    fn decoder_returns_completed_events_before_reporting_overflow() {
        let chunk = &b"data: done\n\ndata: 0123456789abcdef"[..];
        let too_large = SseFrameTooLarge { limit: 16 };

        let mut d = SseDecoder::with_max_frame_bytes(16);
        assert_eq!(d.feed(chunk), Ok(vec![SseEvent::Data("done".into())]));
        assert_eq!(d.feed(&b"\n\n"[..]), Err(too_large.clone()));

        let mut d = SseDecoder::with_max_frame_bytes(16);
        assert_eq!(d.feed(chunk), Ok(vec![SseEvent::Data("done".into())]));
        assert_eq!(d.finish(), Err(too_large));
    }

    /// Bytes are decoded per complete frame, so a multibyte character split
    /// across chunks on a CR-framed stream survives intact.
    #[test]
    fn multibyte_split_across_chunks_on_a_cr_framed_stream() {
        let raw = "data: 你好🙂\r\r".as_bytes();
        for cut in 1..raw.len() {
            let mut d = SseDecoder::new();
            let mut events = d.feed(&raw[..cut]).unwrap();
            events.extend(d.feed(&raw[cut..]).unwrap());
            assert_eq!(events, vec![SseEvent::Data("你好🙂".into())], "cut={cut}");
        }
    }
}
