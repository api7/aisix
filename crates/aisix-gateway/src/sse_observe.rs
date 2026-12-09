//! Bounded, read-only SSE observations at the HTTP body boundaries.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, LazyLock};
use std::time::{Instant, SystemTime};

use serde::Serialize;
use tokio::sync::{Semaphore, SemaphorePermit};

use crate::sse::{parse_frame, FrameBoundary};

mod frame;

use frame::{Frame, Part};

const SUMMARY_FRAME_BYTES: usize = 64 * 1024;
/// The summary budget is reserved in steps of this size, so a stream takes
/// a permit only when a frame outgrows every earlier one.
const SUMMARY_RESERVE_STEP: usize = 1024;
const FULL_FRAME_LIMIT: usize = 4096;
const SUMMARY_BUDGET_BYTES: usize = 16 * 1024 * 1024;
static SUMMARY_BYTES: LazyLock<Semaphore> = LazyLock::new(|| Semaphore::new(SUMMARY_BUDGET_BYTES));
static OBSERVATION_BYTES: LazyLock<Semaphore> = LazyLock::new(|| Semaphore::new(64 * 1024 * 1024));

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SseMode {
    Tail { max_events: u32, max_bytes: u32 },
    Full { max_bytes: u32 },
}

impl SseMode {
    pub fn max_bytes(self) -> u32 {
        match self {
            Self::Tail { max_bytes, .. } | Self::Full { max_bytes } => max_bytes,
        }
    }

    pub fn max_events(self) -> usize {
        match self {
            Self::Tail { max_events, .. } => max_events as usize,
            Self::Full { .. } => FULL_FRAME_LIMIT,
        }
    }

    pub fn is_full(self) -> bool {
        matches!(self, Self::Full { .. })
    }
}

#[derive(Debug, Clone)]
pub struct SseTarget {
    pub id: String,
    pub revision: i64,
    pub mode: SseMode,
    pub expires_at: Option<SystemTime>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SseEnd {
    Eof,
    BodyError,
    Dropped,
    Unavailable,
    UnsupportedEncoding,
}

#[derive(Debug, Clone, Serialize)]
pub struct SseSummary {
    pub end: SseEnd,
    pub status: Option<u16>,
    pub bytes: u64,
    pub frames: u64,
    pub data_frames: u64,
    pub comment_frames: u64,
    pub max_data_gap_ms: u64,
    pub first_ms: Option<u64>,
    pub last_ms: Option<u64>,
    pub partial_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub classification_omission: Option<&'static str>,
    pub has_text: Option<bool>,
    pub has_reasoning: Option<bool>,
    pub has_tool_call: Option<bool>,
    pub terminal: Option<&'static str>,
    pub finish_reason: Option<&'static str>,
}

impl Default for SseSummary {
    fn default() -> Self {
        Self {
            end: SseEnd::Unavailable,
            status: None,
            bytes: 0,
            frames: 0,
            data_frames: 0,
            comment_frames: 0,
            max_data_gap_ms: 0,
            first_ms: None,
            last_ms: None,
            partial_bytes: 0,
            classification_omission: None,
            has_text: None,
            has_reasoning: None,
            has_tool_call: None,
            terminal: None,
            finish_reason: None,
        }
    }
}

pub struct SseFrame {
    pub seq: u64,
    pub at_ms: u64,
    pub bytes: Box<str>,
}

impl std::fmt::Debug for SseFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SseFrame")
            .field("seq", &self.seq)
            .field("at_ms", &self.at_ms)
            .field("len", &self.bytes.len())
            .finish()
    }
}

#[derive(Debug)]
pub struct SseFrames {
    pub entries: VecDeque<Arc<SseFrame>>,
    pub dropped: u64,
    pub oversized: u64,
    pub invalid_utf8: u64,
    pub omission: Option<&'static str>,
    bytes: usize,
    _permit: Option<SemaphorePermit<'static>>,
}

impl SseFrames {
    fn new(mode: SseMode, omitted: Option<&'static str>) -> Self {
        let cost =
            mode.max_bytes().saturating_mul(2) + (mode.max_events() as u32).saturating_mul(88);
        let permit = omitted
            .is_none()
            .then(|| OBSERVATION_BYTES.try_acquire_many(cost).ok())
            .flatten();
        Self {
            entries: VecDeque::new(),
            dropped: 0,
            oversized: 0,
            invalid_utf8: 0,
            omission: omitted.or_else(|| permit.is_none().then_some("capture_capacity")),
            bytes: 0,
            _permit: permit,
        }
    }

    fn observe(&mut self, mode: SseMode, len: usize, frame: Option<&Arc<SseFrame>>) {
        if self.omission.is_some() {
            self.dropped += 1;
            return;
        }
        let cap = mode.max_bytes() as usize;
        if len > cap {
            self.oversized += 1;
            self.dropped += 1;
            return;
        }
        let Some(frame) = frame else {
            self.invalid_utf8 += 1;
            self.dropped += 1;
            return;
        };
        if mode.is_full() {
            if self.dropped != 0
                || self.bytes + len > cap
                || self.entries.len() == mode.max_events()
            {
                self.dropped += 1;
                return;
            }
        } else {
            while self.bytes + len > cap || self.entries.len() == mode.max_events() {
                let old = self
                    .entries
                    .pop_front()
                    .expect("a nonempty tail exceeded its cap");
                self.bytes -= old.bytes.len();
                self.dropped += 1;
            }
        }
        self.bytes += len;
        self.entries.push_back(frame.clone());
    }
}

#[derive(Debug)]
pub struct SseSide {
    pub summary: SseSummary,
    pub targets: Vec<SseTarget>,
    pub frames: HashMap<SseMode, SseFrames>,
}

/// The frame bytes the retained captures already paid for.
fn capture_buffer_cap(frames: &HashMap<SseMode, SseFrames>) -> usize {
    frames
        .iter()
        .filter(|(_, frames)| frames.omission.is_none())
        .map(|(mode, _)| mode.max_bytes() as usize)
        .max()
        .unwrap_or_default()
}

pub struct SseRecorder {
    started: Instant,
    side: SseSide,
    boundary: FrameBoundary,
    lines: LineScan,
    pending: Vec<u8>,
    pending_len: usize,
    last_byte_ms: u64,
    last_data_ms: Option<u64>,
    capture_cap: usize,
    summary_budget: &'static Semaphore,
    /// Reserved from `summary_budget` as frames grow, up to
    /// `SUMMARY_FRAME_BYTES`, and released at finish.
    summary_permit: Option<SemaphorePermit<'static>>,
    summary_reserved: usize,
    finished: bool,
    classifiable: bool,
    unknown: bool,
    facts: Facts,
}

impl std::fmt::Debug for SseRecorder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SseRecorder").finish_non_exhaustive()
    }
}

impl SseRecorder {
    pub fn new(
        started: Instant,
        status: u16,
        encoded: bool,
        protected: bool,
        targets: Vec<SseTarget>,
    ) -> Self {
        Self::with_summary_budget(started, status, encoded, protected, targets, &SUMMARY_BYTES)
    }

    fn with_summary_budget(
        started: Instant,
        status: u16,
        encoded: bool,
        protected: bool,
        targets: Vec<SseTarget>,
        summary_bytes: &'static Semaphore,
    ) -> Self {
        let omitted = if encoded {
            Some("unsupported_encoding")
        } else if protected {
            Some("output_guardrail")
        } else {
            None
        };
        let mut frames = HashMap::new();
        for target in &targets {
            frames
                .entry(target.mode)
                .or_insert_with(|| SseFrames::new(target.mode, omitted));
        }
        let capture_cap = capture_buffer_cap(&frames);
        Self {
            started,
            side: SseSide {
                summary: SseSummary {
                    status: Some(status),
                    end: if encoded {
                        SseEnd::UnsupportedEncoding
                    } else {
                        SseEnd::Dropped
                    },
                    ..Default::default()
                },
                targets,
                frames,
            },
            boundary: FrameBoundary::default(),
            lines: LineScan::default(),
            pending: Vec::new(),
            pending_len: 0,
            last_byte_ms: 0,
            last_data_ms: None,
            capture_cap,
            summary_budget: summary_bytes,
            summary_permit: None,
            summary_reserved: 0,
            finished: false,
            classifiable: false,
            unknown: false,
            facts: Facts::default(),
        }
    }

    pub(crate) fn retains_raw(&self) -> bool {
        self.side
            .frames
            .values()
            .any(|frames| frames.omission.is_none())
    }

    pub(crate) fn capture_deadline(&self) -> Option<SystemTime> {
        self.side
            .targets
            .iter()
            .filter(|target| {
                self.side
                    .frames
                    .get(&target.mode)
                    .is_some_and(|frames| frames.omission.is_none())
            })
            .filter_map(|target| target.expires_at)
            .min()
    }

    pub(crate) fn prune_capture(&mut self, snapshot: &aisix_core::AisixSnapshot, now: SystemTime) {
        self.side.targets.retain(|target| {
            target.expires_at.is_none_or(|expires_at| expires_at > now)
                && snapshot
                    .observability_exporters
                    .get_by_id(&target.id)
                    .is_some_and(|row| row.value.enabled && row.revision == target.revision)
        });
        self.side
            .frames
            .retain(|mode, _| self.side.targets.iter().any(|target| target.mode == *mode));
        if self.finished {
            return;
        }
        let before = self.buffer_cap();
        self.capture_cap = capture_buffer_cap(&self.side.frames);
        if self.pending.len() == self.pending_len {
            self.reserve_summary(self.pending_len);
        }
        let cap = self.buffer_cap();
        if cap < before {
            self.pending.truncate(cap);
            self.pending.shrink_to(cap);
        }
    }

    fn buffer_cap(&self) -> usize {
        self.capture_cap.max(self.summary_reserved)
    }

    /// Grow the summary reservation to hold a `len`-byte frame for
    /// classification. A frame the budget cannot hold is still counted; only
    /// its classification is lost.
    fn reserve_summary(&mut self, len: usize) {
        let wanted = len.min(SUMMARY_FRAME_BYTES);
        if wanted <= self.buffer_cap() {
            return;
        }
        let target = wanted
            .next_multiple_of(SUMMARY_RESERVE_STEP)
            .min(SUMMARY_FRAME_BYTES);
        match self
            .summary_budget
            .try_acquire_many((target - self.summary_reserved) as u32)
        {
            Ok(permit) => {
                match &mut self.summary_permit {
                    Some(held) => held.merge(permit),
                    None => self.summary_permit = Some(permit),
                }
                self.summary_reserved = target;
            }
            Err(_) => self.side.summary.classification_omission = Some("summary_capacity"),
        }
    }

    pub fn feed(&mut self, mut bytes: &[u8]) {
        if self.finished {
            return;
        }
        self.side.summary.bytes += bytes.len() as u64;
        if self.side.summary.end == SseEnd::UnsupportedEncoding {
            return;
        }
        let now = self.started.elapsed().as_millis() as u64;
        while !bytes.is_empty() {
            let end = self.boundary.next_end(bytes);
            let (part, rest) = bytes.split_at(end.unwrap_or(bytes.len()));
            if !part.is_empty() {
                self.last_byte_ms = now;
                self.lines.scan(part);
                let intact = self.pending.len() == self.pending_len;
                self.pending_len = self.pending_len.saturating_add(part.len());
                if intact {
                    self.reserve_summary(self.pending_len);
                }
                let cap = self.buffer_cap();
                let kept = &part[..part.len().min(cap.saturating_sub(self.pending.len()))];
                let needed = self.pending.len() + kept.len();
                if needed > self.pending.capacity() {
                    // Grow geometrically, but never past what the budgets cover.
                    let grown = needed.max(2 * self.pending.capacity()).min(cap);
                    self.pending.reserve_exact(grown - self.pending.len());
                }
                self.pending.extend_from_slice(kept);
            }
            if end.is_some() {
                self.complete_frame();
            }
            bytes = rest;
        }
    }

    pub fn finish(&mut self, end: SseEnd) {
        if self.finished {
            return;
        }
        self.finished = true;
        if self.side.summary.end == SseEnd::UnsupportedEncoding {
            return;
        }
        if end == SseEnd::Eof && self.boundary.ends_with_blank_cr() {
            self.complete_frame();
        }
        let s = &mut self.side.summary;
        s.end = end;
        s.partial_bytes = self.pending_len as u64;
        let known = self.classifiable
            && !self.unknown
            && self.pending_len == 0
            && (end == SseEnd::Eof || s.terminal.is_some());
        let flag = |seen| {
            if seen {
                Some(true)
            } else {
                known.then_some(false)
            }
        };
        s.has_text = flag(self.facts.text);
        s.has_reasoning = flag(self.facts.reasoning);
        s.has_tool_call = flag(self.facts.tool);
        self.pending = Vec::new();
        self.summary_permit = None;
        self.summary_reserved = 0;
    }

    pub fn into_side(mut self) -> SseSide {
        self.finish(SseEnd::Dropped);
        self.side
    }

    fn complete_frame(&mut self) {
        let s = &mut self.side.summary;
        s.frames += 1;
        s.first_ms.get_or_insert(self.last_byte_ms);
        s.last_ms = Some(self.last_byte_ms);
        let complete = self.pending.len() == self.pending_len;
        let lines = self.lines.take_frame();
        let mut substantive = lines.substantive && !lines.keepalive && !lines.done && !lines.ping;
        s.data_frames += u64::from(lines.data);
        s.comment_frames += u64::from(lines.comment);
        if lines.data && complete && self.pending_len <= SUMMARY_FRAME_BYTES {
            let fields = parse_frame(&self.pending);
            let payload = fields.data.as_deref().unwrap_or_default();
            if payload == b"[DONE]" {
                s.terminal.get_or_insert("success");
                self.classifiable = true;
            } else if let Ok(frame) = serde_json::from_slice::<Frame<'_>>(payload) {
                substantive &= frame.kind() != "ping";
                let recognized = self.facts.observe(&frame, s);
                self.classifiable |= recognized;
                self.unknown |= !recognized && !payload.is_empty();
            } else {
                self.unknown = true;
            }
        } else if lines.data || !complete {
            self.unknown = true;
        }
        if substantive {
            if let Some(previous) = self.last_data_ms.replace(self.last_byte_ms) {
                s.max_data_gap_ms = s.max_data_gap_ms.max(self.last_byte_ms - previous);
            }
        }
        if !self.side.frames.is_empty() {
            let wanted = complete
                && self.side.frames.iter().any(|(mode, frames)| {
                    frames.omission.is_none() && self.pending_len <= mode.max_bytes() as usize
                });
            let frame = wanted
                .then(|| std::str::from_utf8(&self.pending).ok())
                .flatten()
                .map(|text| {
                    Arc::new(SseFrame {
                        seq: s.frames,
                        at_ms: self.last_byte_ms,
                        bytes: text.into(),
                    })
                });
            for (mode, frames) in &mut self.side.frames {
                frames.observe(*mode, self.pending_len, frame.as_ref());
            }
        }
        self.pending_len = 0;
        self.pending.clear();
    }
}

const UTF8_BOM: &[u8] = b"\xEF\xBB\xBF";
/// Enough of a line to read its field name and a short value: a BOM plus
/// `event: keepalive`.
const LINE_HEAD: usize = 24;

/// Reads each line's field as the bytes arrive, so the frame counts hold
/// even when the frame itself could not be buffered.
#[derive(Debug, Default)]
struct LineScan {
    head: [u8; LINE_HEAD],
    len: usize,
    /// The previous chunk ended on CR; a leading LF completes that CRLF.
    after_cr: bool,
    in_frame: bool,
    frame: FrameLines,
}

#[derive(Debug, Default, Clone, Copy)]
struct FrameLines {
    data: bool,
    comment: bool,
    /// A `data` line with a non-empty value.
    substantive: bool,
    /// The last `event` is `ping` or `keepalive`.
    keepalive: bool,
    /// The only `data` line is `[DONE]`.
    done: bool,
    /// The only `data` line is a bare `{"type":"ping"}` payload.
    ping: bool,
}

impl LineScan {
    fn scan(&mut self, mut bytes: &[u8]) {
        if std::mem::take(&mut self.after_cr) && bytes.first() == Some(&b'\n') {
            bytes = &bytes[1..];
        }
        while let Some(at) = bytes.iter().position(|&b| b == b'\r' || b == b'\n') {
            self.push(&bytes[..at]);
            self.end_line();
            let cr = bytes[at] == b'\r';
            bytes = &bytes[at + 1..];
            if cr {
                match bytes.first() {
                    Some(b'\n') => bytes = &bytes[1..],
                    Some(_) => {}
                    None => self.after_cr = true,
                }
            }
        }
        self.push(bytes);
    }

    fn push(&mut self, bytes: &[u8]) {
        if self.len < LINE_HEAD {
            let n = bytes.len().min(LINE_HEAD - self.len);
            self.head[self.len..self.len + n].copy_from_slice(&bytes[..n]);
        }
        self.len += bytes.len();
    }

    fn end_line(&mut self) {
        let mut head = &self.head[..self.len.min(LINE_HEAD)];
        let mut len = std::mem::take(&mut self.len);
        if !std::mem::replace(&mut self.in_frame, true) && head.starts_with(UTF8_BOM) {
            head = &head[UTF8_BOM.len()..];
            len -= UTF8_BOM.len();
        }
        if len == 0 {
            return;
        }
        let f = &mut self.frame;
        if head[0] == b':' {
            f.comment = true;
            return;
        }
        // A field's value length and its first bytes, as `parse_field` reads it.
        let field = |name: &[u8]| -> Option<(usize, &[u8])> {
            if !head.starts_with(name) || (len > name.len() && head.get(name.len()) != Some(&b':'))
            {
                return None;
            }
            let mut start = (name.len() + 1).min(len);
            if start < len && head.get(start) == Some(&b' ') {
                start += 1;
            }
            Some((len - start, head.get(start..).unwrap_or_default()))
        };
        if let Some((value_len, value)) = field(b"data") {
            let sole = !f.data && value_len == value.len();
            f.done = sole && value == b"[DONE]";
            f.ping = sole && matches!(value, br#"{"type":"ping"}"# | br#"{"type": "ping"}"#);
            f.data = true;
            f.substantive |= value_len != 0;
        } else if let Some((_, value)) = field(b"event") {
            f.keepalive = value == b"ping" || value == b"keepalive";
        }
    }

    fn take_frame(&mut self) -> FrameLines {
        self.in_frame = false;
        std::mem::take(&mut self.frame)
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Facts {
    text: bool,
    reasoning: bool,
    tool: bool,
}

impl Facts {
    fn observe(&mut self, frame: &Frame<'_>, summary: &mut SseSummary) -> bool {
        if frame.error.0 || frame.kind() == "error" {
            summary.terminal = Some("error");
            return true;
        }
        if let Some(choices) = &frame.choices.0 {
            for choice in choices {
                self.text |= choice.text.0;
                for part in [&choice.delta, &choice.message] {
                    self.text |= part.content.filled;
                    self.reasoning |= part.reasoning_content.0 || part.reasoning.0;
                    self.tool |= part.tool_calls.0 || part.function_call.0;
                    for content in part.content.parts.iter() {
                        self.part(content);
                    }
                }
                finish_reason(summary, choice.finish_reason.as_str());
            }
            return true;
        }
        if let Some(candidates) = &frame.candidates.0 {
            for candidate in candidates {
                for part in candidate.content.parts.iter() {
                    let thought = part.thought.0;
                    self.text |= part.text.0 && !thought;
                    self.reasoning |= part.text.0 && thought;
                    self.tool |= part.function_call.0;
                }
                finish_reason(summary, candidate.finish_reason.as_str());
            }
            return true;
        }
        let kind = frame.kind();
        if kind.starts_with("response.") || frame.object.as_str() == "response" {
            let (output, incomplete) = match &frame.response.0 {
                Some(response) => (&response.output, &response.incomplete_details),
                None => (&frame.output, &frame.incomplete_details),
            };
            for item in output.iter().chain([&frame.item, &frame.part]) {
                self.part(item);
            }
            match kind {
                "response.output_text.delta" | "response.output_text.done" => {
                    self.text |= frame.delta.filled || frame.text.0;
                }
                "response.completed" => {
                    summary.terminal = Some("success");
                    summary.finish_reason = Some(if self.tool { "tool_calls" } else { "stop" });
                }
                "response.failed" => summary.terminal = Some("error"),
                "response.incomplete" => {
                    summary.terminal = Some("incomplete");
                    finish_reason(summary, incomplete.reason.as_str());
                }
                kind if kind.starts_with("response.reasoning_") => self.reasoning = true,
                kind if kind.starts_with("response.function_call_")
                    || kind.starts_with("response.custom_tool_call_") =>
                {
                    self.tool = true
                }
                _ => {}
            }
            return true;
        }
        match kind {
            "message_start"
            | "message_delta"
            | "message_stop"
            | "content_block_start"
            | "content_block_delta"
            | "content_block_stop"
            | "ping" => {
                self.part(&frame.content_block);
                self.part(&frame.delta.part);
                for item in frame.message.content.iter() {
                    self.part(item);
                }
                if let Some(reason) = normalize_finish_reason(frame.delta.stop_reason.as_str()) {
                    summary.finish_reason = Some(reason);
                }
                if kind == "message_stop" {
                    summary.terminal.get_or_insert("success");
                }
                true
            }
            _ => false,
        }
    }

    fn part(&mut self, part: &Part<'_>) {
        match part.kind.as_str() {
            "text" | "text_delta" | "output_text" => self.text |= part.text.0,
            "reasoning" | "summary_text" | "reasoning_text" | "thinking" | "thinking_delta"
            | "redacted_thinking" => self.reasoning = true,
            "tool_use"
            | "server_tool_use"
            | "input_json_delta"
            | "function_call"
            | "custom_tool_call"
            | "web_search_call"
            | "file_search_call"
            | "code_interpreter_call"
            | "computer_call"
            | "mcp_call" => self.tool = true,
            "message" => {
                for item in part.content.iter() {
                    self.part(item);
                }
            }
            _ => {}
        }
    }
}

fn finish_reason(summary: &mut SseSummary, reason: &str) {
    if let Some(reason) = normalize_finish_reason(reason) {
        summary.finish_reason = Some(reason);
        summary.terminal.get_or_insert("success");
    }
}

fn normalize_finish_reason(reason: &str) -> Option<&'static str> {
    Some(match reason {
        "" => return None,
        "stop" | "STOP" | "end_turn" => "stop",
        "length" | "max_tokens" | "MAX_TOKENS" | "max_output_tokens" => "length",
        "tool_calls" | "tool_use" | "function_call" => "tool_calls",
        "stop_sequence" => "stop_sequence",
        "content_filter" | "SAFETY" => "content_filter",
        _ => "other",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recorder(modes: &[SseMode]) -> SseRecorder {
        let targets = modes
            .iter()
            .map(|mode| SseTarget {
                id: "exporter".to_owned(),
                revision: 1,
                mode: *mode,
                expires_at: None,
            })
            .collect();
        SseRecorder::new(Instant::now(), 200, false, false, targets)
    }

    #[test]
    fn bounds_keep_whole_frames_even_when_the_transport_splits_crlf_and_utf8() {
        let tail = SseMode::Tail {
            max_events: 2,
            max_bytes: 35,
        };
        let full = SseMode::Full { max_bytes: 15 };
        let mut capture = recorder(&[tail, full]);
        let first = ": café\r\n\r\n";
        let second = ": lost\n\n";
        let third = "data: [DONE]\r\n\r";
        let raw = format!("{first}{second}: {}\n\n{third}", "oversized".repeat(8));
        for byte in raw.as_bytes() {
            capture.feed(std::slice::from_ref(byte));
        }
        capture.finish(SseEnd::Eof);
        let side = capture.into_side();
        assert_eq!(side.summary.frames, 4);
        assert_eq!(side.summary.data_frames, 1);
        assert_eq!(side.summary.comment_frames, 3);
        assert_eq!(side.summary.partial_bytes, 0);
        assert_eq!(side.summary.terminal, Some("success"));
        assert_eq!(side.summary.has_text, Some(false));
        let ring = &side.frames[&tail];
        assert_eq!(ring.dropped, 2);
        assert_eq!(ring.oversized, 1);
        assert_eq!(
            ring.entries.iter().map(|f| f.seq).collect::<Vec<_>>(),
            [2, 4]
        );
        assert_eq!(&*ring.entries[1].bytes, third);
        let prefix = &side.frames[&full];
        assert_eq!(prefix.dropped, 3);
        assert_eq!(&*prefix.entries[0].bytes, first);
    }

    #[test]
    fn recognizes_final_snapshot_and_distinguishes_partial_bytes_and_source_error() {
        let mut capture = recorder(&[]);
        capture.feed(br#"event: response.completed
data: {"type":"response.completed","response":{"output":[{"type":"reasoning","summary":[]},{"type":"message","content":[{"type":"output_text","text":"hello"}]},{"type":"function_call","name":"test"}]}}"#);
        capture.feed(b"\n\n");
        capture.feed(b"data: incomplete");
        capture.finish(SseEnd::BodyError);
        let summary = capture.into_side().summary;
        assert_eq!(summary.end, SseEnd::BodyError);
        assert_eq!(summary.partial_bytes, 16);
        assert_eq!(summary.has_text, Some(true));
        assert_eq!(summary.has_reasoning, Some(true));
        assert_eq!(summary.has_tool_call, Some(true));
        assert_eq!(summary.finish_reason, Some("tool_calls"));
    }

    #[test]
    fn summary_capacity_exhaustion_keeps_transport_counts_without_negative_classification() {
        static NO_CAPACITY: Semaphore = Semaphore::const_new(0);
        let mut capture = SseRecorder::with_summary_budget(
            Instant::now(),
            200,
            false,
            false,
            Vec::new(),
            &NO_CAPACITY,
        );
        let raw = concat!(
            r#"data: {"choices":[{"delta":{"content":"answer"}}]}"#,
            "\n\ndata: [DONE]\n\n"
        )
        .as_bytes();
        capture.feed(raw);
        assert!(capture.pending.capacity() == 0);
        capture.finish(SseEnd::Eof);
        let summary = capture.into_side().summary;
        assert_eq!(summary.frames, 2);
        assert_eq!(summary.bytes, raw.len() as u64);
        assert_eq!(summary.has_text, None);
        assert_eq!(summary.classification_omission, Some("summary_capacity"));
    }

    #[test]
    fn pruning_finished_capture_preserves_completed_classification() {
        let mut capture = recorder(&[SseMode::Tail {
            max_events: 2,
            max_bytes: 256,
        }]);
        capture.feed(
            concat!(
                r#"data: {"choices":[{"delta":{"content":"answer"}}]}"#,
                "\n\ndata: [DONE]\n\n"
            )
            .as_bytes(),
        );
        capture.finish(SseEnd::Eof);
        capture.prune_capture(&aisix_core::AisixSnapshot::new(), SystemTime::now());
        let side = capture.into_side();
        assert!(side.frames.is_empty());
        assert_eq!(side.summary.has_text, Some(true));
        assert_eq!(side.summary.has_reasoning, Some(false));
        assert_eq!(side.summary.classification_omission, None);
    }

    #[test]
    fn anthropic_finish_reason_does_not_claim_a_terminal_event_early() {
        let mut capture = recorder(&[]);
        capture.feed(
            concat!(
                "event: message_delta\n",
                r#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}"#,
                "\n\n"
            )
            .as_bytes(),
        );
        let summary = capture.into_side().summary;
        assert_eq!(summary.finish_reason, Some("stop"));
        assert_eq!(summary.terminal, None);
        assert_eq!(summary.end, SseEnd::Dropped);
    }

    #[test]
    fn invalid_utf8_is_not_replaced_with_a_false_wire_transcript() {
        let tail = SseMode::Tail {
            max_events: 4,
            max_bytes: 256,
        };
        let mut capture = recorder(&[tail]);
        capture.feed(b"data: \xff\n\n");
        capture.feed(b"data: [DONE]\n\n");
        capture.finish(SseEnd::Eof);
        let side = capture.into_side();
        assert_eq!(side.summary.has_text, None);
        let ring = &side.frames[&tail];
        assert_eq!(ring.invalid_utf8, 1);
        assert_eq!(ring.entries[0].seq, 2);
    }

    #[test]
    fn summary_capacity_exhaustion_keeps_frame_counts_and_data_gaps() {
        static NO_CAPACITY: Semaphore = Semaphore::const_new(0);
        let mut capture = SseRecorder::with_summary_budget(
            Instant::now(),
            200,
            false,
            false,
            Vec::new(),
            &NO_CAPACITY,
        );
        capture.feed(b": keepalive\n\n");
        capture.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n");
        capture.feed(b"event: ping\ndata: {\"type\":\"ping\"}\n\n");
        std::thread::sleep(std::time::Duration::from_millis(30));
        capture.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\r\n\r\n");
        capture.feed(b"data: [DONE]\n\n");
        capture.finish(SseEnd::Eof);
        let summary = capture.into_side().summary;
        assert_eq!(summary.frames, 5);
        assert_eq!(summary.data_frames, 4);
        assert_eq!(summary.comment_frames, 1);
        assert!(summary.max_data_gap_ms >= 30, "{}", summary.max_data_gap_ms);
        assert_eq!(summary.classification_omission, Some("summary_capacity"));
        assert_eq!(summary.has_text, None);
        assert_eq!(summary.terminal, None);
    }

    #[test]
    fn typical_chat_streams_fit_the_summary_budget_at_hundreds_of_concurrent_streams() {
        static BUDGET: LazyLock<Semaphore> = LazyLock::new(|| Semaphore::new(SUMMARY_BUDGET_BYTES));
        let chunk = concat!(
            r#"data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"#,
            r#""model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"token"},"#,
            r#""finish_reason":null}]}"#,
            "\n\n"
        );
        // An upstream and a downstream recorder per stream.
        let mut recorders: Vec<_> = (0..2 * 400)
            .map(|_| {
                SseRecorder::with_summary_budget(
                    Instant::now(),
                    200,
                    false,
                    false,
                    Vec::new(),
                    &BUDGET,
                )
            })
            .collect();
        for _ in 0..20 {
            for recorder in &mut recorders {
                recorder.feed(chunk.as_bytes());
            }
        }
        for mut recorder in recorders {
            recorder.feed(b"data: [DONE]\n\n");
            recorder.finish(SseEnd::Eof);
            let summary = recorder.into_side().summary;
            assert_eq!(summary.classification_omission, None);
            assert_eq!(summary.has_text, Some(true));
            assert_eq!(summary.data_frames, 21);
        }
        assert_eq!(BUDGET.available_permits(), SUMMARY_BUDGET_BYTES);
    }

    #[test]
    fn a_frame_larger_than_any_before_it_grows_the_reservation() {
        static BUDGET: Semaphore = Semaphore::const_new(SUMMARY_FRAME_BYTES);
        let mut capture = SseRecorder::with_summary_budget(
            Instant::now(),
            200,
            false,
            false,
            Vec::new(),
            &BUDGET,
        );
        capture.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n\n");
        assert_eq!(
            BUDGET.available_permits(),
            SUMMARY_FRAME_BYTES - SUMMARY_RESERVE_STEP
        );
        let text = "x".repeat(10_000);
        let big = format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{text}\"}}}}]}}\n\n");
        for piece in big.as_bytes().chunks(700) {
            capture.feed(piece);
        }
        assert_eq!(
            BUDGET.available_permits(),
            SUMMARY_FRAME_BYTES - big.len().next_multiple_of(SUMMARY_RESERVE_STEP)
        );
        capture.finish(SseEnd::Eof);
        assert_eq!(BUDGET.available_permits(), SUMMARY_FRAME_BYTES);
        let summary = capture.into_side().summary;
        assert_eq!(summary.classification_omission, None);
        assert_eq!(summary.has_text, Some(true));
    }

    #[test]
    fn a_summary_only_buffer_never_outgrows_its_reservation() {
        static BUDGET: Semaphore = Semaphore::const_new(SUMMARY_FRAME_BYTES);
        let mut capture = SseRecorder::with_summary_budget(
            Instant::now(),
            200,
            false,
            false,
            Vec::new(),
            &BUDGET,
        );
        for size in [33 * 1024, 34 * 1024] {
            let frame = format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n",
                "x".repeat(size)
            );
            for piece in frame.as_bytes().chunks(4096) {
                capture.feed(piece);
                assert!(capture.pending.capacity() <= capture.summary_reserved);
            }
        }
        assert_eq!(
            BUDGET.available_permits(),
            SUMMARY_FRAME_BYTES - capture.summary_reserved
        );
        capture.finish(SseEnd::Eof);
        assert_eq!(BUDGET.available_permits(), SUMMARY_FRAME_BYTES);
    }

    #[test]
    fn a_data_only_ping_stays_out_of_the_data_gap_with_or_without_a_buffer() {
        static NO_CAPACITY: Semaphore = Semaphore::const_new(0);
        static BUDGET: LazyLock<Semaphore> = LazyLock::new(|| Semaphore::new(SUMMARY_BUDGET_BYTES));
        let answer = b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
        let mut buffered = SseRecorder::with_summary_budget(
            Instant::now(),
            200,
            false,
            false,
            Vec::new(),
            &BUDGET,
        );
        let mut unbuffered = SseRecorder::with_summary_budget(
            Instant::now(),
            200,
            false,
            false,
            Vec::new(),
            &NO_CAPACITY,
        );
        let feed = |bytes: &[u8], a: &mut SseRecorder, b: &mut SseRecorder| {
            a.feed(bytes);
            b.feed(bytes);
        };
        feed(answer, &mut buffered, &mut unbuffered);
        std::thread::sleep(std::time::Duration::from_millis(40));
        feed(
            b"data: {\"type\":\"ping\"}\n\n",
            &mut buffered,
            &mut unbuffered,
        );
        std::thread::sleep(std::time::Duration::from_millis(40));
        feed(answer, &mut buffered, &mut unbuffered);
        let gap = |recorder: SseRecorder| recorder.into_side().summary.max_data_gap_ms;
        let (buffered, unbuffered) = (gap(buffered), gap(unbuffered));
        assert!(buffered >= 80, "{buffered}");
        assert!(unbuffered >= 80, "{unbuffered}");
    }

    /// The `serde_json::Value` classification the typed parse replaced.
    mod value_path {
        use serde_json::Value;

        use super::super::{finish_reason, normalize_finish_reason, SseSummary};

        #[derive(Debug, Default, PartialEq, Eq)]
        pub(super) struct Facts {
            pub(super) text: bool,
            pub(super) reasoning: bool,
            pub(super) tool: bool,
        }

        fn string(v: &Value) -> &str {
            v.as_str().unwrap_or_default()
        }

        fn items(v: &Value) -> &[Value] {
            v.as_array().map_or(&[], Vec::as_slice)
        }

        impl Facts {
            pub(super) fn observe(&mut self, value: &Value, summary: &mut SseSummary) -> bool {
                if value.get("error").is_some_and(|e| !e.is_null()) || value["type"] == "error" {
                    summary.terminal = Some("error");
                    return true;
                }
                if let Some(choices) = value["choices"].as_array() {
                    for choice in choices {
                        self.text |= !string(&choice["text"]).is_empty();
                        for part in [&choice["delta"], &choice["message"]] {
                            self.text |= !string(&part["content"]).is_empty();
                            self.reasoning |= !string(&part["reasoning_content"]).is_empty()
                                || !string(&part["reasoning"]).is_empty();
                            self.tool |= !items(&part["tool_calls"]).is_empty()
                                || part["function_call"].is_object();
                            for content in items(&part["content"]) {
                                self.part(content);
                            }
                        }
                        finish_reason(summary, string(&choice["finish_reason"]));
                    }
                    return true;
                }
                if let Some(candidates) = value["candidates"].as_array() {
                    for candidate in candidates {
                        for part in items(&candidate["content"]["parts"]) {
                            let text = !string(&part["text"]).is_empty();
                            let thought = part["thought"] == true;
                            self.text |= text && !thought;
                            self.reasoning |= text && thought;
                            self.tool |= part["functionCall"].is_object();
                        }
                        finish_reason(summary, string(&candidate["finishReason"]));
                    }
                    return true;
                }
                let kind = string(&value["type"]);
                if kind.starts_with("response.") || value["object"] == "response" {
                    let response = value.get("response").unwrap_or(value);
                    for item in items(&response["output"])
                        .iter()
                        .chain([&value["item"], &value["part"]])
                    {
                        self.part(item);
                    }
                    match kind {
                        "response.output_text.delta" | "response.output_text.done" => {
                            self.text |= !string(&value["delta"]).is_empty()
                                || !string(&value["text"]).is_empty();
                        }
                        "response.completed" => {
                            summary.terminal = Some("success");
                            summary.finish_reason =
                                Some(if self.tool { "tool_calls" } else { "stop" });
                        }
                        "response.failed" => summary.terminal = Some("error"),
                        "response.incomplete" => {
                            summary.terminal = Some("incomplete");
                            finish_reason(
                                summary,
                                string(&response["incomplete_details"]["reason"]),
                            );
                        }
                        kind if kind.starts_with("response.reasoning_") => self.reasoning = true,
                        kind if kind.starts_with("response.function_call_")
                            || kind.starts_with("response.custom_tool_call_") =>
                        {
                            self.tool = true
                        }
                        _ => {}
                    }
                    return true;
                }
                match kind {
                    "message_start"
                    | "message_delta"
                    | "message_stop"
                    | "content_block_start"
                    | "content_block_delta"
                    | "content_block_stop"
                    | "ping" => {
                        self.part(&value["content_block"]);
                        self.part(&value["delta"]);
                        for item in items(&value["message"]["content"]) {
                            self.part(item);
                        }
                        if let Some(reason) =
                            normalize_finish_reason(string(&value["delta"]["stop_reason"]))
                        {
                            summary.finish_reason = Some(reason);
                        }
                        if kind == "message_stop" {
                            summary.terminal.get_or_insert("success");
                        }
                        true
                    }
                    _ => false,
                }
            }

            fn part(&mut self, value: &Value) {
                match string(&value["type"]) {
                    "text" | "text_delta" | "output_text" => {
                        self.text |= !string(&value["text"]).is_empty()
                    }
                    "reasoning" | "summary_text" | "reasoning_text" | "thinking"
                    | "thinking_delta" | "redacted_thinking" => self.reasoning = true,
                    "tool_use"
                    | "server_tool_use"
                    | "input_json_delta"
                    | "function_call"
                    | "custom_tool_call"
                    | "web_search_call"
                    | "file_search_call"
                    | "code_interpreter_call"
                    | "computer_call"
                    | "mcp_call" => self.tool = true,
                    "message" => {
                        for item in items(&value["content"]) {
                            self.part(item);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Each payload's outcome: `None` when it does not parse, otherwise
    /// whether it was recognized and whether its `type` is `ping`.
    type Outcomes = Vec<Option<(bool, bool)>>;

    fn classify_typed(payloads: &[&str]) -> (Facts, serde_json::Value, Outcomes) {
        let mut facts = Facts::default();
        let mut summary = SseSummary::default();
        let outcomes = payloads
            .iter()
            .map(|payload| {
                serde_json::from_slice::<Frame<'_>>(payload.as_bytes())
                    .ok()
                    .map(|frame| (facts.observe(&frame, &mut summary), frame.kind() == "ping"))
            })
            .collect();
        (facts, serde_json::to_value(summary).unwrap(), outcomes)
    }

    fn classify_value(payloads: &[&str]) -> (value_path::Facts, serde_json::Value, Outcomes) {
        let mut facts = value_path::Facts::default();
        let mut summary = SseSummary::default();
        let outcomes = payloads
            .iter()
            .map(|payload| {
                serde_json::from_slice::<serde_json::Value>(payload.as_bytes())
                    .ok()
                    .map(|value| (facts.observe(&value, &mut summary), value["type"] == "ping"))
            })
            .collect();
        (facts, serde_json::to_value(summary).unwrap(), outcomes)
    }

    #[test]
    fn typed_classification_matches_the_value_path_for_every_shape() {
        let streams: &[&[&str]] = &[
            // Chat Completions
            &[
                r#"{"id":"c","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}"#,
                r#"{"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}"#,
                r#"{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1}}"#,
            ],
            &[r#"{"choices":[{"delta":{"reasoning_content":"think"}}]}"#],
            &[r#"{"choices":[{"delta":{"reasoning":"think"}}]}"#],
            &[r#"{"choices":[{"delta":{"reasoning":""},"finish_reason":"length"}]}"#],
            &[
                r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"f"}}]},"finish_reason":"tool_calls"}]}"#,
            ],
            &[r#"{"choices":[{"delta":{"tool_calls":[]},"finish_reason":"content_filter"}]}"#],
            &[
                r#"{"choices":[{"delta":{"function_call":{"name":"f"}},"finish_reason":"function_call"}]}"#,
            ],
            &[r#"{"choices":[{"delta":{"function_call":"f","tool_calls":"x"}}]}"#],
            &[
                r#"{"choices":[{"delta":{"content":[{"type":"text","text":"a"},{"type":"thinking","thinking":"b"}]}}]}"#,
            ],
            &[
                r#"{"choices":[{"message":{"content":"full","tool_calls":[{}]},"finish_reason":"stop"}]}"#,
            ],
            &[r#"{"choices":[{"text":"legacy","finish_reason":"weird"},{"text":""}]}"#],
            &[r#"{"choices":[]}"#, r#"{"choices":"none"}"#],
            &[r#"{"choices":[1,"x",null,{"delta":null,"message":[]}]}"#],
            &[r#"{"choices":[{"delta":{"content":"esc\"aped\n"}}]}"#],
            &[r#"{"choices":[{"delta":{"content":"a"}}],"choices":"later"}"#],
            &[r#"{"choices":[{"finish_reason":null,"delta":{"content":5}}]}"#],
            // Gemini
            &[
                r#"{"candidates":[{"content":{"parts":[{"text":"thinking","thought":true}],"role":"model"}}]}"#,
                r#"{"candidates":[{"content":{"parts":[{"text":"answer"}]},"finishReason":"STOP"}],"usageMetadata":{}}"#,
            ],
            &[
                r#"{"candidates":[{"content":{"parts":[{"functionCall":{"name":"f","args":{}}}]},"finishReason":"MAX_TOKENS"}]}"#,
            ],
            &[
                r#"{"candidates":[{"content":{"parts":[{"text":"x","thought":"true"}]},"finishReason":"SAFETY"}]}"#,
            ],
            &[
                r#"{"candidates":[{"finishReason":"OTHER"},{"content":"x"},{"content":{"parts":{}}}]}"#,
            ],
            &[r#"{"candidates":[]}"#],
            // Responses API
            &[
                r#"{"type":"response.created","response":{"id":"r","object":"response","status":"in_progress","output":[]}}"#,
                r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"message","content":[]}}"#,
                r#"{"type":"response.content_part.added","part":{"type":"output_text","text":""}}"#,
                r#"{"type":"response.output_text.delta","delta":"hel"}"#,
                r#"{"type":"response.output_text.done","text":"hello"}"#,
                r#"{"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"output_text","text":"hello"}]}]}}"#,
            ],
            &[
                r#"{"type":"response.reasoning_summary_text.delta","delta":"r"}"#,
                r#"{"type":"response.output_item.added","item":{"type":"function_call","name":"f"}}"#,
                r#"{"type":"response.function_call_arguments.delta","delta":"{"}"#,
                r#"{"type":"response.completed","response":{"output":[]}}"#,
            ],
            &[r#"{"type":"response.custom_tool_call_input.delta","delta":"x"}"#],
            &[r#"{"type":"response.output_item.done","item":{"type":"web_search_call"}}"#],
            &[
                r#"{"type":"response.output_item.done","item":{"type":"reasoning","summary":[{"type":"summary_text","text":"s"}]}}"#,
            ],
            &[r#"{"type":"response.failed","response":{"error":{"message":"x"}}}"#],
            &[
                r#"{"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}"#,
            ],
            &[r#"{"type":"response.incomplete","incomplete_details":{"reason":"content_filter"}}"#],
            &[
                r#"{"type":"response.incomplete","response":null,"incomplete_details":{"reason":"max_output_tokens"}}"#,
            ],
            &[
                r#"{"object":"response","output":[{"type":"mcp_call"},{"type":"message","content":[{"type":"text","text":"t"}]}]}"#,
            ],
            &[r#"{"type":"response.output_text.delta","delta":{"text":"obj"}}"#],
            &[r#"{"type":"response.output_text.delta","delta":"x","delta":""}"#],
            &[r#"{"type":"response.in_progress","response":"text","item":"x","part":[1]}"#],
            // Anthropic Messages
            &[
                r#"{"type":"message_start","message":{"id":"m","content":[],"usage":{"input_tokens":1}}}"#,
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"t"}}"#,
                r#"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#,
                r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"a"}}"#,
                r#"{"type":"content_block_stop","index":1}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}"#,
                r#"{"type":"message_stop"}"#,
            ],
            &[
                r#"{"type":"content_block_start","content_block":{"type":"tool_use","name":"f","input":{}}}"#,
                r#"{"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{"}}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#,
            ],
            &[r#"{"type":"content_block_start","content_block":{"type":"server_tool_use"}}"#],
            &[
                r#"{"type":"content_block_start","content_block":{"type":"redacted_thinking","data":"x"}}"#,
            ],
            &[r#"{"type":"message_start","message":{"content":[{"type":"text","text":"pre"}]}}"#],
            &[r#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}"#],
            &[r#"{"type":"message_delta","delta":{"stop_reason":"stop_sequence"}}"#],
            &[r#"{"type":"message_delta","delta":{"stop_reason":"pause_turn"}}"#],
            &[r#"{"type":"message_delta","delta":"text","message":"x"}"#],
            &[r#"{"type":"ping"}"#],
            // Errors
            &[r#"{"error":{"message":"boom","type":"server_error"}}"#],
            &[r#"{"type":"error","error":{"type":"overloaded_error"}}"#],
            &[r#"{"error":null,"choices":[{"delta":{"content":"ok"}}]}"#],
            &[
                r#"{"error":false}"#,
                r#"{"error":""}"#,
                r#"{"error":0}"#,
                r#"{"error":[]}"#,
            ],
            &[r#"{"error":{"x":1},"error":null}"#],
            // Unrecognized and malformed
            &[
                r#"{}"#,
                r#"{"type":"unknown"}"#,
                r#"{"foo":{"bar":[1,2,{"baz":null}]}}"#,
            ],
            &[
                r#"[1,2]"#,
                r#""str""#,
                r#"42"#,
                r#"null"#,
                r#"true"#,
                r#"-1.5e3"#,
            ],
            &[
                r#""#,
                r#"{"#,
                r#"{"choices":[}"#,
                r#"{} trailing"#,
                r#"not json"#,
            ],
            &[r#"{"type":5,"object":["response"]}"#],
            &[r#"{"type":"response.completed"}"#],
        ];
        for payloads in streams {
            let (typed_facts, typed_summary, typed) = classify_typed(payloads);
            let (value_facts, value_summary, value) = classify_value(payloads);
            assert_eq!(typed, value, "{payloads:?}");
            assert_eq!(
                (typed_facts.text, typed_facts.reasoning, typed_facts.tool),
                (value_facts.text, value_facts.reasoning, value_facts.tool),
                "{payloads:?}"
            );
            assert_eq!(typed_summary, value_summary, "{payloads:?}");
        }
    }
}
