//! Bounded, read-only SSE observations at the HTTP body boundaries.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, LazyLock};
use std::time::{Instant, SystemTime};

use serde::Serialize;
use serde_json::Value;
use tokio::sync::{Semaphore, SemaphorePermit};

use crate::sse::{lines, parse_field, parse_frame, FrameBoundary};

const SUMMARY_FRAME_BYTES: usize = 64 * 1024;
const FULL_FRAME_LIMIT: usize = 4096;
static SUMMARY_BYTES: LazyLock<Semaphore> = LazyLock::new(|| Semaphore::new(16 * 1024 * 1024));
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

fn capture_buffer_cap(frames: &HashMap<SseMode, SseFrames>, summary_budget: bool) -> usize {
    frames
        .iter()
        .filter(|(_, frames)| frames.omission.is_none())
        .map(|(mode, _)| mode.max_bytes() as usize)
        .max()
        .unwrap_or_default()
        .max(if summary_budget {
            SUMMARY_FRAME_BYTES
        } else {
            0
        })
}

pub struct SseRecorder {
    started: Instant,
    side: SseSide,
    boundary: FrameBoundary,
    pending: Vec<u8>,
    pending_len: usize,
    last_byte_ms: u64,
    last_data_ms: Option<u64>,
    buffer_cap: usize,
    summary_permit: Option<SemaphorePermit<'static>>,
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
        let summary_permit = (!encoded)
            .then(|| {
                summary_bytes
                    .try_acquire_many(SUMMARY_FRAME_BYTES as u32)
                    .ok()
            })
            .flatten();
        let buffer_cap = capture_buffer_cap(&frames, summary_permit.is_some());
        let classification_omission =
            (!encoded && buffer_cap < SUMMARY_FRAME_BYTES).then_some("summary_capacity");
        Self {
            started,
            side: SseSide {
                summary: SseSummary {
                    status: Some(status),
                    classification_omission,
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
            pending: Vec::new(),
            pending_len: 0,
            last_byte_ms: 0,
            last_data_ms: None,
            buffer_cap,
            summary_permit,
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
        let cap = capture_buffer_cap(&self.side.frames, self.summary_permit.is_some());
        if cap < SUMMARY_FRAME_BYTES {
            self.side.summary.classification_omission = Some("summary_capacity");
        }
        if cap < self.buffer_cap {
            self.buffer_cap = cap;
            self.pending.truncate(cap);
            self.pending.shrink_to(cap);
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
                self.pending_len = self.pending_len.saturating_add(part.len());
                let kept = part.len().min(self.buffer_cap - self.pending.len());
                self.pending.extend_from_slice(&part[..kept]);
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
        let mut data = false;
        let mut comment = false;
        let mut substantive = false;
        for line in lines(&self.pending) {
            let bytes = &self.pending[line.start..line.end];
            comment |= bytes.starts_with(b":");
            if let Some((b"data", value)) = parse_field(bytes) {
                data = true;
                substantive |= !value.is_empty();
            }
        }
        s.data_frames += u64::from(data);
        s.comment_frames += u64::from(comment);
        let text = complete
            .then(|| std::str::from_utf8(&self.pending).ok())
            .flatten();
        if data && complete && self.pending_len <= SUMMARY_FRAME_BYTES {
            let fields = parse_frame(&self.pending);
            let payload = fields.data.as_deref().unwrap_or_default();
            if matches!(fields.event, Some(b"ping" | b"keepalive")) {
                substantive = false;
            }
            if payload == b"[DONE]" {
                substantive = false;
                s.terminal.get_or_insert("success");
                self.classifiable = true;
            } else if let Ok(value) = serde_json::from_slice::<Value>(payload) {
                substantive &= value["type"] != "ping";
                let recognized = self.facts.observe(&value, s);
                self.classifiable |= recognized;
                self.unknown |= !recognized && !payload.is_empty();
            } else {
                self.unknown = true;
            }
        } else if data || !complete {
            self.unknown = true;
        }
        if substantive {
            if let Some(previous) = self.last_data_ms.replace(self.last_byte_ms) {
                s.max_data_gap_ms = s.max_data_gap_ms.max(self.last_byte_ms - previous);
            }
        }
        if !self.side.frames.is_empty() {
            let frame = text
                .filter(|_| {
                    self.side.frames.iter().any(|(mode, frames)| {
                        frames.omission.is_none() && self.pending_len <= mode.max_bytes() as usize
                    })
                })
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

#[derive(Debug, Default)]
struct Facts {
    text: bool,
    reasoning: bool,
    tool: bool,
}

fn string(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}

fn items(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}

impl Facts {
    fn observe(&mut self, value: &Value, summary: &mut SseSummary) -> bool {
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
                    self.tool |=
                        !items(&part["tool_calls"]).is_empty() || part["function_call"].is_object();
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
                    self.text |=
                        !string(&value["delta"]).is_empty() || !string(&value["text"]).is_empty();
                }
                "response.completed" => {
                    summary.terminal = Some("success");
                    summary.finish_reason = Some(if self.tool { "tool_calls" } else { "stop" });
                }
                "response.failed" => summary.terminal = Some("error"),
                "response.incomplete" => {
                    summary.terminal = Some("incomplete");
                    finish_reason(summary, string(&response["incomplete_details"]["reason"]));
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
                for item in items(&value["content"]) {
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
}
