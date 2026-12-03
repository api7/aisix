//! Export-only SSE diagnostics. Raw frames are projected for one exporter
//! and rechecked against its live resource before each delivery attempt.

use std::collections::HashMap;

use aisix_core::{
    error_redaction::ErrorRedactor, snapshot::SnapshotHandle, AisixSnapshot, ObservabilityExporter,
};
use aisix_gateway::sse_observe::{SseMode, SseSide, SseSummary};
use serde::Serialize;

const MAX_CAPTURE_JSON_BYTES: usize = 768 * 1024;
const MAX_CREDENTIAL_SCAN_FIELDS: usize = 1024;
const MAX_CREDENTIAL_SCAN_PATH_BYTES: usize = 256;

#[derive(Clone, Debug, Serialize)]
pub struct SsePairSummary {
    pub upstream: SseSummary,
    pub downstream: SseSummary,
}

pub struct SseExport {
    pub upstream: Option<SseSide>,
    pub downstream: Option<SseSide>,
    pub snapshot: SnapshotHandle<AisixSnapshot>,
    pub redactor: ErrorRedactor,
    pub blocked: bool,
    pub protected_upstream: bool,
}

impl SseExport {
    pub fn summary(&self) -> SsePairSummary {
        let summarize =
            |side: &Option<SseSide>| side.as_ref().map(|s| s.summary.clone()).unwrap_or_default();
        SsePairSummary {
            upstream: summarize(&self.upstream),
            downstream: summarize(&self.downstream),
        }
    }

    pub(crate) fn capture(
        &self,
        exporter: &ObservabilityExporter,
    ) -> Option<(SseBinding, SseMode, Option<SseMode>)> {
        let current = self
            .snapshot
            .load()
            .observability_exporters
            .get_by_name(&exporter.name)?;
        if !current.value.enabled || current.value != *exporter {
            return None;
        }
        let targets = [&self.upstream, &self.downstream]
            .into_iter()
            .filter_map(Option::as_ref)
            .flat_map(|side| &side.targets)
            .filter(|t| t.id == current.id && t.revision == current.revision);
        let tail = targets
            .clone()
            .find(|target| !target.mode.is_full())
            .map(|t| t.mode);
        let mode = targets
            .filter(|t| {
                !t.mode.is_full()
                    || current
                        .value
                        .sse_debug
                        .as_ref()
                        .is_some_and(|debug| debug.expires_at > chrono::Utc::now())
            })
            .max_by_key(|t| t.mode.is_full())?
            .mode;
        let expires_at = mode
            .is_full()
            .then(|| current.value.sse_debug.as_ref().map(|cfg| cfg.expires_at))
            .flatten();
        Some((
            SseBinding {
                snapshot: self.snapshot.clone(),
                id: current.id.clone(),
                revision: current.revision,
                expires_at,
            },
            mode,
            tail.filter(|_| mode.is_full()),
        ))
    }

    pub(crate) fn encode(&self, binding: &SseBinding, mode: SseMode) -> SseCapture {
        let mut remaining = MAX_CAPTURE_JSON_BYTES;
        let mut side = |source: &Option<SseSide>, protected| {
            let starting_budget = remaining;
            let mut out = SseCaptureSide::new(mode);
            let Some(source) = source.as_ref() else {
                out.omission = Some("unavailable");
                return out;
            };
            if self.blocked || protected {
                out.omit(source.summary.frames, "output_guardrail");
                return out;
            }
            if !source
                .targets
                .iter()
                .any(|t| t.id == binding.id && t.revision == binding.revision && t.mode == mode)
            {
                out.omit(source.summary.frames, "not_selected");
                return out;
            }
            let source_frames = &source.frames[&mode];
            out.omission = source_frames.omission;
            out.dropped_frames = source_frames.dropped;
            out.oversized_frames = source_frames.oversized;
            out.invalid_utf8_frames = source_frames.invalid_utf8;
            out.truncated = out.dropped_frames != 0 || source.summary.partial_bytes != 0;
            let mut frames: Box<dyn Iterator<Item = _>> = if mode.is_full() {
                Box::new(source_frames.entries.iter())
            } else {
                Box::new(source_frames.entries.iter().rev())
            };
            for frame in &mut frames {
                let Some((bytes, redacted)) = secure_frame(&frame.bytes, &self.redactor) else {
                    out.dropped_frames += 1;
                    out.redacted_frames += 1;
                    out.omission = Some("unsafe_frame");
                    out.truncated = true;
                    continue;
                };
                let frame = ExportedSseFrame {
                    seq: frame.seq,
                    at_ms: frame.at_ms,
                    bytes,
                    redacted,
                };
                let cost =
                    serde_json::to_vec(&frame).map_or(usize::MAX, |v| v.len().saturating_add(1));
                if cost > remaining {
                    out.omission = Some("delivery_size");
                    out.dropped_frames += 1 + frames.count() as u64;
                    out.truncated = true;
                    break;
                }
                remaining -= cost;
                out.redacted_frames += u64::from(redacted);
                out.frames.push(frame);
            }
            if !mode.is_full() {
                out.frames.reverse();
            }
            if let Some(reason) = credential_split_omission(&out.frames, &self.redactor) {
                out.redacted_frames = out.frames.len() as u64;
                out.omit(source.summary.frames, reason);
                out.frames.clear();
                remaining = starting_budget;
            }
            out
        };
        SseCapture {
            mode: if mode.is_full() { "full" } else { "tail" },
            upstream: side(&self.upstream, self.protected_upstream),
            downstream: side(&self.downstream, false),
            wire_bytes: MAX_CAPTURE_JSON_BYTES - remaining,
        }
    }
}

fn secure_frame(frame: &str, redactor: &ErrorRedactor) -> Option<(String, bool)> {
    if frame
        .bytes()
        .any(|b| b.is_ascii_control() && !b"\t\r\n".contains(&b))
    {
        return None;
    }
    if !redactor.is_empty() && frame.as_bytes().contains(&b'\\') {
        let original = aisix_gateway::sse::parse_frame(frame.as_bytes());
        if original
            .data
            .is_some_and(|data| serde_json::from_slice::<serde_json::Value>(&data).is_err())
        {
            return None;
        }
    }
    let media_safe = crate::sink::omit_base64_media_in_sse(frame);
    let stored = redactor.redact(&media_safe);
    // A provider can echo a credential via JSON escaping. Test decoded
    // strings as well and omit the frame when the raw substitution did
    // not remove them.
    let fields = aisix_gateway::sse::parse_frame(stored.as_bytes());
    if let Some(data) = fields.data.as_deref() {
        match serde_json::from_slice(data) {
            Ok(value) if json_contains_redacted_string(&value, redactor) => return None,
            Err(_) if !redactor.is_empty() && data.contains(&b'\\') => return None,
            _ => {}
        }
    }
    let redacted = stored != frame;
    Some((stored, redacted))
}

// SSE clients concatenate successive deltas in the same output field. Test
// the same decoded fragments together. On a match omit the side so a
// downstream reader cannot recover a credential by joining its frames.
fn credential_split_omission(
    frames: &[ExportedSseFrame],
    redactor: &ErrorRedactor,
) -> Option<&'static str> {
    if redactor.is_empty() || frames.len() < 2 {
        return None;
    }
    let mut fields = HashMap::new();
    for frame in frames {
        let parsed = aisix_gateway::sse::parse_frame(frame.bytes.as_bytes());
        if let Some(data) = parsed.data.as_deref() {
            let value = match serde_json::from_slice(data) {
                Ok(value) => value,
                Err(_) if data == b"[DONE]" => continue,
                Err(_) => serde_json::Value::String(std::str::from_utf8(data).ok()?.to_owned()),
            };
            if !append_string_fields(&value, &mut String::new(), &mut fields) {
                return Some("credential_scan_capacity");
            }
        }
    }
    fields
        .values()
        .any(|value| redactor.contains_secret(value))
        .then_some("credential_redaction")
}

fn append_string_fields(
    value: &serde_json::Value,
    path: &mut String,
    fields: &mut HashMap<String, String>,
) -> bool {
    if path.len() > MAX_CREDENTIAL_SCAN_PATH_BYTES {
        return false;
    }
    match value {
        serde_json::Value::String(text) => {
            if fields.len() >= MAX_CREDENTIAL_SCAN_FIELDS && !fields.contains_key(path) {
                return false;
            }
            fields.entry(path.clone()).or_default().push_str(text);
            true
        }
        serde_json::Value::Object(object) => object.iter().all(|(key, value)| {
            let start = path.len();
            path.push('/');
            for c in key.chars() {
                match c {
                    '/' => path.push_str("~1"),
                    '~' => path.push_str("~0"),
                    char => path.push(char),
                }
                if path.len() > MAX_CREDENTIAL_SCAN_PATH_BYTES {
                    return false;
                }
            }
            let kept = append_string_fields(value, path, fields);
            path.truncate(start);
            kept
        }),
        serde_json::Value::Array(array) => array.iter().enumerate().all(|(index, value)| {
            use std::fmt::Write as _;
            let start = path.len();
            let index = value["index"].as_u64().unwrap_or(index as u64);
            let _ = write!(path, "/{index}");
            let kept = append_string_fields(value, path, fields);
            path.truncate(start);
            kept
        }),
        _ => true,
    }
}

fn json_contains_redacted_string(value: &serde_json::Value, redactor: &ErrorRedactor) -> bool {
    match value {
        serde_json::Value::String(s) => redactor.contains_secret(s),
        serde_json::Value::Array(list) => list
            .iter()
            .any(|v| json_contains_redacted_string(v, redactor)),
        serde_json::Value::Object(map) => map.iter().any(|(k, v)| {
            redactor.contains_secret(k) || json_contains_redacted_string(v, redactor)
        }),
        _ => false,
    }
}

#[derive(Clone)]
pub(crate) struct SseBinding {
    snapshot: SnapshotHandle<AisixSnapshot>,
    id: String,
    revision: i64,
    expires_at: Option<chrono::DateTime<chrono::Utc>>,
}

impl SseBinding {
    pub(crate) fn omission(&self) -> Option<&'static str> {
        let live = self
            .snapshot
            .load()
            .observability_exporters
            .get_by_id(&self.id);
        if !live.is_some_and(|row| row.value.enabled && row.revision == self.revision) {
            return Some("exporter_changed");
        }
        self.expires_at
            .filter(|expires| chrono::Utc::now() >= *expires)
            .map(|_| "expired")
    }
}

impl std::fmt::Debug for SseBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SseBinding").finish_non_exhaustive()
    }
}

#[derive(Debug, Serialize)]
pub struct SseCapture {
    pub mode: &'static str,
    pub upstream: SseCaptureSide,
    pub downstream: SseCaptureSide,
    #[serde(skip)]
    pub(crate) wire_bytes: usize,
}

impl SseCapture {
    pub(crate) fn omitted(&self, reason: &'static str) -> Self {
        Self {
            mode: self.mode,
            upstream: self.upstream.omitted(reason),
            downstream: self.downstream.omitted(reason),
            wire_bytes: 0,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct SseCaptureSide {
    pub max_bytes: u32,
    pub max_events: u32,
    pub frames: Vec<ExportedSseFrame>,
    pub dropped_frames: u64,
    pub oversized_frames: u64,
    pub invalid_utf8_frames: u64,
    pub redacted_frames: u64,
    pub truncated: bool,
    pub omission: Option<&'static str>,
}

impl SseCaptureSide {
    fn new(mode: SseMode) -> Self {
        Self {
            max_bytes: mode.max_bytes(),
            max_events: mode.max_events() as u32,
            frames: Vec::new(),
            dropped_frames: 0,
            oversized_frames: 0,
            invalid_utf8_frames: 0,
            redacted_frames: 0,
            truncated: false,
            omission: None,
        }
    }

    fn omit(&mut self, frames: u64, reason: &'static str) {
        self.dropped_frames = frames;
        self.truncated = frames > 0;
        self.omission = Some(reason);
    }

    fn omitted(&self, reason: &'static str) -> Self {
        Self {
            max_bytes: self.max_bytes,
            max_events: self.max_events,
            frames: Vec::new(),
            dropped_frames: self.dropped_frames + self.frames.len() as u64,
            oversized_frames: self.oversized_frames,
            invalid_utf8_frames: self.invalid_utf8_frames,
            redacted_frames: self.redacted_frames,
            truncated: self.truncated || !self.frames.is_empty(),
            omission: self.omission.or(Some(reason)),
        }
    }
}

#[derive(Serialize)]
pub struct ExportedSseFrame {
    pub seq: u64,
    pub at_ms: u64,
    pub bytes: String,
    pub redacted: bool,
}

impl std::fmt::Debug for ExportedSseFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExportedSseFrame")
            .field("seq", &self.seq)
            .field("at_ms", &self.at_ms)
            .field("redacted", &self.redacted)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_escaped_credentials_are_omitted() {
        let redactor = ErrorRedactor::default().secret("sk-demo-private");
        let malformed = concat!(r#"data: {"echo":"\u0073k-demo-private"} trailing"#, "\n\n");
        assert!(secure_frame(malformed, &redactor).is_none());
        assert!(secure_frame("data: [DONE]\n\n", &redactor).is_some());
        assert!(secure_frame("data: plain opaque event\n\n", &redactor).is_some());
    }
}
