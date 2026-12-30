//! Export-only SSE diagnostics. Raw frames are projected for one exporter
//! and rechecked against its live resource before each delivery attempt.

use std::collections::{HashMap, HashSet};

use aisix_core::ResourceEntry;
use aisix_core::{
    error_redaction::ErrorRedactor, snapshot::SnapshotHandle, AisixSnapshot, ObservabilityExporter,
};
use aisix_gateway::sse_observe::{SseMode, SseSide, SseSummary};
use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::{Deserializer, Serialize};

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
        exporter: &ResourceEntry<ObservabilityExporter>,
    ) -> Option<(SseBinding, SseMode, Option<SseMode>)> {
        let current = self
            .snapshot
            .load()
            .observability_exporters
            .get_by_id(&exporter.id)?;
        if !current.value.enabled || current.value != exporter.value {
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
                if reason == "credential_redaction" {
                    out.redacted_frames = out.frames.len() as u64;
                }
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
        if original.data.is_some_and(|data| {
            data.contains(&b'\\') && serde_json::from_slice::<serde_json::Value>(&data).is_err()
        }) {
            return None;
        }
    }
    let media_safe = crate::sink::omit_base64_media_in_sse(frame);
    let stored = redactor.redact(&media_safe);
    // Check decoded strings and duplicate members before exporting raw JSON.
    let fields = aisix_gateway::sse::parse_frame(stored.as_bytes());
    if let Some(data) = fields.data.as_deref() {
        let mut json = serde_json::Deserializer::from_slice(data);
        if let Err(err) = JsonCredentialScan(redactor)
            .deserialize(&mut json)
            .and_then(|()| json.end())
        {
            if err.is_data() || (!redactor.is_empty() && data.contains(&b'\\')) {
                return None;
            }
        }
    }
    let redacted = stored != frame;
    Some((stored, redacted))
}

#[derive(Clone, Copy)]
struct JsonCredentialScan<'a>(&'a ErrorRedactor);

impl<'de> DeserializeSeed<'de> for JsonCredentialScan<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for JsonCredentialScan<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<(), E> {
        if self.0.contains_secret(value) {
            return Err(E::custom("JSON string contains a registered credential"));
        }
        Ok(())
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
        let mut keys = HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            self.visit_str(&key)?;
            if !keys.insert(key) {
                return Err(de::Error::custom("duplicate JSON member"));
            }
            map.next_value_seed(self)?;
        }
        Ok(())
    }

    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<(), S::Error> {
        while seq.next_element_seed(self)?.is_some() {}
        Ok(())
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }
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
    let mut events = Vec::with_capacity(frames.len());
    for frame in frames {
        let parsed = aisix_gateway::sse::parse_frame(frame.bytes.as_bytes());
        if let Some(data) = parsed.data.as_deref() {
            let value = match serde_json::from_slice(data) {
                Ok(value) => value,
                Err(_) if data == b"[DONE]" => continue,
                Err(_) => serde_json::Value::String(std::str::from_utf8(data).ok()?.to_owned()),
            };
            let kind = value["type"]
                .as_str()
                .or_else(|| {
                    parsed
                        .event
                        .and_then(|event| std::str::from_utf8(event).ok())
                })
                .or_else(|| value["result"]["kind"].as_str());
            let identity = (
                kind,
                value["id"].as_str(),
                value["item_id"].as_str(),
                value["output_index"].as_u64(),
                value["content_index"].as_u64(),
                value["summary_index"].as_u64(),
                value["index"].as_u64(),
                value["result"]["artifact"]["artifactId"].as_str(),
            );
            let path = serde_json::to_string(&identity).expect("SSE identity is scalar");
            events.push((path, value));
        }
    }
    // Each string was checked by itself already, so only a field that comes
    // more than once can hold a credential in pieces. The rest — a request
    // echoed whole, tools and all — is not kept.
    let mut repeated: HashMap<u64, bool> = HashMap::new();
    for (path, value) in &mut events {
        visit_string_fields(value, path, &mut |path, _| {
            repeated
                .entry(path_hash(path))
                .and_modify(|repeated| *repeated = true)
                .or_default();
            true
        });
    }
    let mut fields: HashMap<String, String> = HashMap::new();
    for (path, value) in &mut events {
        let kept = visit_string_fields(value, path, &mut |path, text| {
            if repeated.get(&path_hash(path)) != Some(&true) {
                return true;
            }
            if path.len() > MAX_CREDENTIAL_SCAN_PATH_BYTES
                || (fields.len() >= MAX_CREDENTIAL_SCAN_FIELDS && !fields.contains_key(path))
            {
                return false;
            }
            fields.entry(path.to_owned()).or_default().push_str(text);
            true
        });
        if !kept {
            return Some("credential_scan_capacity");
        }
    }
    fields
        .values()
        .any(|value| redactor.contains_secret(value))
        .then_some("credential_redaction")
}

fn path_hash(path: &str) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    path.hash(&mut hasher);
    hasher.finish()
}

/// Call `visit` with the path and text of every string under `value`, until
/// it answers `false`.
fn visit_string_fields(
    value: &serde_json::Value,
    path: &mut String,
    visit: &mut impl FnMut(&str, &str) -> bool,
) -> bool {
    match value {
        serde_json::Value::String(text) => visit(path, text),
        serde_json::Value::Object(object) => object.iter().all(|(key, value)| {
            let start = path.len();
            path.push('/');
            for c in key.chars() {
                match c {
                    '/' => path.push_str("~1"),
                    '~' => path.push_str("~0"),
                    char => path.push(char),
                }
            }
            let kept = visit_string_fields(value, path, visit);
            path.truncate(start);
            kept
        }),
        serde_json::Value::Array(array) => array.iter().enumerate().all(|(index, value)| {
            use std::fmt::Write as _;
            let start = path.len();
            let index = value["index"].as_u64().unwrap_or(index as u64);
            let _ = write!(path, "/{index}");
            let kept = visit_string_fields(value, path, visit);
            path.truncate(start);
            kept
        }),
        _ => true,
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

    #[test]
    fn escaped_comment_does_not_hide_the_done_frame() {
        let redactor = ErrorRedactor::default().secret("mock-private-value");
        let raw = ": provider \\path mock-private-value\ndata: [DONE]\n\n";
        let expected = ": provider \\path ***\ndata: [DONE]\n\n";
        assert_eq!(secure_frame(raw, &redactor), Some((expected.into(), true)));
    }

    #[test]
    fn raw_json_rejects_duplicate_members_and_checks_decoded_strings() {
        let redactor = ErrorRedactor::default().secret("mock-private-value");
        let ambiguous = concat!(
            r#"data: {"nested":[{"echo":"\u006dock-private-value","\u0065cho":"ordinary"}]}"#,
            "\n\n"
        );
        assert!(secure_frame(ambiguous, &redactor).is_none());
        let duplicate = concat!(r#"data: {"echo":"left","echo":"right"}"#, "\n\n");
        assert!(secure_frame(duplicate, &redactor).is_none());
        let encoded = concat!(r#"data: {"echo":"\u006dock-private-value"}"#, "\n\n");
        assert!(secure_frame(encoded, &redactor).is_none());
        let normal = concat!(r#"data: {"echo":"café","other":[1,true,null]}"#, "\n\n");
        assert_eq!(
            secure_frame(normal, &redactor),
            Some((normal.into(), false))
        );
    }

    /// A Responses stream repeats the request's tools in several events, each
    /// once per event type.
    #[test]
    fn fields_that_come_once_take_no_room_in_the_credential_scan() {
        let redactor = ErrorRedactor::default().secret("sk-secret-value");
        let tools: Vec<serde_json::Value> = (0..2000)
            .map(|i| serde_json::json!({"name": format!("t{i}"), "description": "d".repeat(20)}))
            .collect();
        let deep = "k".repeat(2 * MAX_CREDENTIAL_SCAN_PATH_BYTES);
        let event = |kind: &str| {
            serde_json::json!({"type": kind, "response": {"tools": tools, &deep: "x"}}).to_string()
        };
        let frame = |data: String| ExportedSseFrame {
            seq: 0,
            at_ms: 0,
            bytes: format!("data: {data}\n\n"),
            redacted: false,
        };
        let delta = |text: &str| {
            serde_json::json!({"type": "response.output_text.delta", "delta": text}).to_string()
        };
        let mut frames = vec![
            frame(event("response.created")),
            frame(delta("sk-secret-")),
            frame(event("response.completed")),
        ];
        assert_eq!(credential_split_omission(&frames, &redactor), None);
        frames.push(frame(delta("value")));
        assert_eq!(
            credential_split_omission(&frames, &redactor),
            Some("credential_redaction")
        );
    }

    #[test]
    fn joins_only_deltas_of_the_same_logical_part() {
        let redactor = ErrorRedactor::default().secret("mock-private-value");
        let frame = |bytes| ExportedSseFrame {
            seq: 0,
            at_ms: 0,
            redacted: false,
            bytes,
        };
        let delta = |kind, item, output, content, text| {
            frame(format!(
                "data: {{\"type\":\"{kind}\",\"item_id\":\"{item}\",\"output_index\":{output},\"content_index\":{content},\"delta\":\"{text}\"}}\n\n"
            ))
        };
        let text_delta = "response.output_text.delta";
        for second in [
            delta(text_delta, "msg-1", 0, 1, "private-value"),
            delta(text_delta, "msg-2", 0, 0, "private-value"),
            delta(text_delta, "msg-1", 1, 0, "private-value"),
            delta("response.refusal.delta", "msg-1", 0, 0, "private-value"),
        ] {
            let first = delta(text_delta, "msg-1", 0, 0, "mock-");
            assert_eq!(credential_split_omission(&[first, second], &redactor), None);
        }
        let same_part = [
            delta(text_delta, "msg-1", 0, 0, "mock-"),
            delta(text_delta, "msg-1", 0, 0, "private-value"),
        ];
        assert_eq!(
            credential_split_omission(&same_part, &redactor),
            Some("credential_redaction")
        );

        let block_delta = |index, text| {
            frame(format!(
                "data: {{\"type\":\"content_block_delta\",\"index\":{index},\"delta\":{{\"type\":\"text_delta\",\"text\":\"{text}\"}}}}\n\n"
            ))
        };
        let different_blocks = [block_delta(0, "mock-"), block_delta(1, "private-value")];
        assert_eq!(
            credential_split_omission(&different_blocks, &redactor),
            None
        );
    }
}
