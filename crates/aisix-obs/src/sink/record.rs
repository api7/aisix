//! The canonical event a sink delivers, plus the batch wrapper.
//!
//! A [`SinkRecord`] wraps the existing per-request [`UsageEvent`] (the
//! canonical metadata, already mirrored to cp-api) and adds optional,
//! opt-in [`SinkContent`]. Reusing `UsageEvent` keeps the metadata schema
//! single-sourced; content lives in a separate field so the default
//! metadata-only path can never carry a prompt.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Serialize;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use super::truncate::{truncate_content, truncate_sse, truncate_without_media};
use crate::usage::UsageEvent;

/// Current canonical event schema version, emitted on every [`SinkRecord`]
/// so downstream consumers can evolve safely.
pub const SCHEMA_VERSION: &str = "1.0";

/// Captured request/response content.
///
/// Populated ONLY when an exporter opts into full-content capture
/// (`content_mode = full`); absent by default so the metadata path cannot
/// leak prompts. Size caps / truncation are applied before this is built.
#[derive(Debug, Clone, Serialize)]
pub struct SinkContent {
    /// The request prompt — serialized chat messages (JSON) or raw text.
    pub prompt: String,
    /// The assembled response text (full, post-stream).
    pub response: String,
    /// True when either field was truncated to a configured size cap.
    pub truncated: bool,
    /// Which of the two was cut, for an encoder that reports each side on
    /// its own terms. `truncated` is their OR.
    #[serde(skip)]
    pub prompt_truncated: bool,
    #[serde(skip)]
    pub response_truncated: bool,
    /// The exporter's per-field cap the content was captured under. An
    /// encoder that re-shapes the content holds the result to the same
    /// bound. `None` when no cap is known.
    #[serde(skip)]
    pub max_bytes: Option<usize>,
    /// The response as structured parts, for the encoders that report them
    /// through [`SinkContent::encode`]. `None` when it was not captured that
    /// way. Shared by every exporter's record of the event.
    #[serde(skip)]
    pub output: Option<Arc<crate::output::OutputCapture>>,
}

impl SinkContent {
    /// The memory the captured text takes.
    fn held_bytes(&self) -> usize {
        self.prompt.capacity()
            + self.response.capacity()
            + self.output.as_ref().map_or(0, |output| output.text_bytes())
    }

    /// Build captured content, truncating `prompt` and `response` to at most
    /// `max_bytes` each. Oversized valid JSON is reduced structurally so it
    /// stays valid JSON; other text is cut on a UTF-8 char boundary (see
    /// [`super::truncate::truncate_content`]). `truncated` is set when
    /// either field was cut.
    pub fn capture(prompt: &str, response: &str, max_bytes: usize) -> Self {
        Self::capture_with_format(prompt, response, max_bytes, ResponseFormat::Text)
    }

    fn capture_with_format(
        prompt: &str,
        response: &str,
        max_bytes: usize,
        format: ResponseFormat,
    ) -> Self {
        let (prompt, p_cut) = truncate_content(prompt, max_bytes);
        let (response, r_cut) = format.truncate(response, max_bytes);
        Self {
            prompt: prompt.into_owned(),
            response: response.into_owned(),
            truncated: p_cut || r_cut,
            prompt_truncated: p_cut,
            response_truncated: r_cut,
            max_bytes: Some(max_bytes),
            output: None,
        }
    }
}

/// How one record's captured content is reported — the decision every
/// content-carrying encoder (OTLP, Datadog, SLS) shares, so the three agree
/// on which side is structured and which falls back to flat text.
///
/// A message-shaped side whose capture is complete becomes the GenAI
/// conventions' structured content, each value held to the exporter's
/// per-field cap; the two sides are judged independently. Everything else —
/// a non-message payload, content the cap cut, content that does not
/// convert — is left in `raw_prompt` / `raw_response`. An MCP call's whole
/// arguments and successful result are named on their own.
#[derive(Debug, Default)]
pub(crate) struct ContentEncoding<'a> {
    /// Only the sides that were accepted are set.
    pub structured: crate::genai::StructuredContent,
    pub tool_call_arguments: Option<&'a str>,
    pub tool_call_result: Option<&'a str>,
    pub raw_prompt: Option<&'a str>,
    pub raw_response: Option<&'a str>,
    /// Something the caller sent or received is missing from the fields above.
    pub truncated: bool,
}

impl ContentEncoding<'_> {
    /// The flat prompt text for a sink without the MCP-specific fields:
    /// whatever was not structured, written even when empty, as these
    /// sinks always have.
    pub fn flat_prompt(&self) -> Option<&str> {
        self.raw_prompt.or(self.tool_call_arguments).or(self
            .structured
            .input_messages
            .is_none()
            .then_some(""))
    }

    /// The flat response counterpart of [`Self::flat_prompt`].
    pub fn flat_response(&self) -> Option<&str> {
        self.raw_response.or(self.tool_call_result).or(self
            .structured
            .output_messages
            .is_none()
            .then_some(""))
    }
}

pub(crate) fn is_mcp(event: &UsageEvent) -> bool {
    speaks(event, "mcp")
}

/// Whether the event is a call over `protocol`. A model call the gateway made
/// on such a request's behalf only shares the request's inbound protocol.
pub(crate) fn speaks(event: &UsageEvent, protocol: &str) -> bool {
    event.internal_call_purpose.is_none()
        && (event.operation == protocol || event.inbound_protocol == protocol)
}

impl SinkContent {
    pub(crate) fn encode(&self, event: &UsageEvent) -> ContentEncoding<'_> {
        let fits = |value: &str| self.max_bytes.is_none_or(|cap| value.len() <= cap);
        // Each side is judged on its own: a long answer cut by the cap does
        // not make a complete prompt any less complete.
        let prompt_whole = !self.prompt.is_empty() && !self.prompt_truncated;
        let response_whole = !self.response.is_empty() && !self.response_truncated;
        // The structured parts stand on their own completeness, not the flat
        // text's: they hold reasoning and tool calls the text never carried.
        let output = self.output.as_deref().filter(|o| !o.truncated);
        let mut enc = ContentEncoding {
            raw_prompt: (!self.prompt.is_empty()).then_some(self.prompt.as_str()),
            raw_response: (!self.response.is_empty()).then_some(self.response.as_str()),
            truncated: self.truncated,
            ..Default::default()
        };
        if is_mcp(event) {
            // Arguments and result are captured as JSON already; the result
            // is reported only for a call that succeeded.
            if prompt_whole {
                enc.tool_call_arguments = enc.raw_prompt.take();
            }
            if response_whole && (200..300).contains(&event.status_code) {
                enc.tool_call_result = enc.raw_response.take();
            }
        } else if let Some(wire) = crate::genai::PromptWire::for_operation(&event.operation) {
            let include_output = event.status_code < 400 && event.error_class.is_empty();
            let structured = crate::genai::structured_content(
                wire,
                if prompt_whole { &self.prompt } else { "" },
                if response_whole && include_output {
                    &self.response
                } else {
                    ""
                },
                output.filter(|_| include_output),
                &event.finish_reason,
            );
            let input_fits = structured.input_messages.as_deref().is_some_and(fits)
                && structured.system_instructions.as_deref().is_none_or(fits)
                && structured.tool_definitions.as_deref().is_none_or(fits);
            if input_fits {
                enc.structured.input_messages = structured.input_messages;
                enc.structured.system_instructions = structured.system_instructions;
                enc.structured.tool_definitions = structured.tool_definitions;
                enc.raw_prompt = None;
            }
            if let Some(output) = structured.output_messages.filter(|v| fits(v)) {
                enc.structured.output_messages = Some(output);
                enc.raw_response = None;
            }
            // The flat text has no tool calls and no reasoning, and neither do
            // messages made from it because the output was cut.
            if let (true, Some(output)) = (include_output, &self.output) {
                let left_out =
                    enc.structured.output_messages.is_none() && output.is_more_than_text();
                enc.truncated |= output.truncated || left_out;
            }
        }
        enc
    }
}

/// Raw captured request/response content, handed from a request handler to the
/// exporter fan-out. The handler captures up to the largest `content_max_bytes`
/// among the env's content-capturing exporters (bounding the hot-path buffer);
/// each exporter then re-truncates to its own cap at delivery. `truncated`
/// records whether the *source* already exceeded the handler's capture cap, so
/// a per-exporter [`SinkContent`] reflects truncation from either stage.
///
/// This type exists ONLY on the exporter path — it never touches the
/// `UsageEvent` that feeds CP telemetry, so prompt/response content cannot
/// reach the control plane.
#[derive(Debug, Clone)]
pub struct CapturedContent {
    /// Shared, because a request holds it for a possible failure row and for
    /// its result alike.
    pub prompt: Arc<str>,
    pub response: String,
    pub truncated: bool,
    /// Which side the capture cap cut; `truncated` is their OR.
    pub prompt_truncated: bool,
    pub response_truncated: bool,
    pub(crate) response_format: ResponseFormat,
    /// The response as structured parts ([`crate::output`]), when the
    /// surface captures it that way.
    pub output: Option<Arc<crate::output::OutputCapture>>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ResponseFormat {
    Text,
    Sse,
}

impl ResponseFormat {
    fn truncate(self, response: &str, max_bytes: usize) -> (Cow<'_, str>, bool) {
        match self {
            Self::Text => truncate_content(response, max_bytes),
            Self::Sse => truncate_sse(response, max_bytes),
        }
    }
}

impl CapturedContent {
    /// Attach the response's structured parts.
    pub fn with_output(mut self, output: Option<crate::output::OutputCapture>) -> Self {
        self.output = output.map(Arc::new);
        self
    }

    /// Set the response of a failure row, under the same cap and cut rule as
    /// [`Self::new`].
    pub fn with_response(self, response: &str, max_bytes: usize) -> Self {
        self.with_response_format(response, max_bytes, ResponseFormat::Text)
    }

    /// Set a failure transcript made of complete SSE frames.
    pub fn with_sse_response(self, response: &str, max_bytes: usize) -> Self {
        self.with_response_format(response, max_bytes, ResponseFormat::Sse)
    }

    fn with_response_format(
        mut self,
        response: &str,
        max_bytes: usize,
        format: ResponseFormat,
    ) -> Self {
        let (response, cut) = format.truncate(response, max_bytes);
        self.response = response.into_owned();
        self.response_truncated = cut;
        self.truncated = self.prompt_truncated || cut;
        self.response_format = format;
        self
    }

    pub(crate) fn for_exporter(&self, max_bytes: usize) -> SinkContent {
        let mut content = SinkContent::capture_with_format(
            &self.prompt,
            &self.response,
            max_bytes,
            self.response_format,
        );
        content.truncated |= self.truncated;
        content.prompt_truncated |= self.prompt_truncated;
        content.response_truncated |= self.response_truncated;
        content.output = self.output.clone();
        content
    }

    /// Append a text frame to a bounded response transcript.
    pub fn append_response_frame(&mut self, frame: &str, max_bytes: usize) {
        if self.response_truncated {
            return;
        }
        if !self.response.is_empty() && self.response.len() < max_bytes {
            self.response.push('\n');
        }
        let end = frame.floor_char_boundary(max_bytes.saturating_sub(self.response.len()));
        self.response.push_str(&frame[..end]);
        self.response_truncated = end < frame.len();
        self.truncated |= self.response_truncated;
    }

    /// Capture `prompt` and `response`, truncating each to `max_bytes`
    /// (structure-preserving for JSON, UTF-8-boundary cut otherwise) to
    /// bound the held buffer at the largest cap any content-capturing
    /// exporter requested. `truncated` is set if either was cut here; a
    /// per-exporter `SinkContent` ORs in its own (smaller) cap.
    ///
    /// The prompt's base64 media is omitted first, so no structured or flat
    /// field can carry it and a large attachment alone never pushes a prompt
    /// over the cap. A prompt that is not JSON has no fields to recognise and is
    /// only truncated.
    pub fn new(prompt: &str, response: &str, max_bytes: usize) -> Self {
        let (prompt, p_cut) = truncate_without_media(prompt, max_bytes);
        let (response, r_cut) = truncate_content(response, max_bytes);
        Self {
            prompt: prompt.into(),
            response: response.into_owned(),
            truncated: p_cut || r_cut,
            prompt_truncated: p_cut,
            response_truncated: r_cut,
            response_format: ResponseFormat::Text,
            output: None,
        }
    }
}

/// One canonical observability event handed to sinks.
///
/// Sink body-encoders read fields off `usage` (and optionally `content`) to
/// build their wire payload.
#[derive(Debug, Clone, Serialize)]
pub struct SinkRecord {
    /// Canonical schema version. See [`SCHEMA_VERSION`].
    pub schema_version: &'static str,
    /// The per-request metadata (flattened into the record on the wire).
    /// Shared by every exporter's record of the event.
    #[serde(flatten, serialize_with = "serialize_shared")]
    pub usage: Arc<UsageEvent>,
    /// Opt-in captured content; omitted entirely under `metadata_only`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<SinkContent>,
    /// Why the captured content was left out of this record.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_omitted: Option<&'static str>,
    #[serde(skip)]
    pub(crate) content_queue_permit: Option<Arc<OwnedSemaphorePermit>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sse_summary: Option<crate::sse_diagnostics::SsePairSummary>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_shared_capture"
    )]
    pub sse_capture: Option<Arc<crate::sse_diagnostics::SseCapture>>,
    #[serde(skip)]
    pub(crate) sse_binding: Option<crate::sse_diagnostics::SseBinding>,
    #[serde(skip)]
    pub(crate) sse_tail_fallback: Option<Arc<crate::sse_diagnostics::SseCapture>>,
    #[serde(skip)]
    pub(crate) sse_queue_permit: Option<Arc<OwnedSemaphorePermit>>,
    /// The event's span snapshot (AISIX-Cloud#1279): ids + boundaries
    /// frozen at emission time, so the encoder — which runs inside the
    /// delivery retry loop — reproduces byte-identical ids on every retry.
    /// `serde(skip)`: this is OTLP structure, not record data; the
    /// Datadog/SLS/object-store wire shapes are unchanged. (The public
    /// `UsageEvent::trace_id` correlation key rides the flattened usage
    /// fields instead.)
    #[serde(skip)]
    pub trace: Option<crate::trace::TraceEmission>,
    /// Export-only facts the OTLP encoder reports beside the usage fields
    /// (request parameters, the dispatched upstream, the inbound HTTP
    /// request). `serde(skip)` for the same reason as `trace`: none of it
    /// is part of the usage-event wire.
    #[serde(skip)]
    pub facts: Option<std::sync::Arc<crate::genai::SpanFacts>>,
    /// The request headers THIS exporter lists, out of the request's
    /// captured set (`UsageEvent::request_headers`). Never on the control
    /// plane's wire, which carries the usage event alone.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub request_headers: BTreeMap<String, String>,
    /// The upstream response headers THIS exporter lists, off this
    /// attempt's upstream response (`UsageEvent::upstream_response_headers`).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub upstream_response_headers: BTreeMap<String, String>,
}

impl SinkRecord {
    /// Hold room in `quota`, of `limit` bytes, for the captured content for as
    /// long as the record lives, or leave the content out when there is none.
    /// Content larger than the whole quota is admitted alone. `false` when the
    /// content was left out.
    pub(super) fn reserve_content(
        self: &mut Arc<Self>,
        quota: &Arc<Semaphore>,
        limit: usize,
    ) -> bool {
        let Some(content) = &self.content else {
            return true;
        };
        let permits = content.held_bytes().min(limit) as u32;
        let permit = Arc::clone(quota).try_acquire_many_owned(permits);
        let record = Arc::make_mut(self);
        match permit {
            Ok(permit) => {
                record.content_queue_permit = Some(Arc::new(permit));
                true
            }
            Err(_) => {
                record.content = None;
                record.content_omitted = Some("queue_capacity");
                false
            }
        }
    }

    /// About how large this record is once encoded: the event itself, and the
    /// captured content escaped into JSON inside a JSON value.
    pub(crate) fn encoded_bytes(&self) -> usize {
        fn escaped(text: &str) -> usize {
            // A count that fits a byte is added up for many bytes at once.
            let in_run = |run: &[u8]| {
                run.iter()
                    .map(|b| u8::from(matches!(b, b'"' | b'\\' | 0..0x20)))
                    .sum::<u8>()
            };
            let escapes = text.as_bytes().chunks(255).map(in_run);
            text.len() + 3 * escapes.map(usize::from).sum::<usize>()
        }
        let content = self.content.as_ref().map_or(0, |content| {
            let output = content
                .output
                .as_ref()
                .map_or(0, |output| output.text_bytes() * 3 / 2);
            // The structured output carries the same text as the flat one.
            escaped(&content.prompt) + escaped(&content.response).max(output)
        });
        8 * 1024 + 2 * self.sse_wire_bytes() + content
    }

    pub(crate) fn sse_wire_bytes(&self) -> usize {
        self.sse_capture
            .as_ref()
            .map_or(0, |capture| capture.wire_bytes)
            .max(
                self.sse_tail_fallback
                    .as_ref()
                    .map_or(0, |tail| tail.wire_bytes),
            )
    }

    pub(crate) fn sse_for_delivery(&self) -> Option<Self> {
        let reason = self.sse_binding.as_ref()?.omission()?;
        let capture = self.sse_capture.as_ref()?;
        let fallback = self
            .sse_tail_fallback
            .as_ref()
            .filter(|_| reason == "expired");
        let capture = fallback
            .cloned()
            .unwrap_or_else(|| Arc::new(capture.omitted(reason)));
        Some(Self {
            sse_capture: Some(capture),
            sse_binding: None,
            sse_tail_fallback: None,
            sse_queue_permit: None,
            ..self.clone()
        })
    }

    /// Build a metadata-only record (no content captured).
    pub fn metadata_only(usage: impl Into<Arc<UsageEvent>>) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            usage: usage.into(),
            content: None,
            content_omitted: None,
            content_queue_permit: None,
            sse_summary: None,
            sse_capture: None,
            sse_binding: None,
            sse_tail_fallback: None,
            sse_queue_permit: None,
            trace: None,
            facts: None,
            request_headers: BTreeMap::new(),
            upstream_response_headers: BTreeMap::new(),
        }
    }

    /// Keep the captured headers `request` / `response` name — one
    /// exporter's own lists.
    pub fn with_exporter_headers(mut self, request: &[String], response: &[String]) -> Self {
        let pick = |captured: &BTreeMap<String, String>, names: &[String]| {
            captured
                .iter()
                .filter(|(name, _)| names.contains(name))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        };
        self.request_headers = pick(&self.usage.request_headers, request);
        self.upstream_response_headers = pick(&self.usage.upstream_response_headers, response);
        self
    }

    /// Attach captured content (`content_mode = full`).
    pub fn with_content(mut self, content: SinkContent) -> Self {
        self.content = Some(content);
        self
    }

    /// Attach the event's export-only span facts.
    pub fn with_facts(mut self, facts: Option<std::sync::Arc<crate::genai::SpanFacts>>) -> Self {
        self.facts = facts;
        self
    }

    /// Attach the request's span snapshot (AISIX-Cloud#1279).
    pub fn with_trace(mut self, trace: Option<crate::trace::TraceEmission>) -> Self {
        self.trace = trace;
        self
    }
}

fn serialize_shared<S: serde::Serializer>(
    usage: &Arc<UsageEvent>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    usage.as_ref().serialize(serializer)
}

fn serialize_shared_capture<S: serde::Serializer>(
    capture: &Option<Arc<crate::sse_diagnostics::SseCapture>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    capture.as_deref().serialize(serializer)
}

/// A batch of records the pipeline hands to a sink in one delivery.
///
/// Records are `Arc`-shared so the same record can fan out to several sinks
/// without copying the payload.
#[derive(Debug, Clone, Default)]
pub struct EventBatch {
    pub records: Vec<Arc<SinkRecord>>,
}

impl EventBatch {
    pub fn new(records: Vec<Arc<SinkRecord>>) -> Self {
        Self { records }
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_only_record_omits_content() {
        let rec = SinkRecord::metadata_only(UsageEvent {
            request_id: "req-1".into(),
            ..UsageEvent::default()
        });
        let json = serde_json::to_value(&rec).unwrap();
        assert_eq!(json["schema_version"], "1.0");
        // content key is absent, and metadata is flattened (no `usage` nesting)
        assert!(json.get("content").is_none());
        assert_eq!(json["request_id"], "req-1");
        assert_eq!(json["is_final_attempt"], false);
    }

    /// The public correlation key (AISIX-Cloud#1279): `trace_id` rides the
    /// flattened usage fields on every sink wire when set — the exact key
    /// the CP column and `{trace_id}` link template consume — and is
    /// absent (→ SQL NULL) when the emitting path predates the bundle.
    #[test]
    fn trace_id_rides_the_flattened_wire_when_set_and_is_absent_when_empty() {
        let rec = SinkRecord::metadata_only(UsageEvent {
            trace_id: "4bf92f3577b34da6a3ce929d0e0e4736".into(),
            ..UsageEvent::default()
        });
        let json = serde_json::to_value(&rec).unwrap();
        assert_eq!(json["trace_id"], "4bf92f3577b34da6a3ce929d0e0e4736");

        let bare = serde_json::to_value(SinkRecord::metadata_only(UsageEvent::default())).unwrap();
        assert!(bare.get("trace_id").is_none());
    }

    /// AISIX-Cloud#1330: the enforced-hit audit array must reach the
    /// SOC/SIEM exporters too, not just the control plane. `SinkRecord`
    /// flattens `UsageEvent`, so this is a guard against a future
    /// `#[serde(skip)]` — the attribute that already keeps `trace`
    /// off the wire — being applied to it by mistake.
    #[test]
    fn enforced_hits_ride_the_flattened_exporter_wire() {
        let rec = SinkRecord::metadata_only(UsageEvent {
            guardrail_enforced_hits: vec![
                aisix_core::GuardrailEnforcedHit {
                    guardrail_name: "eda-mask".into(),
                    hook: "output".into(),
                    action: "masked".into(),
                    counts: [("eda_version".to_owned(), 2u32)].into_iter().collect(),
                    duration_us: 41,
                    ..Default::default()
                },
                // AISIX-Cloud#1365: the fail-closed refusal is a distinct
                // action carrying a bounded cause, and the SOC exporters must
                // see the distinction the /logs badge sees — an auditor
                // reading the NDJSON drop has no control plane to ask.
                aisix_core::GuardrailEnforcedHit {
                    guardrail_name: "lakera-prod".into(),
                    hook: "input".into(),
                    action: "blocked_unavailable".into(),
                    error_type: "lakera_timeout".into(),
                    ..Default::default()
                },
            ],
            ..UsageEvent::default()
        });
        let json = serde_json::to_value(&rec).unwrap();
        let hits = json["guardrail_enforced_hits"]
            .as_array()
            .expect("flattened onto the record, not nested under `usage`");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0]["guardrail_name"], "eda-mask");
        assert_eq!(hits[0]["action"], "masked");
        assert_eq!(hits[0]["counts"]["eda_version"], 2);
        assert!(hits[0].get("error_type").is_none());
        assert_eq!(hits[1]["action"], "blocked_unavailable");
        assert_eq!(hits[1]["error_type"], "lakera_timeout");

        let bare = serde_json::to_value(SinkRecord::metadata_only(UsageEvent::default())).unwrap();
        assert!(bare.get("guardrail_enforced_hits").is_none());
    }

    /// AISIX-Cloud#1467: the similarity summaries ride the same flattened
    /// wire. An operator tuning a threshold reads them wherever their logs
    /// land — a self-hosted SIEM has no control plane to ask.
    #[test]
    fn guardrail_scores_ride_the_flattened_exporter_wire() {
        let rec = SinkRecord::metadata_only(UsageEvent {
            guardrail_scores: vec![aisix_core::GuardrailScore {
                guardrail_name: "topic-guard".into(),
                hook: "input".into(),
                direction: "deny".into(),
                score: 0.62,
                threshold: 0.75,
                matched: false,
                top_example_index: 1,
                embedding_model: "text-embedding-3-small".into(),
            }],
            ..UsageEvent::default()
        });
        let json = serde_json::to_value(&rec).unwrap();
        let scores = json["guardrail_scores"]
            .as_array()
            .expect("flattened onto the record, not nested under `usage`");
        assert_eq!(scores.len(), 1);
        assert_eq!(scores[0]["guardrail_name"], "topic-guard");
        assert_eq!(scores[0]["direction"], "deny");
        assert_eq!(scores[0]["matched"], false);
        assert_eq!(scores[0]["top_example_index"], 1);
        assert_eq!(scores[0]["embedding_model"], "text-embedding-3-small");

        let bare = serde_json::to_value(SinkRecord::metadata_only(UsageEvent::default())).unwrap();
        assert!(bare.get("guardrail_scores").is_none());
    }

    /// A child event's purpose and a semantic request's route target ride
    /// the flattened exporter wire beside the scalar fields.
    #[test]
    fn internal_call_fields_ride_the_flattened_exporter_wire() {
        let rec = SinkRecord::metadata_only(UsageEvent {
            internal_call_purpose: Some(crate::usage::InternalCallPurpose::SemanticCacheEmbedding),
            route_target_model_id: "target-model-id".into(),
            ..UsageEvent::default()
        });
        let json = serde_json::to_value(&rec).unwrap();
        assert_eq!(json["internal_call_purpose"], "semantic_cache_embedding");
        assert_eq!(json["route_target_model_id"], "target-model-id");

        let bare = serde_json::to_value(SinkRecord::metadata_only(UsageEvent::default())).unwrap();
        assert!(bare.get("internal_call_purpose").is_none());
        assert!(bare.get("route_target_model_id").is_none());
    }

    #[test]
    fn full_content_record_carries_prompt_and_response() {
        let rec = SinkRecord::metadata_only(UsageEvent::default()).with_content(SinkContent {
            prompt: "hi".into(),
            response: "hello".into(),
            truncated: false,
            prompt_truncated: false,
            response_truncated: false,
            max_bytes: None,
            output: None,
        });
        let json = serde_json::to_value(&rec).unwrap();
        assert_eq!(json["content"]["prompt"], "hi");
        assert_eq!(json["content"]["response"], "hello");
    }

    #[test]
    fn capture_keeps_short_content_untruncated() {
        let c = SinkContent::capture("hello", "world", 128);
        assert_eq!(c.prompt, "hello");
        assert_eq!(c.response, "world");
        assert!(!c.truncated);
    }

    #[test]
    fn capture_truncates_and_flags_oversize_content() {
        let big = "a".repeat(1000);
        let c = SinkContent::capture(&big, "ok", 100);
        assert_eq!(c.prompt.len(), 100);
        assert_eq!(c.response, "ok");
        assert!(c.truncated, "oversize prompt must set the truncated flag");
    }

    #[test]
    fn captured_content_new_bounds_each_field() {
        let cc = CapturedContent::new("hello", "world", 128);
        assert_eq!(&*cc.prompt, "hello");
        assert_eq!(cc.response, "world");
        assert!(!cc.truncated);

        let cc = CapturedContent::new(&"x".repeat(50), "ok", 10);
        assert_eq!(cc.prompt.len(), 10);
        assert!(cc.truncated);
    }

    #[test]
    fn capture_truncates_on_a_utf8_char_boundary() {
        // "你好" is 6 bytes (3 each); a 4-byte cap must back up to the 3-byte
        // boundary rather than split the second char, keeping valid UTF-8.
        let c = SinkContent::capture("你好", "", 4);
        assert_eq!(c.prompt, "你");
        assert!(c.truncated);
        // The result is shorter than the cap because it backed up to a boundary.
        assert_eq!(c.prompt.len(), 3);
    }

    #[test]
    fn batch_len_tracks_records() {
        let batch = EventBatch::new(vec![Arc::new(SinkRecord::metadata_only(
            UsageEvent::default(),
        ))]);
        assert_eq!(batch.len(), 1);
        assert!(!batch.is_empty());
        assert!(EventBatch::default().is_empty());
    }
}
