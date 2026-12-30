//! Gemini GenerateContent JSON and SSE translation into Chat.

use futures::StreamExt;
use serde::Deserialize;

use crate::chat::{gemini_header_service_tier, ChatChoice, Logprobs};
use crate::{
    BridgeError, ChatChunk, ChatChunkStream, ChatDelta, ChatMessage, ChatResponse, FinishReason,
    Role, ServiceTier, SseDecoder, SseEvent, UpstreamWire,
};

use super::tools::{tool_call_from_function_call, GeminiFunctionCall};
use super::{finish_with_tool_calls, map_gemini_finish_reason, GeminiUsageMetadata};
use crate::reasoning_state::{Publisher, RawWire, ReasoningDelta, ReasoningItem, ReasoningOrigin};

#[derive(Clone, Copy)]
pub enum ResponseSource {
    GeminiApi,
    Vertex,
}

/// `provider_key`: the id of the provider key that answered, recorded as
/// the origin of the reply's reasoning state.
pub async fn read_response(
    response: reqwest::Response,
    upstream_model: &str,
    source: ResponseSource,
    provider_key: &str,
    started: std::time::Instant,
) -> Result<ChatResponse, BridgeError> {
    let header_tier = gemini_header_service_tier(response.headers());
    let parsed = match source {
        ResponseSource::GeminiApi => {
            crate::decode_success_body(response, UpstreamWire::Vertex, started).await?
        }
        ResponseSource::Vertex => crate::upstream_json(response, started).await?,
    };
    Ok(
        gemini_response_into_chat_response(parsed, upstream_model, &gemini_origin(provider_key))
            .with_fallback_service_tier(header_tier),
    )
}

fn gemini_origin(provider_key: &str) -> ReasoningOrigin {
    ReasoningOrigin::new(Publisher::Other, provider_key)
}

pub fn stream_response(
    response: reqwest::Response,
    upstream_model: &str,
    source: ResponseSource,
    provider_key: &str,
) -> ChatChunkStream {
    let origin = gemini_origin(provider_key);
    let (chunk_context, tail_context) = match source {
        ResponseSource::GeminiApi => ("Gemini SSE data", "Gemini SSE tail"),
        ResponseSource::Vertex => ("vertex stream chunk parse", "vertex stream tail parse"),
    };
    let upstream_model = upstream_model.to_owned();
    let header_tier = gemini_header_service_tier(response.headers());
    let mut end = super::stream_end::StreamEnd::for_response(&response);
    let mut byte_stream = Box::pin(crate::upstream_sse_stream(response));
    Box::pin(async_stream::try_stream! {
        let mut decoder = SseDecoder::new().with_bare_errors();
        let mut state = GeminiStreamState {
            service_tier: header_tier,
            origin: Some(origin),
            ..Default::default()
        };
        loop {
            let item = byte_stream.next().await;
            let eof = item.is_none();
            let events = match item {
                Some(Ok(bytes)) => decoder.feed(bytes.as_ref()),
                Some(Err(err)) => {
                    // Some close-delimited HTTPS peers close TCP without TLS close_notify.
                    if end.tolerates(&err, &decoder) {
                        break;
                    }
                    Err(BridgeError::http_transport(&err))?
                }
                None => decoder.finish().map(|event| event.into_iter().collect()),
            }
            .map_err(|e| BridgeError::UpstreamDecode(e.to_string()))?;
            let context = if eof { tail_context } else { chunk_context };
            for event in events {
                // Gemini closes the stream after its last data frame.
                if let SseEvent::Data(data) = event {
                    let frame = parse_stream_payload(&data, context)?;
                    end.observe(&data);
                    // The caller may be slow to read the chunks below; an
                    // image's text is not held beside them meanwhile.
                    drop(data);
                    for chunk in gemini_chunk_into_chat_chunks(frame, &upstream_model, &mut state) {
                        yield chunk;
                    }
                }
            }
            if eof {
                break;
            }
        }
        if matches!(source, ResponseSource::GeminiApi)
            && state.choices.values().any(|choice| !choice.finished)
        {
            Err(BridgeError::StreamAborted)?;
        }
    })
}

/// Parse a Gemini `streamGenerateContent?alt=sse` payload —
/// Google reports mid-stream failures as a `{"error":{code,message,
/// status}}` frame inside the committed 200 stream.
///
/// Unlike the OpenAI chunk shape, [`GeminiGenerateContentResponse`] is
/// fully defaultable, so an error frame would *successfully* parse as
/// an empty response and be silently swallowed — the probe must run
/// before the chunk parse, not on its failure. The `contains` guard
/// keeps the extra parse off the hot path.
fn parse_stream_payload(
    data: &str,
    context: &str,
) -> Result<GeminiGenerateContentResponse, BridgeError> {
    if data.contains("\"error\"") {
        if let Some(e) = crate::capture_in_band_error(data, UpstreamWire::Vertex) {
            return Err(e);
        }
    }
    serde_json::from_str(data).map_err(|e| BridgeError::upstream_json_decode(context, &e))
}

/// What one Gemini stream remembers across its chunks.
#[derive(Default)]
struct GeminiStreamState {
    /// Per choice: the assistant role chunk has gone out, and the tool
    /// calls emitted so far — the next call's `index`.
    choices: std::collections::BTreeMap<u32, GeminiStreamChoice>,
    /// The last tier the stream reported, stamped on every chunk.
    service_tier: Option<ServiceTier>,
    /// The first `responseId` the stream reported, stamped on every chunk.
    response_id: Option<String>,
    /// The first `modelVersion` the stream reported.
    model_version: Option<String>,
    /// Who the stream's reasoning state comes from.
    origin: Option<ReasoningOrigin>,
}

#[derive(Default)]
struct GeminiStreamChoice {
    emitted_role: bool,
    finished: bool,
    tool_calls: usize,
    images: usize,
    /// Reasoning items emitted so far — the next one's index.
    reasoning_items: u32,
}

impl GeminiStreamState {
    fn choice(&mut self, index: u32) -> &mut GeminiStreamChoice {
        self.choices.entry(index).or_default()
    }
}

/// Translate one Gemini stream chunk into the gateway's
/// [`ChatChunk`] sequence. Every candidate (`n > 1` streams several per
/// frame, keyed by `index`) yields up to TWO chunks for its choice:
///
/// 1. **Role chunk** (only on the choice's first emission carrying text,
///    reasoning, a tool call, an image or a finish reason) — sets `delta.role = Role::Assistant` so downstream
///    consumers know this is an assistant turn. Mirrors OpenAI's
///    "first-chunk-is-role" wire convention.
/// 2. **Content / terminal chunk** — carries the text and reasoning deltas,
///    `logprobs`, any `functionCall` parts as complete `tool_calls` deltas
///    (Gemini streams each call whole, never split across chunks; each gets
///    the next `index` of its choice), generated images as `delta.images`
///    (numbered within their choice across the stream), and, on the final
///    upstream chunk, the
///    `finish_reason` populated from `finishReason`.
///
/// The frame's usage rides its last chunk. A frame with no candidate
/// still reports its usage, and a blocked prompt — feedback and no
/// candidate — finishes choice 0 as `content_filter`.
fn gemini_chunk_into_chat_chunks(
    mut raw: GeminiGenerateContentResponse,
    upstream_id: &str,
    state: &mut GeminiStreamState,
) -> Vec<ChatChunk> {
    // Vertex stamps `usageMetadata` on every frame but fills the counters
    // only on the last; the earlier ones carry `trafficType` alone. Such a
    // frame is not a usage report: read as one, its missing
    // `totalTokenCount` would make the whole stream's total unreported.
    if let Some(tier) = raw
        .usage_metadata
        .as_ref()
        .and_then(GeminiUsageMetadata::service_tier)
    {
        state.service_tier = Some(tier);
    }
    if state.response_id.is_none() {
        state.response_id = raw.response_id.take().filter(|id| !id.is_empty());
    }
    if state.model_version.is_none() {
        state.model_version = raw.model_version.take().filter(|m| !m.is_empty());
    }
    let blocked = raw.prompt_blocked();
    let candidates = raw.indexed_candidates();
    let mut usage = raw
        .usage_metadata
        .filter(GeminiUsageMetadata::reports_counts)
        .map(GeminiUsageMetadata::into_usage_stats);

    let chunk = |choice_index: u32, delta: ChatDelta, state: &GeminiStreamState| ChatChunk {
        provider_fields: Default::default(),
        choice_index,
        logprobs: None,
        id: state.response_id.clone().unwrap_or_default(),
        model: state
            .model_version
            .clone()
            .unwrap_or_else(|| upstream_id.to_string()),
        delta,
        finish_reason: None,
        usage: None,
        service_tier: state.service_tier.clone(),
        accounting_usage: None,
    };
    let role = || ChatDelta {
        role: Some(Role::Assistant),
        ..Default::default()
    };

    let mut chunks = Vec::with_capacity(2 * candidates.len().max(1));
    if candidates.is_empty() && (blocked || usage.is_some()) {
        let mut terminal = chunk(0, ChatDelta::default(), state);
        if blocked {
            let choice = state.choice(0);
            if !choice.emitted_role {
                choice.emitted_role = true;
                terminal.delta = role();
            }
            choice.finished = true;
            terminal.finish_reason = Some(FinishReason::ContentFilter);
        }
        terminal.usage = usage.take();
        chunks.push(terminal);
        return chunks;
    }
    for (index, c) in candidates {
        let logprobs = gemini_logprobs(c.logprobs_result);
        let GeminiMessageParts {
            text,
            reasoning,
            tool_calls,
            images,
            raw_parts,
        } = c
            .content
            .map(|content| {
                let key = state
                    .origin
                    .as_ref()
                    .and_then(|o| o.provider_key.as_deref());
                gemini_parts_into_message(content, key.unwrap_or_default())
            })
            .unwrap_or_default();
        let origin = state.origin.clone().unwrap_or_else(|| gemini_origin(""));
        // Distinguish "no finishReason field" from "finishReason: STOP".
        // The non-stream path collapses both to FinishReason::Stop (since
        // ChatResponse always carries a finish_reason); on the stream
        // path we only attach finish_reason when upstream explicitly set
        // one, otherwise downstream consumers assume "stream still going".
        //
        // Gemini ends a tool-calling turn with `STOP`, often on a later
        // chunk than the calls; a choice that called tools finishes as
        // `tool_calls`, like the non-stream response.
        let choice = state.choice(index);
        // An empty or unspecified reason is none: the candidate goes on.
        let finish_reason = c
            .finish_reason
            .as_deref()
            .filter(|reason| !reason.is_empty() && *reason != "FINISH_REASON_UNSPECIFIED")
            .map(|s| {
                if !tool_calls.is_empty() || choice.tool_calls > 0 {
                    finish_with_tool_calls(Some(s))
                } else {
                    map_gemini_finish_reason(Some(s))
                }
            });
        choice.finished |= finish_reason.is_some();
        let reasoning_blocks: Vec<ReasoningDelta> = raw_parts
            .into_iter()
            .map(|part| {
                let index = choice.reasoning_items;
                choice.reasoning_items += 1;
                ReasoningDelta {
                    index,
                    item: ReasoningItem::raw(origin.clone(), RawWire::Gemini, part),
                }
            })
            .collect();
        let emit_role = !choice.emitted_role
            && (!text.is_empty()
                || !reasoning.is_empty()
                || !tool_calls.is_empty()
                || !images.is_empty()
                || c.finish_reason.is_some());
        if emit_role {
            choice.emitted_role = true;
        }
        let tool_calls: Vec<serde_json::Value> = tool_calls
            .into_iter()
            .map(|mut call| {
                call["index"] = choice.tool_calls.into();
                choice.tool_calls += 1;
                call
            })
            .collect();
        let first_image = choice.images;
        choice.images += images.len();
        if emit_role {
            chunks.push(chunk(index, role(), state));
        }
        // Content / terminal chunk — emit when there's text, reasoning, a
        // tool call, an image, logprobs or a finishReason, so a thought-only frame
        // reaches the client as it arrives and the terminal-state chunk lands
        // even when its content is empty.
        if !text.is_empty()
            || !reasoning.is_empty()
            || !tool_calls.is_empty()
            || !images.is_empty()
            || !reasoning_blocks.is_empty()
            || logprobs.is_some()
            || finish_reason.is_some()
        {
            let mut extra = serde_json::Map::new();
            if !images.is_empty() {
                extra.insert("images".into(), openai_images(images, first_image));
            }
            let mut content = chunk(
                index,
                ChatDelta {
                    content: (!text.is_empty()).then_some(text),
                    reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                    tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
                    reasoning_blocks,
                    extra,
                    ..Default::default()
                },
                state,
            );
            content.finish_reason = finish_reason;
            content.logprobs = logprobs;
            chunks.push(content);
        }
    }
    if let Some(usage) = usage {
        match chunks.last_mut() {
            Some(last) => last.usage = Some(usage),
            None => chunks.push(ChatChunk {
                usage: Some(usage),
                ..chunk(0, ChatDelta::default(), state)
            }),
        }
    }
    chunks
}

/// Gemini's `generateContent` response shape.
#[derive(Debug, Deserialize)]
struct GeminiGenerateContentResponse {
    #[serde(default)]
    candidates: Vec<GeminiCandidate>,
    #[serde(default, rename = "usageMetadata")]
    usage_metadata: Option<GeminiUsageMetadata>,
    /// Set, with no candidates, when the prompt itself was blocked.
    #[serde(default, rename = "promptFeedback")]
    prompt_feedback: Option<GeminiPromptFeedback>,
    #[serde(default, rename = "responseId")]
    response_id: Option<String>,
    /// The model that answered; an alias such as `gemini-flash-latest`
    /// resolves to one.
    #[serde(default, rename = "modelVersion")]
    model_version: Option<String>,
}

impl GeminiGenerateContentResponse {
    fn prompt_blocked(&self) -> bool {
        self.prompt_feedback
            .as_ref()
            .is_some_and(|f| f.block_reason.is_some())
    }

    /// The candidates keyed by their `index`, in choice order.
    fn indexed_candidates(&mut self) -> Vec<(u32, GeminiCandidate)> {
        // Proto3 JSON omits a zero `index`, so where any candidate names
        // one, an unnamed candidate is choice 0.
        let indexed = self.candidates.iter().any(|c| c.index.is_some());
        let mut candidates: Vec<(u32, GeminiCandidate)> = std::mem::take(&mut self.candidates)
            .into_iter()
            .enumerate()
            .map(|(position, c)| {
                let fallback = if indexed { 0 } else { position as u32 };
                (c.index.unwrap_or(fallback), c)
            })
            .collect();
        candidates.sort_by_key(|(index, _)| *index);
        candidates
    }
}

#[derive(Debug, Deserialize)]
struct GeminiPromptFeedback {
    #[serde(default, rename = "blockReason")]
    block_reason: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct GeminiCandidate {
    #[serde(default)]
    index: Option<u32>,
    content: Option<GeminiResponseContent>,
    #[serde(default, rename = "finishReason")]
    finish_reason: Option<String>,
    #[serde(default, rename = "logprobsResult")]
    logprobs_result: Option<serde_json::Value>,
}

/// Gemini's `logprobsResult` in OpenAI's `logprobs` shape: one `content`
/// entry per chosen token, carrying that position's top candidates. Each
/// candidate is released as it is converted: with 20 alternatives per token
/// the two trees are far larger than the answer.
fn gemini_logprobs(result: Option<serde_json::Value>) -> Option<Logprobs> {
    use serde_json::{Map, Value};
    fn entry(candidate: Value) -> Map<String, Value> {
        let token = candidate
            .get("token")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let mut out = Map::new();
        out.insert("token".into(), token.into());
        // Proto3 JSON omits a zero float: a certain token has no
        // `logProbability`.
        let logprob = candidate.get("logProbability").cloned();
        out.insert("logprob".into(), logprob.unwrap_or(0.0.into()));
        out.insert("bytes".into(), token.as_bytes().into());
        out
    }
    fn take_array(value: &mut Value, key: &str) -> Option<Vec<Value>> {
        match value.get_mut(key)?.take() {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }
    let mut result = result?;
    let chosen = take_array(&mut result, "chosenCandidates")?;
    let mut top = take_array(&mut result, "topCandidates")
        .unwrap_or_default()
        .into_iter();
    let content: Vec<Value> = chosen
        .into_iter()
        .map(|candidate| {
            let mut out = entry(candidate);
            let top_logprobs: Vec<Value> = top
                .next()
                .and_then(|mut position| take_array(&mut position, "candidates"))
                .into_iter()
                .flatten()
                .map(|candidate| Value::Object(entry(candidate)))
                .collect();
            out.insert("top_logprobs".into(), top_logprobs.into());
            Value::Object(out)
        })
        .collect();
    let logprobs = Value::Object(Map::from_iter([(
        "content".to_owned(),
        Value::Array(content),
    )]));
    Logprobs::of(&logprobs).ok()
}

#[derive(Debug, Deserialize)]
struct GeminiResponseContent {
    #[serde(default)]
    parts: Vec<GeminiPartWithRaw>,
    // role is always "model" — ignored.
}

/// A response part, and the part as sent when it is reasoning state: a
/// part carrying a `thoughtSignature` that is not a function call (whose
/// signature rides in its tool-call id), or a part of a kind not modelled
/// here.
#[derive(Debug)]
struct GeminiPartWithRaw {
    part: GeminiResponsePart,
    raw: Option<serde_json::Value>,
}

impl<'de> Deserialize<'de> for GeminiPartWithRaw {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(d)?;
        let has = |key: &str| value.get(key).is_some_and(|v| !v.is_null());
        let modelled = has("text") || has("functionCall") || has("inlineData");
        let signed = has("thoughtSignature") && !has("functionCall");
        let raw = (signed || !modelled).then(|| value.clone());
        let part = serde_json::from_value(value).map_err(serde::de::Error::custom)?;
        Ok(Self { part, raw })
    }
}

/// The signature of a signed answer part — a non-thought part holding
/// nothing but (possibly) text and its `thoughtSignature`. Its text is the
/// turn's answer, which a replayed turn carries itself.
pub fn answer_signature(part: &serde_json::Value) -> Option<&str> {
    let fields = part.as_object()?;
    let signature = fields
        .get("thoughtSignature")?
        .as_str()
        .filter(|s| !s.is_empty())?;
    let only_answer = fields.iter().all(|(key, value)| match key.as_str() {
        "thoughtSignature" => true,
        "text" => value.is_string(),
        "thought" => value == &serde_json::Value::Bool(false),
        _ => false,
    });
    only_answer.then_some(signature)
}

/// A signed answer part without its text (see [`answer_signature`]); any
/// other part unchanged.
pub fn without_answer_text(part: &serde_json::Value) -> serde_json::Value {
    let mut part = part.clone();
    if answer_signature(&part).is_some() {
        if let Some(fields) = part.as_object_mut() {
            fields.shift_remove("text");
        }
    }
    part
}

#[derive(Debug, Deserialize)]
struct GeminiResponsePart {
    #[serde(default)]
    text: Option<String>,
    #[serde(default, rename = "functionCall")]
    function_call: Option<GeminiFunctionCall>,
    #[serde(default, rename = "inlineData")]
    inline_data: Option<GeminiInlineData>,
    #[serde(default, rename = "thoughtSignature")]
    thought_signature: Option<String>,
    #[serde(default)]
    thought: bool,
}

#[derive(Debug, Deserialize)]
struct GeminiInlineData {
    #[serde(default, rename = "mimeType")]
    mime_type: String,
    #[serde(default)]
    data: String,
}

#[derive(Debug, Default)]
struct GeminiMessageParts {
    text: String,
    reasoning: String,
    tool_calls: Vec<serde_json::Value>,
    images: Vec<GeminiInlineData>,
    /// The reasoning-state parts, as sent (see [`GeminiPartWithRaw`]).
    raw_parts: Vec<serde_json::Value>,
}

/// A candidate's parts → the turn's text, its reasoning (`thought: true`
/// text parts, as sent), its OpenAI-shape `tool_calls` (no `index`) and its
/// generated images (interim `thought: true` ones included), each in part
/// order. `provider_key` is the id of the key that answered.
fn gemini_parts_into_message(
    content: GeminiResponseContent,
    provider_key: &str,
) -> GeminiMessageParts {
    let mut out = GeminiMessageParts::default();
    for GeminiPartWithRaw { part, raw } in content.parts {
        out.raw_parts.extend(raw);
        if let Some(t) = part.text {
            if part.thought {
                out.reasoning.push_str(&t);
            } else {
                out.text.push_str(&t);
            }
        }
        if let Some(call) = part.function_call {
            out.tool_calls.push(tool_call_from_function_call(
                &call,
                part.thought_signature.as_deref(),
                provider_key,
            ));
        }
        if let Some(inline) = part.inline_data {
            if inline.mime_type.starts_with("image/") {
                out.images.push(inline);
            }
        }
    }
    out
}

/// Generated images as the `images` field of an OpenAI-shape message or
/// delta, numbered from `first` — their position within the response.
fn openai_images(images: Vec<GeminiInlineData>, first: usize) -> serde_json::Value {
    images
        .into_iter()
        .zip(first..)
        .map(|(image, index)| {
            serde_json::json!({
                "type": "image_url",
                "image_url": {
                    "url": format!("data:{};base64,{}", image.mime_type, image.data),
                    "detail": "auto",
                },
                "index": index,
            })
        })
        .collect()
}

/// Translate Gemini's response into the gateway's [`ChatResponse`]: the
/// first candidate is the message, every other one a further choice.
fn gemini_response_into_chat_response(
    mut raw: GeminiGenerateContentResponse,
    upstream_id: &str,
    origin: &ReasoningOrigin,
) -> ChatResponse {
    let mut choices = raw
        .indexed_candidates()
        .into_iter()
        .map(|(index, c)| gemini_candidate_into_choice(index, c, origin))
        .peekable();
    let first = choices.next_if(|c| c.index == 0).unwrap_or_else(|| {
        // A blocked prompt is answered with feedback and no candidate.
        let mut message = ChatMessage::assistant("");
        let finish_reason = if raw.prompt_blocked() {
            message.content = None;
            FinishReason::ContentFilter
        } else {
            FinishReason::Stop
        };
        ChatChoice {
            provider_fields: Default::default(),
            index: 0,
            message,
            finish_reason,
            logprobs: None,
        }
    });
    let more_choices = choices.collect();
    let service_tier = raw
        .usage_metadata
        .as_ref()
        .and_then(GeminiUsageMetadata::service_tier);
    let usage = raw
        .usage_metadata
        .map(GeminiUsageMetadata::into_usage_stats)
        .unwrap_or_default();
    ChatResponse {
        provider_fields: Default::default(),
        logprobs: first.logprobs,
        more_choices,
        id: raw.response_id.unwrap_or_default(),
        model: raw
            .model_version
            .filter(|m| !m.is_empty())
            .unwrap_or_else(|| upstream_id.to_string()),
        message: first.message,
        finish_reason: first.finish_reason,
        usage,
        service_tier,
    }
}

fn gemini_candidate_into_choice(
    index: u32,
    c: GeminiCandidate,
    origin: &ReasoningOrigin,
) -> ChatChoice {
    let logprobs = gemini_logprobs(c.logprobs_result);
    let GeminiMessageParts {
        text,
        reasoning,
        tool_calls,
        images,
        raw_parts,
    } = c
        .content
        .map(|content| {
            gemini_parts_into_message(content, origin.provider_key.as_deref().unwrap_or_default())
        })
        .unwrap_or_default();
    let mut message = ChatMessage::assistant(text);
    message.reasoning_blocks = raw_parts
        .into_iter()
        .map(|part| ReasoningItem::raw(origin.clone(), RawWire::Gemini, part))
        .collect();
    if !images.is_empty() {
        message
            .extra
            .insert("images".into(), openai_images(images, 0));
    }
    if !reasoning.is_empty() {
        message
            .extra
            .insert("reasoning_content".into(), reasoning.into());
    }
    let finish_reason = if tool_calls.is_empty() {
        map_gemini_finish_reason(c.finish_reason.as_deref())
    } else {
        if message.content.as_deref() == Some("") {
            message.content = None;
        }
        message
            .extra
            .insert("tool_calls".into(), serde_json::Value::Array(tool_calls));
        finish_with_tool_calls(c.finish_reason.as_deref())
    };
    ChatChoice {
        provider_fields: Default::default(),
        index,
        message,
        finish_reason,
        logprobs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blocked_prompt_finishes_as_content_filter() {
        let raw: GeminiGenerateContentResponse = serde_json::from_value(serde_json::json!({
            "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
            "usageMetadata": {"promptTokenCount": 8, "totalTokenCount": 8},
        }))
        .unwrap();
        let resp =
            gemini_response_into_chat_response(raw, "gemini-2.5-flash", &gemini_origin("pk"));
        assert_eq!(resp.finish_reason, FinishReason::ContentFilter);
        assert_eq!(resp.message.content, None);
        assert_eq!(resp.usage.prompt_tokens, 8);

        let raw: GeminiGenerateContentResponse = serde_json::from_value(serde_json::json!({
            "promptFeedback": {"blockReason": "SAFETY"},
            "usageMetadata": {"promptTokenCount": 8, "totalTokenCount": 8},
        }))
        .unwrap();
        let chunks =
            gemini_chunk_into_chat_chunks(raw, "gemini-2.5-flash", &mut Default::default());
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].delta.role, Some(Role::Assistant));
        assert_eq!(chunks[0].finish_reason, Some(FinishReason::ContentFilter));
        assert!(chunks[0].usage.is_some());
    }

    /// The model that answered replaces the configured alias, and Vertex's
    /// `trafficType` names the tier that served it.
    #[test]
    fn the_answering_model_and_tier_are_the_upstreams() {
        for (traffic, tier) in [
            ("ON_DEMAND_PRIORITY", Some("priority")),
            ("ON_DEMAND_FLEX", Some("flex")),
            ("ON_DEMAND", Some("standard")),
            ("PROVISIONED_THROUGHPUT", None),
        ] {
            let raw = || -> GeminiGenerateContentResponse {
                serde_json::from_value(serde_json::json!({
                    "candidates": [{"content": {"parts": [{"text": "A"}]}, "finishReason": "CONTINUATION"}],
                    "modelVersion": "gemini-3.1-flash-002",
                    "usageMetadata": {"totalTokenCount": 5, "trafficType": traffic},
                }))
                .unwrap()
            };
            let tier = tier.map(|t| ServiceTier::Native(t.into()));
            let resp = gemini_response_into_chat_response(
                raw(),
                "gemini-flash-latest",
                &gemini_origin("pk"),
            );
            assert_eq!(resp.model, "gemini-3.1-flash-002");
            assert_eq!(resp.service_tier, tier);
            assert_eq!(resp.finish_reason, FinishReason::Length);
            let chunks = gemini_chunk_into_chat_chunks(
                raw(),
                "gemini-flash-latest",
                &mut Default::default(),
            );
            assert_eq!(chunks[1].model, "gemini-3.1-flash-002");
            assert_eq!(chunks[1].service_tier, tier);
        }
    }

    fn logprobs_result(token: &str) -> serde_json::Value {
        serde_json::json!({
            "chosenCandidates": [{"token": token, "logProbability": -0.5}],
            "topCandidates": [{"candidates": [
                {"token": token, "logProbability": -0.5},
                {"token": "x", "logProbability": -2.0}
            ]}]
        })
    }

    fn logprobs_json(logprobs: &Option<Logprobs>) -> serde_json::Value {
        serde_json::to_value(logprobs).unwrap()
    }

    fn openai_logprobs(token: &str) -> serde_json::Value {
        serde_json::json!({"content": [{
            "token": token, "logprob": -0.5, "bytes": token.as_bytes(),
            "top_logprobs": [
                {"token": token, "logprob": -0.5, "bytes": token.as_bytes()},
                {"token": "x", "logprob": -2.0, "bytes": [120]}
            ]
        }]})
    }

    #[test]
    fn every_candidate_comes_back_as_a_choice_with_its_logprobs() {
        let raw: GeminiGenerateContentResponse = serde_json::from_value(serde_json::json!({
            "candidates": [
                {"index": 1, "content": {"parts": [{"text": "B"}]}, "finishReason": "MAX_TOKENS",
                 "logprobsResult": logprobs_result("B")},
                {"content": {"parts": [{"text": "A"}]}, "finishReason": "STOP",
                 "logprobsResult": logprobs_result("A")}
            ],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5},
        }))
        .unwrap();
        let resp =
            gemini_response_into_chat_response(raw, "gemini-2.5-flash", &gemini_origin("pk"));
        assert_eq!(resp.message.content.as_deref(), Some("A"));
        assert_eq!(resp.finish_reason, FinishReason::Stop);
        assert_eq!(logprobs_json(&resp.logprobs), openai_logprobs("A"));
        assert_eq!(resp.more_choices.len(), 1);
        assert_eq!(resp.more_choices[0].index, 1);
        assert_eq!(resp.more_choices[0].message.content.as_deref(), Some("B"));
        assert_eq!(resp.more_choices[0].finish_reason, FinishReason::Length);
        assert_eq!(
            logprobs_json(&resp.more_choices[0].logprobs),
            openai_logprobs("B")
        );
    }

    #[test]
    fn a_certain_token_and_a_missing_first_candidate_keep_their_place() {
        let raw: GeminiGenerateContentResponse = serde_json::from_value(serde_json::json!({
            "candidates": [{"index": 1, "content": {"parts": [{"text": "B"}]}, "finishReason": "STOP",
                            "logprobsResult": {"chosenCandidates": [{"token": "B"}]}}],
        }))
        .unwrap();
        let resp =
            gemini_response_into_chat_response(raw, "gemini-2.5-flash", &gemini_origin("pk"));
        assert_eq!(resp.message.content.as_deref(), Some(""));
        assert_eq!(resp.more_choices.len(), 1);
        assert_eq!(resp.more_choices[0].index, 1);
        // Proto3 JSON omits a zero `logProbability`.
        assert_eq!(
            logprobs_json(&resp.more_choices[0].logprobs)["content"][0]["logprob"],
            0.0
        );
    }

    /// Counts reported as `0` are a usage report, not a gap to estimate; a
    /// frame carrying only `serviceTier` still is not one.
    #[test]
    fn a_stream_frame_reporting_zero_counts_carries_them() {
        let frame = |v: serde_json::Value| serde_json::from_value(v).unwrap();
        let chunks = gemini_chunk_into_chat_chunks(
            frame(serde_json::json!({
                "candidates": [{"index": 0, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 0, "candidatesTokenCount": 0}
            })),
            "gemini-2.5-flash",
            &mut GeminiStreamState::default(),
        );
        let usage = chunks.iter().find_map(|c| c.usage.as_ref()).unwrap();
        assert_eq!(usage.reported_prompt_tokens(), Some(0));
        assert_eq!(usage.reported_completion_tokens(), Some(0));

        let tier_only = gemini_chunk_into_chat_chunks(
            frame(serde_json::json!({
                "candidates": [{"index": 0, "content": {"parts": [{"text": "A"}]}}],
                "usageMetadata": {"serviceTier": "standard"}
            })),
            "gemini-2.5-flash",
            &mut GeminiStreamState::default(),
        );
        assert!(tier_only.iter().all(|c| c.usage.is_none()));
    }

    #[test]
    fn a_stream_keys_every_candidate_by_its_choice() {
        let mut state = GeminiStreamState::default();
        let frame = |v: serde_json::Value| serde_json::from_value(v).unwrap();
        let first = gemini_chunk_into_chat_chunks(
            frame(serde_json::json!({"candidates": [
                {"index": 0, "content": {"parts": [{"text": "A"}]}, "logprobsResult": logprobs_result("A")},
                {"index": 1, "content": {"parts": [{"text": "B"}]}}
            ]})),
            "gemini-2.5-flash",
            &mut state,
        );
        let shape: Vec<(u32, Option<Role>, Option<String>)> = first
            .iter()
            .map(|c| (c.choice_index, c.delta.role, c.delta.content.clone()))
            .collect();
        assert_eq!(
            shape,
            vec![
                (0, Some(Role::Assistant), None),
                (0, None, Some("A".into())),
                (1, Some(Role::Assistant), None),
                (1, None, Some("B".into())),
            ]
        );
        assert_eq!(logprobs_json(&first[1].logprobs), openai_logprobs("A"));
        let last = gemini_chunk_into_chat_chunks(
            frame(serde_json::json!({
                "candidates": [
                    {"index": 0, "finishReason": "STOP"},
                    {"index": 1, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5}
            })),
            "gemini-2.5-flash",
            &mut state,
        );
        assert_eq!(last.len(), 2);
        assert_eq!(
            last.iter().map(|c| c.choice_index).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert!(last
            .iter()
            .all(|c| c.finish_reason == Some(FinishReason::Stop)));
        assert!(last[0].usage.is_none() && last[1].usage.is_some());
    }

    // ─── Gemini response translation ───────────────────────────────────

    #[test]
    fn signed_and_unmodelled_parts_are_kept_as_reasoning_state() {
        let parts = serde_json::json!([
            {"text": "thinking", "thought": true, "thoughtSignature": "t-sig"},
            {"text": "answer", "thoughtSignature": "a-sig"},
            {"text": "plain"},
            {"functionCall": {"name": "f", "args": {}}, "thoughtSignature": "f-sig"},
            {"executableCode": {"language": "PYTHON", "code": "1"}},
        ]);
        let raw: GeminiGenerateContentResponse = serde_json::from_value(serde_json::json!({
            "candidates": [{"content": {"role": "model", "parts": parts.clone()},
                "finishReason": "STOP"}]
        }))
        .unwrap();
        let chat = gemini_response_into_chat_response(raw, "gemini", &gemini_origin("pk"));
        let kept: Vec<_> = chat
            .message
            .reasoning_blocks
            .iter()
            .map(|item| {
                assert_eq!(item.origin, gemini_origin("pk"));
                match &item.block {
                    crate::reasoning_state::ReasoningBlock::Raw {
                        wire: RawWire::Gemini,
                        block,
                    } => block.clone(),
                    other => panic!("{other:?}"),
                }
            })
            .collect();
        assert_eq!(
            kept,
            vec![parts[0].clone(), parts[1].clone(), parts[4].clone()]
        );
        assert_eq!(chat.message.content_str(), "answerplain");

        let frame: GeminiGenerateContentResponse = serde_json::from_value(serde_json::json!({
            "candidates": [{"content": {"role": "model", "parts": [parts[1].clone()]}}]
        }))
        .unwrap();
        let mut state = GeminiStreamState::default();
        let chunks = gemini_chunk_into_chat_chunks(frame, "gemini", &mut state);
        let streamed: Vec<_> = chunks
            .iter()
            .flat_map(|c| c.delta.reasoning_blocks.iter().map(|d| d.index))
            .collect();
        assert_eq!(streamed, [0]);
    }

    #[test]
    fn gemini_response_translates_text_into_chat_response() {
        let raw: GeminiGenerateContentResponse = serde_json::from_str(
            r#"{
                "candidates": [{
                    "content": {"role": "model", "parts": [{"text": "hello"}]},
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "candidatesTokenCount": 1,
                    "totalTokenCount": 6
                }
            }"#,
        )
        .unwrap();
        let chat = gemini_response_into_chat_response(raw, "gemini-1.5-pro", &gemini_origin("pk"));
        assert_eq!(chat.message.content_str(), "hello");
        assert_eq!(chat.message.role, Role::Assistant);
        assert_eq!(chat.finish_reason, FinishReason::Stop);
        assert_eq!(chat.usage.total_tokens, 6);
    }

    /// AISIX-Cloud#1404: Gemini reports context-cache hits in
    /// `cachedContentTokenCount`, which is a SUBSET of
    /// `promptTokenCount` — the OpenAI accounting shape. It therefore
    /// maps onto `cached_prompt_tokens` and must NOT be added to the
    /// prompt or total counts, which already contain it.
    #[test]
    fn gemini_response_maps_cached_content_tokens_as_a_prompt_subset() {
        let raw: GeminiGenerateContentResponse = serde_json::from_str(
            r#"{
                "candidates": [{
                    "content": {"role": "model", "parts": [{"text": "hello"}]},
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 10,
                    "totalTokenCount": 110,
                    "cachedContentTokenCount": 80
                }
            }"#,
        )
        .unwrap();
        let chat = gemini_response_into_chat_response(raw, "gemini-1.5-pro", &gemini_origin("pk"));
        assert_eq!(chat.usage.cached_prompt_tokens, 80);
        assert_eq!(chat.usage.prompt_tokens, 100);
        assert_eq!(chat.usage.total_tokens, 110);
        // The Anthropic-shape counters stay empty: Gemini reports no
        // cache tokens outside its prompt count.
        assert_eq!(chat.usage.cache_read_tokens, 0);
        assert_eq!(chat.usage.cache_creation_tokens, 0);
    }

    /// An upstream that omits the field reports no cache hit, rather
    /// than one inferred from the prompt size.
    #[test]
    fn gemini_response_without_cached_content_reports_no_cache_hit() {
        let raw: GeminiGenerateContentResponse = serde_json::from_str(
            r#"{
                "candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1, "totalTokenCount": 6}
            }"#,
        )
        .unwrap();
        let chat = gemini_response_into_chat_response(raw, "gemini-1.5-pro", &gemini_origin("pk"));
        assert_eq!(chat.usage.cached_prompt_tokens, 0);
    }

    #[test]
    fn gemini_response_maps_max_tokens_finish_reason() {
        let raw: GeminiGenerateContentResponse = serde_json::from_str(
            r#"{"candidates": [{"content": {"parts": [{"text": "truncated"}]}, "finishReason": "MAX_TOKENS"}]}"#,
        )
        .unwrap();
        let chat = gemini_response_into_chat_response(raw, "gemini-1.5-pro", &gemini_origin("pk"));
        assert_eq!(chat.finish_reason, FinishReason::Length);
    }

    #[test]
    fn gemini_response_maps_safety_finish_reasons_to_content_filter() {
        // Audit LOW-3: IMAGE_SAFETY and LANGUAGE are content-filter
        // semantics. Mapping them to Stop would mislead tracing — a
        // customer's dashboard would show a successful "stop" when
        // Google in fact filtered the response.
        for r in &[
            "SAFETY",
            "RECITATION",
            "BLOCKLIST",
            "PROHIBITED_CONTENT",
            "SPII",
            "IMAGE_SAFETY",
            "LANGUAGE",
        ] {
            let body = format!(
                r#"{{"candidates": [{{"content": {{"parts": [{{"text": ""}}]}}, "finishReason": {r:?}}}]}}"#
            );
            let raw: GeminiGenerateContentResponse = serde_json::from_str(&body).unwrap();
            let chat =
                gemini_response_into_chat_response(raw, "gemini-1.5-pro", &gemini_origin("pk"));
            assert_eq!(
                chat.finish_reason,
                FinishReason::ContentFilter,
                "finishReason {r:?} must map to ContentFilter"
            );
        }
    }

    #[test]
    fn gemini_response_handles_missing_usage_metadata() {
        let raw: GeminiGenerateContentResponse = serde_json::from_str(
            r#"{"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}"#,
        )
        .unwrap();
        let chat = gemini_response_into_chat_response(raw, "gemini-1.5-pro", &gemini_origin("pk"));
        assert_eq!(chat.usage.total_tokens, 0);
    }

    fn gemini_usage(json: &str) -> crate::UsageStats {
        serde_json::from_str::<GeminiUsageMetadata>(json)
            .unwrap()
            .into_usage_stats()
    }

    /// A thinking model whose `candidatesTokenCount` EXCLUDES the
    /// thoughts: `totalTokenCount` is the giveaway (100 + 20 != 150).
    /// Google bills thoughts as output, and OpenAI accounting has no
    /// third bucket, so they fold into `completion_tokens` with
    /// `reasoning_tokens` naming the subset. Left unmapped they vanished
    /// from every client-facing protocol (AISIX-Cloud#1447).
    #[test]
    fn gemini_thoughts_fold_into_completion_when_reported_beside_candidates() {
        let u = gemini_usage(
            r#"{"promptTokenCount":100,"candidatesTokenCount":20,
                "thoughtsTokenCount":30,"totalTokenCount":150}"#,
        );
        assert_eq!(u.prompt_tokens, 100);
        assert_eq!(u.completion_tokens, 50);
        assert_eq!(u.reasoning_tokens, 30);
        assert_eq!(u.total_tokens, 150, "matches Gemini's own totalTokenCount");
        assert_eq!(u.openai_total_tokens(), 150);
        // The recorded event keeps Gemini's own counters.
        assert_eq!(u.upstream_total_tokens, 150);
        assert_eq!(u.reasoning_folded_into_completion, 30);
        assert_eq!(
            crate::chat::recorded_completion_tokens(
                u.prompt_tokens,
                u.completion_tokens,
                u.reasoning_tokens,
                u.reasoning_folded_into_completion,
                u.upstream_total_tokens
            ),
            20
        );
    }

    /// Without `totalTokenCount` there is nothing to say the candidates
    /// already hold the thoughts, so the client-facing fold stays as it
    /// was — and the recorded total stays unreported rather than becoming
    /// a sum computed here.
    #[test]
    fn gemini_missing_total_folds_for_clients_and_records_no_total() {
        let u = gemini_usage(
            r#"{"promptTokenCount":100,"candidatesTokenCount":20,"thoughtsTokenCount":30}"#,
        );
        assert_eq!(u.completion_tokens, 50);
        assert_eq!(u.total_tokens, 150);
        assert_eq!(u.upstream_total_tokens, 0);
        assert_eq!(u.reasoning_folded_into_completion, 30);
    }

    /// Other Gemini versions already count thoughts INSIDE
    /// `candidatesTokenCount` — here 50 covers both, and
    /// `100 + 50 == 150` says so. Adding them again would bill the
    /// thinking twice, so the total settles which reading applies.
    #[test]
    fn gemini_thoughts_are_not_double_counted_when_already_inclusive() {
        let u = gemini_usage(
            r#"{"promptTokenCount":100,"candidatesTokenCount":50,
                "thoughtsTokenCount":30,"totalTokenCount":150}"#,
        );
        assert_eq!(u.completion_tokens, 50);
        assert_eq!(u.reasoning_tokens, 30);
        assert_eq!(u.total_tokens, 150);
        assert_eq!(u.reasoning_folded_into_completion, 0);
        assert_eq!(u.upstream_total_tokens, 150);
    }

    /// Tool-result tokens are INPUT that `promptTokenCount` excludes, so
    /// they join the prompt — and they are a term in the identity that
    /// decides inclusiveness. Here `100 + 20 + 15 + 30 == 165`, so the
    /// candidates are exclusive and the thoughts fold in.
    #[test]
    fn gemini_tool_use_prompt_tokens_join_the_input() {
        let u = gemini_usage(
            r#"{"promptTokenCount":100,"candidatesTokenCount":20,"toolUsePromptTokenCount":15,
                "thoughtsTokenCount":30,"totalTokenCount":165}"#,
        );
        assert_eq!(u.prompt_tokens, 115);
        assert_eq!(u.completion_tokens, 50);
        assert_eq!(u.total_tokens, 165, "matches Gemini's own totalTokenCount");
    }

    /// The same reading with INCLUSIVE candidates: `100 + 50 + 15 == 165`
    /// leaves nothing for the thoughts, so they are already inside the
    /// 50. Judging inclusiveness without the tool-use term would read
    /// this as exclusive and bill the 30 thinking tokens twice — the
    /// reason that term is mapped at all while this bridge sends no
    /// tools.
    #[test]
    fn gemini_tool_use_tokens_do_not_break_the_inclusive_reading() {
        let u = gemini_usage(
            r#"{"promptTokenCount":100,"candidatesTokenCount":50,"toolUsePromptTokenCount":15,
                "thoughtsTokenCount":30,"totalTokenCount":165}"#,
        );
        assert_eq!(u.prompt_tokens, 115);
        assert_eq!(u.completion_tokens, 50);
        assert_eq!(u.total_tokens, 165);
    }

    /// `reasoning_tokens` is a SUBSET of `completion_tokens` in OpenAI
    /// accounting, and cp-api enforces that by REJECTING an event that
    /// violates it — the request then leaves no row in Logs and is never
    /// billed. A thinking frame that has accrued thoughts before any
    /// visible output is the shape that produces it, so pin that it
    /// stays consistent.
    #[test]
    fn gemini_thinking_frame_never_reports_more_reasoning_than_output() {
        let u = gemini_usage(
            r#"{"promptTokenCount":100,"candidatesTokenCount":0,
                "thoughtsTokenCount":50,"totalTokenCount":100}"#,
        );
        assert!(
            u.reasoning_tokens <= u.completion_tokens,
            "reasoning {} > completion {} would be dropped by cp-api",
            u.reasoning_tokens,
            u.completion_tokens
        );
        assert_eq!(u.completion_tokens, 50);
        assert_eq!(u.reasoning_tokens, 50);
    }

    /// Context-cache hits stay the OpenAI shape: a SUBSET of the prompt,
    /// never added on top of it.
    #[test]
    fn gemini_cached_content_stays_a_subset_of_the_prompt() {
        let u = gemini_usage(
            r#"{"promptTokenCount":100,"candidatesTokenCount":20,
                "cachedContentTokenCount":70,"totalTokenCount":120}"#,
        );
        assert_eq!(u.openai_prompt_tokens(), 100);
        assert_eq!(u.openai_cached_tokens(), 70);
        assert_eq!(u.anthropic_input_tokens(), 30);
        assert_eq!(u.anthropic_cache_read_input_tokens(), 70);
    }

    #[test]
    fn gemini_usage_metadata_reports_the_served_tier() {
        let tier = |t: serde_json::Value| {
            gemini_response_into_chat_response(
                function_call_response(serde_json::json!({
                    "candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]},
                                    "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 1, "serviceTier": t}
                })),
                "gemini-2.5-flash",
                &gemini_origin("pk"),
            )
            .service_tier
        };
        assert_eq!(
            tier("priority".into()),
            Some(ServiceTier::Native("priority".into()))
        );
        assert_eq!(tier("unspecified".into()), None);
        assert_eq!(tier("SERVICE_TIER_UNSPECIFIED".into()), None);
        assert_eq!(tier("".into()), None);
        assert_eq!(tier(3.into()), None);

        // Streamed: a frame carrying only the tier still sets it, and every
        // chunk after carries it.
        let mut state = GeminiStreamState {
            service_tier: Some(ServiceTier::Native("standard".into())),
            ..Default::default()
        };
        let chunks = gemini_chunk_into_chat_chunks(
            function_call_response(serde_json::json!({
                "candidates": [{"content": {"role": "model", "parts": [{"text": "hi"}]}}],
                "usageMetadata": {"serviceTier": "flex"}
            })),
            "gemini-2.5-flash",
            &mut state,
        );
        assert!(!chunks.is_empty());
        for c in &chunks {
            assert_eq!(c.service_tier, Some(ServiceTier::Native("flex".into())));
        }
    }

    fn function_call_response(json: serde_json::Value) -> GeminiGenerateContentResponse {
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn gemini_function_calls_come_back_as_tool_calls() {
        let resp = gemini_response_into_chat_response(
            function_call_response(serde_json::json!({
                "candidates": [{"content": {"role": "model", "parts": [
                    {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}},
                     "thoughtSignature": "SIG"},
                    {"functionCall": {"name": "get_weather", "args": {"city": "Rome"}}}
                ]}, "finishReason": "STOP"}]
            })),
            "gemini-2.5-flash",
            &gemini_origin("pk"),
        );
        assert_eq!(resp.finish_reason, FinishReason::ToolCalls);
        assert_eq!(resp.message.content, None);
        let calls = resp.message.extra["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        assert!(calls[0]["id"].as_str().unwrap().ends_with("__thought__SIG"));
        assert_ne!(calls[0]["id"], calls[1]["id"]);
        assert_eq!(calls[1]["function"]["arguments"], "{\"city\":\"Rome\"}");
    }

    #[test]
    fn streamed_function_calls_get_their_own_index_and_end_as_tool_calls() {
        let mut state = GeminiStreamState::default();
        let mut chunks = gemini_chunk_into_chat_chunks(
            function_call_response(serde_json::json!({"candidates": [{"content": {"parts": [
                {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}]}}]})),
            "gemini-2.5-flash",
            &mut state,
        );
        chunks.extend(gemini_chunk_into_chat_chunks(
            function_call_response(serde_json::json!({"candidates": [{"content": {"parts": [
                {"functionCall": {"name": "get_weather", "args": {"city": "Rome"}}}]}}]})),
            "gemini-2.5-flash",
            &mut state,
        ));
        chunks.extend(gemini_chunk_into_chat_chunks(
            function_call_response(serde_json::json!({"candidates": [{"content": {"parts": [
                {"text": ""}]}, "finishReason": "STOP"}]})),
            "gemini-2.5-flash",
            &mut state,
        ));
        assert_eq!(chunks[0].delta.role, Some(Role::Assistant));
        let indices: Vec<_> = chunks
            .iter()
            .flat_map(|c| c.delta.tool_calls.iter().flatten())
            .map(|tc| tc["index"].clone())
            .collect();
        assert_eq!(indices, [serde_json::json!(0), serde_json::json!(1)]);
        assert_eq!(
            chunks.last().unwrap().finish_reason,
            Some(FinishReason::ToolCalls)
        );
    }

    #[test]
    fn a_tool_calling_turn_cut_short_keeps_its_reason() {
        let finish = |reason: &str| {
            gemini_response_into_chat_response(
                function_call_response(serde_json::json!({
                    "candidates": [{"content": {"parts": [
                        {"functionCall": {"name": "f", "args": {}}}]}, "finishReason": reason}]
                })),
                "gemini-2.5-flash",
                &gemini_origin("pk"),
            )
            .finish_reason
        };
        assert_eq!(finish("STOP"), FinishReason::ToolCalls);
        assert_eq!(finish("MAX_TOKENS"), FinishReason::Length);
        assert_eq!(finish("SAFETY"), FinishReason::ContentFilter);
        assert_eq!(finish("MALFORMED_FUNCTION_CALL"), FinishReason::Stop);
    }
}
