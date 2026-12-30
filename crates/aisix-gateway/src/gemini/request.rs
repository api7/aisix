//! Chat request translation into the Gemini GenerateContent API.

use serde::Serialize;

use crate::content_part::{
    display_uri, parse_part, translate_user_parts, ContentPart, Media, MediaKind, MediaSource,
};
use crate::media_fetch::FetchedMedia;
use crate::reasoning_state::{RawWire, ReasoningBlock};
use crate::structured_output::json_schema_from_response_format;
use crate::{instructions, BridgeError, ChatFormat, ChatMessage, Role};

use super::tools::{
    function_call_parts, function_response_part, gemini_tool_config, gemini_tools,
    restrict_allowed_function_calls, CalledFunctions,
};

/// Translate into a Gemini request body before applying transport-specific overrides.
/// `provider_key` is the id of the key the request goes out through.
pub fn build_request(
    req: &ChatFormat,
    fetched: &FetchedMedia,
    provider_key: &str,
) -> Result<serde_json::Value, BridgeError> {
    let body = build_gemini_request_with(req, fetched, provider_key)?;
    serde_json::to_value(body)
        .map_err(|e| BridgeError::Config(format!("serialize Gemini request body: {e}")))
}

/// The only `responseMimeType` this bridge sets: Gemini's structured
/// output is gated on it, and both schema fields are inert without it.
const GEMINI_JSON_MIME_TYPE: &str = "application/json";

/// Gemini's `generateContent` request body per
/// <https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/gemini>.
///
/// Note `system_instruction` is OPTIONAL and only emitted when
/// the caller's ChatFormat has system-role turns; sending an empty
/// one would 400 upstream. Same goes for `generation_config`, `tools`
/// and `tool_config`.
#[derive(Debug, Serialize)]
struct GeminiGenerateContentRequest {
    contents: Vec<GeminiContent>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "systemInstruction")]
    system_instruction: Option<GeminiContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "toolConfig")]
    tool_config: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "generationConfig")]
    generation_config: Option<GeminiGenerationConfig>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "safetySettings")]
    safety_settings: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "cachedContent")]
    cached_content: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct GeminiContent {
    /// Gemini accepts `"user"` and `"model"` (no `"assistant"`).
    /// System messages are NOT in `contents` — they go in the
    /// top-level `systemInstruction` field.
    role: &'static str,
    parts: Vec<GeminiPart>,
}

/// One `parts[]` entry: a text part, or a raw part — a media part from
/// [`gemini_media_part`], or one built by [`super::tools`]
/// (`functionCall` / `functionResponse`, with its `thoughtSignature`).
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum GeminiPart {
    Text { text: String },
    Raw(serde_json::Value),
}

impl GeminiPart {
    fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }
}

/// Gemini's `GenerationConfig`, per
/// <https://cloud.google.com/vertex-ai/generative-ai/docs/reference/rest/v1/GenerationConfig>.
/// The caller's values go in as sent so the upstream can validate them.
#[derive(Debug, Serialize, Default, PartialEq)]
struct GeminiGenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "topP")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "topK")]
    top_k: Option<u64>,
    /// `max_completion_tokens`, else `max_tokens`.
    #[serde(skip_serializing_if = "Option::is_none", rename = "maxOutputTokens")]
    max_output_tokens: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "stopSequences")]
    stop_sequences: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "presencePenalty")]
    presence_penalty: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "frequencyPenalty")]
    frequency_penalty: Option<serde_json::Value>,
    /// OpenAI `n`.
    #[serde(skip_serializing_if = "Option::is_none", rename = "candidateCount")]
    candidate_count: Option<serde_json::Value>,
    /// OpenAI `logprobs`.
    #[serde(skip_serializing_if = "Option::is_none", rename = "responseLogprobs")]
    response_logprobs: Option<serde_json::Value>,
    /// OpenAI `top_logprobs`.
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none", rename = "thinkingConfig")]
    thinking_config: Option<serde_json::Value>,
    /// OpenAI `modalities`, which Gemini spells upper-case.
    #[serde(skip_serializing_if = "Option::is_none", rename = "responseModalities")]
    response_modalities: Option<serde_json::Value>,
    /// Gemini's constrained-decoding switch. `"application/json"` is the
    /// only value this bridge sets; without it neither schema field has
    /// any effect.
    #[serde(skip_serializing_if = "Option::is_none", rename = "responseMimeType")]
    response_mime_type: Option<&'static str>,
    /// A standard JSON Schema, sent as the caller wrote it.
    #[serde(skip_serializing_if = "Option::is_none", rename = "responseJsonSchema")]
    response_json_schema: Option<serde_json::Value>,
}

/// What a caller's OpenAI `response_format` becomes in Gemini's
/// `generationConfig`.
///
/// The constrained decoding is native, and there is no prompt injection:
/// a model that cannot constrain its decoding is left to answer as it
/// would have.
#[derive(Debug, PartialEq, Eq)]
enum GeminiJsonOutput {
    /// No `response_format`, or `{"type":"text"}`: nothing to emit.
    None,
    /// `{"type":"json_object"}` — JSON, but no schema to constrain it to.
    MimeOnly,
    /// `responseJsonSchema`, standard JSON Schema.
    JsonSchema(serde_json::Value),
}

/// Refuse a chat request for audio output: a Chat answer has no place for the
/// audio Gemini returns, so it would be generated, billed and lost.
pub fn refuse_audio_output(req: &ChatFormat) -> Result<(), BridgeError> {
    let asks_for_audio = req
        .extra
        .get("modalities")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|modalities| {
            modalities
                .iter()
                .filter_map(serde_json::Value::as_str)
                .any(|name| name.eq_ignore_ascii_case("audio"))
        });
    if asks_for_audio {
        return Err(BridgeError::UnsupportedCapability(
            crate::bridge::BridgeCapability::ChatAudioOutput,
        ));
    }
    Ok(())
}

/// Decide what `response_format` becomes.
///
/// A `response_format` that is not an OpenAI one — not an object, or a
/// `type` other than `text` / `json_object` / `json_schema` — is refused.
fn gemini_json_output(req: &ChatFormat) -> Result<GeminiJsonOutput, BridgeError> {
    let response_format = match req.extra.get("response_format") {
        None | Some(serde_json::Value::Null) => return Ok(GeminiJsonOutput::None),
        Some(rf @ serde_json::Value::Object(_)) => rf,
        Some(_) => {
            return Err(BridgeError::InvalidRequest(
                "response_format must be an object".into(),
            ))
        }
    };
    match response_format.get("type").and_then(|t| t.as_str()) {
        Some("text") => return Ok(GeminiJsonOutput::None),
        Some("json_object") => return Ok(GeminiJsonOutput::MimeOnly),
        Some("json_schema") => {}
        _ => {
            return Err(BridgeError::InvalidRequest(
                "response_format.type must be \"text\", \"json_object\" or \"json_schema\"".into(),
            ))
        }
    }
    Ok(match json_schema_from_response_format(response_format) {
        Some(schema) => GeminiJsonOutput::JsonSchema(schema),
        None => GeminiJsonOutput::MimeOnly,
    })
}

/// OpenAI's `stop` (a string or an array of strings) as Gemini's
/// `stopSequences`, which takes an array only.
fn gemini_stop_sequences(req: &ChatFormat) -> Result<Option<serde_json::Value>, BridgeError> {
    match req.extra.get("stop") {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => Ok(Some(serde_json::json!([s]))),
        Some(serde_json::Value::Array(items)) if items.iter().all(|i| i.is_string()) => {
            Ok(Some(serde_json::Value::Array(items.clone())))
        }
        Some(_) => Err(BridgeError::InvalidRequest(
            "stop must be a string or an array of strings".into(),
        )),
    }
}

/// `reasoning_effort` as Gemini's `thinkingConfig.thinkingLevel`:
/// `minimal` / `low` / `medium` / `high` / `xhigh` go there as sent, for
/// every model, and a model without that level (or without levels at all)
/// answers for it. `none` and any other tier have no level and are
/// dropped.
///
/// A caller that asked for its thoughts ([`ChatFormat::thoughts_requested`])
/// also gets `includeThoughts`, on its own when no level applies; Gemini
/// returns no thought parts without it. An effort written by anyone else
/// does not ask, so that request and its response stay as they would be
/// with no reasoning support, and neither does a request whose effective
/// setting turns thinking off (`none`).
fn gemini_thinking_config(req: &ChatFormat) -> Result<Option<serde_json::Value>, BridgeError> {
    let effort = match req.extra.get("reasoning_effort") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(effort)) => Some(effort.as_str()),
        Some(_) => {
            return Err(BridgeError::InvalidRequest(
                "reasoning_effort must be a string".into(),
            ))
        }
    };
    let mut config = serde_json::Map::new();
    let level = match effort {
        Some("minimal") => Some("MINIMAL"),
        Some("low") => Some("LOW"),
        Some("medium") => Some("MEDIUM"),
        Some("high") => Some("HIGH"),
        Some("xhigh") => Some("XHIGH"),
        _ => None,
    };
    if let Some(level) = level {
        config.insert("thinkingLevel".into(), level.into());
    }
    if req.thoughts_requested && effort != Some("none") {
        config.insert("includeThoughts".into(), true.into());
    }
    Ok((!config.is_empty()).then_some(serde_json::Value::Object(config)))
}

/// A user turn's `parts[]`, in the caller's order: text, then media as
/// `inlineData` (base64 in the request, or downloaded by the gateway) or
/// `fileData` (a `gs://` or `https://` reference Gemini resolves itself).
fn gemini_user_parts(
    m: &ChatMessage,
    index: usize,
    fetched: &FetchedMedia,
) -> Result<Vec<GeminiPart>, BridgeError> {
    let Some(blocks) = m.content_blocks.as_deref() else {
        return Ok(vec![GeminiPart::text(m.content_str())]);
    };
    translate_user_parts(blocks, index, "Gemini", GeminiPart::text, |media, _| {
        gemini_media_part(media, fetched).map(GeminiPart::Raw)
    })
    .map_err(BridgeError::InvalidRequest)
}

/// A tool result's media as `functionResponse.parts`, each built the way
/// a user turn's media is; its text stays in `functionResponse.response`.
fn gemini_tool_result_media(
    m: &ChatMessage,
    index: usize,
    fetched: &FetchedMedia,
) -> Result<Vec<serde_json::Value>, BridgeError> {
    let Some(blocks) = m.content_blocks.as_deref() else {
        return Ok(Vec::new());
    };
    let parts = translate_user_parts(
        blocks,
        index,
        "Gemini",
        |_| None,
        |media, _| gemini_media_part(media, fetched).map(Some),
    )
    .map_err(BridgeError::InvalidRequest)?;
    Ok(parts.into_iter().flatten().collect())
}

/// An assistant turn's generated `images`, the part shape the same turn's
/// response carried them in. Media downloads cover user turns and tool
/// results only and are counted per use, so these never draw on them.
fn gemini_replayed_image_parts(
    m: &ChatMessage,
    index: usize,
) -> Result<Vec<GeminiPart>, BridgeError> {
    let images = match m.extra.get("images") {
        Some(images) if m.role == Role::Assistant && !images.is_null() => images,
        _ => return Ok(Vec::new()),
    };
    let images = images.as_array().ok_or_else(|| {
        BridgeError::InvalidRequest(format!("messages[{index}].images must be an array"))
    })?;
    images
        .iter()
        .enumerate()
        .map(|(i, image)| {
            let invalid = |reason: String| {
                BridgeError::InvalidRequest(format!("messages[{index}].images[{i}]: {reason}"))
            };
            match parse_part(image).map_err(invalid)? {
                ContentPart::Media(media) if media.kind == MediaKind::Image => {
                    gemini_media_part(&media, &FetchedMedia::default())
                        .map(GeminiPart::Raw)
                        .map_err(invalid)
                }
                _ => Err(invalid("an image must be an image_url part".to_string())),
            }
        })
        .collect()
}

/// The turn's answer text as one part, signed with `signature` when one
/// covers it; none for a blank text, unless only a signature remains.
fn answer_text_part(m: &ChatMessage, signature: Option<&str>) -> Vec<GeminiPart> {
    match signature {
        None => m.answer_text().map(GeminiPart::text).into_iter().collect(),
        Some(signature) => vec![GeminiPart::Raw(serde_json::json!({
            "text": m.content_str(),
            "thoughtSignature": signature,
        }))],
    }
}

/// The text parts of an assistant turn whose restored reasoning state holds
/// native Gemini parts: those parts as the model returned them (thoughts and
/// kinds the gateway does not model), then the answer text, carrying the
/// signature an answer part had. `None` when the turn holds no such part.
/// The parts come back only to the provider key that produced them
/// ([`crate::reasoning_envelope`]).
fn replayed_state_parts(m: &ChatMessage) -> Option<Vec<GeminiPart>> {
    let mut parts = Vec::new();
    let mut answer_signature: Option<&str> = None;
    let mut any = false;
    for item in &m.reasoning_blocks {
        let ReasoningBlock::Raw {
            wire: RawWire::Gemini,
            block,
        } = &item.block
        else {
            continue;
        };
        any = true;
        match crate::gemini::response::answer_signature(block) {
            Some(signature) => answer_signature = Some(signature),
            None => parts.push(GeminiPart::Raw(block.clone())),
        }
    }
    any.then(|| {
        parts.extend(answer_text_part(m, answer_signature));
        parts
    })
}

/// An `https://` URL Google resolves itself without being told the media
/// type: a YouTube video, or a file uploaded to the Gemini Files API.
/// Downloading the first yields a web page, the second needs Google's
/// credentials.
enum GoogleUrl {
    YouTube,
    File,
}

fn google_url(uri: &str) -> Option<GoogleUrl> {
    let url = reqwest::Url::parse(uri).ok()?;
    match url.host_str()? {
        "youtube.com" | "www.youtube.com" | "m.youtube.com" | "youtu.be" => {
            Some(GoogleUrl::YouTube)
        }
        "generativelanguage.googleapis.com" => {
            let mut segments = url.path_segments()?;
            segments.next()?;
            (segments.next() == Some("files")).then_some(GoogleUrl::File)
        }
        _ => None,
    }
}

/// Gemini reads `gs://` and `https://` URLs itself, but only with a media
/// type; an `http://` URL, or an `https://` one whose type neither the
/// caller nor the extension gives, is downloaded by the gateway, unless it
/// is one of Google's own ([`google_url`]).
pub fn needs_media_fetch(media: &Media<'_>) -> bool {
    match &media.source {
        MediaSource::Inline { .. } => false,
        MediaSource::Uri { uri, mime_type, .. } => match media.source.scheme().as_deref() {
            Some("http") => true,
            Some("https") => mime_type.is_none() && google_url(uri).is_none(),
            _ => false,
        },
    }
}

/// One media part on the Gemini wire: a URL the gateway downloaded goes up
/// as `inlineData`; a `gs://` or `https://` URL as `fileData` for Gemini
/// to read, which needs the media type — the caller's `format` or the
/// URL's extension.
fn gemini_media_part(
    media: &Media<'_>,
    fetched: &FetchedMedia,
) -> Result<serde_json::Value, String> {
    if let MediaSource::Uri { uri, .. } = &media.source {
        if let Some(download) = fetched.take(uri) {
            return Ok(serde_json::json!({
                "inlineData": {
                    "mimeType": download.mime_type,
                    "data": download.data.into_base64(),
                }
            }));
        }
    }
    match &media.source {
        MediaSource::Inline { mime_type, data } => Ok(serde_json::json!({
            "inlineData": {"mimeType": mime_type, "data": data}
        })),
        MediaSource::Uri { uri, mime_type, .. } => {
            match media.source.scheme().as_deref() {
                Some("gs" | "https") => {}
                _ => {
                    return Err(format!(
                        "Gemini models read only gs:// and https:// URLs, and the gateway did \
                         not download {}; send the content inline as a base64 data: URL",
                        display_uri(uri)
                    ));
                }
            }
            let mime_type = match (mime_type.as_deref(), google_url(uri)) {
                (None, Some(GoogleUrl::File)) => {
                    return Ok(serde_json::json!({"fileData": {"fileUri": uri}}));
                }
                (None, Some(GoogleUrl::YouTube)) => Some("video/mp4"),
                (given, _) => given,
            };
            let mime_type = mime_type.ok_or_else(|| {
                format!(
                    "the media type of {} cannot be told from its extension; \
                     set it in image_url.format (or file.format), for example \"image/png\"",
                    display_uri(uri)
                )
            })?;
            Ok(serde_json::json!({
                "fileData": {"mimeType": mime_type, "fileUri": uri}
            }))
        }
    }
}

#[cfg(test)]
fn build_gemini_request(req: &ChatFormat) -> Result<GeminiGenerateContentRequest, BridgeError> {
    build_gemini_request_with(req, &FetchedMedia::default(), "pk")
}

/// Take Vertex AI's `streamFunctionCallArguments` back out of a translated
/// request, where the provider key's body fields may have put it: a Chat
/// tool call goes to the client whole.
pub fn without_partial_arguments(body: &mut serde_json::Value) {
    if let Some(config) = body
        .pointer_mut("/toolConfig/functionCallingConfig")
        .and_then(serde_json::Value::as_object_mut)
    {
        config.shift_remove("streamFunctionCallArguments");
    }
}

/// Translate the gateway's [`ChatFormat`] into Gemini's
/// `generateContent` body.
///
/// Translation rules:
/// - Leading system and developer messages → top-level `systemInstruction`.
///   Later instructions become annotated user turns.
/// - User messages → `{"role":"user","parts":[{"text":...}]}`
/// - Assistant messages → `{"role":"model","parts":[{"text":...}]}`
///   (Gemini uses `"model"` not `"assistant"`)
/// - Assistant `tool_calls` → `functionCall` parts after the turn's
///   text (if it has any); consecutive tool results → ONE `user` turn of
///   `functionResponse` parts, as Gemini pairs a turn's calls with the
///   next turn's responses — see [`super::tools`]
/// - `tools` → `tools[].functionDeclarations`, `tool_choice` →
///   `toolConfig.functionCallingConfig` (the legacy `functions` /
///   `function_call` arrive here already rewritten as tools, by
///   [`crate::tool_calls::legacy_functions_as_tools`])
/// - Assistant `images` → `inlineData` (or `fileData`) parts after the
///   turn's text, without a thought signature
/// - `temperature`, `top_p`, `top_k`, `max_completion_tokens` /
///   `max_tokens`, `stop`, `seed`, the penalties, `n`, `logprobs` /
///   `top_logprobs`, `modalities` and `reasoning_effort` → their
///   `generationConfig` slots (see [`GeminiGenerationConfig`], [`gemini_thinking_config`])
/// - `response_format` → `generationConfig.responseMimeType` plus
///   `responseJsonSchema` — see
///   [`gemini_json_output`]
/// - Gemini's own `safetySettings` and `cachedContent`, under either
///   spelling → the same field, as sent. `labels`, which only Vertex AI
///   takes, is [`add_vertex_labels`]'s. Every other `extra` field has no
///   slot in this body and is dropped.
///
/// Fails (400) on a value OpenAI's own contract forbids, naming the field,
/// and on what this translation cannot express: a hosted tool, a tool
/// result with no call to answer, or call arguments that are not JSON.
///
/// `fetched` holds the media URLs the gateway downloaded for Gemini, and
/// `provider_key` is the id of the key the request goes out through: a
/// replayed thought signature another key issued is not sent.
fn build_gemini_request_with(
    req: &ChatFormat,
    fetched: &FetchedMedia,
    provider_key: &str,
) -> Result<GeminiGenerateContentRequest, BridgeError> {
    let (prefix, conversation) = instructions::split_leading(&req.messages);
    let mut contents: Vec<GeminiContent> = Vec::new();
    let mut tool_responses: Vec<GeminiPart> = Vec::new();
    let mut previous_role: Option<Role> = None;
    let mut called = CalledFunctions::default();
    let conversation = conversation.iter().enumerate().filter(|(_, m)| {
        // Generated images have a wire slot of their own.
        !m.is_silent_turn()
            || m.extra.get("images").is_some_and(|images| {
                !images.is_null() && !images.as_array().is_some_and(Vec::is_empty)
            })
    });
    for (index, m) in instructions::tool_results_first(conversation) {
        let index = prefix.len() + index;
        let replayed_images = gemini_replayed_image_parts(m, index)?;
        if !matches!(m.role, Role::Tool | Role::Function) && !tool_responses.is_empty() {
            contents.push(GeminiContent {
                role: "user",
                parts: std::mem::take(&mut tool_responses),
            });
        }
        match m.role {
            Role::User | Role::System | Role::Developer => {
                let is_instruction = m.role.is_instruction();
                // A tool result's turn needs no blank text after it, and
                // Gemini takes none.
                if m.content_blocks.is_none()
                    && m.content_str().trim().is_empty()
                    && matches!(previous_role, Some(Role::Tool | Role::Function))
                {
                    continue;
                }
                let parts = if is_instruction {
                    let mut parts: Vec<_> = instructions::text_parts(m)
                        .map(|(text, _)| GeminiPart::text(text))
                        .collect();
                    if parts.is_empty() {
                        continue;
                    }
                    instructions::annotate_user(&mut parts, GeminiPart::text);
                    parts
                } else {
                    gemini_user_parts(m, index, fetched)?
                };
                // Keep any preceding functionResponse group as its own content.
                let extend_user = previous_role.is_some_and(Role::is_instruction)
                    || (is_instruction && previous_role == Some(Role::User));
                if let Some(previous) = contents.last_mut().filter(|_| extend_user) {
                    previous.parts.extend(parts);
                } else {
                    contents.push(GeminiContent {
                        role: "user",
                        parts,
                    });
                }
            }
            Role::Tool | Role::Function => {
                tool_responses.push(GeminiPart::Raw(function_response_part(
                    m,
                    req.failed_tool_results.binary_search(&index).is_ok(),
                    &called,
                    gemini_tool_result_media(m, index, fetched)?,
                )?))
            }
            Role::Assistant => {
                let tool_calls = m
                    .extra
                    .get("tool_calls")
                    .and_then(serde_json::Value::as_array)
                    .filter(|calls| !calls.is_empty());
                let state = replayed_state_parts(m);
                // A signed image part the state holds is also in `images`;
                // each image goes back once, a signed one as the model sent it.
                let image_data = |part: &GeminiPart| match part {
                    GeminiPart::Raw(part) => part.pointer("/inlineData/data").cloned(),
                    GeminiPart::Text { .. } => None,
                };
                let restored: Vec<serde_json::Value> =
                    state.iter().flatten().filter_map(image_data).collect();
                let replayed_images: Vec<GeminiPart> = replayed_images
                    .into_iter()
                    .filter(|part| image_data(part).is_none_or(|data| !restored.contains(&data)))
                    .collect();
                let parts = match tool_calls {
                    None => state
                        .unwrap_or_else(|| answer_text_part(m, None))
                        .into_iter()
                        .chain(replayed_images)
                        .collect(),
                    Some(calls) => {
                        called.record(calls);
                        // A pure tool-call turn has `content: null` and
                        // no text part.
                        state
                            .unwrap_or_else(|| answer_text_part(m, None))
                            .into_iter()
                            .chain(replayed_images)
                            .chain(
                                function_call_parts(calls, provider_key)?
                                    .into_iter()
                                    .map(GeminiPart::Raw),
                            )
                            .collect()
                    }
                };
                // Gemini takes a function call only right after a user turn
                // or a function response, so consecutive assistant messages
                // are one turn.
                match contents.last_mut().filter(|turn| turn.role == "model") {
                    Some(turn) => turn.parts.extend(parts),
                    None => contents.push(GeminiContent {
                        role: "model",
                        parts,
                    }),
                }
            }
        }
        previous_role = Some(m.role);
    }
    if !tool_responses.is_empty() {
        contents.push(GeminiContent {
            role: "user",
            parts: tool_responses,
        });
    }
    // Gemini rejects an empty `contents`, which is what a request holding
    // only system / developer turns leaves once they are lifted into
    // `systemInstruction`. A single blank user turn lets the model answer
    // the instructions alone.
    if contents.is_empty() {
        contents.push(GeminiContent {
            role: "user",
            parts: vec![GeminiPart::text(" ")],
        });
    }
    let system_instruction = (!prefix.is_empty()).then(|| GeminiContent {
        role: "user",
        parts: if prefix.iter().all(|m| m.content_blocks.is_none()) {
            vec![GeminiPart::text(
                prefix
                    .iter()
                    .map(ChatMessage::content_str)
                    .collect::<Vec<_>>()
                    .join("\n\n"),
            )]
        } else {
            prefix
                .iter()
                .flat_map(instructions::text_parts)
                .map(|(text, _)| GeminiPart::text(text))
                .collect()
        },
    });
    let mut tools = match req.extra.get("tools") {
        Some(tools) => gemini_tools(tools)?,
        None => None,
    };
    // Checked even when no tool is sent, so an illegal choice is refused
    // the same way on every request. A calling mode with nothing to call
    // is meaningless; the choice is dropped with the (absent) tools.
    let tool_config = match req.extra.get("tool_choice") {
        Some(choice) => {
            restrict_allowed_function_calls(choice, &mut tools)?;
            gemini_tool_config(choice)?
        }
        None => None,
    }
    .filter(|_| tools.is_some());
    let (response_mime_type, response_json_schema) = match gemini_json_output(req)? {
        GeminiJsonOutput::None => (None, None),
        GeminiJsonOutput::MimeOnly => (Some(GEMINI_JSON_MIME_TYPE), None),
        GeminiJsonOutput::JsonSchema(schema) => (Some(GEMINI_JSON_MIME_TYPE), Some(schema)),
    };
    let extra = |key: &str| req.extra.get(key).filter(|v| !v.is_null()).cloned();
    let config = GeminiGenerationConfig {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        max_output_tokens: extra("max_completion_tokens")
            .or_else(|| req.max_tokens.map(Into::into)),
        stop_sequences: gemini_stop_sequences(req)?,
        seed: extra("seed"),
        presence_penalty: extra("presence_penalty"),
        frequency_penalty: extra("frequency_penalty"),
        candidate_count: extra("n"),
        response_logprobs: extra("logprobs"),
        logprobs: extra("top_logprobs"),
        thinking_config: gemini_thinking_config(req)?,
        response_modalities: extra("modalities").map(gemini_response_modalities),
        response_mime_type,
        response_json_schema,
    };
    let generation_config = (config != GeminiGenerationConfig::default()).then_some(config);
    Ok(GeminiGenerateContentRequest {
        contents,
        system_instruction,
        tools,
        tool_config,
        generation_config,
        safety_settings: extra("safetySettings").or_else(|| extra("safety_settings")),
        cached_content: extra("cachedContent").or_else(|| extra("cached_content")),
    })
}

/// Add the caller's `labels`, a field of Vertex AI's body that the Gemini
/// API does not take.
pub fn add_vertex_labels(body: &mut serde_json::Value, req: &ChatFormat) {
    if let Some(labels) = req.extra.get("labels").filter(|v| !v.is_null()) {
        body["labels"] = labels.clone();
    }
}

fn gemini_response_modalities(modalities: serde_json::Value) -> serde_json::Value {
    match modalities {
        serde_json::Value::Array(items) => items
            .into_iter()
            .map(|item| match item {
                serde_json::Value::String(s) => s.to_ascii_uppercase().into(),
                other => other,
            })
            .collect(),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl GeminiPart {
        fn as_text(&self) -> &str {
            match self {
                GeminiPart::Text { text } => text,
                GeminiPart::Raw(v) => panic!("not a text part: {v}"),
            }
        }
    }

    // ─── Gemini request body translation ───────────────────────────────

    #[test]
    fn consecutive_assistant_messages_are_one_model_turn() {
        let req: ChatFormat = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "let me look"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "w", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "a", "content": "sunny"},
            ]
        }))
        .unwrap();
        let body = serde_json::to_value(build_gemini_request(&req).unwrap()).unwrap();
        let contents = body["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 3, "{body}");
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(contents[1]["parts"][0]["text"], "let me look");
        assert_eq!(contents[1]["parts"][1]["functionCall"]["name"], "w");
    }

    /// Google reads these itself; downloading one gives a web page or a 403.
    #[test]
    fn googles_own_urls_are_never_downloaded() {
        let file = "https://generativelanguage.googleapis.com/v1beta/files/abc";
        for (url, want) in [
            (
                "https://www.youtube.com/watch?v=x",
                Some(
                    serde_json::json!({"mimeType": "video/mp4", "fileUri": "https://www.youtube.com/watch?v=x"}),
                ),
            ),
            (file, Some(serde_json::json!({"fileUri": file}))),
            ("https://example.com/watch?v=x", None),
        ] {
            let part = serde_json::json!({"type": "file", "file": {"file_id": url}});
            let crate::content_part::ContentPart::Media(media) =
                crate::content_part::parse_part(&part).unwrap()
            else {
                panic!("not media: {url}");
            };
            assert_eq!(needs_media_fetch(&media), want.is_none(), "{url}");
            if let Some(want) = want {
                let sent = gemini_media_part(&media, &FetchedMedia::default()).unwrap();
                assert_eq!(sent["fileData"], want);
            }
        }
    }

    #[test]
    fn tool_result_media_rides_function_response_parts() {
        let mut call = ChatMessage::assistant("");
        call.content = None;
        call.extra.insert(
            "tool_calls".into(),
            serde_json::json!([{"id": "a", "type": "function",
                                "function": {"name": "shot", "arguments": "{}"}}]),
        );
        let mut tool = ChatMessage::tool("");
        tool.content = None;
        tool.tool_call_id = Some("a".into());
        tool.content_blocks = Some(vec![
            serde_json::json!({"type": "text", "text": "screenshot:"}),
            serde_json::json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR"}}),
            serde_json::json!({"type": "file", "file": {"file_id": "https://x.example/r.pdf"}}),
        ]);
        let req = ChatFormat::new("g", vec![ChatMessage::user("colour?"), call, tool]);
        let body = serde_json::to_value(build_gemini_request(&req).unwrap()).unwrap();
        assert_eq!(
            body["contents"][2],
            serde_json::json!({"role": "user", "parts": [{"functionResponse": {
                "id": "a",
                "name": "shot",
                "response": {"content": "screenshot:"},
                "parts": [
                    {"inlineData": {"mimeType": "image/png", "data": "iVBOR"}},
                    {"fileData": {"mimeType": "application/pdf", "fileUri": "https://x.example/r.pdf"}},
                ],
            }}]})
        );
    }

    /// Restored native parts go back as the model sent them: thoughts first,
    /// the answer text carrying its part's signature, and each image once —
    /// a signed one from the state, an unsigned one from `images`.
    #[test]
    fn restored_gemini_parts_lead_the_turn_and_each_image_goes_back_once() {
        use crate::reasoning_state::{Publisher, ReasoningItem, ReasoningOrigin};
        let origin = ReasoningOrigin::new(Publisher::Other, "pk");
        let mut turn = ChatMessage::assistant("answer");
        turn.extra.insert(
            "images".into(),
            serde_json::json!([
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,SIGNED"}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,PLAIN"}},
            ]),
        );
        let signed_image = serde_json::json!({"inlineData": {"mimeType": "image/png", "data": "SIGNED"}, "thoughtSignature": "i"});
        let thought = serde_json::json!({"text": "why", "thought": true, "thoughtSignature": "t"});
        turn.reasoning_blocks = vec![
            ReasoningItem::raw(origin.clone(), RawWire::Gemini, thought.clone()),
            ReasoningItem::raw(origin.clone(), RawWire::Gemini, signed_image.clone()),
            ReasoningItem::raw(
                origin,
                RawWire::Gemini,
                serde_json::json!({"thoughtSignature": "a"}),
            ),
        ];
        let req = ChatFormat::new("g", vec![ChatMessage::user("hi"), turn]);
        let body = serde_json::to_value(build_gemini_request(&req).unwrap()).unwrap();
        assert_eq!(
            body["contents"][1]["parts"],
            serde_json::json!([
                thought,
                signed_image,
                {"text": "answer", "thoughtSignature": "a"},
                {"inlineData": {"mimeType": "image/png", "data": "PLAIN"}},
            ])
        );
    }

    #[test]
    fn build_gemini_request_translates_user_turn() {
        let req = ChatFormat::new("my-gemini", vec![ChatMessage::user("hi")]);
        let body = build_gemini_request(&req).unwrap();
        assert_eq!(body.contents.len(), 1);
        assert_eq!(body.contents[0].role, "user");
        assert_eq!(body.contents[0].parts[0].as_text(), "hi");
        assert!(body.system_instruction.is_none());
        assert!(body.generation_config.is_none());
    }

    #[test]
    fn build_gemini_request_translates_assistant_to_model_role() {
        let req = ChatFormat::new(
            "my-gemini",
            vec![
                ChatMessage::user("hi"),
                ChatMessage::assistant("hello back"),
            ],
        );
        let body = build_gemini_request(&req).unwrap();
        assert_eq!(body.contents.len(), 2);
        assert_eq!(body.contents[0].role, "user");
        // Gemini uses `model`, NOT `assistant`.
        assert_eq!(body.contents[1].role, "model");
    }

    /// A replayed turn that holds only `reasoning_content` is skipped
    /// rather than sent as an empty `model` turn.
    #[test]
    fn build_gemini_request_skips_a_reasoning_only_assistant_turn() {
        let reasoning_only: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "assistant", "content": null, "reasoning_content": "thinking",
        }))
        .unwrap();
        let req = ChatFormat::new(
            "my-gemini",
            vec![
                ChatMessage::user("q1"),
                reasoning_only,
                ChatMessage::user("q2"),
                ChatMessage::assistant("a"),
            ],
        );
        let body = build_gemini_request(&req).unwrap();
        let roles: Vec<&str> = body.contents.iter().map(|c| c.role).collect();
        assert_eq!(roles, ["user", "user", "model"]);
        assert!(body
            .contents
            .iter()
            .all(|c| !c.parts[0].as_text().is_empty()));
    }

    /// The same skip for a turn whose only payload is reasoning content
    /// parts (Mistral `thinking`, Databricks `reasoning`).
    #[test]
    fn build_gemini_request_skips_a_reasoning_parts_only_assistant_turn() {
        for parts in [
            serde_json::json!([{"type": "thinking", "thinking": [{"type": "text", "text": "t"}]}]),
            serde_json::json!([{"type": "thinking", "thinking": "t", "signature": "s"}]),
            serde_json::json!([{"type": "reasoning",
                "summary": [{"type": "summary_text", "text": "t", "signature": "s"}]}]),
        ] {
            let reasoning_only: ChatMessage = serde_json::from_value(serde_json::json!({
                "role": "assistant", "content": parts,
            }))
            .unwrap();
            let req = ChatFormat::new(
                "my-gemini",
                vec![
                    ChatMessage::user("q1"),
                    reasoning_only,
                    ChatMessage::user("q2"),
                    ChatMessage::assistant("a"),
                ],
            );
            let body = build_gemini_request(&req).unwrap();
            let roles: Vec<&str> = body.contents.iter().map(|c| c.role).collect();
            assert_eq!(roles, ["user", "user", "model"], "{parts}");
        }
    }

    #[test]
    fn build_gemini_request_lifts_system_to_top_level() {
        let req = ChatFormat::new(
            "my-gemini",
            vec![
                ChatMessage::system("you are helpful"),
                ChatMessage::user("hi"),
            ],
        );
        let body = build_gemini_request(&req).unwrap();
        // System NOT in contents[].
        assert_eq!(body.contents.len(), 1);
        assert_eq!(body.contents[0].role, "user");
        // System lifted to systemInstruction.
        let sys = body.system_instruction.as_ref().unwrap();
        assert_eq!(sys.parts[0].as_text(), "you are helpful");
    }

    #[test]
    fn build_gemini_request_lifts_developer_to_system_instruction() {
        let req = ChatFormat::new(
            "my-gemini",
            vec![
                ChatMessage::developer("follow application instructions"),
                ChatMessage::user("hi"),
            ],
        );
        let body = build_gemini_request(&req).unwrap();
        assert_eq!(body.contents.len(), 1);
        let sys = body.system_instruction.as_ref().unwrap();
        assert_eq!(sys.parts[0].as_text(), "follow application instructions");
    }

    #[test]
    fn build_gemini_request_concatenates_multiple_system_messages() {
        let req = ChatFormat::new(
            "my-gemini",
            vec![
                ChatMessage::system("rule 1"),
                ChatMessage::system("rule 2"),
                ChatMessage::user("hi"),
            ],
        );
        let body = build_gemini_request(&req).unwrap();
        let sys = body.system_instruction.as_ref().unwrap();
        assert_eq!(sys.parts[0].as_text(), "rule 1\n\nrule 2");
    }

    #[test]
    fn build_gemini_request_emits_generation_config_only_when_set() {
        let mut req = ChatFormat::new("my-gemini", vec![ChatMessage::user("hi")]);
        req.temperature = Some(0.7);
        req.top_p = Some(0.9);
        req.max_tokens = Some(100);
        let body = build_gemini_request(&req).unwrap();
        let gc = body.generation_config.as_ref().unwrap();
        assert_eq!(gc.temperature, Some(0.7));
        assert_eq!(gc.top_p, Some(0.9));
        assert_eq!(gc.max_output_tokens, Some(100.into()));
    }

    fn gemini_body(extra: serde_json::Value) -> serde_json::Value {
        let mut req = ChatFormat::new("my-gemini", vec![ChatMessage::user("hi")]);
        req.extra = extra.as_object().unwrap().clone();
        serde_json::to_value(build_gemini_request(&req).unwrap()).unwrap()
    }

    fn gemini_refusal(extra: serde_json::Value) -> String {
        let mut req = ChatFormat::new("my-gemini", vec![ChatMessage::user("hi")]);
        req.extra = extra.as_object().unwrap().clone();
        match build_gemini_request(&req) {
            Err(BridgeError::InvalidRequest(m)) => m,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn openai_sampling_fields_reach_their_generation_config_slots() {
        let body = gemini_body(serde_json::json!({
            "max_tokens": 10, "max_completion_tokens": 20, "stop": "END", "seed": 7,
            "presence_penalty": 0.5, "frequency_penalty": -0.25, "n": 2,
            "logprobs": true, "top_logprobs": 3, "top_k": 9,
        }));
        assert_eq!(
            body["generationConfig"],
            serde_json::json!({
                "maxOutputTokens": 20, "stopSequences": ["END"], "seed": 7,
                "presencePenalty": 0.5, "frequencyPenalty": -0.25, "candidateCount": 2,
                "responseLogprobs": true, "logprobs": 3,
            })
        );
        assert_eq!(
            gemini_body(serde_json::json!({"stop": ["a", "b"]}))["generationConfig"]
                ["stopSequences"],
            serde_json::json!(["a", "b"])
        );
        // `top_k` reaches Gemini from a `/v1/messages` caller.
        let mut req = ChatFormat::new("my-gemini", vec![ChatMessage::user("hi")]);
        req.top_k = Some(40);
        let body = serde_json::to_value(build_gemini_request(&req).unwrap()).unwrap();
        assert_eq!(body["generationConfig"], serde_json::json!({"topK": 40}));
    }

    #[test]
    fn reasoning_effort_becomes_a_thinking_level_for_every_model() {
        let asking = |effort: &str, thoughts_requested: bool| {
            let mut req = ChatFormat::new("my-gemini", vec![ChatMessage::user("hi")]);
            req.extra
                .insert("reasoning_effort".into(), serde_json::json!(effort));
            req.thoughts_requested = thoughts_requested;
            serde_json::to_value(build_gemini_request(&req).unwrap())
                .unwrap()
                .pointer("/generationConfig/thinkingConfig")
                .cloned()
        };
        let thinking = |effort: &str| asking(effort, true);
        for (effort, level) in [
            ("minimal", "MINIMAL"),
            ("low", "LOW"),
            ("medium", "MEDIUM"),
            ("high", "HIGH"),
            ("xhigh", "XHIGH"),
        ] {
            assert_eq!(
                thinking(effort),
                Some(serde_json::json!({"thinkingLevel": level, "includeThoughts": true})),
                "{effort}"
            );
        }
        assert_eq!(thinking("none"), None);
        // A tier with no level still asked for thinking.
        assert_eq!(
            thinking("max"),
            Some(serde_json::json!({"includeThoughts": true}))
        );
        // An effort the caller did not send sets the depth and asks for nothing.
        assert_eq!(
            asking("high", false),
            Some(serde_json::json!({"thinkingLevel": "HIGH"}))
        );
        // A caller that sent nothing gets no thinking setting at all.
        assert_eq!(
            gemini_body(serde_json::json!({})).pointer("/generationConfig/thinkingConfig"),
            None
        );
    }

    #[test]
    fn values_openai_forbids_are_refused_naming_the_field() {
        assert_eq!(
            gemini_refusal(serde_json::json!({"stop": 3})),
            "stop must be a string or an array of strings"
        );
        assert_eq!(
            gemini_refusal(serde_json::json!({"reasoning_effort": 1})),
            "reasoning_effort must be a string"
        );
        assert_eq!(
            gemini_refusal(serde_json::json!({"response_format": "json"})),
            "response_format must be an object"
        );
        assert_eq!(
            gemini_refusal(serde_json::json!({"response_format": {"type": "yaml"}})),
            "response_format.type must be \"text\", \"json_object\" or \"json_schema\""
        );
        assert_eq!(
            gemini_refusal(serde_json::json!({"tools": {"type": "function"}})),
            "tools must be an array"
        );
        // Refused even with no tools to choose from.
        assert!(gemini_refusal(serde_json::json!({"tool_choice": false}))
            .starts_with("tool_choice must be"));
    }

    // ─── Gemini structured outputs ─────────────────────────────────────

    fn gemini_request_with_response_format(response_format: serde_json::Value) -> ChatFormat {
        let mut req = ChatFormat::new("my-gemini", vec![ChatMessage::user("who are you")]);
        req.extra.insert("response_format".into(), response_format);
        req
    }

    fn json_schema_format(schema: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": schema, "strict": true},
        })
    }

    fn person_schema() -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "pet": {"type": "object", "properties": {"kind": {"type": "string"}}},
            },
            "required": ["name"],
            "additionalProperties": false,
        })
    }

    #[test]
    fn every_model_carries_the_schema_in_response_json_schema() {
        let mut schema = person_schema();
        schema["properties"]["nullable_value"] =
            serde_json::json!({"type": ["string", "null", "integer"]});
        schema["properties"]["null_only"] = serde_json::json!({"type": "null"});
        let req = gemini_request_with_response_format(json_schema_format(schema.clone()));
        for model in [
            "gemini-2.5-flash",
            "gemini-flash-latest",
            "gemini-1.5-pro",
            "gemini-support-tuned",
        ] {
            let body = serde_json::to_value(build_gemini_request(&req).unwrap()).unwrap();
            let gc = &body["generationConfig"];
            assert_eq!(gc["responseMimeType"], "application/json", "{model}");
            // Standard JSON Schema, forwarded as the caller wrote it.
            assert_eq!(gc["responseJsonSchema"], schema, "{model}");
            assert!(gc.get("responseSchema").is_none(), "{model}");
        }
    }

    #[test]
    fn gemini_json_object_asks_for_json_without_a_schema() {
        let req = gemini_request_with_response_format(serde_json::json!({"type": "json_object"}));
        let gc = build_gemini_request(&req)
            .unwrap()
            .generation_config
            .unwrap();
        assert_eq!(gc.response_mime_type, Some("application/json"));
        assert!(gc.response_json_schema.is_none());
    }

    #[test]
    fn gemini_response_format_text_emits_no_generation_config_at_all() {
        let req = gemini_request_with_response_format(serde_json::json!({"type": "text"}));
        assert!(build_gemini_request(&req)
            .unwrap()
            .generation_config
            .is_none());
    }

    #[test]
    fn gemini_response_format_never_reaches_the_wire_verbatim() {
        // It has no top-level Gemini counterpart; forwarding it 400s.
        let req = gemini_request_with_response_format(json_schema_format(person_schema()));
        let body = serde_json::to_value(build_gemini_request(&req).unwrap()).unwrap();
        assert!(body.get("response_format").is_none());
        assert_eq!(
            body["generationConfig"]["responseMimeType"],
            "application/json"
        );
        assert_eq!(
            body["generationConfig"]["responseJsonSchema"],
            person_schema()
        );
    }

    /// A system-only request leaves `contents` empty once the system turn
    /// moves to `systemInstruction`; Gemini rejects that, so one blank user
    /// turn is sent in its place.
    #[test]
    fn system_only_request_sends_one_blank_user_turn() {
        let req = ChatFormat::new(
            "my-gemini",
            vec![ChatMessage::system("only system, no user")],
        );
        let body = serde_json::to_value(build_gemini_request(&req).unwrap()).unwrap();
        assert_eq!(
            body["contents"],
            serde_json::json!([{"role": "user", "parts": [{"text": " "}]}])
        );
        assert_eq!(
            body["systemInstruction"]["parts"][0]["text"],
            "only system, no user"
        );
    }

    fn tool_round_trip_request() -> ChatFormat {
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "weather in Paris and Rome?"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_a__thought__SIGA", "type": "function",
                     "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}},
                    {"id": "call_b", "type": "function",
                     "function": {"name": "get_weather", "arguments": "{\"city\":\"Rome\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_a__thought__SIGA", "content": "sunny"},
                {"role": "tool", "tool_call_id": "call_b", "content": "{\"temp\":21}"},
                {"role": "user", "content": "thanks"}
            ],
            "tools": [{"type": "function", "function": {"name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
            "tool_choice": "required"
        }))
        .unwrap()
    }

    #[test]
    fn build_gemini_request_translates_a_tool_round_trip() {
        let body = serde_json::to_value(build_gemini_request(&tool_round_trip_request()).unwrap())
            .unwrap();
        assert_eq!(
            body["contents"],
            serde_json::json!([
                {"role": "user", "parts": [{"text": "weather in Paris and Rome?"}]},
                {"role": "model", "parts": [
                    {"functionCall": {"id": "call_a", "name": "get_weather", "args": {"city": "Paris"}},
                     "thoughtSignature": "SIGA"},
                    {"functionCall": {"id": "call_b", "name": "get_weather", "args": {"city": "Rome"}}}
                ]},
                {"role": "user", "parts": [
                    {"functionResponse": {"id": "call_a", "name": "get_weather", "response": {"content": "sunny"}}},
                    {"functionResponse": {"id": "call_b", "name": "get_weather", "response": {"temp": 21}}}
                ]},
                {"role": "user", "parts": [{"text": "thanks"}]}
            ])
        );
        assert_eq!(
            body["tools"],
            serde_json::json!([{"functionDeclarations": [{"name": "get_weather",
                "parametersJsonSchema": {"type": "object", "properties": {"city": {"type": "string"}}}}]}])
        );
        assert_eq!(
            body["toolConfig"],
            serde_json::json!({"functionCallingConfig": {"mode": "ANY"}})
        );
    }

    #[test]
    fn a_tool_choice_without_tools_sends_no_tool_config() {
        let mut req = ChatFormat::new("m", vec![ChatMessage::user("hi")]);
        req.extra
            .insert("tool_choice".into(), serde_json::json!("required"));
        let body = build_gemini_request(&req).unwrap();
        assert!(body.tool_config.is_none() && body.tools.is_none());
    }

    #[test]
    fn partial_arguments_are_taken_out_of_a_translated_body() {
        let mut body = serde_json::json!({"toolConfig": {"functionCallingConfig": {
            "mode": "AUTO", "streamFunctionCallArguments": true}}});
        without_partial_arguments(&mut body);
        assert_eq!(
            body,
            serde_json::json!({"toolConfig": {"functionCallingConfig": {"mode": "AUTO"}}})
        );
    }
}
