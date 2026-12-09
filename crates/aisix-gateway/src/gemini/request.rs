//! Chat request translation into the Gemini GenerateContent API.

use serde::Serialize;

use crate::content_part::{
    display_uri, parse_part, translate_user_parts, ContentPart, Media, MediaKind, MediaSource,
};
use crate::media_fetch::FetchedMedia;
use crate::structured_output::{
    apply_schema_limits, json_schema_from_response_format, GEMINI_OPENAPI_SCHEMA_LIMITS,
};
use crate::{instructions, BridgeError, ChatFormat, ChatMessage, Role};

use super::tools::{
    function_call_parts, function_response_part, gemini_2_5, gemini_3_or_newer, gemini_model_name,
    gemini_tool_config, gemini_tools, restrict_allowed_function_calls, single_type,
};

/// Translate into a Gemini request body before applying transport-specific overrides.
pub fn build_request(
    req: &ChatFormat,
    upstream_model: &str,
    fetched: &FetchedMedia,
) -> Result<serde_json::Value, BridgeError> {
    let body = build_gemini_request_with(req, upstream_model, fetched)?;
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
    /// Gemini 2 and later: a standard JSON Schema, sent as the caller
    /// wrote it.
    #[serde(skip_serializing_if = "Option::is_none", rename = "responseJsonSchema")]
    response_json_schema: Option<serde_json::Value>,
    /// Gemini 1.x: the older OpenAPI-flavoured schema dialect. See
    /// [`gemini_openapi_schema`].
    #[serde(skip_serializing_if = "Option::is_none", rename = "responseSchema")]
    response_schema: Option<serde_json::Value>,
}

/// What a caller's OpenAI `response_format` becomes in Gemini's
/// `generationConfig`.
///
/// Gemini has no tool-call fallback here — the constrained decoding is
/// native, so there is no synthetic tool to force — and no prompt
/// injection: a model that cannot constrain its decoding is left to
/// answer as it would have.
#[derive(Debug, PartialEq, Eq)]
enum GeminiJsonOutput {
    /// No `response_format`, or `{"type":"text"}`: nothing to emit.
    None,
    /// `{"type":"json_object"}` — JSON, but no schema to constrain it to.
    MimeOnly,
    /// Gemini 2+: `responseJsonSchema`, standard JSON Schema.
    JsonSchema(serde_json::Value),
    /// Gemini 1.x: `responseSchema`, the OpenAPI-flavoured dialect.
    OpenApiSchema(serde_json::Value),
}

/// Decide what `response_format` becomes for `upstream_model`.
///
/// Both schema fields carry the same document; which one Gemini reads it
/// out of is a generation thing. `responseJsonSchema` takes ordinary
/// JSON Schema and only exists from Gemini 2 onwards; `responseSchema`
/// is the older OpenAPI-derived subset every generation accepts. An
/// unrecognisable model name therefore falls back to `responseSchema`,
/// the one that works everywhere.
///
/// A `response_format` that is not an OpenAI one — not an object, or a
/// `type` other than `text` / `json_object` / `json_schema` — is refused.
fn gemini_json_output(
    req: &ChatFormat,
    upstream_model: &str,
) -> Result<GeminiJsonOutput, BridgeError> {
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
    let Some(schema) = json_schema_from_response_format(response_format) else {
        return Ok(GeminiJsonOutput::MimeOnly);
    };
    Ok(
        if gemini_major_version(upstream_model).is_some_and(|major| major >= 2) {
            GeminiJsonOutput::JsonSchema(schema)
        } else {
            GeminiJsonOutput::OpenApiSchema(gemini_openapi_schema(&schema)?)
        },
    )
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

/// `reasoning_effort` (and a `/v1/messages` caller's exact thinking
/// budget) as Gemini's `thinkingConfig`.
///
/// Gemini 3 and later take a `thinkingLevel`; `minimal` / `low` / `medium` /
/// `high` go there as sent, and a model that lacks the level answers for
/// it. Gemini 2.5 takes a `thinkingBudget`: the caller's exact budget when
/// there is one, else the tier through the table Google publishes for its
/// OpenAI-compatible endpoint
/// (<https://ai.google.dev/gemini-api/docs/openai#thinking>: minimal and low
/// 1,024, medium 8,192, high 24,576), and `none` as a budget of 0 on the
/// models that can turn thinking off — 2.5 Flash and Flash-Lite, not 2.5 Pro
/// (<https://cloud.google.com/vertex-ai/generative-ai/docs/thinking>).
/// A tier the model has no setting for, and every tier on an older model,
/// is dropped.
///
/// A caller that asked for its thoughts ([`ChatFormat::thoughts_requested`])
/// on 2.5 or later also gets `includeThoughts`, on its own when no setting
/// applies; Gemini returns no thought parts without it. An effort written by
/// anyone else does not ask, so that request and its response stay as they
/// would be with no reasoning support, and neither does a request whose
/// effective setting turns thinking off (`none`).
fn gemini_thinking_config(
    req: &ChatFormat,
    upstream_model: &str,
) -> Result<Option<serde_json::Value>, BridgeError> {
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
    if gemini_3_or_newer(upstream_model) {
        let level = match effort {
            Some("minimal") => Some("MINIMAL"),
            Some("low") => Some("LOW"),
            Some("medium") => Some("MEDIUM"),
            Some("high") => Some("HIGH"),
            _ => None,
        };
        if let Some(level) = level {
            config.insert("thinkingLevel".into(), level.into());
        }
    } else if gemini_2_5(upstream_model) {
        let budget = match (req.thinking_budget_tokens, effort) {
            (Some(budget), _) => Some(budget),
            (None, Some("minimal" | "low")) => Some(1024),
            (None, Some("medium")) => Some(8192),
            (None, Some("high")) => Some(24576),
            (None, Some("none")) if !gemini_model_name(upstream_model).contains("-pro") => Some(0),
            _ => None,
        };
        if let Some(budget) = budget {
            config.insert("thinkingBudget".into(), budget.into());
        }
    } else {
        return Ok(None);
    }
    if req.thoughts_requested && effort != Some("none") {
        config.insert("includeThoughts".into(), true.into());
    }
    Ok((!config.is_empty()).then_some(serde_json::Value::Object(config)))
}

/// Read the generation off a Gemini model name: `2` from
/// `gemini-2.5-flash`, `3` from `gemini-3-pro-preview`. The gateway
/// holds no capability map, so the name is all there is.
///
/// `None` for anything that is not a `gemini-<digits>` name — including
/// the undated experimental aliases (`gemini-exp-1206`) — which lands on
/// the older schema field, the one every generation accepts.
fn gemini_major_version(model: &str) -> Option<u32> {
    let lowered = model.trim().to_ascii_lowercase();
    // Vertex accepts both the bare id and the `models/<id>` spelling.
    let name = lowered.rsplit('/').next().unwrap_or(&lowered);
    let rest = name.strip_prefix("gemini")?.trim_start_matches(['-', '_']);
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Rewrite a JSON Schema into the OpenAPI-derived dialect Gemini 1.x
/// reads out of `responseSchema`:
///
///   * `type` is an upper-case OpenAPI type name (`OBJECT`, `STRING`),
///   * members outside the `Schema` type — `additionalProperties`
///     among them — do not exist and are rejected by name, which
///     [`apply_schema_limits`] has already dealt with,
///   * `propertyOrdering` fixes the order the model emits an object's
///     members in — omitted, the order is unspecified.
///
/// Run after [`apply_schema_limits`], which has already removed the
/// keywords the dialect has no member for and inlined its `$ref`s.
///
/// The ordering emitted is the order the properties appear in the schema
/// as this gateway serialises it, so the request is self-consistent.
fn gemini_openapi_schema(schema: &serde_json::Value) -> Result<serde_json::Value, BridgeError> {
    let mut out = schema.clone();
    // First narrow the schema to the dialect's vocabulary — this is
    // also what inlines `$ref`, which the dialect has no spelling for —
    // then rewrite what survives into the dialect's own shape.
    apply_schema_limits(&mut out, &GEMINI_OPENAPI_SCHEMA_LIMITS);
    rewrite_gemini_openapi_schema(&mut out)?;
    Ok(out)
}

fn rewrite_gemini_openapi_schema(schema: &mut serde_json::Value) -> Result<(), BridgeError> {
    let Some(obj) = schema.as_object_mut() else {
        return Ok(());
    };
    if let Some(properties) = obj.get("properties").and_then(|p| p.as_object()) {
        let ordering: Vec<serde_json::Value> =
            properties.keys().map(|k| k.as_str().into()).collect();
        if !ordering.is_empty() {
            obj.insert("propertyOrdering".to_string(), ordering.into());
        }
    }
    if let Some(properties) = obj.get_mut("properties").and_then(|p| p.as_object_mut()) {
        for property in properties.values_mut() {
            rewrite_gemini_openapi_schema(property)?;
        }
    }
    // `items` also has the draft-07 tuple form. Gemini's `Schema.items`
    // is a single schema, so a tuple array is a shape this dialect
    // cannot express at all and Vertex rejects it — the same standing
    // as an unresolvable `$ref`. The elements are still rewritten, so
    // the two walkers agree about where schemas live and the request
    // that goes up is the caller's own, not a half-converted one.
    match obj.get_mut("items") {
        Some(serde_json::Value::Array(items)) => {
            for item in items {
                rewrite_gemini_openapi_schema(item)?;
            }
        }
        Some(items) => rewrite_gemini_openapi_schema(items)?,
        None => {}
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(branches) = obj.get_mut(key).and_then(|b| b.as_array_mut()) {
            for branch in branches {
                rewrite_gemini_openapi_schema(branch)?;
            }
        }
    }
    encode_openapi_type(obj)
}

fn encode_openapi_type(
    obj: &mut serde_json::Map<String, serde_json::Value>,
) -> Result<(), BridgeError> {
    use serde_json::{json, Value};
    let Some(ty) = obj.remove("type") else {
        return Ok(());
    };
    let null_only = || {
        BridgeError::InvalidRequest(
            "response_format.json_schema cannot represent a null-only type on this Gemini deployment".into(),
        )
    };
    match ty {
        Value::String(ty) if ty.eq_ignore_ascii_case("null") => return Err(null_only()),
        Value::String(ty) => {
            obj.insert("type".into(), ty.to_ascii_uppercase().into());
        }
        Value::Array(mut types) => {
            let type_count = types.len();
            types.retain(|ty| {
                !ty.as_str()
                    .is_some_and(|ty| ty.eq_ignore_ascii_case("null"))
            });
            let nullable = types.len() != type_count;
            if nullable && types.is_empty() {
                return Err(null_only());
            }
            if let Some(ty) = single_type(&types) {
                obj.insert("type".into(), ty.to_ascii_uppercase().into());
                if nullable {
                    obj.insert("nullable".into(), true.into());
                }
            } else {
                if obj.contains_key("anyOf") {
                    return Err(BridgeError::InvalidRequest(
                        "response_format.json_schema cannot combine a type union with anyOf on this Gemini deployment".into(),
                    ));
                }
                let mut alternatives: Vec<_> = types
                    .into_iter()
                    .map(|ty| match ty {
                        Value::String(ty) => json!({"type": ty.to_ascii_uppercase()}),
                        ty => json!({"type": ty}),
                    })
                    .collect();
                if nullable {
                    // Vertex has no NULL type. One nullable branch admits null to the union.
                    alternatives[0]["nullable"] = true.into();
                }
                obj.insert("anyOf".into(), Value::Array(alternatives));
            }
        }
        ty => {
            obj.insert("type".into(), ty);
        }
    }
    Ok(())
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
/// response carried them in. Media downloads cover user turns only and are
/// counted per use, so these never draw on them.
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

/// Gemini reads `gs://` and `https://` URLs itself, but only with a media
/// type; an `http://` URL, or an `https://` one whose type neither the
/// caller nor the extension gives, is downloaded by the gateway.
pub fn needs_media_fetch(media: &Media<'_>) -> bool {
    match &media.source {
        MediaSource::Inline { .. } => false,
        MediaSource::Uri { mime_type, .. } => match media.source.scheme().as_deref() {
            Some("http") => true,
            Some("https") => mime_type.is_none(),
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
            let mime_type = mime_type.as_deref().ok_or_else(|| {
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
fn build_gemini_request(
    req: &ChatFormat,
    upstream_model: &str,
) -> Result<GeminiGenerateContentRequest, BridgeError> {
    build_gemini_request_with(req, upstream_model, &FetchedMedia::default())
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
/// - `response_format` → `generationConfig.responseMimeType` plus the
///   schema field this model's generation reads — see
///   [`gemini_json_output`]. Every other `extra` field has no slot in this
///   body and is dropped.
///
/// Fails (400) on a value OpenAI's own contract forbids, naming the field,
/// and on what this translation cannot express: a hosted tool, a tool
/// result with no call to answer, or call arguments that are not JSON.
///
/// `fetched` holds the media URLs the gateway downloaded for Gemini.
fn build_gemini_request_with(
    req: &ChatFormat,
    upstream_model: &str,
    fetched: &FetchedMedia,
) -> Result<GeminiGenerateContentRequest, BridgeError> {
    let (prefix, conversation) = instructions::split_leading(&req.messages);
    let mut contents: Vec<GeminiContent> = Vec::new();
    let mut tool_responses: Vec<GeminiPart> = Vec::new();
    let mut previous_role: Option<Role> = None;
    let mut prior_tool_calls: Vec<&serde_json::Value> = Vec::new();
    let conversation = conversation.iter().enumerate().filter(|(_, m)| {
        // Replayed reasoning alone has no wire slot, but generated images do.
        !m.is_reasoning_only()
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
                    &prior_tool_calls,
                    gemini_tool_result_media(m, index, fetched)?,
                )?))
            }
            Role::Assistant => {
                let tool_calls = m
                    .extra
                    .get("tool_calls")
                    .and_then(serde_json::Value::as_array)
                    .filter(|calls| !calls.is_empty());
                let parts = match tool_calls {
                    None if replayed_images.is_empty() => {
                        vec![GeminiPart::text(m.content_str())]
                    }
                    None => m
                        .text()
                        .filter(|text| !text.is_empty())
                        .map(GeminiPart::text)
                        .into_iter()
                        .chain(replayed_images)
                        .collect(),
                    Some(calls) => {
                        prior_tool_calls.extend(calls);
                        // A pure tool-call turn has `content: null` and
                        // no text part.
                        m.text()
                            .filter(|text| !text.is_empty())
                            .map(GeminiPart::text)
                            .into_iter()
                            .chain(replayed_images)
                            .chain(
                                function_call_parts(calls, upstream_model)?
                                    .into_iter()
                                    .map(GeminiPart::Raw),
                            )
                            .collect()
                    }
                };
                contents.push(GeminiContent {
                    role: "model",
                    parts,
                });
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
        Some(tools) => gemini_tools(tools, upstream_model)?,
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
    let (response_mime_type, response_json_schema, response_schema) =
        match gemini_json_output(req, upstream_model)? {
            GeminiJsonOutput::None => (None, None, None),
            GeminiJsonOutput::MimeOnly => (Some(GEMINI_JSON_MIME_TYPE), None, None),
            GeminiJsonOutput::JsonSchema(schema) => {
                (Some(GEMINI_JSON_MIME_TYPE), Some(schema), None)
            }
            GeminiJsonOutput::OpenApiSchema(schema) => {
                (Some(GEMINI_JSON_MIME_TYPE), None, Some(schema))
            }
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
        thinking_config: gemini_thinking_config(req, upstream_model)?,
        response_modalities: extra("modalities").map(gemini_response_modalities),
        response_mime_type,
        response_json_schema,
        response_schema,
    };
    let generation_config = (config != GeminiGenerationConfig::default()).then_some(config);
    Ok(GeminiGenerateContentRequest {
        contents,
        system_instruction,
        tools,
        tool_config,
        generation_config,
    })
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
        let body =
            serde_json::to_value(build_gemini_request(&req, "gemini-2.5-flash").unwrap()).unwrap();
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

    #[test]
    fn build_gemini_request_translates_user_turn() {
        let req = ChatFormat::new("my-gemini", vec![ChatMessage::user("hi")]);
        let body = build_gemini_request(&req, "gemini-2.0-flash").unwrap();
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
        let body = build_gemini_request(&req, "gemini-2.0-flash").unwrap();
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
        let body = build_gemini_request(&req, "gemini-2.0-flash").unwrap();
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
            let body = build_gemini_request(&req, "gemini-2.0-flash").unwrap();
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
        let body = build_gemini_request(&req, "gemini-2.0-flash").unwrap();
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
        let body = build_gemini_request(&req, "gemini-2.0-flash").unwrap();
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
        let body = build_gemini_request(&req, "gemini-2.0-flash").unwrap();
        let sys = body.system_instruction.as_ref().unwrap();
        assert_eq!(sys.parts[0].as_text(), "rule 1\n\nrule 2");
    }

    #[test]
    fn build_gemini_request_emits_generation_config_only_when_set() {
        let mut req = ChatFormat::new("my-gemini", vec![ChatMessage::user("hi")]);
        req.temperature = Some(0.7);
        req.top_p = Some(0.9);
        req.max_tokens = Some(100);
        let body = build_gemini_request(&req, "gemini-2.0-flash").unwrap();
        let gc = body.generation_config.as_ref().unwrap();
        assert_eq!(gc.temperature, Some(0.7));
        assert_eq!(gc.top_p, Some(0.9));
        assert_eq!(gc.max_output_tokens, Some(100.into()));
    }

    fn gemini_body(extra: serde_json::Value, model: &str) -> serde_json::Value {
        let mut req = ChatFormat::new("my-gemini", vec![ChatMessage::user("hi")]);
        req.extra = extra.as_object().unwrap().clone();
        serde_json::to_value(build_gemini_request(&req, model).unwrap()).unwrap()
    }

    fn gemini_refusal(extra: serde_json::Value) -> String {
        let mut req = ChatFormat::new("my-gemini", vec![ChatMessage::user("hi")]);
        req.extra = extra.as_object().unwrap().clone();
        match build_gemini_request(&req, "gemini-2.5-flash") {
            Err(BridgeError::InvalidRequest(m)) => m,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn openai_sampling_fields_reach_their_generation_config_slots() {
        let body = gemini_body(
            serde_json::json!({
                "max_tokens": 10, "max_completion_tokens": 20, "stop": "END", "seed": 7,
                "presence_penalty": 0.5, "frequency_penalty": -0.25, "n": 2,
                "logprobs": true, "top_logprobs": 3, "top_k": 9,
            }),
            "gemini-2.5-flash",
        );
        assert_eq!(
            body["generationConfig"],
            serde_json::json!({
                "maxOutputTokens": 20, "stopSequences": ["END"], "seed": 7,
                "presencePenalty": 0.5, "frequencyPenalty": -0.25, "candidateCount": 2,
                "responseLogprobs": true, "logprobs": 3,
            })
        );
        assert_eq!(
            gemini_body(serde_json::json!({"stop": ["a", "b"]}), "gemini-2.5-flash")
                ["generationConfig"]["stopSequences"],
            serde_json::json!(["a", "b"])
        );
        // `top_k` reaches Gemini from a `/v1/messages` caller.
        let mut req = ChatFormat::new("my-gemini", vec![ChatMessage::user("hi")]);
        req.top_k = Some(40);
        let body =
            serde_json::to_value(build_gemini_request(&req, "gemini-2.5-flash").unwrap()).unwrap();
        assert_eq!(body["generationConfig"], serde_json::json!({"topK": 40}));
    }

    #[test]
    fn reasoning_effort_becomes_each_generation_s_thinking_setting() {
        let asking = |effort: &str, model: &str, thoughts_requested: bool| {
            let mut req = ChatFormat::new("my-gemini", vec![ChatMessage::user("hi")]);
            req.extra
                .insert("reasoning_effort".into(), serde_json::json!(effort));
            req.thoughts_requested = thoughts_requested;
            serde_json::to_value(build_gemini_request(&req, model).unwrap())
                .unwrap()
                .pointer("/generationConfig/thinkingConfig")
                .cloned()
        };
        let thinking = |effort: &str, model: &str| asking(effort, model, true);
        for (effort, level) in [
            ("minimal", "MINIMAL"),
            ("low", "LOW"),
            ("medium", "MEDIUM"),
            ("high", "HIGH"),
        ] {
            assert_eq!(
                thinking(effort, "gemini-3-flash-preview"),
                Some(serde_json::json!({"thinkingLevel": level, "includeThoughts": true}))
            );
        }
        assert_eq!(thinking("none", "gemini-3-pro-preview"), None);
        // A tier with no setting still asked for thinking.
        assert_eq!(
            thinking("max", "gemini-3-pro-preview"),
            Some(serde_json::json!({"includeThoughts": true}))
        );
        assert_eq!(
            thinking("max", "gemini-2.5-flash"),
            Some(serde_json::json!({"includeThoughts": true}))
        );
        for (effort, budget) in [
            ("minimal", 1024),
            ("low", 1024),
            ("medium", 8192),
            ("high", 24576),
        ] {
            assert_eq!(
                thinking(effort, "gemini-2.5-pro"),
                Some(serde_json::json!({"thinkingBudget": budget, "includeThoughts": true}))
            );
        }
        assert_eq!(
            thinking("none", "gemini-2.5-flash"),
            Some(serde_json::json!({"thinkingBudget": 0}))
        );
        assert_eq!(
            thinking("none", "gemini-2.5-flash-lite"),
            Some(serde_json::json!({"thinkingBudget": 0}))
        );
        // 2.5 Pro cannot turn thinking off.
        assert_eq!(thinking("none", "gemini-2.5-pro"), None);
        assert_eq!(thinking("high", "gemini-2.0-flash"), None);
        // An effort the caller did not send sets the depth and asks for nothing.
        assert_eq!(
            asking("high", "gemini-3-flash-preview", false),
            Some(serde_json::json!({"thinkingLevel": "HIGH"}))
        );
        assert_eq!(
            asking("high", "gemini-2.5-flash", false),
            Some(serde_json::json!({"thinkingBudget": 24576}))
        );
        // A caller that sent nothing gets no thinking setting at all.
        for model in ["gemini-2.5-flash", "gemini-3-flash-preview"] {
            assert_eq!(
                gemini_body(serde_json::json!({}), model)
                    .pointer("/generationConfig/thinkingConfig"),
                None
            );
        }

        // A `/v1/messages` caller's exact budget wins over its bucketed tier.
        let mut req = ChatFormat::new("my-gemini", vec![ChatMessage::user("hi")]);
        req.extra
            .insert("reasoning_effort".into(), serde_json::json!("medium"));
        req.thoughts_requested = true;
        req.thinking_budget_tokens = Some(3000);
        let body =
            serde_json::to_value(build_gemini_request(&req, "gemini-2.5-flash").unwrap()).unwrap();
        assert_eq!(
            body["generationConfig"]["thinkingConfig"],
            serde_json::json!({"thinkingBudget": 3000, "includeThoughts": true})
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
    fn gemini_generation_gate_reads_the_major_off_the_model_name() {
        for (name, major) in [
            ("gemini-2.0-flash", Some(2)),
            ("gemini-2.5-flash", Some(2)),
            ("gemini-2.5-pro-preview-05-06", Some(2)),
            ("gemini-3-pro-preview", Some(3)),
            ("gemini-3", Some(3)),
            ("gemini-10-ultra", Some(10)),
            ("GEMINI-2.5-FLASH", Some(2)),
            ("models/gemini-2.5-flash", Some(2)),
            ("gemini-1.5-pro", Some(1)),
            ("gemini-1.0-pro-002", Some(1)),
            // Not a `gemini-<digits>` name: no generation to read.
            ("gemini-exp-1206", None),
            ("gemini", None),
            ("text-embedding-005", None),
            ("claude-sonnet-4-5", None),
        ] {
            assert_eq!(gemini_major_version(name), major, "{name}");
        }
    }

    #[test]
    fn gemini_2_and_later_carry_the_schema_in_response_json_schema() {
        let mut schema = person_schema();
        schema["properties"]["nullable_value"] =
            serde_json::json!({"type": ["string", "null", "integer"]});
        schema["properties"]["null_only"] = serde_json::json!({"type": "null"});
        let req = gemini_request_with_response_format(json_schema_format(schema.clone()));
        let body = build_gemini_request(&req, "gemini-2.5-flash").unwrap();
        let gc = body.generation_config.as_ref().unwrap();
        assert_eq!(gc.response_mime_type, Some("application/json"));
        // Standard JSON Schema, forwarded as the caller wrote it.
        assert_eq!(gc.response_json_schema.as_ref(), Some(&schema));
        assert!(gc.response_schema.is_none());
    }

    #[test]
    fn gemini_1_x_carries_the_schema_in_the_openapi_dialect() {
        let req = gemini_request_with_response_format(json_schema_format(person_schema()));
        let body = build_gemini_request(&req, "gemini-1.5-pro").unwrap();
        let gc = body.generation_config.as_ref().unwrap();
        assert_eq!(gc.response_mime_type, Some("application/json"));
        assert!(gc.response_json_schema.is_none());
        let schema = gc.response_schema.as_ref().unwrap();
        // Upper-case OpenAPI type names, no `additionalProperties`
        // (Gemini rejects it), and an explicit member ordering.
        assert_eq!(schema["type"], "OBJECT");
        assert_eq!(schema["properties"]["name"]["type"], "STRING");
        assert_eq!(schema["properties"]["pet"]["type"], "OBJECT");
        assert_eq!(
            schema["properties"]["pet"]["properties"]["kind"]["type"],
            "STRING"
        );
        assert!(schema.get("additionalProperties").is_none());
        assert_eq!(
            schema["propertyOrdering"],
            serde_json::json!(["name", "pet"])
        );
        assert_eq!(
            schema["properties"]["pet"]["propertyOrdering"],
            serde_json::json!(["kind"])
        );
        // `required` is the caller's own statement on both dialects.
        assert_eq!(schema["required"], serde_json::json!(["name"]));
    }

    #[test]
    fn gemini_openapi_dialect_reaches_arrays_and_branches() {
        let req = gemini_request_with_response_format(json_schema_format(serde_json::json!({
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "additionalProperties": false,
            },
            "anyOf": [{"type": "string"}],
        })));
        let body = build_gemini_request(&req, "gemini-1.5-flash").unwrap();
        let schema = body.generation_config.unwrap().response_schema.unwrap();
        assert_eq!(schema["type"], "ARRAY");
        assert_eq!(schema["items"]["type"], "OBJECT");
        assert_eq!(schema["items"]["properties"]["id"]["type"], "INTEGER");
        assert!(schema["items"].get("additionalProperties").is_none());
        assert_eq!(schema["anyOf"][0]["type"], "STRING");
    }

    #[test]
    fn gemini_property_ordering_matches_the_schema_as_it_goes_on_the_wire() {
        // `propertyOrdering` is only useful if it names the properties
        // in the order the request itself presents them; a list that
        // disagrees with the accompanying `properties` object would fix
        // an order the schema does not show.
        let req = gemini_request_with_response_format(json_schema_format(serde_json::json!({
            "type": "object",
            "properties": {
                "zeta": {"type": "string"},
                "alpha": {"type": "string"},
                "mid": {"type": "string"},
            },
        })));
        let body =
            serde_json::to_value(build_gemini_request(&req, "gemini-1.5-pro").unwrap()).unwrap();
        let schema = &body["generationConfig"]["responseSchema"];
        let on_the_wire: Vec<&str> = schema["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let ordering: Vec<&str> = schema["propertyOrdering"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(ordering, on_the_wire);
    }

    #[test]
    fn gemini_openapi_dialect_inlines_definitions_and_represents_type_unions() {
        // The dialect is an OpenAPI `Schema` object: it rejects members
        // by name, so `$defs` cannot ride along and `$ref` has no
        // spelling. The definitions are inlined and the blocks removed
        // before the dialect rewrite, so what `$ref` pointed at gets the
        // same upper-casing as everything else.
        let req = gemini_request_with_response_format(json_schema_format(serde_json::json!({
            "type": "object",
            "properties": {
                "pet": {"$ref": "#/$defs/Pet"},
                "nickname": {"type": ["string", "null"]},
            },
            "$defs": {
                "Pet": {
                    "type": "object",
                    "properties": {"kind": {"type": "string"}},
                    "additionalProperties": false,
                },
            },
        })));
        let schema = build_gemini_request(&req, "gemini-1.5-pro")
            .unwrap()
            .generation_config
            .unwrap()
            .response_schema
            .unwrap();
        assert!(schema.get("$defs").is_none(), "{schema}");
        let pet = &schema["properties"]["pet"];
        assert!(pet.get("$ref").is_none(), "{schema}");
        assert_eq!(pet["type"], "OBJECT");
        assert_eq!(pet["properties"]["kind"]["type"], "STRING");
        assert!(pet.get("additionalProperties").is_none());
        assert_eq!(
            schema["properties"]["nickname"],
            serde_json::json!({"type": "STRING", "nullable": true})
        );
    }

    #[test]
    fn legacy_schema_refuses_an_intersection_of_two_alternatives() {
        let schema = serde_json::json!({"type": ["string", "integer"], "anyOf": [
            {"type": "string", "minLength": 2},
            {"type": "integer", "minimum": 5},
        ]});
        let req = gemini_request_with_response_format(json_schema_format(schema.clone()));
        let error = build_gemini_request(&req, "gemini-1.5-pro").unwrap_err();
        assert!(
            matches!(error, BridgeError::InvalidRequest(message) if message.contains("response_format.json_schema"))
        );
        let config = build_gemini_request(&req, "gemini-2.5-flash")
            .unwrap()
            .generation_config
            .unwrap();
        assert_eq!(config.response_json_schema, Some(schema));
    }

    #[test]
    fn gemini_json_object_asks_for_json_without_a_schema() {
        for model in ["gemini-2.5-flash", "gemini-1.5-pro"] {
            let req =
                gemini_request_with_response_format(serde_json::json!({"type": "json_object"}));
            let gc = build_gemini_request(&req, model)
                .unwrap()
                .generation_config
                .unwrap();
            assert_eq!(gc.response_mime_type, Some("application/json"));
            assert!(gc.response_json_schema.is_none());
            assert!(gc.response_schema.is_none());
        }
    }

    #[test]
    fn gemini_response_format_text_emits_no_generation_config_at_all() {
        let req = gemini_request_with_response_format(serde_json::json!({"type": "text"}));
        assert!(build_gemini_request(&req, "gemini-2.5-flash")
            .unwrap()
            .generation_config
            .is_none());
    }

    #[test]
    fn gemini_response_format_never_reaches_the_wire_verbatim() {
        // It has no top-level Gemini counterpart; forwarding it 400s.
        let req = gemini_request_with_response_format(json_schema_format(person_schema()));
        let body =
            serde_json::to_value(build_gemini_request(&req, "gemini-2.5-flash").unwrap()).unwrap();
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
        let body =
            serde_json::to_value(build_gemini_request(&req, "gemini-2.5-flash").unwrap()).unwrap();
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
        let body = serde_json::to_value(
            build_gemini_request(&tool_round_trip_request(), "gemini-2.5-flash").unwrap(),
        )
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
        let body = build_gemini_request(&req, "gemini-2.5-flash").unwrap();
        assert!(body.tool_config.is_none() && body.tools.is_none());
    }
}
