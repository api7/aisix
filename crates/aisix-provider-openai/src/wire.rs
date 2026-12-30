//! OpenAI chat-completions wire shapes.
//!
//! These mirror <https://platform.openai.com/docs/api-reference/chat>.
//! The gateway's own [`ChatFormat`](aisix_gateway::ChatFormat) is already
//! OpenAI-compatible, but we still serialise through a dedicated type so:
//!
//! 1. forward compatibility — OpenAI can add fields without forcing a
//!    breaking change on `ChatFormat`.
//! 2. deserialisation is strict where *we* read it (responses), loose
//!    where *they* read it (requests) — i.e. we accept extra fields
//!    from upstream but don't invent params.
//!
//! # Public surface
//!
//! The request/response/stream-chunk types and their conversion helpers
//! are `pub` (not `pub(crate)`) because **sibling provider crates** in
//! this workspace reuse them — Azure OpenAI Service's wire shape is
//! literally OpenAI chat-completions, so the
//! [`aisix-provider-azure-openai`](crate::aisix_provider_azure_openai)
//! crate parses Azure responses through these same types (Azure's
//! `prompt_filter_results` / `content_filter_results` extensions pass
//! through because none of the types set `deny_unknown_fields`). Future
//! OpenAI-compatible bridges (additional self-hosted endpoints, etc.)
//! follow the same pattern. The visibility is **not a public-SDK
//! stability promise**; it's an internal workspace contract. Embedding
//! types stay `pub(crate)` because they're scoped to
//! [`OpenAiBridge`](crate::OpenAiBridge) only until a sibling crate
//! needs them.

use std::borrow::Cow;

use aisix_core::models::{MidConversationSystem, Model};
use aisix_gateway::chat::{ChatChoice, ProviderFields};
use aisix_gateway::instructions;
use aisix_gateway::tool_calls::{TOOL_RESULT_MEDIA_BOUNDARY, TOOL_RESULT_MEDIA_PLACEHOLDER};
use aisix_gateway::{
    ChatChunk, ChatDelta, ChatFormat, ChatMessage, ChatResponse, EmbeddingObject, EmbeddingRequest,
    EmbeddingResponse, EmbeddingUsage, EmbeddingUsageSource, EmbeddingVector, FinishReason, Role,
    TokenInput, UsageStats,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiRequest<'a> {
    pub model: &'a str,
    pub messages: &'a [OpenAiMessage<'a>],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// `max_tokens` under the name OpenAI's own endpoint takes, set by
    /// [`OpenAiRequest::rename_token_cap`].
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    pub stream: bool,
    /// On a streaming request, the caller's `stream_options` with
    /// `include_usage` forced to `true` — OpenAI-protocol upstreams omit
    /// the terminal `usage` frame without it, and the gateway needs it for
    /// token accounting whatever the caller asked (AISIX-Cloud#790,
    /// AISIX-Cloud#2028). The caller's own choice is honoured on the way
    /// back: the chat stream renderer forwards usage only when the caller
    /// set `include_usage: true` ([`ChatFormat::include_usage`]). While
    /// this is `Some`, `extra`'s own `stream_options` is not serialized.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<serde_json::Value>,
    #[serde(flatten)]
    pub extra: RequestExtra<'a>,
}

impl OpenAiRequest<'_> {
    /// [`crate::reasoning::apply_max_completion_tokens`] on the typed
    /// request.
    pub(crate) fn rename_token_cap(&mut self) {
        let cap = self.max_tokens.take();
        let named = self.extra.fields.get("max_completion_tokens");
        if cap.is_some() && named.is_none_or(serde_json::Value::is_null) {
            self.max_completion_tokens = cap;
            self.extra.skip_max_completion_tokens = true;
        }
    }
}

/// The caller's unmodelled request fields, minus `stream_options` when
/// [`OpenAiRequest::stream_options`] carries the gateway's merged copy, so
/// the key reaches the wire exactly once.
#[derive(Debug, Clone)]
pub struct RequestExtra<'a> {
    pub fields: &'a serde_json::Map<String, serde_json::Value>,
    skip_stream_options: bool,
    skip_max_completion_tokens: bool,
}

impl Serialize for RequestExtra<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        for (k, v) in self.fields {
            if (self.skip_stream_options && k == "stream_options")
                || (self.skip_max_completion_tokens && k == "max_completion_tokens")
                || aisix_gateway::conversation_fields::is_conversation_field(
                    aisix_gateway::conversation_fields::Wire::OpenAiChat,
                    k,
                )
            {
                continue;
            }
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

/// The caller's `stream_options` with `include_usage: true` merged in:
/// other keys of an object are kept, and a value that is not an object
/// (`null`, a scalar) is replaced.
fn stream_options_with_usage(client: Option<&serde_json::Value>) -> serde_json::Value {
    let mut options = match client {
        Some(serde_json::Value::Object(o)) => o.clone(),
        _ => serde_json::Map::new(),
    };
    options.insert("include_usage".into(), serde_json::Value::Bool(true));
    serde_json::Value::Object(options)
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiMessage<'a> {
    pub role: &'a str,
    /// `content` accepts string OR typed-block array per OpenAI's
    /// vision spec; we forward whichever the caller sent. The
    /// `untagged` enum makes `OpenAiContent::Blocks([...])`
    /// serialise as a bare array and `OpenAiContent::Text("...")`
    /// as a bare string — matching the OpenAI wire shape. `None` is the
    /// JSON `null` an assistant turn with only tool calls carries.
    pub content: Option<OpenAiContent<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<Cow<'a, str>>,
    /// Pass-through for OpenAI message-level fields the gateway
    /// doesn't model (`tool_calls`, `refusal`, `audio`, …). Mirrors
    /// `OpenAiRequest::extra` at the message level so conversation
    /// history with tool_call rounds round-trips to the upstream
    /// without the gateway having to model every OpenAI field.
    #[serde(flatten)]
    pub extra: Cow<'a, serde_json::Map<String, serde_json::Value>>,
}

/// Wire-shape of an OpenAI message's `content` field. OpenAI accepts
/// either a string (text-only message) or an array of typed content
/// blocks (vision / multimodal); we forward whichever the gateway's
/// [`ChatMessage`] carried in. See
/// <https://platform.openai.com/docs/guides/vision>.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum OpenAiContent<'a> {
    Text(Cow<'a, str>),
    Blocks(&'a [serde_json::Value]),
    OwnedBlocks(Vec<serde_json::Value>),
    AnnotatedBlocks(
        #[serde(serialize_with = "serialize_annotated_blocks")] &'a [serde_json::Value],
    ),
}

fn serialize_annotated_blocks<S: serde::Serializer>(
    parts: &&[serde_json::Value],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let note = serde_json::json!({"type": "text", "text": instructions::USER_ANNOTATION});
    serializer.collect_seq(std::iter::once(&note).chain(parts.iter()))
}

/// Build the upstream request from the gateway's normalised format.
///
/// `upstream_model` is the part after the `<provider>/` prefix from the
/// Model entity (e.g. `"gpt-4o"`, not `"openai/gpt-4o"`).
pub fn build_request<'a>(
    req: &'a ChatFormat,
    upstream_model: &'a str,
    messages: &'a [OpenAiMessage<'a>],
    stream: bool,
) -> OpenAiRequest<'a> {
    OpenAiRequest {
        model: upstream_model,
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: req.max_tokens,
        max_completion_tokens: None,
        stream,
        stream_options: stream.then(|| stream_options_with_usage(req.extra.get("stream_options"))),
        extra: RequestExtra {
            fields: &req.extra,
            skip_stream_options: stream,
            skip_max_completion_tokens: false,
        },
    }
}

/// How an upstream Chat Completions endpoint represents developer
/// instructions. Canonical OpenAI receives the distinct `developer` role;
/// providers whose selected API contract does not define it are given the
/// broadly supported `system` role instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeveloperRoleMode {
    Preserve,
    MapToSystem,
}

pub fn messages_from(
    req: &ChatFormat,
    developer_role_mode: DeveloperRoleMode,
) -> Vec<OpenAiMessage<'_>> {
    encode_messages(
        req,
        developer_role_mode,
        false,
        MidConversationSystem::Preserve,
    )
}

/// Translate instructions with the policy of the model selected for this attempt.
pub fn messages_with_system_policy<'a>(
    req: &'a ChatFormat,
    developer_role_mode: DeveloperRoleMode,
    compact_text_instructions: bool,
    model: &Model,
) -> Vec<OpenAiMessage<'a>> {
    encode_messages(
        req,
        developer_role_mode,
        compact_text_instructions,
        model.mid_conversation_system.unwrap_or_default(),
    )
}

fn encode_messages(
    req: &ChatFormat,
    developer_role_mode: DeveloperRoleMode,
    compact_text_instructions: bool,
    policy: MidConversationSystem,
) -> Vec<OpenAiMessage<'_>> {
    if !req.translated_from_other_api {
        return req
            .messages
            .iter()
            .map(|message| message_from(message, developer_role_mode))
            .collect();
    }
    let (prefix, conversation) = instructions::split_leading(&req.messages);
    let mut messages = Vec::with_capacity(req.messages.len());
    let placed = prefix.iter().map(|message| (false, message)).chain(
        instructions::tool_results_first(conversation.iter().enumerate())
            .map(|(_, message)| (true, message)),
    );
    let mut tool_media: Vec<serde_json::Value> = Vec::new();
    for (mid_conversation, message) in placed {
        let is_tool_result = matches!(message.role, Role::Tool | Role::Function);
        if !is_tool_result {
            push_tool_media(&mut messages, &mut tool_media);
        }
        let mut wire = message_from(message, developer_role_mode);
        if is_tool_result {
            if let Some(text) = hoist_tool_media(message, &mut tool_media) {
                wire.content = Some(OpenAiContent::Text(Cow::Owned(text)));
            }
        }
        if mid_conversation
            && message.role.is_instruction()
            && policy == MidConversationSystem::AsUser
        {
            wire.content = Some(match wire.content {
                Some(OpenAiContent::Blocks(parts)) if has_non_text_part(parts) => {
                    OpenAiContent::AnnotatedBlocks(parts)
                }
                _ => {
                    let text = message.content_str();
                    if text.is_empty() {
                        continue;
                    }
                    OpenAiContent::Text(Cow::Owned(format!(
                        "{}{text}",
                        instructions::USER_ANNOTATION,
                    )))
                }
            });
            wire.role = "user";
        } else if compact_text_instructions
            && message.role.is_instruction()
            && matches!(wire.content.as_ref(), Some(OpenAiContent::Blocks(parts))
                if !has_non_text_part(parts))
        {
            wire.content = Some(OpenAiContent::Text(message.content_str()));
        }
        messages.push(wire);
    }
    push_tool_media(&mut messages, &mut tool_media);
    messages
}

/// A Chat Completions `tool` message carries text only, so a translated
/// tool result's image, file and audio parts move to `media`, to follow
/// the run of tool results in one user message. Returns the text the tool
/// message keeps, or `None` when the result carried no media.
fn hoist_tool_media(message: &ChatMessage, media: &mut Vec<serde_json::Value>) -> Option<String> {
    let blocks = message.content_blocks.as_deref()?;
    let is_media = |part: &serde_json::Value| {
        matches!(
            part["type"].as_str(),
            Some("image_url" | "file" | "input_audio")
        )
    };
    if !blocks.iter().any(is_media) {
        return None;
    }
    media.extend(blocks.iter().filter(|part| is_media(part)).cloned());
    let text = message.content_str().into_owned();
    Some(if text.is_empty() {
        TOOL_RESULT_MEDIA_PLACEHOLDER.to_string()
    } else {
        text
    })
}

/// The user message carrying the media the preceding tool results moved
/// out, led by a sentence marking them as tool output.
fn push_tool_media<'a>(messages: &mut Vec<OpenAiMessage<'a>>, media: &mut Vec<serde_json::Value>) {
    if media.is_empty() {
        return;
    }
    let mut content = Vec::with_capacity(media.len() + 1);
    content.push(serde_json::json!({"type": "text", "text": TOOL_RESULT_MEDIA_BOUNDARY}));
    content.append(media);
    messages.push(OpenAiMessage {
        role: "user",
        content: Some(OpenAiContent::OwnedBlocks(content)),
        name: None,
        tool_call_id: None,
        extra: Cow::Owned(serde_json::Map::new()),
    });
}

/// Whether `provider` names Mistral, whose assistant message is a closed
/// schema without `reasoning_content`
/// (<https://docs.mistral.ai/api/endpoint/chat>): a replayed one is refused.
pub fn is_mistral(provider: &str) -> bool {
    provider.trim().eq_ignore_ascii_case("mistral")
}

/// Drop the `reasoning_content` replayed on assistant turns, for an
/// upstream whose message schema has no such field, and with it a turn that
/// held nothing else.
pub fn drop_replayed_reasoning(messages: &mut Vec<OpenAiMessage<'_>>) {
    messages.retain_mut(|message| {
        if message.role != "assistant" || !message.extra.contains_key("reasoning_content") {
            return true;
        }
        message.extra.to_mut().shift_remove("reasoning_content");
        let has_content = match &message.content {
            None => false,
            Some(OpenAiContent::Text(text)) => !text.is_empty(),
            Some(OpenAiContent::Blocks(parts) | OpenAiContent::AnnotatedBlocks(parts)) => {
                !parts.is_empty()
            }
            Some(OpenAiContent::OwnedBlocks(parts)) => !parts.is_empty(),
        };
        has_content
            || message
                .extra
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|calls| !calls.is_empty())
    });
}

/// Give the tool calls of a history and their results ids in the form
/// Mistral takes.
pub fn mistral_tool_call_ids(messages: &mut [OpenAiMessage<'_>]) {
    use aisix_gateway::tool_calls::mistral_tool_call_id;
    for message in messages {
        if let Some(Cow::Owned(id)) = message.tool_call_id.as_deref().map(mistral_tool_call_id) {
            message.tool_call_id = Some(Cow::Owned(id));
        }
        let foreign = |call: &Value| {
            let id = call.get("id").and_then(Value::as_str);
            id.is_some_and(|id| matches!(mistral_tool_call_id(id), Cow::Owned(_)))
        };
        let calls = message.extra.get("tool_calls").and_then(Value::as_array);
        if !calls.is_some_and(|calls| calls.iter().any(foreign)) {
            continue;
        }
        let calls = message.extra.to_mut().get_mut("tool_calls");
        for call in calls.and_then(Value::as_array_mut).into_iter().flatten() {
            if let Some(id) = call.get("id").and_then(Value::as_str) {
                call["id"] = mistral_tool_call_id(id).into_owned().into();
            }
        }
    }
}

/// Inspect the body after request overrides. Chat compression preserves roles
/// and positions, and a retrieval continuation appends only calls and results.
pub fn translated_chat_has_mid_instruction(
    req: &ChatFormat,
    body: &Value,
    messages_field: Option<&str>,
) -> bool {
    req.translated_from_other_api
        && messages_field
            .and_then(|key| body.get(key))
            .and_then(Value::as_array)
            .is_some_and(|messages| {
                has_mid_instruction(messages.iter().map(|m| m["role"].as_str().unwrap_or("")))
            })
}

pub(crate) fn has_mid_instruction<'a>(roles: impl Iterator<Item = &'a str>) -> bool {
    let is_instruction = |role: &&str| matches!(*role, "system" | "developer");
    roles.skip_while(is_instruction).any(|r| is_instruction(&r))
}

pub use aisix_gateway::instructions::with_system_placement_hint;

fn has_non_text_part(parts: &[serde_json::Value]) -> bool {
    parts.iter().any(|part| part["type"] != "text")
}

/// The signed reasoning parts a restored turn holds, ahead of its own
/// content: the order the upstream returned them in. Parts the content
/// already carries are not repeated. `None` when the turn holds none; the
/// restore already dropped parts another provider key returned
/// ([`aisix_gateway::reasoning_envelope`]).
fn restored_reasoning_content(message: &ChatMessage) -> Option<OpenAiContent<'static>> {
    let own = message.content_blocks.as_deref().unwrap_or_default();
    let mut parts: Vec<serde_json::Value> = message
        .reasoning_blocks
        .iter()
        .filter_map(|item| match &item.block {
            aisix_gateway::reasoning_state::ReasoningBlock::Raw {
                wire: aisix_gateway::reasoning_state::RawWire::OpenAi,
                block,
            } if !own.contains(block) => Some(block.clone()),
            _ => None,
        })
        .collect();
    if parts.is_empty() {
        return None;
    }
    match (
        message.content_blocks.as_deref(),
        message.content.as_deref(),
    ) {
        (Some(blocks), _) => parts.extend(blocks.iter().cloned()),
        (None, Some(text)) if !text.is_empty() => {
            parts.push(serde_json::json!({"type": "text", "text": text}))
        }
        _ => {}
    }
    Some(OpenAiContent::OwnedBlocks(parts))
}

fn message_from(
    message: &ChatMessage,
    developer_role_mode: DeveloperRoleMode,
) -> OpenAiMessage<'_> {
    if let Some(content) = restored_reasoning_content(message) {
        return OpenAiMessage {
            role: role_str(message.role, developer_role_mode),
            content: Some(content),
            name: message.name.as_deref(),
            tool_call_id: message.tool_call_id.as_deref().map(Cow::Borrowed),
            extra: Cow::Borrowed(&message.extra),
        };
    }
    OpenAiMessage {
        role: role_str(message.role, developer_role_mode),
        content: match (
            message.content_blocks.as_deref(),
            message.content.as_deref(),
        ) {
            (Some(blocks), _) => Some(OpenAiContent::Blocks(blocks)),
            (None, Some(text)) => Some(OpenAiContent::Text(Cow::Borrowed(text))),
            (None, None) if message.role == Role::Assistant => None,
            (None, None) => Some(OpenAiContent::Text(Cow::Borrowed(""))),
        },
        name: message.name.as_deref(),
        tool_call_id: message.tool_call_id.as_deref().map(Cow::Borrowed),
        extra: Cow::Borrowed(&message.extra),
    }
}

fn role_str(role: Role, developer_role_mode: DeveloperRoleMode) -> &'static str {
    match role {
        Role::System => "system",
        Role::Developer if developer_role_mode == DeveloperRoleMode::Preserve => "developer",
        Role::Developer => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
        Role::Function => "function",
    }
}

fn role_from_str(s: &str) -> Role {
    match s {
        "system" => Role::System,
        "user" => Role::User,
        "tool" => Role::Tool,
        _ => Role::Assistant,
    }
}

/// `model` defaults to empty for the same reason as on
/// [`OpenAiStreamChunk`]: the caller-facing body names the model the caller
/// addressed, so the upstream's echo is never needed to answer.
#[derive(Debug, Deserialize)]
pub struct OpenAiResponse {
    /// Empty when missing or `null`, as Databricks and iFlytek Spark
    /// answer; the renderer then writes an id of its own.
    #[serde(default, deserialize_with = "null_as_default")]
    pub id: String,
    #[serde(default)]
    pub model: String,
    pub choices: Vec<OpenAiChoice>,
    #[serde(default)]
    pub usage: Option<OpenAiUsage>,
    /// The tier the upstream served the request on. Read as a raw value so
    /// a compatible server that puts something other than a string here
    /// cannot fail the whole response decode.
    #[serde(default)]
    pub service_tier: Option<serde_json::Value>,
    /// Every other top-level field, relayed to the caller as sent.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// An answer's other top-level fields as the caller gets them: the renderer
/// writes `object` and `created` of its own.
fn relayed_fields(
    mut extra: serde_json::Map<String, serde_json::Value>,
) -> serde_json::Map<String, serde_json::Value> {
    extra.retain(|key, _| !matches!(key.as_str(), "object" | "created"));
    extra
}

fn null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::deserialize(deserializer)?.unwrap_or_default())
}

/// The tier a top-level OpenAI-shape `service_tier` names, verbatim.
pub fn service_tier_of(raw: Option<&serde_json::Value>) -> Option<aisix_gateway::ServiceTier> {
    aisix_gateway::ServiceTier::openai(raw.and_then(|v| v.as_str()).map(str::to_owned))
}

fn served_tier(
    top_level: Option<&serde_json::Value>,
    usage: Option<&OpenAiUsage>,
) -> Option<aisix_gateway::ServiceTier> {
    service_tier_of(top_level)
        .or_else(|| service_tier_of(usage.and_then(|u| u.service_tier.as_ref())))
}

#[derive(Debug, Deserialize)]
pub struct OpenAiChoice {
    #[serde(default)]
    pub index: Option<u32>,
    pub message: OpenAiResponseMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub logprobs: Option<aisix_gateway::Logprobs>,
    /// Every other choice field, relayed to the caller as sent. `error` among
    /// them is the failure an aggregator (OpenRouter) reports when the
    /// provider behind it broke off, beside `finish_reason: "error"`.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// A message `content`: OpenAI's string, or the array of content parts
/// some compatible servers answer with.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum OpenAiResponseContent {
    Text(String),
    Parts(Vec<serde_json::Value>),
}

#[derive(Debug, Deserialize)]
pub struct OpenAiResponseMessage {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub content: Option<OpenAiResponseContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    /// DeepSeek-reasoner (and other reasoning models) return the
    /// chain-of-thought text at `message.reasoning_content` on the
    /// non-streaming path (#466). Without this field it was silently
    /// dropped at deserialization — the streaming path already
    /// surfaces it via `extract_reasoning_field`, but non-streaming
    /// had no capture. Forwarded to the client verbatim via
    /// `ChatMessage.extra` so OpenAI-SDK clients see
    /// `choices[0].message.reasoning_content`.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// OpenRouter (and some other OpenAI-compatible aggregators) put a
    /// reasoning model's chain-of-thought at `message.reasoning` —
    /// NOT the DeepSeek-canonical `message.reasoning_content` (#648).
    /// Captured here so `response_into_chat_response` can normalise it
    /// into the canonical `reasoning_content` slot; without this, an
    /// OpenRouter reasoning model that returns its whole answer as
    /// reasoning surfaces empty `content` AND empty `reasoning_content`
    /// to the customer. Default so non-OpenRouter upstreams (which omit
    /// the field) parse unaffected.
    #[serde(default)]
    pub reasoning: Option<String>,
    /// gpt-4o-audio chat models return generated audio at `message.audio`
    /// (`{ id, data, transcript, expires_at }`) when the request asks for the
    /// audio output modality (`modalities:["text","audio"]` + `audio:{…}`).
    /// Without modeling it here the field is dropped at deserialize — the same
    /// closed-struct gap that dropped `reasoning_content`/`reasoning` (#684,
    /// cf #466/#648). Captured as a raw value (we don't model the sub-shape:
    /// `id`/`data`/`transcript`/`expires_at`) and surfaced verbatim to the
    /// client via `ChatMessage.extra`. Default so non-audio upstreams (which
    /// omit the field) parse unaffected.
    #[serde(default)]
    pub audio: Option<serde_json::Value>,
    /// Every other message field (`refusal`, `annotations`, the legacy
    /// `function_call`, …), relayed to the caller as sent.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

// `#[serde(default)]` at the container level so an upstream that omits
// any token counter (OpenAI-compatible providers vary on which fields
// they return) deserializes instead of failing the whole response body
// decode with `502 upstream_decode_error` (#474). The prompt and
// completion counts stay `None` when omitted, apart from a reported `0`:
// only an omitted count is estimated.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OpenAiUsage {
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub total_tokens: u32,
    /// Present on responses that touched the prompt cache. Subset of
    /// `prompt_tokens`. Optional so older API versions / non-cached
    /// responses parse without the field.
    #[serde(default)]
    pub prompt_tokens_details: Option<OpenAiPromptDetails>,
    /// Present on responses from o1 / o3 reasoning models. Subset of
    /// `completion_tokens`.
    #[serde(default)]
    pub completion_tokens_details: Option<OpenAiCompletionDetails>,
    /// DeepSeek-native context-cache HIT count (#542). DeepSeek's
    /// OpenAI-compatible response puts the cache counters at the top
    /// level of `usage` (not nested under `prompt_tokens_details` like
    /// OpenAI). Optional so OpenAI / other compat upstreams parse
    /// without it.
    #[serde(default)]
    pub prompt_cache_hit_tokens: Option<u32>,
    /// DeepSeek-native context-cache MISS count (#542).
    #[serde(default)]
    pub prompt_cache_miss_tokens: Option<u32>,
    /// Where Mistral names the tier it served, which OpenAI puts beside
    /// `usage`.
    #[serde(default)]
    pub service_tier: Option<serde_json::Value>,
}

#[derive(Debug, Default, Deserialize)]
pub struct OpenAiPromptDetails {
    /// Tokens served from the prompt cache (50% of prompt rate).
    #[serde(default)]
    pub cached_tokens: Option<u32>,
    #[serde(default)]
    pub cache_write_tokens: Option<u32>,
    /// Qwen's name for `cache_write_tokens`. Its newer models send both,
    /// for the same tokens.
    #[serde(default)]
    pub cache_creation_input_tokens: Option<u32>,
    /// `cache_write_tokens` by cache retention (`ttl_30m_tokens` /
    /// `ttl_12h_tokens`). Kept as raw JSON so an unexpected shape costs only
    /// the split, never the usage it rides on.
    #[serde(default)]
    pub cache_write_tokens_details: Option<serde_json::Value>,
    /// Audio / image input tokens, as reported (audio-input models).
    #[serde(default)]
    pub audio_tokens: Option<u32>,
    #[serde(default)]
    pub image_tokens: Option<u32>,
    #[serde(default)]
    pub text_tokens: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
pub struct OpenAiCompletionDetails {
    /// o1/o3 reasoning tokens. Same rate as `completion_tokens`,
    /// surfaced separately so admins can see "of which N were
    /// reasoning" on the dashboard.
    #[serde(default)]
    pub reasoning_tokens: Option<u32>,
    /// Audio / image output tokens, as reported (audio-output models).
    #[serde(default)]
    pub audio_tokens: Option<u32>,
    #[serde(default)]
    pub image_tokens: Option<u32>,
    #[serde(default)]
    pub text_tokens: Option<u32>,
    /// Predicted Outputs: prediction tokens that did / did not appear in
    /// the completion.
    #[serde(default)]
    pub accepted_prediction_tokens: Option<u32>,
    #[serde(default)]
    pub rejected_prediction_tokens: Option<u32>,
}

pub fn response_into_chat_response(raw: OpenAiResponse) -> ChatResponse {
    response_into_chat_response_from(raw, "")
}

/// [`response_into_chat_response`] for an answer from `provider_key`: the
/// reasoning parts a signature covers are also kept, as sent, as each
/// message's reasoning state from that key. The parts stay in the content.
pub fn response_into_chat_response_from(raw: OpenAiResponse, provider_key: &str) -> ChatResponse {
    let origin = aisix_gateway::reasoning_state::ReasoningOrigin::new(
        aisix_gateway::reasoning_state::Publisher::Other,
        provider_key,
    );
    let mut choices = raw.choices.into_iter().enumerate().map(|(position, c)| {
        let mut choice = choice_into_chat_choice(position, c, provider_key);
        let message = &mut choice.message;
        message.reasoning_blocks = message
            .content_blocks
            .iter()
            .flatten()
            .filter(|part| {
                aisix_gateway::chat::reasoning_part_slots(part)
                    .iter()
                    .any(|slot| slot.signed)
            })
            .map(|part| {
                aisix_gateway::reasoning_state::ReasoningItem::raw(
                    origin.clone(),
                    aisix_gateway::reasoning_state::RawWire::OpenAi,
                    part.clone(),
                )
            })
            .collect();
        choice
    });
    let first = choices.next().unwrap_or_else(|| ChatChoice {
        index: 0,
        message: ChatMessage::assistant(""),
        finish_reason: FinishReason::Stop,
        logprobs: None,
        provider_fields: Default::default(),
    });
    let more_choices = choices.collect();

    let service_tier = served_tier(raw.service_tier.as_ref(), raw.usage.as_ref());
    let usage = raw.usage.map(into_usage).unwrap_or_default();

    ChatResponse {
        provider_fields: ProviderFields {
            response: relayed_fields(raw.extra),
            choice: first.provider_fields,
            no_choice: false,
        },
        id: raw.id,
        model: raw.model,
        message: first.message,
        finish_reason: first.finish_reason,
        logprobs: first.logprobs,
        more_choices,
        usage,
        service_tier,
    }
}

fn choice_into_chat_choice(position: usize, c: OpenAiChoice, provider_key: &str) -> ChatChoice {
    let mut extra = c.message.extra;
    let has_tool_calls = c.message.tool_calls.as_ref().is_some_and(|t| !t.is_empty());
    if let Some(mut tool_calls) = c.message.tool_calls {
        if !tool_calls.is_empty() {
            tool_calls.iter_mut().for_each(|call| {
                arguments_as_text(call);
                aisix_gateway::tool_calls::embed_google_thought_signature(call, provider_key)
            });
            extra.insert(
                "tool_calls".to_string(),
                serde_json::Value::Array(tool_calls),
            );
        }
    }
    if let Some(reasoning) =
        chat_reasoning_text(c.message.reasoning_content, c.message.reasoning, &extra)
    {
        extra.insert(
            "reasoning_content".to_string(),
            serde_json::Value::String(reasoning),
        );
    }
    // #684: surface gpt-4o-audio's generated audio. A null/absent audio
    // adds no field.
    if let Some(audio) = c.message.audio {
        if !audio.is_null() {
            extra.insert("audio".to_string(), audio);
        }
    }
    // #395: carry the upstream `string | null` through verbatim. A
    // tool_calls response returns `content: null`; collapsing it to `""`
    // is a divergence. An array of content parts is kept as the parts.
    let (content, content_blocks) = match c.message.content {
        Some(OpenAiResponseContent::Text(text)) => (Some(text), None),
        Some(OpenAiResponseContent::Parts(parts)) => (None, Some(parts)),
        None => (None, None),
    };
    let message = ChatMessage {
        reasoning_blocks: Vec::new(),
        role: role_from_str(&c.message.role),
        content,
        content_blocks,
        name: None,
        tool_call_id: None,
        extra,
    };
    ChatChoice {
        index: c.index.unwrap_or(position as u32),
        message,
        finish_reason: match aisix_gateway::choice_failure(
            c.finish_reason.as_deref(),
            c.extra.get("error"),
        ) {
            Some(error) => FinishReason::Failed(error),
            None => turn_finish_reason(c.finish_reason.as_deref(), has_tool_calls),
        },
        logprobs: c.logprobs,
        provider_fields: c.extra,
    }
}

/// Write a tool call's `arguments` as the JSON text every reader expects:
/// Mistral defines them as an object or a string.
fn arguments_as_text(call: &mut Value) {
    // Not `Value::pointer_mut`, which allocates for each step of the path: this
    // runs for every fragment of a streamed tool call.
    let arguments = call
        .get_mut("function")
        .and_then(|function| function.get_mut("arguments"));
    if let Some(arguments) = arguments {
        if arguments.is_object() {
            *arguments = Value::String(arguments.to_string());
        }
    }
}

fn chat_reasoning_text(
    reasoning_content: Option<String>,
    reasoning: Option<String>,
    extra: &serde_json::Map<String, serde_json::Value>,
) -> Option<String> {
    reasoning_content
        .filter(|s| !s.is_empty())
        .or_else(|| reasoning.filter(|s| !s.is_empty()))
        .or_else(|| {
            // Keep the original extension available to Chat Completions clients.
            extra
                .get("reasoning_text")
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
}

/// Reasoning tokens an upstream bills as output but leaves out of
/// `completion_tokens`, so that its own total exceeds the two counts.
///
/// xAI names them in `reasoning_tokens`. Gemini's OpenAI-compatible endpoint
/// names them nowhere, so the excess itself is the count — unless it is the
/// audio input, which Mistral also counts apart from `prompt_tokens`. An
/// upstream that reports a reasoning count of `0` has none.
fn reasoning_beside_completion(u: &OpenAiUsage) -> u32 {
    let (Some(prompt), Some(completion)) = (u.prompt_tokens, u.completion_tokens) else {
        return 0;
    };
    let excess = u
        .total_tokens
        .saturating_sub(prompt.saturating_add(completion));
    let audio_input = u
        .prompt_tokens_details
        .as_ref()
        .and_then(|d| d.audio_tokens);
    let reported = u
        .completion_tokens_details
        .as_ref()
        .and_then(|d| d.reasoning_tokens);
    match reported {
        Some(reasoning) if reasoning == excess => excess,
        None if audio_input != Some(excess) => excess,
        _ => 0,
    }
}

/// `usage` in the gateway's OpenAI accounting, where `completion_tokens`
/// includes the reasoning ([`reasoning_beside_completion`]). The record
/// takes the folded part back out
/// ([`UsageStats::reasoning_folded_into_completion`]).
pub fn into_usage(u: OpenAiUsage) -> UsageStats {
    let folded = reasoning_beside_completion(&u);
    let prompt = u.prompt_tokens_details.as_ref();
    let completion = u.completion_tokens_details.as_ref();
    let reasoning = completion.and_then(|d| d.reasoning_tokens);
    UsageStats {
        prompt_tokens: u.prompt_tokens.unwrap_or(0),
        completion_tokens: u.completion_tokens.unwrap_or(0).saturating_add(folded),
        reported: aisix_gateway::ReportedCounts {
            prompt: u.prompt_tokens.is_some(),
            completion: u.completion_tokens.is_some(),
        },
        total_tokens: u.total_tokens,
        // Normalize the cache-hit count into the canonical field for
        // ALL providers (#542): OpenAI nests it under
        // `prompt_tokens_details.cached_tokens`; DeepSeek puts it at the
        // top level as `prompt_cache_hit_tokens`. Prefer the OpenAI
        // nested form when present, else fall back to DeepSeek's native
        // field. This is what surfaces as `prompt_tokens_details.cached_tokens`
        // on the client response regardless of upstream.
        cached_prompt_tokens: prompt
            .and_then(|d| d.cached_tokens)
            // A *zeroed* nested detail must not mask a real native
            // count (PR #442 audit MEDIUM-1): a hybrid OpenAI-compat
            // proxy could send `prompt_tokens_details:{cached_tokens:0}`
            // alongside a non-zero top-level `prompt_cache_hit_tokens`.
            // Treat nested-zero as "no signal" so the native count
            // wins; a genuine nested non-zero still takes precedence.
            .filter(|&n| n > 0)
            .or(u.prompt_cache_hit_tokens)
            .unwrap_or(0),
        cache_write_tokens: prompt
            .and_then(|d| d.cache_write_tokens.or(d.cache_creation_input_tokens)),
        reasoning_tokens: reasoning.unwrap_or(folded),
        // OpenAI doesn't currently expose Anthropic-style cache
        // creation/read counters; leave at 0 (cp-api falls back to
        // prompt rate for unset cache counters).
        cache_creation_tokens: 0,
        cache_creation_ttl: aisix_gateway::CacheCreationTtl::from_openai_cache_write_details(
            prompt.and_then(|d| d.cache_write_tokens_details.as_ref()),
        ),
        cache_read_tokens: 0,
        // Preserve DeepSeek's native counters verbatim for passthrough
        // (#542) so a client reading the native field names still works,
        // alongside the normalized `cached_prompt_tokens` above. `None`
        // for non-DeepSeek upstreams → the renderer omits the fields.
        prompt_cache_hit_tokens: u.prompt_cache_hit_tokens,
        prompt_cache_miss_tokens: u.prompt_cache_miss_tokens,
        modality: aisix_gateway::ModalityTokens {
            prompt_audio_tokens: prompt.and_then(|d| d.audio_tokens),
            prompt_image_tokens: prompt.and_then(|d| d.image_tokens),
            completion_audio_tokens: completion.and_then(|d| d.audio_tokens),
            completion_image_tokens: completion.and_then(|d| d.image_tokens),
        },
        openai_details: aisix_gateway::OpenAiUsageDetails {
            cached_tokens_reported: prompt.is_some_and(|d| d.cached_tokens.is_some()),
            reasoning_tokens_reported: reasoning.is_some() || folded > 0,
            prompt_text_tokens: prompt.and_then(|d| d.text_tokens),
            completion_text_tokens: completion.and_then(|d| d.text_tokens),
            accepted_prediction_tokens: completion.and_then(|d| d.accepted_prediction_tokens),
            rejected_prediction_tokens: completion.and_then(|d| d.rejected_prediction_tokens),
        },
        // `total_tokens` decodes to 0 when the upstream omits it, which is
        // exactly "not reported".
        upstream_total_tokens: u.total_tokens,
        reasoning_folded_into_completion: folded,
    }
}

/// The finish reason of a turn that may have called tools. Some
/// OpenAI-compatible upstreams (Gemini's) end a tool-calling turn with the
/// generic `stop`; a client that runs tools on `tool_calls` (or on the
/// `tool_use` it maps to) would stop there instead. Any other terminal
/// reason is kept, since it says something `tool_calls` would hide.
fn turn_finish_reason(raw: Option<&str>, called_tools: bool) -> FinishReason {
    match finish_reason(raw) {
        FinishReason::Stop if called_tools => FinishReason::ToolCalls,
        other => other,
    }
}

/// The finish reason an upstream stated. Some OpenAI-compatible servers send
/// an empty string (StepFun), or the text `null`, on every chunk before the
/// last, which states none.
fn stated_finish_reason(raw: Option<&str>) -> Option<&str> {
    raw.filter(|r| !matches!(*r, "" | "null"))
}

fn finish_reason(raw: Option<&str>) -> FinishReason {
    match stated_finish_reason(raw) {
        Some("stop") | None => FinishReason::Stop,
        Some("length") => FinishReason::Length,
        Some("content_filter") => FinishReason::ContentFilter,
        Some("tool_calls") => FinishReason::ToolCalls,
        Some(other) => FinishReason::Other(other.to_string()),
    }
}

/// `model` defaults to empty: OpenAI-compatible servers and proxies in
/// front of them do not all repeat it on every chunk, and nothing
/// downstream needs it (the caller-facing body names the model the caller
/// addressed; an empty value only leaves the recorded provider model
/// version unset).
#[derive(Debug, Deserialize)]
#[serde(try_from = "RawStreamChunk")]
pub struct OpenAiStreamChunk {
    pub id: String,
    pub model: String,
    /// `None` when the key is absent: OpenAI sends such a chunk on
    /// audio-output streams, between the finish and the usage chunk.
    pub choices: Option<Vec<OpenAiStreamChoice>>,
    pub usage: Option<OpenAiUsage>,
    /// See [`OpenAiResponse::service_tier`].
    pub service_tier: Option<serde_json::Value>,
    /// See [`OpenAiResponse::extra`].
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Deserialize)]
struct RawStreamChunk {
    id: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    choices: Option<Vec<OpenAiStreamChoice>>,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
    #[serde(default)]
    service_tier: Option<serde_json::Value>,
    #[serde(default)]
    error: Option<serde_json::Value>,
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}

impl TryFrom<RawStreamChunk> for OpenAiStreamChunk {
    type Error = &'static str;

    /// A frame whose `error` reports a failure is the provider reporting it
    /// inside the stream, not a chunk — with or without `choices` (OpenRouter
    /// sends `"choices": []` beside it): it fails to parse, so the caller's
    /// in-band error capture takes it.
    fn try_from(raw: RawStreamChunk) -> Result<Self, Self::Error> {
        if raw
            .error
            .as_ref()
            .is_some_and(aisix_gateway::in_band_error_reported)
        {
            return Err("an in-band error frame, not a chunk");
        }
        Ok(Self {
            id: raw.id,
            model: raw.model,
            choices: raw.choices,
            usage: raw.usage,
            service_tier: raw.service_tier,
            extra: raw.extra,
        })
    }
}

#[derive(Debug, Deserialize)]
pub struct OpenAiStreamChoice {
    #[serde(default)]
    pub index: Option<u32>,
    #[serde(default)]
    pub delta: OpenAiStreamDelta,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub logprobs: Option<aisix_gateway::Logprobs>,
    /// See [`OpenAiChoice::extra`].
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Default, Deserialize)]
pub struct OpenAiStreamDelta {
    #[serde(default)]
    pub role: Option<String>,
    /// A string, or (from some compatible servers) an array of content
    /// parts, whose text and reasoning parts are relayed.
    #[serde(default)]
    pub content: Option<OpenAiResponseContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    /// Canonical reasoning slot — DeepSeek emits this directly; for
    /// upstreams that put their reasoning text at a different path
    /// (issue #302 §5 `response.reasoning_field`) the bridge runs
    /// [`extract_reasoning_field`](crate::overrides::extract_reasoning_field)
    /// over the parsed [`Value`] before the typed parse so the lifted
    /// string lands here.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// OpenRouter (and some OpenAI-compatible aggregators) stream the
    /// chain-of-thought at `delta.reasoning` — NOT the DeepSeek-canonical
    /// `delta.reasoning_content` (#502, streaming parity with the
    /// non-stream #648 fix). Normalised into the canonical
    /// `reasoning_content` slot in [`stream_chunk_into_chat_chunks`] with no
    /// per-key config required. Default so non-OpenRouter upstreams (which
    /// omit the field) parse unaffected.
    #[serde(default)]
    pub reasoning: Option<String>,
    /// Audio output models stream `delta.audio` (`id`, `transcript`,
    /// `data`, and a final `expires_at`); relayed as sent.
    #[serde(default)]
    pub audio: Option<serde_json::Value>,
    /// Every other delta field (`refusal`, the legacy `function_call`,
    /// `annotations`, …), relayed as sent.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Supplies the `index` a streamed tool-call delta omits.
///
/// Every consumer groups streamed tool-call fragments by `index`, but
/// Gemini's OpenAI-compatible endpoints (AI Studio and Vertex) send each
/// call whole in its own chunk with no `index` at all, so two parallel calls
/// would land on the same slot and have their arguments concatenated. A
/// delta without `index` that names a new call `id` opens the next slot; one
/// without an `id`, or repeating the current one, continues the current slot.
/// One indexer lives for exactly one upstream stream.
///
/// Each choice of a multi-choice stream numbers its calls on its own.
///
/// It also numbers the stream's signed reasoning parts, kept as reasoning
/// state from the provider key it was built for.
#[derive(Debug, Default)]
pub struct ToolCallIndexer {
    choices: std::collections::BTreeMap<u32, ChoiceToolCallIndexer>,
    provider_key: String,
}

impl ToolCallIndexer {
    /// The indexer of a stream answered by the provider key `provider_key`.
    pub fn for_provider_key(provider_key: &str) -> Self {
        Self {
            provider_key: provider_key.to_owned(),
            ..Self::default()
        }
    }

    fn choice(&mut self, index: u32) -> &mut ChoiceToolCallIndexer {
        self.choices.entry(index).or_default()
    }
}

#[derive(Debug, Default)]
struct ChoiceToolCallIndexer {
    next: u64,
    current: Option<(u64, Option<String>)>,
    reasoning_items: u32,
}

impl ChoiceToolCallIndexer {
    fn saw_tool_call(&self) -> bool {
        self.current.is_some()
    }

    fn fill(&mut self, tool_calls: &mut [serde_json::Value]) {
        for call in tool_calls {
            let Some(call) = call.as_object_mut() else {
                continue;
            };
            let id = call
                .get("id")
                .and_then(serde_json::Value::as_str)
                .filter(|id| !id.is_empty());
            let explicit = call.get("index").and_then(serde_json::Value::as_u64);
            let index = explicit.unwrap_or(match (&self.current, id) {
                (Some((current, _)), None) => *current,
                (Some((current, Some(current_id))), Some(id)) if current_id == id => *current,
                _ => self.next,
            });
            match &mut self.current {
                Some((current, current_id)) if *current == index => {
                    if let Some(id) = id.filter(|id| current_id.as_deref() != Some(*id)) {
                        *current_id = Some(id.to_owned());
                    }
                }
                _ => self.current = Some((index, id.map(str::to_owned))),
            }
            self.next = self.next.max(index + 1);
            if explicit.is_none() {
                call.insert("index".into(), index.into());
            }
        }
    }
}

/// The text and reasoning of one streamed choice, as the chunks that carry
/// them in order: each chunk holds an optional reasoning run followed by an
/// optional text run, which every renderer writes in that order.
///
/// A non-empty reasoning field wins over reasoning parts,
/// as it does on a non-streamed answer (`ChatMessage::reasoning_text`),
/// and leads the text. Reasoning parts are read through
/// [`aisix_gateway::chat::reasoning_part_text`]; a part-array delta with
/// neither text nor reasoning keeps relaying an empty `content`.
fn delta_runs(
    reasoning_field: Option<String>,
    content: Option<OpenAiResponseContent>,
) -> Vec<(Option<String>, Option<String>)> {
    let parts = match content {
        Some(OpenAiResponseContent::Parts(parts)) => parts,
        Some(OpenAiResponseContent::Text(text)) => return vec![(reasoning_field, Some(text))],
        None => return vec![(reasoning_field, None)],
    };
    let field_wins = reasoning_field.is_some();
    let mut runs: Vec<(Option<String>, Option<String>)> = vec![(reasoning_field, None)];
    for part in &parts {
        let (open_reasoning, open_text) = runs.last_mut().expect("seeded");
        if aisix_gateway::chat::is_reasoning_part(part) {
            if field_wins {
                continue;
            }
            let Some(text) = aisix_gateway::chat::reasoning_part_text(part) else {
                continue;
            };
            match (open_reasoning, open_text) {
                (Some(acc), None) => acc.push_str(&text),
                (slot @ None, None) => *slot = Some(text),
                (_, Some(_)) => runs.push((Some(text), None)),
            }
        } else if part.get("type").and_then(serde_json::Value::as_str) == Some("text") {
            if let Some(text) = part.get("text").and_then(serde_json::Value::as_str) {
                open_text.get_or_insert_with(String::new).push_str(text);
            }
        }
    }
    if runs.iter().all(|run| *run == (None, None)) {
        runs[0].1 = Some(String::new());
    }
    runs
}

/// The reasoning parts of a streamed part array that a signature covers
/// (on the part or on one of its entries).
fn signed_reasoning_parts(
    content: Option<&OpenAiResponseContent>,
) -> impl Iterator<Item = &serde_json::Value> {
    let parts = match content {
        Some(OpenAiResponseContent::Parts(parts)) => parts.as_slice(),
        _ => &[],
    };
    parts.iter().filter(|part| {
        aisix_gateway::chat::reasoning_part_slots(part)
            .iter()
            .any(|slot| slot.signed)
    })
}

/// One gateway chunk per choice the frame carries, each keyed by its
/// choice index; the frame's usage and top-level fields ride the last of them. A choice whose
/// part-array content interleaves text and reasoning is one chunk per
/// run, in order (see [`delta_runs`]). A frame with no choice is one chunk
/// with an empty delta. Empty for a frame with no `choices` key and no
/// usage, which carries nothing to relay.
pub fn stream_chunk_into_chat_chunks(
    mut raw: OpenAiStreamChunk,
    tool_call_indexer: &mut ToolCallIndexer,
) -> Vec<ChatChunk> {
    if raw.choices.is_none() && raw.usage.is_none() {
        return Vec::new();
    }
    let service_tier = served_tier(raw.service_tier.as_ref(), raw.usage.as_ref());
    let mut chunks: Vec<ChatChunk> = raw
        .choices
        .take()
        .unwrap_or_default()
        .into_iter()
        .enumerate()
        .flat_map(|(position, c)| {
            let choice_index = c.index.unwrap_or(position as u32);
            let origin = aisix_gateway::reasoning_state::ReasoningOrigin::new(
                aisix_gateway::reasoning_state::Publisher::Other,
                &tool_call_indexer.provider_key,
            );
            let indexer = tool_call_indexer.choice(choice_index);
            let reasoning_blocks = signed_reasoning_parts(c.delta.content.as_ref())
                .map(|part| {
                    let index = indexer.reasoning_items;
                    indexer.reasoning_items += 1;
                    aisix_gateway::reasoning_state::ReasoningDelta {
                        index,
                        item: aisix_gateway::reasoning_state::ReasoningItem::raw(
                            origin.clone(),
                            aisix_gateway::reasoning_state::RawWire::OpenAi,
                            part.clone(),
                        ),
                    }
                })
                .collect();
            let reasoning_field =
                chat_reasoning_text(c.delta.reasoning_content, c.delta.reasoning, &c.delta.extra);
            let mut chunks: Vec<ChatChunk> = delta_runs(reasoning_field, c.delta.content)
                .into_iter()
                .map(|(reasoning_content, content)| ChatChunk {
                    provider_fields: Default::default(),
                    id: raw.id.clone(),
                    model: raw.model.clone(),
                    choice_index,
                    delta: ChatDelta {
                        content,
                        reasoning_content,
                        ..ChatDelta::default()
                    },
                    finish_reason: None,
                    logprobs: None,
                    usage: None,
                    service_tier: service_tier.clone(),
                    accounting_usage: None,
                })
                .collect();
            // The role and the reasoning state open the choice's chunks;
            // everything else the delta carries closes them.
            chunks[0].delta.role = c.delta.role.as_deref().map(role_from_str);
            chunks[0].delta.reasoning_blocks = reasoning_blocks;
            let last = chunks.last_mut().expect("at least one run");
            last.delta.tool_calls = c.delta.tool_calls.map(|mut calls| {
                indexer.fill(&mut calls);
                calls.iter_mut().for_each(|call| {
                    arguments_as_text(call);
                    aisix_gateway::tool_calls::embed_google_thought_signature(
                        call,
                        origin.provider_key.as_deref().unwrap_or_default(),
                    )
                });
                calls
            });
            last.delta.audio = c.delta.audio.filter(|a| !a.is_null());
            last.delta.extra = c.delta.extra;
            last.finish_reason = stated_finish_reason(c.finish_reason.as_deref())
                .map(|r| turn_finish_reason(Some(r), indexer.saw_tool_call()));
            last.logprobs = c.logprobs;
            last.provider_fields.choice = c.extra;
            chunks
        })
        .collect();
    // A frame with no choice (an empty `choices`, or usage alone) is still
    // relayed as one chunk.
    if chunks.is_empty() {
        chunks.push(ChatChunk {
            provider_fields: ProviderFields {
                no_choice: true,
                ..Default::default()
            },
            id: raw.id,
            model: raw.model,
            choice_index: 0,
            delta: ChatDelta::default(),
            finish_reason: None,
            logprobs: None,
            usage: None,
            service_tier,
            accounting_usage: None,
        });
    }
    if let Some(last) = chunks.last_mut() {
        last.usage = raw.usage.map(into_usage);
        last.provider_fields.response = relayed_fields(raw.extra);
    }
    chunks
}

// ─── Embeddings wire types ────────────────────────────────────────────────────

/// `input` field shape on the OpenAI `/v1/embeddings` request. Per
/// OpenAI's spec (<https://platform.openai.com/docs/api-reference/embeddings/create>)
/// the field accepts either a single string or an array — the gateway
/// preserves whichever the caller sent, per `docs/api-proxy.md` §4.4
/// "both pass through" and #162.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum OpenAiEmbedInput<'a> {
    /// Single-string form. Used when the caller's request body had
    /// `input: "..."` (string), preserving the wire shape on the
    /// upstream side.
    Single(&'a str),
    /// Array form. Used when the caller's request body had
    /// `input: ["...", ...]` (array) OR when the `input_was_single`
    /// signal is missing (round-tripped requests).
    Multi(&'a [String]),
    /// Token ids, as the caller sent them.
    Tokens(&'a TokenInput),
}

/// Request body forwarded to OpenAI `/v1/embeddings`.
#[derive(Debug, Clone, Serialize)]
pub struct OpenAiEmbedRequest<'a> {
    pub model: &'a str,
    pub input: OpenAiEmbedInput<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_type: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_types: Option<&'a serde_json::Value>,
    /// The caller's other fields (`user`, …).
    #[serde(flatten)]
    pub extra: &'a serde_json::Map<String, serde_json::Value>,
}

/// One embedding object from OpenAI's response.
///
/// Issue #393: `embedding` is an `EmbeddingVector` (untagged enum
/// over `Vec<f32>` / `String`) so the deserializer accepts both
/// shapes OpenAI emits — `Vec<f32>` when the request carried
/// `encoding_format: "float"`, and base64 `String` when it carried
/// `encoding_format: "base64"` (the OpenAI SDK default). Pre-#393
/// this field was strict-typed `Vec<f32>` and every default-SDK
/// `embeddings.create({model, input})` call failed with
/// `502 upstream_decode_error` because the deserializer rejected
/// the string shape.
///
/// `index` is optional: Google AI Studio's OpenAI-compatible endpoint
/// serialises from proto3 and omits a zero `index`, so a single-input
/// response carries none. A missing one is filled from the item's position.
#[derive(Debug, Deserialize)]
pub struct OpenAiEmbeddingObject {
    #[serde(default)]
    pub index: Option<u32>,
    pub object: String,
    pub embedding: EmbeddingVector,
}

/// Usage block from OpenAI's embeddings response. `#[serde(default)]`
/// so a provider that returns only `total_tokens` (e.g. Jina) — or omits
/// usage fields entirely — still deserializes instead of failing with
/// `502 upstream_decode_error` (#474). The `Option` shape preserves that
/// absence for gateway-child telemetry, whose `usage_source` must not present
/// a gateway-defaulted zero as a provider-reported count.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OpenAiEmbedUsage {
    pub prompt_tokens: Option<u32>,
    pub total_tokens: Option<u32>,
}

/// Full response body from OpenAI `/v1/embeddings`.
#[derive(Debug, Deserialize)]
pub struct OpenAiEmbedResponse {
    pub object: String,
    /// Defaults to empty, as on [`OpenAiResponse`].
    #[serde(default)]
    pub model: String,
    pub data: Vec<OpenAiEmbeddingObject>,
    #[serde(default)]
    pub usage: Option<OpenAiEmbedUsage>,
}

pub fn embed_request_body<'a>(
    req: &'a EmbeddingRequest,
    upstream_model: &'a str,
) -> OpenAiEmbedRequest<'a> {
    // Per #162: the upstream wire shape mirrors what the caller sent
    // when feasible. Single-string callers get `input: "text"`;
    // array-form callers get `input: ["text", ...]`. The
    // `input_was_single` flag from EmbeddingRequest is the load-
    // bearing signal — without it, callers reading docs §4.4 ("both
    // pass through") got always-array on the upstream wire,
    // contradicting the published contract.
    //
    // Defensive fallback: if `input_was_single` is true but the vec
    // is empty or has more than one element, drop back to array
    // form (the single-string shape is undefined for those cases).
    let input = if let Some(tokens) = &req.token_input {
        OpenAiEmbedInput::Tokens(tokens)
    } else if req.input_was_single && req.input.len() == 1 {
        OpenAiEmbedInput::Single(&req.input[0])
    } else {
        OpenAiEmbedInput::Multi(&req.input)
    };
    OpenAiEmbedRequest {
        model: upstream_model,
        input,
        encoding_format: req.encoding_format.as_deref(),
        dimensions: req.dimensions,
        input_type: None,
        embedding_types: None,
        extra: &req.extra,
    }
}

pub fn embed_response_into(raw: OpenAiEmbedResponse) -> EmbeddingResponse {
    let OpenAiEmbedResponse {
        object,
        model,
        data,
        usage,
    } = raw;
    EmbeddingResponse {
        object,
        model,
        data: data
            .into_iter()
            .zip(0u32..)
            .map(|(e, position)| EmbeddingObject {
                index: e.index.unwrap_or(position),
                object: e.object,
                embedding: e.embedding,
            })
            .collect(),
        usage: embed_usage_into(usage),
    }
}

/// An OpenAI embeddings `usage` block as [`EmbeddingUsage`].
pub fn embed_usage_into(usage: Option<OpenAiEmbedUsage>) -> EmbeddingUsage {
    let usage = usage.unwrap_or_default();
    let source = if usage.prompt_tokens.is_some() && usage.total_tokens.is_some() {
        EmbeddingUsageSource::Reported
    } else {
        EmbeddingUsageSource::Unavailable
    };
    let total_tokens = usage.total_tokens.unwrap_or_default();
    EmbeddingUsage {
        prompt_tokens: usage.prompt_tokens.unwrap_or_default(),
        total_tokens,
        upstream_total_tokens: total_tokens,
        prompt_reported: usage.prompt_tokens.is_some(),
        total_reported: usage.total_tokens.is_some(),
        source,
    }
}

#[cfg(test)]
mod tests {
    fn first_chunk(raw: OpenAiStreamChunk, indexer: &mut ToolCallIndexer) -> Option<ChatChunk> {
        stream_chunk_into_chat_chunks(raw, indexer)
            .into_iter()
            .next()
    }

    use super::*;

    fn tool_with_parts(id: &str, parts: serde_json::Value) -> ChatMessage {
        let mut m = ChatMessage::tool("");
        m.content = None;
        m.content_blocks = Some(parts.as_array().unwrap().clone());
        m.tool_call_id = Some(id.into());
        m
    }

    fn media_tool_loop() -> ChatFormat {
        let mut call = ChatMessage::assistant("");
        call.content = None;
        call.extra.insert(
            "tool_calls".into(),
            serde_json::json!([
                {"id": "a", "type": "function", "function": {"name": "shot", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "shot", "arguments": "{}"}},
            ]),
        );
        ChatFormat::new(
            "m",
            vec![
                ChatMessage::user("what colour?"),
                call,
                tool_with_parts(
                    "a",
                    serde_json::json!([
                        {"type": "text", "text": "screenshot:"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR"}},
                    ]),
                ),
                tool_with_parts(
                    "b",
                    serde_json::json!([
                        {"type": "input_audio", "input_audio": {"data": "UklG", "format": "wav"}},
                    ]),
                ),
                ChatMessage::user("thanks"),
            ],
        )
    }

    #[test]
    fn translated_tool_media_follows_the_tool_run_in_one_user_message() {
        let mut req = media_tool_loop();
        req.translated_from_other_api = true;
        let wire = serde_json::to_value(messages_from(&req, DeveloperRoleMode::Preserve)).unwrap();
        assert_eq!(
            wire.as_array().unwrap()[2..],
            [
                serde_json::json!({"role": "tool", "tool_call_id": "a", "content": "screenshot:"}),
                serde_json::json!({"role": "tool", "tool_call_id": "b",
                                   "content": TOOL_RESULT_MEDIA_PLACEHOLDER}),
                serde_json::json!({"role": "user", "content": [
                    {"type": "text", "text": TOOL_RESULT_MEDIA_BOUNDARY},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR"}},
                    {"type": "input_audio", "input_audio": {"data": "UklG", "format": "wav"}},
                ]}),
                serde_json::json!({"role": "user", "content": "thanks"}),
            ]
        );
    }

    #[test]
    fn a_chat_request_forwards_tool_media_as_sent() {
        let req = media_tool_loop();
        let wire = serde_json::to_value(messages_from(&req, DeveloperRoleMode::Preserve)).unwrap();
        let wire = wire.as_array().unwrap();
        assert_eq!(wire.len(), 5);
        assert_eq!(
            wire[2]["content"],
            serde_json::json!([
                {"type": "text", "text": "screenshot:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR"}},
            ])
        );
    }

    #[test]
    fn usage_details_keep_reported_zeros_apart_from_absent_and_null() {
        let usage: OpenAiUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "total_tokens": 14,
            "prompt_tokens_details": {"cached_tokens": null, "text_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": null, "rejected_prediction_tokens": 0}
        }))
        .expect("a null detail counter decodes as unreported");
        let u = into_usage(usage);
        assert!(!u.openai_details.cached_tokens_reported);
        assert!(!u.openai_details.reasoning_tokens_reported);
        assert_eq!(u.openai_details.prompt_text_tokens, Some(0));
        assert_eq!(u.openai_details.rejected_prediction_tokens, Some(0));
        assert_eq!(u.openai_details.accepted_prediction_tokens, None);
    }

    /// Reasoning an upstream counts beside its completion joins it once;
    /// reasoning already inside it, and a difference that is not
    /// reasoning, leave it alone.
    #[test]
    fn reasoning_counted_beside_the_completion_joins_it() {
        for (usage, completion, reasoning, folded) in [
            // xAI: 32 + 9 + 94 == 135.
            (
                serde_json::json!({"prompt_tokens": 32, "completion_tokens": 9, "total_tokens": 135,
                    "completion_tokens_details": {"reasoning_tokens": 94}}),
                103,
                94,
                94,
            ),
            // Gemini's OpenAI-compatible endpoint names no reasoning count.
            (
                serde_json::json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 45}),
                35,
                30,
                30,
            ),
            // OpenAI: inside the completion.
            (
                serde_json::json!({"prompt_tokens": 10, "completion_tokens": 40, "total_tokens": 50,
                    "completion_tokens_details": {"reasoning_tokens": 30}}),
                40,
                30,
                0,
            ),
            // A difference the reported reasoning does not explain.
            (
                serde_json::json!({"prompt_tokens": 10, "completion_tokens": 40, "total_tokens": 60,
                    "completion_tokens_details": {"reasoning_tokens": 0}}),
                40,
                0,
                0,
            ),
            // Mistral: audio input counted apart from the prompt.
            (
                serde_json::json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 90,
                    "prompt_tokens_details": {"audio_tokens": 75}}),
                5,
                0,
                0,
            ),
            // No total: nothing says where the reasoning is.
            (
                serde_json::json!({"prompt_tokens": 10, "completion_tokens": 5,
                    "completion_tokens_details": {"reasoning_tokens": 30}}),
                5,
                30,
                0,
            ),
        ] {
            let u = into_usage(serde_json::from_value(usage.clone()).unwrap());
            assert_eq!(
                (
                    u.completion_tokens,
                    u.reasoning_tokens,
                    u.reasoning_folded_into_completion
                ),
                (completion, reasoning, folded),
                "{usage}"
            );
        }
    }

    #[test]
    fn messages_from_preserves_developer_role() {
        let req = ChatFormat::new(
            "gpt-4o",
            vec![
                ChatMessage::developer("Follow application instructions"),
                ChatMessage::user("hello"),
            ],
        );

        let messages = messages_from(&req, DeveloperRoleMode::Preserve);
        assert_eq!(messages[0].role, "developer");
        assert!(matches!(
            messages[0].content,
            Some(OpenAiContent::Text(Cow::Borrowed(
                "Follow application instructions"
            )))
        ));
        assert_eq!(messages[1].role, "user");
    }

    #[test]
    fn messages_from_maps_developer_to_system_for_compatible_upstreams() {
        let req = ChatFormat::new(
            "deepseek-chat",
            vec![
                ChatMessage::developer("Follow application instructions"),
                ChatMessage::user("hello"),
            ],
        );

        let messages = messages_from(&req, DeveloperRoleMode::MapToSystem);
        assert_eq!(messages[0].role, "system");
        assert!(matches!(
            messages[0].content,
            Some(OpenAiContent::Text(Cow::Borrowed(
                "Follow application instructions"
            )))
        ));
        assert_eq!(messages[1].role, "user");
    }

    #[test]
    fn cache_write_preserves_raw_values_and_presence() {
        for value in [Some(37), Some(0), None] {
            let mut details = serde_json::json!({"cached_tokens": 19});
            if let Some(value) = value {
                details["cache_write_tokens"] = value.into();
            }
            let wire: OpenAiUsage = serde_json::from_value(serde_json::json!({
                "prompt_tokens": 101,
                "completion_tokens": 11,
                "total_tokens": 112,
                "prompt_tokens_details": details,
            }))
            .unwrap();
            let usage = into_usage(wire);
            assert_eq!(usage.cache_write_tokens, value);
            assert_eq!(usage.prompt_tokens, 101);
            assert_eq!(usage.total_tokens, 112);
            assert_eq!(usage.cache_creation_tokens, 0);
            let serialized = serde_json::to_value(&usage).unwrap();
            assert_eq!(
                serialized.get("cache_write_tokens"),
                value.map(serde_json::Value::from).as_ref()
            );
        }
    }

    #[test]
    fn non_streaming_response_parses_into_chat_response() {
        let body = r#"{
            "id": "cmpl-1",
            "object": "chat.completion",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hi there"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert_eq!(out.id, "cmpl-1");
        assert_eq!(out.model, "gpt-4o");
        assert_eq!(out.message.role, Role::Assistant);
        assert_eq!(out.message.content_str(), "hi there");
        assert_eq!(out.finish_reason, FinishReason::Stop);
        assert_eq!(out.usage.total_tokens, 6);
        // No cache / reasoning details on this minimal response →
        // counters stay at 0 (cp-api falls back to standard rates).
        assert_eq!(out.usage.cached_prompt_tokens, 0);
        assert_eq!(out.usage.reasoning_tokens, 0);
    }

    #[test]
    fn response_with_tool_calls_propagates_to_message_extra() {
        let body = r#"{
            "id": "cmpl-tc",
            "object": "chat.completion",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "get_time", "arguments": "{\"tz\":\"UTC\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert_eq!(out.finish_reason, FinishReason::ToolCalls);
        // #395: upstream `content: null` must be carried through as
        // `None`, not collapsed to `Some("")`.
        assert_eq!(out.message.content, None);
        let tc = out
            .message
            .extra
            .get("tool_calls")
            .expect("tool_calls in extra")
            .as_array()
            .unwrap();
        assert_eq!(tc.len(), 1);
        assert_eq!(tc[0]["id"], "call_abc");
        assert_eq!(tc[0]["function"]["name"], "get_time");
    }

    #[test]
    fn cache_and_reasoning_details_populate_when_present() {
        // Verified shape from
        // https://platform.openai.com/docs/api-reference/chat/object#chat/object-usage
        // (prompt_tokens_details + completion_tokens_details).
        let body = r#"{
            "id": "cmpl-2",
            "object": "chat.completion",
            "model": "o1-2024-12-17",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 500,
                "total_tokens": 1500,
                "prompt_tokens_details": {"cached_tokens": 800},
                "completion_tokens_details": {"reasoning_tokens": 200}
            }
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert_eq!(out.usage.prompt_tokens, 1000);
        assert_eq!(out.usage.cached_prompt_tokens, 800);
        assert_eq!(out.usage.completion_tokens, 500);
        assert_eq!(out.usage.reasoning_tokens, 200);
        // OpenAI upstreams don't emit DeepSeek's native top-level cache
        // counters — they stay None so the renderer omits them (#542).
        assert_eq!(out.usage.prompt_cache_hit_tokens, None);
        assert_eq!(out.usage.prompt_cache_miss_tokens, None);
    }

    /// Issue #542: DeepSeek's OpenAI-compatible response carries the
    /// context-cache counters at the TOP LEVEL of `usage`
    /// (`prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`), not
    /// nested under `prompt_tokens_details` like OpenAI. The bridge
    /// must (a) NORMALIZE the hit count into the canonical
    /// `cached_prompt_tokens` so it surfaces as OpenAI-shape
    /// `prompt_tokens_details.cached_tokens`, AND (b) PRESERVE the
    /// native fields verbatim for passthrough. Mirrors the ecosystem's
    /// hybrid (DeepSeek-native + OpenAI-canonical both present).
    #[test]
    fn deepseek_native_cache_counters_normalize_and_passthrough() {
        // Verified shape from https://api-docs.deepseek.com — DeepSeek's
        // usage object adds prompt_cache_hit_tokens / prompt_cache_miss_tokens.
        let body = r#"{
            "id": "cmpl-ds",
            "object": "chat.completion",
            "model": "deepseek-chat",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 100,
                "total_tokens": 1100,
                "prompt_cache_hit_tokens": 768,
                "prompt_cache_miss_tokens": 232
            }
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        // (a) normalized into the canonical cache-hit field
        assert_eq!(
            out.usage.cached_prompt_tokens, 768,
            "DeepSeek prompt_cache_hit_tokens must normalize into cached_prompt_tokens",
        );
        // (b) native fields preserved verbatim for passthrough
        assert_eq!(out.usage.prompt_cache_hit_tokens, Some(768));
        assert_eq!(out.usage.prompt_cache_miss_tokens, Some(232));
    }

    /// Issue #466: DeepSeek-reasoner returns `reasoning_content` on the
    /// non-streaming `choices[0].message`. The bridge must capture it
    /// (it was silently dropped pre-fix — the response message struct
    /// had no field for it) and surface it via `ChatMessage.extra` so
    /// render.rs flattens it back onto `message.reasoning_content` for
    /// the SDK client.
    #[test]
    fn non_streaming_reasoning_content_surfaces_via_extra() {
        let body = r#"{
            "id": "cmpl-r1",
            "object": "chat.completion",
            "model": "deepseek-reasoner",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "The answer is 42.",
                    "reasoning_content": "Let me think step by step... 6 times 7 is 42."
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert_eq!(out.message.content_str(), "The answer is 42.");
        let reasoning = out
            .message
            .extra
            .get("reasoning_content")
            .expect("reasoning_content must be captured into message.extra (#466)")
            .as_str()
            .unwrap();
        assert_eq!(reasoning, "Let me think step by step... 6 times 7 is 42.");
    }

    /// Issue #466 (audit LOW): a reasoning model that also calls a
    /// tool returns BOTH `tool_calls` and `reasoning_content` on the
    /// same message. Both must land in `extra` under their own keys
    /// (independent inserts, no collision).
    #[test]
    fn non_streaming_tool_calls_and_reasoning_content_coexist() {
        let body = r#"{
            "id": "cmpl-r1-tool",
            "object": "chat.completion",
            "model": "deepseek-reasoner",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "I should call the time tool.",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_time", "arguments": "{}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 8, "total_tokens": 13}
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert!(
            out.message.extra.contains_key("tool_calls"),
            "tool_calls must be preserved alongside reasoning_content",
        );
        assert_eq!(
            out.message.extra["reasoning_content"],
            "I should call the time tool.",
        );
    }

    /// Issue #466 companion: a response WITHOUT reasoning_content (the
    /// common non-reasoning model case) must not add a spurious empty
    /// field to extra.
    #[test]
    fn non_streaming_without_reasoning_content_adds_no_extra_field() {
        let body = r#"{
            "id": "cmpl-plain",
            "object": "chat.completion",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert!(
            !out.message.extra.contains_key("reasoning_content"),
            "no reasoning_content field when upstream didn't send one",
        );
    }

    /// #684: gpt-4o-audio chat models return generated audio at
    /// `message.audio`. The non-stream path must surface it to the client via
    /// `extra` — without this it's dropped at deserialize and the customer
    /// gets a 200 with no audio despite requesting the audio modality. This is
    /// the discriminating guard: it FAILS against the pre-fix struct that did
    /// not model `audio`.
    #[test]
    fn non_streaming_audio_message_surfaces_to_extra() {
        let body = r#"{
            "id": "chatcmpl-audio",
            "object": "chat.completion",
            "model": "gpt-audio",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "audio": {
                        "id": "audio_abc",
                        "data": "UklGRiQAAABXQVZF",
                        "transcript": "Pineapple.",
                        "expires_at": 1234567890
                    }
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        let audio = out
            .message
            .extra
            .get("audio")
            .expect("gpt-4o-audio message.audio must be surfaced to the client (#684)");
        assert_eq!(audio["data"], "UklGRiQAAABXQVZF");
        assert_eq!(audio["transcript"], "Pineapple.");
        assert_eq!(audio["id"], "audio_abc");
    }

    /// #684 companion: a response WITHOUT audio (the common text-only case)
    /// must not add a spurious `audio` field.
    #[test]
    fn non_streaming_without_audio_adds_no_extra_field() {
        let body = r#"{
            "id": "chatcmpl-noaudio",
            "object": "chat.completion",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert!(
            !out.message.extra.contains_key("audio"),
            "no audio field when upstream didn't send one",
        );
    }

    /// #684 companion: an explicit `audio: null` must not add a noise field.
    #[test]
    fn non_streaming_null_audio_adds_no_extra_field() {
        let body = r#"{
            "id": "chatcmpl-nullaudio",
            "object": "chat.completion",
            "model": "gpt-audio",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hi", "audio": null},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert!(
            !out.message.extra.contains_key("audio"),
            "explicit null audio adds no field",
        );
    }

    /// #648: OpenRouter puts a reasoning model's chain-of-thought at
    /// `message.reasoning` (not the DeepSeek-canonical
    /// `message.reasoning_content`). The non-stream path must normalise it
    /// into the canonical `reasoning_content` slot, so an OpenRouter
    /// reasoning model that returns its whole answer as reasoning (empty
    /// `content`) does NOT reach the customer with both fields empty.
    #[test]
    fn non_streaming_openrouter_reasoning_normalises_to_reasoning_content() {
        let body = r#"{
            "id": "gen-or",
            "object": "chat.completion",
            "model": "z-ai/glm-4.6",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning": "Step 1: parse. Step 2: answer. The capital is Paris."
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 11, "completion_tokens": 230, "total_tokens": 241}
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        let reasoning = out
            .message
            .extra
            .get("reasoning_content")
            .expect("OpenRouter `message.reasoning` must normalise into canonical reasoning_content (#648)")
            .as_str()
            .unwrap();
        assert_eq!(
            reasoning,
            "Step 1: parse. Step 2: answer. The capital is Paris."
        );
    }

    /// #648: when an upstream sends BOTH the canonical `reasoning_content`
    /// AND OpenRouter's `reasoning`, the canonical field wins (no
    /// double-capture, no clobber).
    #[test]
    fn non_streaming_canonical_reasoning_content_takes_precedence_over_reasoning() {
        let body = r#"{
            "id": "gen-both",
            "object": "chat.completion",
            "model": "some-compat-model",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning_content": "canonical thoughts",
                    "reasoning": "aggregator thoughts",
                    "reasoning_text": "fallback thoughts"
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        let reasoning = out
            .message
            .extra
            .get("reasoning_content")
            .expect("reasoning_content must be present")
            .as_str()
            .unwrap();
        assert_eq!(
            reasoning, "canonical thoughts",
            "canonical reasoning_content must win over OpenRouter `reasoning`",
        );
    }

    /// #648: an EMPTY canonical `reasoning_content` ("") alongside a real
    /// OpenRouter `reasoning` must fall through to `reasoning` — the empty
    /// canonical must not be treated as "present and winning". This is the
    /// one branch with real precedence logic (`.filter(!empty).or(...)`), so
    /// it's the discriminating guard: it FAILS against the pre-fix
    /// canonical-only code (which ignored `reasoning` entirely).
    #[test]
    fn non_streaming_empty_canonical_falls_through_to_openrouter_reasoning() {
        let body = r#"{
            "id": "gen-fallthrough",
            "object": "chat.completion",
            "model": "z-ai/glm-4.6",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "",
                    "reasoning": "real openrouter thoughts",
                    "reasoning_text": "fallback thoughts"
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert_eq!(
            out.message
                .extra
                .get("reasoning_content")
                .expect("empty canonical reasoning_content must fall through to OpenRouter `reasoning` (#648)")
                .as_str()
                .unwrap(),
            "real openrouter thoughts",
        );
    }

    /// #648: an empty `reasoning` (alongside empty/absent reasoning_content)
    /// must NOT add a noise field — same skip-empty rule as #466.
    #[test]
    fn non_streaming_empty_reasoning_adds_no_extra_field() {
        let body = r#"{
            "id": "gen-empty",
            "object": "chat.completion",
            "model": "z-ai/glm-4.6",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hi", "reasoning": ""},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert!(
            !out.message.extra.contains_key("reasoning_content"),
            "empty `reasoning` must not add a reasoning_content field",
        );
    }

    /// PR #442 audit MEDIUM-1: a hybrid OpenAI-compat upstream that
    /// sends BOTH a nested `prompt_tokens_details.cached_tokens: 0`
    /// AND a non-zero top-level `prompt_cache_hit_tokens` must not let
    /// the zeroed nested detail mask the real native count. The
    /// normalized `cached_prompt_tokens` should take the native 700.
    #[test]
    fn zeroed_nested_cache_detail_does_not_mask_native_count() {
        let body = r#"{
            "id": "cmpl-hybrid",
            "object": "chat.completion",
            "model": "some-compat-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 10,
                "total_tokens": 1010,
                "prompt_tokens_details": {"cached_tokens": 0},
                "prompt_cache_hit_tokens": 700
            }
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert_eq!(
            out.usage.cached_prompt_tokens, 700,
            "zeroed nested cached_tokens must not mask the non-zero native count",
        );
        assert_eq!(out.usage.prompt_cache_hit_tokens, Some(700));
    }

    #[test]
    fn missing_finish_reason_defaults_to_stop() {
        let body = r#"{
            "id": "cmpl-x",
            "model": "gpt-4o",
            "choices": [{"message": {"role": "assistant", "content": "ok"}}]
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert_eq!(out.finish_reason, FinishReason::Stop);
        assert_eq!(out.usage, UsageStats::default());
    }

    #[test]
    fn unknown_finish_reason_lands_in_other() {
        let body = r#"{
            "id": "cmpl-y",
            "model": "gpt-4o",
            "choices": [{
                "message": {"role": "assistant", "content": ""},
                "finish_reason": "weird_reason"
            }]
        }"#;
        let raw: OpenAiResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert_eq!(
            out.finish_reason,
            FinishReason::Other("weird_reason".into())
        );
    }

    #[test]
    fn stream_chunk_maps_content_delta() {
        let body = r#"{
            "id": "cmpl-s",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "delta": {"content": "hel"},
                "finish_reason": null
            }]
        }"#;
        let raw: OpenAiStreamChunk = serde_json::from_str(body).unwrap();
        let chunk = first_chunk(raw, &mut ToolCallIndexer::default()).unwrap();
        assert_eq!(chunk.delta.content.as_deref(), Some("hel"));
        assert!(chunk.finish_reason.is_none());
    }

    /// Audio-output streams carry `delta.audio`, and OpenAI sends one
    /// chunk with no `choices` key between the finish and the usage chunk.
    #[test]
    fn stream_chunk_relays_audio_and_tolerates_a_chunk_without_choices() {
        let body = r#"{"id": "c", "choices": [{"index": 0,
            "delta": {"audio": {"id": "audio_1", "transcript": "Hel"}}}]}"#;
        let raw: OpenAiStreamChunk = serde_json::from_str(body).unwrap();
        let chunk = first_chunk(raw, &mut ToolCallIndexer::default()).unwrap();
        assert_eq!(
            chunk.delta.audio,
            Some(serde_json::json!({"id": "audio_1", "transcript": "Hel"}))
        );

        let body = r#"{"id": "c", "object": "chat.completion.chunk", "usage": null,
            "obfuscation": "x"}"#;
        let raw: OpenAiStreamChunk = serde_json::from_str(body).unwrap();
        assert!(first_chunk(raw, &mut ToolCallIndexer::default()).is_none());

        // The usage chunk has an empty `choices` and is kept.
        let body = r#"{"id": "c", "choices": [], "usage": {"prompt_tokens": 1,
            "completion_tokens": 2, "total_tokens": 3}}"#;
        let raw: OpenAiStreamChunk = serde_json::from_str(body).unwrap();
        assert!(
            first_chunk(raw, &mut ToolCallIndexer::default()).is_some_and(|c| c.usage.is_some())
        );
    }

    #[test]
    fn stream_chunk_terminal_emits_finish_reason() {
        let body = r#"{
            "id": "cmpl-s",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }]
        }"#;
        let raw: OpenAiStreamChunk = serde_json::from_str(body).unwrap();
        let chunk = first_chunk(raw, &mut ToolCallIndexer::default()).unwrap();
        assert_eq!(chunk.finish_reason, Some(FinishReason::Stop));
    }

    #[test]
    fn stream_chunk_with_tool_calls_propagates_to_delta() {
        let body = r#"{
            "id": "cmpl-t",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_abc",
                        "type": "function",
                        "function": { "name": "get_weather", "arguments": "" }
                    }]
                },
                "finish_reason": null
            }]
        }"#;
        let raw: OpenAiStreamChunk = serde_json::from_str(body).unwrap();
        let chunk = first_chunk(raw, &mut ToolCallIndexer::default()).unwrap();
        let tc = chunk.delta.tool_calls.expect("tool_calls in delta");
        assert_eq!(tc.len(), 1);
        assert_eq!(tc[0]["id"], "call_abc");
        assert_eq!(tc[0]["function"]["name"], "get_weather");
    }

    #[test]
    fn stream_chunk_canonical_reasoning_content_propagates() {
        let body = r#"{
            "id": "cmpl-r",
            "model": "deepseek-reasoner",
            "choices": [{
                "index": 0,
                "delta": {"reasoning_content": "thinking..."},
                "finish_reason": null
            }]
        }"#;
        let raw: OpenAiStreamChunk = serde_json::from_str(body).unwrap();
        let chunk = first_chunk(raw, &mut ToolCallIndexer::default()).unwrap();
        assert_eq!(
            chunk.delta.reasoning_content.as_deref(),
            Some("thinking...")
        );
    }

    #[test]
    fn stream_chunk_openrouter_reasoning_normalises_to_reasoning_content() {
        // OpenRouter streams the chain-of-thought at `delta.reasoning`, with
        // no per-key override configured. #502: it must surface in the
        // canonical `delta.reasoning_content` slot, matching non-stream #648.
        let body = r#"{
            "id": "cmpl-or",
            "model": "openrouter/some-reasoner",
            "choices": [{
                "index": 0,
                "delta": {"reasoning": "let me reason about this"},
                "finish_reason": null
            }]
        }"#;
        let raw: OpenAiStreamChunk = serde_json::from_str(body).unwrap();
        let chunk = first_chunk(raw, &mut ToolCallIndexer::default()).unwrap();
        assert_eq!(
            chunk.delta.reasoning_content.as_deref(),
            Some("let me reason about this")
        );
    }

    #[test]
    fn stream_chunk_canonical_reasoning_wins_over_openrouter_reasoning() {
        let body = r#"{
            "id": "cmpl-both",
            "model": "x",
            "choices": [{
                "index": 0,
                "delta": {"reasoning_content": "canonical", "reasoning": "legacy", "reasoning_text": "fallback"},
                "finish_reason": null
            }]
        }"#;
        let raw: OpenAiStreamChunk = serde_json::from_str(body).unwrap();
        let chunk = first_chunk(raw, &mut ToolCallIndexer::default()).unwrap();
        assert_eq!(chunk.delta.reasoning_content.as_deref(), Some("canonical"));
    }

    #[test]
    fn stream_chunk_empty_canonical_falls_through_to_openrouter_reasoning() {
        let body = r#"{
            "id": "cmpl-empty",
            "model": "x",
            "choices": [{
                "index": 0,
                "delta": {"reasoning_content": "", "reasoning": "legacy", "reasoning_text": "fallback"},
                "finish_reason": null
            }]
        }"#;
        let raw: OpenAiStreamChunk = serde_json::from_str(body).unwrap();
        let chunk = first_chunk(raw, &mut ToolCallIndexer::default()).unwrap();
        assert_eq!(chunk.delta.reasoning_content.as_deref(), Some("legacy"));
    }

    #[test]
    fn stream_chunk_without_reasoning_leaves_slot_empty() {
        let body = r#"{
            "id": "cmpl-none",
            "model": "x",
            "choices": [{
                "index": 0,
                "delta": {"content": "hi"},
                "finish_reason": null
            }]
        }"#;
        let raw: OpenAiStreamChunk = serde_json::from_str(body).unwrap();
        let chunk = first_chunk(raw, &mut ToolCallIndexer::default()).unwrap();
        assert!(chunk.delta.reasoning_content.is_none());
    }

    /// Reasoning content parts in a streamed delta reach the reasoning
    /// slot, in the order the upstream streamed them relative to the text:
    /// Mistral's `thinking` entries and Databricks' `reasoning` summary.
    #[test]
    fn stream_chunk_reasoning_parts_keep_their_order_with_text() {
        let raw = stream_chunk(serde_json::json!({
            "id": "c", "model": "m",
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": [{"type": "text", "text": "plan "}]},
                    {"type": "thinking", "thinking": [{"type": "text", "text": "more"}],
                     "signature": "sig"},
                    {"type": "text", "text": "Hello"},
                    {"type": "reasoning", "summary": [
                        {"type": "summary_text", "text": "after", "signature": "s2"}]},
                ]},
                "finish_reason": "stop",
                "logprobs": {"content": []}
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
        }));
        let chunks = stream_chunk_into_chat_chunks(raw, &mut ToolCallIndexer::default());
        let shape: Vec<_> = chunks
            .iter()
            .map(|c| {
                (
                    c.delta.role.is_some(),
                    c.delta.reasoning_content.as_deref(),
                    c.delta.content.as_deref(),
                    c.finish_reason.is_some(),
                    c.logprobs.is_some(),
                    c.usage.is_some(),
                )
            })
            .collect();
        assert_eq!(
            shape,
            vec![
                (true, Some("plan more"), Some("Hello"), false, false, false),
                (false, Some("after"), None, true, true, true),
            ]
        );
        assert!(chunks.iter().all(|c| c.choice_index == 0));
    }

    /// A streamed reasoning part a signature covers is kept, as sent, as
    /// reasoning state from the stream's provider key; its text still
    /// streams as reasoning. An unsigned part is not state.
    #[test]
    fn stream_chunk_keeps_signed_reasoning_parts_as_state() {
        let signed = serde_json::json!({"type": "thinking", "signature": "sig",
            "thinking": [{"type": "text", "text": "plan"}]});
        let entry_signed = serde_json::json!({"type": "reasoning",
            "summary": [{"type": "summary_text", "text": "more", "signature": "s2"}]});
        let unsigned = serde_json::json!({"type": "thinking",
            "thinking": [{"type": "text", "text": "loose"}]});
        let raw = stream_chunk(serde_json::json!({
            "id": "c", "model": "m",
            "choices": [{"index": 0, "delta": {"content": [
                signed.clone(), unsigned, entry_signed.clone(), {"type": "text", "text": "Hi"}
            ]}}]
        }));
        let mut indexer = ToolCallIndexer::for_provider_key("pk-7");
        let chunks = stream_chunk_into_chat_chunks(raw, &mut indexer);
        assert_eq!(
            chunks[0].delta.reasoning_content.as_deref(),
            Some("planloosemore")
        );
        let origin = aisix_gateway::reasoning_state::ReasoningOrigin::new(
            aisix_gateway::reasoning_state::Publisher::Other,
            "pk-7",
        );
        let state: Vec<_> = chunks
            .iter()
            .flat_map(|c| c.delta.reasoning_blocks.clone())
            .collect();
        let raw_item = |index, part| aisix_gateway::reasoning_state::ReasoningDelta {
            index,
            item: aisix_gateway::reasoning_state::ReasoningItem::raw(
                origin.clone(),
                aisix_gateway::reasoning_state::RawWire::OpenAi,
                part,
            ),
        };
        assert_eq!(state, vec![raw_item(0, signed), raw_item(1, entry_signed)]);
    }

    /// A delta whose parts carry neither text nor reasoning keeps relaying
    /// an empty content; a lone reasoning part is a reasoning chunk alone.
    #[test]
    fn stream_chunk_parts_without_text_and_a_lone_reasoning_part() {
        let delta = |content: serde_json::Value| {
            let raw = stream_chunk(serde_json::json!({
                "id": "c", "model": "m",
                "choices": [{"index": 0, "delta": {"content": content}}]
            }));
            stream_chunk_into_chat_chunks(raw, &mut ToolCallIndexer::default())
        };
        let empty = delta(serde_json::json!([{"type": "image_url", "image_url": {"url": "u"}}]));
        assert_eq!(empty.len(), 1);
        assert_eq!(empty[0].delta.content.as_deref(), Some(""));
        let lone = delta(serde_json::json!([
            {"type": "thinking", "thinking": [{"type": "text", "text": "why"}]}
        ]));
        assert_eq!(lone.len(), 1);
        assert_eq!(lone[0].delta.reasoning_content.as_deref(), Some("why"));
        assert_eq!(lone[0].delta.content, None);
    }

    /// A `reasoning_content` field wins over reasoning parts, as on a
    /// non-streamed answer, so a relay that mirrors one into the other is
    /// not relayed twice.
    #[test]
    fn stream_chunk_reasoning_field_wins_over_reasoning_parts() {
        let raw = stream_chunk(serde_json::json!({
            "id": "c", "model": "m",
            "choices": [{"index": 0, "delta": {
                "reasoning_content": "X",
                "content": [
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "X"}]},
                    {"type": "text", "text": "answer"}
                ]
            }}]
        }));
        let chunks = stream_chunk_into_chat_chunks(raw, &mut ToolCallIndexer::default());
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].delta.reasoning_content.as_deref(), Some("X"));
        assert_eq!(chunks[0].delta.content.as_deref(), Some("answer"));
    }

    #[test]
    fn build_request_sets_stream_flag_and_propagates_params() {
        let req = ChatFormat {
            translated_from_other_api: false,
            tool_output_turns: Vec::new(),
            failed_tool_results: Vec::new(),
            responses_store: None,
            responses_reasoning_summary: None,
            raw: None,
            gateway_strict_schema: false,
            top_k: None,
            thinking_budget_tokens: None,
            thoughts_requested: false,
            model: "my-model".into(),
            messages: vec![ChatMessage::user("hi")],
            temperature: Some(0.4),
            top_p: Some(0.9),
            max_tokens: Some(64),
            stream: None,
            extra: serde_json::Map::new(),
        };
        let msgs = messages_from(&req, DeveloperRoleMode::Preserve);
        let built = build_request(&req, "gpt-4o", &msgs, true);
        let json = serde_json::to_value(&built).unwrap();
        assert_eq!(json["model"], "gpt-4o");
        // Temperature is f32 → serialises with f64-ish precision.
        let t = json["temperature"].as_f64().unwrap();
        assert!((t - 0.4).abs() < 1e-6, "temperature was {t}");
        let p = json["top_p"].as_f64().unwrap();
        assert!((p - 0.9).abs() < 1e-6, "top_p was {p}");
        assert_eq!(json["max_tokens"], 64);
        assert_eq!(json["stream"], true);
        assert_eq!(json["messages"][0]["role"], "user");
        assert_eq!(json["messages"][0]["content"], "hi");
    }

    /// #790: streaming requests must ask the upstream for the terminal
    /// usage frame — without `stream_options.include_usage` an OpenAI
    /// upstream never sends usage and token telemetry records 0.
    #[test]
    fn build_request_injects_include_usage_on_streaming() {
        let req = ChatFormat {
            translated_from_other_api: false,
            tool_output_turns: Vec::new(),
            failed_tool_results: Vec::new(),
            responses_store: None,
            responses_reasoning_summary: None,
            raw: None,
            gateway_strict_schema: false,
            top_k: None,
            thinking_budget_tokens: None,
            thoughts_requested: false,
            model: "m".into(),
            messages: vec![ChatMessage::user("hi")],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: Some(true),
            extra: serde_json::Map::new(),
        };
        let msgs = messages_from(&req, DeveloperRoleMode::Preserve);
        let json = serde_json::to_value(build_request(&req, "gpt-4o", &msgs, true)).unwrap();
        assert_eq!(
            json["stream_options"],
            serde_json::json!({"include_usage": true})
        );
    }

    /// A client-supplied `stream_options` still asks the upstream for
    /// usage (AISIX-Cloud#2028): `include_usage` is forced to `true`, the
    /// object's other keys survive, a non-object is replaced, and the key
    /// reaches the wire exactly once.
    #[test]
    fn build_request_forces_include_usage_over_client_stream_options() {
        for (client, expected) in [
            (
                serde_json::json!({"include_usage": false, "continuous_usage_stats": true}),
                serde_json::json!({"include_usage": true, "continuous_usage_stats": true}),
            ),
            (
                serde_json::json!({}),
                serde_json::json!({"include_usage": true}),
            ),
            (
                serde_json::Value::Null,
                serde_json::json!({"include_usage": true}),
            ),
        ] {
            let mut extra = serde_json::Map::new();
            extra.insert("stream_options".into(), client.clone());
            let req = ChatFormat {
                translated_from_other_api: false,
                tool_output_turns: Vec::new(),
                failed_tool_results: Vec::new(),
                responses_store: None,
                responses_reasoning_summary: None,
                raw: None,
                gateway_strict_schema: false,
                top_k: None,
                thinking_budget_tokens: None,
                thoughts_requested: false,
                model: "m".into(),
                messages: vec![],
                temperature: None,
                top_p: None,
                max_tokens: None,
                stream: Some(true),
                extra,
            };
            let msgs = messages_from(&req, DeveloperRoleMode::Preserve);
            let raw = serde_json::to_string(&build_request(&req, "gpt-4o", &msgs, true)).unwrap();
            assert_eq!(raw.matches("stream_options").count(), 1, "client {client}");
            let json: serde_json::Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(json["stream_options"], expected, "client {client}");
        }
    }

    /// Non-streaming requests must not carry stream_options at all —
    /// OpenAI rejects it when `stream` is false.
    #[test]
    fn build_request_omits_stream_options_when_not_streaming() {
        let req = ChatFormat {
            translated_from_other_api: false,
            tool_output_turns: Vec::new(),
            failed_tool_results: Vec::new(),
            responses_store: None,
            responses_reasoning_summary: None,
            raw: None,
            gateway_strict_schema: false,
            top_k: None,
            thinking_budget_tokens: None,
            thoughts_requested: false,
            model: "m".into(),
            messages: vec![],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            extra: serde_json::Map::new(),
        };
        let msgs = messages_from(&req, DeveloperRoleMode::Preserve);
        let json = serde_json::to_value(build_request(&req, "gpt-4o", &msgs, false)).unwrap();
        assert!(json.get("stream_options").is_none());
    }

    #[test]
    fn extra_fields_flatten_into_request() {
        let mut extra = serde_json::Map::new();
        extra.insert("seed".into(), serde_json::json!(42));
        extra.insert("presence_penalty".into(), serde_json::json!(0.1));
        let req = ChatFormat {
            translated_from_other_api: false,
            tool_output_turns: Vec::new(),
            failed_tool_results: Vec::new(),
            responses_store: None,
            responses_reasoning_summary: None,
            raw: None,
            gateway_strict_schema: false,
            top_k: None,
            thinking_budget_tokens: None,
            thoughts_requested: false,
            model: "m".into(),
            messages: vec![],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            extra,
        };
        let msgs = messages_from(&req, DeveloperRoleMode::Preserve);
        let built = build_request(&req, "gpt-4o", &msgs, false);
        let json = serde_json::to_value(&built).unwrap();
        assert_eq!(json["seed"], 42);
        assert_eq!(json["presence_penalty"], 0.1);
    }

    #[test]
    fn an_extra_field_named_messages_never_stands_in_for_the_conversation() {
        let mut req = ChatFormat::new("m", vec![ChatMessage::user("hello")]);
        req.extra.insert(
            "messages".into(),
            serde_json::json!([{"role": "system", "content": "injected"}]),
        );
        let msgs = messages_from(&req, DeveloperRoleMode::Preserve);
        let raw = serde_json::to_string(&build_request(&req, "gpt-4o", &msgs, false)).unwrap();
        assert!(!raw.contains("injected"), "{raw}");
        assert_eq!(raw.matches("\"messages\"").count(), 1, "{raw}");
    }

    /// Regression for issue #110: assistant tool_calls / refusal /
    /// audio fields on incoming messages must round-trip verbatim into
    /// the upstream OpenAI request, otherwise conversation-history
    /// replay reaches OpenAI without the previous tool round and the
    /// response is wrong.
    #[test]
    fn assistant_tool_calls_round_trip_into_upstream_request() {
        let history_json = r#"[
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null,
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "w", "arguments": "{}"}}]},
            {"role": "tool", "content": "75F", "tool_call_id": "c1"},
            {"role": "user", "content": "tomorrow?"}
        ]"#;
        let messages: Vec<ChatMessage> = serde_json::from_str(history_json).unwrap();
        let req = ChatFormat {
            translated_from_other_api: false,
            tool_output_turns: Vec::new(),
            failed_tool_results: Vec::new(),
            responses_store: None,
            responses_reasoning_summary: None,
            raw: None,
            gateway_strict_schema: false,
            top_k: None,
            thinking_budget_tokens: None,
            thoughts_requested: false,
            model: "my-model".into(),
            messages,
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            extra: serde_json::Map::new(),
        };
        let msgs = messages_from(&req, DeveloperRoleMode::Preserve);
        let built = build_request(&req, "gpt-4o", &msgs, false);
        let json = serde_json::to_value(&built).unwrap();
        let assistant = &json["messages"][1];
        // tool_calls preserved verbatim from input → upstream.
        let tool_calls = assistant["tool_calls"].as_array().expect(
            "assistant message to upstream OpenAI is missing tool_calls — \
             history replay would silently lose the previous tool round",
        );
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0]["id"], "c1");
        assert_eq!(tool_calls[0]["function"]["name"], "w");
        // tool message's tool_call_id reaches upstream.
        let tool_msg = &json["messages"][2];
        assert_eq!(tool_msg["tool_call_id"], "c1");
        assert_eq!(tool_msg["role"], "tool");
    }

    fn stream_chunk(json: serde_json::Value) -> OpenAiStreamChunk {
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn the_served_service_tier_is_read_verbatim() {
        use aisix_gateway::ServiceTier;
        let resp = |tier: serde_json::Value| {
            let raw: OpenAiResponse = serde_json::from_value(serde_json::json!({
                "id": "x", "choices": [], "service_tier": tier
            }))
            .unwrap();
            response_into_chat_response(raw).service_tier
        };
        assert_eq!(
            resp("ultrafast".into()),
            Some(ServiceTier::OpenAi("ultrafast".into()))
        );
        assert_eq!(resp(serde_json::Value::Null), None);
        assert_eq!(resp("".into()), None);
        // A compatible server's odd value is ignored, not a decode failure.
        assert_eq!(resp(7.into()), None);

        let chunk = stream_chunk(serde_json::json!({
            "id": "x", "choices": [], "service_tier": "flex"
        }));
        assert_eq!(
            first_chunk(chunk, &mut ToolCallIndexer::default())
                .unwrap()
                .service_tier,
            Some(ServiceTier::OpenAi("flex".into()))
        );
        // Mistral names the tier inside `usage`.
        let raw: OpenAiResponse = serde_json::from_value(serde_json::json!({
            "id": "x", "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2,
                "service_tier": "flex"}
        }))
        .unwrap();
        assert_eq!(
            response_into_chat_response(raw).service_tier,
            Some(ServiceTier::OpenAi("flex".into()))
        );
        let chunk = stream_chunk(serde_json::json!({"id": "x", "choices": []}));
        assert_eq!(
            first_chunk(chunk, &mut ToolCallIndexer::default())
                .unwrap()
                .service_tier,
            None
        );
    }

    #[test]
    fn a_streamed_turn_that_called_tools_finishes_as_tool_calls() {
        let mut indexer = ToolCallIndexer::default();
        let call = stream_chunk(serde_json::json!({"id": "x", "choices": [{"delta": {
            "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "{}"}}]
        }}]}));
        assert_eq!(first_chunk(call, &mut indexer).unwrap().finish_reason, None);
        let end = |reason: &str| {
            stream_chunk(serde_json::json!({"id": "x", "choices": [
                {"delta": {}, "finish_reason": reason}
            ]}))
        };
        assert_eq!(
            first_chunk(end("stop"), &mut indexer)
                .unwrap()
                .finish_reason,
            Some(FinishReason::ToolCalls)
        );
        assert_eq!(
            first_chunk(end("length"), &mut indexer)
                .unwrap()
                .finish_reason,
            Some(FinishReason::Length)
        );
        assert_eq!(
            first_chunk(end("stop"), &mut ToolCallIndexer::default())
                .unwrap()
                .finish_reason,
            Some(FinishReason::Stop)
        );
    }

    #[test]
    fn tool_call_arguments_sent_as_an_object_become_text() {
        for (sent, want) in [
            (serde_json::json!({"city": "Bern"}), r#"{"city":"Bern"}"#),
            (serde_json::json!("{\"city\": "), "{\"city\": "),
        ] {
            let chunk = stream_chunk(serde_json::json!({"id": "x", "choices": [{"delta": {
                "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": sent}}]
            }}]}));
            let chunk = first_chunk(chunk, &mut ToolCallIndexer::default()).unwrap();
            let calls = chunk.delta.tool_calls.unwrap();
            assert_eq!(calls[0]["function"]["arguments"], want);
        }
        for odd in [
            serde_json::json!({"id": "a"}),
            serde_json::json!({"function": null}),
            serde_json::json!({"function": [{"arguments": {}}]}),
            serde_json::json!({"function": "arguments"}),
            serde_json::json!(["function"]),
        ] {
            let mut read = odd.clone();
            arguments_as_text(&mut read);
            assert_eq!(read, odd);
        }
    }

    #[test]
    fn a_response_that_called_tools_finishes_as_tool_calls() {
        let response = |finish: &str, tool_calls: serde_json::Value| {
            let raw: OpenAiResponse = serde_json::from_value(serde_json::json!({
                "id": "x", "model": "m",
                "choices": [{"message": {"role": "assistant", "content": null,
                    "tool_calls": tool_calls}, "finish_reason": finish}]
            }))
            .unwrap();
            response_into_chat_response(raw).finish_reason
        };
        let calls = serde_json::json!([{"id": "a", "type": "function",
            "function": {"name": "f", "arguments": "{}"}}]);
        assert_eq!(response("stop", calls.clone()), FinishReason::ToolCalls);
        assert_eq!(response("length", calls), FinishReason::Length);
        assert_eq!(response("stop", serde_json::json!([])), FinishReason::Stop);
    }

    #[test]
    fn tool_call_indexer_separates_calls_by_id_and_keeps_fragments_together() {
        let mut indexer = ToolCallIndexer::default();
        let mut indices = |calls: serde_json::Value| {
            let mut calls = calls.as_array().unwrap().clone();
            indexer.choice(0).fill(&mut calls);
            calls
                .iter()
                .map(|c| c["index"].as_u64().unwrap())
                .collect::<Vec<_>>()
        };
        // Gemini: each call whole, its own id, no index.
        assert_eq!(
            indices(serde_json::json!([{"id": "a", "function": {"arguments": "{}"}}])),
            [0]
        );
        assert_eq!(
            indices(serde_json::json!([{"id": "b", "function": {"arguments": "{}"}}])),
            [1]
        );
        // A fragment without an id, or repeating the current id, continues the call.
        assert_eq!(
            indices(serde_json::json!([{"function": {"arguments": "x"}}])),
            [1]
        );
        assert_eq!(
            indices(serde_json::json!([{"id": "b", "function": {"arguments": "y"}}])),
            [1]
        );
        // Two new calls in one chunk.
        assert_eq!(
            indices(serde_json::json!([{"id": "c"}, {"id": "d"}])),
            [2, 3]
        );
        // An explicit index is kept and moves the next free slot past it.
        assert_eq!(indices(serde_json::json!([{"index": 7, "id": "e"}])), [7]);
        assert_eq!(
            indices(serde_json::json!([{"function": {"arguments": "z"}}])),
            [7]
        );
        assert_eq!(indices(serde_json::json!([{"id": "f"}])), [8]);
    }

    /// Issue #393: OpenAI's embeddings response carries `embedding` as
    /// either a JSON array (when the request set
    /// `encoding_format: "float"`) OR a base64 string (when the
    /// request set `encoding_format: "base64"`, which is the OpenAI
    /// SDK default). Pre-fix the deserializer rejected the string
    /// shape with `error decoding response body` → 502.
    #[test]
    fn embeddings_response_accepts_float_array() {
        let body = r#"{
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [{
                "index": 0,
                "object": "embedding",
                "embedding": [0.1, -0.2, 0.3]
            }],
            "usage": { "prompt_tokens": 1, "total_tokens": 1 }
        }"#;
        let raw: OpenAiEmbedResponse =
            serde_json::from_str(body).expect("float-array embedding must deserialize");
        let resp = embed_response_into(raw);
        assert_eq!(resp.data.len(), 1);
        assert_eq!(resp.usage.source, EmbeddingUsageSource::Reported);
        match &resp.data[0].embedding {
            EmbeddingVector::Float(v) => {
                assert_eq!(v.len(), 3);
                assert!((v[0] - 0.1).abs() < 1e-6);
            }
            EmbeddingVector::Base64(_) => {
                panic!("float request must deserialize as EmbeddingVector::Float")
            }
        }
    }

    #[test]
    fn embeddings_response_tolerates_missing_prompt_tokens_474() {
        // Jina's /v1/embeddings returns `usage.total_tokens` only,
        // omitting `prompt_tokens`. Pre-#474 the required field made the
        // whole body fail to deserialize -> `502 upstream_decode_error`.
        let body = r#"{
            "object": "list",
            "model": "jina-embeddings-v5-text-small",
            "data": [{
                "index": 0,
                "object": "embedding",
                "embedding": [0.1]
            }],
            "usage": { "total_tokens": 6 }
        }"#;
        let raw: OpenAiEmbedResponse =
            serde_json::from_str(body).expect("embeddings without prompt_tokens must deserialize");
        let resp = embed_response_into(raw);
        assert_eq!(resp.usage.prompt_tokens, 0);
        assert_eq!(resp.usage.total_tokens, 6);
        assert_eq!(resp.usage.source, EmbeddingUsageSource::Unavailable);
    }

    #[test]
    fn embeddings_response_marks_absent_usage_unavailable() {
        let body = r#"{
            "object": "list",
            "model": "usage-less-embedder",
            "data": [{
                "index": 0,
                "object": "embedding",
                "embedding": [0.1]
            }]
        }"#;
        let raw: OpenAiEmbedResponse =
            serde_json::from_str(body).expect("embedding without usage must deserialize");
        let resp = embed_response_into(raw);
        assert_eq!(resp.usage.prompt_tokens, 0);
        assert_eq!(resp.usage.total_tokens, 0);
        assert_eq!(resp.usage.source, EmbeddingUsageSource::Unavailable);
    }

    #[test]
    fn chat_response_tolerates_partial_usage_474() {
        // Same bug class as embeddings: a chat usage object missing some
        // counters must not fail the response decode.
        let body = r#"{
            "id": "x",
            "object": "chat.completion",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop"
            }],
            "usage": { "total_tokens": 3 }
        }"#;
        let raw: OpenAiResponse =
            serde_json::from_str(body).expect("chat with partial usage must deserialize");
        let out = response_into_chat_response(raw);
        assert_eq!(out.usage.prompt_tokens, 0);
        assert_eq!(out.usage.completion_tokens, 0);
        assert_eq!(out.usage.total_tokens, 3);
    }

    #[test]
    fn embeddings_response_accepts_base64_string() {
        // OpenAI returns base64 as a quoted JSON string. Pre-#393
        // this was the bug — `Vec<f32>` deserializer rejected the
        // string shape with `error decoding response body`.
        let body = r#"{
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [{
                "index": 0,
                "object": "embedding",
                "embedding": "ZAAAANSAAAA="
            }],
            "usage": { "prompt_tokens": 1, "total_tokens": 1 }
        }"#;
        let raw: OpenAiEmbedResponse =
            serde_json::from_str(body).expect("base64-string embedding must deserialize");
        let resp = embed_response_into(raw);
        assert_eq!(resp.data.len(), 1);
        match &resp.data[0].embedding {
            EmbeddingVector::Base64(s) => assert_eq!(s, "ZAAAANSAAAA="),
            EmbeddingVector::Float(_) => {
                panic!("base64 string must deserialize as EmbeddingVector::Base64")
            }
        }
    }

    #[test]
    fn embeddings_response_serializes_back_to_same_shape() {
        // The pass-through contract: the JSON serialization of the
        // gateway-internal EmbeddingObject MUST emit the same shape
        // the upstream returned. Float → array, base64 → string. An
        // SDK that asked for base64 sees a base64 string in the
        // gateway's response; an SDK that asked for float sees an
        // array. No format translation.
        let float_obj = EmbeddingObject {
            index: 0,
            object: "embedding".to_string(),
            embedding: EmbeddingVector::Float(vec![0.1, -0.2, 0.3]),
        };
        let s = serde_json::to_string(&float_obj).unwrap();
        assert!(
            s.contains(r#""embedding":[0.1,-0.2,0.3]"#),
            "float must serialize as JSON array; got {s}"
        );

        let b64_obj = EmbeddingObject {
            index: 0,
            object: "embedding".to_string(),
            embedding: EmbeddingVector::Base64("ZAAAANSAAAA=".to_string()),
        };
        let s = serde_json::to_string(&b64_obj).unwrap();
        assert!(
            s.contains(r#""embedding":"ZAAAANSAAAA=""#),
            "base64 must serialize as JSON string; got {s}"
        );
    }

    #[test]
    fn qwens_cache_write_count_is_read_once() {
        let written = |details: serde_json::Value| {
            let usage: OpenAiUsage = serde_json::from_value(serde_json::json!({
                "prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10,
                "prompt_tokens_details": details,
            }))
            .unwrap();
            into_usage(usage).cache_write_tokens
        };
        assert_eq!(
            written(serde_json::json!({"cache_creation_input_tokens": 5})),
            Some(5)
        );
        assert_eq!(
            written(serde_json::json!({"cache_creation_input_tokens": 5, "cache_write_tokens": 5})),
            Some(5)
        );
    }

    #[test]
    fn mistral_gets_ids_it_takes_and_each_result_still_names_its_call() {
        let req: ChatFormat = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "toolu_01ABCdef", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "abcDEF123", "type": "function", "function": {"name": "g", "arguments": "{}"}},
                ]},
                {"role": "tool", "tool_call_id": "toolu_01ABCdef", "content": "a"},
                {"role": "tool", "tool_call_id": "abcDEF123", "content": "b"},
            ],
        }))
        .unwrap();
        let mut messages = messages_from(&req, DeveloperRoleMode::Preserve);
        mistral_tool_call_ids(&mut messages);
        let sent = serde_json::to_value(&messages).unwrap();
        let id = sent[0]["tool_calls"][0]["id"].as_str().unwrap();
        assert!(
            id.len() == 9 && id.bytes().all(|b| b.is_ascii_alphanumeric()),
            "{id}"
        );
        assert_eq!(sent[1]["tool_call_id"], id);
        assert_eq!(sent[0]["tool_calls"][1]["id"], "abcDEF123");
        assert_eq!(sent[2]["tool_call_id"], "abcDEF123");
    }
}
