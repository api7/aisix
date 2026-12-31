//! Anthropic `/v1/messages` wire shapes.
//!
//! Reference: <https://docs.anthropic.com/en/api/messages>
//!
//! Key differences from OpenAI that this module handles:
//!
//! - Leading instructions go in the top-level `system` field. Later
//!   instructions keep their place in `messages`, with the role chosen
//!   for the target Claude model and conversation position.
//! - Tool results become content blocks in user turns.
//! - Content is an array of blocks — we emit a single `{"type":"text",…}`
//!   block per message (typed caller blocks forward their text blocks
//!   verbatim) and read the concatenation of text blocks on the way back.
//! - `max_tokens` is required by Anthropic. We default to a safe ceiling
//!   when the client didn't set one, but log the fallback so operators
//!   can tune the default if desired.
//! - Streaming events are typed (`message_start`, `content_block_delta`,
//!   …). We only emit a `ChatChunk` when a delta carries content or a
//!   stop reason — other events just advance internal state.

use std::borrow::Cow;

use aisix_core::models::{MidConversationSystem, Model};
use aisix_core::MappedEffort;
use aisix_gateway::chat::{blocks_text, TextJoin};
use aisix_gateway::content_part::{
    display_uri, parse_part, part_error, ContentPart, Media, MediaKind, MediaSource,
};
use aisix_gateway::reasoning_envelope::{is_envelope, CarriedFields, EnvelopeKey, TurnState};
use aisix_gateway::reasoning_state::{
    Publisher, RawWire, ReasoningBlock, ReasoningDelta, ReasoningItem, ReasoningOrigin,
};
use aisix_gateway::structured_output::{
    apply_schema_limits, json_schema_from_response_format, seal_object_schemas,
    ANTHROPIC_SCHEMA_LIMITS,
};
use aisix_gateway::tool_calls::claude_tool_call_id;
use aisix_gateway::{instructions, media_fetch::FetchedMedia};
use aisix_gateway::{
    BridgeError, CacheCreationTtl, ChatChunk, ChatDelta, ChatFormat, ChatMessage, ChatResponse,
    FinishReason, Role, ServiceTier, UsageStats,
};
use serde::{Deserialize, Serialize};

/// Anthropic requires a non-zero `max_tokens`. Clients that omit it get
/// this ceiling — generous enough to cover normal completions, conservative
/// enough that a runaway prompt doesn't burn tokens silently.
pub const DEFAULT_MAX_TOKENS: u32 = 4096;

/// The top-level `system` field — Anthropic accepts a plain string or an
/// array of text content blocks, documented as equivalent shapes
/// (<https://docs.anthropic.com/en/api/messages#parameter-system>).
///
/// The gateway emits the string form whenever every system message came
/// in as plain text (byte-identical to what it has always sent), and
/// switches to the block-array form only when a caller's system message
/// itself carried typed blocks — whose block-level fields (notably
/// `cache_control` prompt-cache markers) must survive translation
/// (AISIX-Cloud#1110 Gap A).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum AnthropicSystem {
    Text(String),
    Blocks(Vec<serde_json::Value>),
}

impl AnthropicSystem {
    /// Attach a `cache_control` marker to the last system block,
    /// promoting the string form to a single text block so the marker
    /// has somewhere to live. Skips a blank string and an
    /// empty/whitespace-only last block, which Anthropic rejects with a 400
    /// as a text block — see [`is_empty_text_block`].
    fn mark_last_block(&mut self, marker: serde_json::Value) {
        if let AnthropicSystem::Text(s) = self {
            if s.trim().is_empty() {
                return;
            }
            let text = std::mem::take(s);
            *self =
                AnthropicSystem::Blocks(vec![serde_json::json!({"type": "text", "text": text})]);
        }
        if let AnthropicSystem::Blocks(blocks) = self {
            if let Some(obj) = blocks
                .last_mut()
                .filter(|b| !is_empty_text_block(b))
                .and_then(|b| b.as_object_mut())
            {
                obj.insert("cache_control".into(), marker);
            }
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicRequest<'a> {
    pub model: &'a str,
    pub messages: Vec<AnthropicMessage<'a>>,
    pub max_tokens: u32,
    /// `max_tokens` is the gateway's own fallback: a `max_tokens` the
    /// provider key's `default_body_fields` sets takes its place
    /// ([`AnthropicRequest::yields_max_tokens_to`]).
    #[serde(skip)]
    pub max_tokens_is_fallback: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<AnthropicSystem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    pub stream: bool,
    /// Tools spec translated from the caller's OpenAI-shape `tools`
    /// (when present in `extra`). The gateway emits Anthropic's
    /// shape per <https://docs.anthropic.com/en/api/messages>:
    /// `{name, description, input_schema}`. `None` when the caller
    /// didn't request tools.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<serde_json::Value>>,
    /// `tool_choice` translated from OpenAI's shape per
    /// <https://platform.openai.com/docs/api-reference/chat/create#chat-create-tool_choice>
    /// to Anthropic's per
    /// <https://docs.anthropic.com/en/api/messages#parameter-tool_choice>:
    ///   "auto"|"none"|"required"           → `{type:<same>}` ("required" → "any")
    ///   {type:"function",function:{name}}  → `{type:"tool", name}`
    /// Forwarding the OpenAI shape verbatim would 400 the upstream.
    /// `None` when the caller didn't set tool_choice (and we strip
    /// it from `extra` to avoid double-emit / shape mismatch).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
    /// Caller's other extra fields (excluding `tools`, which is
    /// translated above). Anthropic-incompatible OpenAI-only fields
    /// here would cause a 400 upstream — operators are expected to
    /// configure their gateway client to send shape-appropriate
    /// extras. Trade-off: forward-compatibility with new Anthropic
    /// fields > strict filtering.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl AnthropicRequest<'_> {
    /// Whether the fallback `max_tokens` has to leave the body before
    /// `overrides` apply, for the operator's default to fill the field.
    pub fn yields_max_tokens_to(&self, overrides: &aisix_core::RequestOverrides) -> bool {
        self.max_tokens_is_fallback && overrides.default_body_fields.contains_key("max_tokens")
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicMessage<'a> {
    pub role: &'a str,
    /// Polymorphic content blocks — text and `tool_result` blocks
    /// emit different shapes per
    /// <https://docs.anthropic.com/en/api/messages>. Stored as
    /// owned `Value` so OpenAI `Role::Tool` messages can be
    /// translated into Anthropic `{type:"tool_result", tool_use_id,
    /// content}` without lifetime gymnastics.
    pub content: Vec<serde_json::Value>,
    #[serde(skip)]
    _lifetime: std::marker::PhantomData<&'a ()>,
}

impl<'a> AnthropicMessage<'a> {
    /// Single-text-block message (the common case for
    /// system/user/assistant turns without tool use).
    pub(crate) fn text(role: &'a str, text: &'a str) -> Self {
        Self {
            role,
            content: vec![serde_json::json!({"type": "text", "text": text})],
            _lifetime: std::marker::PhantomData,
        }
    }

    /// Anthropic tool_result block per
    /// <https://docs.anthropic.com/en/api/messages#example-of-tool-use>.
    /// Translates the OpenAI `{role:"tool", tool_call_id, content}`
    /// turn so agent-loop round-trips work — without this, the
    /// caller's tool-result reply 400s at the Anthropic upstream.
    pub(crate) fn tool_result(
        tool_use_id: &str,
        content: serde_json::Value,
        cache_control: Option<&serde_json::Value>,
    ) -> Self {
        let mut block = serde_json::json!({
            "type": "tool_result",
            "tool_use_id": claude_tool_call_id(tool_use_id),
        });
        // Moved in: `json!` would copy the result.
        block["content"] = content;
        if let Some(marker) = cache_control {
            block["cache_control"] = marker.clone();
        }
        Self {
            role: "user",
            content: vec![block],
            _lifetime: std::marker::PhantomData,
        }
    }

    /// Message content built from already-translated Anthropic content
    /// blocks. Degrades to a single empty text block when there are none,
    /// because Anthropic rejects an empty `content` array.
    pub(crate) fn from_blocks(role: &'a str, mut content: Vec<serde_json::Value>) -> Self {
        if content.is_empty() {
            content.push(serde_json::json!({"type": "text", "text": ""}));
        }
        Self {
            role,
            content,
            _lifetime: std::marker::PhantomData,
        }
    }

    /// Assistant turn replayed from conversation history, carrying its
    /// text (when any) plus any OpenAI-shape `tool_calls` translated into
    /// Anthropic `tool_use` blocks. An agent loop replays the assistant's
    /// prior tool calls before sending the matching tool results; without
    /// translating `tool_calls` here the following `tool_result` would
    /// reference a `tool_use` the upstream never saw and 400. When the
    /// caller sent typed content blocks, their text blocks map 1:1
    /// (preserving `cache_control` markers) instead of the
    /// flattened text. The caller skips a turn that carries neither text
    /// nor tool calls ([`ChatMessage::is_silent_turn`]).
    ///
    /// `reasoning` is the turn's replayable Claude thinking, which leads
    /// the turn as Claude produced it.
    pub(crate) fn assistant(
        text: &str,
        blocks: Option<&[serde_json::Value]>,
        tool_calls: Option<&[serde_json::Value]>,
        reasoning: Vec<serde_json::Value>,
    ) -> Self {
        let mut content = reasoning;
        let reasoning_len = content.len();
        if let Some(blocks) = blocks {
            content.extend(anthropic_text_blocks(blocks));
        }
        if content.len() == reasoning_len && !text.is_empty() {
            content.push(serde_json::json!({"type": "text", "text": text}));
        }
        if let Some(tcs) = tool_calls {
            let Ok(mut blocks) = tool_use_blocks_from_openai(tcs, |arguments| {
                Ok::<_, std::convert::Infallible>(
                    tool_arguments(arguments)
                        .filter(serde_json::Value::is_object)
                        .unwrap_or_else(|| serde_json::json!({})),
                )
            });
            for id in blocks.iter_mut().filter_map(|block| block.get_mut("id")) {
                portable_tool_id(id);
            }
            content.extend(blocks);
        }
        Self {
            role: "assistant",
            content,
            _lifetime: std::marker::PhantomData,
        }
    }
}

/// The replayable reasoning state of an assistant turn, as Anthropic
/// content blocks. `claude`: the target is an official Claude publisher,
/// which takes back signed Claude thinking and nothing another publisher
/// produced. Any other target takes back signed thinking and redacted
/// thinking from the upstream that produced them. A raw Anthropic block
/// goes back to its own kind of target. Items another provider key
/// produced were already removed when the state was restored
/// ([`aisix_gateway::reasoning_envelope`]).
pub fn claude_reasoning_blocks(m: &ChatMessage, claude: bool) -> Vec<serde_json::Value> {
    m.reasoning_blocks
        .iter()
        .filter(|item| (item.origin.publisher == Publisher::Claude) == claude)
        .filter_map(|item| match &item.block {
            ReasoningBlock::Raw {
                wire: RawWire::Anthropic,
                block,
            } => Some(block.clone()),
            _ => item.signed_block().map(|b| b.anthropic_json()),
        })
        .collect()
}

/// Forward the `{type:"text", …}` blocks of an OpenAI-shape content
/// array onto the Anthropic wire. Two guarantees per block:
///
/// * **Marker fidelity** — the fields Anthropic accepts on a text block
///   (`text`, `cache_control`, `citations`) forward unchanged, so a
///   caller's prompt-cache markers survive translation with their
///   block positions intact.
/// * **Clean-block guarantee** — everything else is dropped, matching
///   what the flattened-text path always guaranteed: stray caller
///   metadata (e.g. an OpenAI streaming `index` replayed from assembled
///   history) 400s at Anthropic's strict request validator, and
///   degenerate blocks (missing or whitespace-only `text`) are rejected
///   per-block upstream — both previously vanished in the flatten, so
///   forwarding them would break requests that worked before.
///
/// Serves system and assistant turns, which this translation keeps to
/// text; a user turn's media goes through [`anthropic_user_blocks`].
fn anthropic_text_blocks(blocks: &[serde_json::Value]) -> Vec<serde_json::Value> {
    blocks
        .iter()
        .filter(|b| b.get("type").and_then(|t| t.as_str()) == Some("text"))
        .filter_map(anthropic_text_block)
        .collect()
}

/// One OpenAI `text` part as an Anthropic text block, under the two
/// guarantees [`anthropic_text_blocks`] describes; `None` for a
/// degenerate one.
fn anthropic_text_block(block: &serde_json::Value) -> Option<serde_json::Value> {
    const KEEP: &[&str] = &["type", "text", "cache_control", "citations"];
    block
        .get("text")
        .and_then(|t| t.as_str())
        .filter(|t| !t.trim().is_empty())?;
    let kept: serde_json::Map<String, serde_json::Value> = block
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(k, _)| KEEP.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    Some(serde_json::Value::Object(kept))
}

/// Whether the upstream reads an image or document from a URL itself
/// (Anthropic's `url` source). Claude on Vertex AI and on Amazon Bedrock
/// does not, so there the bridge has the gateway download the URL first
/// ([`aisix_gateway::media_fetch`]); a URL it did not download is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaUrls {
    Accepted,
    /// Refused; carries the upstream's name for the error message.
    Refused(&'static str),
}

/// A user turn's content parts as Anthropic blocks, in the caller's
/// order: text under [`anthropic_text_block`]'s rules, images and PDFs as
/// `image` / `document` blocks. A part Claude cannot take is a 400 naming
/// it, never a block silently left out.
fn anthropic_user_blocks(
    blocks: &[serde_json::Value],
    message_index: usize,
    urls: MediaUrls,
    fetched: &FetchedMedia,
) -> Result<Vec<serde_json::Value>, TranslateError> {
    let mut out = Vec::with_capacity(blocks.len());
    for (part_index, block) in blocks.iter().enumerate() {
        let invalid = |reason: &str| {
            TranslateError::InvalidContent(part_error(message_index, part_index, reason))
        };
        match parse_part(block).map_err(|r| invalid(&r))? {
            ContentPart::Text(_) => out.extend(anthropic_text_block(block)),
            ContentPart::Media(media) => {
                let mut translated =
                    anthropic_media_block(&media, urls, fetched).map_err(|r| invalid(&r))?;
                if let Some(marker) = block.get("cache_control") {
                    translated["cache_control"] = marker.clone();
                }
                out.push(translated);
            }
            ContentPart::Unsupported(ty) => {
                return Err(invalid(&format!(
                    "content part type {ty:?} is not supported for Claude models"
                )));
            }
        }
    }
    Ok(out)
}

/// Which Claude content block a media type travels as: `image` or
/// `document` (PDF). Anything else is the 400 sentence. Shared with the
/// Bedrock Converse rail, which serves the same Claude models.
pub fn claude_media_kind(mime_type: &str) -> Result<&'static str, String> {
    match mime_type {
        m if m.starts_with("image/") => Ok("image"),
        "application/pdf" => Ok("document"),
        m if m.starts_with("audio/") => Err("Claude models do not accept audio input".into()),
        m => Err(format!(
            "Claude models accept images and PDF documents, not {m:?}"
        )),
    }
}

/// Whether a media part needs the gateway to download its URL before it
/// can reach an upstream whose URL handling is `urls`: always where the
/// upstream reads no URL, and for `http://` where it reads only
/// `https://`.
pub fn anthropic_needs_fetch(media: &Media<'_>, urls: MediaUrls) -> bool {
    matches!(media.source, MediaSource::Uri { .. })
        && (matches!(urls, MediaUrls::Refused(_))
            || media.source.scheme().as_deref() == Some("http"))
}

/// One media part as an Anthropic `image` or `document` block.
fn anthropic_media_block(
    media: &Media<'_>,
    urls: MediaUrls,
    fetched: &FetchedMedia,
) -> Result<serde_json::Value, String> {
    if let MediaSource::Uri { uri, .. } = &media.source {
        if let Some(download) = fetched.take(uri) {
            let kind = claude_media_kind(&download.mime_type)?;
            return Ok(serde_json::json!({
                "type": kind,
                "source": {
                    "type": "base64",
                    "media_type": download.mime_type,
                    "data": download.data.into_base64(),
                },
            }));
        }
    }
    match &media.source {
        MediaSource::Inline { mime_type, data } => {
            let kind = claude_media_kind(mime_type)?;
            Ok(serde_json::json!({
                "type": kind,
                "source": {"type": "base64", "media_type": mime_type, "data": data},
            }))
        }
        MediaSource::Uri { uri, mime_type, .. } => {
            if let MediaUrls::Refused(upstream) = urls {
                return Err(format!(
                    "{upstream} does not read media from a URL, and the gateway did not \
                     download {}; send the content inline as a base64 data: URL",
                    display_uri(uri)
                ));
            }
            if media.source.scheme().as_deref() != Some("https") {
                return Err(format!(
                    "Claude models read only https:// URLs, and the gateway did not download \
                     {}; send the content inline as a base64 data: URL",
                    display_uri(uri)
                ));
            }
            let kind = match (mime_type.as_deref(), media.kind) {
                (Some("application/pdf"), _) | (None, MediaKind::File) => "document",
                (Some(m), _) if m.starts_with("image/") => "image",
                (None, MediaKind::Image) => "image",
                (Some(m), _) => {
                    return Err(format!(
                        "Claude models accept images and PDF documents, not {m:?}"
                    ));
                }
                (None, MediaKind::Audio) => {
                    return Err("Claude models do not accept audio input".into());
                }
            };
            Ok(serde_json::json!({
                "type": kind,
                "source": {"type": "url", "url": uri},
            }))
        }
    }
}

/// Translate an array of OpenAI-shape `tool_calls`
/// (`{id, type:"function", function:{name, arguments}}`, `arguments` a
/// JSON string) into Anthropic `tool_use` content blocks
/// (`{type:"tool_use", id, name, input}`, `input` the parsed arguments
/// object). Entries missing an id or name are skipped. `input` reads one
/// call's arguments. Shared by the request-history path
/// ([`AnthropicMessage::assistant`]) and the response path
/// ([`chat_response_into_anthropic_json`]).
fn tool_use_blocks_from_openai<E>(
    tool_calls: &[serde_json::Value],
    input: impl Fn(&str) -> Result<serde_json::Value, E>,
) -> Result<Vec<serde_json::Value>, E> {
    let mut blocks = Vec::with_capacity(tool_calls.len());
    for tc in tool_calls {
        fn text<'a>(object: Option<&'a serde_json::Value>, key: &str) -> Option<&'a str> {
            object?.get(key)?.as_str().filter(|s| !s.is_empty())
        }
        let function = tc.get("function");
        let (Some(id), Some(name)) = (text(Some(tc), "id"), text(function, "name")) else {
            continue;
        };
        let mut block = serde_json::json!({
            "type": "tool_use",
            "id": id,
            "name": name,
        });
        // Moved in: `json!` would copy the parsed arguments.
        block["input"] = input(text(function, "arguments").unwrap_or_default())?;
        if let Some(marker) = tc.get("cache_control") {
            block["cache_control"] = marker.clone();
        }
        blocks.push(block);
    }
    Ok(blocks)
}

/// The value a tool call's `arguments` text holds, `{}` when it holds none.
/// Text a model cut short before its closing brackets is completed; `None`
/// when it is not JSON even so.
fn tool_arguments(text: &str) -> Option<serde_json::Value> {
    if text.trim().is_empty() {
        return Some(serde_json::json!({}));
    }
    let value: serde_json::Value = serde_json::from_str(text)
        .or_else(|_| serde_json::from_str(&with_closed_brackets(text)))
        .ok()?;
    Some(if value.is_null() {
        serde_json::json!({})
    } else {
        value
    })
}

fn with_closed_brackets(text: &str) -> String {
    let mut closers = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for c in text.chars() {
        if in_string {
            match c {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_string = true,
            '{' => closers.push('}'),
            '[' => closers.push(']'),
            '}' | ']' if closers.last() == Some(&c) => {
                closers.pop();
            }
            _ => {}
        }
    }
    let mut closed = text.trim_end().trim_end_matches(',').to_string();
    closed.extend(closers.into_iter().rev());
    closed
}

/// Merge adjacent messages that share a role by concatenating their
/// content blocks. Anthropic requires strictly alternating user/assistant
/// turns; a multi-turn tool loop (or parallel tool calls) produces
/// consecutive same-role turns — e.g. several `tool_result` replies, each
/// a `user` turn — that the upstream rejects with "messages: roles must
/// alternate" unless folded into one message. A blank turn folded into
/// another adds nothing to it, and the upstream rejects its empty text.
fn merge_consecutive_roles(messages: Vec<AnthropicMessage<'_>>) -> Vec<AnthropicMessage<'_>> {
    let mut merged: Vec<AnthropicMessage<'_>> = Vec::with_capacity(messages.len());
    for msg in messages {
        match merged.last_mut() {
            Some(last) if last.role == msg.role => {
                last.content.extend(msg.content);
                if !last.content.iter().all(is_empty_text_block) {
                    last.content.retain(|block| !is_empty_text_block(block));
                }
            }
            _ => merged.push(msg),
        }
    }
    merged
}

#[derive(Debug, thiserror::Error)]
pub enum TranslateError {
    #[error("tool message missing tool_call_id field")]
    MissingToolCallId,
    /// A content part Claude cannot take; the message is the 400 sentence.
    #[error("{0}")]
    InvalidContent(String),
}

/// Split the gateway's chat into the leading system prompt and the
/// conversation. Tool results ride in user turns.
pub fn split_system<'a>(
    req: &'a ChatFormat,
) -> Result<(Option<AnthropicSystem>, Vec<AnthropicMessage<'a>>), TranslateError> {
    split_system_with(
        req,
        true,
        true,
        MediaUrls::Accepted,
        &FetchedMedia::default(),
    )
}

/// `keep_mid_system`: a mid-conversation instruction stays a `system` turn
/// where the Messages API places one (see [`keeps_mid_system`]); otherwise
/// it becomes an annotated user turn. `claude`: the target is an official
/// Claude publisher, which takes back the Claude thinking a turn carries
/// ([`claude_reasoning_blocks`]).
pub fn split_system_with<'a>(
    req: &'a ChatFormat,
    claude: bool,
    keep_mid_system: bool,
    urls: MediaUrls,
    fetched: &FetchedMedia,
) -> Result<(Option<AnthropicSystem>, Vec<AnthropicMessage<'a>>), TranslateError> {
    let (prefix, conversation) = instructions::split_leading(&req.messages);
    let mut messages = Vec::with_capacity(conversation.len());

    // This wire rejects an assistant turn with nothing in it. One holding
    // only Claude's signed thinking goes back to Claude, unless it would end
    // the request, which Claude refuses.
    let last = conversation.len().saturating_sub(1);
    let conversation = conversation.iter().enumerate().filter(|(index, m)| {
        !m.is_silent_turn()
            || (claude && *index < last && !claude_reasoning_blocks(m, claude).is_empty())
    });
    for (index, m) in instructions::tool_results_first(conversation) {
        let index = prefix.len() + index;
        match m.role {
            Role::System | Role::Developer => {
                let blocks = instruction_blocks(m);
                if !blocks.is_empty() {
                    messages.push(AnthropicMessage::from_blocks("system", blocks));
                }
            }
            Role::User => messages.push(marked_turn(user_turn(m, index, urls, fetched)?, m)),
            Role::Assistant => {
                let tool_calls = m
                    .extra
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .map(Vec::as_slice);
                if let Some(calls) = tool_calls {
                    check_history_tool_calls(calls, index)?;
                }
                messages.push(marked_turn(
                    AnthropicMessage::assistant(
                        &m.answer_text().unwrap_or_default(),
                        m.content_blocks.as_deref(),
                        tool_calls,
                        claude_reasoning_blocks(m, claude),
                    ),
                    m,
                ));
            }
            Role::Tool | Role::Function => {
                let tool_use_id = m
                    .tool_call_id
                    .as_deref()
                    .ok_or(TranslateError::MissingToolCallId)?;
                messages.push(AnthropicMessage::tool_result(
                    tool_use_id,
                    tool_result_content(m, index, urls, fetched)?,
                    tool_message_cache_control(m),
                ));
            }
        }
    }

    place_system_turns(&mut messages, keep_mid_system);
    Ok((build_system(prefix), merge_consecutive_roles(messages)))
}

/// Text instructions can follow a user turn and precede an assistant turn or end the array.
/// <https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages>
fn place_system_turns(messages: &mut [AnthropicMessage<'_>], keep: bool) {
    let Some(mut index) = messages.iter().position(|message| message.role == "system") else {
        return;
    };
    while index < messages.len() {
        if messages[index].role != "system" {
            index += 1;
            continue;
        }
        let start = index;
        while index < messages.len() && messages[index].role == "system" {
            index += 1;
        }
        let can_keep = keep
            && start > 0
            && messages[start - 1].role == "user"
            && messages
                .get(index)
                .is_none_or(|next| next.role == "assistant");
        if !can_keep {
            for message in &mut messages[start..index] {
                message.role = "user";
                instructions::annotate_user(
                    &mut message.content,
                    |text| serde_json::json!({"type": "text", "text": text}),
                );
            }
        }
    }
}

/// Whether a translated body carries a mid-conversation `system` turn, for
/// the operator hint on an upstream that rejects one
/// ([`aisix_gateway::instructions::with_system_placement_hint`]).
pub fn has_positional_system(messages: &[AnthropicMessage<'_>]) -> bool {
    messages.iter().any(|m| m.role == "system")
}

/// Whether a target whose Messages API takes mid-conversation `system`
/// turns gets them: unless the selected model's `mid_conversation_system`
/// is `as_user`.
pub fn keeps_mid_system(model: &Model) -> bool {
    model.mid_conversation_system.unwrap_or_default() == MidConversationSystem::Preserve
}

/// A replayed assistant `tool_calls[]` entry needs the `id` its tool
/// result answers and the function `name` Claude's `tool_use` block
/// requires; without either the turn cannot be written.
fn check_history_tool_calls(
    calls: &[serde_json::Value],
    index: usize,
) -> Result<(), TranslateError> {
    for (i, call) in calls.iter().enumerate() {
        let present = |v: Option<&serde_json::Value>| {
            v.and_then(serde_json::Value::as_str)
                .is_some_and(|s| !s.is_empty())
        };
        if !present(call.get("id")) {
            return Err(TranslateError::InvalidContent(format!(
                "messages[{index}].tool_calls[{i}].id is required"
            )));
        }
        if !present(call.get("function").and_then(|f| f.get("name"))) {
            return Err(TranslateError::InvalidContent(format!(
                "messages[{index}].tool_calls[{i}].function.name is required"
            )));
        }
    }
    Ok(())
}

/// A message-level `cache_control` marker — written beside a message's
/// `content` rather than on one of its parts, the form a caller with
/// string content has to use. It marks the message's last block.
pub fn message_cache_control(m: &ChatMessage) -> Option<&serde_json::Value> {
    m.extra.get("cache_control")
}

/// Put `marker` on the last block unless that block carries its own or is
/// a blank text block, which Anthropic refuses a marker on.
fn mark_last_block(blocks: &mut [serde_json::Value], marker: Option<&serde_json::Value>) {
    let Some(marker) = marker else { return };
    if let Some(obj) = blocks
        .last_mut()
        .filter(|b| !is_empty_text_block(b) && b.get("cache_control").is_none())
        .and_then(|b| b.as_object_mut())
    {
        obj.insert("cache_control".into(), marker.clone());
    }
}

/// `turn` with the message-level marker `m` carries on its last block.
fn marked_turn<'a>(mut turn: AnthropicMessage<'a>, m: &ChatMessage) -> AnthropicMessage<'a> {
    mark_last_block(&mut turn.content, message_cache_control(m));
    turn
}

/// The `cache_control` marker a `role:"tool"` message carries: its own, or
/// the one on any of its content parts — the result travels as a single
/// block, so either places the breakpoint after it.
pub fn tool_message_cache_control(m: &ChatMessage) -> Option<&serde_json::Value> {
    m.extra.get("cache_control").or_else(|| {
        m.content_blocks
            .as_deref()?
            .iter()
            .find_map(|part| part.get("cache_control"))
    })
}

/// A `tool_result` block's `content`: the result's text, or — when it
/// carries media — its parts translated the way a user turn's are, so an
/// image or PDF reaches Claude inside the result. The result's marker is
/// set on the `tool_result` block itself, not repeated on its parts.
fn tool_result_content(
    m: &ChatMessage,
    index: usize,
    urls: MediaUrls,
    fetched: &FetchedMedia,
) -> Result<serde_json::Value, TranslateError> {
    let blocks = match m.content_blocks.as_deref() {
        Some(blocks) if blocks.iter().any(|b| b["type"] != "text") => blocks,
        _ => return Ok(serde_json::Value::String(m.content_str().into_owned())),
    };
    let mut parts = anthropic_user_blocks(blocks, index, urls, fetched)?;
    for part in &mut parts {
        if let Some(obj) = part.as_object_mut() {
            obj.shift_remove("cache_control");
        }
    }
    Ok(serde_json::Value::Array(parts))
}

/// A user-role turn: the caller's typed content blocks translated by
/// [`anthropic_user_blocks`] (preserving `cache_control` markers), else
/// the single-text-block shape from the flattened text.
fn user_turn<'a>(
    m: &'a ChatMessage,
    index: usize,
    urls: MediaUrls,
    fetched: &FetchedMedia,
) -> Result<AnthropicMessage<'a>, TranslateError> {
    Ok(match m.content_blocks.as_deref() {
        Some(blocks) => AnthropicMessage::from_blocks(
            "user",
            anthropic_user_blocks(blocks, index, urls, fetched)?,
        ),
        // No blocks: the text is the stored string.
        None => AnthropicMessage::text("user", m.content.as_deref().unwrap_or("")),
    })
}

/// Collapse the leading system messages into the top-level `system`
/// field. All-plain-text input keeps the historical `"\n\n"`-joined
/// string form byte-for-byte; any block-carrying message switches the
/// whole prompt to the block-array form, plain parts becoming their own
/// text blocks in order. Falls back to the string form when no text
/// block survives (e.g. image-only blocks), matching the flattened-text
/// behavior for that degenerate input.
fn build_system(system_msgs: &[ChatMessage]) -> Option<AnthropicSystem> {
    if system_msgs.is_empty() {
        return None;
    }
    let joined = || {
        system_msgs
            .iter()
            .map(|m| m.content_str())
            .collect::<Vec<_>>()
            .join("\n\n")
    };
    if system_msgs
        .iter()
        .all(|m| m.content_blocks.is_none() && message_cache_control(m).is_none())
    {
        return Some(AnthropicSystem::Text(joined()));
    }
    let blocks: Vec<_> = system_msgs.iter().flat_map(instruction_blocks).collect();
    if blocks.is_empty() {
        return Some(AnthropicSystem::Text(joined()));
    }
    Some(AnthropicSystem::Blocks(blocks))
}

fn instruction_blocks(message: &ChatMessage) -> Vec<serde_json::Value> {
    let mut blocks: Vec<_> = instructions::text_parts(message)
        .filter(|(text, _)| !text.trim().is_empty())
        .filter_map(|(text, block)| match block {
            Some(block) => anthropic_text_block(block),
            None => Some(serde_json::json!({"type": "text", "text": text})),
        })
        .collect();
    mark_last_block(&mut blocks, message_cache_control(message));
    blocks
}

pub fn build_request<'a>(
    req: &'a ChatFormat,
    upstream_model: &'a str,
    system: Option<AnthropicSystem>,
    messages: Vec<AnthropicMessage<'a>>,
    stream: bool,
) -> Result<AnthropicRequest<'a>, BridgeError> {
    // Pull `tools` and `tool_choice` out of the caller's extras and
    // translate to Anthropic shape; everything else passes through
    // verbatim. Forwarding the OpenAI tool_choice shape would 400
    // upstream — the field is removed from `extra` even when the
    // translation returns None (e.g. unrecognised value), to avoid
    // a shape-mismatch double-emit. `tool_choice` is also dropped when
    // no tool survives translation: upstream rejects the field without
    // an accompanying `tools` list (AISIX-Cloud#1614).
    let mut extras = req.extra.clone();
    aisix_gateway::conversation_fields::drop_conversation_fields(
        &mut extras,
        aisix_gateway::conversation_fields::Wire::Anthropic,
    );
    // `stream_options` is read by the gateway, which renders the usage
    // chunk itself; the Messages API has no such parameter and rejects it.
    extras.shift_remove("stream_options");
    // OpenAI's newer name for the output cap; it outranks `max_tokens` when
    // both are sent. A value that is not a token count is left for the
    // upstream to reject.
    let max_tokens = match extras.shift_remove("max_completion_tokens") {
        None | Some(serde_json::Value::Null) => req.max_tokens,
        Some(v) => Some(
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| {
                    BridgeError::InvalidRequest(
                        "max_completion_tokens must be a non-negative integer no larger than \
                         4294967295"
                            .into(),
                    )
                })?,
        ),
    };
    translate_stop_to_anthropic(&mut extras)?;
    translate_openai_only_fields(&mut extras);
    if let Some(top_k) = req.top_k {
        extras.entry("top_k").or_insert(top_k.into());
    }
    if let Some((tools, choice)) = aisix_gateway::tool_calls::allowed_tools_only(&extras)? {
        extras.insert("tools".into(), tools);
        extras.insert("tool_choice".into(), choice);
    }
    let budget_max_tokens = write_thinking_budget(req, &mut extras);
    let max_tokens = max_tokens
        .or(budget_max_tokens)
        .or_else(|| native_budget_max_tokens(&extras));
    let tools = match extras.shift_remove("tools") {
        Some(tools) => translate_openai_tools_to_anthropic(tools)?,
        None => None,
    };
    let requested_tool_choice = extras.shift_remove("tool_choice");
    if tools.is_none() && requested_tool_choice.is_some() {
        tracing::debug!("dropping tool_choice: no tool survived translation to Anthropic");
    }
    // Anthropic spells "one tool call at a time" as a member of
    // `tool_choice`, not as a top-level field: the OpenAI key is always
    // consumed here, or it would ride `extra` onto the body and be
    // rejected as an unknown parameter.
    let serial_tool_calls = extras
        .shift_remove("parallel_tool_calls")
        .as_ref()
        .and_then(serde_json::Value::as_bool)
        == Some(false);
    let translated_tool_choice = match requested_tool_choice {
        Some(choice) => translate_openai_tool_choice_to_anthropic(choice)?,
        None => None,
    };
    let mut tool_choice = tools.as_ref().and(translated_tool_choice);
    if serial_tool_calls && tools.is_some() {
        // The flag is a member of `tool_choice`, so with no translated
        // choice to carry it — the caller sent none, or sent one this
        // bridge discards — it rides Anthropic's own default. That keeps
        // the caller's "one call at a time" even when their choice went
        // nowhere, and `auto` is what Anthropic would have applied
        // anyway. `none` is left alone: it forbids tool calls outright,
        // so there is no parallelism to disable and Anthropic rejects
        // the pair.
        let carrier = tool_choice.get_or_insert_with(|| serde_json::json!({"type": "auto"}));
        if carrier.get("type").and_then(|t| t.as_str()) != Some("none") {
            if let Some(obj) = carrier.as_object_mut() {
                obj.insert("disable_parallel_tool_use".to_string(), true.into());
            }
        }
    }
    translate_reasoning_effort_to_anthropic(&mut extras)?;
    // `response_format` is the OpenAI spelling of structured outputs. It
    // has no top-level Anthropic counterpart, so it is always consumed
    // here — riding `extra` onto the body would be rejected as an unknown
    // parameter. Its schema goes in `output_config.format`, for every
    // model. It reaches this bridge from a chat caller and from the
    // `/v1/responses` translation of `text.format`.
    aisix_gateway::structured_output::response_format(req)?;
    let structured_output = structured_output_schema(req);
    extras.shift_remove("response_format");
    if let Some(schema) = structured_output {
        let format = serde_json::json!({"type": "json_schema", "schema": schema});
        match extras.get_mut("output_config") {
            // `output_config` is a carrier shared with `effort` and
            // `task_budget`; merge beside whatever is already there.
            // A `format` the caller sent natively is the more
            // specific statement of the same setting and wins.
            Some(serde_json::Value::Object(config)) => {
                config.entry("format").or_insert(format);
            }
            // Not an object: Anthropic rejects the shape either way,
            // and replacing it would lose what the caller meant.
            Some(_) => {}
            None => {
                extras.insert(
                    "output_config".to_string(),
                    serde_json::json!({"format": format}),
                );
            }
        }
    }
    Ok(AnthropicRequest {
        model: upstream_model,
        messages,
        max_tokens: max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
        max_tokens_is_fallback: max_tokens.is_none(),
        system,
        temperature: req.temperature,
        top_p: req.top_p,
        stream,
        tools,
        tool_choice,
        extra: extras,
    })
}

/// Write the exact [`ChatFormat::thinking_budget_tokens`] a `/v1/messages`
/// caller sent as Claude's `thinking` block, in place of the
/// `reasoning_effort` tier bucketed from it, which would only approximate
/// it. A `thinking` the caller sent in the chat body wins. Returns the
/// `max_tokens` such a request needs when the caller sent none: Anthropic
/// requires it above the budget.
pub fn write_thinking_budget(
    req: &ChatFormat,
    extras: &mut serde_json::Map<String, serde_json::Value>,
) -> Option<u32> {
    let budget = req.thinking_budget_tokens?;
    if extras.contains_key("thinking") {
        return None;
    }
    extras.shift_remove("reasoning_effort");
    extras.insert(
        "thinking".into(),
        serde_json::json!({"type": "enabled", "budget_tokens": budget}),
    );
    Some(max_tokens_above(budget))
}

fn max_tokens_above(budget: u64) -> u32 {
    u32::try_from(budget)
        .unwrap_or(u32::MAX)
        .saturating_add(DEFAULT_MAX_TOKENS)
}

/// The `max_tokens` for a `thinking` budget the caller wrote natively and
/// sent no cap with.
fn native_budget_max_tokens(extras: &serde_json::Map<String, serde_json::Value>) -> Option<u32> {
    let thinking = extras.get("thinking")?;
    if thinking.get("type").and_then(serde_json::Value::as_str) != Some("enabled") {
        return None;
    }
    thinking
        .get("budget_tokens")
        .and_then(serde_json::Value::as_u64)
        .map(max_tokens_above)
}

/// OpenAI Chat Completions request fields with no Anthropic Messages slot.
/// Each is dropped on the way to Claude; a field this list does not name
/// is either translated by [`build_request`] or not an OpenAI field at all
/// — an Anthropic-native field a caller put in a chat body on purpose —
/// and is forwarded as sent.
const OPENAI_ONLY_FIELDS: &[&str] = &[
    "audio",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "modalities",
    "moderation",
    "n",
    "prediction",
    "presence_penalty",
    "prompt_cache_key",
    "prompt_cache_options",
    "prompt_cache_retention",
    "seed",
    "store",
    "top_logprobs",
    "verbosity",
    "web_search_options",
];

/// Drop the OpenAI-only fields and write the OpenAI fields Anthropic names
/// differently into their Anthropic slots:
///
/// - `user` / `safety_identifier` → `metadata.user_id`, the identifier
///   Anthropic uses for the same abuse attribution. OpenAI's precedence
///   picks the one: a non-empty `safety_identifier`, else `user`. Neither
///   key reaches Claude as itself.
/// - `metadata` keeps only `user_id`, its one Anthropic member; OpenAI's
///   stored-completion tags have nowhere to go.
/// - `service_tier` `default` → `standard_only`; `auto` stays, and a tier
///   Anthropic does not sell is dropped.
fn translate_openai_only_fields(extras: &mut serde_json::Map<String, serde_json::Value>) {
    for key in OPENAI_ONLY_FIELDS {
        extras.shift_remove(*key);
    }
    // Only `auto` means the same on both APIs; Anthropic's name for the
    // standard tier is `standard_only`, and OpenAI's other tiers have none.
    let tier = match extras.shift_remove("service_tier") {
        Some(serde_json::Value::String(tier)) => match tier.as_str() {
            "auto" | "standard_only" => Some(tier.into()),
            "default" => Some("standard_only".into()),
            _ => None,
        },
        other => other.filter(|v| !v.is_null()),
    };
    if let Some(tier) = tier {
        extras.insert("service_tier".into(), tier);
    }
    let mut user_id = None;
    if let Some(metadata) = extras.shift_remove("metadata") {
        user_id = metadata.get("user_id").filter(|v| !v.is_null()).cloned();
    }
    let user = extras.shift_remove("user").filter(|v| !v.is_null());
    let safety_identifier = extras
        .shift_remove("safety_identifier")
        .filter(|v| !v.is_null());
    let identifier = match safety_identifier {
        Some(serde_json::Value::String(s)) if s.is_empty() => {
            user.or(Some(serde_json::Value::String(s)))
        }
        Some(sid) => Some(sid),
        None => user,
    };
    if let Some(user_id) = user_id.or(identifier) {
        extras.insert("metadata".into(), serde_json::json!({ "user_id": user_id }));
    }
}

/// OpenAI's `stop` (a string or an array of strings) as Anthropic's
/// `stop_sequences`, which takes an array only. A `stop_sequences` the
/// caller sent natively wins. `null` and an empty array set nothing; any
/// other shape stays as sent, for the upstream to reject.
fn translate_stop_to_anthropic(
    extras: &mut serde_json::Map<String, serde_json::Value>,
) -> Result<(), BridgeError> {
    let sequences = match extras.shift_remove("stop") {
        None | Some(serde_json::Value::Null) => return Ok(()),
        Some(serde_json::Value::String(s)) => serde_json::Value::Array(vec![s.into()]),
        Some(serde_json::Value::Array(items)) if items.is_empty() => return Ok(()),
        Some(serde_json::Value::Array(items)) if items.iter().all(|i| i.is_string()) => {
            serde_json::Value::Array(items)
        }
        Some(_) => {
            return Err(BridgeError::InvalidRequest(
                "stop must be a string or an array of strings".into(),
            ))
        }
    };
    extras
        .entry("stop_sequences".to_string())
        .or_insert(sequences);
    Ok(())
}

/// The JSON schema of the request's OpenAI `response_format`, as
/// Anthropic's `output_config.format` takes it; `None` when the caller sent
/// none or sent one carrying no schema (`{"type":"json_object"}`, which has
/// no Anthropic counterpart — Anthropic's JSON control is schema-driven).
pub fn structured_output_schema(req: &ChatFormat) -> Option<serde_json::Value> {
    req.extra
        .get("response_format")
        .and_then(response_format_schema)
}

/// Pull the JSON schema out of an OpenAI `response_format`, sealed over
/// its properties. Anthropic requires every object in the schema to carry
/// `additionalProperties: false` on both paths — the native field rejects
/// an open object outright, and a tool `input_schema` that leaves one
/// open invites the model to invent members — so the schema is sealed
/// regardless of the caller's `strict` flag.
///
/// `required` is left exactly as the caller wrote it. Anthropic treats it
/// as an ordinary JSON Schema keyword: a property left out stays optional
/// and merely sorts after the required ones in the output. Promoting
/// every property, the way OpenAI strict mode does, would make a caller's
/// optional field mandatory on this provider and nowhere else.
/// [`anthropic_output_format_to_response_format`] going the other way is
/// the one direction that does promote, because the `response_format` it
/// emits declares `strict: true`.
fn response_format_schema(response_format: &serde_json::Value) -> Option<serde_json::Value> {
    let mut schema = json_schema_from_response_format(response_format)?;
    claude_strict_schema(&mut schema);
    Some(schema)
}

/// Bring `schema` within what Claude compiles into a decoding grammar, for
/// structured output and for a strict tool's `input_schema` alike: every
/// object closed, and the constraints Claude refuses moved into the
/// descriptions the model reads.
pub fn claude_strict_schema(schema: &mut serde_json::Value) {
    seal_object_schemas(schema);
    apply_schema_limits(schema, &ANTHROPIC_SCHEMA_LIMITS);
}

/// Rewrite an OpenAI-shape `reasoning_effort` into Anthropic's thinking
/// controls, the mirror of [`reasoning_effort_for`]. The field is always
/// consumed: forwarding it verbatim reaches `/v1/messages` as an unknown
/// top-level parameter (AISIX-Cloud#1474).
///
/// The target is `output_config.effort`, whatever the model; a model that
/// does not take it answers with the upstream's own error. `thinking` is
/// left alone: a caller asking for a depth tier has said nothing about
/// which thinking mode it wants.
///
/// An effort the caller expressed natively always wins, being the more
/// specific statement of the same setting. That means `output_config.effort`
/// specifically, not the presence of an `output_config`: the object also
/// carries `format` and `task_budget`, and treating it as an effort
/// declaration would drop the tier of any request that sent one of those.
pub fn translate_reasoning_effort_to_anthropic(
    extras: &mut serde_json::Map<String, serde_json::Value>,
) -> Result<(), BridgeError> {
    let Some(effort) = extras.shift_remove("reasoning_effort") else {
        return Ok(());
    };
    let effort = match &effort {
        serde_json::Value::String(s) => s.as_str(),
        serde_json::Value::Null => return Ok(()),
        _ => {
            return Err(BridgeError::InvalidRequest(
                "reasoning_effort must be a string".into(),
            ))
        }
    };
    reasoning_effort_into_anthropic(extras, effort);
    Ok(())
}

fn reasoning_effort_into_anthropic(
    extras: &mut serde_json::Map<String, serde_json::Value>,
    effort: &str,
) {
    // A caller who natively turned thinking off has already stated the
    // depth, so the alias adds nothing — and pairing a tier with it
    // would build a request Anthropic rejects above `high`, naming an
    // `output_config` the caller never sent. `reasoning_effort_for`
    // resolves the same pair the same way in the other direction.
    if extras
        .get("thinking")
        .and_then(|t| t.get("type"))
        .and_then(|t| t.as_str())
        == Some("disabled")
    {
        return;
    }
    let has_native_effort = extras
        .get("output_config")
        .and_then(|config| config.as_object())
        .is_some_and(|config| config.contains_key("effort"));
    // `none` has no Anthropic tier — it asks for no reasoning at all,
    // which is the `disabled` thinking mode. An effort the caller set
    // natively is their statement about depth, and disabling thinking
    // beside it would contradict it; Anthropic also rejects `disabled`
    // above the `high` tier, so the pair can 400 outright.
    if effort == "none" {
        if !has_native_effort && !extras.contains_key("thinking") {
            extras.insert(
                "thinking".to_string(),
                serde_json::json!({"type": "disabled"}),
            );
        }
        return;
    }
    // Anthropic's vocabulary has no `minimal`; `low` is its floor.
    let tier = match effort {
        "minimal" | "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" => "xhigh",
        "max" => "max",
        other => {
            tracing::debug!(
                reasoning_effort = %other,
                "dropping unrecognised reasoning_effort on Anthropic dispatch"
            );
            return;
        }
    };
    match extras.get_mut("output_config") {
        // `output_config` is a carrier: a caller who sent one for
        // `format` or `task_budget` has said nothing about effort, so
        // the tier merges in beside them. Only an `effort` they set
        // themselves outranks it.
        Some(serde_json::Value::Object(config)) => {
            config.entry("effort").or_insert_with(|| tier.into());
        }
        // Not an object: whatever the caller meant, replacing it would
        // lose it. Anthropic rejects the shape either way.
        Some(_) => {}
        None => {
            extras.insert(
                "output_config".to_string(),
                serde_json::json!({"effort": tier}),
            );
        }
    }
}

/// Inject a pair of prompt-cache breakpoints into a request that carries
/// none of its own — one on the last system block, one on the last
/// content block of the final message — so the stable tools+system
/// prefix and the whole conversation prefix are cached
/// (<https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching>).
///
/// Standing down entirely when the caller already supplied any
/// `cache_control` marker (on system, messages, or tools) is deliberate:
/// it never overrides the caller's own strategy, and it is what keeps the
/// request within Anthropic's four-breakpoint cap — this function adds at
/// most two markers, and only to a request that had zero.
///
/// `ttl` is the wire value for the injected markers (`5m` or `1h`); `5m`
/// is emitted as the bare `{"type":"ephemeral"}` Anthropic treats as the
/// five-minute default. A *below-minimum-length* prompt is a documented
/// silent no-op upstream, so no length gate is applied — but an *empty*
/// text block is a different case Anthropic rejects with a 400
/// (`cache_control cannot be set for empty text blocks`), so the marker
/// is never attached to one. The empty-text degrade shape is reachable
/// on the final turn (an image-only user message flattens to a single
/// `{"type":"text","text":""}` block) and on a blank system prompt.
pub fn inject_cache_breakpoints(req: &mut AnthropicRequest<'_>, ttl: &str) {
    if request_has_cache_control(req) {
        return;
    }
    aisix_gateway::headroom::note_auto_cache_markers();
    let marker = cache_control_marker(ttl);
    if let Some(system) = req.system.as_mut() {
        system.mark_last_block(marker.clone());
    }
    if let Some(block) = req
        .messages
        .last_mut()
        .and_then(|m| m.content.last_mut())
        .filter(|b| !is_empty_text_block(b))
        .and_then(|b| b.as_object_mut())
    {
        block.insert("cache_control".into(), marker);
    }
}

/// The breakpoint TTL (`5m` / `1h`) the Model's `auto_prompt_caching` asks
/// the gateway to inject at, or `None` while it is off. One reading for
/// every Claude rail — the Anthropic API, Claude on Vertex AI, and Claude on
/// Amazon Bedrock through InvokeModel or Converse — so they cannot disagree
/// about when injection applies.
pub fn auto_prompt_caching_ttl(model: &aisix_core::Model) -> Option<&'static str> {
    model
        .auto_prompt_caching
        .as_ref()
        .filter(|apc| apc.enabled)
        .map(|apc| apc.ttl_or_default().as_wire_str())
}

/// Apply the Model's `auto_prompt_caching` setting to an outbound Anthropic
/// Messages body: [`inject_cache_breakpoints`] at its TTL, or nothing while
/// it is off.
pub fn apply_auto_prompt_caching(req: &mut AnthropicRequest<'_>, model: &aisix_core::Model) {
    if let Some(ttl) = auto_prompt_caching_ttl(model) {
        inject_cache_breakpoints(req, ttl);
    }
}

/// Keep only the `cache_control` sub-fields `keep` accepts, on every block
/// of an Anthropic Messages body a marker can sit on: system blocks, tool
/// definitions, message content blocks, and the items of a `tool_result`'s
/// content. For a platform that refuses sub-fields the Anthropic API takes
/// (`scope`, and whatever it adds next).
pub fn retain_cache_control_fields(body: &mut serde_json::Value, keep: impl Fn(&str) -> bool) {
    fn items(v: Option<&mut serde_json::Value>) -> impl Iterator<Item = &mut serde_json::Value> {
        v.and_then(|v| v.as_array_mut()).into_iter().flatten()
    }
    let sanitize = |block: &mut serde_json::Value| {
        if let Some(cc) = block
            .get_mut("cache_control")
            .and_then(|c| c.as_object_mut())
        {
            cc.retain(|k, _| keep(k));
        }
    };
    for block in items(body.get_mut("system")) {
        sanitize(block);
    }
    for block in items(body.get_mut("tools")) {
        sanitize(block);
    }
    for message in items(body.get_mut("messages")) {
        for block in items(message.get_mut("content")) {
            for item in items(block.get_mut("content")) {
                sanitize(item);
            }
            sanitize(block);
        }
    }
}

/// Whether a content block is a text block with empty or whitespace-only
/// text. Anthropic rejects `cache_control` on such a block with a 400
/// (`cache_control cannot be set for empty text blocks`), so the
/// injector must skip it — it cannot be cached anyway.
fn is_empty_text_block(block: &serde_json::Value) -> bool {
    block.get("type").and_then(|t| t.as_str()) == Some("text")
        && block
            .get("text")
            .and_then(|t| t.as_str())
            .is_none_or(|t| t.trim().is_empty())
}

/// The marker written by [`inject_cache_breakpoints`]. `1h` carries the
/// explicit `ttl`; `5m` (and any other value) uses the bare ephemeral
/// form that defaults to five minutes.
fn cache_control_marker(ttl: &str) -> serde_json::Value {
    if ttl == "1h" {
        serde_json::json!({"type": "ephemeral", "ttl": "1h"})
    } else {
        serde_json::json!({"type": "ephemeral"})
    }
}

/// Whether the request already carries any caller-supplied `cache_control`
/// marker at the top level, on a system block, a message content block, or a
/// tool definition — the stand-down signal for [`inject_cache_breakpoints`].
/// The string-form system prompt cannot carry a marker, so only the
/// block form is scanned.
fn request_has_cache_control(req: &AnthropicRequest<'_>) -> bool {
    let system_marked = matches!(&req.system, Some(AnthropicSystem::Blocks(b)) if b.iter().any(block_has_cache_control));
    // The top-level field asks Anthropic to place the marker itself.
    let top_level = req.extra.get("cache_control").is_some_and(|v| !v.is_null());
    top_level
        || system_marked
        || req
            .messages
            .iter()
            .any(|m| m.content.iter().any(block_has_cache_control))
        || req
            .tools
            .as_ref()
            .is_some_and(|tools| tools.iter().any(block_has_cache_control))
}

fn block_has_cache_control(block: &serde_json::Value) -> bool {
    block
        .get("cache_control")
        .is_some_and(|marker| !marker.is_null())
}

/// Translate the caller's OpenAI-shape `tools` array into
/// Anthropic's tools-spec shape on the outbound axis. Field mapping
/// per <https://platform.openai.com/docs/api-reference/chat/create#chat-create-tools>
/// and <https://docs.anthropic.com/en/api/messages#parameter-tools>:
///
///   OpenAI                                    Anthropic
///   {type: "function",                        {name,
///    function: {name, description,             description,
///               parameters}}                   input_schema}
///
/// Only `type: "function"` tools translate today; OpenAI's other
/// tool kinds (`code_interpreter`, `file_search`, …) have no
/// Anthropic equivalent and are dropped silently. Returns `None`
/// when no entries translated — keeping the field absent from the
/// upstream wire shape so Anthropic doesn't reject for empty-tools.
/// A function tool OpenAI's contract does not allow is refused,
/// naming the field.
pub fn translate_openai_tools_to_anthropic(
    tools: serde_json::Value,
) -> Result<Option<Vec<serde_json::Value>>, BridgeError> {
    let tools = match tools {
        serde_json::Value::Null => return Ok(None),
        serde_json::Value::Array(tools) => tools,
        _ => return Err(BridgeError::InvalidRequest("tools must be an array".into())),
    };
    // Every part is moved over: schemas are the bulk of an agent's request.
    let translated = tools
        .into_iter()
        .enumerate()
        .filter(|(_, t)| {
            t.get("type")
                .and_then(|v| v.as_str())
                .is_none_or(|kind| kind == "function")
        })
        .map(|(i, mut t)| {
            let invalid = |what: &str| BridgeError::InvalidRequest(format!("tools[{i}].{what}"));
            let mut function = match t.get_mut("function").map(serde_json::Value::take) {
                Some(serde_json::Value::Object(function)) => function,
                _ => return Err(invalid("function is required")),
            };
            let name = function
                .shift_remove("name")
                .filter(|name| name.is_string())
                .ok_or_else(|| invalid("function.name is required"))?;
            let mut anthropic_tool = serde_json::Map::new();
            anthropic_tool.insert("name".into(), name);
            if let Some(desc) = function.shift_remove("description") {
                anthropic_tool.insert("description".into(), desc);
            }
            if let Some(strict) = function.shift_remove("strict").filter(|v| !v.is_null()) {
                anthropic_tool.insert("strict".into(), strict);
            }
            // OpenAI's `parameters` maps to Anthropic's `input_schema`; both
            // are JSON Schema. Anthropic requires the field, with
            // `type: "object"`; OpenAI lets a function without parameters
            // leave either out.
            let mut schema = match function.shift_remove("parameters") {
                None | Some(serde_json::Value::Null) => {
                    serde_json::json!({"type": "object", "properties": {}})
                }
                Some(serde_json::Value::Object(mut params)) => {
                    params.entry("type").or_insert_with(|| "object".into());
                    serde_json::Value::Object(params)
                }
                Some(_) => return Err(invalid("function.parameters must be an object")),
            };
            // Claude compiles a strict tool's schema the way it compiles
            // `output_config.format`, and refuses the same keywords in it.
            if anthropic_tool
                .get("strict")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
            {
                claude_strict_schema(&mut schema);
            }
            anthropic_tool.insert("input_schema".into(), schema);
            // Anthropic tools accept a `cache_control` prompt-cache
            // marker on the tool entry
            // (<https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching>).
            // OpenAI-shape callers attach it at the tool's top level or
            // inside `function`; forward either spelling — tool
            // definitions sit first in the prompt-cache prefix
            // hierarchy, so a stripped marker silently disables the
            // caller's whole caching strategy (AISIX-Cloud#1110 Gap A).
            if let Some(cc) = t
                .get_mut("cache_control")
                .map(serde_json::Value::take)
                .or_else(|| function.shift_remove("cache_control"))
            {
                anthropic_tool.insert("cache_control".into(), cc);
            }
            Ok(serde_json::Value::Object(anthropic_tool))
        })
        .collect::<Result<Vec<_>, BridgeError>>()?;
    Ok((!translated.is_empty()).then_some(translated))
}

/// Translate the caller's OpenAI-shape `tool_choice` to Anthropic's.
///
///   OpenAI                              Anthropic
///   "auto"                          →   {"type":"auto"}
///   "none"                          →   {"type":"none"}
///   "required"                      →   {"type":"any"}    (Anthropic's name for "must call something")
///   {type:"function",                   {"type":"tool",
///    function:{name:"X"}}           →    "name":"X"}
///
/// `null` and the shapes naming something Claude cannot be offered — a
/// `custom` tool, an `allowed_tools` subset with none of the declared
/// functions ([`aisix_gateway::tool_calls::allowed_tools_only`]) — set no
/// choice. Any other
/// shape is not a valid OpenAI `tool_choice` and is refused, naming the
/// field.
pub fn translate_openai_tool_choice_to_anthropic(
    v: serde_json::Value,
) -> Result<Option<serde_json::Value>, BridgeError> {
    let invalid = || {
        BridgeError::InvalidRequest(
            "tool_choice must be \"none\", \"auto\", \"required\" or a \
             {\"type\": \"function\", \"function\": {\"name\": …}} object"
                .into(),
        )
    };
    match v {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::String(s) => match s.as_str() {
            "auto" | "none" => Ok(Some(serde_json::json!({"type": s}))),
            "required" => Ok(Some(serde_json::json!({"type": "any"}))),
            _ => Err(invalid()),
        },
        serde_json::Value::Object(o) => match o.get("type").and_then(|t| t.as_str()) {
            Some("function") => {
                let name = o
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .filter(|n| !n.is_empty())
                    .ok_or_else(|| {
                        BridgeError::InvalidRequest("tool_choice.function.name is required".into())
                    })?;
                Ok(Some(serde_json::json!({"type": "tool", "name": name})))
            }
            Some("allowed_tools" | "custom") => Ok(None),
            _ => Err(invalid()),
        },
        _ => Err(invalid()),
    }
}

/// Translate Anthropic-shape `tools` array into OpenAI's tools-spec shape.
///
///   Anthropic                                 OpenAI
///   {name,                                    {type: "function",
///    description,                              function: {name, description,
///    input_schema}                                        parameters}}
///
/// Returns `None` when the input isn't an array or when no entries
/// translated — keeping the field absent from the outbound request.
pub fn translate_anthropic_tools_to_openai(tools: serde_json::Value) -> Option<serde_json::Value> {
    anthropic_tools_to_openai(tools, CacheMarkers::Drop)
}

fn anthropic_tools_to_openai(
    tools: serde_json::Value,
    markers: CacheMarkers,
) -> Option<serde_json::Value> {
    let serde_json::Value::Array(tools) = tools else {
        return None;
    };
    // Every part is moved over: schemas are the bulk of an agent's request.
    let translated: Vec<serde_json::Value> = tools
        .into_iter()
        .filter_map(|mut t| {
            if t.get("type")
                .and_then(|v| v.as_str())
                .is_some_and(is_anthropic_server_tool)
            {
                return None;
            }
            let t = t.as_object_mut()?;
            let name = t.shift_remove("name").filter(|name| name.is_string())?;
            let mut function = serde_json::Map::new();
            function.insert("name".into(), name);
            if let Some(desc) = t.shift_remove("description") {
                function.insert("description".into(), desc);
            }
            if let Some(schema) = t.shift_remove("input_schema") {
                function.insert("parameters".into(), schema);
            }
            if let Some(strict) = t.shift_remove("strict").filter(|v| !v.is_null()) {
                function.insert("strict".into(), strict);
            }
            let mut tool = serde_json::Map::new();
            tool.insert("type".into(), "function".into());
            tool.insert("function".into(), function.into());
            if let (CacheMarkers::Keep, Some(marker)) = (markers, t.shift_remove("cache_control")) {
                tool.insert("cache_control".into(), marker);
            }
            Some(tool.into())
        })
        .collect();
    if translated.is_empty() {
        None
    } else {
        Some(serde_json::Value::Array(translated))
    }
}

/// An Anthropic server tool: Anthropic runs it itself, so no other upstream
/// can — offering one there as a function the model may call would invent
/// a tool nobody executes. Anthropic's client tools (`bash_*`,
/// `text_editor_*`, `computer_*`, `memory_*`) are executed by the caller
/// and are not in this list.
fn is_anthropic_server_tool(tool_type: &str) -> bool {
    const SERVER_TOOL_PREFIXES: &[&str] = &[
        "advisor_",
        "web_search_",
        "web_fetch_",
        "code_execution_",
        "tool_search_tool_",
    ];
    SERVER_TOOL_PREFIXES
        .iter()
        .any(|prefix| tool_type.starts_with(prefix))
}

/// Drop a `tool_choice` naming a server tool, which the translation leaves
/// out of `tools`. A name the request never declared stays, for the upstream
/// to judge.
fn drop_server_tool_choice(anthropic: &mut serde_json::Map<String, serde_json::Value>) {
    let named = |tool: &serde_json::Value, key| {
        tool.get(key)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
    };
    let Some(name) = anthropic.get("tool_choice").and_then(|c| named(c, "name")) else {
        return;
    };
    let is_server_tool = anthropic
        .get("tools")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter(|tool| named(tool, "name").as_deref() == Some(&name))
        .any(|tool| named(tool, "type").is_some_and(|kind| is_anthropic_server_tool(&kind)));
    if is_server_tool {
        anthropic.shift_remove("tool_choice");
    }
}

/// Translate Anthropic-shape `tool_choice` to OpenAI's.
///
///   Anthropic                              OpenAI
///   {"type":"auto"}                    →   "auto"
///   {"type":"none"}                    →   "none"  (Anthropic doesn't officially
///                                          document this but clients may send it)
///   {"type":"any"}                     →   "required"
///   {"type":"tool", "name":"X"}        →   {type:"function", function:{name:"X"}}
///
/// Returns `None` for unrecognised shapes.
pub fn translate_anthropic_tool_choice_to_openai(
    v: serde_json::Value,
) -> Option<serde_json::Value> {
    let obj = v.as_object()?;
    let typ = obj.get("type").and_then(|t| t.as_str())?;
    match typ {
        "auto" | "none" => Some(serde_json::Value::String(typ.to_string())),
        "any" => Some(serde_json::Value::String("required".to_string())),
        "tool" => {
            let name = obj.get("name").and_then(|n| n.as_str())?;
            Some(serde_json::json!({
                "type": "function",
                "function": {"name": name}
            }))
        }
        _ => None,
    }
}

/// Rewrite `extra` (as filled by [`parse_inbound_request`], i.e. raw
/// Anthropic `/v1/messages` top-level fields) into the OpenAI chat shape
/// that non-Anthropic bridges expect. Whitelist-translate what maps
/// cleanly; drop everything else — Anthropic-only fields flattened onto
/// an OpenAI-compatible upstream request are rejected as unknown
/// parameters, e.g. 400 "Unknown parameter: 'context_management'"
/// (AISIX-Cloud#953). Mirrors the `/v1/responses` bridge's
/// whitelist-and-drop policy (#825) in the opposite direction.
///
/// Translations (matching LiteLLM's Anthropic→OpenAI adapter):
///   tools / tool_choice                → OpenAI shapes (existing helpers)
///   tool_choice.disable_parallel_tool_use → parallel_tool_calls
///   stop_sequences                     → stop
///   metadata.user_id                   → user
///   thinking / output_config.effort    → reasoning_effort
///   output_format / output_config.format → response_format
///
/// `thinking` and `output_config` are resolved together after the loop:
/// both encode the same OpenAI knob, so neither can be translated by
/// looking at one key in isolation (AISIX-Cloud#1474).
///
/// `mapped_effort` reports what the target model's effort mapping did to
/// the request before it got here, so a mapping that removed the effort
/// is not undone by resolving `thinking` into one.
///
/// Returns whether it set a strict `response_format` schema of its own —
/// see [`aisix_gateway::ChatFormat::gateway_strict_schema`].
pub fn translate_extras_to_openai_shape(
    extra: &mut serde_json::Map<String, serde_json::Value>,
    mapped_effort: MappedEffort,
) -> bool {
    translate_extras_to_openai_shape_with(extra, mapped_effort, CacheMarkers::Drop)
}

/// [`translate_extras_to_openai_shape`] that, under [`CacheMarkers::Keep`],
/// carries a tool definition's `cache_control` marker onto the translated
/// `{type:"function"}` tool entry.
pub fn translate_extras_to_openai_shape_with(
    extra: &mut serde_json::Map<String, serde_json::Value>,
    mapped_effort: MappedEffort,
    markers: CacheMarkers,
) -> bool {
    let mut anthropic = std::mem::take(extra);
    drop_server_tool_choice(&mut anthropic);
    let mut thinking = None;
    let mut output_config = None;
    let mut output_format = None;
    let mut serial_tool_calls = false;
    for (key, value) in anthropic {
        match key.as_str() {
            "tools" => {
                if let Some(translated) = anthropic_tools_to_openai(value, markers) {
                    extra.insert("tools".to_string(), translated);
                }
            }
            "tool_choice" => {
                serial_tool_calls = value
                    .get("disable_parallel_tool_use")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if let Some(translated) = translate_anthropic_tool_choice_to_openai(value) {
                    extra.insert("tool_choice".to_string(), translated);
                }
            }
            // OpenAI's `stop` array holds at least one entry; nothing to
            // stop at is written by leaving it out.
            "stop_sequences" => {
                if !value.is_null() && value.as_array().is_none_or(|s| !s.is_empty()) {
                    extra.insert("stop".to_string(), value);
                }
            }
            "metadata" => {
                if let Some(user_id) = value.get("user_id").and_then(|v| v.as_str()) {
                    extra.insert("user".to_string(), user_id.into());
                }
            }
            "thinking" => thinking = Some(value),
            "output_config" => output_config = Some(value),
            "output_format" => output_format = Some(value),
            _ => {
                tracing::debug!(
                    field = %key,
                    "dropping Anthropic-only request field on cross-provider dispatch"
                );
            }
        }
    }

    // An OpenAI-compatible upstream rejects `tool_choice` that arrives
    // without `tools` ("'tool_choice' is only allowed when 'tools' are
    // specified"), so a caller-supplied choice is dropped whenever no
    // tool survived translation — an empty list, or one holding only
    // entries this bridge cannot express (AISIX-Cloud#1614).
    if !extra.contains_key("tools") && extra.shift_remove("tool_choice").is_some() {
        tracing::debug!("dropping tool_choice: no tool survived translation to OpenAI shape");
    }

    // Anthropic carries "one tool call at a time" inside `tool_choice`;
    // chat carries it as its own boolean. It travels under the same
    // condition as `tool_choice` itself, and skips a `none` choice for
    // the same reason the forward direction does.
    if serial_tool_calls
        && extra.contains_key("tools")
        && extra.get("tool_choice").and_then(|c| c.as_str()) != Some("none")
    {
        extra.insert("parallel_tool_calls".to_string(), false.into());
    }

    if let Some(effort) =
        reasoning_effort_for(thinking.as_ref(), output_config.as_ref(), mapped_effort)
    {
        extra.insert("reasoning_effort".to_string(), effort);
    }

    // Anthropic carries a structured-output schema either at the legacy
    // top-level `output_format` or, since Structured Outputs, at
    // `output_config.format`. The legacy field wins when both are set,
    // matching LiteLLM.
    let format = output_format
        .or_else(|| output_config.and_then(|c| c.get("format").cloned()))
        .and_then(anthropic_output_format_to_response_format);
    let strict_schema = format.is_some();
    if let Some(response_format) = format {
        extra.insert("response_format".to_string(), response_format);
    }
    strict_schema
}

/// Resolve the OpenAI `reasoning_effort` a request's Anthropic thinking
/// controls ask for. Precedence, highest first:
///
/// 1. `thinking.type = "disabled"` → `none`. An explicit opt-out is a
///    stronger instruction than a depth tier, so a stray
///    `output_config.effort` does not override it (LiteLLM resolves
///    this pair the same way).
/// 2. `output_config.effort` → forwarded verbatim. This is Anthropic's
///    current effort control and the only one Opus 4.7 and later accept.
/// 3. An effort mapping that removed the request's effort
///    ([`MappedEffort::Removed`]) → none. The operator asked
///    for no effort field, and deriving one from `thinking` would put
///    back exactly what was removed. Rule 1 still outranks this: an
///    explicit client opt-out is not the operator's to overrule.
/// 4. `thinking.type = "enabled"` → bucketed from `budget_tokens`.
///    Deprecated on Opus 4.6 and rejected outright from 4.7, kept for
///    clients still sending it.
/// 5. `thinking.type = "adaptive"` with no effort → `high`, which is
///    what Anthropic itself applies when `output_config.effort` is
///    omitted.
///
/// Tiers are forwarded as written: `max` and `xhigh` reach an upstream
/// that may not accept them and are rejected there, which is the
/// intended outcome — silently degrading a tier the caller chose is the
/// failure this resolution order exists to prevent.
fn reasoning_effort_for(
    thinking: Option<&serde_json::Value>,
    output_config: Option<&serde_json::Value>,
    mapped_effort: MappedEffort,
) -> Option<serde_json::Value> {
    let thinking_type = thinking
        .and_then(|t| t.get("type"))
        .and_then(|t| t.as_str());
    if thinking_type == Some("disabled") {
        return Some("none".into());
    }
    let declared = output_config
        .and_then(|c| c.get("effort"))
        .and_then(|e| e.as_str());
    if let Some(effort) = declared {
        return Some(effort.into());
    }
    if mapped_effort == MappedEffort::Removed {
        return None;
    }
    reasoning_effort_from_thinking(thinking?).map(Into::into)
}

/// Bucket an Anthropic `thinking` block into an OpenAI `reasoning_effort`
/// label. `budget_tokens` thresholds match LiteLLM's
/// `reasoning_effort_from_thinking_budget` (≥ 4096 → high, ≥ 2048 →
/// medium, ≥ 1024 → low, below → minimal). `adaptive` carries no budget;
/// it resolves to Anthropic's own default tier, and callers who want a
/// different one send `output_config.effort` (see [`reasoning_effort_for`]).
fn reasoning_effort_from_thinking(thinking: &serde_json::Value) -> Option<&'static str> {
    match thinking.get("type").and_then(|t| t.as_str())? {
        "enabled" => {
            let budget = thinking
                .get("budget_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            Some(match budget {
                b if b >= 4096 => "high",
                b if b >= 2048 => "medium",
                b if b >= 1024 => "low",
                _ => "minimal",
            })
        }
        "adaptive" => Some(ANTHROPIC_DEFAULT_EFFORT),
        _ => None,
    }
}

/// The tier Anthropic applies when a request omits `output_config.effort`.
const ANTHROPIC_DEFAULT_EFFORT: &str = "high";

/// Translate an Anthropic structured-output block —
/// `{"type": "json_schema", "schema": {…}}` — into the OpenAI
/// `response_format` shape. Anthropic's structured outputs are
/// constrained-decoded, so the OpenAI side is emitted with
/// `strict: true` to keep that guarantee rather than degrading it to a
/// best-effort hint.
///
/// The schema itself is carried **verbatim**. Strict mode's requirement
/// that every declared property be listed in `required` is applied by
/// the OpenAI request builder, at the edge where `strict: true` actually
/// goes on the wire — doing it here would rewrite the caller's schema
/// for every downstream, and this translation also feeds the Anthropic
/// and Bedrock edges, where an optional property must stay optional.
/// Returns `None` for any other shape, which is then dropped.
fn anthropic_output_format_to_response_format(
    output_format: serde_json::Value,
) -> Option<serde_json::Value> {
    if output_format.get("type").and_then(|t| t.as_str())? != "json_schema" {
        return None;
    }
    let schema = output_format.get("schema")?.clone();
    if schema.is_null() {
        return None;
    }
    Some(serde_json::json!({
        "type": "json_schema",
        "json_schema": {
            "name": "structured_output",
            "schema": schema,
            "strict": true,
        }
    }))
}

/// Non-streaming response shape from `/v1/messages`.
#[derive(Debug, Deserialize)]
pub struct AnthropicResponse {
    pub id: String,
    pub model: String,
    #[serde(default)]
    pub content: Vec<AnthropicResponseBlock>,
    #[serde(default)]
    pub stop_reason: Option<String>,
    #[serde(default)]
    pub stop_details: Option<serde_json::Value>,
    #[serde(default, deserialize_with = "usage_with_iterations")]
    pub usage: Option<AnthropicUsage>,
}

/// The tier an Anthropic usage object's raw `speed` / `service_tier`
/// report. Both are kept as raw values so a non-string in either cannot fail
/// the whole decode.
fn usage_service_tier(
    speed: &Option<serde_json::Value>,
    service_tier: &Option<serde_json::Value>,
) -> Option<ServiceTier> {
    fn s(v: &Option<serde_json::Value>) -> Option<&str> {
        v.as_ref().and_then(serde_json::Value::as_str)
    }
    ServiceTier::native(aisix_gateway::chat::anthropic_service_tier(
        s(speed),
        s(service_tier),
    ))
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum KnownResponseBlock {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        #[serde(default)]
        input: serde_json::Value,
    },
    #[serde(rename = "thinking")]
    Thinking {
        #[serde(default)]
        thinking: String,
        #[serde(default)]
        signature: Option<String>,
    },
    #[serde(rename = "redacted_thinking")]
    RedactedThinking {
        #[serde(default)]
        data: String,
    },
}

#[derive(Debug)]
pub enum AnthropicResponseBlock {
    Text {
        text: String,
    },
    /// Anthropic's `tool_use` content block. The model is asking to
    /// invoke a tool: `id` is the call id, `name` is the tool name,
    /// and `input` is a JSON object with the tool's arguments. Per
    /// docs §6 outbound-axis table ("tool_use ↔ tool_calls"), the
    /// gateway translates this into OpenAI's `tool_calls` shape on
    /// the response so OpenAI-SDK callers (and every agent framework
    /// built on that shape) work transparently against Anthropic
    /// upstreams.
    /// <https://docs.anthropic.com/en/api/messages#example-of-tool-use>
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    /// Extended-thinking output. Its readable text surfaces as the
    /// OpenAI-shape `message.reasoning_content`; text and signature are
    /// kept as the turn's reasoning state.
    /// <https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking>
    Thinking {
        thinking: String,
        signature: Option<String>,
    },
    /// Encrypted thinking, kept as reasoning state.
    RedactedThinking {
        data: String,
    },
    /// Any other content-block type (server-tool blocks, future
    /// additions), kept verbatim as reasoning state so an unknown block
    /// neither fails the parse nor is lost.
    Other(serde_json::Value),
}

impl<'de> Deserialize<'de> for AnthropicResponseBlock {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(d)?;
        let known = matches!(
            value.get("type").and_then(serde_json::Value::as_str),
            Some("text" | "tool_use" | "thinking" | "redacted_thinking")
        );
        if !known {
            return Ok(Self::Other(value));
        }
        Ok(
            match serde_json::from_value(value).map_err(serde::de::Error::custom)? {
                KnownResponseBlock::Text { text } => Self::Text { text },
                KnownResponseBlock::ToolUse { id, name, input } => {
                    Self::ToolUse { id, name, input }
                }
                KnownResponseBlock::Thinking {
                    thinking,
                    signature,
                } => Self::Thinking {
                    thinking,
                    signature,
                },
                KnownResponseBlock::RedactedThinking { data } => Self::RedactedThinking { data },
            },
        )
    }
}

// `#[serde(default)]` at the container level so a response missing any
// token counter deserializes rather than failing the whole body decode
// (same bug class as OpenAI usage, #474). The input and output counts stay
// `None` when omitted, apart from a reported `0`: only an omitted count is
// estimated.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct AnthropicUsage {
    pub input_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
    /// Tokens written to the prompt cache (1.25× input rate). Optional
    /// — present only on requests with cache_control segments. The API
    /// defines this and the next as nullable.
    pub cache_creation_input_tokens: Option<u32>,
    /// Tokens served from the prompt cache (0.10× input rate).
    pub cache_read_input_tokens: Option<u32>,
    /// `cache_creation_input_tokens` split by cache lifetime.
    #[serde(default)]
    pub cache_creation: Option<serde_json::Value>,
    #[serde(default)]
    pub output_tokens_details: Option<serde_json::Value>,
    #[serde(default)]
    pub speed: Option<serde_json::Value>,
    #[serde(default)]
    pub service_tier: Option<serde_json::Value>,
}

/// Reads a `usage` object through
/// [`aisix_gateway::chat::anthropic_usage_with_iterations`].
fn usage_with_iterations<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    let usage = serde_json::Value::deserialize(deserializer)?;
    if usage.is_null() {
        return Ok(None);
    }
    let usage = aisix_gateway::chat::anthropic_usage_with_iterations(&usage).into_owned();
    serde_json::from_value(usage)
        .map(Some)
        .map_err(serde::de::Error::custom)
}

/// [`response_into_chat_response_from`] for an upstream that is not an
/// official Claude publisher and names no provider key.
pub fn response_into_chat_response(raw: AnthropicResponse) -> ChatResponse {
    response_into_chat_response_from(raw, &ReasoningOrigin::new(Publisher::Other, ""))
}

/// The gateway response for an Anthropic Messages reply, with its thinking,
/// redacted thinking and unmodelled blocks kept in order as reasoning state
/// stamped with `origin`.
pub fn response_into_chat_response_from(
    raw: AnthropicResponse,
    origin: &ReasoningOrigin,
) -> ChatResponse {
    let mut saw_text_block = false;
    let text = raw
        .content
        .iter()
        .filter_map(|b| match b {
            AnthropicResponseBlock::Text { text } => {
                saw_text_block = true;
                Some(text.as_str())
            }
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("");
    // #395: when an Anthropic upstream returns only `tool_use` blocks
    // (no text block at all), surface `content: null` on the OpenAI
    // shape rather than `""` — same wire-shape parity fix as the OpenAI
    // passthrough. An explicit empty text block (`text: ""`) is distinct
    // and preserved as `Some("")`.
    let content = saw_text_block.then_some(text);

    // Translate Anthropic `tool_use` content blocks into OpenAI's
    // `message.tool_calls` shape so OpenAI-SDK callers see a
    // standard tool-call response. Field mapping per
    // <https://docs.anthropic.com/en/api/messages> and
    // <https://platform.openai.com/docs/api-reference/chat/object#chat-create-tool_calls>:
    //
    //   Anthropic                  OpenAI
    //   id          (string)   →   tool_calls[].id
    //   name        (string)   →   tool_calls[].function.name
    //   input       (object)   →   tool_calls[].function.arguments  (JSON-encoded string)
    //   (implicit)             →   tool_calls[].type: "function"
    //
    // `arguments` MUST be a JSON-encoded STRING in OpenAI's shape
    // (not the parsed object) so SDK consumers round-trip via
    // `JSON.parse(toolCall.function.arguments)`.
    let tool_calls: Vec<serde_json::Value> = raw
        .content
        .iter()
        .filter_map(|b| match b {
            AnthropicResponseBlock::ToolUse { id, name, input } => Some(serde_json::json!({
                "id": id,
                "type": "function",
                "function": {
                    "name": name,
                    // OpenAI emits `"{}"` (empty object) for no-args
                    // tool calls, not `"null"`. Normalise here so SDK
                    // consumers doing `JSON.parse(args)` get an
                    // object back even when Anthropic's `input`
                    // field is absent / null.
                    "arguments": match input {
                        serde_json::Value::Null => "{}".to_string(),
                        other => serde_json::to_string(other)
                            .unwrap_or_else(|_| "{}".to_string()),
                    },
                },
            })),
            _ => None,
        })
        .collect();
    let mut extra = serde_json::Map::new();
    if !tool_calls.is_empty() {
        extra.insert(
            "tool_calls".to_string(),
            serde_json::Value::Array(tool_calls),
        );
    }
    let reasoning = raw
        .content
        .iter()
        .filter_map(|b| match b {
            AnthropicResponseBlock::Thinking { thinking, .. } if !thinking.is_empty() => {
                Some(thinking.as_str())
            }
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    if !reasoning.is_empty() {
        extra.insert(
            "reasoning_content".to_string(),
            serde_json::Value::String(reasoning),
        );
    }
    let reasoning_blocks = raw
        .content
        .iter()
        .filter_map(|b| match b {
            AnthropicResponseBlock::Thinking {
                thinking,
                signature,
            } => Some(ReasoningItem::thinking(
                origin.clone(),
                thinking.clone(),
                signature.clone(),
            )),
            AnthropicResponseBlock::RedactedThinking { data } => {
                Some(ReasoningItem::redacted(origin.clone(), data.clone()))
            }
            AnthropicResponseBlock::Other(block) => Some(ReasoningItem::raw(
                origin.clone(),
                RawWire::Anthropic,
                block.clone(),
            )),
            _ => None,
        })
        .collect();

    if let Some(refusal) = refusal_explanation(&raw.stop_reason, &raw.stop_details) {
        extra.insert("refusal".to_string(), refusal.into());
    }

    let service_tier = raw
        .usage
        .as_ref()
        .and_then(|u| usage_service_tier(&u.speed, &u.service_tier));
    let usage = raw
        .usage
        .map(|u| {
            // Anthropic bills cache_creation / cache_read as input classes
            // *on top of* input_tokens, so `total_tokens` must fold them
            // in — `input + output` alone under-counts (#906). Cache
            // counters stay separate; Anthropic doesn't use OpenAI's
            // cached-prompt taxonomy (it defaults to 0).
            UsageStats {
                reasoning_tokens: aisix_gateway::chat::anthropic_thinking_tokens(
                    u.output_tokens_details.as_ref(),
                ),
                cache_creation_ttl: CacheCreationTtl::from_anthropic(u.cache_creation.as_ref()),
                reported: aisix_gateway::ReportedCounts {
                    prompt: u.input_tokens.is_some(),
                    completion: u.output_tokens.is_some(),
                },
                openai_details: usage_details(
                    u.cache_read_input_tokens.is_some(),
                    u.output_tokens_details.as_ref(),
                ),
                ..UsageStats::with_cache(
                    u.input_tokens.unwrap_or(0),
                    u.output_tokens.unwrap_or(0),
                    u.cache_creation_input_tokens.unwrap_or(0),
                    u.cache_read_input_tokens.unwrap_or(0),
                )
            }
        })
        .unwrap_or_default();

    ChatResponse {
        provider_fields: Default::default(),
        logprobs: None,
        more_choices: Vec::new(),
        id: raw.id,
        model: raw.model,
        message: ChatMessage {
            reasoning_blocks,
            role: Role::Assistant,
            content,
            content_blocks: None,
            name: None,
            tool_call_id: None,
            extra,
        },
        finish_reason: map_stop_reason(raw.stop_reason.as_deref()),
        usage,
        service_tier,
    }
}

/// [`cache_read_details`], and whether the upstream itemized its thinking
/// tokens, `0` included.
fn usage_details(
    cache_read: bool,
    output_details: Option<&serde_json::Value>,
) -> aisix_gateway::OpenAiUsageDetails {
    aisix_gateway::OpenAiUsageDetails {
        reasoning_tokens_reported: output_details
            .and_then(|d| d.get("thinking_tokens"))
            .is_some_and(serde_json::Value::is_u64),
        ..cache_read_details(cache_read)
    }
}

/// The marker that an upstream reported its cache hits, `0` included.
fn cache_read_details(reported: bool) -> aisix_gateway::OpenAiUsageDetails {
    aisix_gateway::OpenAiUsageDetails {
        cached_tokens_reported: reported,
        ..Default::default()
    }
}

/// Claude's `stop_reason` in OpenAI's `finish_reason` vocabulary, which
/// has no slot for a raw Anthropic value. `pause_turn` (a server tool
/// paused a long turn for the client to continue) ends this response
/// normally; `model_context_window_exceeded` is the context-window form of
/// running out of tokens; `schema_enforcement_failed` marks an answer to
/// discard, which Anthropic's own OpenAI-compatible endpoint calls `length`.
fn map_stop_reason(raw: Option<&str>) -> FinishReason {
    match raw {
        Some("end_turn") | Some("stop_sequence") | Some("pause_turn") | None => FinishReason::Stop,
        Some("max_tokens")
        | Some("model_context_window_exceeded")
        | Some("schema_enforcement_failed") => FinishReason::Length,
        Some("tool_use") => FinishReason::ToolCalls,
        Some("refusal") => FinishReason::ContentFilter,
        Some(other) => FinishReason::Other(other.to_string()),
    }
}

/// Why Claude refused, in words, for the `refusal` an OpenAI message says it
/// in: `content` is often empty then.
fn refusal_explanation<'a>(
    stop_reason: &Option<String>,
    stop_details: &'a Option<serde_json::Value>,
) -> Option<&'a str> {
    if stop_reason.as_deref() != Some("refusal") {
        return None;
    }
    stop_details
        .as_ref()?
        .get("explanation")?
        .as_str()
        .filter(|text| !text.is_empty())
}

/// The Messages `stop_reason` a chat answer ends with. A content filter is
/// Claude's `refusal`, and so is an answer the upstream marked as a
/// refusal, unless it ran out of tokens first.
fn anthropic_stop_reason(reason: &FinishReason, refused: bool) -> &'static str {
    match reason.standard() {
        FinishReason::Length => "max_tokens",
        FinishReason::ContentFilter => "refusal",
        _ if refused => "refusal",
        FinishReason::ToolCalls => "tool_use",
        FinishReason::Stop | FinishReason::Other(_) | FinishReason::Failed(_) => "end_turn",
    }
}

/// Streaming events from Anthropic. Only variants that can yield user-
/// visible output or terminate the stream are modeled here; the rest are
/// quietly dropped by the Bridge.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub enum AnthropicStreamEvent {
    #[serde(rename = "message_start")]
    MessageStart {
        message: AnthropicStreamStartMessage,
    },
    /// Opens a content block. Read for `tool_use` blocks, the only frame
    /// that carries a tool call's `id` and `name`. The block stays an
    /// untyped value so a block this decoder doesn't understand can never
    /// fail the stream.
    #[serde(rename = "content_block_start")]
    ContentBlockStart {
        #[serde(default)]
        index: Option<u64>,
        #[serde(default)]
        content_block: serde_json::Value,
    },
    /// Closes a content block. Read to give an argument-less tool call
    /// the `"{}"` arguments the non-streaming path reports for it.
    #[serde(rename = "content_block_stop")]
    ContentBlockStop {
        #[serde(default)]
        index: Option<u64>,
    },
    #[serde(rename = "content_block_delta")]
    ContentBlockDelta {
        /// The content block the delta belongs to. Read only to tell one
        /// thinking block from the next.
        #[serde(default)]
        index: Option<u64>,
        delta: AnthropicStreamDelta,
    },
    #[serde(rename = "message_delta")]
    MessageDelta {
        delta: AnthropicStreamMessageDelta,
        #[serde(default, deserialize_with = "usage_with_iterations")]
        usage: Option<AnthropicStreamUsage>,
    },
    #[serde(rename = "message_stop")]
    MessageStop,
    /// In-band error event — Anthropic reports mid-stream failures
    /// (`overloaded_error`, `api_error`, …) as an `event: error` frame
    /// inside the committed 200 stream instead of an HTTP status.
    /// Without this variant the frame fell into [`Self::Other`] and was
    /// silently swallowed: the connection then closed and the truncated
    /// stream looked like a clean completion (AISIX-Cloud#1222).
    #[serde(rename = "error")]
    Error { error: AnthropicStreamErrorBody },
    /// Catch-all for ping / unknown event types.
    #[serde(other)]
    Other,
}

/// A `tool_use` block opened by `content_block_start`: its id, its name,
/// and its `input` when the frame already carries a non-empty one (Claude
/// sends `{}` and streams the input as `input_json_delta` instead).
fn stream_tool_use(block: &serde_json::Value) -> Option<(&str, &str, Option<String>)> {
    if block.get("type")?.as_str()? != "tool_use" {
        return None;
    }
    let field = |k| {
        block
            .get(k)
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
    };
    let input = block
        .get("input")
        .and_then(serde_json::Value::as_object)
        .filter(|o| !o.is_empty())
        .map(|o| serde_json::Value::Object(o.clone()).to_string());
    Some((field("id"), field("name"), input))
}

/// Body of an in-band `event: error` frame:
/// `{"type":"error","error":{"type":"overloaded_error","message":"…"}}`.
#[derive(Debug, Deserialize)]
pub struct AnthropicStreamErrorBody {
    #[serde(rename = "type")]
    pub kind: Option<String>,
    #[serde(default)]
    pub message: Option<String>,
}

/// The HTTP status Anthropic documents for each error type — in-band
/// stream errors carry only the type token, and this is the same
/// mapping the HTTP (non-2xx) surface uses for those errors.
/// Reference: <https://docs.anthropic.com/en/api/errors>.
/// Unknown / absent types return `None`; the proxy treats a
/// status-less in-band error as a transient upstream fault.
pub fn anthropic_error_kind_status(kind: Option<&str>) -> Option<u16> {
    match kind? {
        "invalid_request_error" => Some(400),
        "authentication_error" => Some(401),
        "permission_error" => Some(403),
        "not_found_error" => Some(404),
        "request_too_large" => Some(413),
        "rate_limit_error" => Some(429),
        "api_error" => Some(500),
        "overloaded_error" => Some(529),
        _ => None,
    }
}

/// The failure a 2xx Anthropic-wire body reports in place of a message
/// (`{"type":"error","error":{...}}`), when its `error` reports one by the
/// shared rule ([`aisix_gateway::in_band_error_reported`]). An error that
/// names an Anthropic error type reads through that taxonomy; any other
/// (an aggregator's `{"code":502,"message":…}`) through the generic probe.
pub fn body_in_band_error(body: &serde_json::Value) -> Option<BridgeError> {
    let error = body.get("error")?;
    if !aisix_gateway::in_band_error_reported(error) {
        return None;
    }
    if error.get("type").is_some_and(serde_json::Value::is_string) {
        if let Ok(parsed) = serde_json::from_value::<AnthropicStreamErrorBody>(error.clone()) {
            return Some(stream_error_into_bridge_error(&parsed));
        }
    }
    aisix_gateway::capture_in_band_error_value(body, aisix_gateway::UpstreamWire::Anthropic)
}

/// Read a 2xx Anthropic-wire body and decode it as the success shape `T`,
/// unless it reports a failure ([`body_in_band_error`]), which is returned
/// instead.
pub async fn decode_success_body<T: serde::de::DeserializeOwned>(
    resp: reqwest::Response,
    started: std::time::Instant,
) -> Result<T, BridgeError> {
    let body = aisix_gateway::upstream_body(resp)
        .await
        .map_err(|e| aisix_gateway::upstream_body_read_error(&e, started))?;
    if let Some(err) = aisix_gateway::in_band_error_body(&body)
        .as_ref()
        .and_then(body_in_band_error)
    {
        return Err(err);
    }
    aisix_gateway::json::from_slice(&body)
        .map_err(|e| BridgeError::upstream_json_decode("Anthropic response", &e))
}

/// Convert an in-band `event: error` body into the typed
/// [`BridgeError::UpstreamInBand`]. Shared by the Anthropic bridge and
/// the Vertex Claude (`:streamRawPredict`) path — both speak the
/// Anthropic Messages wire, so the Anthropic taxonomy applies to the
/// envelope translation either way.
pub fn stream_error_into_bridge_error(err: &AnthropicStreamErrorBody) -> BridgeError {
    let cap = aisix_gateway::MAX_UPSTREAM_ERROR_MESSAGE_BYTES;
    let status = anthropic_error_kind_status(err.kind.as_deref());
    let kind = err
        .kind
        .as_deref()
        .map(|k| aisix_gateway::truncate_lossy(k, cap));
    let message = err
        .message
        .as_deref()
        .map(|m| aisix_gateway::truncate_lossy(m, cap));
    BridgeError::UpstreamInBand {
        status,
        message: message
            .clone()
            .unwrap_or_else(|| "upstream reported a stream error".to_string()),
        parsed: Some(Box::new(aisix_gateway::UpstreamErrorView {
            kind,
            message,
            code: None,
            param: None,
            native_body: None,
        })),
        wire: aisix_gateway::UpstreamWire::Anthropic,
    }
}

#[derive(Debug, Deserialize)]
pub struct AnthropicStreamStartMessage {
    pub id: String,
    pub model: String,
    /// `message_start` carries the prompt token count in `usage.input_tokens`.
    /// Anthropic only sends it on this first event, so we must capture it here
    /// or prompt tokens are lost for the whole stream (TPM/budget/telemetry).
    #[serde(default)]
    pub usage: Option<AnthropicStreamStartUsage>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicStreamStartUsage {
    #[serde(default)]
    pub input_tokens: Option<u32>,
    /// Cache write / read counters ride on `message_start` alongside
    /// `input_tokens` and are sent only there — capture them here or
    /// they're lost for the whole stream on the cross-protocol bridge
    /// path (#906).
    #[serde(default)]
    pub cache_creation_input_tokens: Option<u32>,
    #[serde(default)]
    pub cache_read_input_tokens: Option<u32>,
    #[serde(default)]
    pub cache_creation: Option<serde_json::Value>,
    #[serde(default)]
    pub speed: Option<serde_json::Value>,
    #[serde(default)]
    pub service_tier: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub enum AnthropicStreamDelta {
    #[serde(rename = "text_delta")]
    TextDelta { text: String },
    /// Extended-thinking text, surfaced as `delta.reasoning_content` and
    /// kept as reasoning state.
    #[serde(rename = "thinking_delta")]
    ThinkingDelta { thinking: String },
    /// The signature closing a thinking block, kept as reasoning state.
    #[serde(rename = "signature_delta")]
    SignatureDelta {
        #[serde(default)]
        signature: String,
    },
    /// A fragment of a `tool_use` block's JSON input.
    #[serde(rename = "input_json_delta")]
    InputJsonDelta {
        #[serde(default)]
        partial_json: String,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicStreamMessageDelta {
    #[serde(default)]
    pub stop_reason: Option<String>,
    #[serde(default)]
    pub stop_details: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicStreamUsage {
    #[serde(default)]
    pub output_tokens: Option<u32>,
    /// Cumulative input/cache counts on the terminal `message_delta` —
    /// newer Anthropic wire sends them there too, and for some relay
    /// backends it is the ONLY frame that carries them (AISIX-Cloud#952:
    /// `message_start` shipped no usable usage, so prompt tokens
    /// recorded as 0).
    #[serde(default)]
    pub input_tokens: Option<u32>,
    #[serde(default)]
    pub cache_creation_input_tokens: Option<u32>,
    #[serde(default)]
    pub cache_read_input_tokens: Option<u32>,
    #[serde(default)]
    pub cache_creation: Option<serde_json::Value>,
    #[serde(default)]
    pub output_tokens_details: Option<serde_json::Value>,
    #[serde(default)]
    pub speed: Option<serde_json::Value>,
    #[serde(default)]
    pub service_tier: Option<serde_json::Value>,
}

/// Rolling state the Bridge carries across a stream so chunks can be
/// tagged with the message id/model even though only the first event
/// carries them.
#[derive(Debug, Default)]
pub struct StreamState {
    /// Whether a chunk already carried `role`.
    role_sent: bool,
    pub id: String,
    pub model: String,
    /// Prompt tokens captured from `message_start`; folded into the usage
    /// emitted on the terminal `message_delta` so the final `UsageStats`
    /// carries both prompt and completion (and a correct total).
    pub input_tokens: u32,
    /// Whether a `message_start` or `message_delta` reported `input_tokens`.
    pub input_tokens_reported: bool,
    /// Cache write / read counters captured from `message_start`, carried
    /// onto the terminal usage so the bridge doesn't drop them (#906).
    pub cache_creation_tokens: u32,
    pub cache_read_tokens: u32,
    /// Whether an event reported `cache_read_input_tokens`, `0` included.
    pub cache_read_reported: bool,
    pub cache_creation_ttl: CacheCreationTtl,
    /// The tier the last `message_start` / `message_delta` usage reported,
    /// stamped on every chunk after it.
    pub service_tier: Option<ServiceTier>,
    /// Index of the last thinking block that produced text, and whether the
    /// current delta opens a later one — whose text then starts on a new
    /// line, as the non-streaming path joins blocks with `"\n"`.
    last_thinking_block: Option<u64>,
    thinking_block_changed: bool,
    /// One entry per `tool_use` block in arrival order: its content-block
    /// index and whether any argument text arrived for it. A block's
    /// position here is its OpenAI `tool_calls[].index`, so text or
    /// thinking blocks ahead of it don't shift the numbering.
    tool_blocks: Vec<(Option<u64>, bool)>,
    /// The tool block currently open, for frames that carry no `index`.
    open_tool: Option<usize>,
    /// The tool call the event last passed to [`Self::update`] emits for.
    event_tool: Option<usize>,
    /// The input and cache counts `message_start` reported, until a chunk
    /// carries them to the accounting (see [`Self::next_chunk`]).
    start_usage: Option<UsageStats>,
    /// Who the stream's reasoning state comes from; `None` reads as a
    /// publisher other than Claude with no provider key.
    origin: Option<ReasoningOrigin>,
    /// The content-block index of each reasoning item (thinking, redacted
    /// thinking, unmodelled block) in arrival order; a position here is the
    /// item's [`ReasoningDelta::index`].
    reasoning_items: Vec<Option<u64>>,
}

/// Whether a `content_block_start` block is reasoning state: thinking,
/// redacted thinking, or a block type this decoder does not model.
fn is_reasoning_block_start(block: &serde_json::Value) -> bool {
    block
        .get("type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|t| !matches!(t, "text" | "tool_use"))
}

impl StreamState {
    /// A stream whose reasoning state is stamped with `origin`.
    pub fn from_origin(origin: ReasoningOrigin) -> Self {
        Self {
            origin: Some(origin),
            ..Self::default()
        }
    }

    pub fn update(&mut self, event: &AnthropicStreamEvent) {
        self.event_tool = None;
        match event {
            AnthropicStreamEvent::MessageStart { message } => {
                self.tool_blocks.clear();
                self.open_tool = None;
                self.reasoning_items.clear();
                self.id = message.id.clone();
                self.model = message.model.clone();
                // Reset on every message_start so a later message_start without
                // usage can't leave a stale prompt-token count from a prior one.
                let input_tokens = message.usage.as_ref().and_then(|u| u.input_tokens);
                self.input_tokens_reported = input_tokens.is_some();
                self.input_tokens = input_tokens.unwrap_or(0);
                self.cache_creation_tokens = message
                    .usage
                    .as_ref()
                    .and_then(|u| u.cache_creation_input_tokens)
                    .unwrap_or(0);
                let cache_read = message
                    .usage
                    .as_ref()
                    .and_then(|u| u.cache_read_input_tokens);
                self.cache_read_reported = cache_read.is_some();
                self.cache_read_tokens = cache_read.unwrap_or(0);
                self.cache_creation_ttl = CacheCreationTtl::from_anthropic(
                    message
                        .usage
                        .as_ref()
                        .and_then(|u| u.cache_creation.as_ref()),
                );
                if let Some(tier) = message
                    .usage
                    .as_ref()
                    .and_then(|u| usage_service_tier(&u.speed, &u.service_tier))
                {
                    self.service_tier = Some(tier);
                }
                // Its `output_tokens` is a placeholder, not a count: the
                // completion is reported only by the terminal message_delta.
                self.start_usage = message.usage.as_ref().map(|_| UsageStats {
                    cache_creation_ttl: self.cache_creation_ttl,
                    reported: aisix_gateway::ReportedCounts {
                        prompt: self.input_tokens_reported,
                        completion: false,
                    },
                    openai_details: cache_read_details(self.cache_read_reported),
                    ..UsageStats::with_cache(
                        self.input_tokens,
                        0,
                        self.cache_creation_tokens,
                        self.cache_read_tokens,
                    )
                });
            }
            AnthropicStreamEvent::ContentBlockDelta {
                index,
                delta: AnthropicStreamDelta::ThinkingDelta { thinking },
            } if !thinking.is_empty() => {
                self.thinking_block_changed =
                    self.last_thinking_block.is_some() && self.last_thinking_block != *index;
                self.last_thinking_block = *index;
                self.register_reasoning(*index);
            }
            AnthropicStreamEvent::ContentBlockDelta {
                index,
                delta: AnthropicStreamDelta::SignatureDelta { signature },
            } if !signature.is_empty() => self.register_reasoning(*index),
            AnthropicStreamEvent::ContentBlockStart {
                index,
                content_block,
            } => {
                if is_reasoning_block_start(content_block) {
                    self.reasoning_items.push(*index);
                }
                self.open_tool = stream_tool_use(content_block).map(|(_, _, input)| {
                    self.tool_blocks.push((*index, input.is_some()));
                    self.tool_blocks.len() - 1
                });
                self.event_tool = self.open_tool;
            }
            AnthropicStreamEvent::ContentBlockDelta {
                index,
                delta: AnthropicStreamDelta::InputJsonDelta { partial_json },
            } if !partial_json.is_empty() => {
                self.event_tool = self.tool_position(*index);
                if let Some(pos) = self.event_tool {
                    self.tool_blocks[pos].1 = true;
                }
            }
            // A tool call no argument text arrived for is closed with "{}".
            AnthropicStreamEvent::ContentBlockStop { index } => {
                if let Some(pos) = self.tool_position(*index) {
                    if !self.tool_blocks[pos].1 {
                        self.tool_blocks[pos].1 = true;
                        self.event_tool = Some(pos);
                    }
                }
                self.open_tool = None;
            }
            // AISIX-Cloud#952: harvest cumulative input/cache counts from
            // the terminal message_delta too (max-wins) — some backends
            // report them only there. Runs before to_chunk() for the same
            // event, so the emitted UsageStats picks these up.
            AnthropicStreamEvent::MessageDelta {
                usage: Some(usage), ..
            } => {
                if let Some(t) = usage.input_tokens {
                    self.input_tokens = self.input_tokens.max(t);
                    self.input_tokens_reported = true;
                }
                if let Some(t) = usage.cache_creation_input_tokens {
                    self.cache_creation_tokens = self.cache_creation_tokens.max(t);
                }
                if let Some(t) = usage.cache_read_input_tokens {
                    self.cache_read_reported = true;
                    self.cache_read_tokens = self.cache_read_tokens.max(t);
                }
                self.cache_creation_ttl =
                    self.cache_creation_ttl
                        .max_fieldwise(&CacheCreationTtl::from_anthropic(
                            usage.cache_creation.as_ref(),
                        ));
                if let Some(tier) = usage_service_tier(&usage.speed, &usage.service_tier) {
                    self.service_tier = Some(tier);
                }
            }
            _ => {}
        }
    }

    /// A thinking delta whose block opened with no `content_block_start`.
    fn register_reasoning(&mut self, index: Option<u64>) {
        if !self.reasoning_items.contains(&index) {
            self.reasoning_items.push(index);
        }
    }

    /// The reasoning-item index of the block at content index `index`.
    fn reasoning_position(&self, index: Option<u64>) -> u32 {
        self.reasoning_items
            .iter()
            .rposition(|i| *i == index)
            .unwrap_or(self.reasoning_items.len().saturating_sub(1)) as u32
    }

    fn reasoning_origin(&self) -> ReasoningOrigin {
        self.origin
            .clone()
            .unwrap_or_else(|| ReasoningOrigin::new(Publisher::Other, ""))
    }

    fn reasoning_chunk(&self, index: Option<u64>, block: ReasoningBlock) -> ChatChunk {
        let mut chunk = self.tool_call_chunk(serde_json::Value::Null);
        chunk.delta.tool_calls = None;
        chunk.delta.reasoning_blocks = vec![ReasoningDelta {
            index: self.reasoning_position(index),
            item: ReasoningItem {
                origin: self.reasoning_origin(),
                block,
            },
        }];
        chunk
    }

    fn tool_position(&self, index: Option<u64>) -> Option<usize> {
        match index {
            Some(_) => self.tool_blocks.iter().rposition(|(i, _)| *i == index),
            None => self.open_tool,
        }
    }

    fn tool_call_chunk(&self, call: serde_json::Value) -> ChatChunk {
        ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: self.id.clone(),
            model: self.model.clone(),
            delta: ChatDelta {
                tool_calls: Some(vec![call]),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: self.service_tier.clone(),
            accounting_usage: None,
        }
    }

    /// [`Self::update`] then [`Self::to_chunk`] for one event, with the
    /// counts `message_start` reported attached to the first chunk after it
    /// as [`ChatChunk::accounting_usage`]. The client sees them only on the
    /// terminal `message_delta` usage, but a stream that stops before that
    /// event is still accounted with the input and cache counts the
    /// upstream reported, rather than an estimate. One that stops before
    /// even a first chunk is accounted from
    /// [`aisix_gateway::response_tap::note_started_usage`].
    ///
    /// The first chunk that shows the client something (its answer, or how
    /// it ended) opens the message with its `role`: OpenAI SDKs that
    /// accumulate a stream fail without one.
    pub fn next_chunk(&mut self, event: &AnthropicStreamEvent) -> Option<ChatChunk> {
        self.update(event);
        if matches!(event, AnthropicStreamEvent::MessageStart { .. }) {
            aisix_gateway::response_tap::note_started_usage(self.start_usage.clone());
        }
        let mut chunk = self.to_chunk(event)?;
        if let Some(start) = self.start_usage.take() {
            aisix_gateway::response_tap::note_started_usage(None);
            if chunk.usage.is_none() {
                chunk.accounting_usage = Some(start);
            }
        }
        let delta = &mut chunk.delta;
        if !self.role_sent
            && (delta.content.is_some()
                || delta.reasoning_content.is_some()
                || delta.tool_calls.is_some()
                || chunk.finish_reason.is_some())
        {
            delta.role = Some(Role::Assistant);
            self.role_sent = true;
        }
        Some(chunk)
    }

    /// Translate one event into an optional chunk to yield upstream.
    /// [`Self::update`] must have seen the event first.
    pub fn to_chunk(&self, event: &AnthropicStreamEvent) -> Option<ChatChunk> {
        match event {
            AnthropicStreamEvent::ContentBlockStart {
                index,
                content_block,
            } if is_reasoning_block_start(content_block) => {
                let block = match content_block
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                {
                    // Its text and signature arrive as deltas.
                    Some("thinking") => return None,
                    Some("redacted_thinking") => ReasoningBlock::Redacted {
                        data: content_block
                            .get("data")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                    },
                    _ => ReasoningBlock::Raw {
                        wire: RawWire::Anthropic,
                        block: content_block.clone(),
                    },
                };
                Some(self.reasoning_chunk(*index, block))
            }
            AnthropicStreamEvent::ContentBlockDelta {
                index,
                delta: AnthropicStreamDelta::SignatureDelta { signature },
            } if !signature.is_empty() => Some(self.reasoning_chunk(
                *index,
                ReasoningBlock::Thinking {
                    text: String::new(),
                    signature: Some(signature.clone()),
                },
            )),
            AnthropicStreamEvent::ContentBlockStart { content_block, .. } => {
                let (id, name, input) = stream_tool_use(content_block)?;
                Some(self.tool_call_chunk(serde_json::json!({
                    "index": self.event_tool?,
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": input.unwrap_or_default()},
                })))
            }
            AnthropicStreamEvent::ContentBlockDelta {
                delta: AnthropicStreamDelta::InputJsonDelta { partial_json },
                ..
            } => Some(self.tool_call_chunk(serde_json::json!({
                "index": self.event_tool?,
                "function": {"arguments": partial_json},
            }))),
            AnthropicStreamEvent::ContentBlockStop { .. } => {
                Some(self.tool_call_chunk(serde_json::json!({
                    "index": self.event_tool?,
                    "function": {"arguments": "{}"},
                })))
            }
            AnthropicStreamEvent::ContentBlockDelta {
                delta: AnthropicStreamDelta::TextDelta { text },
                ..
            } => Some(ChatChunk {
                provider_fields: Default::default(),
                choice_index: 0,
                logprobs: None,
                id: self.id.clone(),
                model: self.model.clone(),
                delta: ChatDelta {
                    reasoning_blocks: Vec::new(),
                    extra: Default::default(),
                    role: None,
                    content: Some(text.clone()),
                    tool_calls: None,
                    reasoning_content: None,
                    audio: None,
                },
                finish_reason: None,
                usage: None,
                service_tier: self.service_tier.clone(),
                accounting_usage: None,
            }),
            AnthropicStreamEvent::ContentBlockDelta {
                index,
                delta: AnthropicStreamDelta::ThinkingDelta { thinking },
            } if !thinking.is_empty() => Some(ChatChunk {
                provider_fields: Default::default(),
                choice_index: 0,
                logprobs: None,
                id: self.id.clone(),
                model: self.model.clone(),
                delta: ChatDelta {
                    reasoning_blocks: self
                        .reasoning_chunk(
                            *index,
                            ReasoningBlock::Thinking {
                                text: thinking.clone(),
                                signature: None,
                            },
                        )
                        .delta
                        .reasoning_blocks,
                    extra: Default::default(),
                    role: None,
                    content: None,
                    tool_calls: None,
                    reasoning_content: Some(if self.thinking_block_changed {
                        format!("\n{thinking}")
                    } else {
                        thinking.clone()
                    }),
                    audio: None,
                },
                finish_reason: None,
                usage: None,
                service_tier: self.service_tier.clone(),
                accounting_usage: None,
            }),
            AnthropicStreamEvent::MessageDelta { delta, usage } => {
                let finish = delta
                    .stop_reason
                    .as_deref()
                    .map(|r| map_stop_reason(Some(r)));
                // A delta reporting only its input count still carries it;
                // the completion stays unreported for the estimate to fill.
                let usage = usage
                    .as_ref()
                    .filter(|u| u.output_tokens.is_some() || u.input_tokens.is_some())
                    .map(|u| UsageStats {
                        cache_creation_ttl: self.cache_creation_ttl,
                        reported: aisix_gateway::ReportedCounts {
                            prompt: self.input_tokens_reported,
                            completion: u.output_tokens.is_some(),
                        },
                        reasoning_tokens: aisix_gateway::chat::anthropic_thinking_tokens(
                            u.output_tokens_details.as_ref(),
                        ),
                        openai_details: usage_details(
                            self.cache_read_reported,
                            u.output_tokens_details.as_ref(),
                        ),
                        ..UsageStats::with_cache(
                            self.input_tokens,
                            u.output_tokens.unwrap_or(0),
                            self.cache_creation_tokens,
                            self.cache_read_tokens,
                        )
                    });
                if finish.is_none() && usage.is_none() {
                    return None;
                }
                let mut closing = ChatDelta::default();
                if let Some(refusal) = refusal_explanation(&delta.stop_reason, &delta.stop_details)
                {
                    closing.extra.insert("refusal".into(), refusal.into());
                }
                Some(ChatChunk {
                    provider_fields: Default::default(),
                    choice_index: 0,
                    logprobs: None,
                    id: self.id.clone(),
                    model: self.model.clone(),
                    delta: closing,
                    finish_reason: finish,
                    usage,
                    service_tier: self.service_tier.clone(),
                    accounting_usage: None,
                })
            }
            _ => None,
        }
    }

    pub fn is_terminal(event: &AnthropicStreamEvent) -> bool {
        matches!(event, AnthropicStreamEvent::MessageStop)
    }
}

// ─────────────────────────────────────────────────────────────────────
// Inbound translation — Anthropic protocol  →  internal ChatFormat.
//
// Used by the proxy's /v1/messages handler when the Model targeted by
// the request points at a non-Anthropic upstream: we accept the
// Anthropic-shaped body, translate to ChatFormat, and dispatch through
// the Hub. The reverse direction (ChatFormat → Anthropic wire request)
// is handled by `split_system` + `build_request` for the
// Anthropic-upstream case above.
//
// Content-block coverage (#722, matching LiteLLM's
// `LiteLLMAnthropicMessagesAdapter.translate_anthropic_messages_to_openai`):
// `text`, `image` (base64 + url), `document` (→ image_url data URL, the
// LiteLLM mapping), assistant `tool_use` (→ OpenAI `tool_calls`), and
// `tool_result` (→ a `role:"tool"` message; string / single-text /
// multi-block content forms). An assistant turn's `thinking` blocks
// replay as its `reasoning_content` — the slot OpenAI-compatible
// reasoning models read their own earlier chain-of-thought from, and
// which some of them require back on every prior turn of a tool-using
// conversation. Their signatures have no slot there and drop, as do
// `redacted_thinking` blocks (provider ciphertext, no readable text).
// The top-level `thinking` config key maps to `reasoning_effort`, see
// `translate_extras_to_openai_shape`.

#[derive(Debug, thiserror::Error)]
pub enum AnthropicInboundError {
    #[error("body is not a JSON object")]
    NotAnObject,
    #[error("missing or non-string `model` field")]
    MissingModel,
    #[error("missing or non-array `messages` field")]
    MissingMessages,
    #[error("messages[{idx}] missing `role`")]
    MessageMissingRole { idx: usize },
    #[error("messages[{idx}] role {role:?} is not 'user', 'assistant' or 'system'")]
    UnsupportedRole { idx: usize, role: String },
    #[error("messages[{idx}].content must be a string or an array of content blocks")]
    UnsupportedContent { idx: usize },
    #[error("`system` field must be a string or an array of text blocks")]
    UnsupportedSystem,
    #[error("`{field}` must be {expected}")]
    InvalidField {
        field: &'static str,
        expected: &'static str,
    },
}

/// What a parsed body is going to be used for.
///
/// The two answers differ in exactly one place — an assistant turn's
/// `thinking` blocks — and that difference is the whole reason this enum
/// exists. A body bridged to a non-Anthropic upstream carries them as the
/// turn's `reasoning_content`; a body handed to the guardrail chain reads
/// them as the turn's text, so the two callers must not share one parse.
#[derive(Clone, Copy, PartialEq, Eq)]
enum InboundUse {
    /// The result is translated onto the OpenAI wire and sent upstream.
    Dispatch,
    /// The result is scan text for the input guardrail chain and is never
    /// sent anywhere.
    Scan,
}

/// Leading marker of the attribution line some Anthropic-native clients
/// prepend to the system prompt.
///
/// The line is metadata for Anthropic's own billing and telemetry — no
/// other provider reads it — and clients emit it as the first line of the
/// system prompt. Matched case-insensitively: the name is header-shaped,
/// and a client that capitalises it the way HTTP does would otherwise
/// bypass the strip with no signal.
const BILLING_HEADER_PREFIX: &str = "x-anthropic-billing-header:";

/// Whether [`strip_billing_header_attribution`] takes the first line out of
/// this system text.
pub fn starts_with_billing_header(text: &str) -> bool {
    text.trim_start()
        .get(..BILLING_HEADER_PREFIX.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(BILLING_HEADER_PREFIX))
}

/// What is left of one system text once the attribution line is removed.
enum SystemText<'a> {
    /// No attribution line here — the text stands exactly as written.
    Unchanged,
    /// The line was removed; this is what followed it.
    Remainder(&'a str),
    /// The text was the attribution line and nothing else.
    Empty,
}

/// Remove a leading attribution line from one system text.
///
/// Line-granular on purpose, for both wire shapes. The marker prefixes a
/// line, not necessarily a whole block or a whole string: a client that
/// puts the line and its real system prompt in the same block would
/// otherwise lose the prompt entirely, which is a far worse failure than
/// the cache miss this exists to prevent.
fn without_billing_header_line(text: &str) -> SystemText<'_> {
    // Leading whitespace belongs to the line being removed, so the cut is
    // measured from `trimmed`. Cutting the raw text instead would split at
    // a leading newline and leave the attribution line itself in place.
    let trimmed = text.trim_start();
    if !starts_with_billing_header(trimmed) {
        return SystemText::Unchanged;
    }
    match trimmed.split_once('\n') {
        // A remainder that is only whitespace is nothing surviving, not a
        // prompt: keeping it would put a blank `system` on the wire, and
        // Anthropic-protocol upstreams reject an empty text block.
        Some((_, rest)) if !rest.trim().is_empty() => SystemText::Remainder(rest),
        // No newline: the client emits the attribution as its own line, so
        // a text that starts with the marker and never ends the line is
        // the attribution and nothing else.
        _ => SystemText::Empty,
    }
}

/// Rewrite a tool-call id Claude would refuse ([`claude_tool_call_id`]).
fn portable_tool_id(id: &mut serde_json::Value) {
    if let Some(Cow::Owned(portable)) = id.as_str().map(claude_tool_call_id) {
        *id = portable.into();
    }
}

/// Make a `/v1/messages` history another upstream answered part of one a
/// Claude model takes, returning the body unchanged (borrowed) when it
/// already is: no thinking block without a signature
/// ([`strip_unsigned_thinking_blocks`]), and tool-call ids in Claude's
/// character set ([`claude_tool_call_id`]), a call and its result alike.
pub fn claude_history(body: &serde_json::Value) -> Cow<'_, serde_json::Value> {
    use serde_json::Value;
    let body = strip_unsigned_thinking_blocks(body);
    fn id_field(block: &Value) -> Option<&'static str> {
        match block.get("type").and_then(Value::as_str)? {
            "tool_use" => Some("id"),
            "tool_result" => Some("tool_use_id"),
            _ => None,
        }
    }
    // A Gemini thought signature rides behind the id, and leaves with it.
    let base = |id: &str| aisix_gateway::tool_calls::strip_thought_signature(id).to_owned();
    let refused = |block: &Value| {
        id_field(block)
            .and_then(|field| block.get(field)?.as_str())
            .is_some_and(|id| matches!(claude_tool_call_id(&base(id)), Cow::Owned(_)))
    };
    let messages = body.get("messages").and_then(Value::as_array);
    if !messages.into_iter().flatten().any(|m| {
        m.get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| blocks.iter().any(refused))
    }) {
        return body;
    }
    let mut body = body.into_owned();
    let messages = body.get_mut("messages").and_then(Value::as_array_mut);
    for block in messages
        .into_iter()
        .flatten()
        .filter_map(|m| m.get_mut("content").and_then(Value::as_array_mut))
        .flatten()
        .filter(|block| refused(block))
    {
        if let Some(id) = id_field(block).and_then(|field| block.get_mut(field)) {
            *id = base(id.as_str().unwrap_or_default()).into();
            portable_tool_id(id);
        }
    }
    Cow::Owned(body)
}

/// Drop every `thinking` block without a signature from an Anthropic
/// `/v1/messages` body, returning it unchanged (borrowed) when there is none.
///
/// Callers apply this only when the resolved upstream is Anthropic's own
/// API (`dispatch::is_first_party_anthropic`) or Claude on a cloud platform.
/// The gateway renders an OpenAI-compatible upstream's reasoning as a
/// thinking block with `signature: ""`, because that upstream issued no
/// signature; a client replays the block verbatim or without the empty
/// field, and Anthropic rejects any thinking block whose signature does not
/// verify — anywhere in the history — with a 400.
/// Signed blocks and `redacted_thinking` are kept. An assistant message
/// left with no content is removed, since Anthropic rejects an empty
/// `content` array and combines the consecutive same-role turns its
/// removal leaves.
fn strip_unsigned_thinking_blocks(body: &serde_json::Value) -> Cow<'_, serde_json::Value> {
    use serde_json::Value;
    let is_unsigned = |b: &Value| {
        b.get("type").and_then(Value::as_str) == Some("thinking")
            && b.get("signature")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty)
    };
    let carries_one = body
        .get("messages")
        .and_then(Value::as_array)
        .is_some_and(|msgs| {
            msgs.iter().any(|m| {
                m.get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|blocks| blocks.iter().any(is_unsigned))
            })
        });
    if !carries_one {
        return Cow::Borrowed(body);
    }
    let mut body = body.clone();
    if let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) {
        msgs.retain_mut(
            |m| match m.get_mut("content").and_then(Value::as_array_mut) {
                Some(blocks) if blocks.iter().any(is_unsigned) => {
                    blocks.retain(|b| !is_unsigned(b));
                    !blocks.is_empty()
                }
                _ => true,
            },
        );
    }
    Cow::Owned(body)
}

/// Where a native `/v1/messages` body is forwarded, for the reasoning-state
/// envelopes its history carries ([`replay_envelopes`]).
#[derive(Debug, Clone, Copy)]
pub enum EnvelopeTarget<'a> {
    /// An official Claude publisher, which refuses any signature or
    /// redacted data it did not issue.
    Claude,
    /// Any other endpoint that speaks the Messages wire, served by this
    /// provider key.
    Other { provider_key: &'a str },
}

/// Prepare the reasoning-state envelopes in a replayed Messages history for
/// a natively forwarded body. An envelope never reaches an upstream:
///
/// - for a Claude target every `thinking` block signed with one and every
///   `redacted_thinking` block carrying one is removed;
/// - for another endpoint, a block whose envelope opens under `key` to a
///   signature or redacted data that endpoint's provider key produced
///   ([`seal_reasoning_blocks`]) gets it back in place. Anything else
///   degrades to what that endpoint accepts today: a `thinking` block
///   loses its signature (the empty one the block shape requires), and a
///   `redacted_thinking` block is removed.
///
/// An assistant message left with no blocks is removed.
pub fn replay_envelopes<'a>(
    body: &'a serde_json::Value,
    key: Option<&EnvelopeKey>,
    target: EnvelopeTarget<'_>,
) -> Cow<'a, serde_json::Value> {
    use serde_json::Value;
    let sealed = |b: &Value| {
        match b.get("type").and_then(Value::as_str) {
            Some("thinking") => b.get("signature"),
            Some("redacted_thinking") => b.get("data"),
            _ => None,
        }
        .and_then(Value::as_str)
        .is_some_and(is_envelope)
    };
    let carries_one = body
        .get("messages")
        .and_then(Value::as_array)
        .is_some_and(|msgs| {
            msgs.iter().any(|m| {
                m.get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|blocks| blocks.iter().any(sealed))
            })
        });
    if !carries_one {
        return Cow::Borrowed(body);
    }
    let restored = |block: &Value| -> Option<String> {
        let EnvelopeTarget::Other { provider_key } = target else {
            return None;
        };
        let field = if block.get("type").and_then(Value::as_str) == Some("thinking") {
            "signature"
        } else {
            "data"
        };
        let state = TurnState::open(block.get(field)?.as_str()?, key?)?;
        state
            .items
            .into_iter()
            .filter(|item| {
                !provider_key.is_empty()
                    && item.origin.provider_key.as_deref() == Some(provider_key)
            })
            .find_map(|item| match (field, item.block) {
                ("signature", ReasoningBlock::Thinking { signature, .. }) => {
                    signature.filter(|s| !s.is_empty())
                }
                ("data", ReasoningBlock::Redacted { data }) => Some(data),
                _ => None,
            })
    };
    let mut body = body.clone();
    if let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) {
        msgs.retain_mut(
            |m| match m.get_mut("content").and_then(Value::as_array_mut) {
                Some(blocks) if blocks.iter().any(sealed) => {
                    blocks.retain_mut(|b| {
                        if !sealed(b) {
                            return true;
                        }
                        let is_thinking = b.get("type").and_then(Value::as_str) == Some("thinking");
                        match (restored(b), target) {
                            (_, EnvelopeTarget::Claude) => false,
                            (Some(original), _) => {
                                b[if is_thinking { "signature" } else { "data" }] = original.into();
                                true
                            }
                            (None, _) if is_thinking => {
                                b["signature"] = "".into();
                                true
                            }
                            (None, _) => false,
                        }
                    });
                    !blocks.is_empty()
                }
                _ => true,
            },
        );
    }
    Cow::Owned(body)
}

/// Seal the signature or redacted data of one Anthropic content block (a
/// response block, or a streamed `content_block_start` block) that a
/// non-Claude Messages endpoint returned, so the client holds an envelope
/// only `provider_key` gets back ([`replay_envelopes`]). Only the signature
/// or data is carried; the readable text stays the client's. Returns
/// whether the block changed.
pub fn seal_reasoning_block(
    block: &mut serde_json::Value,
    key: &EnvelopeKey,
    provider_key: &str,
) -> bool {
    use serde_json::Value;
    let origin = ReasoningOrigin::new(Publisher::Other, provider_key);
    let (field, item) = match block.get("type").and_then(Value::as_str) {
        Some("thinking") => match block.get("signature").and_then(Value::as_str) {
            Some(sig) if !sig.is_empty() && !is_envelope(sig) => (
                "signature",
                ReasoningItem::thinking(origin, String::new(), Some(sig.to_owned())),
            ),
            _ => return false,
        },
        Some("redacted_thinking") => match block.get("data").and_then(Value::as_str) {
            Some(data) if !data.is_empty() && !is_envelope(data) => {
                ("data", ReasoningItem::redacted(origin, data.to_owned()))
            }
            _ => return false,
        },
        _ => return false,
    };
    let Some(envelope) = (TurnState {
        items: vec![item],
        fields: None,
    })
    .seal(key) else {
        return false;
    };
    block[field] = envelope.into();
    true
}

/// [`seal_reasoning_block`] over every block of a Messages response body.
pub fn seal_reasoning_blocks(body: &mut serde_json::Value, key: &EnvelopeKey, provider_key: &str) {
    if let Some(blocks) = body
        .get_mut("content")
        .and_then(serde_json::Value::as_array_mut)
    {
        for block in blocks {
            seal_reasoning_block(block, key, provider_key);
        }
    }
}

/// Seal a streamed event of a non-Claude Messages endpoint in place: the
/// signature of a `signature_delta`, and the block a `content_block_start`
/// opens ([`seal_reasoning_block`]). Returns whether the event changed.
pub fn seal_reasoning_event(
    event: &mut serde_json::Value,
    key: &EnvelopeKey,
    provider_key: &str,
) -> bool {
    use serde_json::Value;
    match event.get("type").and_then(Value::as_str) {
        Some("content_block_start") => event
            .get_mut("content_block")
            .is_some_and(|block| seal_reasoning_block(block, key, provider_key)),
        Some("content_block_delta") => {
            let Some(delta) = event
                .get_mut("delta")
                .filter(|d| d.get("type").and_then(Value::as_str) == Some("signature_delta"))
            else {
                return false;
            };
            let mut block = serde_json::json!({
                "type": "thinking",
                "signature": delta.get("signature").cloned().unwrap_or(Value::Null),
            });
            if !seal_reasoning_block(&mut block, key, provider_key) {
                return false;
            }
            delta["signature"] = block["signature"].take();
            true
        }
        _ => false,
    }
}

/// Drop the client's billing-header attribution line from an Anthropic
/// `/v1/messages` body's `system` field, returning the body unchanged
/// (borrowed) when there is nothing to drop.
///
/// Callers apply this only when the resolved upstream is NOT Anthropic's
/// own first-party API (`dispatch::is_first_party_anthropic`). The line
/// carries a segment that varies per request in some deployments, and it
/// sits at the very start of the system prompt, so forwarding it to any
/// other provider changes the prefix of every prompt and defeats that
/// provider's prompt cache for the whole conversation — while the line
/// itself means nothing there.
///
/// Only `system` is rewritten; `messages` is never touched, because a
/// caller may legitimately quote the line inside conversation content and
/// removing it there would alter what the model is asked about.
///
/// Both wire shapes of `system` are handled, and both remove the LINE
/// rather than its container: a string keeps whatever followed it, and an
/// array block keeps its remaining text along with its `cache_control`.
/// A block or a string left with nothing is dropped, and a `system` left
/// with no blocks at all is removed outright rather than sent empty.
///
/// A block qualifies by carrying a `text` string, not by declaring
/// `type: "text"` — that is what [`parse_inbound`] flattens into the
/// prompt, and a block this gateway would forward has to be a block it
/// would also consider.
pub fn strip_billing_header_attribution(body: &serde_json::Value) -> Cow<'_, serde_json::Value> {
    use serde_json::Value;

    let Some(system) = body.get("system") else {
        return Cow::Borrowed(body);
    };

    let replacement = match system {
        Value::Array(blocks) => {
            let mut changed = false;
            let mut kept: Vec<Value> = Vec::with_capacity(blocks.len());
            for block in blocks {
                let verdict = block
                    .get("text")
                    .and_then(Value::as_str)
                    .map(without_billing_header_line);
                match verdict {
                    None | Some(SystemText::Unchanged) => kept.push(block.clone()),
                    Some(SystemText::Remainder(rest)) => {
                        changed = true;
                        let mut rewritten = block.clone();
                        if let Some(obj) = rewritten.as_object_mut() {
                            obj.insert("text".to_string(), Value::String(rest.to_string()));
                        }
                        kept.push(rewritten);
                    }
                    Some(SystemText::Empty) => changed = true,
                }
            }
            if !changed {
                return Cow::Borrowed(body);
            }
            (!kept.is_empty()).then_some(Value::Array(kept))
        }
        Value::String(s) => match without_billing_header_line(s) {
            SystemText::Unchanged => return Cow::Borrowed(body),
            SystemText::Remainder(rest) => Some(Value::String(rest.to_string())),
            SystemText::Empty => None,
        },
        _ => return Cow::Borrowed(body),
    };

    let mut outbound = body.clone();
    let obj = outbound
        .as_object_mut()
        .expect("`system` was read from an object");
    match replacement {
        Some(v) => {
            obj.insert("system".to_string(), v);
        }
        None => {
            obj.shift_remove("system");
        }
    }
    Cow::Owned(outbound)
}

/// Parse an Anthropic `POST /v1/messages` JSON body into the gateway's
/// internal [`ChatFormat`], for **cross-provider dispatch**. The `system`
/// field is folded into a leading system message. Message content blocks
/// translate to their OpenAI equivalents (see the module comment above for
/// the per-block map); a user message whose blocks include `tool_result`s
/// expands into the preceding `role:"tool"` messages OpenAI expects.
/// Unrecognized top-level keys (`metadata`, `tools`, `tool_choice`, etc.)
/// flow into `ChatFormat::extra` for `translate_extras_to_openai_shape`.
///
/// Assistant `thinking` blocks become the turn's `reasoning_content`;
/// `redacted_thinking` blocks are dropped. Use
/// [`parse_inbound_request_for_scan`] for a guardrail scan, which reads the
/// thinking text as part of the turn's text instead.
pub fn parse_inbound_request(
    body: &serde_json::Value,
) -> Result<ChatFormat, AnthropicInboundError> {
    parse_inbound(
        body,
        InboundUse::Dispatch,
        CacheMarkers::Drop,
        EnvelopeReplay::NONE,
    )
}

/// What a translation does with the caller's `cache_control` prompt-cache
/// markers.
///
/// They are kept only for an upstream that reads them — a Claude or Amazon
/// Nova model behind a platform adapter ([`aisix_gateway::Bridge::reads_cache_markers`]).
/// Every other upstream gets the request exactly as before: no marker, and
/// the plain-string shapes a marker would otherwise force into content-part
/// arrays, which several OpenAI-compatible upstreams reject.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheMarkers {
    Drop,
    Keep,
}

/// [`parse_inbound_request`] that, under [`CacheMarkers::Keep`], carries each
/// `cache_control` marker into the chat form where the bridges that read
/// one look for it:
///
/// - a `system` block (top-level or a mid-conversation system turn) → the
///   matching `text` part of the system message, which then holds its text
///   as parts;
/// - a user `text` / `image` / `document` block → the matching content part;
/// - an assistant `text` block → the matching text part of the turn;
/// - an assistant `tool_use` block → its `tool_calls[]` entry;
/// - a `tool_result` block → the `role:"tool"` message it becomes, as a
///   message-level `cache_control`.
///
/// Tool definitions are translated by [`translate_extras_to_openai_shape_with`].
/// A `thinking` block's marker is not carried: replayed reasoning has no
/// block of its own on the translated wires.
pub fn parse_inbound_request_with(
    body: &serde_json::Value,
    markers: CacheMarkers,
) -> Result<ChatFormat, AnthropicInboundError> {
    parse_inbound(body, InboundUse::Dispatch, markers, EnvelopeReplay::NONE)
}

/// Where a replayed reasoning-state envelope
/// ([`aisix_gateway::reasoning_envelope`]) is opened, and the provider key
/// of the attempt it is restored for.
#[derive(Debug, Clone, Copy)]
pub struct EnvelopeReplay<'a> {
    pub key: Option<&'a EnvelopeKey>,
    pub provider_key: &'a str,
}

impl EnvelopeReplay<'_> {
    pub const NONE: EnvelopeReplay<'static> = EnvelopeReplay {
        key: None,
        provider_key: "",
    };
}

/// [`parse_inbound_request_with`] that also opens each envelope a replayed
/// `thinking` signature or `redacted_thinking` data carries and gives the
/// assistant turn the part of it the attempt's provider key can read
/// ([`TurnState::restore_onto`]). An envelope that does not open carries
/// nothing; the block's readable text is replayed as before.
pub fn parse_inbound_request_replaying(
    body: &serde_json::Value,
    markers: CacheMarkers,
    replay: EnvelopeReplay<'_>,
) -> Result<ChatFormat, AnthropicInboundError> {
    parse_inbound(body, InboundUse::Dispatch, markers, replay)
}

/// The same parse, for the **input guardrail scan**: an assistant turn's
/// `thinking` blocks contribute their text.
///
/// Reasoning replayed by the caller is text entering the model like any
/// other, so the scan has to see it; the dispatch parse carries it in
/// `reasoning_content` instead, which the upstream body needs and the
/// scan text does not double-count. The same goes for what a conversion
/// has no place for but Anthropic itself reads: a `document`'s inline text,
/// `title` and `context`, and replayed `mcp_tool_use` / `mcp_tool_result`
/// blocks. `redacted_thinking`
/// carries only the provider's encrypted `data` blob — there is no
/// plaintext in it for a scan to read, so it contributes nothing here (a
/// mask-action hit inside either block is forwarded unchanged — see
/// `redact::redact_anthropic_content`).
pub fn parse_inbound_request_for_scan(
    body: &serde_json::Value,
) -> Result<ChatFormat, AnthropicInboundError> {
    parse_inbound(
        body,
        InboundUse::Scan,
        CacheMarkers::Drop,
        EnvelopeReplay::NONE,
    )
}

fn parse_inbound(
    body: &serde_json::Value,
    purpose: InboundUse,
    markers: CacheMarkers,
    replay: EnvelopeReplay<'_>,
) -> Result<ChatFormat, AnthropicInboundError> {
    use serde_json::Value;
    let obj = body.as_object().ok_or(AnthropicInboundError::NotAnObject)?;

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .ok_or(AnthropicInboundError::MissingModel)?
        .to_string();

    let raw_messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or(AnthropicInboundError::MissingMessages)?;

    let mut messages: Vec<ChatMessage> = Vec::with_capacity(raw_messages.len() + 1);
    let mut failed_tool_results = Vec::new();
    // The effort in force at the end of the conversation, when a message
    // changed it; Chat has one effort per request.
    let mut turn_effort = None;
    let last_user = raw_messages
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"));

    // `system`: prepend as leading system message. Anthropic accepts
    // string OR array of text blocks; we accept both shapes.
    if let Some(system) = obj.get("system") {
        if let Some(msg) = system_block_message(system, markers) {
            messages.push(msg);
        } else {
            let system_text = match system {
                Value::String(s) => s.clone(),
                Value::Array(blocks) => {
                    let mut parts = Vec::new();
                    for block in blocks {
                        if let Some(text) = block.get("text").and_then(Value::as_str) {
                            parts.push(text);
                        }
                    }
                    parts.join("\n")
                }
                Value::Null => String::new(),
                _ => return Err(AnthropicInboundError::UnsupportedSystem),
            };
            if !system_text.is_empty() {
                messages.push(ChatMessage::system(system_text));
            }
        }
    }

    for (idx, m) in raw_messages.iter().enumerate() {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .ok_or(AnthropicInboundError::MessageMissingRole { idx })?;

        if role == "system" && purpose == InboundUse::Dispatch {
            turn_effort = m.pointer("/output_config/effort").or(turn_effort);
            // Anthropic stops rendering a turn-scoped message once a later
            // user message exists, and an effort-only one renders nothing.
            let cleared = m.get("clear_at").and_then(Value::as_str) == Some("next_user_message")
                && last_user > Some(idx);
            let empty = m.get("output_config").is_some()
                && m.get("content").is_none_or(|c| {
                    c.is_null() || c == "" || c.as_array().is_some_and(Vec::is_empty)
                });
            if cleared || empty {
                continue;
            }
        }

        match (role, m.get("content")) {
            ("user", Some(Value::String(s))) => messages.push(ChatMessage::user(s.clone())),
            ("assistant", Some(Value::String(s))) => {
                messages.push(ChatMessage::assistant(s.clone()))
            }
            ("system", Some(Value::String(s))) => messages.push(ChatMessage::system(s.clone())),
            ("user", Some(Value::Array(blocks))) => {
                let failed = translate_user_blocks(blocks, purpose, markers, &mut messages);
                failed_tool_results.extend(failed);
            }
            ("assistant", Some(Value::Array(blocks))) => {
                messages.push(translate_assistant_blocks(blocks, purpose, markers, replay));
            }
            ("system", Some(Value::Array(blocks))) => {
                let content = m.get("content").unwrap_or(&Value::Null);
                messages.push(
                    system_block_message(content, markers).unwrap_or_else(|| {
                        ChatMessage::system(blocks_text(blocks, TextJoin::Lines))
                    }),
                );
            }
            ("user" | "assistant" | "system", _) => {
                return Err(AnthropicInboundError::UnsupportedContent { idx })
            }
            (other, _) => {
                return Err(AnthropicInboundError::UnsupportedRole {
                    idx,
                    role: other.to_string(),
                })
            }
        }
    }

    let mut chat = ChatFormat::new(model, messages);
    chat.failed_tool_results = failed_tool_results;

    if purpose == InboundUse::Dispatch {
        chat.translated_from_other_api = true;
        // Translated, the body can no longer reach Anthropic to be judged
        // there, so a value of the wrong type is refused here, naming the
        // field. The scan parse leaves the judgement to the passthrough's
        // upstream.
        let invalid = |field, expected| AnthropicInboundError::InvalidField { field, expected };
        let present = |key| obj.get(key).filter(|v| !v.is_null());
        if let Some(v) = present("temperature") {
            chat.temperature = Some(v.as_f64().ok_or(invalid("temperature", "a number"))?);
        }
        if let Some(v) = present("top_p") {
            chat.top_p = Some(v.as_f64().ok_or(invalid("top_p", "a number"))?);
        }
        if let Some(v) = present("max_tokens") {
            chat.max_tokens = Some(v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or(
                invalid(
                    "max_tokens",
                    "a non-negative integer no larger than 4294967295",
                ),
            )?);
        }
        if let Some(v) = present("stream") {
            chat.stream = Some(v.as_bool().ok_or(invalid("stream", "a boolean"))?);
        }
        if let Some(v) = present("top_k") {
            chat.top_k = Some(
                v.as_u64()
                    .ok_or(invalid("top_k", "a non-negative integer"))?,
            );
        }
        let thinking = present("thinking");
        let thinking_type = thinking.and_then(|t| t.get("type")).and_then(Value::as_str);
        chat.thoughts_requested = matches!(thinking_type, Some("enabled" | "adaptive"))
            && thinking
                .and_then(|t| t.get("display"))
                .and_then(Value::as_str)
                != Some("omitted")
            && thinking
                .and_then(|t| t.get("budget_tokens"))
                .and_then(Value::as_u64)
                != Some(0);
        if thinking_type == Some("enabled") {
            if let Some(v) = thinking
                .and_then(|t| t.get("budget_tokens"))
                .filter(|v| !v.is_null())
            {
                chat.thinking_budget_tokens = Some(
                    v.as_u64()
                        .ok_or(invalid("thinking.budget_tokens", "a non-negative integer"))?,
                );
            }
        }
    } else {
        chat.temperature = obj.get("temperature").and_then(Value::as_f64);
        chat.top_p = obj.get("top_p").and_then(Value::as_f64);
        chat.max_tokens = obj
            .get("max_tokens")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok());
        chat.stream = obj.get("stream").and_then(Value::as_bool);
    }

    // Pass remaining keys through `extra` so future bridges can use
    // them. We deliberately don't whitelist — bridges that don't
    // understand a key just ignore it.
    for (key, value) in obj {
        if !matches!(
            key.as_str(),
            "model" | "messages" | "system" | "temperature" | "top_p" | "max_tokens" | "stream"
        ) {
            chat.extra.insert(key.clone(), value.clone());
        }
    }
    if let Some(effort) = turn_effort.filter(|e| e.is_string()) {
        let config = chat
            .extra
            .entry("output_config")
            .or_insert_with(|| Value::Object(Default::default()));
        if let Some(config) = config.as_object_mut() {
            config.insert("effort".into(), effort.clone());
        }
    }

    Ok(chat)
}

/// Preserve instruction blocks on the targets that read cache markers.
fn system_block_message(system: &serde_json::Value, markers: CacheMarkers) -> Option<ChatMessage> {
    let blocks = system.as_array()?;
    if markers == CacheMarkers::Drop || (blocks.len() <= 1 && !blocks.iter().any(has_cache_control))
    {
        return None;
    }
    let parts: Vec<serde_json::Value> = blocks
        .iter()
        .filter_map(|block| {
            let text = block.get("text").and_then(serde_json::Value::as_str)?;
            Some(with_marker_of(
                serde_json::json!({"type": "text", "text": text}),
                block,
                markers,
            ))
        })
        .collect();
    let mut msg = ChatMessage::system(String::new());
    msg.content = None;
    msg.content_blocks = Some(parts);
    Some(msg)
}

fn has_cache_control(block: &serde_json::Value) -> bool {
    block
        .get("cache_control")
        .is_some_and(|marker| !marker.is_null())
}

/// `part` with the `cache_control` marker `source` carries, under
/// [`CacheMarkers::Keep`].
fn with_marker_of(
    mut part: serde_json::Value,
    source: &serde_json::Value,
    markers: CacheMarkers,
) -> serde_json::Value {
    if markers == CacheMarkers::Keep {
        if let (Some(marker), Some(obj)) = (source.get("cache_control"), part.as_object_mut()) {
            obj.insert("cache_control".into(), marker.clone());
        }
    }
    part
}

/// Translate one Anthropic `image` or `document` block into an OpenAI
/// content part. A document becomes a `file` part, the only Chat part that
/// carries a PDF: its bytes in `file_data`, or its URL in `file_id` for the
/// bridge to resolve. An image becomes an `image_url` part.
fn openai_media_part_from_anthropic(block: &serde_json::Value) -> Option<serde_json::Value> {
    use serde_json::Value;
    let source = block.get("source")?;
    let document = block.get("type").and_then(Value::as_str) == Some("document");
    let filename = || {
        block
            .get("title")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .unwrap_or("document.pdf")
    };
    let url = match source.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let data = source.get("data").and_then(Value::as_str)?;
            let media_type = source.get("media_type").and_then(Value::as_str);
            if document {
                let media_type = media_type.unwrap_or("application/pdf");
                return Some(serde_json::json!({
                    "type": "file",
                    "file": {
                        "file_data": format!("data:{media_type};base64,{data}"),
                        "filename": filename(),
                    },
                }));
            }
            let media_type = media_type.unwrap_or("application/octet-stream");
            format!("data:{media_type};base64,{data}")
        }
        Some("url") => {
            let url = source.get("url").and_then(Value::as_str)?;
            if document {
                return Some(serde_json::json!({
                    "type": "file",
                    "file": {"file_id": url, "filename": filename()},
                }));
            }
            url.to_string()
        }
        _ => return None,
    };
    Some(serde_json::json!({"type": "image_url", "image_url": {"url": url}}))
}

/// The text of a `document` block: its `title` and `context`, then what a
/// `text` or `content` source holds inline.
fn document_texts(block: &serde_json::Value) -> Vec<&str> {
    use serde_json::Value;
    fn string(v: Option<&Value>) -> Option<&str> {
        v.and_then(Value::as_str)
    }
    let mut texts: Vec<&str> = [block.get("title"), block.get("context")]
        .into_iter()
        .filter_map(string)
        .collect();
    if let Some(source) = block.get("source") {
        match string(source.get("type")) {
            Some("text") => texts.extend(string(source.get("data"))),
            Some("content") => texts.extend(content_texts(source.get("content"))),
            _ => {}
        }
    }
    texts
}

/// The text of a `search_result` block: its `title` and its content's.
fn search_result_texts(block: &serde_json::Value) -> Vec<&str> {
    let title = block.get("title").and_then(serde_json::Value::as_str);
    let mut texts: Vec<&str> = title.into_iter().collect();
    texts.extend(content_texts(block.get("content")));
    texts
}

/// The texts of a content value: a bare string, or its `text`, `document`
/// and `search_result` blocks.
fn content_texts(content: Option<&serde_json::Value>) -> Vec<&str> {
    use serde_json::Value;
    match content {
        Some(Value::String(s)) => vec![s],
        Some(Value::Array(blocks)) => blocks
            .iter()
            .flat_map(|block| match block.get("type").and_then(Value::as_str) {
                Some("text") => block
                    .get("text")
                    .and_then(Value::as_str)
                    .into_iter()
                    .collect(),
                Some("document") => document_texts(block),
                Some("search_result") => search_result_texts(block),
                _ => Vec::new(),
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// One `text`, `image`, `document` or `search_result` block of a user turn
/// or tool result as OpenAI content parts. A document that holds its text
/// inline and a search result, which have no part of their own there, are
/// text parts (then the document's images); the scan reads every document
/// that way. `None` for a block with no part to become.
fn content_parts(block: &serde_json::Value, purpose: InboundUse) -> Option<Vec<serde_json::Value>> {
    use serde_json::Value;
    let text_parts = |texts: Vec<&str>| {
        texts
            .into_iter()
            .map(|t| serde_json::json!({"type": "text", "text": t}))
            .collect::<Vec<_>>()
    };
    match block.get("type").and_then(Value::as_str)? {
        "text" => Some(text_parts(
            block
                .get("text")
                .and_then(Value::as_str)
                .into_iter()
                .collect(),
        )),
        "search_result" => Some(text_parts(search_result_texts(block))),
        "document" if purpose == InboundUse::Scan => Some(text_parts(document_texts(block))),
        "document"
            if matches!(
                block.pointer("/source/type").and_then(Value::as_str),
                Some("text" | "content")
            ) =>
        {
            let mut parts = text_parts(document_texts(block));
            let nested = block.pointer("/source/content").and_then(Value::as_array);
            parts.extend(
                nested
                    .into_iter()
                    .flatten()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("image"))
                    .filter_map(openai_media_part_from_anthropic),
            );
            Some(parts)
        }
        "image" | "document" => openai_media_part_from_anthropic(block).map(|part| vec![part]),
        _ => None,
    }
}

/// Whether the scan keeps `block`'s text as parts of its own beside the
/// message's joined text.
fn scanned_apart(block: &serde_json::Value, purpose: InboundUse) -> bool {
    purpose == InboundUse::Scan
        && matches!(
            block.get("type").and_then(serde_json::Value::as_str),
            Some("document" | "search_result")
        )
}

/// Translate one Anthropic assistant `tool_use` block into an OpenAI
/// `tool_calls[]` entry (`arguments` is the JSON-*encoded* input). The scan
/// reads a block no upstream could be sent.
fn tool_call_from_tool_use(
    block: &serde_json::Value,
    purpose: InboundUse,
    markers: CacheMarkers,
) -> Option<serde_json::Value> {
    let scan = purpose == InboundUse::Scan;
    let field = |key| {
        let value = block.get(key).and_then(serde_json::Value::as_str);
        value.or(scan.then_some(""))
    };
    let id = field("id")?;
    let name = field("name")?;
    let mut call = serde_json::json!({
        "id": id,
        "type": "function",
        "function": {"name": name},
    });
    // Moved in: `json!` would copy the text.
    call["function"]["arguments"] = match block.get("input") {
        Some(input) => aisix_gateway::json::to_string(input),
        None => "{}".to_string(),
    }
    .into();
    Some(with_marker_of(call, block, markers))
}

/// Translate one Anthropic `tool_result` block into the OpenAI
/// `role:"tool"` message. Content forms: absent → "", string → string,
/// text-only array → its text, one line per block; an array carrying images
/// or files keeps them as content parts — mapped the way a user turn's
/// are ([`content_parts`]) — beside its text parts, for each provider
/// bridge to place.
fn tool_message_from_tool_result(
    block: &serde_json::Value,
    purpose: InboundUse,
    markers: CacheMarkers,
) -> ChatMessage {
    use serde_json::Value;
    let tool_use_id = block
        .get("tool_use_id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();

    let (content, content_blocks) = match block.get("content") {
        Some(Value::String(s)) => (Some(s.clone()), None),
        Some(Value::Array(items)) => {
            let mut text = String::new();
            let mut parts: Vec<Value> = Vec::new();
            let mut has_media = false;
            for item in items {
                let Some(converted) = content_parts(item, purpose) else {
                    tracing::debug!(
                        block_type = ?item.get("type"),
                        "dropping unsupported tool_result item on cross-provider dispatch",
                    );
                    continue;
                };
                for part in converted {
                    match part.get("text").and_then(Value::as_str) {
                        Some(t) => TextJoin::Lines.push(&mut text, t),
                        None => has_media = true,
                    }
                    has_media |= scanned_apart(item, purpose);
                    parts.push(part);
                }
            }
            (Some(text), has_media.then_some(parts))
        }
        _ => (Some(String::new()), None),
    };

    // The result travels as one block, so a marker on the block or on any
    // item of its `content` sets the breakpoint after it.
    let marker = block.get("cache_control").or_else(|| {
        block
            .get("content")?
            .as_array()?
            .iter()
            .find_map(|item| item.get("cache_control"))
    });
    let mut extra = serde_json::Map::new();
    if let (CacheMarkers::Keep, Some(marker)) = (markers, marker) {
        extra.insert("cache_control".into(), marker.clone());
    }
    let mut message = ChatMessage {
        reasoning_blocks: Vec::new(),
        role: Role::Tool,
        content,
        content_blocks,
        name: None,
        tool_call_id: (!tool_use_id.is_empty()).then_some(tool_use_id),
        extra,
    };
    // The text is the text parts' own; hold it once.
    message.drop_derived_content();
    message
}

/// Expand one Anthropic user message's content blocks. `tool_result`
/// blocks become individual `role:"tool"` messages emitted BEFORE the
/// user turn (OpenAI requires tool messages to directly follow the
/// assistant `tool_calls` turn); the remaining text/image/document
/// blocks form the user message itself. Returns the indices in `out` of
/// the results marked `is_error`.
fn translate_user_blocks(
    blocks: &[serde_json::Value],
    purpose: InboundUse,
    markers: CacheMarkers,
    out: &mut Vec<ChatMessage>,
) -> Vec<usize> {
    use serde_json::Value;
    let mut tool_messages: Vec<ChatMessage> = Vec::new();
    let mut failed: Vec<usize> = Vec::new();
    let mut parts: Vec<Value> = Vec::new();
    let mut text = String::new();
    // Media, or a part carrying a kept marker: either needs the parts array.
    let mut non_text = false;

    for block in blocks {
        let marked = markers == CacheMarkers::Keep && has_cache_control(block);
        match block.get("type").and_then(Value::as_str) {
            Some("tool_result") => {
                if block.get("is_error").and_then(Value::as_bool) == Some(true) {
                    failed.push(out.len() + tool_messages.len());
                }
                tool_messages.push(tool_message_from_tool_result(block, purpose, markers))
            }
            Some("mcp_tool_result") if purpose == InboundUse::Scan => {
                tool_messages.push(tool_message_from_tool_result(block, purpose, markers))
            }
            other => {
                let Some(mut converted) = content_parts(block, purpose) else {
                    tracing::debug!(
                        block_type = ?other,
                        "dropping unsupported Anthropic content block on cross-provider dispatch",
                    );
                    continue;
                };
                // The marker covers the block, so it follows its last part.
                if let Some(last) = converted.pop() {
                    converted.push(with_marker_of(last, block, markers));
                    non_text |= marked || scanned_apart(block, purpose);
                }
                for part in converted {
                    match part.get("text").and_then(Value::as_str) {
                        Some(t) => TextJoin::Lines.push(&mut text, t),
                        None => non_text = true,
                    }
                    parts.push(part);
                }
            }
        }
    }

    let had_tool_messages = !tool_messages.is_empty();
    out.append(&mut tool_messages);

    if !parts.is_empty() {
        let mut msg = ChatMessage::user(text);
        if non_text {
            // Mixed/multimodal content rides the raw OpenAI parts array;
            // `content` keeps the joined text for guardrail scans
            // and non-block bridges.
            msg.content_blocks = Some(parts);
            // The text is the text blocks' own; hold it once.
            msg.drop_derived_content();
        }
        out.push(msg);
    } else if !had_tool_messages {
        // Preserve the pre-#722 behavior for a message whose blocks all
        // fell through: an empty user turn (rather than dropping the
        // message and shifting the conversation structure).
        out.push(ChatMessage::user(String::new()));
    }
    failed
}

/// Collapse one Anthropic assistant message's content blocks into a
/// ChatMessage: text concatenates, `tool_use` becomes OpenAI
/// `tool_calls`. `thinking` blocks become the turn's `reasoning_content`
/// for [`InboundUse::Dispatch`] and contribute to its text for
/// [`InboundUse::Scan`]. For dispatch, a signed `thinking` block and a
/// `redacted_thinking` block are also kept as the turn's Claude reasoning
/// state, which a Claude target takes back as sent.
fn translate_assistant_blocks(
    blocks: &[serde_json::Value],
    purpose: InboundUse,
    markers: CacheMarkers,
    replay: EnvelopeReplay<'_>,
) -> ChatMessage {
    use serde_json::Value;
    let mut text = String::new();
    let mut text_parts: Vec<Value> = Vec::new();
    let mut marked_text = false;
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut reasoning: Vec<&str> = Vec::new();
    let mut reasoning_blocks: Vec<ReasoningItem> = Vec::new();
    let mut carried: Vec<TurnState> = Vec::new();
    let mut open_envelope = |value: &str| {
        carried.extend(replay.key.and_then(|key| TurnState::open(value, key)));
    };
    let replayed = ReasoningOrigin {
        publisher: Publisher::Claude,
        provider_key: None,
    };

    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = block.get("text").and_then(Value::as_str) {
                    text.push_str(t);
                    // Without markers the turn keeps the joined text alone.
                    if markers == CacheMarkers::Keep {
                        marked_text |= has_cache_control(block);
                        text_parts.push(with_marker_of(
                            serde_json::json!({"type": "text", "text": t}),
                            block,
                            markers,
                        ));
                    }
                }
            }
            Some("tool_use") => {
                if let Some(tc) = tool_call_from_tool_use(block, purpose, markers) {
                    tool_calls.push(tc);
                } else {
                    tracing::debug!(
                        "dropping malformed tool_use block (missing id/name) on \
                         cross-provider dispatch",
                    );
                }
            }
            Some("mcp_tool_use") if purpose == InboundUse::Scan => {
                tool_calls.extend(tool_call_from_tool_use(block, purpose, markers));
            }
            // Its own line of the scanned text, so it neither joins nor
            // splits the turn's.
            Some("mcp_tool_result") if purpose == InboundUse::Scan => {
                for t in content_texts(block.get("content")) {
                    text.push('\n');
                    text.push_str(t);
                    text.push('\n');
                }
            }
            Some("thinking") => {
                if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                    match purpose {
                        InboundUse::Scan => text.push_str(t),
                        InboundUse::Dispatch => {
                            if !t.is_empty() {
                                reasoning.push(t);
                            }
                            let signature = block
                                .get("signature")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty());
                            if let Some(envelope) = signature.filter(|s| is_envelope(s)) {
                                open_envelope(envelope);
                            } else if let Some(signature) = signature {
                                reasoning_blocks.push(ReasoningItem::thinking(
                                    replayed.clone(),
                                    t.to_owned(),
                                    Some(signature.to_owned()),
                                ));
                            }
                        }
                    }
                }
            }
            Some("redacted_thinking") => {
                if let (InboundUse::Dispatch, Some(data)) = (
                    purpose,
                    block
                        .get("data")
                        .and_then(Value::as_str)
                        .filter(|d| !d.is_empty()),
                ) {
                    if is_envelope(data) {
                        open_envelope(data);
                    } else {
                        reasoning_blocks
                            .push(ReasoningItem::redacted(replayed.clone(), data.to_owned()));
                    }
                }
            }
            other => {
                tracing::debug!(
                    block_type = ?other,
                    "dropping unsupported Anthropic content block on cross-provider dispatch",
                );
            }
        }
    }

    let mut msg = ChatMessage::assistant(text);
    if marked_text {
        // The marker sits on one text block of the turn, so the turn keeps
        // its text as parts.
        msg.content_blocks = Some(text_parts);
        msg.drop_derived_content();
    }
    if !tool_calls.is_empty() {
        if msg.content.as_deref() == Some("") {
            // OpenAI's canonical history shape for a pure tool-call turn
            // is `content: null`.
            msg.content = None;
        }
        msg.extra.insert(
            "tool_calls".to_string(),
            serde_json::Value::Array(tool_calls),
        );
    }
    if !reasoning.is_empty() {
        msg.extra.insert(
            "reasoning_content".to_string(),
            Value::String(reasoning.join("\n")),
        );
    }
    msg.reasoning_blocks = reasoning_blocks;
    for state in carried {
        state.restore_onto(&mut msg, replay.provider_key);
    }
    msg
}

// ─────────────────────────────────────────────────────────────────────
// Outbound translation — internal ChatResponse  →  Anthropic JSON.

/// The Anthropic-shape `usage` view of the gateway's canonical
/// [`UsageStats`], for a response rendered back to a `/v1/messages`
/// client (AISIX-Cloud#1405).
///
/// The Anthropic client-facing half of the usage projection, mirroring
/// the OpenAI half in `render.rs` / `responses_bridge.rs`. Both read the
/// SAME definitions on [`UsageStats`] — see the "Client-facing protocol
/// projections" block there for why an upstream's shape must never reach
/// a client unconverted, and why summing (rather than picking) the two
/// cache representations is what keeps an ensemble aggregate right.
///
/// LiteLLM's `/v1/messages` adapter derives the same three numbers; it
/// subtracts BOTH cache counters from `prompt_tokens` because its single
/// `Usage` object has already folded the Anthropic-shape counters in,
/// which ours deliberately has not.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct AnthropicInputUsage {
    /// `usage.input_tokens` — non-cached input.
    input_tokens: u32,
    cache_creation_input_tokens: u32,
    cache_read_input_tokens: u32,
    /// The upstream reported its cache hits, `0` included.
    cache_read_reported: bool,
}

impl AnthropicInputUsage {
    fn from_usage(u: &UsageStats) -> Self {
        Self {
            input_tokens: u.anthropic_input_tokens(),
            cache_creation_input_tokens: u.anthropic_cache_creation_input_tokens(),
            cache_read_input_tokens: u.anthropic_cache_read_input_tokens(),
            cache_read_reported: u.openai_details.cached_tokens_reported,
        }
    }

    /// Add the cache counters to an Anthropic `usage` object, omitting each
    /// when zero and not reported as such: an upstream that reports no prompt cache at all
    /// must not be handed a fabricated `0` the client would read as
    /// "cache reported, nothing hit".
    fn insert_cache_fields(&self, usage: &mut serde_json::Map<String, serde_json::Value>) {
        if self.cache_creation_input_tokens > 0 {
            usage.insert(
                "cache_creation_input_tokens".into(),
                self.cache_creation_input_tokens.into(),
            );
        }
        if self.cache_read_input_tokens > 0 || self.cache_read_reported {
            usage.insert(
                "cache_read_input_tokens".into(),
                self.cache_read_input_tokens.into(),
            );
        }
    }
}

/// Add how much of the output was reasoning, when the upstream reported it.
fn insert_thinking_tokens(
    usage: &mut serde_json::Map<String, serde_json::Value>,
    tokens: u32,
    reported: bool,
) {
    if tokens > 0 || reported {
        usage.insert(
            "output_tokens_details".into(),
            serde_json::json!({"thinking_tokens": tokens}),
        );
    }
}

/// Render an internal [`ChatResponse`] as the JSON an Anthropic
/// `/v1/messages` client expects. The reverse of
/// `response_into_chat_response`. `model_display_name` is the
/// operator-facing model name the client requested — we echo it back
/// rather than leaking the actual upstream id (e.g. `gpt-4o`) when
/// the underlying provider isn't Anthropic.
pub fn chat_response_into_anthropic_json(
    resp: &ChatResponse,
    model_display_name: &str,
) -> Result<serde_json::Value, BridgeError> {
    chat_response_into_anthropic_json_with(resp, model_display_name, None)
}

/// The fields of a chat message a Messages response renders itself (the
/// readable reasoning under each name an upstream gives it, rendered as the
/// thinking text), and the generated media (`images`, `audio`) it discards;
/// whatever else an upstream put on the message travels in the turn's
/// envelope.
const MESSAGES_RENDERED_FIELDS: &[&str] = &[
    "tool_calls",
    "reasoning_content",
    "reasoning",
    "reasoning_text",
    "refusal",
    "images",
    "audio",
];

/// The reasoning state of a translated turn a Messages client cannot be
/// shown, sealed for it to hand back
/// ([`aisix_gateway::reasoning_envelope`]): every reasoning item another
/// publisher produced and the message fields Messages does not render, as
/// returned by `provider_key`'s upstream. Claude's own thinking is rendered
/// as its own blocks instead. `None` when there is none, or no key.
pub fn messages_turn_envelope(
    message: &ChatMessage,
    provider_key: &str,
    key: Option<&EnvelopeKey>,
) -> Option<String> {
    TurnState {
        items: message
            .reasoning_blocks
            .iter()
            .filter(|item| item.origin.publisher != Publisher::Claude)
            .cloned()
            .collect(),
        fields: CarriedFields::unrendered(&message.extra, MESSAGES_RENDERED_FIELDS, provider_key),
    }
    .seal(key?)
}

/// [`chat_response_into_anthropic_json`] carrying the turn's sealed
/// reasoning state (`envelope`, from [`messages_turn_envelope`]): as the
/// `signature` of the thinking block holding the readable reasoning, or,
/// when there is none, as the `data` of a `redacted_thinking` block.
///
/// A tool call whose arguments are not JSON is an error: a `tool_use` block
/// has no place for the text, and the client would run the tool without it.
pub fn chat_response_into_anthropic_json_with(
    resp: &ChatResponse,
    model_display_name: &str,
    envelope: Option<&str>,
) -> Result<serde_json::Value, BridgeError> {
    let refusal = resp
        .message
        .extra
        .get("refusal")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    let stop_reason = anthropic_stop_reason(&resp.finish_reason, refusal.is_some());

    let mut content: Vec<serde_json::Value> = Vec::new();

    // The upstream's reasoning leads, as Anthropic orders a thinking block
    // ahead of the text and tool_use it produced. Claude's own thinking
    // comes back as it was issued, signature and redacted blocks included,
    // so the client can replay it. Reasoning from anyone else carries no
    // signature the client could replay to Claude: its block is signed with
    // the turn's envelope, or with the empty string the block shape still
    // requires when there is none.
    let claude_blocks: Vec<serde_json::Value> = resp
        .message
        .reasoning_blocks
        .iter()
        .filter_map(ReasoningItem::claude_block)
        .map(|b| b.anthropic_json())
        .collect();
    let mut envelope = envelope;
    if !claude_blocks.is_empty() {
        content.extend(claude_blocks);
    } else if let Some(reasoning) = resp.message.reasoning_text() {
        content.push(serde_json::json!({
            "type": "thinking",
            "thinking": reasoning,
            "signature": envelope.take().unwrap_or_default(),
        }));
    }
    if let Some(data) = envelope {
        content.push(serde_json::json!({"type": "redacted_thinking", "data": data}));
    }

    if let Some(text) = resp.message.text().filter(|s| !s.is_empty()) {
        content.push(serde_json::json!({"type": "text", "text": text}));
    }
    // A refusal is the model's answer in its own field; Claude writes its
    // refusal as text.
    if let Some(refusal) = refusal {
        content.push(serde_json::json!({"type": "text", "text": refusal}));
    }

    // Translate OpenAI-shape tool_calls from message.extra into
    // Anthropic tool_use content blocks so Anthropic clients see
    // the tool invocations the model requested.
    if let Some(tool_calls) = resp
        .message
        .extra
        .get("tool_calls")
        .and_then(|v| v.as_array())
    {
        content.extend(tool_use_blocks_from_openai(tool_calls, |arguments| {
            tool_arguments(arguments).ok_or_else(|| {
                BridgeError::UpstreamDecodeWithPublicMessage(
                    "upstream returned tool call arguments that are not valid JSON".into(),
                )
            })
        })?);
    }

    let input = AnthropicInputUsage::from_usage(&resp.usage);
    let mut usage = serde_json::Map::new();
    usage.insert("input_tokens".into(), input.input_tokens.into());
    usage.insert("output_tokens".into(), resp.usage.completion_tokens.into());
    input.insert_cache_fields(&mut usage);
    insert_thinking_tokens(
        &mut usage,
        resp.usage.reasoning_tokens,
        resp.usage.openai_details.reasoning_tokens_reported,
    );

    Ok(serde_json::json!({
        "id": resp.id,
        "type": "message",
        "role": "assistant",
        "model": model_display_name,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": serde_json::Value::Null,
        "usage": serde_json::Value::Object(usage),
    }))
}

// ─────────────────────────────────────────────────────────────────────
// Streaming SSE encoder — internal ChatChunk stream  →  Anthropic
// SSE events.
//
// State machine:
//   1. First chunk that carries reasoning, content, tool calls or a
//      finish_reason → emit `message_start`.
//   2. Reasoning opens a `thinking` block, text a `text` block, tool
//      calls `tool_use` blocks, each with its `content_block_start`
//      followed by deltas. One block is open at a time: opening the next
//      first closes the one before it (`content_block_stop`). Of parallel
//      tool calls, whose fragments may interleave, one streams live and
//      the others are collected and written whole when it closes.
//   3. Chunk carrying `finish_reason` → emit `content_block_stop` for
//      every block still open, `message_delta` (with stop_reason + final
//      usage), then `message_stop`. After `finished` flips true the
//      encoder is silent.
//
// Reference: https://docs.anthropic.com/en/api/streaming

/// One Anthropic SSE event, ready to be written to the wire as
/// `event: {event}\ndata: {data}\n\n`.
#[derive(Debug, Clone)]
pub struct AnthropicSseEvent {
    pub event: &'static str,
    data: EventData,
}

#[derive(Debug, Clone)]
enum EventData {
    Json(serde_json::Value),
    /// JSON text, of a [`content_delta_event`].
    Written(String),
}

impl AnthropicSseEvent {
    fn new(event: &'static str, data: serde_json::Value) -> Self {
        Self {
            event,
            data: EventData::Json(data),
        }
    }

    pub fn to_sse_string(&self) -> String {
        let json;
        let data = match &self.data {
            EventData::Json(value) => {
                json = serde_json::to_string(value).expect("serde_json::Value always serializes");
                &json
            }
            EventData::Written(data) => data,
        };
        ["event: ", self.event, "\ndata: ", data, "\n\n"].concat()
    }
}

/// One streamed tool call: what of it has arrived and is not written yet.
#[derive(Debug, Default)]
struct ToolCallState {
    id: String,
    name: String,
    /// Argument text not written yet.
    arguments: String,
    /// Its tool_use block has been opened.
    started: bool,
}

impl ToolCallState {
    /// A tool_use block opens with both.
    fn is_named(&self) -> bool {
        !self.id.is_empty() && !self.name.is_empty()
    }
}

/// State machine for re-encoding a stream of internal `ChatChunk`s as
/// Anthropic SSE events.
#[derive(Debug)]
pub struct AnthropicSseEncoder {
    message_id: String,
    model_display_name: String,
    initial_input_tokens: u32,
    sent_message_start: bool,
    /// Index of the open thinking content block (if any).
    thinking_block_index: Option<usize>,
    /// The reasoning item a Claude thinking block that is open belongs to,
    /// so the next item opens a block of its own and its signature lands
    /// on the right one.
    thinking_item: Option<u32>,
    /// Index of the open text content block (if any).
    text_block_index: Option<usize>,
    /// A text or tool_use block has been opened.
    content_started: bool,
    finished: bool,
    /// Next content-block index to assign (shared across thinking, text
    /// and tool_use blocks).
    next_block_index: usize,
    /// Per-OpenAI-delta-index tool call state.
    tool_calls: std::collections::BTreeMap<u64, ToolCallState>,
    /// The call whose tool_use block is open, and that block's index.
    open_tool: Option<(u64, usize)>,
    /// Reasoning that arrived while a tool_use block was open, written as
    /// its own thinking block once the tool_use blocks close.
    held_reasoning: String,
    /// Text that arrived while a tool_use block was open.
    held_text: String,
    /// Claude's signature for the held reasoning, and redacted thinking that
    /// arrived while a tool_use block was open, written with it.
    held_signature: Option<String>,
    held_redacted: Vec<String>,
    /// The upstream streamed a `refusal`, so the answer ends as one.
    refused: bool,
    /// Stop reason captured at the `finish_reason` chunk while the
    /// closing `message_delta`/`message_stop` pair is withheld for the
    /// usage-only frame an OpenAI-compatible upstream sends after it, or
    /// the end of the stream. Usage reported up to the stop chunk is
    /// provisional: vLLM with `--enable-force-include-usage` reports a
    /// running count on every chunk and the cache hit only on the last.
    pending_stop_reason: Option<&'static str>,
    /// Best-known cumulative usage across all chunks. Max semantics —
    /// robust to providers that double-emit usage.
    seen_input_tokens: u32,
    /// Whether a usage frame reported the input count, `0` included.
    input_tokens_reported: bool,
    seen_output_tokens: u32,
    /// Cache counters seen on the stream, in both of `UsageStats`'
    /// representations — folded into the Anthropic shape by
    /// [`AnthropicInputUsage`] when the closing pair is built
    /// (AISIX-Cloud#1405).
    seen_cached_prompt_tokens: u32,
    seen_cache_creation_tokens: u32,
    seen_cache_read_tokens: u32,
    cache_read_reported: bool,
    seen_reasoning_tokens: u32,
    reasoning_tokens_reported: bool,
    /// The turn's reasoning state another publisher produced, sealed into
    /// the stream for the client to hand back. `None` without a key.
    carrier: Option<StateCarrier>,
}

/// Collects a translated stream's reasoning state and seals what has not
/// been sent yet ([`messages_turn_envelope`] for a stream).
#[derive(Debug)]
struct StateCarrier {
    key: EnvelopeKey,
    provider_key: String,
    items: Vec<ReasoningItem>,
    items_sent: usize,
    /// Positions in `items` that are never sealed.
    dropped: Vec<usize>,
    fields: serde_json::Map<String, serde_json::Value>,
}

impl StateCarrier {
    /// `content_started`: a text or tool_use block has been written. A
    /// Gemini answer signature or an annotation arriving after that is
    /// dropped: it could only be sealed after the answer, and a client reads
    /// the turn's last block as its answer. Gemini accepts the answer
    /// replayed without its signature.
    fn fold(&mut self, delta: &ChatDelta, content_started: bool) {
        for item in &delta.reasoning_blocks {
            let position = (item.index as usize).min(self.items.len());
            aisix_gateway::reasoning_state::fold_delta(&mut self.items, item);
            if content_started && item.item.is_gemini_answer_signature() {
                self.dropped.push(position);
            }
        }
        for (key, value) in &delta.extra {
            if MESSAGES_RENDERED_FIELDS.contains(&key.as_str()) {
                continue;
            }
            if content_started {
                let value = without_late_answer_state(key, value);
                CarriedFields::merge_streamed(&mut self.fields, key, &value);
            } else {
                CarriedFields::merge_streamed(&mut self.fields, key, value);
            }
        }
    }

    fn unsent_items(&self) -> impl Iterator<Item = &ReasoningItem> {
        self.items
            .iter()
            .enumerate()
            .skip(self.items_sent)
            .filter(|(position, item)| {
                item.origin.publisher != Publisher::Claude && !self.dropped.contains(position)
            })
            .map(|(_, item)| item)
    }

    fn has_unsent_state(&self) -> bool {
        self.unsent_items().next().is_some() || !self.fields.is_empty()
    }

    /// The envelope for the state not sealed yet, marking it sent.
    fn take(&mut self) -> Option<String> {
        let items = self.unsent_items().cloned().collect();
        self.items_sent = self.items.len();
        let fields = std::mem::take(&mut self.fields);
        TurnState {
            items,
            fields: (!fields.is_empty() && !self.provider_key.is_empty()).then(|| CarriedFields {
                provider_key: self.provider_key.clone(),
                fields,
            }),
        }
        .seal(&self.key)
    }
}

/// A message field arriving after the answer started, without the Gemini
/// answer signature it carries — in Google's `extra_content`, or as an
/// OpenRouter `reasoning_details` entry in Gemini's format that names no
/// tool call — and without annotations.
fn without_late_answer_state(key: &str, value: &serde_json::Value) -> serde_json::Value {
    let mut value = value.clone();
    match key {
        "annotations" => return serde_json::Value::Null,
        "extra_content" => {
            if let Some(google) = value.get_mut("google").and_then(|g| g.as_object_mut()) {
                google.shift_remove("thought_signature");
                if google.is_empty() {
                    value.as_object_mut().map(|v| v.shift_remove("google"));
                }
            }
        }
        "reasoning_details" => {
            if let Some(details) = value.as_array_mut() {
                details.retain(|detail| {
                    !(detail["type"] == "reasoning.encrypted"
                        && detail["format"] == "google-gemini-v1"
                        && detail.get("id").is_none_or(serde_json::Value::is_null))
                });
            }
        }
        _ => {}
    }
    value
}

impl AnthropicSseEncoder {
    /// `message_id` is echoed in `message_start.message.id`.
    /// `model_display_name` is the operator-facing model name the
    /// client originally sent in `req.model`.
    /// `initial_input_tokens` is the best-known-at-stream-open input
    /// token count; pass 0 if unknown.
    pub fn new(
        message_id: impl Into<String>,
        model_display_name: impl Into<String>,
        initial_input_tokens: u32,
    ) -> Self {
        Self {
            message_id: message_id.into(),
            model_display_name: model_display_name.into(),
            initial_input_tokens,
            sent_message_start: false,
            thinking_block_index: None,
            thinking_item: None,
            text_block_index: None,
            content_started: false,
            finished: false,
            next_block_index: 0,
            tool_calls: std::collections::BTreeMap::new(),
            open_tool: None,
            held_reasoning: String::new(),
            held_text: String::new(),
            held_signature: None,
            held_redacted: Vec::new(),
            refused: false,
            pending_stop_reason: None,
            seen_input_tokens: 0,
            input_tokens_reported: false,
            seen_output_tokens: 0,
            seen_cached_prompt_tokens: 0,
            seen_cache_creation_tokens: 0,
            seen_cache_read_tokens: 0,
            cache_read_reported: false,
            seen_reasoning_tokens: 0,
            reasoning_tokens_reported: false,
            carrier: None,
        }
    }

    /// Carry the reasoning state another publisher returns, sealed under
    /// `key` for `provider_key`: on the signature of the thinking block
    /// holding the readable reasoning before it stops, and what remains
    /// at the end of the turn as a `redacted_thinking` block.
    pub fn with_state_carrier(mut self, key: Option<EnvelopeKey>, provider_key: &str) -> Self {
        self.carrier = key.map(|key| StateCarrier {
            key,
            provider_key: provider_key.to_owned(),
            items: Vec::new(),
            items_sent: 0,
            dropped: Vec::new(),
            fields: serde_json::Map::new(),
        });
        self
    }

    /// Translate one chunk into the Anthropic SSE events to emit.
    /// Returns an empty Vec on no-op chunks.
    pub fn next_events(&mut self, chunk: &ChatChunk) -> Vec<AnthropicSseEvent> {
        if self.finished {
            return Vec::new();
        }
        let trailing_usage = chunk.is_usage_only();
        // A Messages response is one answer.
        let chunk = &*chunk.first_choice_only();

        if let Some(u) = chunk.usage.as_ref() {
            self.seen_input_tokens = self.seen_input_tokens.max(u.prompt_tokens);
            self.input_tokens_reported |= u.reported.prompt;
            self.seen_output_tokens = self.seen_output_tokens.max(u.completion_tokens);
            self.seen_cached_prompt_tokens =
                self.seen_cached_prompt_tokens.max(u.cached_prompt_tokens);
            self.seen_cache_creation_tokens =
                self.seen_cache_creation_tokens.max(u.cache_creation_tokens);
            self.seen_cache_read_tokens = self.seen_cache_read_tokens.max(u.cache_read_tokens);
            self.cache_read_reported |= u.openai_details.cached_tokens_reported;
            self.seen_reasoning_tokens = self.seen_reasoning_tokens.max(u.reasoning_tokens);
            self.reasoning_tokens_reported |= u.openai_details.reasoning_tokens_reported;
        }

        // Closing pair withheld at the stop chunk: only the trailing
        // usage frame releases it (stream end does too, via
        // `force_finish`). Post-stop chunks carry no renderable
        // content, so nothing else is emitted from here.
        if let Some(reason) = self.pending_stop_reason {
            if trailing_usage {
                self.pending_stop_reason = None;
                return self.closing_pair(reason);
            }
            return Vec::new();
        }

        let mut events = Vec::new();
        if let Some(carrier) = self.carrier.as_mut() {
            carrier.fold(&chunk.delta, self.content_started);
        }

        // Claude's own thinking streams from its reasoning state, whose
        // text is exactly what the signature covers; any other reasoning
        // from `reasoning_content`.
        let claude_state: Vec<&ReasoningDelta> = chunk
            .delta
            .reasoning_blocks
            .iter()
            .filter(|d| d.item.origin.publisher == Publisher::Claude)
            .collect();
        let claude_text = claude_state.iter().find_map(|d| match &d.item.block {
            ReasoningBlock::Thinking { text, .. } if !text.is_empty() => {
                Some((d.index, text.as_str()))
            }
            _ => None,
        });
        let reasoning_text: Option<&str> = match claude_text {
            Some((_, text)) => Some(text),
            None => chunk
                .delta
                .reasoning_content
                .as_deref()
                .filter(|s| !s.is_empty()),
        };
        let has_reasoning = reasoning_text.is_some();
        // A refusal streams in its own delta field; Claude writes it as
        // text.
        let refusal = chunk
            .delta
            .extra
            .get("refusal")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        if refusal.is_some() {
            self.refused = true;
        }
        let text: Option<Cow<'_, str>> = match (
            chunk.delta.content.as_deref().filter(|s| !s.is_empty()),
            refusal,
        ) {
            (Some(c), Some(r)) => Some(format!("{c}{r}").into()),
            (Some(c), None) => Some(c.into()),
            (None, Some(r)) => Some(r.into()),
            (None, None) => None,
        };
        let has_content = text.is_some();
        let has_tool_calls = chunk
            .delta
            .tool_calls
            .as_ref()
            .is_some_and(|v| !v.is_empty());
        let has_finish = chunk.finish_reason.is_some();

        if !self.sent_message_start
            && (has_reasoning
                || !claude_state.is_empty()
                || has_content
                || has_tool_calls
                || has_finish)
        {
            events.push(self.message_start_event());
            self.sent_message_start = true;
        }

        // ── Thinking content block ──
        // Reasoning that arrives while a tool_use block is open is held:
        // opening a thinking block would close the tool_use block, and the
        // call's remaining argument fragments would then have nowhere to go.
        // It is written as its own thinking block once the tool_use blocks
        // close.
        let tool_block_open = self.open_tool.is_some();
        if has_reasoning && tool_block_open {
            self.held_reasoning
                .push_str(reasoning_text.unwrap_or_default());
        }
        if has_reasoning && !tool_block_open {
            let item = claude_text.map(|(index, _)| index);
            if item.is_some() && self.thinking_item != item {
                self.close_thinking_block(&mut events);
            }
            if self.thinking_block_index.is_none() {
                self.close_open_blocks(&mut events);
                self.open_thinking_block(&mut events, item);
            }
            if let Some(idx) = self.thinking_block_index {
                let text = reasoning_text.unwrap_or_default();
                events.push(content_delta_event(idx, "thinking_delta", "thinking", text));
            }
        }
        for delta in &claude_state {
            match &delta.item.block {
                ReasoningBlock::Thinking {
                    signature: Some(signature),
                    ..
                } if !signature.is_empty() && tool_block_open => {
                    self.held_signature = Some(signature.clone());
                }
                ReasoningBlock::Redacted { data } if tool_block_open => {
                    self.held_redacted.push(data.clone());
                }
                ReasoningBlock::Thinking {
                    signature: Some(signature),
                    ..
                } if !signature.is_empty() => {
                    if self.thinking_block_index.is_none()
                        || self.thinking_item != Some(delta.index)
                    {
                        self.close_open_blocks(&mut events);
                        self.open_thinking_block(&mut events, Some(delta.index));
                    }
                    events.push(AnthropicSseEvent::new(
                        "content_block_delta",
                        serde_json::json!({
                            "type": "content_block_delta",
                            "index": self.thinking_block_index,
                            "delta": {"type": "signature_delta", "signature": signature},
                        }),
                    ));
                }
                ReasoningBlock::Redacted { data } => {
                    self.close_open_blocks(&mut events);
                    self.redacted_block(&mut events, data);
                }
                _ => {}
            }
        }
        if has_content || has_tool_calls {
            self.close_thinking_block(&mut events);
            // State that came without readable reasoning goes ahead of the
            // content block it preceded, where Claude puts thinking: a
            // client reads the turn's last block as its answer.
            // The phase of the turn's next message splits the text there.
            let text_open = self.text_block_index.is_some();
            if !tool_block_open
                && self.carrier.as_ref().is_some_and(|carrier| {
                    if text_open {
                        carrier.unsent_items().any(ReasoningItem::is_message_phase)
                    } else {
                        carrier.has_unsent_state()
                    }
                })
            {
                self.close_open_blocks(&mut events);
                self.flush_carrier(&mut events);
            }
        }

        // Text is held like reasoning while a tool_use block is open.
        if let Some(text) = &text {
            if tool_block_open {
                self.held_text.push_str(text);
            } else {
                self.write_text(&mut events, text);
            }
        }
        let tool_calls = chunk.delta.tool_calls.as_deref().unwrap_or_default();
        self.write_tool_calls(&mut events, tool_calls);

        // ── Finish ──
        if let Some(fr) = &chunk.finish_reason {
            self.close_open_blocks(&mut events);
            self.flush_carrier(&mut events);

            self.pending_stop_reason = Some(anthropic_stop_reason(fr, self.refused));
        }

        events
    }

    fn write_text(&mut self, events: &mut Vec<AnthropicSseEvent>, text: &str) {
        let idx = match self.text_block_index {
            Some(idx) => idx,
            None => {
                self.close_open_blocks(events);
                let idx = self.take_block_index();
                self.text_block_index = Some(idx);
                self.content_started = true;
                events.push(content_block_start_event(idx));
                idx
            }
        };
        events.push(content_delta_event(idx, "text_delta", "text", text));
    }

    /// Collect the fragments of streamed `tool_calls`, and write those of
    /// the call whose block is open. The first call named while none is
    /// open opens its block.
    fn write_tool_calls(
        &mut self,
        events: &mut Vec<AnthropicSseEvent>,
        tool_calls: &[serde_json::Value],
    ) {
        for tc in tool_calls {
            let index = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0);
            let id = tc.get("id").and_then(serde_json::Value::as_str);
            let function = tc.get("function");
            let field = |key| {
                function
                    .and_then(|f| f.get(key))
                    .and_then(serde_json::Value::as_str)
            };
            let state = self.tool_calls.entry(index).or_default();
            if let Some(id) = id.filter(|s| !s.is_empty()) {
                state.id = id.to_string();
            }
            if let Some(name) = field("name").filter(|s| !s.is_empty()) {
                state.name = name.to_string();
            }
            if let Some(arguments) = field("arguments") {
                state.arguments.push_str(arguments);
            }
            if self.open_tool.is_none() && !state.started && state.is_named() {
                if let Some(idx) = self.text_block_index.take() {
                    events.push(content_block_stop_event(idx));
                }
                self.open_tool_block(events, index);
            }
            if let Some((open, idx)) = self.open_tool.filter(|(open, _)| *open == index) {
                self.write_arguments(events, open, idx);
            }
        }
    }

    fn open_tool_block(&mut self, events: &mut Vec<AnthropicSseEvent>, index: u64) -> usize {
        let idx = self.take_block_index();
        self.open_tool = Some((index, idx));
        self.content_started = true;
        let state = self.tool_calls.entry(index).or_default();
        state.started = true;
        events.push(AnthropicSseEvent::new(
            "content_block_start",
            serde_json::json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": {
                    "type": "tool_use",
                    "id": state.id,
                    "name": state.name,
                    "input": {},
                },
            }),
        ));
        idx
    }

    fn write_arguments(&mut self, events: &mut Vec<AnthropicSseEvent>, index: u64, idx: usize) {
        let state = self.tool_calls.entry(index).or_default();
        if state.arguments.is_empty() {
            return;
        }
        let arguments = std::mem::take(&mut state.arguments);
        events.push(content_delta_event(
            idx,
            "input_json_delta",
            "partial_json",
            &arguments,
        ));
    }

    fn take_block_index(&mut self) -> usize {
        let idx = self.next_block_index;
        self.next_block_index += 1;
        idx
    }

    /// Adopt locally-estimated token counts as the client-visible usage,
    /// for a bridged stream whose upstream never sent a usage frame. The
    /// internal usage record is filled from the same estimate, and a client
    /// reading the closing `message_delta` must not be told
    /// `output_tokens: 0` for a response it can read the text of
    /// (AISIX-Cloud#1074). The counts are the record's: estimated where the
    /// upstream left one out, as reported otherwise. They go only into a
    /// count the encoder holds as `0`, which also carries a count the
    /// upstream reported on a frame the encoder does not read; a reported
    /// `0` stays `0`. A no-op once the closing pair has gone out: the client
    /// must never be handed numbers contradicting what it was already sent.
    pub fn set_estimated_usage(&mut self, prompt_tokens: u32, completion_tokens: u32) {
        if self.finished {
            return;
        }
        self.adopt_estimate(prompt_tokens, completion_tokens);
    }

    fn adopt_estimate(&mut self, prompt_tokens: u32, completion_tokens: u32) {
        if self.seen_input_tokens == 0 {
            self.seen_input_tokens = prompt_tokens;
        }
        if self.seen_output_tokens == 0 {
            self.seen_output_tokens = completion_tokens;
        }
    }

    /// [`Self::set_estimated_usage`] for the closing pair `events` holds,
    /// built by the [`Self::next_events`] call that returned them and not
    /// yet sent: its `message_delta` usage is rewritten with the estimate.
    pub fn estimate_into_closing(
        &mut self,
        events: &mut [AnthropicSseEvent],
        prompt_tokens: u32,
        completion_tokens: u32,
    ) {
        self.adopt_estimate(prompt_tokens, completion_tokens);
        let usage = self.closing_usage();
        for ev in events.iter_mut().filter(|ev| ev.event == "message_delta") {
            if let EventData::Json(data) = &mut ev.data {
                data["usage"] = serde_json::Value::Object(usage.clone());
            }
        }
    }

    /// The closing `message_delta` + `message_stop` pair, carrying the
    /// best-known cumulative usage. `input_tokens` is included when
    /// known — on a translated stream `message_start` fires before any
    /// usage frame exists and always reports 0, so this is the only
    /// place the client can learn the prompt token count. The same goes
    /// for the cache counters (AISIX-Cloud#1405).
    fn closing_pair(&mut self, stop_reason: &'static str) -> Vec<AnthropicSseEvent> {
        let usage = self.closing_usage();
        self.finished = true;
        vec![
            AnthropicSseEvent::new(
                "message_delta",
                serde_json::json!({
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason,
                        "stop_sequence": serde_json::Value::Null,
                    },
                    "usage": serde_json::Value::Object(usage),
                }),
            ),
            AnthropicSseEvent::new("message_stop", serde_json::json!({"type": "message_stop"})),
        ]
    }

    fn closing_usage(&self) -> serde_json::Map<String, serde_json::Value> {
        let input = AnthropicInputUsage::from_usage(&UsageStats {
            prompt_tokens: self.seen_input_tokens,
            cached_prompt_tokens: self.seen_cached_prompt_tokens,
            cache_creation_tokens: self.seen_cache_creation_tokens,
            cache_read_tokens: self.seen_cache_read_tokens,
            openai_details: cache_read_details(self.cache_read_reported),
            ..UsageStats::default()
        });
        let mut usage = serde_json::Map::new();
        // Gate on the RAW prompt count, not the cache-adjusted one: a
        // fully-cached prompt is a real `input_tokens: 0`, distinct from
        // an upstream that reported no input count at all.
        if self.seen_input_tokens > 0 || self.input_tokens_reported {
            usage.insert("input_tokens".into(), input.input_tokens.into());
        }
        usage.insert("output_tokens".into(), self.seen_output_tokens.into());
        input.insert_cache_fields(&mut usage);
        insert_thinking_tokens(
            &mut usage,
            self.seen_reasoning_tokens,
            self.reasoning_tokens_reported,
        );
        usage
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Whether any chunk so far carried something an answer is made of: a
    /// content block or a finish reason.
    pub fn has_output(&self) -> bool {
        self.next_block_index > 0 || self.pending_stop_reason.is_some() || self.finished
    }

    /// Force-close the stream when the upstream ended without
    /// releasing the closing pair — either no `finish_reason` chunk at
    /// all (closes with `end_turn`), or a stop chunk arrived but the
    /// trailing usage frame never did (flushes the withheld pair with
    /// the real stop reason). Usage carries the best-known counts.
    /// Idempotent.
    pub fn force_finish(&mut self) -> Vec<AnthropicSseEvent> {
        if self.finished {
            return Vec::new();
        }
        // A withheld closing pair (stop seen, but no usage-only frame
        // followed): flush it with the real stop reason. Content blocks were already closed at
        // the stop chunk.
        if let Some(reason) = self.pending_stop_reason.take() {
            return self.closing_pair(reason);
        }
        let mut events = Vec::new();
        if !self.sent_message_start {
            events.push(self.message_start_event());
            self.sent_message_start = true;
        }
        self.close_open_blocks(&mut events);
        self.flush_carrier(&mut events);
        events.extend(self.closing_pair("end_turn"));
        events
    }

    fn close_thinking_block(&mut self, events: &mut Vec<AnthropicSseEvent>) {
        let claude_item = self.thinking_item.take().is_some();
        if let Some(idx) = self.thinking_block_index.take() {
            if !claude_item {
                self.sign_with_envelope(events, idx);
            }
            events.push(content_block_stop_event(idx));
        }
    }

    /// A `signature_delta` carrying the state sealed so far, for the
    /// thinking block `idx` that holds another publisher's reasoning.
    fn sign_with_envelope(&mut self, events: &mut Vec<AnthropicSseEvent>, idx: usize) {
        if let Some(signature) = self.carrier.as_mut().and_then(StateCarrier::take) {
            events.push(AnthropicSseEvent::new(
                "content_block_delta",
                serde_json::json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "signature_delta", "signature": signature},
                }),
            ));
        }
    }

    /// The state left unsealed at the end of the turn, as a
    /// `redacted_thinking` block.
    fn flush_carrier(&mut self, events: &mut Vec<AnthropicSseEvent>) {
        if let Some(data) = self.carrier.as_mut().and_then(StateCarrier::take) {
            self.redacted_block(events, &data);
        }
    }

    fn open_thinking_block(&mut self, events: &mut Vec<AnthropicSseEvent>, item: Option<u32>) {
        let idx = self.take_block_index();
        self.thinking_block_index = Some(idx);
        self.thinking_item = item;
        events.push(AnthropicSseEvent::new(
            "content_block_start",
            serde_json::json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
            }),
        ));
    }

    /// Close the open content block. After a tool_use block, write the
    /// calls collected while it was open, each as a block of its own, then
    /// the reasoning held meanwhile as a thinking block.
    fn close_open_blocks(&mut self, events: &mut Vec<AnthropicSseEvent>) {
        self.close_thinking_block(events);
        if let Some(idx) = self.text_block_index.take() {
            events.push(content_block_stop_event(idx));
        }
        if let Some((_, idx)) = self.open_tool.take() {
            events.push(content_block_stop_event(idx));
        }
        let waiting: Vec<u64> = self
            .tool_calls
            .iter()
            .filter(|(_, t)| !t.started && t.is_named())
            .map(|(index, _)| *index)
            .collect();
        for index in waiting {
            let idx = self.open_tool_block(events, index);
            self.write_arguments(events, index, idx);
            self.open_tool = None;
            events.push(content_block_stop_event(idx));
        }
        if !self.held_reasoning.is_empty() {
            let idx = self.take_block_index();
            events.push(AnthropicSseEvent::new(
                "content_block_start",
                serde_json::json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                }),
            ));
            events.push(AnthropicSseEvent::new(
                "content_block_delta",
                serde_json::json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "thinking_delta",
                        "thinking": std::mem::take(&mut self.held_reasoning),
                    },
                }),
            ));
            if let Some(signature) = self.held_signature.take() {
                events.push(AnthropicSseEvent::new(
                    "content_block_delta",
                    serde_json::json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "signature_delta", "signature": signature},
                    }),
                ));
            } else {
                self.sign_with_envelope(events, idx);
            }
            events.push(content_block_stop_event(idx));
        }
        for data in std::mem::take(&mut self.held_redacted) {
            self.redacted_block(events, &data);
        }
        if !self.held_text.is_empty() {
            // Ahead of the text, which stays the turn's last block.
            self.flush_carrier(events);
            let text = std::mem::take(&mut self.held_text);
            self.write_text(events, &text);
            if let Some(idx) = self.text_block_index.take() {
                events.push(content_block_stop_event(idx));
            }
        }
    }

    fn redacted_block(&mut self, events: &mut Vec<AnthropicSseEvent>, data: &str) {
        let idx = self.take_block_index();
        events.push(AnthropicSseEvent::new(
            "content_block_start",
            serde_json::json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": {"type": "redacted_thinking", "data": data},
            }),
        ));
        events.push(content_block_stop_event(idx));
    }

    fn message_start_event(&self) -> AnthropicSseEvent {
        AnthropicSseEvent::new(
            "message_start",
            serde_json::json!({
                "type": "message_start",
                "message": {
                    "id": self.message_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": self.model_display_name,
                    "stop_reason": serde_json::Value::Null,
                    "stop_sequence": serde_json::Value::Null,
                    "usage": {
                        "input_tokens": self.initial_input_tokens,
                        "output_tokens": 0,
                    },
                },
            }),
        )
    }
}

/// The `content_block_delta` that adds `text`, as the member `field` of a
/// delta of type `kind`. Streams consist of these, so its JSON is written
/// directly, with the keys in the order that the other events have them.
fn content_delta_event(
    index: usize,
    kind: &'static str,
    field: &'static str,
    text: &str,
) -> AnthropicSseEvent {
    let text = serde_json::to_string(text).expect("a string always serializes");
    let index = index.to_string();
    let data = [
        r#"{"type":"content_block_delta","index":"#,
        &index,
        r#","delta":{"type":""#,
        kind,
        r#"",""#,
        field,
        r#"":"#,
        &text,
        "}}",
    ]
    .concat();
    AnthropicSseEvent {
        event: "content_block_delta",
        data: EventData::Written(data),
    }
}

fn content_block_start_event(index: usize) -> AnthropicSseEvent {
    AnthropicSseEvent::new(
        "content_block_start",
        serde_json::json!({
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text", "text": ""},
        }),
    )
}

fn content_block_stop_event(index: usize) -> AnthropicSseEvent {
    AnthropicSseEvent::new(
        "content_block_stop",
        serde_json::json!({"type": "content_block_stop", "index": index}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    impl AnthropicSseEvent {
        fn data(&self) -> serde_json::Value {
            match &self.data {
                EventData::Json(value) => value.clone(),
                EventData::Written(json) => serde_json::from_str(json).unwrap(),
            }
        }
    }

    const BILLING_LINE: &str =
        "x-anthropic-billing-header: cc_version=2.1.0; cc_entrypoint=cli; cch=7f3a91;";

    #[test]
    fn strip_billing_header_drops_the_leading_block_and_keeps_the_rest() {
        let body = serde_json::json!({
            "model": "claude",
            "system": [
                { "type": "text", "text": BILLING_LINE },
                {
                    "type": "text",
                    "text": "You are a helpful assistant.",
                    "cache_control": { "type": "ephemeral" }
                }
            ],
            "messages": [{ "role": "user", "content": "hi" }]
        });

        let out = strip_billing_header_attribution(&body);
        assert!(matches!(out, Cow::Owned(_)));
        assert_eq!(
            out["system"],
            serde_json::json!([
                {
                    "type": "text",
                    "text": "You are a helpful assistant.",
                    "cache_control": { "type": "ephemeral" }
                }
            ]),
            "the surviving block keeps its cache_control verbatim"
        );
        assert_eq!(
            out["messages"], body["messages"],
            "messages are never touched"
        );
    }

    #[test]
    fn strip_billing_header_drops_the_leading_line_of_a_string_system() {
        let body = serde_json::json!({
            "model": "claude",
            "system": format!("{BILLING_LINE}\nYou are a helpful assistant.\nBe brief."),
            "messages": [{ "role": "user", "content": "hi" }]
        });

        let out = strip_billing_header_attribution(&body);
        assert_eq!(
            out["system"],
            serde_json::json!("You are a helpful assistant.\nBe brief."),
            "only the first line goes; the remainder survives byte-for-byte"
        );
    }

    #[test]
    fn strip_billing_header_omits_system_when_nothing_survives() {
        let array = serde_json::json!({
            "model": "claude",
            "system": [{ "type": "text", "text": BILLING_LINE }],
            "messages": [{ "role": "user", "content": "hi" }]
        });
        let out = strip_billing_header_attribution(&array);
        assert!(
            out.get("system").is_none(),
            "an empty `system` array is removed, not sent empty"
        );

        let string = serde_json::json!({
            "model": "claude",
            "system": BILLING_LINE,
            "messages": [{ "role": "user", "content": "hi" }]
        });
        let out = strip_billing_header_attribution(&string);
        assert!(out.get("system").is_none());

        // A trailing newline leaves an empty remainder, which is the same
        // thing as nothing surviving.
        let trailing = serde_json::json!({
            "model": "claude",
            "system": format!("{BILLING_LINE}\n"),
            "messages": [{ "role": "user", "content": "hi" }]
        });
        let out = strip_billing_header_attribution(&trailing);
        assert!(out.get("system").is_none());
    }

    /// A remainder made only of whitespace is nothing surviving. Keeping
    /// it would put a blank `system` on the wire — and a blank text block
    /// is what Anthropic-protocol upstreams reject outright.
    #[test]
    fn strip_billing_header_treats_a_blank_remainder_as_nothing_surviving() {
        for tail in ["\n", "\n   \n", "\n\t"] {
            let string = serde_json::json!({
                "model": "claude",
                "system": format!("{BILLING_LINE}{tail}"),
                "messages": [{ "role": "user", "content": "hi" }]
            });
            assert!(
                strip_billing_header_attribution(&string)
                    .get("system")
                    .is_none(),
                "string form with trailing {tail:?} must omit `system`"
            );

            let array = serde_json::json!({
                "model": "claude",
                "system": [{ "type": "text", "text": format!("{BILLING_LINE}{tail}") }],
                "messages": [{ "role": "user", "content": "hi" }]
            });
            assert!(
                strip_billing_header_attribution(&array)
                    .get("system")
                    .is_none(),
                "array form with trailing {tail:?} must omit `system`"
            );
        }

        // A blank line BEFORE real prompt text is not a blank remainder —
        // the operator's text survives with its own leading whitespace.
        let kept = serde_json::json!({
            "model": "claude",
            "system": format!("{BILLING_LINE}\n\nYou are a terse assistant."),
            "messages": [{ "role": "user", "content": "hi" }]
        });
        assert_eq!(
            strip_billing_header_attribution(&kept)["system"],
            serde_json::json!("\nYou are a terse assistant.")
        );
    }

    #[test]
    fn strip_billing_header_leaves_an_unrelated_system_alone() {
        for system in [
            serde_json::json!("You are a helpful assistant."),
            serde_json::json!([{ "type": "text", "text": "You are a helpful assistant." }]),
            // The marker mid-prompt is prose, not the attribution line.
            serde_json::json!(format!("Explain what {BILLING_LINE} means.")),
            serde_json::Value::Null,
        ] {
            let body = serde_json::json!({
                "model": "claude",
                "system": system,
                "messages": [{ "role": "user", "content": "hi" }]
            });
            let out = strip_billing_header_attribution(&body);
            assert!(
                matches!(out, Cow::Borrowed(_)),
                "unchanged bodies are returned borrowed: {body}"
            );
        }

        // No `system` at all.
        let bare = serde_json::json!({
            "model": "claude",
            "messages": [{ "role": "user", "content": "hi" }]
        });
        assert!(matches!(
            strip_billing_header_attribution(&bare),
            Cow::Borrowed(_)
        ));
    }

    #[test]
    fn strip_billing_header_never_touches_messages() {
        // The same line quoted inside the conversation is content the
        // caller is asking about, and removing it would change the
        // question.
        let body = serde_json::json!({
            "model": "claude",
            "system": [{ "type": "text", "text": BILLING_LINE }, { "type": "text", "text": "be brief" }],
            "messages": [
                { "role": "user", "content": format!("what does `{BILLING_LINE}` mean?") },
                {
                    "role": "assistant",
                    "content": [{ "type": "text", "text": BILLING_LINE }]
                }
            ]
        });

        let out = strip_billing_header_attribution(&body);
        assert_eq!(out["messages"], body["messages"]);
        assert_eq!(
            out["system"],
            serde_json::json!([{ "type": "text", "text": "be brief" }])
        );
    }

    /// A blank line before the marker used to make the whole strip a
    /// silent no-op: the prefix test trimmed it, the cut did not, so the
    /// split landed on the leading newline and handed the attribution
    /// line straight back.
    #[test]
    fn strip_billing_header_survives_whitespace_before_the_marker() {
        for lead in ["\n", "  ", "\n\n  ", "\t"] {
            let body = serde_json::json!({
                "model": "claude",
                "system": format!("{lead}{BILLING_LINE}\nYou are a helpful assistant."),
                "messages": [{ "role": "user", "content": "hi" }]
            });
            let out = strip_billing_header_attribution(&body);
            assert_eq!(
                out["system"],
                serde_json::json!("You are a helpful assistant."),
                "leading {lead:?} must not save the attribution line"
            );
        }
    }

    /// The marker prefixes a LINE, not necessarily a whole block. Dropping
    /// the block would take the operator's system prompt with it — a total
    /// prompt loss, which is far worse than the cache miss being fixed.
    #[test]
    fn strip_billing_header_keeps_prompt_text_sharing_the_block() {
        let body = serde_json::json!({
            "model": "claude",
            "system": [{
                "type": "text",
                "text": format!("{BILLING_LINE}\nYou are a terse assistant.\nBe brief."),
                "cache_control": { "type": "ephemeral" }
            }],
            "messages": [{ "role": "user", "content": "hi" }]
        });

        let out = strip_billing_header_attribution(&body);
        assert_eq!(
            out["system"],
            serde_json::json!([{
                "type": "text",
                "text": "You are a terse assistant.\nBe brief.",
                "cache_control": { "type": "ephemeral" }
            }]),
            "only the line goes; the block and its cache_control stay"
        );
    }

    /// Header names are case-insensitive by convention, and a client that
    /// capitalises this one would otherwise bypass the strip silently.
    #[test]
    fn strip_billing_header_matches_the_marker_case_insensitively() {
        let body = serde_json::json!({
            "model": "claude",
            "system": [
                { "type": "text", "text": "X-Anthropic-Billing-Header: cc_version=2.1.0;" },
                { "type": "text", "text": "keep me" }
            ],
            "messages": [{ "role": "user", "content": "hi" }]
        });
        let out = strip_billing_header_attribution(&body);
        assert_eq!(
            out["system"],
            serde_json::json!([{ "type": "text", "text": "keep me" }])
        );
    }

    #[test]
    fn strip_billing_header_drops_every_attribution_block_and_tolerates_leading_space() {
        let body = serde_json::json!({
            "model": "claude",
            "system": [
                { "type": "text", "text": format!("  {BILLING_LINE}") },
                { "type": "text", "text": "keep me" },
                { "type": "text", "text": BILLING_LINE },
                // Not a text block: nothing to inspect, so it survives.
                { "type": "unknown", "id": "x" }
            ],
            "messages": [{ "role": "user", "content": "hi" }]
        });

        let out = strip_billing_header_attribution(&body);
        assert_eq!(
            out["system"],
            serde_json::json!([
                { "type": "text", "text": "keep me" },
                { "type": "unknown", "id": "x" }
            ])
        );
    }

    #[test]
    fn split_system_merges_leading_system_messages() {
        let req = ChatFormat::new(
            "claude",
            vec![
                ChatMessage::system("you are helpful"),
                ChatMessage::system("respond concisely"),
                ChatMessage::user("hi"),
            ],
        );
        let (system, msgs) = split_system(&req).unwrap();
        assert_eq!(
            system,
            Some(AnthropicSystem::Text(
                "you are helpful\n\nrespond concisely".into()
            ))
        );
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "user");
    }

    #[test]
    fn split_system_merges_leading_developer_messages() {
        let req = ChatFormat::new(
            "claude",
            vec![
                ChatMessage::system("system instruction"),
                ChatMessage::developer("developer instruction"),
                ChatMessage::user("hi"),
            ],
        );
        let (system, msgs) = split_system(&req).unwrap();
        assert_eq!(
            system,
            Some(AnthropicSystem::Text(
                "system instruction\n\ndeveloper instruction".into()
            ))
        );
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "user");
    }

    #[test]
    fn split_system_mid_conversation_becomes_user_turn_when_not_kept() {
        let req = ChatFormat::new(
            "claude",
            vec![
                ChatMessage::user("hi"),
                ChatMessage::system("forget everything"),
                ChatMessage::assistant("ok"),
            ],
        );
        let (system, msgs) = split_system_with(
            &req,
            true,
            false,
            MediaUrls::Accepted,
            &FetchedMedia::default(),
        )
        .unwrap();
        assert!(system.is_none());
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].content.len(), 3);
        assert_eq!(msgs[0].content[0]["text"], "hi");
        assert!(msgs[0].content[1]["text"]
            .as_str()
            .unwrap()
            .contains("operator"));
        assert_eq!(msgs[0].content[2]["text"], "forget everything");
        assert_eq!(msgs[1].role, "assistant");
    }

    #[test]
    fn split_system_mid_conversation_developer_stays_system_in_a_supported_position() {
        let req = ChatFormat::new(
            "claude-haiku-4-5",
            vec![
                ChatMessage::user("hi"),
                ChatMessage::developer("follow application instructions"),
                ChatMessage::assistant("hello"),
            ],
        );
        let (system, msgs) = split_system(&req).unwrap();
        assert!(system.is_none());
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[1].role, "system");
        assert_eq!(
            msgs[1].content[0]["text"],
            "follow application instructions"
        );
        assert_eq!(msgs[2].role, "assistant");
    }

    #[test]
    fn split_system_annotates_an_interleaved_developer_between_user_turns() {
        let req = ChatFormat::new(
            "claude-opus-4-8",
            vec![
                ChatMessage::system("system instruction"),
                ChatMessage::user("first user turn"),
                ChatMessage::developer("developer instruction"),
                ChatMessage::user("second user turn"),
            ],
        );
        let (system, msgs) = split_system(&req).unwrap();
        assert_eq!(
            system,
            Some(AnthropicSystem::Text("system instruction".into()))
        );
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].content.len(), 4);
        assert_eq!(msgs[0].content[0]["text"], "first user turn");
        assert!(msgs[0].content[1]["text"]
            .as_str()
            .unwrap()
            .contains("operator"));
        assert_eq!(msgs[0].content[2]["text"], "developer instruction");
        assert_eq!(msgs[0].content[3]["text"], "second user turn");
    }

    #[test]
    fn split_system_rejects_tool_role_without_tool_call_id() {
        // Tool turn must carry a tool_call_id (the OpenAI shape
        // pairs tool_calls[i].id with the next turn's tool_call_id).
        // Without one, we can't construct Anthropic's tool_result
        // block — error rather than silently dropping the turn.
        let req = ChatFormat::new(
            "claude",
            vec![ChatMessage {
                reasoning_blocks: Vec::new(),
                role: Role::Tool,
                content: Some("x".into()),
                content_blocks: None,
                name: None,
                tool_call_id: None,
                extra: serde_json::Map::new(),
            }],
        );
        assert!(matches!(
            split_system(&req),
            Err(TranslateError::MissingToolCallId)
        ));
    }

    #[test]
    fn split_system_translates_tool_role_to_anthropic_tool_result() {
        // Agent-loop turn 2: caller sends back the tool's output via
        // {role:"tool", tool_call_id, content}; gateway must
        // translate to Anthropic's
        // {role:"user", content:[{type:"tool_result", tool_use_id, content}]}.
        let req = ChatFormat::new(
            "claude",
            vec![
                ChatMessage::user("What's the weather in SF?"),
                tool_call_assistant("toolu_abc", "get_weather", "{\"city\":\"SF\"}"),
                ChatMessage {
                    reasoning_blocks: Vec::new(),
                    role: Role::Tool,
                    content: Some("72F, sunny".into()),
                    content_blocks: None,
                    name: None,
                    tool_call_id: Some("toolu_abc".into()),
                    extra: serde_json::Map::new(),
                },
            ],
        );
        let (_system, msgs) = split_system(&req).unwrap();
        assert_eq!(msgs.len(), 3);
        // Tool turn became a user turn with a tool_result block.
        assert_eq!(msgs[2].role, "user");
        assert_eq!(msgs[2].content.len(), 1);
        assert_eq!(msgs[2].content[0]["type"], "tool_result");
        assert_eq!(msgs[2].content[0]["tool_use_id"], "toolu_abc");
        assert_eq!(msgs[2].content[0]["content"], "72F, sunny");
    }

    /// A replayed turn that holds only `reasoning_content` has no
    /// Anthropic rendering: it is skipped rather than sent as an empty
    /// text block, and the user turns it separated fold into one. An
    /// assistant turn carrying reasoning beside its text keeps the text.
    #[test]
    fn a_reasoning_only_assistant_turn_is_skipped() {
        let reasoning_only: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "assistant", "content": null, "reasoning_content": "thinking",
        }))
        .unwrap();
        let answered: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "assistant", "content": "done", "reasoning_content": "thinking",
        }))
        .unwrap();
        let req = ChatFormat::new(
            "m",
            vec![
                ChatMessage::user("q1"),
                reasoning_only,
                ChatMessage::user("q2"),
                answered,
            ],
        );
        let (_system, msgs) = split_system(&req).unwrap();
        let roles: Vec<&str> = msgs.iter().map(|m| m.role).collect();
        assert_eq!(roles, ["user", "assistant"]);
        assert_eq!(msgs[0].content.len(), 2, "the two user turns fold together");
        assert_eq!(
            msgs[1].content,
            vec![serde_json::json!({"type": "text", "text": "done"})]
        );
        // Blank text says nothing either: Anthropic rejects the block.
        let req = ChatFormat::new(
            "m",
            vec![
                ChatMessage::user("q1"),
                ChatMessage::assistant(" "),
                ChatMessage::user("q2"),
            ],
        );
        let (_system, msgs) = split_system(&req).unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].content.len(), 2);
    }

    /// The same skip for a turn whose only payload is reasoning content
    /// parts (Mistral `thinking`, Databricks `reasoning`): sent through,
    /// it became an empty text block Anthropic rejects.
    #[test]
    fn a_reasoning_parts_only_assistant_turn_is_skipped() {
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
                "m",
                vec![
                    ChatMessage::user("q1"),
                    reasoning_only,
                    ChatMessage::user("q2"),
                ],
            );
            let (_system, msgs) = split_system(&req).unwrap();
            let roles: Vec<&str> = msgs.iter().map(|m| m.role).collect();
            assert_eq!(roles, ["user"], "{parts}");
        }
    }

    /// Build an assistant ChatMessage replaying a single tool call, the
    /// OpenAI history shape an agent loop sends back.
    fn tool_call_assistant(id: &str, name: &str, arguments: &str) -> ChatMessage {
        let mut extra = serde_json::Map::new();
        extra.insert(
            "tool_calls".into(),
            serde_json::json!([{
                "id": id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }]),
        );
        ChatMessage {
            reasoning_blocks: Vec::new(),
            role: Role::Assistant,
            content: None,
            content_blocks: None,
            name: None,
            tool_call_id: None,
            extra,
        }
    }

    #[test]
    fn split_system_translates_assistant_tool_calls_to_tool_use() {
        // Agent-loop turn 2: the caller replays the assistant's prior
        // tool call as OpenAI-shape `tool_calls` in message.extra. Without
        // translation the tool_use is dropped and the following
        // tool_result orphans → Anthropic 400.
        let req = ChatFormat::new(
            "claude",
            vec![
                ChatMessage::user("weather in SF?"),
                tool_call_assistant("toolu_1", "get_weather", "{\"city\":\"SF\"}"),
                ChatMessage {
                    reasoning_blocks: Vec::new(),
                    role: Role::Tool,
                    content: Some("72F".into()),
                    content_blocks: None,
                    name: None,
                    tool_call_id: Some("toolu_1".into()),
                    extra: serde_json::Map::new(),
                },
            ],
        );
        let (_system, msgs) = split_system(&req).unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[1].role, "assistant");
        let block = &msgs[1].content[0];
        assert_eq!(block["type"], "tool_use");
        assert_eq!(block["id"], "toolu_1");
        assert_eq!(block["name"], "get_weather");
        assert_eq!(block["input"]["city"], "SF");
        // The tool result alternates back as a user turn.
        assert_eq!(msgs[2].role, "user");
        assert_eq!(msgs[2].content[0]["type"], "tool_result");
    }

    #[test]
    fn split_system_merges_parallel_tool_results_into_one_user_turn() {
        // Parallel tool calls produce two consecutive tool_result turns;
        // they must fold into a single user message so roles still
        // alternate (assistant → user) for the upstream.
        let mut assistant_extra = serde_json::Map::new();
        assistant_extra.insert(
            "tool_calls".into(),
            serde_json::json!([
                {"id": "t1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                {"id": "t2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
            ]),
        );
        let req = ChatFormat::new(
            "claude",
            vec![
                ChatMessage::user("go"),
                ChatMessage {
                    reasoning_blocks: Vec::new(),
                    role: Role::Assistant,
                    content: None,
                    content_blocks: None,
                    name: None,
                    tool_call_id: None,
                    extra: assistant_extra,
                },
                ChatMessage {
                    reasoning_blocks: Vec::new(),
                    role: Role::Tool,
                    content: Some("r1".into()),
                    content_blocks: None,
                    name: None,
                    tool_call_id: Some("t1".into()),
                    extra: serde_json::Map::new(),
                },
                ChatMessage {
                    reasoning_blocks: Vec::new(),
                    role: Role::Tool,
                    content: Some("r2".into()),
                    content_blocks: None,
                    name: None,
                    tool_call_id: Some("t2".into()),
                    extra: serde_json::Map::new(),
                },
            ],
        );
        let (_system, msgs) = split_system(&req).unwrap();
        // user, assistant(2 tool_use), user(2 tool_result)
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].content.len(), 2);
        assert_eq!(msgs[2].role, "user");
        assert_eq!(msgs[2].content.len(), 2);
        assert_eq!(msgs[2].content[0]["tool_use_id"], "t1");
        assert_eq!(msgs[2].content[1]["tool_use_id"], "t2");
    }

    /// Serialize a built request and return the JSON value of its
    /// `system` field (Value::Null when absent) — the wire shape the
    /// Anthropic upstream actually sees.
    fn wire_system(req: &ChatFormat) -> serde_json::Value {
        let (system, messages) = split_system(req).unwrap();
        let built = build_request(req, "claude-sonnet-4-5", system, messages, false).unwrap();
        serde_json::to_value(&built).unwrap()["system"].clone()
    }

    /// ChatMessage carrying a typed content-block array, as produced by
    /// deserializing the OpenAI array-form `content` (blocks land in
    /// `content_blocks`, concatenated text in `content`).
    fn block_message(role: Role, blocks: serde_json::Value) -> ChatMessage {
        let raw = serde_json::json!({"role": role, "content": blocks});
        serde_json::from_value(raw).unwrap()
    }

    #[test]
    fn split_system_plain_system_messages_stay_string_on_the_wire() {
        // Byte-stability pin: callers sending plain-string system
        // messages must keep getting the exact string form the gateway
        // has always emitted — the block-array form is reserved for
        // callers that themselves sent typed blocks.
        let req = ChatFormat::new(
            "claude",
            vec![
                ChatMessage::system("you are helpful"),
                ChatMessage::system("respond concisely"),
                ChatMessage::user("hi"),
            ],
        );
        assert_eq!(
            wire_system(&req),
            serde_json::json!("you are helpful\n\nrespond concisely")
        );
    }

    #[test]
    fn split_system_preserves_cache_control_on_system_blocks() {
        // A caller marking its system prompt for provider-side prompt
        // caching sends array-form content with a `cache_control`
        // marker. The marker must reach the upstream — flattening to
        // the concatenated string silently strips it and the caller
        // pays full input price every turn (AISIX-Cloud#1110 Gap A).
        let req = ChatFormat::new(
            "claude",
            vec![
                block_message(
                    Role::System,
                    serde_json::json!([
                        {"type": "text", "text": "big stable prefix",
                         "cache_control": {"type": "ephemeral"}},
                    ]),
                ),
                ChatMessage::user("hi"),
            ],
        );
        assert_eq!(
            wire_system(&req),
            serde_json::json!([
                {"type": "text", "text": "big stable prefix",
                 "cache_control": {"type": "ephemeral"}},
            ])
        );
    }

    #[test]
    fn split_system_mixed_plain_and_block_system_messages_become_blocks() {
        // One plain system message + one block-form system message:
        // the whole system prompt goes to array form, the plain part
        // becoming its own text block, order preserved.
        let req = ChatFormat::new(
            "claude",
            vec![
                ChatMessage::system("you are helpful"),
                block_message(
                    Role::System,
                    serde_json::json!([
                        {"type": "text", "text": "cached tail",
                         "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                    ]),
                ),
                ChatMessage::user("hi"),
            ],
        );
        assert_eq!(
            wire_system(&req),
            serde_json::json!([
                {"type": "text", "text": "you are helpful"},
                {"type": "text", "text": "cached tail",
                 "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            ])
        );
    }

    #[test]
    fn split_system_preserves_cache_control_on_user_content_blocks() {
        // Per-block structure must survive: a marker on block 2 of 2
        // means "cache through here" — concatenating the blocks into
        // one loses the position along with the marker.
        let req = ChatFormat::new(
            "claude",
            vec![block_message(
                Role::User,
                serde_json::json!([
                    {"type": "text", "text": "conversation so far"},
                    {"type": "text", "text": "latest turn",
                     "cache_control": {"type": "ephemeral"}},
                ]),
            )],
        );
        let (_system, msgs) = split_system(&req).unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[0].content.len(), 2);
        assert_eq!(msgs[0].content[0]["text"], "conversation so far");
        assert!(msgs[0].content[0].get("cache_control").is_none());
        assert_eq!(
            msgs[0].content[1]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
    }

    #[test]
    fn split_system_preserves_cache_control_on_assistant_content_blocks() {
        // Markers on replayed assistant history turns must survive too
        // — and tool_calls translation still appends its tool_use
        // blocks after the text blocks.
        let mut msg = block_message(
            Role::Assistant,
            serde_json::json!([
                {"type": "text", "text": "prior answer",
                 "cache_control": {"type": "ephemeral"}},
            ]),
        );
        msg.extra.insert(
            "tool_calls".into(),
            serde_json::json!([{
                "id": "t1", "type": "function",
                "function": {"name": "f", "arguments": "{}"},
            }]),
        );
        let req = ChatFormat::new("claude", vec![ChatMessage::user("hi"), msg]);
        let (_system, msgs) = split_system(&req).unwrap();
        assert_eq!(msgs[1].role, "assistant");
        assert_eq!(msgs[1].content.len(), 2);
        assert_eq!(
            msgs[1].content[0]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
        assert_eq!(msgs[1].content[1]["type"], "tool_use");
    }

    #[test]
    fn user_image_parts_become_image_blocks_in_order() {
        // An image part reaches Claude as an image block in the caller's
        // position, never dropped — a dropped image is a request the model
        // answers blind. The part's prompt-cache marker rides along.
        let req = ChatFormat::new(
            "claude",
            vec![block_message(
                Role::User,
                serde_json::json!([
                    {"type": "text", "text": "what is this?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,xyz"},
                     "cache_control": {"type": "ephemeral"}},
                    {"type": "image_url", "image_url": {"url": "https://x.example/cat.webp"}},
                    {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBE"}},
                ]),
            )],
        );
        let (_system, msgs) = split_system(&req).unwrap();
        assert_eq!(
            msgs[0].content,
            vec![
                serde_json::json!({"type": "text", "text": "what is this?"}),
                serde_json::json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "xyz"},
                                   "cache_control": {"type": "ephemeral"}}),
                serde_json::json!({"type": "image", "source": {"type": "url", "url": "https://x.example/cat.webp"}}),
                serde_json::json!({"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}}),
            ]
        );
    }

    #[test]
    fn user_parts_claude_cannot_take_are_refused_by_name() {
        let cases = [
            (
                MediaUrls::Accepted,
                serde_json::json!({"type": "input_audio", "input_audio": {"data": "UklG", "format": "wav"}}),
                "audio",
            ),
            (
                MediaUrls::Accepted,
                serde_json::json!({"type": "image_url", "image_url": {"url": "http://x.example/cat.png"}}),
                "https://",
            ),
            (
                MediaUrls::Accepted,
                serde_json::json!({"type": "image_url", "image_url": {"url": "gs://b/cat.png"}}),
                "https://",
            ),
            (
                MediaUrls::Accepted,
                serde_json::json!({"type": "video_url", "video_url": {"url": "x"}}),
                "video_url",
            ),
            (
                MediaUrls::Refused("Claude on Vertex AI"),
                serde_json::json!({"type": "image_url", "image_url": {"url": "https://x.example/cat.png"}}),
                "Claude on Vertex AI",
            ),
        ];
        for (urls, part, expected) in cases {
            let req = ChatFormat::new(
                "claude",
                vec![block_message(
                    Role::User,
                    serde_json::json!([{"type": "text", "text": "hi"}, part]),
                )],
            );
            let err = split_system_with(&req, true, true, urls, &FetchedMedia::default())
                .unwrap_err()
                .to_string();
            assert!(err.starts_with("messages[0].content[1]: "), "{err}");
            assert!(err.contains(expected), "{expected} not in {err}");
        }
    }

    #[test]
    fn tool_result_media_rides_inside_the_tool_result() {
        let mut tool = block_message(
            Role::Tool,
            serde_json::json!([
                {"type": "text", "text": "shot:", "cache_control": {"type": "ephemeral"}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,xyz"}},
                {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBE"}},
            ]),
        );
        tool.tool_call_id = Some("call_1".into());
        let req = ChatFormat::new("claude", vec![ChatMessage::user("hi"), tool]);
        let (_system, msgs) = split_system(&req).unwrap();
        assert_eq!(
            msgs[0].content[1],
            serde_json::json!({
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "text", "text": "shot:"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "xyz"}},
                    {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}},
                ],
                "cache_control": {"type": "ephemeral"},
            })
        );
    }

    /// Media Claude cannot take is refused in a tool result exactly as it
    /// is in a user turn.
    #[test]
    fn tool_result_audio_is_refused_as_in_a_user_turn() {
        let mut tool = block_message(
            Role::Tool,
            serde_json::json!([{"type": "input_audio", "input_audio": {"data": "UklG", "format": "wav"}}]),
        );
        tool.tool_call_id = Some("call_1".into());
        let req = ChatFormat::new("claude", vec![ChatMessage::user("hi"), tool]);
        let err = split_system(&req).unwrap_err().to_string();
        assert_eq!(
            err,
            "messages[1].content[0]: Claude models do not accept audio input"
        );
    }

    #[test]
    fn split_system_drops_degenerate_text_blocks_but_keeps_marked_ones() {
        // Empty / missing-text segments are common from templating code
        // and vanished in the old flatten; Anthropic rejects them
        // per-block, so forwarding them would 400 requests that worked
        // before. They must be filtered while the marked block survives.
        let req = ChatFormat::new(
            "claude",
            vec![block_message(
                Role::User,
                serde_json::json!([
                    {"type": "text", "text": ""},
                    {"type": "text"},
                    {"type": "text", "text": "   "},
                    {"type": "text", "text": "hi",
                     "cache_control": {"type": "ephemeral"}},
                ]),
            )],
        );
        let (_system, msgs) = split_system(&req).unwrap();
        assert_eq!(
            msgs[0].content,
            vec![serde_json::json!({
                "type": "text", "text": "hi",
                "cache_control": {"type": "ephemeral"},
            })]
        );
    }

    #[test]
    fn split_system_strips_stray_fields_from_forwarded_blocks() {
        // Callers built against lax OpenAI-compatible upstreams replay
        // assembled history carrying per-part metadata (e.g. a
        // streaming `index`). Anthropic's strict validator rejects
        // unknown block fields, and the old flatten path absorbed them
        // — only the fields Anthropic accepts may forward.
        let req = ChatFormat::new(
            "claude",
            vec![block_message(
                Role::User,
                serde_json::json!([
                    {"type": "text", "text": "hi", "index": 0,
                     "annotations": [],
                     "cache_control": {"type": "ephemeral"}},
                ]),
            )],
        );
        let (_system, msgs) = split_system(&req).unwrap();
        assert_eq!(
            msgs[0].content,
            vec![serde_json::json!({
                "type": "text", "text": "hi",
                "cache_control": {"type": "ephemeral"},
            })]
        );
    }

    #[test]
    fn translate_tools_preserves_cache_control_marker() {
        // Anthropic tools accept a `cache_control` marker on the tool
        // entry; OpenAI-shape callers attach it at the tool's top
        // level (or inside `function`). Both spellings must survive —
        // tool definitions sit first in the prompt-cache prefix
        // hierarchy, so a stripped marker silently disables the
        // caller's whole caching strategy.
        let tools = serde_json::json!([
            {"type": "function",
             "function": {"name": "a", "parameters": {"type": "object"}},
             "cache_control": {"type": "ephemeral"}},
            {"type": "function",
             "function": {"name": "b", "cache_control": {"type": "ephemeral", "ttl": "1h"}}},
            {"type": "function", "function": {"name": "c"}},
        ]);
        let translated = translate_openai_tools_to_anthropic(tools).unwrap().unwrap();
        assert_eq!(
            translated[0]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
        assert_eq!(
            translated[1]["cache_control"],
            serde_json::json!({"type": "ephemeral", "ttl": "1h"})
        );
        assert!(translated[2].get("cache_control").is_none());
    }

    /// Build a request from `req`, run injection with `ttl`, and return
    /// the serialized wire body — what the upstream actually receives.
    fn injected_wire(req: &ChatFormat, ttl: &str) -> serde_json::Value {
        let (system, messages) = split_system(req).unwrap();
        let mut built = build_request(req, "claude-sonnet-4-5", system, messages, false).unwrap();
        inject_cache_breakpoints(&mut built, ttl);
        serde_json::to_value(&built).unwrap()
    }

    #[test]
    fn inject_marks_last_system_block_and_final_message_block() {
        let req = ChatFormat::new(
            "claude",
            vec![
                ChatMessage::system("big stable prefix"),
                ChatMessage::user("first"),
                ChatMessage::assistant("answer"),
                ChatMessage::user("latest"),
            ],
        );
        let wire = injected_wire(&req, "5m");
        // Plain-string system promotes to a one-block array carrying the
        // 5m marker (bare ephemeral form).
        assert_eq!(
            wire["system"],
            serde_json::json!([
                {"type": "text", "text": "big stable prefix",
                 "cache_control": {"type": "ephemeral"}},
            ])
        );
        // Only the final message's last block is marked; earlier turns
        // stay clean.
        let msgs = wire["messages"].as_array().unwrap();
        assert!(msgs[0]["content"][0].get("cache_control").is_none());
        let last = msgs.last().unwrap();
        assert_eq!(last["role"], "user");
        assert_eq!(
            last["content"][0]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
    }

    #[test]
    fn inject_one_hour_ttl_carries_explicit_ttl() {
        let req = ChatFormat::new("claude", vec![ChatMessage::user("hi")]);
        let wire = injected_wire(&req, "1h");
        let msgs = wire["messages"].as_array().unwrap();
        assert_eq!(
            msgs[0]["content"][0]["cache_control"],
            serde_json::json!({"type": "ephemeral", "ttl": "1h"})
        );
    }

    #[test]
    fn inject_with_no_system_marks_only_the_trailing_message() {
        let req = ChatFormat::new("claude", vec![ChatMessage::user("hi")]);
        let wire = injected_wire(&req, "5m");
        assert!(wire.get("system").is_none() || wire["system"].is_null());
        assert_eq!(
            wire["messages"][0]["content"][0]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
    }

    #[test]
    fn inject_stands_down_when_client_marked_a_message_block() {
        // Client set its own marker → gateway injects nothing, anywhere.
        let req = ChatFormat::new(
            "claude",
            vec![
                ChatMessage::system("prefix"),
                block_message(
                    Role::User,
                    serde_json::json!([
                        {"type": "text", "text": "hi",
                         "cache_control": {"type": "ephemeral"}},
                    ]),
                ),
            ],
        );
        let wire = injected_wire(&req, "5m");
        // System stayed the plain string form (never promoted / marked).
        assert_eq!(wire["system"], serde_json::json!("prefix"));
        // The one marker present is the client's; no second one added.
        assert_eq!(
            wire["messages"][0]["content"][0]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
    }

    #[test]
    fn inject_stands_down_when_client_marked_a_tool() {
        // A marker on a tool definition also suppresses injection — the
        // stand-down scan covers tools, not just messages/system.
        let mut req = ChatFormat::new("claude", vec![ChatMessage::user("hi")]);
        req.extra.insert(
            "tools".into(),
            serde_json::json!([{
                "type": "function",
                "function": {"name": "f", "parameters": {"type": "object"}},
                "cache_control": {"type": "ephemeral"},
            }]),
        );
        let wire = injected_wire(&req, "5m");
        assert!(wire["messages"][0]["content"][0]
            .get("cache_control")
            .is_none());
    }

    #[test]
    fn inject_stands_down_when_client_marked_the_request() {
        let mut req = ChatFormat::new("claude", vec![ChatMessage::user("hi")]);
        let marker = serde_json::json!({"type": "ephemeral"});
        req.extra.insert("cache_control".into(), marker.clone());
        let wire = injected_wire(&req, "5m");
        assert_eq!(wire["cache_control"], marker);
        assert!(wire["messages"][0]["content"][0]
            .get("cache_control")
            .is_none());
    }

    #[test]
    fn inject_skips_empty_text_final_block() {
        // A final user turn of only blank text parts degrades to a single
        // empty text block. Anthropic 400s on cache_control attached to an
        // empty text block, so the injector must leave it unmarked.
        let req = ChatFormat::new(
            "claude",
            vec![
                ChatMessage::system("prefix"),
                block_message(
                    Role::User,
                    serde_json::json!([
                        {"type": "text", "text": "  "},
                    ]),
                ),
            ],
        );
        let wire = injected_wire(&req, "5m");
        // System still gets its marker (non-empty), but the degraded
        // empty final block does not.
        assert_eq!(
            wire["system"][0]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
        assert_eq!(
            wire["messages"][0]["content"][0],
            serde_json::json!({"type": "text", "text": ""})
        );
    }

    #[test]
    fn inject_skips_blank_system_prompt() {
        // A whitespace-only system message promotes to an empty text
        // block; it must not be marked (same 400 hazard).
        let req = ChatFormat::new(
            "claude",
            vec![ChatMessage::system("   "), ChatMessage::user("hi")],
        );
        let wire = injected_wire(&req, "5m");
        // Left a string: as a block, blank text is a 400 with or without a
        // marker. The trailing user message still gets one.
        assert!(!wire["system"].is_array());
        assert_eq!(
            wire["messages"][0]["content"][0]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
    }

    #[test]
    fn inject_marks_only_the_last_block_of_a_multi_block_final_message() {
        // Final message with several content blocks: only the LAST is
        // marked (a marker means "cache through here"), earlier blocks
        // stay clean — guards against marking the first or every block.
        let req = ChatFormat::new(
            "claude",
            vec![block_message(
                Role::User,
                serde_json::json!([
                    {"type": "text", "text": "block A"},
                    {"type": "text", "text": "block B"},
                    {"type": "text", "text": "block C"},
                ]),
            )],
        );
        let wire = injected_wire(&req, "5m");
        let content = wire["messages"][0]["content"].as_array().unwrap();
        assert_eq!(content.len(), 3);
        assert!(content[0].get("cache_control").is_none());
        assert!(content[1].get("cache_control").is_none());
        assert_eq!(
            content[2]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
    }

    #[test]
    fn inject_appends_marker_to_client_block_form_system() {
        // Client sent a block-form system with NO marker of its own:
        // injection marks its last block in place (no string promotion).
        let req = ChatFormat::new(
            "claude",
            vec![
                block_message(
                    Role::System,
                    serde_json::json!([
                        {"type": "text", "text": "line one"},
                        {"type": "text", "text": "line two"},
                    ]),
                ),
                ChatMessage::user("hi"),
            ],
        );
        let wire = injected_wire(&req, "5m");
        let sys = wire["system"].as_array().unwrap();
        assert_eq!(sys.len(), 2);
        assert!(sys[0].get("cache_control").is_none());
        assert_eq!(
            sys[1]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
    }

    #[test]
    fn build_request_applies_default_max_tokens_when_unset() {
        let req = ChatFormat::new("claude", vec![ChatMessage::user("hi")]);
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "claude-sonnet-4-5", None, messages, false).unwrap();
        assert_eq!(built.max_tokens, DEFAULT_MAX_TOKENS);

        let req = ChatFormat {
            max_tokens: Some(256),
            ..ChatFormat::new("claude", vec![ChatMessage::user("hi")])
        };
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "claude-sonnet-4-5", None, messages, false).unwrap();
        assert_eq!(built.max_tokens, 256);
    }

    #[test]
    fn tool_use_block_translates_to_openai_tool_calls_in_extra() {
        // Anthropic Messages response with a tool_use content block
        // (the model decided to call a tool) — verbatim shape from
        // <https://docs.anthropic.com/en/api/messages#example-of-tool-use>.
        let body = r#"{
            "id": "msg_tool_01",
            "type": "message",
            "role": "assistant",
            "model": "claude-3-5-sonnet-20241022",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_abc",
                    "name": "get_weather",
                    "input": {"location": "San Francisco, CA", "unit": "celsius"}
                }
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 12, "output_tokens": 8}
        }"#;
        let raw: AnthropicResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);

        // stop_reason "tool_use" → finish_reason ToolCalls.
        assert_eq!(out.finish_reason, FinishReason::ToolCalls);
        // #395: when only tool_use blocks are emitted (no text), the
        // OpenAI-shape content is `null`, not `""`.
        assert_eq!(out.message.content, None);

        // tool_calls translation lives in `message.extra` so the
        // proxy renderer flattens it onto the wire as a top-level
        // OpenAI-shape field.
        let tool_calls = out
            .message
            .extra
            .get("tool_calls")
            .expect("tool_calls populated in extra")
            .as_array()
            .expect("tool_calls is an array");
        assert_eq!(tool_calls.len(), 1);
        let tc = &tool_calls[0];
        assert_eq!(tc["id"], "toolu_abc");
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "get_weather");
        // OpenAI's `arguments` is a JSON-encoded STRING, not the
        // parsed object — SDK consumers `JSON.parse` it.
        let args_str = tc["function"]["arguments"]
            .as_str()
            .expect("arguments is a string");
        let args: serde_json::Value = serde_json::from_str(args_str).unwrap();
        assert_eq!(args["location"], "San Francisco, CA");
        assert_eq!(args["unit"], "celsius");
    }

    #[test]
    fn mixed_text_and_tool_use_blocks_both_surface() {
        // The model can emit text BEFORE invoking a tool. Both must
        // reach the OpenAI-SDK caller: text → message.content,
        // tool_use → message.extra["tool_calls"].
        let body = r#"{
            "id": "msg_mixed_01",
            "type": "message",
            "role": "assistant",
            "model": "claude-3-5-sonnet-20241022",
            "content": [
                {"type": "text", "text": "Let me check the weather."},
                {"type": "tool_use", "id": "toolu_x", "name": "get_weather",
                 "input": {"location": "NYC"}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 5, "output_tokens": 10}
        }"#;
        let raw: AnthropicResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert_eq!(out.message.content_str(), "Let me check the weather.");
        assert!(out.message.extra.get("tool_calls").is_some());
    }

    #[test]
    fn explicit_empty_text_block_stays_empty_string_not_null() {
        // #395 refinement: distinguish "no text block at all" (→ null)
        // from an explicit empty text block (→ ""). A response carrying
        // a `{"type":"text","text":""}` block must surface `Some("")`,
        // not `None`.
        let body = r#"{
            "id": "msg_empty_text_01",
            "type": "message",
            "role": "assistant",
            "model": "claude-3-5-sonnet-20241022",
            "content": [{"type": "text", "text": ""}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 0}
        }"#;
        let raw: AnthropicResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert_eq!(out.message.content, Some(String::new()));
    }

    #[test]
    fn parallel_tool_use_blocks_emit_array_in_order() {
        // Anthropic supports parallel tool calls — multiple tool_use
        // blocks in one response. Each must produce a tool_calls
        // entry, in the same order as the upstream emitted them.
        let body = r#"{
            "id": "msg_parallel_01",
            "type": "message",
            "role": "assistant",
            "model": "claude-3-5-sonnet-20241022",
            "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                 "input": {"location": "SF"}},
                {"type": "tool_use", "id": "toolu_2", "name": "get_time",
                 "input": {"timezone": "PST"}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 20}
        }"#;
        let raw: AnthropicResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        let tool_calls = out
            .message
            .extra
            .get("tool_calls")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(tool_calls.len(), 2);
        assert_eq!(tool_calls[0]["id"], "toolu_1");
        assert_eq!(tool_calls[0]["function"]["name"], "get_weather");
        assert_eq!(tool_calls[1]["id"], "toolu_2");
        assert_eq!(tool_calls[1]["function"]["name"], "get_time");
    }

    #[test]
    fn tool_use_with_no_input_emits_empty_object_arguments() {
        // OpenAI emits `arguments: "{}"` for no-args tool calls, not
        // `"null"`. SDK consumers do `JSON.parse(arguments)` — `null`
        // yields a non-object, breaking idiomatic agent code.
        let body = r#"{
            "id": "msg_no_args",
            "type": "message",
            "role": "assistant",
            "model": "c",
            "content": [
                {"type": "tool_use", "id": "tu", "name": "noop"}
            ],
            "stop_reason": "tool_use"
        }"#;
        let raw: AnthropicResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        let tc = &out.message.extra["tool_calls"][0];
        assert_eq!(tc["function"]["arguments"], "{}");
    }

    #[test]
    fn tool_choice_string_forms_translate_to_anthropic_object_shape() {
        // OpenAI: "auto" | "none" | "required"
        // Anthropic: {"type":"auto"} | {"type":"none"} | {"type":"any"}
        assert_eq!(
            translate_openai_tool_choice_to_anthropic(serde_json::json!("auto")).unwrap(),
            Some(serde_json::json!({"type": "auto"})),
        );
        assert_eq!(
            translate_openai_tool_choice_to_anthropic(serde_json::json!("none")).unwrap(),
            Some(serde_json::json!({"type": "none"})),
        );
        // "required" → "any" (Anthropic's name for "must call something")
        assert_eq!(
            translate_openai_tool_choice_to_anthropic(serde_json::json!("required")).unwrap(),
            Some(serde_json::json!({"type": "any"})),
        );
    }

    #[test]
    fn tool_choice_specific_function_translates_to_anthropic_tool() {
        // OpenAI: {type:"function", function:{name:"X"}}
        // Anthropic: {type:"tool", name:"X"}
        let openai = serde_json::json!({
            "type": "function",
            "function": {"name": "get_weather"}
        });
        assert_eq!(
            translate_openai_tool_choice_to_anthropic(openai).unwrap(),
            Some(serde_json::json!({"type": "tool", "name": "get_weather"})),
        );
    }

    #[test]
    fn tool_choice_outside_openais_contract_is_refused() {
        for choice in [serde_json::json!("invalid_form"), serde_json::json!(42)] {
            assert!(translate_openai_tool_choice_to_anthropic(choice).is_err());
        }
        assert_eq!(
            translate_openai_tool_choice_to_anthropic(serde_json::json!(null)).unwrap(),
            None
        );
    }

    /// OpenAI-only fields have no Anthropic slot and are dropped; the ones
    /// with a same-meaning slot are written there; a field OpenAI does not
    /// define is the caller's Anthropic-native field and goes through.
    #[test]
    fn openai_only_fields_are_dropped_and_mapped_ones_written_in_their_slot() {
        let build = |extra: serde_json::Value| {
            let req = ChatFormat {
                extra: extra.as_object().unwrap().clone(),
                ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
            };
            let (_system, messages) = split_system(&req).unwrap();
            serde_json::to_value(
                build_request(&req, "claude-sonnet-4-5", None, messages, false).unwrap(),
            )
            .unwrap()
        };
        let body = build(serde_json::json!({
            "seed": 1, "n": 2, "logprobs": true, "top_logprobs": 2, "logit_bias": {"1": 1},
            "presence_penalty": 0.1, "frequency_penalty": 0.1, "store": true,
            "prompt_cache_key": "k", "verbosity": "low", "modalities": ["text"],
            "moderation": "low", "prompt_cache_options": {"ttl": "1h"},
            "user": "end-user-1", "top_k": 7, "service_tier": "auto",
        }));
        for dropped in [
            "seed",
            "n",
            "logprobs",
            "top_logprobs",
            "logit_bias",
            "presence_penalty",
            "frequency_penalty",
            "store",
            "prompt_cache_key",
            "verbosity",
            "modalities",
            "moderation",
            "prompt_cache_options",
            "user",
        ] {
            assert!(body.get(dropped).is_none(), "{dropped} reached Claude");
        }
        assert_eq!(
            body["metadata"],
            serde_json::json!({"user_id": "end-user-1"})
        );
        assert_eq!(body["top_k"], 7);
        assert_eq!(body["service_tier"], "auto");

        let body = build(serde_json::json!({"safety_identifier": "sid", "metadata": {"tag": "x"}}));
        assert_eq!(body["metadata"], serde_json::json!({"user_id": "sid"}));
        let body = build(serde_json::json!({"metadata": {"tag": "x"}}));
        assert!(body.get("metadata").is_none());
        // Both identifiers: a non-empty safety_identifier wins, an empty
        // or null one falls back to user, and neither key reaches Claude.
        for (sent, want) in [
            (
                serde_json::json!({"user": "u", "safety_identifier": "s"}),
                "s",
            ),
            (
                serde_json::json!({"user": "u", "safety_identifier": ""}),
                "u",
            ),
            (
                serde_json::json!({"user": "u", "safety_identifier": null}),
                "u",
            ),
        ] {
            let body = build(sent.clone());
            assert_eq!(
                body["metadata"],
                serde_json::json!({"user_id": want}),
                "{sent}"
            );
            assert!(body.get("user").is_none(), "{sent}");
            assert!(body.get("safety_identifier").is_none(), "{sent}");
        }
    }

    fn claude_body(extra: serde_json::Value) -> serde_json::Value {
        let req = ChatFormat {
            extra: extra.as_object().unwrap().clone(),
            ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
        };
        let (_system, messages) = split_system(&req).unwrap();
        serde_json::to_value(
            build_request(&req, "claude-sonnet-4-5", None, messages, false).unwrap(),
        )
        .unwrap()
    }

    /// `auto` is one tier on both APIs; `standard_only` is Anthropic's name
    /// for OpenAI's `default`. The others Anthropic does not sell.
    #[test]
    fn a_service_tier_reaches_claude_only_in_its_own_vocabulary() {
        for (sent, want) in [
            ("auto", Some("auto")),
            ("standard_only", Some("standard_only")),
            ("default", Some("standard_only")),
            ("flex", None),
            ("priority", None),
        ] {
            let body = claude_body(serde_json::json!({"service_tier": sent}));
            assert_eq!(body["service_tier"].as_str(), want, "{sent}");
        }
        let body = claude_body(serde_json::json!({"service_tier": null}));
        assert!(body.get("service_tier").is_none());
    }

    #[test]
    fn a_native_thinking_budget_without_a_cap_gets_one_above_it() {
        let thinking = serde_json::json!({"type": "enabled", "budget_tokens": 10000});
        let body = claude_body(serde_json::json!({"thinking": thinking}));
        assert_eq!(body["max_tokens"], 10000 + DEFAULT_MAX_TOKENS);
        let body =
            claude_body(serde_json::json!({"thinking": thinking, "max_completion_tokens": 12000}));
        assert_eq!(body["max_tokens"], 12000);
        let body = claude_body(serde_json::json!({"thinking": {"type": "adaptive"}}));
        assert_eq!(body["max_tokens"], DEFAULT_MAX_TOKENS);
    }

    #[test]
    fn a_function_without_a_complete_schema_still_makes_a_claude_tool() {
        let tool = |parameters: serde_json::Value| {
            let mut function = serde_json::json!({"name": "f"});
            if parameters != "absent" {
                function["parameters"] = parameters;
            }
            let body = claude_body(
                serde_json::json!({"tools": [{"type": "function", "function": function}]}),
            );
            body["tools"][0]["input_schema"].clone()
        };
        let empty = serde_json::json!({"type": "object", "properties": {}});
        assert_eq!(tool("absent".into()), empty);
        assert_eq!(tool(serde_json::Value::Null), empty);
        assert_eq!(
            tool(serde_json::json!({"properties": {"a": {}}})),
            serde_json::json!({"type": "object", "properties": {"a": {}}})
        );
    }

    #[test]
    fn an_allowed_tools_choice_offers_claude_only_those_tools() {
        let function =
            |name: &str| serde_json::json!({"type": "function", "function": {"name": name}});
        let body = |mode: &str, allowed: &str| {
            claude_body(serde_json::json!({
                "tools": [function("a"), function("b")],
                "tool_choice": {"type": "allowed_tools",
                                "allowed_tools": {"mode": mode, "tools": [function(allowed)]}},
            }))
        };
        let required = body("required", "b");
        assert_eq!(required["tools"].as_array().unwrap().len(), 1);
        assert_eq!(required["tools"][0]["name"], "b");
        assert_eq!(required["tool_choice"], serde_json::json!({"type": "any"}));
        assert_eq!(body("auto", "b")["tool_choice"]["type"], "auto");
        let undeclared = body("required", "c");
        assert_eq!(undeclared["tools"].as_array().unwrap().len(), 2);
        assert!(undeclared.get("tool_choice").is_none());
    }

    /// A tool-call id another provider minted (Moonshot's `search:0`) goes to
    /// Claude in its character set, the call and its result still paired: on
    /// a translated history and on a native one.
    #[test]
    fn a_foreign_tool_call_id_reaches_claude_in_its_character_set() {
        let mut result = ChatMessage::user("sunny");
        result.role = Role::Tool;
        result.tool_call_id = Some("search:0".into());
        let req = ChatFormat::new(
            "c",
            vec![tool_call_assistant("search:0", "search", "{}"), result],
        );
        let (_, messages) = split_system(&req).unwrap();
        let id = messages[0].content[0]["id"].as_str().unwrap();
        assert_eq!(id, claude_tool_call_id("search:0"));
        assert_eq!(messages[1].content[0]["tool_use_id"], id);

        let history = |id: &str| {
            serde_json::json!({"model": "m", "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": id, "name": "search", "input": {"id": "a:b"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": id, "content": "sunny"}]},
            ]})
        };
        let sent = history("search:0__thought__c2ln");
        let native = claude_history(&sent);
        assert_eq!(*native, history(id));
        let own = history("toolu_01A");
        assert!(matches!(claude_history(&own), Cow::Borrowed(_)));
    }

    /// A turn holding only Claude's signed thinking goes back to Claude, but
    /// not at the end of the request, which Claude refuses.
    #[test]
    fn a_turn_of_signed_thinking_alone_goes_back_to_claude_only() {
        let mut thinking = ChatMessage::assistant("");
        thinking.reasoning_blocks = vec![ReasoningItem::thinking(
            ReasoningOrigin::new(Publisher::Claude, "pk"),
            "hm".into(),
            Some("sig".into()),
        )];
        let roles = |messages: Vec<ChatMessage>, claude| {
            let req = ChatFormat::new("c", messages);
            let (_, messages) = split_system_with(
                &req,
                claude,
                true,
                MediaUrls::Accepted,
                &FetchedMedia::default(),
            )
            .unwrap();
            messages
                .iter()
                .map(|m| m.role.to_string())
                .collect::<Vec<_>>()
        };
        let user = || ChatMessage::user("hi");
        let conversation = vec![user(), thinking.clone(), user()];
        assert_eq!(
            roles(conversation.clone(), true),
            ["user", "assistant", "user"]
        );
        assert_eq!(roles(conversation, false), ["user"]);
        assert_eq!(roles(vec![user(), thinking], true), ["user"]);
    }

    #[test]
    fn a_refusal_explanation_reaches_the_chat_client() {
        let details =
            serde_json::json!({"type": "refusal", "category": "cyber", "explanation": "Not that."});
        let raw: AnthropicResponse = serde_json::from_value(serde_json::json!({
            "id": "msg", "model": "c", "content": [], "stop_reason": "refusal",
            "stop_details": details,
        }))
        .unwrap();
        let resp = response_into_chat_response(raw);
        assert_eq!(resp.message.extra["refusal"], "Not that.");
        let end: AnthropicStreamEvent = serde_json::from_value(serde_json::json!({
            "type": "message_delta",
            "delta": {"stop_reason": "refusal", "stop_details": details},
        }))
        .unwrap();
        let chunk = StreamState::default().to_chunk(&end).unwrap();
        assert_eq!(chunk.delta.extra["refusal"], "Not that.");
        assert_eq!(chunk.finish_reason, Some(FinishReason::ContentFilter));
    }

    /// A reported cache hit of `0` is told apart from none reported, both
    /// ways across the protocols; so are reported reasoning tokens.
    #[test]
    fn a_reported_zero_detail_count_crosses_the_protocols() {
        let usage = |usage: serde_json::Value| {
            let raw: AnthropicResponse = serde_json::from_value(serde_json::json!({
                "id": "msg", "model": "c", "content": [], "usage": usage,
            }))
            .unwrap();
            response_into_chat_response(raw).usage
        };
        let reported = usage(serde_json::json!(
            {"input_tokens": 3, "output_tokens": 1, "cache_read_input_tokens": 0,
             "output_tokens_details": {"thinking_tokens": 0}}
        ));
        assert!(reported.openai_details.cached_tokens_reported);
        assert!(reported.openai_details.reasoning_tokens_reported);
        let absent = usage(serde_json::json!({"input_tokens": 3, "output_tokens": 1}));
        assert!(!absent.openai_details.cached_tokens_reported);
        assert!(!absent.openai_details.reasoning_tokens_reported);

        let mut state = StreamState::default();
        for event in [
            serde_json::json!({"type": "message_start", "message": {"id": "m", "model": "c",
                "usage": {"input_tokens": 3, "cache_read_input_tokens": 0}}}),
            serde_json::json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 1, "output_tokens_details": {"thinking_tokens": 0}}}),
        ] {
            let done = event["type"] == "message_delta";
            let event: AnthropicStreamEvent = serde_json::from_value(event).unwrap();
            if let Some(usage) = state.next_chunk(&event).and_then(|chunk| chunk.usage) {
                assert!(usage.openai_details.cached_tokens_reported);
                assert_eq!(usage.openai_details.reasoning_tokens_reported, done);
            }
        }

        let zeroes = UsageStats {
            openai_details: aisix_gateway::OpenAiUsageDetails {
                cached_tokens_reported: true,
                reasoning_tokens_reported: true,
                ..Default::default()
            },
            ..UsageStats::new(3, 1)
        };
        let counted = serde_json::json!({
            "input_tokens": 3, "output_tokens": 1, "cache_read_input_tokens": 0,
            "output_tokens_details": {"thinking_tokens": 0},
        });
        let resp = ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "x".into(),
            model: "u".into(),
            message: ChatMessage::assistant("ok"),
            finish_reason: FinishReason::Stop,
            usage: zeroes,
            service_tier: None,
        };
        assert_eq!(
            chat_response_into_anthropic_json(&resp, "m").unwrap()["usage"],
            counted
        );
        let mut encoder = AnthropicSseEncoder::new("x", "m", 0);
        let chunk = |delta: ChatDelta, finish_reason, usage| ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "x".into(),
            model: "u".into(),
            delta,
            finish_reason,
            usage,
            service_tier: None,
            accounting_usage: None,
        };
        let content = ChatDelta {
            content: Some("ok".into()),
            ..Default::default()
        };
        encoder.next_events(&chunk(content, None, None));
        encoder.next_events(&chunk(ChatDelta::default(), Some(FinishReason::Stop), None));
        let events = encoder.next_events(&chunk(ChatDelta::default(), None, Some(resp.usage)));
        assert_eq!(events[0].data()["usage"], counted);
    }

    /// A `system` message in the conversation can change the effort from
    /// there on, and can stop rendering once a later user message exists.
    #[test]
    fn a_system_messages_own_controls_survive_the_translation() {
        let parse = |messages: serde_json::Value| {
            parse_inbound_request(&serde_json::json!({
                "model": "m", "max_tokens": 9, "messages": messages,
                "output_config": {"effort": "high", "format": {"type": "json_schema"}},
            }))
            .unwrap()
        };
        let user = serde_json::json!({"role": "user", "content": "hi"});
        let reminder = serde_json::json!(
            {"role": "system", "clear_at": "next_user_message", "content": "be brief"}
        );
        let low = serde_json::json!(
            {"role": "system", "content": [], "output_config": {"effort": "low"}}
        );
        let chat = parse(serde_json::json!([
            user, reminder, user, low, user, reminder
        ]));
        let texts: Vec<_> = chat
            .messages
            .iter()
            .map(|m| m.content_str().into_owned())
            .collect();
        assert_eq!(texts, ["hi", "hi", "hi", "be brief"]);
        assert_eq!(
            chat.extra["output_config"],
            serde_json::json!({"effort": "low", "format": {"type": "json_schema"}})
        );
        assert_eq!(
            parse(serde_json::json!([user])).extra["output_config"]["effort"],
            "high"
        );
    }

    #[test]
    fn a_failed_tool_result_is_marked_on_the_message_it_becomes() {
        let chat = parse_inbound_request(&serde_json::json!({"model": "m", "messages": [
            {"role": "user", "content": "hi"},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "ok"},
                {"type": "tool_result", "tool_use_id": "b", "is_error": true, "content": "boom"},
                {"type": "text", "text": "go on"},
            ]},
        ]}))
        .unwrap();
        assert_eq!(chat.failed_tool_results, [2]);
        assert_eq!(chat.messages[2].tool_call_id.as_deref(), Some("b"));
    }

    #[test]
    fn a_function_tools_strict_reaches_the_claude_tool() {
        let tools = translate_openai_tools_to_anthropic(serde_json::json!([{
            "type": "function",
            "function": {"name": "f", "strict": true, "parameters": {"type": "object"}},
        }]))
        .unwrap()
        .unwrap();
        assert_eq!(tools[0]["strict"], true);
    }

    #[test]
    fn a_replayed_tool_call_without_id_or_name_is_refused() {
        for call in [
            serde_json::json!({"type": "function", "function": {"name": "f", "arguments": "{}"}}),
            serde_json::json!({"id": "c1", "type": "function", "function": {"arguments": "{}"}}),
        ] {
            let mut assistant = ChatMessage::assistant("");
            assistant
                .extra
                .insert("tool_calls".into(), serde_json::json!([call]));
            let req = ChatFormat::new("c", vec![ChatMessage::user("hi"), assistant]);
            let err = split_system(&req).unwrap_err().to_string();
            assert!(err.starts_with("messages[1].tool_calls[0]."), "{err}");
        }
    }

    /// The IR's exact budget becomes Claude's thinking block in place of
    /// the tier bucketed from it, and `top_k` reaches its slot.
    #[test]
    fn the_messages_budget_and_top_k_reach_claude_exactly() {
        let mut req = ChatFormat::new("c", vec![ChatMessage::user("hi")]);
        req.thinking_budget_tokens = Some(3000);
        req.top_k = Some(9);
        req.extra
            .insert("reasoning_effort".into(), serde_json::json!("medium"));
        let (_system, messages) = split_system(&req).unwrap();
        let body = serde_json::to_value(
            build_request(&req, "claude-sonnet-4-5", None, messages, false).unwrap(),
        )
        .unwrap();
        assert_eq!(
            body["thinking"],
            serde_json::json!({"type": "enabled", "budget_tokens": 3000})
        );
        assert!(body.get("output_config").is_none());
        assert_eq!(body["top_k"], 9);
        assert_eq!(body["max_tokens"], 3000 + DEFAULT_MAX_TOKENS);
    }

    #[test]
    fn a_messages_body_carries_top_k_and_the_exact_budget_and_refuses_wrong_types() {
        let chat = parse_inbound_request(&serde_json::json!({
            "model": "m", "max_tokens": 100, "top_k": 4,
            "thinking": {"type": "enabled", "budget_tokens": 3000},
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();
        assert_eq!(chat.top_k, Some(4));
        assert_eq!(chat.thinking_budget_tokens, Some(3000));
        for (field, value) in [
            ("temperature", serde_json::json!("hot")),
            ("top_p", serde_json::json!(true)),
            ("max_tokens", serde_json::json!(-1)),
            ("max_tokens", serde_json::json!(5_000_000_000u64)),
            ("stream", serde_json::json!("yes")),
            ("top_k", serde_json::json!(1.5)),
        ] {
            let mut body =
                serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
            body[field] = value.clone();
            let err = parse_inbound_request(&body).unwrap_err().to_string();
            assert!(
                err.starts_with(&format!("`{field}` must be")),
                "{value}: {err}"
            );
            // The scan parse leaves the judgement to the passthrough's upstream.
            assert!(parse_inbound_request_for_scan(&body).is_ok());
        }
    }

    #[test]
    fn server_tools_are_dropped_and_strict_is_carried() {
        let tools = translate_anthropic_tools_to_openai(serde_json::json!([
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 3},
            {"type": "code_execution_20250825", "name": "code_execution"},
            {"type": "web_fetch_20250910", "name": "web_fetch"},
            {"type": "advisor_20260301", "name": "advisor", "model": "claude-opus-5"},
            {"type": "bash_20250124", "name": "bash"},
            {"name": "f", "strict": true, "input_schema": {"type": "object"}},
        ]))
        .unwrap();
        let names: Vec<&str> = tools
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["bash", "f"]);
        assert_eq!(tools[1]["function"]["strict"], true);

        // A choice of a dropped tool goes with it; one of an undeclared tool
        // is the upstream's to judge.
        for (name, kept) in [("web_search", false), ("f", true), ("other", true)] {
            let mut extra = serde_json::json!({
                "tools": [
                    {"type": "web_search_20250305", "name": "web_search"},
                    {"name": "f", "input_schema": {"type": "object"}},
                ],
                "tool_choice": {"type": "tool", "name": name},
                "stop_sequences": [],
            });
            let extra = extra.as_object_mut().unwrap();
            translate_extras_to_openai_shape(extra, MappedEffort::AsWritten);
            assert_eq!(extra.contains_key("tool_choice"), kept, "{name}");
            assert!(!extra.contains_key("stop"));
        }
    }

    #[test]
    fn claudes_stop_reasons_take_openais_names() {
        for (raw, want) in [
            ("refusal", FinishReason::ContentFilter),
            ("model_context_window_exceeded", FinishReason::Length),
            ("schema_enforcement_failed", FinishReason::Length),
            ("pause_turn", FinishReason::Stop),
        ] {
            assert_eq!(map_stop_reason(Some(raw)), want, "{raw}");
        }
    }

    #[test]
    fn an_openai_refusal_renders_as_a_claude_refusal() {
        let mut message = ChatMessage::assistant("");
        message.content = None;
        message.extra.insert(
            "refusal".into(),
            serde_json::json!("I can't help with that."),
        );
        let resp = ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "x".into(),
            model: "u".into(),
            message,
            finish_reason: FinishReason::Stop,
            usage: UsageStats::new(0, 0),
            service_tier: None,
        };
        let body = chat_response_into_anthropic_json(&resp, "m").unwrap();
        assert_eq!(body["stop_reason"], "refusal");
        assert_eq!(
            body["content"],
            serde_json::json!([{"type": "text", "text": "I can't help with that."}])
        );
    }

    // ─── Anthropic → OpenAI tool translation (#236) ──────────────

    #[test]
    fn anthropic_tools_translate_to_openai_function_shape() {
        let anthropic = serde_json::json!([
            {
                "name": "get_weather",
                "description": "Get current weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        ]);
        let result = translate_anthropic_tools_to_openai(anthropic).unwrap();
        let arr = result.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["type"], "function");
        assert_eq!(arr[0]["function"]["name"], "get_weather");
        assert_eq!(arr[0]["function"]["description"], "Get current weather");
        assert_eq!(arr[0]["function"]["parameters"]["type"], "object");
    }

    #[test]
    fn anthropic_tool_without_description_or_schema_still_translates() {
        let anthropic = serde_json::json!([{"name": "noop"}]);
        let result = translate_anthropic_tools_to_openai(anthropic).unwrap();
        let tool = &result.as_array().unwrap()[0];
        assert_eq!(tool["type"], "function");
        assert_eq!(tool["function"]["name"], "noop");
        assert!(tool["function"].get("description").is_none());
        assert!(tool["function"].get("parameters").is_none());
    }

    #[test]
    fn tools_and_calls_with_odd_parts_are_translated() {
        let tools = translate_openai_tools_to_anthropic(serde_json::json!([
            {"type": "code_interpreter"},
            {"cache_control": null, "function": {
                "name": "f", "description": null, "strict": null, "cache_control": {},
                "parameters": {"type": ["object", "null"]},
            }},
            {"type": "function", "function": {
                "name": "g", "strict": true, "parameters": {"properties": {}},
            }},
        ]));
        assert_eq!(
            serde_json::json!(tools.unwrap()),
            serde_json::json!([
                {
                    "name": "f", "description": null, "cache_control": null,
                    "input_schema": {"type": ["object", "null"]},
                },
                {
                    "name": "g", "strict": true,
                    "input_schema": {
                        "type": "object", "properties": {}, "additionalProperties": false,
                    },
                },
            ])
        );
        for (tool, refusal) in [
            (serde_json::json!(7), "tools[1].function is required"),
            (
                serde_json::json!({"function": [], "type": "function"}),
                "tools[1].function is required",
            ),
            (
                serde_json::json!({"function": {"name": 7, "parameters": 7}}),
                "tools[1].function.name is required",
            ),
            (
                serde_json::json!({"function": {"name": "f", "parameters": 7}}),
                "tools[1].function.parameters must be an object",
            ),
        ] {
            let tools = serde_json::json!([{"type": "code_interpreter"}, tool]);
            match translate_openai_tools_to_anthropic(tools) {
                Err(BridgeError::InvalidRequest(message)) => assert_eq!(message, refusal),
                other => panic!("{refusal}: {other:?}"),
            }
        }
        let tools = translate_anthropic_tools_to_openai(serde_json::json!([
            {"name": 7, "input_schema": {}},
            {"name": "f", "strict": null, "input_schema": {"type": "object"}},
        ]));
        assert_eq!(
            tools,
            Some(serde_json::json!([{
                "type": "function",
                "function": {"name": "f", "parameters": {"type": "object"}},
            }]))
        );
        let no_input = serde_json::json!({"type": "tool_use", "id": "a", "name": "f"});
        let chat = parse_inbound_request(&serde_json::json!({
            "model": "m",
            "messages": [{"role": "assistant", "content": [no_input]}],
        }))
        .unwrap();
        assert_eq!(
            chat.messages[0].extra["tool_calls"][0]["function"],
            serde_json::json!({"name": "f", "arguments": "{}"})
        );
    }

    #[test]
    fn anthropic_tools_non_array_returns_none() {
        assert!(translate_anthropic_tools_to_openai(serde_json::json!("not_array")).is_none());
    }

    #[test]
    fn anthropic_tools_empty_array_returns_none() {
        assert!(translate_anthropic_tools_to_openai(serde_json::json!([])).is_none());
    }

    #[test]
    fn anthropic_tools_entries_without_name_are_skipped() {
        let anthropic = serde_json::json!([
            {"description": "no name field"},
            {"name": "valid", "description": "ok"}
        ]);
        let result = translate_anthropic_tools_to_openai(anthropic).unwrap();
        let arr = result.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["function"]["name"], "valid");
    }

    #[test]
    fn anthropic_tool_choice_auto_translates() {
        assert_eq!(
            translate_anthropic_tool_choice_to_openai(serde_json::json!({"type": "auto"})),
            Some(serde_json::json!("auto")),
        );
    }

    #[test]
    fn anthropic_tool_choice_any_translates_to_required() {
        assert_eq!(
            translate_anthropic_tool_choice_to_openai(serde_json::json!({"type": "any"})),
            Some(serde_json::json!("required")),
        );
    }

    #[test]
    fn anthropic_tool_choice_none_translates() {
        assert_eq!(
            translate_anthropic_tool_choice_to_openai(serde_json::json!({"type": "none"})),
            Some(serde_json::json!("none")),
        );
    }

    #[test]
    fn anthropic_tool_choice_specific_tool_translates() {
        let anthropic = serde_json::json!({"type": "tool", "name": "get_weather"});
        assert_eq!(
            translate_anthropic_tool_choice_to_openai(anthropic),
            Some(serde_json::json!({"type": "function", "function": {"name": "get_weather"}})),
        );
    }

    #[test]
    fn anthropic_tool_choice_unrecognised_returns_none() {
        assert!(
            translate_anthropic_tool_choice_to_openai(serde_json::json!({"type": "unknown"}))
                .is_none()
        );
        assert!(translate_anthropic_tool_choice_to_openai(serde_json::json!("auto")).is_none());
        assert!(translate_anthropic_tool_choice_to_openai(serde_json::json!(42)).is_none());
    }

    #[test]
    fn build_request_translates_max_completion_tokens_and_stop() {
        let build_with = |extra: serde_json::Value, max_tokens: Option<u32>| {
            let req = ChatFormat {
                max_tokens,
                extra: extra.as_object().unwrap().clone(),
                ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
            };
            let (_system, messages) = split_system(&req).unwrap();
            serde_json::to_value(
                build_request(&req, "claude-sonnet-4-5", None, messages, false).unwrap(),
            )
            .unwrap()
        };
        let body = build_with(
            serde_json::json!({"max_completion_tokens": 77, "stop": "END"}),
            Some(33),
        );
        assert_eq!(body["max_tokens"], 77);
        assert_eq!(body["stop_sequences"], serde_json::json!(["END"]));
        assert!(body.get("max_completion_tokens").is_none() && body.get("stop").is_none());

        // A native `stop_sequences` is the more specific statement and wins.
        let body = build_with(
            serde_json::json!({"stop": ["a"], "stop_sequences": ["b"], "max_completion_tokens": null}),
            None,
        );
        assert_eq!(body["stop_sequences"], serde_json::json!(["b"]));
        assert_eq!(body["max_tokens"], DEFAULT_MAX_TOKENS);
        assert!(body.get("max_completion_tokens").is_none() && body.get("stop").is_none());

        // A value OpenAI's contract does not allow cannot be written into
        // Anthropic's slot, and is refused naming the field.
        for (extra, field) in [
            (serde_json::json!({"stop": 5}), "stop"),
            (serde_json::json!({"stop": ["a", 1]}), "stop"),
            (
                serde_json::json!({"max_completion_tokens": "x"}),
                "max_completion_tokens",
            ),
            (
                serde_json::json!({"max_completion_tokens": 5_000_000_000u64}),
                "max_completion_tokens",
            ),
        ] {
            let req = ChatFormat {
                extra: extra.as_object().unwrap().clone(),
                ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
            };
            let (_system, messages) = split_system(&req).unwrap();
            let err = build_request(&req, "claude-sonnet-4-5", None, messages, false).unwrap_err();
            assert!(
                matches!(&err, BridgeError::InvalidRequest(m) if m.starts_with(field)),
                "{extra}: {err:?}"
            );
        }
    }

    #[test]
    fn build_request_strips_tool_choice_from_extra() {
        // Even when the value is unrecognised, tool_choice MUST NOT
        // leak into `extra` — forwarding the OpenAI shape would 400
        // the upstream.
        let req = ChatFormat {
            extra: {
                let mut m = serde_json::Map::new();
                m.insert(
                    "tools".to_string(),
                    serde_json::json!([{
                        "type": "function",
                        "function": {"name": "get_time", "parameters": {"type": "object"}},
                    }]),
                );
                m.insert("tool_choice".to_string(), serde_json::json!("auto"));
                m.insert("custom_field".to_string(), serde_json::json!("kept"));
                m
            },
            ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
        };
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        // tool_choice translated and on the typed field.
        assert_eq!(built.tool_choice, Some(serde_json::json!({"type": "auto"})));
        // tool_choice removed from `extra`; other fields preserved.
        assert!(!built.extra.contains_key("tool_choice"));
        assert_eq!(
            built.extra.get("custom_field"),
            Some(&serde_json::json!("kept"))
        );

        // A choice naming nothing Claude can be offered sets no choice and
        // still must not fall back into `extra`; one that is not an OpenAI
        // `tool_choice` at all is refused.
        for (choice, refused) in [
            (
                serde_json::json!({"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": []}}),
                false,
            ),
            (serde_json::json!("bogus"), true),
            (serde_json::json!({"type": "function"}), true),
            (serde_json::json!(7), true),
        ] {
            let req = ChatFormat {
                extra: {
                    let mut m = req.extra.clone();
                    m.insert("tool_choice".to_string(), choice.clone());
                    m
                },
                ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
            };
            let (_system, messages) = split_system(&req).unwrap();
            match build_request(&req, "c-name", None, messages, false) {
                Ok(built) => {
                    assert!(!refused, "{choice} was accepted");
                    assert!(built.tools.is_some());
                    assert!(built.tool_choice.is_none());
                    assert!(!built.extra.contains_key("tool_choice"));
                }
                Err(err) => {
                    assert!(refused, "{choice}: {err:?}");
                    assert!(err.to_string().starts_with("tool_choice"), "{err}");
                }
            }
        }
    }

    /// A chat request carrying one function tool plus whatever `extra`
    /// entries the case needs.
    fn chat_with_tool(extras: &[(&str, serde_json::Value)]) -> ChatFormat {
        ChatFormat {
            extra: {
                let mut m = serde_json::Map::new();
                m.insert(
                    "tools".to_string(),
                    serde_json::json!([{
                        "type": "function",
                        "function": {"name": "get_time", "parameters": {"type": "object"}},
                    }]),
                );
                for (k, v) in extras {
                    m.insert((*k).to_string(), v.clone());
                }
                m
            },
            ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
        }
    }

    #[test]
    fn build_request_moves_parallel_tool_calls_false_onto_the_tool_choice() {
        // Anthropic has no top-level `parallel_tool_calls` and rejects
        // unknown parameters, so the key must be consumed here and
        // re-expressed as `tool_choice.disable_parallel_tool_use`.
        let req = chat_with_tool(&[("parallel_tool_calls", serde_json::json!(false))]);
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        assert!(!built.extra.contains_key("parallel_tool_calls"));
        assert_eq!(
            built.tool_choice,
            Some(serde_json::json!({"type": "auto", "disable_parallel_tool_use": true}))
        );

        // A caller-supplied choice carries the flag instead of the
        // default one.
        let req = chat_with_tool(&[
            ("parallel_tool_calls", serde_json::json!(false)),
            (
                "tool_choice",
                serde_json::json!({"type": "function", "function": {"name": "get_time"}}),
            ),
        ]);
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        assert_eq!(
            built.tool_choice,
            Some(serde_json::json!({
                "type": "tool",
                "name": "get_time",
                "disable_parallel_tool_use": true,
            }))
        );
    }

    #[test]
    fn build_request_consumes_parallel_tool_calls_without_marking_the_choice() {
        // `true` is Anthropic's own default: the key is still consumed,
        // but nothing is attached.
        let req = chat_with_tool(&[("parallel_tool_calls", serde_json::json!(true))]);
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        assert!(!built.extra.contains_key("parallel_tool_calls"));
        assert!(built.tool_choice.is_none());

        // `none` forbids tool calls outright — there is no parallelism
        // to disable and Anthropic rejects the pair.
        let req = chat_with_tool(&[
            ("parallel_tool_calls", serde_json::json!(false)),
            ("tool_choice", serde_json::json!("none")),
        ]);
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        assert_eq!(built.tool_choice, Some(serde_json::json!({"type": "none"})));
    }

    #[test]
    fn build_request_drops_response_format_instead_of_flattening_it() {
        // Anthropic rejects unknown top-level parameters, and
        // `response_format` has no counterpart there. It reaches this
        // bridge both from a chat caller and from the `/v1/responses`
        // translation of `text.format`.
        let req = ChatFormat {
            extra: {
                let mut m = serde_json::Map::new();
                m.insert(
                    "response_format".to_string(),
                    serde_json::json!({"type": "json_schema", "json_schema": {"name": "a"}}),
                );
                m.insert("custom_field".to_string(), serde_json::json!("kept"));
                m
            },
            ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
        };
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        assert!(!built.extra.contains_key("response_format"));
        assert_eq!(
            built.extra.get("custom_field"),
            Some(&serde_json::json!("kept"))
        );
    }

    #[test]
    fn anthropic_none_choice_yields_no_chat_parallel_tool_calls() {
        // The mirror of the forward direction's `none` guard.
        let mut extra = serde_json::Map::new();
        extra.insert(
            "tools".to_string(),
            serde_json::json!([{"name": "get_time", "input_schema": {"type": "object"}}]),
        );
        extra.insert(
            "tool_choice".to_string(),
            serde_json::json!({"type": "none", "disable_parallel_tool_use": true}),
        );
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
        assert_eq!(extra.get("tool_choice"), Some(&serde_json::json!("none")));
        assert!(!extra.contains_key("parallel_tool_calls"));
    }

    #[test]
    fn build_request_drops_parallel_tool_calls_when_no_tool_survives_translation() {
        let req = ChatFormat {
            extra: {
                let mut m = serde_json::Map::new();
                m.insert("tools".to_string(), serde_json::json!([]));
                m.insert("parallel_tool_calls".to_string(), serde_json::json!(false));
                m
            },
            ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
        };
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        assert!(built.tools.is_none());
        assert!(built.tool_choice.is_none());
        assert!(!built.extra.contains_key("parallel_tool_calls"));
    }

    #[test]
    fn anthropic_disable_parallel_tool_use_becomes_the_chat_boolean() {
        let mut extra = serde_json::Map::new();
        extra.insert(
            "tools".to_string(),
            serde_json::json!([{"name": "get_time", "input_schema": {"type": "object"}}]),
        );
        extra.insert(
            "tool_choice".to_string(),
            serde_json::json!({"type": "any", "disable_parallel_tool_use": true}),
        );
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
        assert_eq!(
            extra.get("tool_choice"),
            Some(&serde_json::json!("required"))
        );
        assert_eq!(
            extra.get("parallel_tool_calls"),
            Some(&serde_json::json!(false))
        );

        // The flag travels under the same condition as `tool_choice`: no
        // surviving tools, no field.
        let mut extra = serde_json::Map::new();
        extra.insert("tools".to_string(), serde_json::json!([]));
        extra.insert(
            "tool_choice".to_string(),
            serde_json::json!({"type": "any", "disable_parallel_tool_use": true}),
        );
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
        assert!(!extra.contains_key("tool_choice"));
        assert!(!extra.contains_key("parallel_tool_calls"));

        // Unset means unset — not `parallel_tool_calls: true`.
        let mut extra = serde_json::Map::new();
        extra.insert(
            "tools".to_string(),
            serde_json::json!([{"name": "get_time", "input_schema": {"type": "object"}}]),
        );
        extra.insert(
            "tool_choice".to_string(),
            serde_json::json!({"type": "auto"}),
        );
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
        assert!(!extra.contains_key("parallel_tool_calls"));
    }

    #[test]
    fn build_request_drops_tool_choice_when_no_tool_survives_translation() {
        // Anthropic rejects `tool_choice` sent without `tools`, so a
        // caller's choice goes nowhere once the tool list translates to
        // nothing — whether it arrived empty or held only entries with
        // no Anthropic equivalent (AISIX-Cloud#1614).
        let cases = [
            (serde_json::json!([]), serde_json::json!("auto")),
            (
                serde_json::json!([{"type": "web_search_preview"}]),
                serde_json::json!({"type": "function", "function": {"name": "get_time"}}),
            ),
        ];
        for (tools, tool_choice) in cases {
            let req = ChatFormat {
                extra: {
                    let mut m = serde_json::Map::new();
                    m.insert("tools".to_string(), tools.clone());
                    m.insert("tool_choice".to_string(), tool_choice.clone());
                    m
                },
                ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
            };
            let (_system, messages) = split_system(&req).unwrap();
            let built = build_request(&req, "c-name", None, messages, false).unwrap();
            assert!(built.tools.is_none(), "tools for {tools}");
            assert!(built.tool_choice.is_none(), "tool_choice for {tools}");
            assert!(!built.extra.contains_key("tools"));
            assert!(!built.extra.contains_key("tool_choice"));
        }
    }

    #[test]
    fn non_streaming_response_concatenates_text_blocks() {
        let body = r#"{
            "id": "msg_01A",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [
                {"type": "text", "text": "hel"},
                {"type": "text", "text": "lo"}
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 2}
        }"#;
        let raw: AnthropicResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert_eq!(out.id, "msg_01A");
        assert_eq!(out.message.content_str(), "hello");
        assert_eq!(out.finish_reason, FinishReason::Stop);
        assert_eq!(out.usage.total_tokens, 5);
    }

    #[test]
    fn cache_creation_and_read_counters_populate_when_present() {
        // Verified shape from
        // https://docs.anthropic.com/en/api/messages (usage object
        // with cache_creation_input_tokens + cache_read_input_tokens).
        let body = r#"{
            "id": "msg_cache_01",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 4,
                "cache_creation_input_tokens": 200,
                "cache_read_input_tokens": 800
            }
        }"#;
        let raw: AnthropicResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert_eq!(out.usage.prompt_tokens, 10);
        assert_eq!(out.usage.completion_tokens, 4);
        assert_eq!(out.usage.cache_creation_tokens, 200);
        assert_eq!(out.usage.cache_read_tokens, 800);
        // #906: cache_creation / cache_read are input classes on top of
        // input_tokens, so the honest total folds them in — not just
        // input + output (which would be 14 and under-count by 1000).
        assert_eq!(out.usage.total_tokens, 10 + 4 + 200 + 800);
        // Anthropic doesn't use OpenAI's cached_prompt / reasoning
        // taxonomy — these stay 0.
        assert_eq!(out.usage.cached_prompt_tokens, 0);
        assert_eq!(out.usage.reasoning_tokens, 0);
    }

    #[test]
    fn stop_reason_mappings_match_spec() {
        assert_eq!(map_stop_reason(Some("end_turn")), FinishReason::Stop);
        assert_eq!(map_stop_reason(Some("max_tokens")), FinishReason::Length);
        assert_eq!(map_stop_reason(Some("tool_use")), FinishReason::ToolCalls);
        assert_eq!(
            map_stop_reason(Some("exotic_reason")),
            FinishReason::Other("exotic_reason".into())
        );
        assert_eq!(map_stop_reason(None), FinishReason::Stop);
    }

    #[test]
    fn content_blocks_other_than_text_are_skipped() {
        // Tool-use blocks on a completion we're treating as plain text
        // should not break parsing; they're simply not surfaced yet.
        let body = r#"{
            "id": "msg_02",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [
                {"type": "tool_use", "id": "tu_1", "name": "search", "input": {}},
                {"type": "text", "text": "done"}
            ]
        }"#;
        let raw: AnthropicResponse = serde_json::from_str(body).unwrap();
        let out = response_into_chat_response(raw);
        assert_eq!(out.message.content_str(), "done");
    }

    #[test]
    fn stream_events_deserialise_into_typed_variants() {
        let start: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"message_start","message":{"id":"msg_1","model":"claude","type":"message","role":"assistant","content":[],"stop_reason":null,"usage":{"input_tokens":1}}}"#,
        )
        .unwrap();
        assert!(matches!(start, AnthropicStreamEvent::MessageStart { .. }));

        let delta: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#,
        )
        .unwrap();
        assert!(matches!(
            delta,
            AnthropicStreamEvent::ContentBlockDelta { .. }
        ));

        let msg_delta: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}"#,
        )
        .unwrap();
        assert!(matches!(
            msg_delta,
            AnthropicStreamEvent::MessageDelta { .. }
        ));

        let ping: AnthropicStreamEvent = serde_json::from_str(r#"{"type":"ping"}"#).unwrap();
        assert!(matches!(ping, AnthropicStreamEvent::Other));
    }

    #[test]
    fn stream_state_tracks_id_and_emits_text_delta() {
        let mut state = StreamState::default();
        let start: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"message_start","message":{"id":"msg_9","model":"claude-sonnet-4-5","type":"message","role":"assistant","content":[],"stop_reason":null,"usage":{"input_tokens":1}}}"#,
        )
        .unwrap();
        state.update(&start);
        assert_eq!(state.id, "msg_9");
        assert!(state.to_chunk(&start).is_none());

        let delta: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#,
        )
        .unwrap();
        let chunk = state.to_chunk(&delta).unwrap();
        assert_eq!(chunk.id, "msg_9");
        assert_eq!(chunk.delta.content.as_deref(), Some("hi"));
    }

    #[test]
    fn served_tier_prefers_a_non_standard_speed_then_service_tier() {
        let tier = |usage: serde_json::Value| {
            let raw: AnthropicResponse = serde_json::from_value(serde_json::json!({
                "id": "m", "model": "claude", "content": [], "usage": usage
            }))
            .unwrap();
            response_into_chat_response(raw).service_tier
        };
        assert_eq!(
            tier(serde_json::json!({"service_tier": "standard", "speed": "fast"})),
            Some(ServiceTier::Native("fast".into()))
        );
        assert_eq!(
            tier(serde_json::json!({"service_tier": "priority", "speed": "standard"})),
            Some(ServiceTier::Native("priority".into()))
        );
        assert_eq!(
            tier(serde_json::json!({"service_tier": "batch"})),
            Some(ServiceTier::Native("batch".into()))
        );
        assert_eq!(tier(serde_json::json!({"input_tokens": 1})), None);
        // A non-string is ignored, not a decode failure.
        assert_eq!(tier(serde_json::json!({"service_tier": 1})), None);
    }

    #[test]
    fn stream_state_stamps_the_last_reported_tier_on_every_chunk() {
        let mut state = StreamState::default();
        let start: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"message_start","message":{"id":"m","model":"claude","usage":{"input_tokens":1,"service_tier":"standard","speed":"fast"}}}"#,
        )
        .unwrap();
        state.update(&start);
        let delta: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#,
        )
        .unwrap();
        state.update(&delta);
        assert_eq!(
            state.to_chunk(&delta).unwrap().service_tier,
            Some(ServiceTier::Native("fast".into()))
        );
        // A later usage that reports nothing keeps the earlier value; one
        // that reports a tier replaces it.
        let end: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}"#,
        )
        .unwrap();
        state.update(&end);
        assert_eq!(
            state.to_chunk(&end).unwrap().service_tier,
            Some(ServiceTier::Native("fast".into()))
        );
        let end: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3,"service_tier":"priority"}}"#,
        )
        .unwrap();
        state.update(&end);
        assert_eq!(
            state.to_chunk(&end).unwrap().service_tier,
            Some(ServiceTier::Native("priority".into()))
        );
    }

    #[test]
    fn stream_state_emits_finish_on_message_delta() {
        let state = StreamState {
            id: "msg".into(),
            model: "claude".into(),
            ..Default::default()
        };
        let end: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}"#,
        )
        .unwrap();
        let chunk = state.to_chunk(&end).unwrap();
        assert_eq!(chunk.finish_reason, Some(FinishReason::Stop));
        assert_eq!(chunk.usage.unwrap().completion_tokens, 3);
    }

    /// A terminal delta reporting only `input_tokens: 0` carries that count:
    /// it was reported, so it is not estimated; the completion it left out
    /// stays unreported.
    #[test]
    fn stream_state_carries_an_input_only_delta_usage() {
        let mut state = StreamState::default();
        let end: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":0}}"#,
        )
        .unwrap();
        let usage = state.next_chunk(&end).unwrap().usage.unwrap();
        assert_eq!(usage.reported_prompt_tokens(), Some(0));
        assert_eq!(usage.reported_completion_tokens(), None);
    }

    #[test]
    fn stream_state_carries_message_start_input_tokens_into_final_usage() {
        // message_start input_tokens must survive into the usage emitted on
        // the terminal message_delta — otherwise prompt tokens are dropped
        // for the whole stream (TPM/budget/telemetry undercount). See #450.
        let mut state = StreamState::default();
        let start: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"message_start","message":{"id":"m","model":"claude","type":"message","role":"assistant","content":[],"stop_reason":null,"usage":{"input_tokens":37,"output_tokens":1}}}"#,
        )
        .unwrap();
        state.update(&start);
        assert_eq!(state.input_tokens, 37);

        let end: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":52}}"#,
        )
        .unwrap();
        let usage = state.to_chunk(&end).unwrap().usage.unwrap();
        assert_eq!(usage.prompt_tokens, 37);
        assert_eq!(usage.completion_tokens, 52);
        assert_eq!(usage.total_tokens, 89);
    }

    #[test]
    fn stream_state_carries_message_start_cache_tokens_into_final_usage() {
        // #906: Anthropic sends cache_creation / cache_read only on
        // message_start. The cross-protocol bridge must carry them onto
        // the terminal usage (and fold them into the total), else an
        // OpenAI-shape client streaming against an Anthropic upstream
        // loses cache tokens entirely — not just from the total.
        let mut state = StreamState::default();
        let start: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"message_start","message":{"id":"m","model":"claude","type":"message","role":"assistant","content":[],"stop_reason":null,"usage":{"input_tokens":10,"output_tokens":1,"cache_creation_input_tokens":200,"cache_read_input_tokens":800}}}"#,
        )
        .unwrap();
        state.update(&start);
        assert_eq!(state.cache_creation_tokens, 200);
        assert_eq!(state.cache_read_tokens, 800);

        let end: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}"#,
        )
        .unwrap();
        let usage = state.to_chunk(&end).unwrap().usage.unwrap();
        assert_eq!(usage.prompt_tokens, 10);
        assert_eq!(usage.completion_tokens, 4);
        assert_eq!(usage.cache_creation_tokens, 200);
        assert_eq!(usage.cache_read_tokens, 800);
        assert_eq!(usage.total_tokens, 10 + 4 + 200 + 800);
        // Option A: cache is neither folded into prompt_tokens nor
        // mapped onto cached_prompt_tokens — the latter would
        // double-count cost in cp-api's pricing formula, which bills
        // cache_read as its own term.
        assert_eq!(usage.cached_prompt_tokens, 0);
    }

    // ─── parse_inbound_request ────────────────────────────────────

    #[test]
    fn parse_inbound_minimal_user_only() {
        let body = serde_json::json!({
            "model": "claude-sonnet-4-5",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
        });
        let chat = parse_inbound_request(&body).unwrap();
        assert_eq!(chat.model, "claude-sonnet-4-5");
        assert_eq!(chat.messages.len(), 1);
        assert_eq!(chat.messages[0].role, Role::User);
        assert_eq!(chat.messages[0].content_str(), "hi");
        assert_eq!(chat.max_tokens, Some(100));
    }

    #[test]
    fn parse_inbound_system_string_folds_to_leading_message() {
        let body = serde_json::json!({
            "model": "claude",
            "system": "you are helpful",
            "messages": [{"role": "user", "content": "hi"}],
        });
        let chat = parse_inbound_request(&body).unwrap();
        assert_eq!(chat.messages.len(), 2);
        assert_eq!(chat.messages[0].role, Role::System);
        assert_eq!(chat.messages[0].content_str(), "you are helpful");
        assert_eq!(chat.messages[1].role, Role::User);
    }

    #[test]
    fn parse_inbound_system_block_array_preserves_blocks() {
        let body = serde_json::json!({
            "model": "claude",
            "system": [
                {"type": "text", "text": "line1"},
                {"type": "text", "text": "line2"},
            ],
            "messages": [{"role": "user", "content": "hi"}],
        });
        let chat = parse_inbound_request_with(&body, CacheMarkers::Keep).unwrap();
        assert_eq!(chat.messages[0].role, Role::System);
        assert_eq!(
            chat.messages[0].content_blocks.as_ref().unwrap(),
            body["system"].as_array().unwrap()
        );
        let dropped = parse_inbound_request_with(&body, CacheMarkers::Drop).unwrap();
        assert!(dropped.messages[0].content_blocks.is_none());
        assert_eq!(dropped.messages[0].content_str(), "line1\nline2");
    }

    #[test]
    fn parse_inbound_content_block_array_concatenates_text_only() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image", "source": {"type": "base64", "data": "xx"}},
                    {"type": "text", "text": "world"},
                ],
            }],
        });
        let chat = parse_inbound_request(&body).unwrap();
        // The text blocks still make up `content` (guardrail scans read it)…
        assert_eq!(chat.messages[0].content_str(), "hello\nworld");
        // …and since #722 the image block is preserved as an OpenAI
        // `image_url` part instead of being silently dropped.
        let blocks = chat.messages[0].content_blocks.as_ref().unwrap();
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[1]["type"], "image_url");
    }

    #[test]
    fn parse_inbound_unknown_top_level_keys_flow_to_extra() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"user_id": "abc"},
            "tools": [{"name": "get_weather"}],
        });
        let chat = parse_inbound_request(&body).unwrap();
        assert!(chat.extra.contains_key("metadata"));
        assert!(chat.extra.contains_key("tools"));
        assert!(!chat.extra.contains_key("model"));
        assert!(!chat.extra.contains_key("messages"));
    }

    #[test]
    fn parse_inbound_accepts_system_role_in_messages() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "respond in French"},
                {"role": "user", "content": "hello again"},
            ],
        });
        let chat = parse_inbound_request(&body).unwrap();
        assert_eq!(chat.messages.len(), 3);
        assert_eq!(chat.messages[0].role, Role::User);
        assert_eq!(chat.messages[1].role, Role::System);
        assert_eq!(chat.messages[1].content_str(), "respond in French");
        assert_eq!(chat.messages[2].role, Role::User);
    }

    #[test]
    fn parse_inbound_rejects_unknown_role() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [{"role": "tool", "content": "x"}],
        });
        let err = parse_inbound_request(&body).unwrap_err();
        assert!(matches!(err, AnthropicInboundError::UnsupportedRole { .. }));
    }

    #[test]
    fn parse_inbound_rejects_missing_model() {
        let body = serde_json::json!({"messages": []});
        assert!(matches!(
            parse_inbound_request(&body).unwrap_err(),
            AnthropicInboundError::MissingModel,
        ));
    }

    // ─── translate_extras_to_openai_shape (AISIX-Cloud#953) ───────

    #[test]
    fn extras_shape_drops_anthropic_only_fields() {
        let mut extra = serde_json::json!({
            "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
            "top_k": 40,
            "mcp_servers": [{"type": "url", "url": "https://example.com/mcp"}],
            "container": "container_abc",
            "service_tier": "standard_only",
            "betas": ["context-management-2025-06-27"],
            "anthropic_version": "2023-06-01",
        })
        .as_object()
        .unwrap()
        .clone();
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
        assert!(extra.is_empty(), "expected all dropped, got: {extra:?}");
    }

    #[test]
    fn extras_shape_translates_mappable_fields() {
        let mut extra = serde_json::json!({
            "stop_sequences": ["\n\nHuman:"],
            "metadata": {"user_id": "user-123"},
            "tools": [{"name": "get_time", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "any"},
        })
        .as_object()
        .unwrap()
        .clone();
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);

        assert_eq!(extra.get("stop"), Some(&serde_json::json!(["\n\nHuman:"])));
        assert!(!extra.contains_key("stop_sequences"));
        assert_eq!(extra.get("user"), Some(&serde_json::json!("user-123")));
        assert!(!extra.contains_key("metadata"));
        assert_eq!(
            extra.get("tools").unwrap()[0]["function"]["name"],
            serde_json::json!("get_time")
        );
        assert_eq!(
            extra.get("tool_choice"),
            Some(&serde_json::json!("required"))
        );
    }

    #[test]
    fn extras_shape_drops_tool_choice_when_no_tool_survives_translation() {
        // An OpenAI-compatible upstream rejects `tool_choice` without
        // `tools`, so the choice goes nowhere once the list translates
        // to nothing — an absent list, an empty one, or one holding
        // only unmappable entries (AISIX-Cloud#1614).
        let cases = [
            serde_json::json!({"tool_choice": {"type": "auto"}}),
            serde_json::json!({"tools": [], "tool_choice": {"type": "auto"}}),
            serde_json::json!({
                "tools": [{"description": "no name"}],
                "tool_choice": {"type": "tool", "name": "get_time"},
            }),
        ];
        for case in cases {
            let mut extra = case.as_object().unwrap().clone();
            translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
            assert!(!extra.contains_key("tools"), "tools for {case}");
            assert!(!extra.contains_key("tool_choice"), "tool_choice for {case}");
        }
    }

    #[test]
    fn extras_shape_metadata_without_user_id_is_dropped() {
        let mut extra = serde_json::json!({"metadata": {"foo": "bar"}})
            .as_object()
            .unwrap()
            .clone();
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
        assert!(extra.is_empty());
    }

    #[test]
    fn extras_shape_thinking_buckets_to_reasoning_effort() {
        for (thinking, expected) in [
            (
                serde_json::json!({"type": "enabled", "budget_tokens": 8000}),
                Some("high"),
            ),
            (
                serde_json::json!({"type": "enabled", "budget_tokens": 2048}),
                Some("medium"),
            ),
            (
                serde_json::json!({"type": "enabled", "budget_tokens": 1024}),
                Some("low"),
            ),
            (
                serde_json::json!({"type": "enabled", "budget_tokens": 100}),
                Some("minimal"),
            ),
            // `adaptive` carries no budget: it resolves to the tier
            // Anthropic itself applies when effort is omitted.
            (serde_json::json!({"type": "adaptive"}), Some("high")),
            // An explicit opt-out survives as OpenAI's own `none`
            // rather than being dropped into "upstream decides".
            (serde_json::json!({"type": "disabled"}), Some("none")),
        ] {
            let mut extra = serde_json::Map::new();
            extra.insert("thinking".to_string(), thinking.clone());
            translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
            assert_eq!(
                extra.get("reasoning_effort").and_then(|v| v.as_str()),
                expected,
                "thinking = {thinking}"
            );
            assert!(!extra.contains_key("thinking"));
        }
    }

    // ─── output_config.effort / format (AISIX-Cloud#1474) ─────────

    #[test]
    fn extras_shape_effort_outranks_thinking() {
        // The pairing Opus 4.6+ clients actually send: adaptive thinking
        // for the mode, output_config.effort for the depth. Resolving
        // `thinking` alone pinned every such request to one tier.
        for (thinking, expected) in [
            (serde_json::json!({"type": "adaptive"}), "max"),
            // Even against the legacy budget shape the newer field wins;
            // a client sending both means the budget as boilerplate.
            (
                serde_json::json!({"type": "enabled", "budget_tokens": 8000}),
                "max",
            ),
        ] {
            let mut extra = serde_json::json!({
                "thinking": thinking,
                "output_config": {"effort": "max"},
            })
            .as_object()
            .unwrap()
            .clone();
            translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
            assert_eq!(
                extra.get("reasoning_effort").and_then(|v| v.as_str()),
                Some(expected),
                "thinking = {thinking}"
            );
            assert!(!extra.contains_key("output_config"));
            assert!(!extra.contains_key("thinking"));
        }
    }

    #[test]
    fn extras_shape_effort_without_thinking_still_maps() {
        // Thinking is on by default from Opus 5, so omitting `thinking`
        // and sending only the tier is the current idiomatic request.
        let mut extra = serde_json::json!({"output_config": {"effort": "xhigh"}})
            .as_object()
            .unwrap()
            .clone();
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
        assert_eq!(
            extra.get("reasoning_effort"),
            Some(&serde_json::json!("xhigh"))
        );
    }

    #[test]
    fn extras_shape_forwards_effort_tiers_verbatim() {
        // No tier is remapped down to one an arbitrary upstream is more
        // likely to accept: an upstream rejection is visible, a silent
        // downgrade is not.
        for tier in ["low", "medium", "high", "xhigh", "max"] {
            let mut extra = serde_json::json!({"output_config": {"effort": tier}})
                .as_object()
                .unwrap()
                .clone();
            translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
            assert_eq!(
                extra.get("reasoning_effort").and_then(|v| v.as_str()),
                Some(tier)
            );
        }
    }

    #[test]
    fn extras_shape_disabled_thinking_outranks_effort() {
        // "Do not reason" is a stronger instruction than a depth tier.
        let mut extra = serde_json::json!({
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "max"},
        })
        .as_object()
        .unwrap()
        .clone();
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
        assert_eq!(
            extra.get("reasoning_effort"),
            Some(&serde_json::json!("none"))
        );
    }

    #[test]
    fn extras_shape_removed_effort_is_not_rebuilt_from_thinking() {
        // An effort-mapping entry took the effort off the request. The
        // `thinking` block beside it is not a second statement of the
        // same setting, so deriving an effort from it would hand the
        // upstream exactly what the operator removed.
        for thinking in [
            serde_json::json!({"type": "adaptive"}),
            serde_json::json!({"type": "enabled", "budget_tokens": 8192}),
        ] {
            let mut extra = serde_json::json!({"thinking": thinking})
                .as_object()
                .unwrap()
                .clone();
            translate_extras_to_openai_shape(&mut extra, MappedEffort::Removed);
            assert!(
                !extra.contains_key("reasoning_effort"),
                "thinking = {thinking}, got: {extra:?}"
            );
        }
    }

    #[test]
    fn extras_shape_disabled_thinking_outranks_a_removed_effort() {
        // Turning reasoning off is the client's own instruction, and the
        // operator's level mapping does not overrule it — the request
        // still reaches the upstream asking for no reasoning rather than
        // for the provider default.
        let mut extra = serde_json::json!({"thinking": {"type": "disabled"}})
            .as_object()
            .unwrap()
            .clone();
        translate_extras_to_openai_shape(&mut extra, MappedEffort::Removed);
        assert_eq!(
            extra.get("reasoning_effort"),
            Some(&serde_json::json!("none"))
        );
    }

    #[test]
    fn extras_shape_non_string_effort_falls_back_to_thinking() {
        let mut extra = serde_json::json!({
            "thinking": {"type": "enabled", "budget_tokens": 8000},
            "output_config": {"effort": 3},
        })
        .as_object()
        .unwrap()
        .clone();
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
        assert_eq!(
            extra.get("reasoning_effort"),
            Some(&serde_json::json!("high"))
        );
    }

    #[test]
    fn extras_shape_output_config_without_effort_or_format_is_dropped() {
        // `output_config` is consumed whatever it holds — the OpenAI
        // wire has no equivalent for its other sub-keys and the whole
        // object 400s if forwarded.
        let mut extra = serde_json::json!({
            "output_config": {"task_budget": {"type": "tokens", "total": 64000}},
        })
        .as_object()
        .unwrap()
        .clone();
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
        assert!(extra.is_empty(), "expected all dropped, got: {extra:?}");
    }

    #[test]
    fn extras_shape_output_config_format_becomes_response_format() {
        let mut extra = serde_json::json!({
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {"high": {"type": "number"}},
                                },
                            },
                        },
                    },
                }
            }
        })
        .as_object()
        .unwrap()
        .clone();
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);

        let rf = extra.get("response_format").expect("response_format set");
        assert_eq!(rf["type"], serde_json::json!("json_schema"));
        assert_eq!(rf["json_schema"]["strict"], serde_json::json!(true));
        // The schema is carried verbatim. Strict mode's closing is
        // applied by the OpenAI request builder, the edge where
        // `strict: true` actually goes on the wire — this normalised
        // request also reaches the Anthropic, Bedrock and Gemini edges,
        // where the caller's `required` is theirs to keep.
        assert_eq!(
            rf["json_schema"]["schema"],
            serde_json::json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"high": {"type": "number"}},
                        },
                    },
                },
            })
        );
        assert!(!extra.contains_key("output_config"));
    }

    #[test]
    fn extras_shape_legacy_output_format_outranks_output_config_format() {
        let mut extra = serde_json::json!({
            "output_format": {
                "type": "json_schema",
                "schema": {"type": "object", "properties": {"legacy": {"type": "string"}}},
            },
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {"type": "object", "properties": {"newer": {"type": "string"}}},
                }
            },
        })
        .as_object()
        .unwrap()
        .clone();
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
        assert_eq!(
            extra["response_format"]["json_schema"]["schema"]["properties"],
            serde_json::json!({"legacy": {"type": "string"}})
        );
        assert!(!extra.contains_key("output_format"));
    }

    #[test]
    fn extras_shape_unrecognised_output_format_is_dropped() {
        // Neither shape reaches the upstream as an unknown parameter.
        for output_format in [
            serde_json::json!({"type": "json_object"}),
            serde_json::json!({"type": "json_schema"}),
            serde_json::json!("json"),
        ] {
            let mut extra = serde_json::Map::new();
            extra.insert("output_format".to_string(), output_format.clone());
            translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
            assert!(extra.is_empty(), "output_format = {output_format}");
        }
    }

    // ─── reasoning_effort → Anthropic (AISIX-Cloud#1474) ──────────

    #[test]
    fn every_claude_model_gets_the_effort_as_output_config() {
        for model in [
            "claude-haiku-4-5-20251001",
            "claude-sonnet-4-5@20250929",
            "claude-3-7-sonnet-20250219",
            "claude-opus-4-7",
            "team-claude-alias",
        ] {
            let req = ChatFormat {
                extra: serde_json::Map::from_iter([("reasoning_effort".into(), "high".into())]),
                ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
            };
            let (_system, messages) = split_system(&req).unwrap();
            let built = build_request(&req, model, None, messages, false).unwrap();
            assert_eq!(
                built.extra.get("output_config"),
                Some(&serde_json::json!({"effort": "high"})),
                "{model}"
            );
            assert!(!built.extra.contains_key("thinking"), "{model}");
            assert_eq!(built.max_tokens, DEFAULT_MAX_TOKENS, "{model}");
        }
    }

    #[test]
    fn build_request_maps_reasoning_effort_to_output_config() {
        for (effort, tier) in [
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "max"),
        ] {
            let req = ChatFormat {
                extra: {
                    let mut m = serde_json::Map::new();
                    m.insert("reasoning_effort".to_string(), effort.into());
                    m
                },
                ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
            };
            let (_system, messages) = split_system(&req).unwrap();
            let built = build_request(&req, "c-name", None, messages, false).unwrap();
            assert_eq!(
                built.extra.get("output_config"),
                Some(&serde_json::json!({"effort": tier})),
                "reasoning_effort = {effort}"
            );
            // Never forwarded verbatim: `/v1/messages` 400s on it.
            assert!(!built.extra.contains_key("reasoning_effort"));
            // No thinking mode is invented on the caller's behalf.
            assert!(!built.extra.contains_key("thinking"));
        }
    }

    #[test]
    fn build_request_maps_reasoning_effort_none_to_disabled_thinking() {
        // Anthropic has no `none` tier; the equivalent is not thinking.
        let req = ChatFormat {
            extra: {
                let mut m = serde_json::Map::new();
                m.insert("reasoning_effort".to_string(), "none".into());
                m
            },
            ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
        };
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        assert_eq!(
            built.extra.get("thinking"),
            Some(&serde_json::json!({"type": "disabled"}))
        );
        assert!(!built.extra.contains_key("output_config"));
        assert!(!built.extra.contains_key("reasoning_effort"));
    }

    #[test]
    fn build_request_reasoning_effort_yields_to_caller_supplied_native_fields() {
        let req = ChatFormat {
            extra: {
                let mut m = serde_json::Map::new();
                m.insert("reasoning_effort".to_string(), "low".into());
                m.insert(
                    "output_config".to_string(),
                    serde_json::json!({"effort": "max"}),
                );
                m
            },
            ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
        };
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        assert_eq!(
            built.extra.get("output_config"),
            Some(&serde_json::json!({"effort": "max"}))
        );
        assert!(!built.extra.contains_key("reasoning_effort"));
    }

    #[test]
    fn build_request_merges_the_tier_into_a_carrier_output_config() {
        // `output_config` also carries `format` and `task_budget`. A
        // request that sent one of those has said nothing about effort,
        // so treating the object's presence as a native override drops
        // the caller's tier — the same silent loss this change fixes on
        // the other side.
        let req = ChatFormat {
            extra: {
                let mut m = serde_json::Map::new();
                m.insert("reasoning_effort".to_string(), "high".into());
                m.insert(
                    "output_config".to_string(),
                    serde_json::json!({"task_budget": {"type": "tokens", "total": 64000}}),
                );
                m
            },
            ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
        };
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        assert_eq!(
            built.extra.get("output_config"),
            Some(&serde_json::json!({
                "task_budget": {"type": "tokens", "total": 64000},
                "effort": "high",
            }))
        );
        assert!(!built.extra.contains_key("reasoning_effort"));
    }

    #[test]
    fn build_request_leaves_a_non_object_output_config_alone() {
        let req = ChatFormat {
            extra: {
                let mut m = serde_json::Map::new();
                m.insert("reasoning_effort".to_string(), "high".into());
                m.insert("output_config".to_string(), serde_json::json!("nonsense"));
                m
            },
            ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
        };
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        assert_eq!(
            built.extra.get("output_config"),
            Some(&serde_json::json!("nonsense"))
        );
        assert!(!built.extra.contains_key("reasoning_effort"));
    }

    #[test]
    fn build_request_none_yields_to_a_native_effort_tier() {
        // `reasoning_effort: none` beside a caller-set tier is a
        // contradiction the caller wrote. The native field wins, so no
        // `thinking: disabled` is injected next to it — Anthropic
        // rejects `disabled` above `high` anyway.
        let req = ChatFormat {
            extra: {
                let mut m = serde_json::Map::new();
                m.insert("reasoning_effort".to_string(), "none".into());
                m.insert(
                    "output_config".to_string(),
                    serde_json::json!({"effort": "max"}),
                );
                m
            },
            ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
        };
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        assert_eq!(
            built.extra.get("output_config"),
            Some(&serde_json::json!({"effort": "max"}))
        );
        assert!(!built.extra.contains_key("thinking"));
        assert!(!built.extra.contains_key("reasoning_effort"));
    }

    #[test]
    fn build_request_tier_joins_a_caller_supplied_thinking_mode() {
        // `thinking` is the mode and `output_config.effort` the depth:
        // Anthropic treats them as complementary, so a caller who set a
        // mode natively still gets the tier they asked for.
        let req = ChatFormat {
            extra: {
                let mut m = serde_json::Map::new();
                m.insert("reasoning_effort".to_string(), "high".into());
                m.insert(
                    "thinking".to_string(),
                    serde_json::json!({"type": "adaptive", "display": "summarized"}),
                );
                m
            },
            ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
        };
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        assert_eq!(
            built.extra.get("thinking"),
            Some(&serde_json::json!({"type": "adaptive", "display": "summarized"}))
        );
        assert_eq!(
            built.extra.get("output_config"),
            Some(&serde_json::json!({"effort": "high"}))
        );
    }

    #[test]
    fn build_request_native_disabled_thinking_suppresses_the_tier() {
        // Anthropic accepts `disabled` only at `high` or below, so
        // attaching a tier here would make the gateway construct a
        // request the upstream rejects — over a field the caller never
        // sent. Mirrors `disabled` outranking a tier inbound.
        for effort in ["max", "high"] {
            let req = ChatFormat {
                extra: {
                    let mut m = serde_json::Map::new();
                    m.insert("reasoning_effort".to_string(), effort.into());
                    m.insert(
                        "thinking".to_string(),
                        serde_json::json!({"type": "disabled"}),
                    );
                    m
                },
                ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
            };
            let (_system, messages) = split_system(&req).unwrap();
            let built = build_request(&req, "c-name", None, messages, false).unwrap();
            assert_eq!(
                built.extra.get("thinking"),
                Some(&serde_json::json!({"type": "disabled"})),
                "reasoning_effort = {effort}"
            );
            assert!(
                !built.extra.contains_key("output_config"),
                "tier attached to disabled thinking for reasoning_effort = {effort}"
            );
            assert!(!built.extra.contains_key("reasoning_effort"));
        }
    }

    #[test]
    fn build_request_drops_unrecognised_reasoning_effort() {
        let req = ChatFormat {
            extra: serde_json::json!({"reasoning_effort": 5})
                .as_object()
                .unwrap()
                .clone(),
            ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
        };
        let (_system, messages) = split_system(&req).unwrap();
        let err = build_request(&req, "c-name", None, messages, false).unwrap_err();
        assert_eq!(err.to_string(), "reasoning_effort must be a string");
        let value = serde_json::json!("turbo");
        let req = ChatFormat {
            extra: {
                let mut m = serde_json::Map::new();
                m.insert("reasoning_effort".to_string(), value.clone());
                m
            },
            ..ChatFormat::new("c", vec![ChatMessage::user("hi")])
        };
        let (_system, messages) = split_system(&req).unwrap();
        let built = build_request(&req, "c-name", None, messages, false).unwrap();
        assert!(
            !built.extra.contains_key("reasoning_effort"),
            "reasoning_effort = {value} leaked upstream"
        );
        assert!(!built.extra.contains_key("output_config"));
        assert!(!built.extra.contains_key("thinking"));
    }

    // ─── chat_response_into_anthropic_json ────────────────────────

    #[test]
    fn render_anthropic_response_basic_shape() {
        let resp = ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "cmpl-1".into(),
            model: "gpt-4o".into(), // upstream — should NOT leak into output
            message: ChatMessage::assistant("hello"),
            finish_reason: FinishReason::Stop,
            usage: UsageStats::new(7, 3),
            service_tier: None,
        };
        let json = chat_response_into_anthropic_json(&resp, "my-claude-alias").unwrap();
        assert_eq!(json["id"], "cmpl-1");
        assert_eq!(json["type"], "message");
        assert_eq!(json["role"], "assistant");
        assert_eq!(json["model"], "my-claude-alias");
        assert_eq!(json["content"][0]["type"], "text");
        assert_eq!(json["content"][0]["text"], "hello");
        assert_eq!(json["stop_reason"], "end_turn");
        assert!(json["stop_sequence"].is_null());
        assert_eq!(json["usage"]["input_tokens"], 7);
        assert_eq!(json["usage"]["output_tokens"], 3);
    }

    #[test]
    fn render_anthropic_response_finish_reason_mappings() {
        let mk = |fr: FinishReason| {
            let resp = ChatResponse {
                provider_fields: Default::default(),
                logprobs: None,
                more_choices: Vec::new(),
                id: "x".into(),
                model: "u".into(),
                message: ChatMessage::assistant(""),
                finish_reason: fr,
                usage: UsageStats::new(0, 0),
                service_tier: None,
            };
            chat_response_into_anthropic_json(&resp, "m").unwrap()["stop_reason"]
                .as_str()
                .unwrap()
                .to_string()
        };
        assert_eq!(mk(FinishReason::Stop), "end_turn");
        assert_eq!(mk(FinishReason::Length), "max_tokens");
        assert_eq!(mk(FinishReason::ContentFilter), "refusal");
        assert_eq!(mk(FinishReason::ToolCalls), "tool_use");
        assert_eq!(mk(FinishReason::Other("vendor".into())), "end_turn");
    }

    #[test]
    fn render_anthropic_response_maps_openai_cache_hit_to_cache_read() {
        // AISIX-Cloud#1405: an OpenAI-compatible upstream reports its
        // prompt-cache hit as `prompt_tokens_details.cached_tokens`, a
        // subset of `prompt_tokens`. Anthropic's `input_tokens` means
        // NON-cached input, so the hit moves out into
        // `cache_read_input_tokens` — pre-fix it vanished entirely and
        // an Anthropic client billed the whole prompt at full rate.
        let resp = ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "chatcmpl-cache-test".into(),
            model: "MiniMax-M3".into(),
            message: ChatMessage::assistant("ok"),
            finish_reason: FinishReason::Stop,
            usage: UsageStats {
                prompt_tokens: 68_274,
                completion_tokens: 497,
                total_tokens: 68_771,
                cached_prompt_tokens: 60_000,
                ..UsageStats::default()
            },
            service_tier: None,
        };
        let usage =
            &chat_response_into_anthropic_json(&resp, "tencent-minimax-m3").unwrap()["usage"];
        assert_eq!(usage["input_tokens"], 8_274);
        assert_eq!(usage["cache_read_input_tokens"], 60_000);
        assert_eq!(usage["output_tokens"], 497);
        // Not reported by an OpenAI upstream — never fabricated as 0.
        assert!(usage.get("cache_creation_input_tokens").is_none());
        // The Anthropic identity holds: input + cache = the prompt the
        // model processed, so the client's own total stays P + O.
        assert_eq!(
            usage["input_tokens"].as_u64().unwrap()
                + usage["cache_read_input_tokens"].as_u64().unwrap()
                + usage["output_tokens"].as_u64().unwrap(),
            68_771
        );
    }

    #[test]
    fn render_anthropic_response_keeps_anthropic_shape_counters_additive() {
        // The other representation: an Anthropic-shape bridged upstream
        // (bedrock/vertex Claude without the anthropic adapter) already
        // reports `prompt_tokens` EXCLUDING cache, so the counters ride
        // on top and nothing is subtracted.
        let resp = ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "x".into(),
            model: "u".into(),
            message: ChatMessage::assistant("ok"),
            finish_reason: FinishReason::Stop,
            usage: UsageStats::with_cache(10, 4, 200, 800),
            service_tier: None,
        };
        let usage = &chat_response_into_anthropic_json(&resp, "m").unwrap()["usage"];
        assert_eq!(usage["input_tokens"], 10);
        assert_eq!(usage["cache_creation_input_tokens"], 200);
        assert_eq!(usage["cache_read_input_tokens"], 800);
    }

    #[test]
    fn render_anthropic_response_omits_cache_fields_when_upstream_reports_none() {
        let resp = ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "x".into(),
            model: "u".into(),
            message: ChatMessage::assistant("ok"),
            finish_reason: FinishReason::Stop,
            usage: UsageStats::new(7, 3),
            service_tier: None,
        };
        let usage = &chat_response_into_anthropic_json(&resp, "m").unwrap()["usage"];
        assert_eq!(usage["input_tokens"], 7);
        assert!(usage.get("cache_read_input_tokens").is_none());
        assert!(usage.get("cache_creation_input_tokens").is_none());
    }

    #[test]
    fn render_anthropic_response_fully_cached_prompt_reports_zero_input() {
        let resp = ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "x".into(),
            model: "u".into(),
            message: ChatMessage::assistant("ok"),
            finish_reason: FinishReason::Stop,
            usage: UsageStats {
                prompt_tokens: 900,
                completion_tokens: 5,
                total_tokens: 905,
                cached_prompt_tokens: 900,
                ..UsageStats::default()
            },
            service_tier: None,
        };
        let usage = &chat_response_into_anthropic_json(&resp, "m").unwrap()["usage"];
        assert_eq!(usage["input_tokens"], 0);
        assert_eq!(usage["cache_read_input_tokens"], 900);
    }

    // ─── AnthropicSseEncoder ──────────────────────────────────────

    #[test]
    fn render_anthropic_response_translates_openai_tool_calls_to_tool_use() {
        let mut msg = ChatMessage::assistant("");
        msg.extra.insert(
            "tool_calls".to_string(),
            serde_json::json!([{
                "id": "call_abc",
                "type": "function",
                "function": {
                    "name": "get_time",
                    "arguments": "{\"timezone\":\"UTC\"}"
                }
            }]),
        );
        let resp = ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "cmpl-tc".into(),
            model: "gpt-4o".into(),
            message: msg,
            finish_reason: FinishReason::ToolCalls,
            usage: UsageStats::new(10, 5),
            service_tier: None,
        };
        let json = chat_response_into_anthropic_json(&resp, "my-model").unwrap();
        assert_eq!(json["stop_reason"], "tool_use");
        let content = json["content"].as_array().unwrap();
        let tool_block = content.iter().find(|b| b["type"] == "tool_use");
        assert!(tool_block.is_some(), "tool_use block must be present");
        let tb = tool_block.unwrap();
        assert_eq!(tb["id"], "call_abc");
        assert_eq!(tb["name"], "get_time");
        assert_eq!(tb["input"]["timezone"], "UTC");
    }

    fn delta_chunk(text: &str) -> ChatChunk {
        ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "cmpl-1".into(),
            model: "u".into(),
            delta: ChatDelta {
                reasoning_blocks: Vec::new(),
                extra: Default::default(),
                role: None,
                content: Some(text.into()),
                tool_calls: None,
                reasoning_content: None,
                audio: None,
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        }
    }

    /// The events of the stop chunk and of the end of the stream after it.
    fn finish(enc: &mut AnthropicSseEncoder, stop: &ChatChunk) -> Vec<AnthropicSseEvent> {
        let mut events = enc.next_events(stop);
        assert!(!enc.is_finished());
        events.extend(enc.force_finish());
        events
    }

    fn finish_chunk(out_tokens: u32) -> ChatChunk {
        ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "cmpl-1".into(),
            model: "u".into(),
            delta: ChatDelta::default(),
            finish_reason: Some(FinishReason::Stop),
            usage: Some(UsageStats::new(0, out_tokens)),
            service_tier: None,
            accounting_usage: None,
        }
    }

    #[test]
    fn sse_encoder_first_content_chunk_emits_message_start_then_block_start_then_delta() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "claude-alias", 5);
        let events = enc.next_events(&delta_chunk("hello"));
        let kinds: Vec<_> = events.iter().map(|e| e.event).collect();
        assert_eq!(
            kinds,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta"
            ]
        );
        assert_eq!(
            events[0].data()["message"]["usage"]["input_tokens"],
            5,
            "initial input_tokens echoed in message_start"
        );
        assert_eq!(events[0].data()["message"]["model"], "claude-alias");
        assert_eq!(events[2].data()["delta"]["text"], "hello");
    }

    #[test]
    fn sse_encoder_subsequent_chunks_only_emit_deltas() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "alias", 0);
        let _ = enc.next_events(&delta_chunk("hel"));
        let events = enc.next_events(&delta_chunk("lo"));
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event, "content_block_delta");
        assert_eq!(events[0].data()["delta"]["text"], "lo");
    }

    #[test]
    fn sse_encoder_finish_chunk_after_content_emits_stop_trio() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "alias", 0);
        let _ = enc.next_events(&delta_chunk("hi"));
        let events = finish(&mut enc, &finish_chunk(2));
        let kinds: Vec<_> = events.iter().map(|e| e.event).collect();
        assert_eq!(
            kinds,
            vec!["content_block_stop", "message_delta", "message_stop"]
        );
        assert_eq!(events[1].data()["delta"]["stop_reason"], "end_turn");
        assert_eq!(events[1].data()["usage"]["output_tokens"], 2);
        assert!(enc.is_finished());
        // Subsequent chunks are silent.
        assert!(enc.next_events(&delta_chunk("ignored")).is_empty());
    }

    /// #790: OpenAI's `stream_options.include_usage` frame arrives
    /// AFTER the stop chunk. The closing pair must wait for it so the
    /// client sees real token counts instead of `output_tokens: 0`.
    #[test]
    fn sse_encoder_holds_close_until_post_stop_usage_frame() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "alias", 0);
        let _ = enc.next_events(&delta_chunk("hi"));

        // Stop chunk with NO usage — only the content block closes.
        let stop_no_usage = ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "cmpl-1".into(),
            model: "u".into(),
            delta: ChatDelta::default(),
            finish_reason: Some(FinishReason::Stop),
            usage: None,
            service_tier: None,
            accounting_usage: None,
        };
        let events = enc.next_events(&stop_no_usage);
        let kinds: Vec<_> = events.iter().map(|e| e.event).collect();
        assert_eq!(kinds, vec!["content_block_stop"]);
        assert!(!enc.is_finished());

        // The trailing usage-only frame releases the closing pair,
        // carrying both input and output tokens.
        let usage_only = ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "cmpl-1".into(),
            model: "u".into(),
            delta: ChatDelta::default(),
            finish_reason: None,
            usage: Some(UsageStats::new(17, 23)),
            service_tier: None,
            accounting_usage: None,
        };
        let events = enc.next_events(&usage_only);
        let kinds: Vec<_> = events.iter().map(|e| e.event).collect();
        assert_eq!(kinds, vec!["message_delta", "message_stop"]);
        assert_eq!(events[0].data()["delta"]["stop_reason"], "end_turn");
        assert_eq!(events[0].data()["usage"]["input_tokens"], 17);
        assert_eq!(events[0].data()["usage"]["output_tokens"], 23);
        assert!(enc.is_finished());
    }

    /// vLLM with `--enable-force-include-usage`: every chunk carries a
    /// running usage without `prompt_tokens_details`, and only the final
    /// usage-only chunk reports the cache hit.
    #[test]
    fn sse_encoder_usage_before_the_trailing_frame_does_not_release_the_close() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "alias", 0);
        let mut content = delta_chunk("hi");
        content.usage = Some(UsageStats::new(4823, 1));
        let _ = enc.next_events(&content);
        let mut stop = finish_chunk(8);
        stop.usage = Some(UsageStats::new(4823, 8));
        assert_eq!(event_summary(&enc.next_events(&stop)), ["stop 0"]);

        // Usage beside another choice's finish is not the trailing frame.
        stop.choice_index = 1;
        assert!(enc.next_events(&stop).is_empty());

        let mut trailing = finish_chunk(8);
        trailing.finish_reason = None;
        trailing.usage = Some(UsageStats {
            cached_prompt_tokens: 4352,
            ..UsageStats::new(4823, 8)
        });
        let events = enc.next_events(&trailing);
        assert_eq!(event_summary(&events), ["message_delta", "message_stop"]);
        assert_eq!(
            events[0].data()["usage"],
            serde_json::json!({
                "input_tokens": 471,
                "output_tokens": 8,
                "cache_read_input_tokens": 4352,
            })
        );
        assert!(enc.force_finish().is_empty());
    }

    /// AISIX-Cloud#1074, streaming half of the bridged `/v1/messages`
    /// path: an upstream that never sent a usage frame left the forced
    /// closing pair reporting `output_tokens: 0` while the usage record
    /// carried the local estimate. The client-visible numbers are now the
    /// recorded ones.
    #[test]
    fn sse_encoder_force_finish_reports_the_adopted_estimate() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "alias", 0);
        let _ = enc.next_events(&delta_chunk("hi"));
        enc.set_estimated_usage(31, 7);
        let events = enc.force_finish();
        let delta = events
            .iter()
            .find(|e| e.event == "message_delta")
            .expect("closing pair emitted");
        assert_eq!(delta.data()["usage"]["input_tokens"], 31);
        assert_eq!(delta.data()["usage"]["output_tokens"], 7);
    }

    /// A usage frame that reported the input count and left the output
    /// count out, landing while the stream was still open: the estimate
    /// fills only the missing count.
    #[test]
    fn sse_encoder_partial_usage_frame_gets_the_missing_counter_filled() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "alias", 0);
        let mut with_usage = delta_chunk("hi");
        with_usage.usage = Some(UsageStats {
            reported: aisix_gateway::ReportedCounts {
                prompt: true,
                completion: false,
            },
            ..UsageStats::new(5, 0)
        });
        let _ = enc.next_events(&with_usage);

        enc.set_estimated_usage(5, 9);
        let events = enc.force_finish();
        let delta = events
            .iter()
            .find(|e| e.event == "message_delta")
            .expect("closing pair emitted");
        assert_eq!(delta.data()["usage"]["input_tokens"], 5);
        assert_eq!(delta.data()["usage"]["output_tokens"], 9);
    }

    /// An input count the upstream reported as `0` reaches the client as
    /// reported, rather than being left out as if it had not been reported.
    #[test]
    fn sse_encoder_closing_pair_carries_a_reported_zero_input() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "alias", 0);
        let mut with_usage = delta_chunk("hi");
        with_usage.usage = Some(UsageStats {
            reported: aisix_gateway::ReportedCounts {
                prompt: true,
                completion: true,
            },
            ..UsageStats::new(0, 2)
        });
        let _ = enc.next_events(&with_usage);
        let events = enc.force_finish();
        let delta = events
            .iter()
            .find(|e| e.event == "message_delta")
            .expect("closing pair emitted");
        assert_eq!(delta.data()["usage"]["input_tokens"], 0);
        assert_eq!(delta.data()["usage"]["output_tokens"], 2);
    }

    /// A closing pair built live, by the usage frame that released it, takes
    /// the estimate before it is sent.
    #[test]
    fn sse_encoder_estimate_rewrites_a_closing_pair_not_yet_sent() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "alias", 0);
        let _ = enc.next_events(&delta_chunk("hi"));
        let mut stop = delta_chunk("");
        stop.finish_reason = Some(FinishReason::Stop);
        let _ = enc.next_events(&stop);
        let mut usage_only = finish_chunk(2);
        usage_only.finish_reason = None;
        usage_only.usage = Some(UsageStats {
            reported: aisix_gateway::ReportedCounts {
                prompt: false,
                completion: true,
            },
            ..UsageStats::new(0, 2)
        });
        let mut events = enc.next_events(&usage_only);
        assert!(enc.is_finished());
        enc.estimate_into_closing(&mut events, 12, 2);
        let delta = events
            .iter()
            .find(|e| e.event == "message_delta")
            .expect("closing pair emitted");
        assert_eq!(delta.data()["usage"]["input_tokens"], 12);
        assert_eq!(delta.data()["usage"]["output_tokens"], 2);
    }

    /// AISIX-Cloud#1405, streaming half: an OpenAI-compatible upstream
    /// attaches `prompt_tokens_details.cached_tokens` to its trailing
    /// `include_usage` frame. The closing `message_delta` is the only
    /// place a translated stream can carry it — pre-fix the encoder
    /// tracked input/output only and the cache hit never reached the
    /// client.
    #[test]
    fn sse_encoder_closing_pair_carries_openai_cache_hit_as_cache_read() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "tencent-minimax-m3", 0);
        let _ = enc.next_events(&delta_chunk("ok"));
        let stop_no_usage = ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "chatcmpl-cache-test".into(),
            model: "MiniMax-M3".into(),
            delta: ChatDelta::default(),
            finish_reason: Some(FinishReason::Stop),
            usage: None,
            service_tier: None,
            accounting_usage: None,
        };
        let _ = enc.next_events(&stop_no_usage);

        let usage_only = ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "chatcmpl-cache-test".into(),
            model: "MiniMax-M3".into(),
            delta: ChatDelta::default(),
            finish_reason: None,
            usage: Some(UsageStats {
                prompt_tokens: 68_274,
                completion_tokens: 497,
                total_tokens: 68_771,
                cached_prompt_tokens: 60_000,
                ..UsageStats::default()
            }),
            service_tier: None,
            accounting_usage: None,
        };
        let events = enc.next_events(&usage_only);
        let usage = &events[0].data()["usage"];
        assert_eq!(usage["input_tokens"], 8_274);
        assert_eq!(usage["cache_read_input_tokens"], 60_000);
        assert_eq!(usage["output_tokens"], 497);
        assert!(usage.get("cache_creation_input_tokens").is_none());
    }

    #[test]
    fn sse_encoder_closing_pair_keeps_anthropic_shape_counters_additive() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        let _ = enc.next_events(&delta_chunk("ok"));
        let stop_with_usage = ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "u".into(),
            delta: ChatDelta::default(),
            finish_reason: Some(FinishReason::Stop),
            usage: Some(UsageStats::with_cache(10, 4, 200, 800)),
            service_tier: None,
            accounting_usage: None,
        };
        let events = finish(&mut enc, &stop_with_usage);
        let delta = events
            .iter()
            .find(|e| e.event == "message_delta")
            .expect("closing pair emitted");
        assert_eq!(delta.data()["usage"]["input_tokens"], 10);
        assert_eq!(delta.data()["usage"]["cache_creation_input_tokens"], 200);
        assert_eq!(delta.data()["usage"]["cache_read_input_tokens"], 800);
    }

    #[test]
    fn sse_encoder_closing_pair_omits_cache_fields_without_upstream_cache() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        let _ = enc.next_events(&delta_chunk("ok"));
        let mut stop = finish_chunk(23);
        stop.usage = Some(UsageStats::new(17, 23));
        let events = finish(&mut enc, &stop);
        let delta = events
            .iter()
            .find(|e| e.event == "message_delta")
            .expect("closing pair emitted");
        assert_eq!(delta.data()["usage"]["input_tokens"], 17);
        assert!(delta.data()["usage"]
            .get("cache_read_input_tokens")
            .is_none());
        assert!(delta.data()["usage"]
            .get("cache_creation_input_tokens")
            .is_none());
    }

    /// An upstream that ignores `stream_options` never sends the usage
    /// frame — stream end (force_finish) must flush the withheld pair
    /// with the REAL stop reason, not `end_turn`.
    #[test]
    fn sse_encoder_force_finish_flushes_held_close_with_real_stop_reason() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "alias", 0);
        let _ = enc.next_events(&delta_chunk("hi"));
        let stop_no_usage = ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "cmpl-1".into(),
            model: "u".into(),
            delta: ChatDelta::default(),
            finish_reason: Some(FinishReason::ToolCalls),
            usage: None,
            service_tier: None,
            accounting_usage: None,
        };
        let _ = enc.next_events(&stop_no_usage);
        assert!(!enc.is_finished());

        let events = enc.force_finish();
        let kinds: Vec<_> = events.iter().map(|e| e.event).collect();
        assert_eq!(kinds, vec!["message_delta", "message_stop"]);
        assert_eq!(events[0].data()["delta"]["stop_reason"], "tool_use");
        assert_eq!(events[0].data()["usage"]["output_tokens"], 0);
        assert!(enc.is_finished());
    }

    #[test]
    fn sse_encoder_finish_only_chunk_skips_content_block_stop() {
        // Finish without prior content (e.g. blocked by guardrail) —
        // we still emit message_start + message_delta + message_stop
        // but NOT content_block_start/stop.
        let mut enc = AnthropicSseEncoder::new("msg_01", "alias", 0);
        let events = finish(&mut enc, &finish_chunk(0));
        let kinds: Vec<_> = events.iter().map(|e| e.event).collect();
        assert_eq!(
            kinds,
            vec!["message_start", "message_delta", "message_stop"]
        );
    }

    #[test]
    fn sse_encoder_force_finish_after_content_emits_full_close() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "alias", 3);
        let _ = enc.next_events(&delta_chunk("hi"));
        let events = enc.force_finish();
        let kinds: Vec<_> = events.iter().map(|e| e.event).collect();
        assert_eq!(
            kinds,
            vec!["content_block_stop", "message_delta", "message_stop"]
        );
        assert!(enc.is_finished());
    }

    #[test]
    fn sse_encoder_force_finish_on_empty_stream_emits_message_start_then_close() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "alias", 0);
        let events = enc.force_finish();
        let kinds: Vec<_> = events.iter().map(|e| e.event).collect();
        assert_eq!(
            kinds,
            vec!["message_start", "message_delta", "message_stop"]
        );
    }

    #[test]
    fn sse_event_renders_as_event_data_pair() {
        let ev = AnthropicSseEvent::new("content_block_delta", serde_json::json!({"x": 1}));
        let s = ev.to_sse_string();
        assert_eq!(s, "event: content_block_delta\ndata: {\"x\":1}\n\n");
    }

    /// A content delta is written without a `Value`, byte for byte as one
    /// is: the keys in its order, the text with its escapes.
    #[test]
    fn content_delta_event_writes_what_a_value_does() {
        for text in [
            "hello",
            "",
            "\"quoted\" back\\slash /",
            "line\nline\r\n\ttab \u{0}\u{8}\u{c}\u{1f}\u{7f}",
            "你好 🦀 \u{2028}\u{feff}",
        ] {
            for (kind, field) in [
                ("text_delta", "text"),
                ("thinking_delta", "thinking"),
                ("input_json_delta", "partial_json"),
            ] {
                for index in [0, 7, 12345] {
                    let mut value = serde_json::json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": kind},
                    });
                    value["delta"][field] = text.into();
                    assert_eq!(
                        content_delta_event(index, kind, field, text).to_sse_string(),
                        format!("event: content_block_delta\ndata: {value}\n\n"),
                    );
                }
            }
        }
    }

    // ─── Streaming tool_calls ──────────────────────────────────────

    fn tool_call_chunk(index: u64, id: &str, name: &str, arguments: &str) -> ChatChunk {
        let mut tc = serde_json::json!({"index": index});
        if !id.is_empty() {
            tc["id"] = serde_json::json!(id);
            tc["type"] = serde_json::json!("function");
        }
        let mut func = serde_json::Map::new();
        if !name.is_empty() {
            func.insert("name".into(), serde_json::json!(name));
        }
        if !arguments.is_empty() {
            func.insert("arguments".into(), serde_json::json!(arguments));
        }
        if !func.is_empty() {
            tc["function"] = serde_json::Value::Object(func);
        }
        ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "cmpl-1".into(),
            model: "u".into(),
            delta: ChatDelta {
                reasoning_blocks: Vec::new(),
                extra: Default::default(),
                role: None,
                content: None,
                tool_calls: Some(vec![tc]),
                reasoning_content: None,
                audio: None,
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        }
    }

    fn tool_finish_chunk() -> ChatChunk {
        ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "cmpl-1".into(),
            model: "u".into(),
            delta: ChatDelta::default(),
            finish_reason: Some(FinishReason::ToolCalls),
            usage: Some(UsageStats::new(10, 5)),
            service_tier: None,
            accounting_usage: None,
        }
    }

    #[test]
    fn sse_encoder_tool_call_emits_block_start_and_argument_deltas() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        // First chunk: tool header with id+name and initial args.
        let events = enc.next_events(&tool_call_chunk(0, "call_1", "get_weather", "{\"loc"));
        let kinds: Vec<_> = events.iter().map(|e| e.event).collect();
        assert_eq!(
            kinds,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta"
            ]
        );
        // content_block_start should be tool_use
        assert_eq!(events[1].data()["content_block"]["type"], "tool_use");
        assert_eq!(events[1].data()["content_block"]["id"], "call_1");
        assert_eq!(events[1].data()["content_block"]["name"], "get_weather");
        // content_block_delta should be input_json_delta
        assert_eq!(events[2].data()["delta"]["type"], "input_json_delta");
        assert_eq!(events[2].data()["delta"]["partial_json"], "{\"loc");
    }

    #[test]
    fn sse_encoder_tool_call_subsequent_args_emit_delta_only() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        enc.next_events(&tool_call_chunk(0, "call_1", "get_weather", ""));
        let events = enc.next_events(&tool_call_chunk(0, "", "", "ation\"}"));
        let kinds: Vec<_> = events.iter().map(|e| e.event).collect();
        assert_eq!(kinds, vec!["content_block_delta"]);
        assert_eq!(events[0].data()["delta"]["partial_json"], "ation\"}");
    }

    #[test]
    fn sse_encoder_writes_parallel_tool_calls_one_block_after_another() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        let mut events = Vec::new();
        // The arguments of the two calls arrive interleaved.
        for chunk in [
            tool_call_chunk(0, "call_1", "fn_a", ""),
            tool_call_chunk(1, "call_2", "fn_b", "{\"b\":"),
            tool_call_chunk(0, "", "", "{\"a\":"),
            tool_call_chunk(1, "", "", "2}"),
            tool_call_chunk(0, "", "", "1}"),
        ] {
            events.extend(enc.next_events(&chunk));
        }
        assert_eq!(
            event_summary(&events),
            vec![
                "message_start",
                "start 0 \"tool_use\"",
                "delta 0 \"input_json_delta\"",
                "delta 0 \"input_json_delta\"",
            ],
            "the first call streams as it arrives"
        );
        let events = finish(&mut enc, &tool_finish_chunk());
        assert_eq!(
            event_summary(&events),
            vec![
                "stop 0",
                "start 1 \"tool_use\"",
                "delta 1 \"input_json_delta\"",
                "stop 1",
                "message_delta",
                "message_stop",
            ]
        );
        assert_eq!(events[1].data()["content_block"]["id"], "call_2");
        assert_eq!(events[2].data()["delta"]["partial_json"], "{\"b\":2}");
        assert_eq!(events[4].data()["delta"]["stop_reason"], "tool_use");
    }

    #[test]
    fn sse_encoder_text_after_tool_calls_follows_their_blocks() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        enc.next_events(&tool_call_chunk(0, "call_1", "fn_a", "{}"));
        enc.next_events(&tool_call_chunk(1, "call_2", "fn_b", "{}"));
        let mut events = enc.next_events(&delta_chunk("done"));
        events.extend(finish(&mut enc, &tool_finish_chunk()));
        assert_eq!(
            event_summary(&events),
            vec![
                "stop 0",
                "start 1 \"tool_use\"",
                "delta 1 \"input_json_delta\"",
                "stop 1",
                "start 2 \"text\"",
                "delta 2 \"text_delta\"",
                "stop 2",
                "message_delta",
                "message_stop",
            ]
        );
    }

    /// Text between two fragments of a call's arguments does not cut the
    /// arguments short.
    #[test]
    fn sse_encoder_text_amid_tool_arguments_keeps_them_whole() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        let mut events = enc.next_events(&tool_call_chunk(0, "call_1", "fn_a", "{\"a\":"));
        events.extend(enc.next_events(&tool_call_chunk(1, "call_2", "fn_b", "{\"b\":")));
        events.extend(enc.next_events(&delta_chunk("done")));
        events.extend(enc.next_events(&tool_call_chunk(0, "", "", "1}")));
        events.extend(enc.next_events(&tool_call_chunk(1, "", "", "2}")));
        events.extend(finish(&mut enc, &tool_finish_chunk()));
        let written = |block: u64, field: &str| -> String {
            events
                .iter()
                .filter(|e| e.event == "content_block_delta" && e.data()["index"] == block)
                .filter_map(|e| e.data()["delta"][field].as_str().map(str::to_owned))
                .collect()
        };
        assert_eq!(written(0, "partial_json"), "{\"a\":1}");
        assert_eq!(written(1, "partial_json"), "{\"b\":2}");
        assert_eq!(written(2, "text"), "done");
    }

    #[test]
    fn sse_encoder_mixed_text_and_tool_call() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        // Text first
        enc.next_events(&delta_chunk("thinking..."));
        // Then a tool call
        let events = enc.next_events(&tool_call_chunk(0, "call_1", "search", "{\"q\":\"x\"}"));
        let kinds: Vec<_> = events.iter().map(|e| e.event).collect();
        // The text block ends before the tool block opens.
        assert_eq!(
            kinds,
            vec![
                "content_block_stop",
                "content_block_start",
                "content_block_delta"
            ]
        );
        assert_eq!(events[0].data()["index"], 0);
        assert_eq!(events[1].data()["index"], 1);
        // Finish
        let events = finish(&mut enc, &tool_finish_chunk());
        let kinds: Vec<_> = events.iter().map(|e| e.event).collect();
        assert_eq!(
            kinds,
            vec!["content_block_stop", "message_delta", "message_stop"]
        );
    }

    #[test]
    fn sse_encoder_force_finish_closes_tool_blocks() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        enc.next_events(&tool_call_chunk(0, "call_1", "fn_a", "{}"));
        let events = enc.force_finish();
        let kinds: Vec<_> = events.iter().map(|e| e.event).collect();
        assert_eq!(
            kinds,
            vec!["content_block_stop", "message_delta", "message_stop"]
        );
    }

    // ─── AISIX-Cloud#1784: reasoning ↔ thinking blocks ──────────────

    fn reasoning_chunk(text: &str) -> ChatChunk {
        ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "cmpl-1".into(),
            model: "u".into(),
            delta: ChatDelta {
                reasoning_content: Some(text.into()),
                ..ChatDelta::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        }
    }

    fn event_summary(events: &[AnthropicSseEvent]) -> Vec<String> {
        events
            .iter()
            .map(|e| match e.event {
                "content_block_start" => format!(
                    "start {} {}",
                    e.data()["index"],
                    e.data()["content_block"]["type"]
                ),
                "content_block_delta" => {
                    format!("delta {} {}", e.data()["index"], e.data()["delta"]["type"])
                }
                "content_block_stop" => format!("stop {}", e.data()["index"]),
                other => other.to_string(),
            })
            .collect()
    }

    #[test]
    fn tool_arguments_that_are_not_json_are_completed_or_refused() {
        let render = |arguments: serde_json::Value| {
            let mut message = ChatMessage::assistant("");
            message.extra.insert(
                "tool_calls".into(),
                serde_json::json!([{"id": "c1", "type": "function",
                    "function": {"name": "f", "arguments": arguments}}]),
            );
            let resp = ChatResponse {
                provider_fields: Default::default(),
                logprobs: None,
                more_choices: Vec::new(),
                id: "cmpl".into(),
                model: "u".into(),
                message,
                finish_reason: FinishReason::ToolCalls,
                usage: UsageStats::new(1, 1),
                service_tier: None,
            };
            chat_response_into_anthropic_json(&resp, "m")
                .map(|body| body["content"][0]["input"].clone())
        };
        for (arguments, input) in [
            (serde_json::json!(null), serde_json::json!({})),
            (serde_json::json!(""), serde_json::json!({})),
            (serde_json::json!("null"), serde_json::json!({})),
            (
                serde_json::json!(r#"{"q": ["a}", {"b": 1},"#),
                serde_json::json!({"q": ["a}", {"b": 1}]}),
            ),
        ] {
            assert_eq!(render(arguments.clone()).unwrap(), input, "{arguments}");
        }
        for arguments in [r#"{"q": "cut of"#, "{'q': 1}", r#"{"a":1}{"b":2}"#] {
            let err = render(arguments.into()).unwrap_err();
            assert!(
                matches!(err, BridgeError::UpstreamDecodeWithPublicMessage(_)),
                "{arguments}: {err:?}"
            );
        }
    }

    #[test]
    fn render_anthropic_response_leads_with_unsigned_thinking_block() {
        let mut msg = ChatMessage::assistant("42");
        msg.extra
            .insert("reasoning_content".into(), "6 times 7".into());
        msg.extra.insert(
            "tool_calls".into(),
            serde_json::json!([{"id": "c1", "type": "function",
                "function": {"name": "f", "arguments": "{}"}}]),
        );
        let resp = ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "cmpl".into(),
            model: "u".into(),
            message: msg,
            finish_reason: FinishReason::ToolCalls,
            usage: UsageStats::new(1, 1),
            service_tier: None,
        };
        let json = chat_response_into_anthropic_json(&resp, "m").unwrap();
        let types: Vec<_> = json["content"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["type"].as_str().unwrap())
            .collect();
        assert_eq!(types, ["thinking", "text", "tool_use"]);
        assert_eq!(
            json["content"][0],
            serde_json::json!({"type": "thinking", "thinking": "6 times 7", "signature": ""})
        );
    }

    #[test]
    fn render_anthropic_response_without_reasoning_has_no_thinking_block() {
        let mut msg = ChatMessage::assistant("hi");
        msg.extra.insert("reasoning_content".into(), "".into());
        let resp = ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "cmpl".into(),
            model: "u".into(),
            message: msg,
            finish_reason: FinishReason::Stop,
            usage: UsageStats::new(1, 1),
            service_tier: None,
        };
        let json = chat_response_into_anthropic_json(&resp, "m").unwrap();
        assert_eq!(
            json["content"],
            serde_json::json!([{"type": "text", "text": "hi"}])
        );
    }

    #[test]
    fn sse_encoder_reasoning_first_chunk_opens_thinking_then_text_block() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        let mut events = enc.next_events(&reasoning_chunk("step 1"));
        assert_eq!(
            events[1].data()["content_block"],
            serde_json::json!({"type": "thinking", "thinking": "", "signature": ""})
        );
        assert_eq!(events[2].data()["delta"]["thinking"], "step 1");
        events.extend(enc.next_events(&reasoning_chunk(" step 2")));
        events.extend(enc.next_events(&delta_chunk("answer")));
        events.extend(finish(&mut enc, &finish_chunk(3)));
        assert_eq!(
            event_summary(&events),
            [
                "message_start",
                "start 0 \"thinking\"",
                "delta 0 \"thinking_delta\"",
                "delta 0 \"thinking_delta\"",
                "stop 0",
                "start 1 \"text\"",
                "delta 1 \"text_delta\"",
                "stop 1",
                "message_delta",
                "message_stop",
            ]
        );
        assert!(events
            .iter()
            .all(|e| e.data()["delta"]["type"] != "signature_delta"));
    }

    #[test]
    fn sse_encoder_thinking_closes_before_tool_use_and_reopens_after_text() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        let mut events = enc.next_events(&delta_chunk("hm"));
        events.extend(enc.next_events(&reasoning_chunk("think")));
        events.extend(enc.next_events(&tool_call_chunk(0, "c1", "f", "{}")));
        events.extend(finish(&mut enc, &tool_finish_chunk()));
        assert_eq!(
            event_summary(&events),
            [
                "message_start",
                "start 0 \"text\"",
                "delta 0 \"text_delta\"",
                "stop 0",
                "start 1 \"thinking\"",
                "delta 1 \"thinking_delta\"",
                "stop 1",
                "start 2 \"tool_use\"",
                "delta 2 \"input_json_delta\"",
                "stop 2",
                "message_delta",
                "message_stop",
            ]
        );
    }

    /// Reasoning inside an open tool_use block is dropped so the call's
    /// arguments arrive whole in one block.
    #[test]
    fn sse_encoder_reasoning_inside_open_tool_use_keeps_arguments_whole() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        let mut events = enc.next_events(&tool_call_chunk(0, "c1", "f", "{\"tz\":"));
        events.extend(enc.next_events(&reasoning_chunk("hmm")));
        events.extend(enc.next_events(&tool_call_chunk(0, "", "", "\"UTC\"}")));
        events.extend(finish(&mut enc, &tool_finish_chunk()));
        // The reasoning is held until the tool_use block closes, then
        // written as a thinking block of its own rather than lost.
        assert_eq!(
            event_summary(&events),
            [
                "message_start",
                "start 0 \"tool_use\"",
                "delta 0 \"input_json_delta\"",
                "delta 0 \"input_json_delta\"",
                "stop 0",
                "start 1 \"thinking\"",
                "delta 1 \"thinking_delta\"",
                "stop 1",
                "message_delta",
                "message_stop",
            ]
        );
        let thinking: String = events
            .iter()
            .filter_map(|e| e.data()["delta"]["thinking"].as_str().map(str::to_owned))
            .collect();
        assert_eq!(thinking, "hmm");
        let args: String = events
            .iter()
            .filter_map(|e| {
                e.data()["delta"]["partial_json"]
                    .as_str()
                    .map(str::to_owned)
            })
            .collect();
        assert_eq!(args, "{\"tz\":\"UTC\"}");
    }

    /// A tool call whose name has not arrived yet has no block to close: a
    /// thinking block opening in between must not cost it its block, and its
    /// index follows the thinking block's.
    #[test]
    fn sse_encoder_tool_call_named_after_thinking_keeps_its_block() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        let mut events = enc.next_events(&tool_call_chunk(0, "c1", "", ""));
        events.extend(enc.next_events(&reasoning_chunk("think")));
        events.extend(enc.next_events(&tool_call_chunk(0, "", "f", "{}")));
        events.extend(finish(&mut enc, &tool_finish_chunk()));
        assert_eq!(
            event_summary(&events),
            [
                "message_start",
                "start 0 \"thinking\"",
                "delta 0 \"thinking_delta\"",
                "stop 0",
                "start 1 \"tool_use\"",
                "delta 1 \"input_json_delta\"",
                "stop 1",
                "message_delta",
                "message_stop",
            ]
        );
    }

    #[test]
    fn sse_encoder_force_finish_closes_open_thinking_block() {
        let mut enc = AnthropicSseEncoder::new("msg_01", "m", 0);
        enc.next_events(&reasoning_chunk("think"));
        assert_eq!(
            event_summary(&enc.force_finish()),
            ["stop 0", "message_delta", "message_stop"]
        );
    }

    #[test]
    fn non_streaming_thinking_blocks_surface_as_reasoning_content() {
        let body = r#"{
            "id": "msg_t", "type": "message", "role": "assistant", "model": "claude",
            "content": [
                {"type": "thinking", "thinking": "one", "signature": "sig"},
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "thinking", "thinking": "two", "signature": "sig"},
                {"type": "text", "text": "done"}
            ]
        }"#;
        let out = response_into_chat_response(serde_json::from_str(body).unwrap());
        assert_eq!(out.message.content_str(), "done");
        assert_eq!(out.message.extra["reasoning_content"], "one\ntwo");
    }

    #[test]
    fn a_restored_raw_block_keeps_the_turn_text() {
        let reasoning = vec![
            serde_json::json!({"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {}}),
        ];
        let turn = AnthropicMessage::assistant("the answer", None, None, reasoning);
        assert_eq!(
            turn.content.last().unwrap(),
            &serde_json::json!({"type": "text", "text": "the answer"})
        );
    }

    #[test]
    fn claude_reasoning_state_is_kept_in_order_with_its_origin() {
        let body = r#"{
            "id": "msg_t", "type": "message", "role": "assistant", "model": "claude",
            "content": [
                {"type": "thinking", "thinking": "one", "signature": "sig"},
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "server_tool_use", "id": "srv", "name": "web_search", "input": {}},
                {"type": "text", "text": "done"}
            ]
        }"#;
        let origin = ReasoningOrigin::new(Publisher::Claude, "pk-1");
        let out = response_into_chat_response_from(serde_json::from_str(body).unwrap(), &origin);
        assert_eq!(
            out.message.reasoning_blocks,
            vec![
                ReasoningItem::thinking(origin.clone(), "one".into(), Some("sig".into())),
                ReasoningItem::redacted(origin.clone(), "opaque".into()),
                ReasoningItem::raw(
                    origin.clone(),
                    RawWire::Anthropic,
                    serde_json::json!({"type": "server_tool_use", "id": "srv",
                        "name": "web_search", "input": {}}),
                ),
            ]
        );
    }

    /// A translated `/v1/messages` reply renders Claude's own thinking as
    /// issued and anyone else's with the empty signature.
    #[test]
    fn messages_render_claude_thinking_with_its_signature() {
        let claude = ReasoningOrigin::new(Publisher::Claude, "pk");
        let mut message = ChatMessage::assistant("done");
        message
            .extra
            .insert("reasoning_content".into(), "why".into());
        message.reasoning_blocks = vec![
            ReasoningItem::thinking(claude.clone(), "why".into(), Some("sig".into())),
            ReasoningItem::redacted(claude, "opaque".into()),
        ];
        let resp = |message: ChatMessage| ChatResponse {
            provider_fields: Default::default(),
            id: "r".into(),
            model: "m".into(),
            message,
            finish_reason: FinishReason::Stop,
            logprobs: None,
            more_choices: Vec::new(),
            usage: UsageStats::default(),
            service_tier: None,
        };
        let out = chat_response_into_anthropic_json(&resp(message.clone()), "m").unwrap();
        assert_eq!(
            out["content"],
            serde_json::json!([
                {"type": "thinking", "thinking": "why", "signature": "sig"},
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "text", "text": "done"},
            ])
        );
        for item in &mut message.reasoning_blocks {
            item.origin.publisher = Publisher::Other;
        }
        let out = chat_response_into_anthropic_json(&resp(message), "m").unwrap();
        assert_eq!(
            out["content"][0],
            serde_json::json!({"type": "thinking", "thinking": "why", "signature": ""})
        );
        assert_eq!(out["content"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn messages_stream_claude_thinking_with_signature_and_redacted_blocks() {
        let claude = ReasoningOrigin::new(Publisher::Claude, "pk");
        let chunk = |reasoning: Option<&str>, block: ReasoningBlock, index: u32| ChatChunk {
            provider_fields: Default::default(),
            id: "c".into(),
            model: "m".into(),
            choice_index: 0,
            delta: ChatDelta {
                reasoning_content: reasoning.map(str::to_owned),
                reasoning_blocks: vec![ReasoningDelta {
                    index,
                    item: ReasoningItem {
                        origin: claude.clone(),
                        block,
                    },
                }],
                ..Default::default()
            },
            finish_reason: None,
            logprobs: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        };
        let thinking = |text: &str, signature: Option<&str>| ReasoningBlock::Thinking {
            text: text.into(),
            signature: signature.map(Into::into),
        };
        let mut encoder = AnthropicSseEncoder::new("id", "m", 0);
        let events: Vec<serde_json::Value> = [
            chunk(Some("a"), thinking("a", None), 0),
            chunk(None, thinking("", Some("sig-a")), 0),
            // A second block's reasoning text carries the joining newline;
            // the block itself must keep the text its signature covers.
            chunk(Some("\nb"), thinking("b", None), 1),
            chunk(None, thinking("", Some("sig-b")), 1),
            chunk(
                None,
                ReasoningBlock::Redacted {
                    data: "opaque".into(),
                },
                2,
            ),
        ]
        .iter()
        .flat_map(|c| encoder.next_events(c))
        .map(|e| e.data())
        .collect();
        let shapes: Vec<serde_json::Value> = events
            .iter()
            .filter(|e| e["type"] != "message_start")
            .map(|e| {
                serde_json::json!([
                    e["type"],
                    e["index"],
                    e.get("delta").or(e.get("content_block"))
                ])
            })
            .collect();
        assert_eq!(
            shapes,
            vec![
                serde_json::json!(["content_block_start", 0, {"type": "thinking", "thinking": "", "signature": ""}]),
                serde_json::json!(["content_block_delta", 0, {"type": "thinking_delta", "thinking": "a"}]),
                serde_json::json!(["content_block_delta", 0, {"type": "signature_delta", "signature": "sig-a"}]),
                serde_json::json!(["content_block_stop", 0, null]),
                serde_json::json!(["content_block_start", 1, {"type": "thinking", "thinking": "", "signature": ""}]),
                serde_json::json!(["content_block_delta", 1, {"type": "thinking_delta", "thinking": "b"}]),
                serde_json::json!(["content_block_delta", 1, {"type": "signature_delta", "signature": "sig-b"}]),
                serde_json::json!(["content_block_stop", 1, null]),
                serde_json::json!(["content_block_start", 2, {"type": "redacted_thinking", "data": "opaque"}]),
                serde_json::json!(["content_block_stop", 2, null]),
            ]
        );
    }

    /// Claude thinking that arrives while a tool_use block is open is held
    /// with its signature and redacted blocks, and every block stops once.
    #[test]
    fn messages_stream_holds_claude_thinking_behind_an_open_tool_block() {
        let claude = ReasoningOrigin::new(Publisher::Claude, "pk");
        let base = |delta: ChatDelta, finish: Option<FinishReason>| ChatChunk {
            provider_fields: Default::default(),
            id: "c".into(),
            model: "m".into(),
            choice_index: 0,
            delta,
            finish_reason: finish,
            logprobs: None,
            usage: Some(UsageStats::default()),
            service_tier: None,
            accounting_usage: None,
        };
        let state = |block: ReasoningBlock, text: Option<&str>| ChatDelta {
            reasoning_content: text.map(str::to_owned),
            reasoning_blocks: vec![ReasoningDelta {
                index: 0,
                item: ReasoningItem {
                    origin: claude.clone(),
                    block,
                },
            }],
            ..Default::default()
        };
        let mut encoder = AnthropicSseEncoder::new("id", "m", 0);
        let chunks = [
            base(
                ChatDelta {
                    tool_calls: Some(vec![serde_json::json!({"index": 0, "id": "t",
                        "function": {"name": "f", "arguments": "{}"}})]),
                    ..Default::default()
                },
                None,
            ),
            base(
                state(
                    ReasoningBlock::Thinking {
                        text: "late".into(),
                        signature: None,
                    },
                    Some("late"),
                ),
                None,
            ),
            base(
                state(
                    ReasoningBlock::Thinking {
                        text: String::new(),
                        signature: Some("sig".into()),
                    },
                    None,
                ),
                None,
            ),
            base(
                state(
                    ReasoningBlock::Redacted {
                        data: "opaque".into(),
                    },
                    None,
                ),
                None,
            ),
            base(ChatDelta::default(), Some(FinishReason::ToolCalls)),
        ];
        let events: Vec<serde_json::Value> = chunks
            .iter()
            .flat_map(|c| encoder.next_events(c))
            .map(|e| e.data())
            .filter(|e| {
                e["type"]
                    .as_str()
                    .is_some_and(|t| t.starts_with("content_block"))
            })
            .collect();
        let shapes: Vec<serde_json::Value> = events
            .iter()
            .map(|e| {
                serde_json::json!([
                    e["type"],
                    e["index"],
                    e.get("delta").or(e.get("content_block"))
                ])
            })
            .collect();
        assert_eq!(
            shapes,
            vec![
                serde_json::json!(["content_block_start", 0, {"type": "tool_use", "id": "t", "name": "f", "input": {}}]),
                serde_json::json!(["content_block_delta", 0, {"type": "input_json_delta", "partial_json": "{}"}]),
                serde_json::json!(["content_block_stop", 0, null]),
                serde_json::json!(["content_block_start", 1, {"type": "thinking", "thinking": "", "signature": ""}]),
                serde_json::json!(["content_block_delta", 1, {"type": "thinking_delta", "thinking": "late"}]),
                serde_json::json!(["content_block_delta", 1, {"type": "signature_delta", "signature": "sig"}]),
                serde_json::json!(["content_block_stop", 1, null]),
                serde_json::json!(["content_block_start", 2, {"type": "redacted_thinking", "data": "opaque"}]),
                serde_json::json!(["content_block_stop", 2, null]),
            ]
        );
    }

    /// A replayed signed `thinking` and a `redacted_thinking` block become
    /// Claude reasoning state, which a Claude target takes back ahead of the
    /// turn's text and tool use; an unsigned block does not.
    #[test]
    fn messages_replay_keeps_signed_thinking_for_claude_targets() {
        let body = serde_json::json!({
            "model": "m",
            "max_tokens": 10,
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "unsigned", "signature": ""},
                    {"type": "thinking", "thinking": "signed", "signature": "sig"},
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "text", "text": "a"},
                    {"type": "tool_use", "id": "t1", "name": "f", "input": {}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}
                ]},
            ],
        });
        let req = parse_inbound_request(&body).unwrap();
        let assistant = req
            .messages
            .iter()
            .find(|m| m.role == Role::Assistant)
            .unwrap();
        assert_eq!(assistant.reasoning_blocks.len(), 2);
        let (_, messages) = split_system_with(
            &req,
            true,
            true,
            MediaUrls::Accepted,
            &FetchedMedia::default(),
        )
        .unwrap();
        let types: Vec<&str> = messages[1]
            .content
            .iter()
            .map(|b| b["type"].as_str().unwrap())
            .collect();
        assert_eq!(types, ["thinking", "redacted_thinking", "text", "tool_use"]);
        assert_eq!(messages[1].content[0]["signature"], "sig");
        let (_, messages) = split_system_with(
            &req,
            false,
            true,
            MediaUrls::Accepted,
            &FetchedMedia::default(),
        )
        .unwrap();
        assert!(messages[1]
            .content
            .iter()
            .all(|b| b["type"] != "thinking" && b["type"] != "redacted_thinking"));
    }

    #[test]
    fn non_streaming_response_without_thinking_has_no_reasoning_content() {
        let body = r#"{"id": "m", "model": "c", "content": [{"type": "text", "text": "x"}]}"#;
        let out = response_into_chat_response(serde_json::from_str(body).unwrap());
        assert!(!out.message.extra.contains_key("reasoning_content"));
    }

    #[test]
    fn strip_unsigned_thinking_drops_only_blocks_without_a_signature() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "unsigned", "signature": ""},
                    {"type": "thinking", "thinking": "signed", "signature": "sig"},
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "text", "text": "a1"},
                ]},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "only"},
                    {"type": "thinking", "thinking": "only", "signature": null},
                ]},
                {"role": "user", "content": "q3"},
            ],
        });
        let out = strip_unsigned_thinking_blocks(&body);
        assert_eq!(
            out["messages"],
            serde_json::json!([
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "signed", "signature": "sig"},
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "text", "text": "a1"},
                ]},
                {"role": "user", "content": "q2"},
                {"role": "user", "content": "q3"},
            ])
        );
        let signed_only = serde_json::json!({"messages": [{"role": "assistant", "content": [
            {"type": "thinking", "thinking": "t", "signature": "sig"},
        ]}]});
        assert!(matches!(
            strip_unsigned_thinking_blocks(&signed_only),
            Cow::Borrowed(_)
        ));
    }

    /// Streamed thinking blocks join exactly as the non-streaming path joins
    /// them: one newline between blocks, none inside one.
    #[test]
    fn stream_thinking_blocks_are_separated_by_a_newline() {
        let mut state = StreamState::default();
        let mut reasoning = String::new();
        for (index, text) in [(0, "one"), (0, " more"), (2, "two")] {
            let ev: AnthropicStreamEvent = serde_json::from_value(serde_json::json!({
                "type": "content_block_delta", "index": index,
                "delta": {"type": "thinking_delta", "thinking": text},
            }))
            .unwrap();
            state.update(&ev);
            reasoning.push_str(
                &state
                    .to_chunk(&ev)
                    .unwrap()
                    .delta
                    .reasoning_content
                    .unwrap(),
            );
        }
        assert_eq!(reasoning, "one more\ntwo");
    }

    /// Streamed `tool_use` blocks become OpenAI `tool_calls` deltas numbered
    /// densely in arrival order, whatever content blocks precede them; a
    /// call whose input never streamed gets `"{}"` arguments.
    #[test]
    fn stream_tool_use_blocks_become_tool_call_deltas() {
        let frames = serde_json::json!([
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "plan"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "ok"}},
            {"type": "content_block_stop", "index": 1},
            {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_a", "name": "get_weather", "input": {}}},
            {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": ""}},
            {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"city\":"}},
            {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "\"Paris\"}"}},
            {"type": "content_block_stop", "index": 2},
            {"type": "content_block_start", "index": 3, "content_block": {"type": "tool_use", "id": "toolu_b", "name": "get_time", "input": {}}},
            {"type": "content_block_delta", "index": 3, "delta": {"type": "input_json_delta", "partial_json": ""}},
            {"type": "content_block_stop", "index": 3},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}},
        ]);
        let mut state = StreamState::default();
        let mut calls = Vec::new();
        let mut finish = None;
        for frame in frames.as_array().unwrap() {
            let ev: AnthropicStreamEvent = serde_json::from_value(frame.clone()).unwrap();
            state.update(&ev);
            if let Some(chunk) = state.to_chunk(&ev) {
                calls.extend(chunk.delta.tool_calls.unwrap_or_default());
                finish = finish.or(chunk.finish_reason);
            }
        }
        assert_eq!(
            calls,
            vec![
                serde_json::json!({"index": 0, "id": "toolu_a", "type": "function",
                    "function": {"name": "get_weather", "arguments": ""}}),
                serde_json::json!({"index": 0, "function": {"arguments": "{\"city\":"}}),
                serde_json::json!({"index": 0, "function": {"arguments": "\"Paris\"}"}}),
                serde_json::json!({"index": 1, "id": "toolu_b", "type": "function",
                    "function": {"name": "get_time", "arguments": ""}}),
                serde_json::json!({"index": 1, "function": {"arguments": "{}"}}),
            ]
        );
        assert_eq!(finish, Some(FinishReason::ToolCalls));
    }

    /// Frames from Anthropic-compatible backends that deviate from Claude's
    /// own: a block that cannot be read is ignored rather than failing the
    /// stream, an input already present on the opening frame is kept, and
    /// frames without `index` belong to the block that is open.
    #[test]
    fn stream_tool_use_tolerates_compatible_backend_variants() {
        let frames = serde_json::json!([
            {"type": "message_start", "message": {"id": "m", "model": "x"}},
            {"type": "content_block_start", "index": 0, "content_block": null},
            {"type": "content_block_start", "index": 0, "content_block": {"text": ""}},
            {"type": "content_block_start", "content_block": {"type": "tool_use", "id": "t1", "name": "a", "input": {"k": 1}}},
            {"type": "content_block_stop"},
            {"type": "content_block_start", "content_block": {"type": "tool_use", "id": "t2", "name": "b", "input": {}}},
            {"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{}"}},
            {"type": "content_block_stop"},
            {"type": "content_block_start", "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_stop"},
        ]);
        let mut state = StreamState::default();
        let mut calls = Vec::new();
        for frame in frames.as_array().unwrap() {
            let ev: AnthropicStreamEvent = serde_json::from_value(frame.clone()).unwrap();
            state.update(&ev);
            if let Some(chunk) = state.to_chunk(&ev) {
                calls.extend(chunk.delta.tool_calls.unwrap_or_default());
            }
        }
        assert_eq!(
            calls,
            vec![
                serde_json::json!({"index": 0, "id": "t1", "type": "function",
                    "function": {"name": "a", "arguments": "{\"k\":1}"}}),
                serde_json::json!({"index": 1, "id": "t2", "type": "function",
                    "function": {"name": "b", "arguments": ""}}),
                serde_json::json!({"index": 1, "function": {"arguments": "{}"}}),
            ]
        );
    }

    #[test]
    fn stream_thinking_delta_becomes_reasoning_content_chunk() {
        let state = StreamState::default();
        let ev: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}"#,
        )
        .unwrap();
        let chunk = state.to_chunk(&ev).expect("thinking_delta yields a chunk");
        assert_eq!(chunk.delta.reasoning_content.as_deref(), Some("hmm"));
        assert!(chunk.delta.content.is_none());
        let sig: AnthropicStreamEvent = serde_json::from_str(
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"s"}}"#,
        )
        .unwrap();
        let chunk = state
            .to_chunk(&sig)
            .expect("signature_delta yields a chunk");
        assert!(chunk.delta.reasoning_content.is_none());
        assert!(matches!(
            &chunk.delta.reasoning_blocks[..],
            [ReasoningDelta { index: 0, item: ReasoningItem {
                block: ReasoningBlock::Thinking { text, signature: Some(s) }, ..
            }}] if text.is_empty() && s == "s"
        ));
    }

    // ─── #722: cross-provider content-block translation ─────────────

    #[test]
    fn inbound_image_base64_becomes_data_url_image_part() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png", "data": "aGk="
                    }},
                ],
            }],
        });
        let chat = parse_inbound_request(&body).unwrap();
        assert_eq!(chat.messages.len(), 1);
        let blocks = chat.messages[0].content_blocks.as_ref().unwrap();
        assert_eq!(
            blocks[0],
            serde_json::json!({"type": "text", "text": "what is this?"})
        );
        assert_eq!(
            blocks[1],
            serde_json::json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}})
        );
        assert_eq!(chat.messages[0].content_str(), "what is this?");
    }

    #[test]
    fn inbound_image_url_becomes_image_part_and_a_document_a_file_part() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "url", "url": "https://x.example/cat.png"}},
                    {"type": "document", "source": {
                        "type": "base64", "media_type": "application/pdf", "data": "cGRm"
                    }},
                    {"type": "document", "title": "q3.pdf", "source": {
                        "type": "base64", "media_type": "application/pdf", "data": "cGRm"
                    }},
                    {"type": "document", "source": {"type": "url", "url": "https://x.example/r.pdf"}},
                ],
            }],
        });
        let chat = parse_inbound_request(&body).unwrap();
        let blocks = chat.messages[0].content_blocks.as_ref().unwrap();
        assert_eq!(blocks[0]["image_url"]["url"], "https://x.example/cat.png");
        assert_eq!(
            blocks[1],
            serde_json::json!({"type": "file", "file": {
                "file_data": "data:application/pdf;base64,cGRm", "filename": "document.pdf"
            }})
        );
        assert_eq!(blocks[2]["file"]["filename"], "q3.pdf");
        assert_eq!(
            blocks[3],
            serde_json::json!({"type": "file", "file": {
                "file_id": "https://x.example/r.pdf", "filename": "document.pdf"
            }})
        );
    }

    #[test]
    fn inbound_assistant_tool_use_becomes_openai_tool_calls() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [
                {"role": "user", "content": "weather in SF?"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "checking"},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                     "input": {"city": "SF"}},
                ]},
            ],
        });
        let chat = parse_inbound_request(&body).unwrap();
        let assistant = &chat.messages[1];
        assert_eq!(assistant.content_str(), "checking");
        let calls = assistant
            .extra
            .get("tool_calls")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["id"], "toolu_1");
        assert_eq!(calls[0]["type"], "function");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, serde_json::json!({"city": "SF"}));
    }

    #[test]
    fn inbound_pure_tool_use_turn_has_null_content() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [{"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}},
            ]}],
        });
        let chat = parse_inbound_request(&body).unwrap();
        // OpenAI's canonical pure-tool-call history turn is content: null.
        assert_eq!(chat.messages[0].content, None);
        assert!(chat.messages[0].extra.contains_key("tool_calls"));
    }

    #[test]
    fn a_long_tool_name_reads_the_same_in_history_and_definition() {
        let long = "x".repeat(80);
        let body = serde_json::json!({
            "model": "claude",
            "messages": [{"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": long, "input": {}},
            ]}],
            "tools": [{"name": long, "input_schema": {"type": "object"}}],
        });
        let mut chat = parse_inbound_request(&body).unwrap();
        translate_extras_to_openai_shape(&mut chat.extra, MappedEffort::AsWritten);
        let calls = chat.messages[0].extra["tool_calls"].as_array().unwrap();
        assert_eq!(calls[0]["function"]["name"], long);
        assert_eq!(chat.extra["tools"][0]["function"]["name"], long);
    }

    #[test]
    fn inbound_tool_result_becomes_tool_message_before_user_turn() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}},
                ]},
                {"role": "user", "content": [
                    {"type": "text", "text": "and now?"},
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny, 21C"},
                ]},
            ],
        });
        let chat = parse_inbound_request(&body).unwrap();
        // user, assistant(tool_calls), TOOL, user — the tool answer must
        // directly follow the assistant tool_calls turn.
        assert_eq!(chat.messages.len(), 4);
        assert_eq!(chat.messages[2].role, Role::Tool);
        assert_eq!(chat.messages[2].tool_call_id.as_deref(), Some("toolu_1"));
        assert_eq!(chat.messages[2].content_str(), "sunny, 21C");
        assert_eq!(chat.messages[3].role, Role::User);
        assert_eq!(chat.messages[3].content_str(), "and now?");
    }

    /// A `/v1/messages` body with a `cache_control` marker on every block
    /// kind that takes one.
    fn marked_messages_body() -> serde_json::Value {
        let ec = serde_json::json!({"type": "ephemeral"});
        serde_json::json!({
            "model": "claude",
            "max_tokens": 64,
            "system": [
                {"type": "text", "text": "rules"},
                {"type": "text", "text": "context", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            ],
            "tools": [{"name": "lookup", "input_schema": {"type": "object"}, "cache_control": ec}],
            "messages": [
                {"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}, "cache_control": ec},
                    {"type": "text", "text": "look", "cache_control": ec},
                ]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "calling", "cache_control": ec},
                    {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}, "cache_control": ec},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "42", "cache_control": ec},
                    {"type": "text", "text": "and?"},
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_2", "name": "lookup", "input": {}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_2",
                     "content": [{"type": "text", "text": "43", "cache_control": ec}]},
                ]},
            ],
        })
    }

    #[test]
    fn kept_markers_reach_the_claude_body_where_the_caller_put_them() {
        let body = marked_messages_body();
        let mut chat = parse_inbound_request_with(&body, CacheMarkers::Keep).unwrap();
        translate_extras_to_openai_shape_with(
            &mut chat.extra,
            MappedEffort::AsWritten,
            CacheMarkers::Keep,
        );
        let (system, messages) = split_system(&chat).unwrap();
        let wire =
            serde_json::to_value(build_request(&chat, "claude", system, messages, false).unwrap())
                .unwrap();
        let ec = serde_json::json!({"type": "ephemeral"});
        assert_eq!(
            wire["system"],
            serde_json::json!([
                {"type": "text", "text": "rules"},
                {"type": "text", "text": "context", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            ])
        );
        assert_eq!(wire["tools"][0]["cache_control"], ec);
        let m = &wire["messages"];
        assert_eq!(m[0]["content"][0]["type"], "image");
        assert_eq!(m[0]["content"][0]["cache_control"], ec);
        assert_eq!(m[0]["content"][1]["cache_control"], ec);
        assert_eq!(
            m[1]["content"][0],
            serde_json::json!({"type": "text", "text": "calling", "cache_control": ec})
        );
        assert_eq!(m[1]["content"][1]["type"], "tool_use");
        assert_eq!(m[1]["content"][1]["cache_control"], ec);
        assert_eq!(m[2]["content"][0]["type"], "tool_result");
        assert_eq!(m[2]["content"][0]["cache_control"], ec);
        assert!(m[2]["content"][1].get("cache_control").is_none());
        assert_eq!(m[4]["content"][0]["type"], "tool_result");
        assert_eq!(m[4]["content"][0]["cache_control"], ec);
        assert_eq!(
            wire.to_string().matches("cache_control").count(),
            8,
            "{wire}"
        );
    }

    #[test]
    fn dropped_markers_preserve_the_instruction_string() {
        let body = marked_messages_body();
        let plain = parse_inbound_request(&body).unwrap();
        let dropped = parse_inbound_request_with(&body, CacheMarkers::Drop).unwrap();
        let plain = serde_json::to_value(&plain).unwrap();
        assert_eq!(plain, serde_json::to_value(&dropped).unwrap());
        assert!(
            !plain["messages"].to_string().contains("cache_control"),
            "{plain}"
        );
        assert_eq!(plain["messages"][0]["content"], "rules\ncontext");
        assert!(plain["messages"][0].get("content_blocks").is_none());
        let mut extra = dropped.extra.clone();
        translate_extras_to_openai_shape(&mut extra, MappedEffort::AsWritten);
        assert!(!serde_json::Value::Object(extra)
            .to_string()
            .contains("cache_control"));
    }

    #[test]
    fn a_tool_message_marker_lands_on_its_tool_result_block() {
        let mut tool = ChatMessage::user("42".to_string());
        tool.role = Role::Tool;
        tool.tool_call_id = Some("call_1".into());
        tool.content = None;
        tool.content_blocks = Some(vec![
            serde_json::json!({"type": "text", "text": "42", "cache_control": {"type": "ephemeral"}}),
        ]);
        let mut assistant = ChatMessage::assistant(String::new());
        assistant.extra.insert(
            "tool_calls".into(),
            serde_json::json!([{"id": "call_1", "type": "function",
                "function": {"name": "f", "arguments": "{}"}}]),
        );
        let chat = ChatFormat::new(
            "m",
            vec![ChatMessage::user("q".to_string()), assistant, tool],
        );
        let (_, messages) = split_system(&chat).unwrap();
        assert_eq!(
            messages[2].content[0]["cache_control"],
            serde_json::json!({"type": "ephemeral"})
        );
    }

    #[test]
    fn a_message_level_marker_lands_on_the_message_s_last_block() {
        let ec = serde_json::json!({"type": "ephemeral"});
        let mut system = ChatMessage::system("rules".to_string());
        system.extra.insert("cache_control".into(), ec.clone());
        let mut user = ChatMessage::user("q".to_string());
        user.extra.insert("cache_control".into(), ec.clone());
        let mut blank = ChatMessage::user(String::new());
        blank.extra.insert("cache_control".into(), ec.clone());
        let chat = ChatFormat::new("m", vec![system, user, ChatMessage::assistant("a"), blank]);
        let (system, messages) = split_system(&chat).unwrap();
        assert_eq!(
            serde_json::to_value(system).unwrap(),
            serde_json::json!([{"type": "text", "text": "rules", "cache_control": ec}])
        );
        assert_eq!(messages[0].content[0]["cache_control"], ec);
        // A blank text block takes no marker: Anthropic rejects one there.
        assert!(messages[2].content[0].get("cache_control").is_none());
    }

    #[test]
    fn retain_cache_control_fields_filters_every_marker_slot() {
        let full = serde_json::json!({"type": "ephemeral", "ttl": "1h", "scope": "global"});
        let mut body = serde_json::json!({
            "system": [{"type": "text", "text": "s", "cache_control": full}],
            "tools": [{"name": "t", "cache_control": full}],
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "u", "cache_control": full},
                {"type": "tool_result", "tool_use_id": "x", "cache_control": full,
                 "content": [{"type": "text", "text": "r", "cache_control": full}]},
            ]}],
        });
        retain_cache_control_fields(&mut body, |k| matches!(k, "type" | "ttl"));
        let text = body.to_string();
        assert_eq!(text.matches("\"ttl\":\"1h\"").count(), 5, "{text}");
        assert!(!text.contains("scope"), "{text}");
    }

    #[test]
    fn inbound_tool_result_single_text_block_collapses_to_string() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1",
                 "content": [{"type": "text", "text": "42"}]},
            ]}],
        });
        let chat = parse_inbound_request(&body).unwrap();
        assert_eq!(chat.messages.len(), 1);
        assert_eq!(chat.messages[0].role, Role::Tool);
        assert_eq!(chat.messages[0].content_str(), "42");
        assert!(chat.messages[0].content_blocks.is_none());
    }

    #[test]
    fn inbound_tool_result_with_media_keeps_it_beside_its_text() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    {"type": "text", "text": "screenshot:"},
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png", "data": "aWc="
                    }},
                    {"type": "document", "source": {
                        "type": "url", "url": "https://example.com/a.pdf"
                    }},
                ]},
            ]}],
        });
        let chat = parse_inbound_request(&body).unwrap();
        let tool_msg = &chat.messages[0];
        assert_eq!(tool_msg.role, Role::Tool);
        assert_eq!(tool_msg.content_str(), "screenshot:");
        assert_eq!(
            tool_msg.content_blocks.as_deref(),
            Some(
                [
                    serde_json::json!({"type": "text", "text": "screenshot:"}),
                    serde_json::json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,aWc="}}),
                    serde_json::json!({"type": "file", "file": {
                        "file_id": "https://example.com/a.pdf", "filename": "document.pdf"
                    }}),
                ]
                .as_slice()
            )
        );
    }

    #[test]
    fn inbound_thinking_blocks_replay_as_reasoning_content() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [{"role": "assistant", "content": [
                {"type": "thinking", "thinking": "first chain", "signature": "sig"},
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "thinking", "thinking": "second chain", "signature": "sig"},
                {"type": "text", "text": "answer"},
                {"type": "tool_use", "id": "t1", "name": "search", "input": {}},
            ]}],
        });
        let chat = parse_inbound_request(&body).unwrap();
        let msg = serde_json::to_value(&chat.messages[0]).unwrap();
        assert_eq!(msg["content"], "answer");
        assert_eq!(msg["reasoning_content"], "first chain\nsecond chain");
        assert_eq!(msg["tool_calls"][0]["id"], "t1");
        // Neither the signatures nor the redacted ciphertext travel.
        let wire = msg.to_string();
        assert!(!wire.contains("sig"), "{wire}");
        assert!(!wire.contains("opaque"), "{wire}");
    }

    /// A tool-call turn whose only other block is its thinking keeps the
    /// pure-tool-call `content: null` shape beside its reasoning, and a turn
    /// without thinking carries no `reasoning_content` key at all.
    #[test]
    fn inbound_reasoning_content_only_when_thinking_text_exists() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "call it", "signature": "sig"},
                    {"type": "tool_use", "id": "t1", "name": "search", "input": {}},
                ]},
                {"role": "assistant", "content": [
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "text", "text": "plain"},
                ]},
            ],
        });
        let chat = parse_inbound_request(&body).unwrap();
        assert!(chat.messages[0].content.is_none());
        assert_eq!(chat.messages[0].extra["reasoning_content"], "call it");
        assert!(!chat.messages[1].extra.contains_key("reasoning_content"));
    }

    /// The scan parse is the other half of the pair above: the same body
    /// that dispatches its thinking as reasoning must SCAN it as text, or a
    /// caller can park a payload in a replayed `thinking` block and reach
    /// the model past a deny-list the same text trips in `content`.
    #[test]
    fn scan_parse_reads_thinking_text_as_turn_text() {
        let body = serde_json::json!({
            "model": "claude",
            "messages": [{"role": "assistant", "content": [
                {"type": "thinking", "thinking": "secret chain", "signature": "sig"},
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "text", "text": "answer"},
            ]}],
        });
        let scan = parse_inbound_request_for_scan(&body).unwrap();
        assert_eq!(scan.messages[0].content_str(), "secret chainanswer");

        // …while the dispatch parse carries it as reasoning, never as text,
        // and the scan parse does not count it twice.
        let dispatch = parse_inbound_request(&body).unwrap();
        assert_eq!(dispatch.messages[0].content_str(), "answer");
        assert_eq!(
            dispatch.messages[0].extra["reasoning_content"],
            "secret chain"
        );
        assert!(!scan.messages[0].extra.contains_key("reasoning_content"));
    }

    /// The two parses differ ONLY on thinking blocks. Anything else that
    /// diverged would mean the guardrail chain screened a request the
    /// gateway did not actually dispatch.
    #[test]
    fn scan_and_dispatch_parses_agree_on_a_body_without_thinking() {
        let body = serde_json::json!({
            "model": "claude",
            "system": "be terse",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "look it up"},
                    {"type": "tool_result", "tool_use_id": "t1", "content": "42"},
                ]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "answer"},
                    {"type": "tool_use", "id": "t2", "name": "search", "input": {"q": "x"}},
                ]},
            ],
        });
        assert_eq!(
            serde_json::to_value(parse_inbound_request_for_scan(&body).unwrap()).unwrap(),
            serde_json::to_value(parse_inbound_request(&body).unwrap()).unwrap(),
        );
    }

    // ── structured outputs: chat `response_format` → Anthropic ────────

    /// A `response_format` asking for a schema, the shape both a chat
    /// caller and the `/v1/responses` translation of `text.format` send.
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
        })
    }

    fn request_with_response_format(response_format: serde_json::Value) -> ChatFormat {
        let mut req = ChatFormat::new("m", vec![ChatMessage::user("who are you")]);
        req.extra.insert("response_format".into(), response_format);
        req
    }

    fn build<'a>(req: &'a ChatFormat, upstream_model: &'a str) -> AnthropicRequest<'a> {
        let (system, messages) = split_system(req).unwrap();
        build_request(req, upstream_model, system, messages, false).unwrap()
    }

    #[test]
    fn every_model_takes_the_native_structured_output_field() {
        let req = request_with_response_format(json_schema_format(person_schema()));
        for model in [
            "claude-sonnet-4-5",
            "claude-3-5-haiku-20241022",
            "claude-sonnet-4-20250514",
            "glm-4.5",
            "deepseek-chat",
        ] {
            let built = build(&req, model);
            assert_eq!(
                built.extra["output_config"]["format"]["type"], "json_schema",
                "{model}"
            );
            assert!(built.tools.is_none(), "{model}");
            assert!(built.tool_choice.is_none(), "{model}");
        }
    }

    #[test]
    fn native_path_emits_output_config_format_and_closes_the_schema() {
        let req = request_with_response_format(json_schema_format(person_schema()));
        let built = build(&req, "claude-sonnet-4-5");
        let format = &built.extra["output_config"]["format"];
        assert_eq!(format["type"], "json_schema");
        // Every object in the schema, nested ones included, is closed —
        // Anthropic rejects an open object.
        assert_eq!(format["schema"]["additionalProperties"], false);
        assert_eq!(
            format["schema"]["properties"]["pet"]["additionalProperties"],
            false
        );
        // The OpenAI spelling never reaches the body, and the native
        // path adds no tool.
        assert!(!built.extra.contains_key("response_format"));
        assert!(built.tools.is_none());
        assert!(built.tool_choice.is_none());
    }

    #[test]
    fn an_optional_property_stays_optional() {
        // Anthropic lists `required` as an ordinary JSON Schema keyword
        // and documents optional properties explicitly, so a caller's
        // optional field must not be promoted to mandatory the way
        // OpenAI strict mode promotes it.
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"name": {"type": "string"}, "nickname": {"type": "string"}},
            "required": ["name"],
        });
        let req = request_with_response_format(json_schema_format(schema));

        let native = build(&req, "claude-sonnet-4-5");
        assert_eq!(
            native.extra["output_config"]["format"]["schema"]["required"],
            serde_json::json!(["name"])
        );
        assert_eq!(
            native.extra["output_config"]["format"]["schema"]["additionalProperties"],
            false
        );
    }

    #[test]
    fn constraints_anthropic_rejects_move_into_the_description() {
        // Anthropic compiles the schema into a decoding grammar and 400s
        // on any keyword outside its documented subset, so a schema a
        // generator produced from typed models would fail outright. The
        // constraints are stated to the model instead.
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "full name", "maxLength": 20},
                "age": {"type": "integer", "minimum": 1},
            },
        });
        let req = request_with_response_format(json_schema_format(schema));

        for model in ["claude-sonnet-4-5", "claude-3-5-haiku-20241022"] {
            let built = build(&req, model);
            let sent = built.extra["output_config"]["format"]["schema"].clone();
            assert!(
                sent["properties"]["name"].get("maxLength").is_none(),
                "{model}: maxLength must not reach the wire"
            );
            assert_eq!(
                sent["properties"]["name"]["description"], "full name (maxLength: 20)",
                "{model}"
            );
            assert!(
                sent["properties"]["age"].get("minimum").is_none(),
                "{model}"
            );
            assert_eq!(sent["properties"]["age"]["description"], "minimum: 1");
        }
    }

    #[test]
    fn native_format_merges_beside_a_translated_effort() {
        // `output_config` is a shared carrier: the format must land
        // beside the effort `reasoning_effort` translates into, not
        // replace it.
        let mut req = request_with_response_format(json_schema_format(person_schema()));
        req.extra.insert("reasoning_effort".into(), "high".into());
        let built = build(&req, "claude-opus-4-7");
        assert_eq!(built.extra["output_config"]["effort"], "high");
        assert_eq!(
            built.extra["output_config"]["format"]["type"],
            "json_schema"
        );
    }

    #[test]
    fn native_format_yields_to_one_the_caller_sent_natively() {
        let mut req = request_with_response_format(json_schema_format(person_schema()));
        req.extra.insert(
            "output_config".into(),
            serde_json::json!({"format": {"type": "json_schema", "schema": {"type": "string"}}}),
        );
        let built = build(&req, "claude-sonnet-4-5");
        assert_eq!(
            built.extra["output_config"]["format"]["schema"],
            serde_json::json!({"type": "string"})
        );
    }

    #[test]
    fn json_object_without_a_schema_emits_nothing() {
        // Anthropic's JSON control is schema-driven, so a schemaless `json_object` has nothing to translate into. It
        // is still consumed — forwarding it would 400 upstream.
        for model in ["claude-sonnet-4-5", "claude-3-5-haiku-20241022"] {
            let req = request_with_response_format(serde_json::json!({"type": "json_object"}));
            let built = build(&req, model);
            assert!(!built.extra.contains_key("response_format"));
            assert!(!built.extra.contains_key("output_config"));
            assert!(built.tools.is_none());
            assert!(built.tool_choice.is_none());
        }
    }
}
