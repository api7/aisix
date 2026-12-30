//! Provider-agnostic chat request / response types.
//!
//! The gateway normalises every client request into a [`ChatFormat`] and
//! hands it to whichever [`crate::bridge::Bridge`] implementation matches
//! the target provider. The response shape (either a full [`ChatResponse`]
//! or a stream of [`ChatChunk`]s) is symmetric: providers emit the normalised
//! form and the proxy layer re-encodes into whatever the client expects
//! (defaulting to OpenAI-compatible JSON).
//!
//! These types are deliberately a superset of OpenAI's shape because that
//! is the most permissive of the four providers we're targeting; fields
//! that don't map cleanly to a specific upstream become the provider's
//! responsibility to drop or translate.

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use serde_json::Value;

use crate::reasoning_state::{ReasoningDelta, ReasoningItem};

/// Role of a chat message. Provider bridges are responsible for preserving
/// roles that their upstream accepts and translating the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
    /// The deprecated function-calling result turn (`role: "function"`,
    /// with `name` and `content`). OpenAI-wire upstreams receive it as is;
    /// every other bridge sees it as a `tool` result through
    /// [`crate::tool_calls::legacy_functions_as_tools`].
    Function,
}

impl Role {
    /// Whether the message is an instruction from the application rather
    /// than a conversation turn. `developer` is OpenAI's newer spelling of
    /// `system`, so anything that treats system messages specially must
    /// treat developer messages the same way.
    pub fn is_instruction(self) -> bool {
        matches!(self, Role::System | Role::Developer)
    }
}

/// One element of the OpenAI-shape `messages` array.
///
/// `deny_unknown_fields` is intentionally NOT applied here — OpenAI ships
/// new message-level fields regularly (`tool_calls` on assistant messages,
/// `refusal` since 2024-08, `audio` for the realtime/4o audio models) and
/// the standard OpenAI SDKs include them whenever they replay
/// conversation history. Rejecting them at the gateway breaks every user
/// that has had a tool round-trip in the conversation. Unknown fields
/// land in [`Self::extra`] via `flatten` so providers that care
/// (currently the OpenAI bridge) can forward them verbatim.
///
/// `content` accepts three wire shapes per
/// <https://platform.openai.com/docs/api-reference/chat/create>:
///   * a string (the common case);
///   * JSON `null` (OpenAI's assistant-with-tool_calls history shape);
///   * an array of typed content blocks
///     (`[{type: "text", text}, {type: "image_url", image_url: {url}}]` —
///     used by vision/multimodal callers).
///
/// We split the array form across two fields, and store its text once:
///   * [`Self::content`] holds the string of the non-array shapes (`None`
///     for `null`). For the array shape it is `None`: the text is that of
///     the text blocks ([`blocks_text`]), derived on read by
///     [`Self::text`] / [`Self::content_str`] and emitted as `content` on
///     serialization, so a request carrying megabytes of text blocks does
///     not hold them twice. Read text through those accessors, never the
///     field. A bridge that builds its own request shape (Anthropic,
///     Gemini, Bedrock) translates the blocks through
///     [`crate::content_part`] instead of reading this text, so a non-text
///     part is converted or refused, never silently dropped.
///   * [`Self::content_blocks`] holds the **raw array** verbatim when
///     the caller sent the typed-block form. Bridges that DO support
///     content blocks (the OpenAI-compat bridge) forward this verbatim
///     to the upstream so vision input reaches OpenAI / Gemini /
///     DeepSeek upstreams unchanged.
#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "ChatMessageRaw")]
pub struct ChatMessage {
    pub role: Role,
    /// Assistant/text content. `Option<String>` (not `String`) so the
    /// OpenAI `string | null` shape round-trips faithfully: a `tool_calls`
    /// response upstream returns `content: null` and we must surface
    /// exactly `null` to the SDK caller, not `""` (#395). On the request
    /// path callers always send a string; `None` arises on the
    /// response-projection path, for an inbound `content: null` from a
    /// history-replay assistant message, and whenever the text is derived
    /// from [`Self::content_blocks`] (see the type docs).
    pub content: Option<String>,
    /// Raw content-block array when the caller sent
    /// `content: [{type, ...}, ...]`. `None` for the bare-string and
    /// `null` content shapes. Bridges that support content blocks
    /// (the OpenAI-compat bridge) forward this verbatim to upstream.
    /// The Anthropic /v1/messages inbound parse translates its own
    /// block types INTO this OpenAI-shaped array (#722); bridges that
    /// don't understand blocks consult only `content` (concatenated
    /// text).
    pub content_blocks: Option<Vec<Value>>,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
    /// Forward-compatible bag for OpenAI message fields the gateway
    /// doesn't model directly: `tool_calls`, `refusal`, `audio`, plus
    /// any future additions. Round-tripped verbatim so OpenAI
    /// conversation history replay works through the proxy without a
    /// schema bump every time OpenAI ships a new field.
    pub extra: serde_json::Map<String, serde_json::Value>,
    /// The upstream's reasoning-continuity state for this turn, in order
    /// (see [`crate::reasoning_state`]). A client's `thinking_blocks` lands
    /// here on parse. Not serialized with the message — it is never
    /// forwarded as a field, captured or exported; only the response cache
    /// keeps it ([`ChatResponse`]).
    pub reasoning_blocks: Vec<ReasoningItem>,
}

/// Serialized with the text a block-array message derives written out as
/// `content`, exactly as when it was stored beside the blocks.
impl Serialize for ChatMessage {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Wire<'a> {
            role: Role,
            #[serde(skip_serializing_if = "Option::is_none")]
            content: Option<std::borrow::Cow<'a, str>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            content_blocks: &'a Option<Vec<Value>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            name: &'a Option<String>,
            #[serde(skip_serializing_if = "Option::is_none")]
            tool_call_id: &'a Option<String>,
            #[serde(skip_serializing_if = "serde_json::Map::is_empty", flatten)]
            extra: &'a serde_json::Map<String, serde_json::Value>,
        }
        Wire {
            role: self.role,
            content: self.text(),
            content_blocks: &self.content_blocks,
            name: &self.name,
            tool_call_id: &self.tool_call_id,
            extra: &self.extra,
        }
        .serialize(serializer)
    }
}

/// Wire-shape mirror for [`ChatMessage`]. The `content` field accepts
/// string OR null OR array per OpenAI's documented shape; we
/// deserialize through this struct and split into the `(text, blocks)`
/// pair on the way to [`ChatMessage`].
///
/// `content_blocks` is the gateway's own field: [`ChatMessage`]'s
/// `Serialize` writes it, and only the response cache reads it back
/// ([`cached_message`]). One a client sends is discarded here, so a
/// message has a single content and the field reaches no upstream.
#[derive(Debug, Deserialize)]
struct ChatMessageRaw {
    role: Role,
    #[serde(default)]
    content: Value,
    #[serde(default, rename = "content_blocks")]
    _content_blocks: serde::de::IgnoredAny,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default, flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}

/// A [`ChatFormat`], and its messages, read in one pass.
///
/// The derived `Deserialize` holds the fields it has no name for, such as
/// `tools` and `tool_calls`, in a tree of serde's own until it has seen all
/// the others, and builds their `Value`s from it afterwards. These visitors
/// read them as `Value`s at once. What the derived code refuses they refuse
/// too, but not in its words: see [`ChatFormat::read`].
struct ReadChat;
struct ReadMessage(ChatMessage);
#[derive(Deserialize)]
struct Key<'a>(#[serde(borrow)] std::borrow::Cow<'a, str>);

/// Set a field that a request may name once.
fn set_once<T, E: serde::de::Error>(slot: &mut Option<T>, value: T) -> Result<(), E> {
    match slot.replace(value) {
        None => Ok(()),
        Some(_) => Err(E::custom("a field is there twice")),
    }
}

impl<'de> serde::de::Visitor<'de> for ReadChat {
    type Value = ChatFormat;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a chat request")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<ChatFormat, A::Error> {
        let (mut model, mut messages) = (None::<String>, None::<Vec<ReadMessage>>);
        let (mut temperature, mut top_p) = (None, None);
        let (mut max_tokens, mut stream) = (None, None);
        let mut extra = serde_json::Map::new();
        while let Some(Key(key)) = map.next_key()? {
            match &*key {
                "model" => set_once(&mut model, map.next_value()?)?,
                "messages" => set_once(&mut messages, map.next_value()?)?,
                "temperature" => set_once(&mut temperature, map.next_value()?)?,
                "top_p" => set_once(&mut top_p, map.next_value()?)?,
                "max_tokens" => set_once(&mut max_tokens, map.next_value()?)?,
                "stream" => set_once(&mut stream, map.next_value()?)?,
                _ => {
                    extra.insert(key.into_owned(), map.next_value()?);
                }
            }
        }
        let missing = || serde::de::Error::custom("a field is missing");
        let messages = messages.ok_or_else(missing)?;
        // Each field by name, not `..ChatFormat::new(..)`: one that is added
        // to `ChatFormat` must not compile until it is read here as well.
        Ok(ChatFormat {
            model: model.ok_or_else(missing)?,
            messages: messages.into_iter().map(|ReadMessage(m)| m).collect(),
            temperature: temperature.flatten(),
            top_p: top_p.flatten(),
            max_tokens: max_tokens.flatten(),
            stream: stream.flatten(),
            extra,
            gateway_strict_schema: false,
            top_k: None,
            thinking_budget_tokens: None,
            thoughts_requested: false,
            translated_from_other_api: false,
            tool_output_turns: Vec::new(),
            failed_tool_results: Vec::new(),
            responses_store: None,
            responses_reasoning_summary: None,
            raw: None,
        })
    }
}

impl<'de> Deserialize<'de> for ReadMessage {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Fields;
        impl<'de> serde::de::Visitor<'de> for Fields {
            type Value = ChatMessageRaw;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a chat message")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<ChatMessageRaw, A::Error> {
                let (mut role, mut content, mut content_blocks) = (None, None, None);
                let (mut name, mut tool_call_id) = (None, None);
                let mut extra = serde_json::Map::new();
                while let Some(Key(key)) = map.next_key()? {
                    match &*key {
                        "role" => set_once(&mut role, map.next_value()?)?,
                        "content" => set_once(&mut content, map.next_value()?)?,
                        "content_blocks" => set_once(&mut content_blocks, map.next_value()?)?,
                        "name" => set_once(&mut name, map.next_value()?)?,
                        "tool_call_id" => set_once(&mut tool_call_id, map.next_value()?)?,
                        _ => {
                            extra.insert(key.into_owned(), map.next_value()?);
                        }
                    }
                }
                Ok(ChatMessageRaw {
                    role: role.ok_or_else(|| serde::de::Error::custom("a field is missing"))?,
                    content: content.unwrap_or_default(),
                    _content_blocks: content_blocks.unwrap_or_default(),
                    name: name.flatten(),
                    tool_call_id: tool_call_id.flatten(),
                    extra,
                })
            }
        }
        let raw = deserializer.deserialize_map(Fields)?;
        let message = raw.try_into().map_err(serde::de::Error::custom)?;
        Ok(Self(message))
    }
}

impl TryFrom<ChatMessageRaw> for ChatMessage {
    type Error = String;

    fn try_from(raw: ChatMessageRaw) -> Result<Self, Self::Error> {
        let (content, content_blocks) = split_content(raw.content)?;
        let mut extra = raw.extra;
        // A replayed `thinking_blocks` is the gateway's to restore, never a
        // field forwarded as sent.
        let reasoning_blocks = extra
            .shift_remove("thinking_blocks")
            .filter(|_| raw.role == Role::Assistant)
            .map(|v| crate::reasoning_state::from_thinking_blocks(&v))
            .unwrap_or_default();
        Ok(Self {
            role: raw.role,
            content,
            content_blocks,
            name: raw.name,
            tool_call_id: raw.tool_call_id,
            extra,
            reasoning_blocks,
        })
    }
}

/// How the text blocks of one message become one string. Every place that
/// flattens blocks joins them through this, so the text a message derives
/// from its blocks is the same wherever it is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextJoin {
    /// One passage in pieces, run together: an assistant answer, which a
    /// cited one splits in the middle of a sentence.
    Continuous,
    /// Separate passages, a line apart: user and system content, and tool
    /// results.
    Lines,
}

impl TextJoin {
    pub fn of(role: Role) -> Self {
        match role {
            Role::Assistant => Self::Continuous,
            _ => Self::Lines,
        }
    }

    /// Append one block's text to `out`. An empty one adds nothing.
    pub fn push(self, out: &mut String, text: &str) {
        if self == Self::Lines && !out.is_empty() && !text.is_empty() {
            out.push('\n');
        }
        out.push_str(text);
    }
}

/// The text of a content-block array: the `text` of every `text` block.
pub fn blocks_text(blocks: &[Value], join: TextJoin) -> String {
    let mut out = String::new();
    for text in blocks
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|b| b.get("text").and_then(Value::as_str))
    {
        join.push(&mut out, text);
    }
    out
}

/// One text slot of a reasoning content part, and whether a non-empty
/// `signature` covers it. A signed slot must reach the upstream
/// byte-identical, so it may be judged but never rewritten.
pub struct ReasoningSlot<T> {
    pub text: T,
    pub signed: bool,
}

fn is_signed(v: &Value) -> bool {
    v.get("signature")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty())
}

/// Where a reasoning content part keeps its text, by shape:
/// Mistral's `{type: "thinking", thinking: [{type: "text", text}],
/// signature?}` and Databricks' `{type: "reasoning", summary:
/// [{type: "summary_text", text, signature?}]}` hold entries; an
/// Anthropic-shaped `{type: "thinking", thinking: "<text>", signature?}`
/// holds the text itself.
enum ReasoningShape {
    Entries(&'static str),
    Text,
}

fn reasoning_shape(part: &Value) -> Option<ReasoningShape> {
    let key = match part.get("type").and_then(Value::as_str)? {
        "thinking" => "thinking",
        "reasoning" => "summary",
        _ => return None,
    };
    match part.get(key)? {
        Value::Array(_) => Some(ReasoningShape::Entries(key)),
        Value::String(_) if key == "thinking" => Some(ReasoningShape::Text),
        _ => None,
    }
}

/// Any entry with a string `text`, whatever its `type`: the whole part is
/// forwarded verbatim, so an entry type this list did not name would
/// otherwise carry text past the scan.
fn is_reasoning_entry(entry: &Value) -> bool {
    entry.get("text").is_some_and(Value::is_string)
}

/// Whether `part` is a reasoning content part (see [`reasoning_part_slots`]).
pub fn is_reasoning_part(part: &Value) -> bool {
    reasoning_shape(part).is_some()
}

/// The `text` of a content part that is not a reasoning part, whatever its
/// `type`: `text`, and the Responses spellings `input_text` and
/// `output_text`, which some upstreams read here too.
pub fn text_part_slot(part: &Value) -> Option<&str> {
    part.get("text")
        .and_then(Value::as_str)
        .filter(|_| !is_reasoning_part(part))
}

/// The text slots of one reasoning content part, empty for any other
/// part. The single parser of these shapes: every reader of replayed or
/// generated reasoning parts goes through this or its `_mut` twin.
pub fn reasoning_part_slots(part: &Value) -> Vec<ReasoningSlot<&str>> {
    let part_signed = is_signed(part);
    match reasoning_shape(part) {
        None => Vec::new(),
        Some(ReasoningShape::Text) => part["thinking"]
            .as_str()
            .map(|text| ReasoningSlot {
                text,
                signed: part_signed,
            })
            .into_iter()
            .collect(),
        Some(ReasoningShape::Entries(key)) => part[key]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|e| is_reasoning_entry(e))
            .filter_map(|e| {
                Some(ReasoningSlot {
                    text: e.get("text")?.as_str()?,
                    signed: part_signed || is_signed(e),
                })
            })
            .collect(),
    }
}

/// [`reasoning_part_slots`] with each `text` value borrowed mutably.
pub fn reasoning_part_slots_mut(part: &mut Value) -> Vec<ReasoningSlot<&mut Value>> {
    let part_signed = is_signed(part);
    match reasoning_shape(part) {
        None => Vec::new(),
        Some(ReasoningShape::Text) => part
            .get_mut("thinking")
            .map(|text| ReasoningSlot {
                text,
                signed: part_signed,
            })
            .into_iter()
            .collect(),
        Some(ReasoningShape::Entries(key)) => part[key]
            .as_array_mut()
            .into_iter()
            .flatten()
            .filter(|e| is_reasoning_entry(e))
            .filter_map(|e| {
                let signed = part_signed || is_signed(e);
                Some(ReasoningSlot {
                    text: e.get_mut("text")?,
                    signed,
                })
            })
            .collect(),
    }
}

/// The concatenated text of one reasoning content part, `None` when it is
/// not one or carries no text.
pub fn reasoning_part_text(part: &Value) -> Option<String> {
    let text: String = reasoning_part_slots(part)
        .into_iter()
        .map(|s| s.text)
        .collect();
    (!text.is_empty()).then_some(text)
}

/// Split a wire-form `content` value into the gateway's
/// `(extracted_text, raw_blocks)` representation:
///   * String → (Some(string), None)
///   * null → (None, None) — OpenAI's assistant-with-tool_calls history
///     shape per <https://platform.openai.com/docs/api-reference/chat/create>.
///     Preserved as `None` so it round-trips back to `null` (#395).
///   * Array → (None, Some(raw array)) — vision / multimodal input.
///   * Anything else is not a `content` any OpenAI role takes, and is
///     refused rather than read as absent text.
fn split_content(v: Value) -> Result<(Option<String>, Option<Vec<Value>>), String> {
    match v {
        Value::String(s) => Ok((Some(s), None)),
        Value::Null => Ok((None, None)),
        // The text is derived from the blocks on read.
        Value::Array(blocks) => Ok((None, Some(blocks))),
        _ => Err("`content` must be a string, an array of content parts, or null".into()),
    }
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: Some(content.into()),
            content_blocks: None,
            name: None,
            tool_call_id: None,
            extra: serde_json::Map::new(),
            reasoning_blocks: Vec::new(),
        }
    }

    pub fn developer(content: impl Into<String>) -> Self {
        Self {
            role: Role::Developer,
            content: Some(content.into()),
            content_blocks: None,
            name: None,
            tool_call_id: None,
            extra: serde_json::Map::new(),
            reasoning_blocks: Vec::new(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: Some(content.into()),
            content_blocks: None,
            name: None,
            tool_call_id: None,
            extra: serde_json::Map::new(),
            reasoning_blocks: Vec::new(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: Some(content.into()),
            content_blocks: None,
            name: None,
            tool_call_id: None,
            extra: serde_json::Map::new(),
            reasoning_blocks: Vec::new(),
        }
    }

    /// A tool RESULT the caller replays. `tool_call_id` is left unset:
    /// the constructor exists for the scan-side views (`ChatFormat`s built
    /// only to be handed to the guardrail chain), which read role and text
    /// and never dispatch. A message built for dispatch must set the id
    /// itself — OpenAI rejects a `role: "tool"` message without one.
    pub fn tool(content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: Some(content.into()),
            content_blocks: None,
            name: None,
            tool_call_id: None,
            extra: serde_json::Map::new(),
            reasoning_blocks: Vec::new(),
        }
    }

    /// The message text: the stored string, else the text of the content
    /// blocks, else `None` (`content: null`).
    pub fn text(&self) -> Option<std::borrow::Cow<'_, str>> {
        match (&self.content, &self.content_blocks) {
            (Some(text), _) => Some(std::borrow::Cow::Borrowed(text)),
            (None, Some(blocks)) => Some(std::borrow::Cow::Owned(blocks_text(
                blocks,
                TextJoin::of(self.role),
            ))),
            (None, None) => None,
        }
    }

    /// The message text, treating absent (`null`) content as `""`. Use this
    /// for bridges/guardrails that need a plain string and for which the
    /// string-vs-null distinction is irrelevant.
    pub fn content_str(&self) -> std::borrow::Cow<'_, str> {
        self.text().unwrap_or(std::borrow::Cow::Borrowed(""))
    }

    /// The upstream's chain-of-thought: the `reasoning_content` slot, else
    /// the reasoning parts of an array `content` (see
    /// [`reasoning_part_slots`]). Every reader of an answer's reasoning goes through this.
    pub fn reasoning_text(&self) -> Option<std::borrow::Cow<'_, str>> {
        if let Some(text) = self
            .extra
            .get("reasoning_content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            return Some(std::borrow::Cow::Borrowed(text));
        }
        let text: String = self
            .content_blocks
            .iter()
            .flatten()
            .filter_map(reasoning_part_text)
            .collect();
        (!text.is_empty()).then_some(std::borrow::Cow::Owned(text))
    }

    /// Stop storing `content` when it is exactly the text the content
    /// blocks derive, so the text is held once. A `content` that says
    /// something else is kept as it is.
    pub fn drop_derived_content(&mut self) {
        if let (Some(text), Some(blocks)) = (&self.content, &self.content_blocks) {
            if *text == blocks_text(blocks, TextJoin::of(self.role)) {
                self.content = None;
            }
        }
    }

    /// What an assistant turn says, for a wire whose assistant turns hold
    /// text only: its text, or the refusal it gave instead. `None` when it
    /// says nothing but whitespace.
    pub fn answer_text(&self) -> Option<std::borrow::Cow<'_, str>> {
        let said = |text: &str| !text.trim().is_empty();
        self.text().filter(|text| said(text)).or_else(|| {
            let field = self.extra.get("refusal").and_then(Value::as_str);
            let parts = self.content_blocks.iter().flatten().filter_map(|part| {
                (part.get("type").and_then(Value::as_str) == Some("refusal"))
                    .then(|| part.get("refusal").and_then(Value::as_str))?
            });
            field
                .into_iter()
                .chain(parts)
                .find(|text| said(text))
                .map(std::borrow::Cow::Borrowed)
        })
    }

    /// An assistant turn with nothing to say on a wire whose assistant
    /// turns hold text and tool calls: no [`Self::answer_text`] and no tool
    /// call. A client replays one for a turn that ended empty, or for an
    /// earlier chain-of-thought that no answer followed (the
    /// `/v1/responses` bridge builds it from such a `reasoning` item). A
    /// bridge with no slot for what else the turn holds must skip it rather
    /// than render an empty assistant turn, which those upstreams reject.
    pub fn is_silent_turn(&self) -> bool {
        matches!(self.role, Role::Assistant)
            && self.answer_text().is_none()
            && self
                .extra
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_none_or(Vec::is_empty)
    }
}

/// Normalised chat completion request.
///
/// `model` is the **public-facing** name from the Admin API (e.g.
/// `"my-gpt4"`), not the upstream model id. The gateway resolves this to
/// an `aisix_core::Model` before calling a Bridge; the Bridge receives
/// only the resolved [`crate::bridge::BridgeContext`] and translates the
/// `ChatFormat` to the provider's own request shape.
///
/// Unknown top-level fields are **not** rejected — OpenAI's API adds
/// params regularly (e.g. `top_k`, `seed`, `presence_penalty`), and each
/// Bridge is responsible for forwarding or ignoring them. Extras land in
/// the `extra` map via `#[serde(flatten)]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatFormat {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    /// `f64`, so the caller's decimal reaches the upstream as written
    /// (`0.7`, not `0.699999988`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    /// Free-form extra fields the client sent. We don't strip unknown
    /// params at the gateway — each Bridge decides what to forward.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty", flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
    /// The gateway itself set `response_format.json_schema.strict` while
    /// translating another protocol's structured-output request, so the
    /// OpenAI edge owes the schema the closing strict mode demands. A
    /// `strict` the caller sent is theirs, and its schema goes out as
    /// written.
    #[serde(skip)]
    pub gateway_strict_schema: bool,
    /// `top_k` from a `/v1/messages` caller. The OpenAI wire has no such
    /// parameter, so it never rides `extra`; a bridge whose target takes a
    /// top-k slot writes it there (Claude `top_k`, Converse Claude / Nova,
    /// Gemini `topK`) and every other bridge leaves it unsent.
    #[serde(skip)]
    pub top_k: Option<u64>,
    /// The exact `thinking.budget_tokens` of a `/v1/messages` caller whose
    /// thinking is `enabled`. `extra.reasoning_effort` still carries the
    /// tier bucketed from it, for targets that take only a tier; Claude's
    /// `thinking.budget_tokens` takes this exact budget instead of mapping
    /// the tier back to one.
    #[serde(skip)]
    pub thinking_budget_tokens: Option<u64>,
    /// Whether the caller's own request asked to see the model's thoughts,
    /// decided by each inbound protocol before `effort_mapping` runs. Unlike
    /// `extra.reasoning_effort`, which an operator's mapping or a
    /// `/v1/messages` caller's `output_config.effort` can also write, it says
    /// who asked, for a target that returns thoughts only on request.
    #[serde(skip)]
    pub thoughts_requested: bool,
    /// The gateway decoded this request from another API protocol.
    #[serde(skip)]
    pub translated_from_other_api: bool,
    /// Indices of the user messages that carry a tool output answering no
    /// call, which no chat protocol has another place for. The caller did
    /// not write them as its question: whatever looks for the user's turn
    /// leaves them out.
    #[serde(skip)]
    pub tool_output_turns: Vec<usize>,
    /// Indices of the `tool` messages whose tool failed (`is_error` on a
    /// `/v1/messages` tool result), which Chat has no field for.
    #[serde(skip)]
    pub failed_tool_results: Vec<usize>,
    /// The `store` a `/v1/responses` caller set, kept off the chat wire.
    /// Only a Responses-API chat upstream sends it; Chat has no `store`
    /// with that meaning, so every other bridge ignores it.
    #[serde(skip)]
    pub responses_store: Option<bool>,
    /// The `reasoning.summary` a `/v1/responses` caller set, kept off the
    /// chat wire the same way; only a Responses-API chat upstream sends it.
    #[serde(skip)]
    pub responses_reasoning_summary: Option<serde_json::Value>,
    /// The bytes of the request, when nothing needs its content. `messages`
    /// and `tools` are placeholders then, and the bridge sends these bytes.
    #[serde(skip)]
    pub raw: Option<std::sync::Arc<crate::raw_request::RawRequest>>,
}

/// Whether a `reasoning_effort` or `reasoning.effort` value, as the caller
/// sent it, asks for thinking.
pub fn effort_asks_for_thoughts(effort: Option<&Value>) -> bool {
    effort
        .and_then(Value::as_str)
        .is_some_and(|effort| !matches!(effort, "" | "none"))
}

impl ChatFormat {
    pub fn new(model: impl Into<String>, messages: Vec<ChatMessage>) -> Self {
        Self {
            model: model.into(),
            messages,
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            extra: serde_json::Map::new(),
            gateway_strict_schema: false,
            top_k: None,
            thinking_budget_tokens: None,
            thoughts_requested: false,
            translated_from_other_api: false,
            tool_output_turns: Vec::new(),
            failed_tool_results: Vec::new(),
            responses_store: None,
            responses_reasoning_summary: None,
            raw: None,
        }
    }

    /// The request a JSON text begins with, as `Deserialize` reads it and
    /// with fewer instructions. `None` for a text `Deserialize` refuses: only
    /// its error names what is wrong the way callers know it.
    pub fn read(json: &str) -> Option<Self> {
        use serde::Deserializer as _;
        serde_json::Deserializer::from_str(json)
            .deserialize_map(ReadChat)
            .ok()
    }

    pub fn is_streaming(&self) -> bool {
        self.stream.unwrap_or(false)
    }

    /// The caller asked for `stream_options.include_usage`: a streamed
    /// response ends with one extra chunk carrying the usage, with an
    /// empty `choices` array, and no other chunk carries usage.
    pub fn include_usage(&self) -> bool {
        self.extra
            .get("stream_options")
            .and_then(|so| so.get("include_usage"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
    }
}

/// Why a completion finished. Unknown upstream reasons collapse to
/// [`FinishReason::Other`] carrying the original string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ContentFilter,
    ToolCalls,
    Other(String),
    /// The provider failed while generating and said so on the choice. Holds
    /// the `error` it reported there, `null` when it gave none.
    Failed(Value),
}

impl FinishReason {
    /// The standard reason a vendor's own name for one stands for, for an
    /// ingress whose protocol has a closed set of them.
    pub fn standard(&self) -> &FinishReason {
        match self {
            // Mistral's `model_length`; Zhipu's other two.
            Self::Other(name) => match name.as_str() {
                "model_length" | "model_context_window_exceeded" => &Self::Length,
                "sensitive" => &Self::ContentFilter,
                _ => self,
            },
            _ => self,
        }
    }
}

/// Token usage stats from one upstream chat completion. The four
/// fine-grained counters that follow `total_tokens` carry the
/// provider-specific cache / reasoning detail used by cp-api's cost
/// formula (see `aisix-cloud:internal/dpmgr/dpstore/pricing.go`).
///
/// Redis serializes this type inside a cached `ChatResponse`. Changes to
/// its stored format require a bump to `aisix-cache`'s `ENTRY_FORMAT`.
///
/// Provider-protocol mapping (the canonical comment lives in cp-api's
/// schema; mirrored here for grep-ability):
///
///   OpenAI Chat Completions response.usage:
///     prompt_tokens                              → prompt_tokens (TOTAL,
///                                                  includes cached_prompt)
///     completion_tokens                          → completion_tokens (TOTAL,
///                                                  includes reasoning)
///     prompt_tokens_details.cached_tokens        → cached_prompt_tokens
///     completion_tokens_details.reasoning_tokens → reasoning_tokens
///
///   Anthropic Messages API response.usage:
///     input_tokens                  → prompt_tokens (NON-cached input)
///     output_tokens                 → completion_tokens
///     cache_creation_input_tokens   → cache_creation_tokens
///     cache_read_input_tokens       → cache_read_tokens
///
/// Provider bridges that don't surface these (gemini, deepseek,
/// mistral, …) leave the four new counters at 0; cp-api treats 0 as
/// "no distinct rate" and falls back to the standard prompt /
/// completion price for that token class.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsageStats {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    /// OpenAI prompt-cache hit count. Subset of `prompt_tokens`.
    #[serde(default)]
    pub cached_prompt_tokens: u32,
    /// Raw OpenAI cache-write count; it is not additive to prompt tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u32>,
    /// OpenAI o1/o3 reasoning tokens. Subset of `completion_tokens`.
    #[serde(default)]
    pub reasoning_tokens: u32,
    /// Anthropic cache_creation_input_tokens (cache write). Separate
    /// counter on top of input_tokens.
    #[serde(default)]
    pub cache_creation_tokens: u32,
    /// Anthropic cache_read_input_tokens (cache read). Separate
    /// counter on top of input_tokens.
    #[serde(default)]
    pub cache_read_tokens: u32,
    /// DeepSeek-native `prompt_cache_hit_tokens`, preserved verbatim
    /// for client passthrough (#542). The canonical `cached_prompt_tokens`
    /// above carries the *normalized* (OpenAI-shape) cache-hit count for
    /// all providers; this Option carries the raw provider-native field
    /// so a DeepSeek-aware client reading the native name still works.
    /// `None` for providers that don't emit it — distinct from a real
    /// `Some(0)` so the renderer only emits the field when the upstream
    /// actually sent it. Bounded allowlist, not arbitrary passthrough.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_hit_tokens: Option<u32>,
    /// DeepSeek-native `prompt_cache_miss_tokens`, preserved verbatim
    /// (#542). See `prompt_cache_hit_tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_miss_tokens: Option<u32>,
    /// The upstream's own total, verbatim (Gemini `totalTokenCount`, an
    /// OpenAI-shape `usage.total_tokens`, Bedrock `totalTokens`). `0` means
    /// the upstream reported none. Unlike `total_tokens`, which the gateway
    /// may compute, this is never a sum built here: it is what the
    /// UsageEvent records, and cp-api reads `prompt + completion + reasoning
    /// == total` as "reasoning is billed beside completion", so a
    /// synthesised total that happens to match would bill the reasoning
    /// twice.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub upstream_total_tokens: u32,
    /// Reasoning tokens the upstream reported BESIDE its completion count
    /// that `completion_tokens` has folded in, because OpenAI accounting has
    /// no third output bucket (Gemini `thoughtsTokenCount` outside
    /// `candidatesTokenCount`). Every consumer reads the folded
    /// `completion_tokens`; only the UsageEvent subtracts this back out to
    /// record the upstream's own count — see
    /// [`recorded_completion_tokens`].
    #[serde(default, skip_serializing_if = "is_zero")]
    pub reasoning_folded_into_completion: u32,
    /// Audio / image breakdowns of the two sides, as the upstream reported
    /// them. Subsets, never added to a total.
    #[serde(default, skip_serializing_if = "ModalityTokens::is_empty")]
    pub modality: ModalityTokens,
    /// The split of `cache_creation_tokens` and of `cache_write_tokens` by
    /// cache lifetime, as far as the upstream reported one: zeroing one of
    /// those totals clears only its own pair.
    #[serde(default, skip_serializing_if = "CacheCreationTtl::is_empty")]
    pub cache_creation_ttl: CacheCreationTtl,
    /// The OpenAI-shape `*_tokens_details` counters an upstream reported,
    /// for the client-facing OpenAI projection only.
    #[serde(default, skip_serializing_if = "OpenAiUsageDetails::is_empty")]
    pub openai_details: OpenAiUsageDetails,
    /// Which of the prompt and completion counts the upstream's usage
    /// carried, a reported `0` included.
    #[serde(default)]
    pub reported: ReportedCounts,
}

/// Whether the upstream's usage carried its prompt and completion counts.
/// Only a count the upstream left out is estimated: one it reported stands
/// as reported, `0` included. A non-zero count is reported whatever the
/// flag says, so only a decoder that can see a reported `0` sets it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReportedCounts {
    pub prompt: bool,
    pub completion: bool,
}

impl ReportedCounts {
    pub const BOTH: Self = Self {
        prompt: true,
        completion: true,
    };

    /// `prompt_tokens` as the upstream reported it, `None` when it left
    /// the count out.
    pub fn prompt_tokens(self, prompt_tokens: u32) -> Option<u32> {
        (self.prompt || prompt_tokens > 0).then_some(prompt_tokens)
    }

    /// `completion_tokens` as the upstream reported it, `None` when it
    /// left the count out.
    pub fn completion_tokens(self, completion_tokens: u32) -> Option<u32> {
        (self.completion || completion_tokens > 0).then_some(completion_tokens)
    }

    pub fn or(self, other: Self) -> Self {
        Self {
            prompt: self.prompt || other.prompt,
            completion: self.completion || other.completion,
        }
    }
}

/// Prompt-cache writes by cache lifetime, as the upstream reported them,
/// in two independent pairs:
///
/// - `cache_creation_5m_tokens` / `cache_creation_1h_tokens`: Anthropic
///   `usage.cache_creation.ephemeral_5m_input_tokens` /
///   `ephemeral_1h_input_tokens`, Bedrock Converse `usage.cacheDetails[]` by
///   `ttl`. Parts of `cache_creation_tokens`.
/// - `cache_write_30m_tokens` / `cache_write_12h_tokens`: OpenAI
///   `*_tokens_details.cache_write_tokens_details.ttl_30m_tokens` /
///   `ttl_12h_tokens`. Parts of `cache_write_tokens`.
///
/// Each is `None` when the upstream reported no split — distinct from a
/// reported `0`. A longer-lived write is priced above a shorter one, so only
/// the split tells them apart. Serialized under the usage event's own field
/// names.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheCreationTtl {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_5m_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_1h_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_30m_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_12h_tokens: Option<u32>,
}

impl CacheCreationTtl {
    /// Nothing reported.
    pub const NONE: Self = Self {
        cache_creation_5m_tokens: None,
        cache_creation_1h_tokens: None,
        cache_write_30m_tokens: None,
        cache_write_12h_tokens: None,
    };

    /// Read an OpenAI-shape `cache_write_tokens_details` object (under
    /// `prompt_tokens_details` or `input_tokens_details`). Each lifetime is
    /// taken when reported as an integer, independently of the other.
    pub fn from_openai_cache_write_details(split: Option<&serde_json::Value>) -> Self {
        let count = |key: &str| {
            split
                .and_then(|s| s.get(key))
                .and_then(serde_json::Value::as_u64)
                .map(|n| n.min(u64::from(u32::MAX)) as u32)
        };
        Self {
            cache_write_30m_tokens: count("ttl_30m_tokens"),
            cache_write_12h_tokens: count("ttl_12h_tokens"),
            ..Self::NONE
        }
    }

    /// Read an Anthropic-shape `usage.cache_creation` object; anything but
    /// an object reports no split.
    pub fn from_anthropic(cache_creation: Option<&serde_json::Value>) -> Self {
        let Some(split) = cache_creation.filter(|v| v.is_object()) else {
            return Self::NONE;
        };
        let count = |key: &str| {
            split
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .map(|n| n.min(u64::from(u32::MAX)) as u32)
        };
        Self {
            cache_creation_5m_tokens: count("ephemeral_5m_input_tokens"),
            cache_creation_1h_tokens: count("ephemeral_1h_input_tokens"),
            ..Self::NONE
        }
    }

    pub fn anthropic_details(self) -> serde_json::Map<String, serde_json::Value> {
        [
            ("ephemeral_5m_input_tokens", self.cache_creation_5m_tokens),
            ("ephemeral_1h_input_tokens", self.cache_creation_1h_tokens),
        ]
        .into_iter()
        .filter_map(|(key, count)| count.map(|n| (key.to_owned(), n.into())))
        .collect()
    }

    pub fn openai_cache_write_details(self) -> serde_json::Map<String, serde_json::Value> {
        [
            ("ttl_30m_tokens", self.cache_write_30m_tokens),
            ("ttl_12h_tokens", self.cache_write_12h_tokens),
        ]
        .into_iter()
        .filter_map(|(key, count)| count.map(|n| (key.to_owned(), n.into())))
        .collect()
    }

    /// Bedrock Converse `cacheDetails[]`, given as `(ttl, inputTokens)`
    /// pairs. Taken only when the recognised lifetimes account for the
    /// whole `cacheWriteInputTokens`: a partial breakdown, or one with a
    /// lifetime this gateway does not know, would understate the write.
    pub fn from_converse_details<'a>(
        details: impl IntoIterator<Item = (&'a str, i32)>,
        cache_write_tokens: u32,
    ) -> Self {
        let (mut five_m, mut one_h, mut any) = (0u32, 0u32, false);
        for (ttl, tokens) in details {
            any = true;
            let tokens = tokens.max(0) as u32;
            match ttl {
                "5m" => five_m = five_m.saturating_add(tokens),
                "1h" => one_h = one_h.saturating_add(tokens),
                _ => {}
            }
        }
        if !any || five_m.saturating_add(one_h) != cache_write_tokens {
            return Self::NONE;
        }
        Self {
            cache_creation_5m_tokens: Some(five_m),
            cache_creation_1h_tokens: Some(one_h),
            ..Self::NONE
        }
    }

    pub fn is_empty(&self) -> bool {
        *self == Self::NONE
    }

    /// Each pair as a record of its write.
    ///
    /// The 5m/1h pair against `creation_total` (`cache_creation_tokens`):
    /// kept, with an unreported part as `0`, only when its parts add up to a
    /// non-zero total. A split that misses the total — a partial upstream
    /// report, a lifetime this gateway does not read, frames or members
    /// merged unevenly — would misstate what was written at which lifetime,
    /// so it is no split at all, as is any split of a write that did not
    /// happen.
    ///
    /// The 30m/12h pair against `write_total` (`cache_write_tokens`): each
    /// part kept as reported, an unreported one left absent, so a write the
    /// parts do not cover is still accounted for by the total. Dropped only
    /// when the parts exceed a non-zero total, or there is no write.
    pub fn accounting_for(self, creation_total: u32, write_total: u32) -> Self {
        let (five_m, one_h) = (self.cache_creation_5m_tokens, self.cache_creation_1h_tokens);
        let (x, y) = (five_m.unwrap_or(0), one_h.unwrap_or(0));
        let creation = if (five_m.is_none() && one_h.is_none())
            || creation_total == 0
            || x.saturating_add(y) != creation_total
        {
            (None, None)
        } else {
            (Some(x), Some(y))
        };
        let (thirty_m, twelve_h) = (self.cache_write_30m_tokens, self.cache_write_12h_tokens);
        let parts = u64::from(thirty_m.unwrap_or(0)) + u64::from(twelve_h.unwrap_or(0));
        let write = if write_total == 0 || parts > u64::from(write_total) {
            (None, None)
        } else {
            (thirty_m, twelve_h)
        };
        Self {
            cache_creation_5m_tokens: creation.0,
            cache_creation_1h_tokens: creation.1,
            cache_write_30m_tokens: write.0,
            cache_write_12h_tokens: write.1,
        }
    }

    /// The same split without the 5m/1h pair, for a record that stops
    /// counting `cache_creation_tokens`.
    pub fn without_cache_creation(self) -> Self {
        Self {
            cache_creation_5m_tokens: None,
            cache_creation_1h_tokens: None,
            ..self
        }
    }

    /// Field-wise sum, `None` only where neither side reported.
    pub fn saturating_add(&self, other: &Self) -> Self {
        fn add(a: Option<u32>, b: Option<u32>) -> Option<u32> {
            match (a, b) {
                (None, None) => None,
                _ => Some(a.unwrap_or(0).saturating_add(b.unwrap_or(0))),
            }
        }
        Self {
            cache_creation_5m_tokens: add(
                self.cache_creation_5m_tokens,
                other.cache_creation_5m_tokens,
            ),
            cache_creation_1h_tokens: add(
                self.cache_creation_1h_tokens,
                other.cache_creation_1h_tokens,
            ),
            cache_write_30m_tokens: add(self.cache_write_30m_tokens, other.cache_write_30m_tokens),
            cache_write_12h_tokens: add(self.cache_write_12h_tokens, other.cache_write_12h_tokens),
        }
    }

    /// Field-wise maximum, for a stream that reports usage on more than
    /// one frame.
    pub fn max_fieldwise(&self, other: &Self) -> Self {
        Self {
            cache_creation_5m_tokens: self
                .cache_creation_5m_tokens
                .max(other.cache_creation_5m_tokens),
            cache_creation_1h_tokens: self
                .cache_creation_1h_tokens
                .max(other.cache_creation_1h_tokens),
            cache_write_30m_tokens: self
                .cache_write_30m_tokens
                .max(other.cache_write_30m_tokens),
            cache_write_12h_tokens: self
                .cache_write_12h_tokens
                .max(other.cache_write_12h_tokens),
        }
    }
}

/// The per-modality token counts an upstream reports inside its usage
/// (OpenAI `*_tokens_details.audio_tokens` / `image_tokens`, Gemini
/// `promptTokensDetails` / `candidatesTokensDetails` by `modality`). Each is
/// a subset of its side's total, inclusive of any cached portion, and
/// `None` when the upstream did not report it — distinct from a reported
/// `0`. Serialized under the usage event's own field names.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModalityTokens {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_audio_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_image_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_audio_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_image_tokens: Option<u32>,
}

impl ModalityTokens {
    /// Nothing reported.
    pub const NONE: Self = Self {
        prompt_audio_tokens: None,
        prompt_image_tokens: None,
        completion_audio_tokens: None,
        completion_image_tokens: None,
    };

    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Read the OpenAI-shape detail objects: `input` is
    /// `prompt_tokens_details` / `input_tokens_details` /
    /// `input_token_details`, `output` the completion-side twin. Each
    /// counter is taken only when the object carries it.
    pub fn from_openai_details(
        input: Option<&serde_json::Value>,
        output: Option<&serde_json::Value>,
    ) -> Self {
        let count = |details: Option<&serde_json::Value>, key: &str| {
            details
                .and_then(|d| d.get(key))
                .and_then(serde_json::Value::as_u64)
                .map(|n| n.min(u64::from(u32::MAX)) as u32)
        };
        Self {
            prompt_audio_tokens: count(input, "audio_tokens"),
            prompt_image_tokens: count(input, "image_tokens"),
            completion_audio_tokens: count(output, "audio_tokens"),
            completion_image_tokens: count(output, "image_tokens"),
        }
    }

    /// Read Gemini's `promptTokensDetails` / `candidatesTokensDetails`
    /// arrays of `{modality, tokenCount}`; a modality entry without a count
    /// reports `0`.
    pub fn from_gemini_details(
        prompt: Option<&serde_json::Value>,
        candidates: Option<&serde_json::Value>,
    ) -> Self {
        let count = |details: Option<&serde_json::Value>, modality: &str| {
            details?
                .as_array()?
                .iter()
                .filter(|d| d.get("modality").and_then(serde_json::Value::as_str) == Some(modality))
                .map(|d| {
                    d.get("tokenCount")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0)
                })
                .reduce(|a, b| a.saturating_add(b))
                .map(|n| n.min(u64::from(u32::MAX)) as u32)
        };
        Self {
            prompt_audio_tokens: count(prompt, "AUDIO"),
            prompt_image_tokens: count(prompt, "IMAGE"),
            completion_audio_tokens: count(candidates, "AUDIO"),
            completion_image_tokens: count(candidates, "IMAGE"),
        }
    }

    /// Field-wise sum, `None` only where neither side reported.
    pub fn saturating_add(&self, other: &Self) -> Self {
        fn add(a: Option<u32>, b: Option<u32>) -> Option<u32> {
            match (a, b) {
                (None, None) => None,
                _ => Some(a.unwrap_or(0).saturating_add(b.unwrap_or(0))),
            }
        }
        Self {
            prompt_audio_tokens: add(self.prompt_audio_tokens, other.prompt_audio_tokens),
            prompt_image_tokens: add(self.prompt_image_tokens, other.prompt_image_tokens),
            completion_audio_tokens: add(
                self.completion_audio_tokens,
                other.completion_audio_tokens,
            ),
            completion_image_tokens: add(
                self.completion_image_tokens,
                other.completion_image_tokens,
            ),
        }
    }

    /// Field-wise maximum, for a stream that reports usage on more than
    /// one frame.
    pub fn max_fieldwise(&self, other: &Self) -> Self {
        Self {
            prompt_audio_tokens: self.prompt_audio_tokens.max(other.prompt_audio_tokens),
            prompt_image_tokens: self.prompt_image_tokens.max(other.prompt_image_tokens),
            completion_audio_tokens: self
                .completion_audio_tokens
                .max(other.completion_audio_tokens),
            completion_image_tokens: self
                .completion_image_tokens
                .max(other.completion_image_tokens),
        }
    }
}

/// The OpenAI `prompt_tokens_details` / `completion_tokens_details`
/// counters the gateway has no accounting slot for, plus whether the cache
/// and reasoning counters were reported at all. Each count is `None` when
/// the upstream did not report it — distinct from a reported `0` — so the
/// client sees what the upstream sent and nothing it did not. The values
/// that do have a slot (`cached_prompt_tokens`, `reasoning_tokens`,
/// `modality`) stay there; the two `*_reported` flags only mark presence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiUsageDetails {
    pub cached_tokens_reported: bool,
    pub reasoning_tokens_reported: bool,
    pub prompt_text_tokens: Option<u32>,
    pub completion_text_tokens: Option<u32>,
    pub accepted_prediction_tokens: Option<u32>,
    pub rejected_prediction_tokens: Option<u32>,
}

impl OpenAiUsageDetails {
    fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Field-wise sum, `None` only where neither side reported.
    pub fn saturating_add(&self, other: &Self) -> Self {
        fn add(a: Option<u32>, b: Option<u32>) -> Option<u32> {
            match (a, b) {
                (None, None) => None,
                _ => Some(a.unwrap_or(0).saturating_add(b.unwrap_or(0))),
            }
        }
        Self {
            cached_tokens_reported: self.cached_tokens_reported || other.cached_tokens_reported,
            reasoning_tokens_reported: self.reasoning_tokens_reported
                || other.reasoning_tokens_reported,
            prompt_text_tokens: add(self.prompt_text_tokens, other.prompt_text_tokens),
            completion_text_tokens: add(self.completion_text_tokens, other.completion_text_tokens),
            accepted_prediction_tokens: add(
                self.accepted_prediction_tokens,
                other.accepted_prediction_tokens,
            ),
            rejected_prediction_tokens: add(
                self.rejected_prediction_tokens,
                other.rejected_prediction_tokens,
            ),
        }
    }

    /// Field-wise maximum, for a stream that reports usage on more than
    /// one frame.
    pub fn max_fieldwise(&self, other: &Self) -> Self {
        Self {
            cached_tokens_reported: self.cached_tokens_reported || other.cached_tokens_reported,
            reasoning_tokens_reported: self.reasoning_tokens_reported
                || other.reasoning_tokens_reported,
            prompt_text_tokens: self.prompt_text_tokens.max(other.prompt_text_tokens),
            completion_text_tokens: self
                .completion_text_tokens
                .max(other.completion_text_tokens),
            accepted_prediction_tokens: self
                .accepted_prediction_tokens
                .max(other.accepted_prediction_tokens),
            rejected_prediction_tokens: self
                .rejected_prediction_tokens
                .max(other.rejected_prediction_tokens),
        }
    }
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// The completion count a UsageEvent records: the upstream's own, before
/// the gateway folded its separately-reported reasoning in.
///
/// Only when the unfolded row states that itself: cp-api reads reasoning
/// as counted BESIDE the completion exactly when
/// `prompt + completion + reasoning` equals the upstream's total, and as a
/// subset of the completion otherwise. An unfolded row that misses that
/// identity — no total reported, or a total built from terms this gateway
/// does not map — would bill the candidates as nothing under the subset
/// reading, so the record keeps the folded count, which that reading bills
/// correctly.
///
/// Takes the completion the caller is about to record rather than reading
/// `UsageStats`, because that value may have been estimated (#1074) or
/// zeroed (#419) since the upstream reported it. Both only ever touch a
/// count that is `0` or zero it outright, and the folded amount never
/// exceeds the folded completion, so subtracting with saturation is exact
/// in every case.
pub fn recorded_completion_tokens(
    prompt_tokens: u32,
    completion_tokens: u32,
    reasoning_tokens: u32,
    reasoning_folded: u32,
    upstream_total_tokens: u32,
) -> u32 {
    if reasoning_folded == 0 || upstream_total_tokens == 0 {
        return completion_tokens;
    }
    let unfolded = completion_tokens.saturating_sub(reasoning_folded);
    let additive = u64::from(prompt_tokens) + u64::from(unfolded) + u64::from(reasoning_tokens)
        == u64::from(upstream_total_tokens);
    if additive {
        unfolded
    } else {
        completion_tokens
    }
}

/// Fold one streamed usage frame's [`UsageStats::upstream_total_tokens`]
/// into a stream's running value. `acc` is `None` until the first
/// usage-bearing frame. The counters are cumulative, so the latest (max)
/// value stands — but only while every frame reported a total: one frame
/// without it means the stream's total is not the upstream's own, and it
/// records `0`.
pub fn merge_stream_upstream_total(acc: &mut Option<u32>, frame_total: u32) {
    *acc = Some(match *acc {
        None => frame_total,
        Some(0) => 0,
        Some(_) if frame_total == 0 => 0,
        Some(prev) => prev.max(frame_total),
    });
}

impl UsageStats {
    /// `prompt_tokens` as the upstream reported it, `None` when it left
    /// the count out.
    pub fn reported_prompt_tokens(&self) -> Option<u32> {
        self.reported.prompt_tokens(self.prompt_tokens)
    }

    /// `completion_tokens` as the upstream reported it, `None` when it
    /// left the count out.
    pub fn reported_completion_tokens(&self) -> Option<u32> {
        self.reported.completion_tokens(self.completion_tokens)
    }

    pub fn new(prompt: u32, completion: u32) -> Self {
        Self {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt.saturating_add(completion),
            ..Self::default()
        }
    }

    /// Build usage for a provider that reports cache tokens as counters
    /// *separate* from `prompt_tokens` — i.e. Anthropic, where the true
    /// input is `input_tokens + cache_creation + cache_read` rather than
    /// a single `prompt_tokens` that already includes the cached part
    /// (the OpenAI shape). `total_tokens` therefore folds the cache
    /// counters in, so it stays the honest total instead of
    /// `prompt + completion` alone (#906 / AISIX-Cloud#906). OpenAI
    /// upstreams keep using `new()` — their cache hit is a subset of
    /// `prompt_tokens`, so it must NOT be added again here.
    pub fn with_cache(prompt: u32, completion: u32, cache_creation: u32, cache_read: u32) -> Self {
        Self {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt
                .saturating_add(completion)
                .saturating_add(cache_creation)
                .saturating_add(cache_read),
            cache_creation_tokens: cache_creation,
            cache_read_tokens: cache_read,
            ..Self::default()
        }
    }

    /// Field-wise saturating sum of two usage records. Used to build an
    /// ensemble's client-facing aggregate usage — the sum of every panel
    /// member plus the judge (api7/AISIX-Cloud#804) — so a fan-out request
    /// reports its full multiplicative cost to the caller rather than a
    /// single sub-call's. The optional provider-native passthrough counters
    /// (DeepSeek hit/miss, #542) add with `None` treated as 0, staying
    /// `None` only when neither side carried one.
    pub fn saturating_add(&self, other: &UsageStats) -> UsageStats {
        fn add_opt(a: Option<u32>, b: Option<u32>) -> Option<u32> {
            match (a, b) {
                (None, None) => None,
                _ => Some(a.unwrap_or(0).saturating_add(b.unwrap_or(0))),
            }
        }
        UsageStats {
            prompt_tokens: self.prompt_tokens.saturating_add(other.prompt_tokens),
            completion_tokens: self
                .completion_tokens
                .saturating_add(other.completion_tokens),
            total_tokens: self.total_tokens.saturating_add(other.total_tokens),
            cached_prompt_tokens: self
                .cached_prompt_tokens
                .saturating_add(other.cached_prompt_tokens),
            cache_write_tokens: add_opt(self.cache_write_tokens, other.cache_write_tokens),
            reasoning_tokens: self.reasoning_tokens.saturating_add(other.reasoning_tokens),
            cache_creation_tokens: self
                .cache_creation_tokens
                .saturating_add(other.cache_creation_tokens),
            cache_read_tokens: self
                .cache_read_tokens
                .saturating_add(other.cache_read_tokens),
            prompt_cache_hit_tokens: add_opt(
                self.prompt_cache_hit_tokens,
                other.prompt_cache_hit_tokens,
            ),
            prompt_cache_miss_tokens: add_opt(
                self.prompt_cache_miss_tokens,
                other.prompt_cache_miss_tokens,
            ),
            // A sum of totals is the upstreams' own only when every
            // addend reported one; otherwise it is not a total any
            // upstream stated, and recording it would mislead billing.
            upstream_total_tokens: if self.upstream_total_tokens > 0
                && other.upstream_total_tokens > 0
            {
                self.upstream_total_tokens
                    .saturating_add(other.upstream_total_tokens)
            } else {
                0
            },
            reasoning_folded_into_completion: self
                .reasoning_folded_into_completion
                .saturating_add(other.reasoning_folded_into_completion),
            modality: self.modality.saturating_add(&other.modality),
            cache_creation_ttl: self
                .cache_creation_ttl
                .saturating_add(&other.cache_creation_ttl),
            openai_details: self.openai_details.saturating_add(&other.openai_details),
            reported: self.reported.or(other.reported),
        }
    }

    /// Field-wise maximum of two usage records — the accumulator for a
    /// stream whose upstream may stamp `usage` on more than one chunk
    /// (Gemini/Vertex reports cumulative counts on every chunk), so that
    /// neither a repeat nor a late partial frame shrinks what was reported.
    pub fn max_fieldwise(&self, other: &UsageStats) -> UsageStats {
        UsageStats {
            prompt_tokens: self.prompt_tokens.max(other.prompt_tokens),
            completion_tokens: self.completion_tokens.max(other.completion_tokens),
            total_tokens: self.total_tokens.max(other.total_tokens),
            cached_prompt_tokens: self.cached_prompt_tokens.max(other.cached_prompt_tokens),
            cache_write_tokens: self.cache_write_tokens.max(other.cache_write_tokens),
            reasoning_tokens: self.reasoning_tokens.max(other.reasoning_tokens),
            cache_creation_tokens: self.cache_creation_tokens.max(other.cache_creation_tokens),
            cache_read_tokens: self.cache_read_tokens.max(other.cache_read_tokens),
            prompt_cache_hit_tokens: self
                .prompt_cache_hit_tokens
                .max(other.prompt_cache_hit_tokens),
            prompt_cache_miss_tokens: self
                .prompt_cache_miss_tokens
                .max(other.prompt_cache_miss_tokens),
            // Same fold as `merge_stream_upstream_total`: a frame without a
            // total means the stream stated none.
            upstream_total_tokens: if self.upstream_total_tokens == 0
                || other.upstream_total_tokens == 0
            {
                0
            } else {
                self.upstream_total_tokens.max(other.upstream_total_tokens)
            },
            // Describes the frame's own folded completion, so the latest
            // frame's value stands.
            reasoning_folded_into_completion: other.reasoning_folded_into_completion,
            modality: self.modality.max_fieldwise(&other.modality),
            cache_creation_ttl: self
                .cache_creation_ttl
                .max_fieldwise(&other.cache_creation_ttl),
            openai_details: self.openai_details.max_fieldwise(&other.openai_details),
            reported: self.reported.or(other.reported),
        }
    }

    // ── Client-facing protocol projections ─────────────────────────
    //
    // `UsageStats` stores whichever accounting shape the UPSTREAM used,
    // because that is what UsageEvent / Prometheus / billing must keep
    // reporting (AISIX-Cloud#1447). The client, though, must be answered
    // in ITS OWN protocol's accounting — so every client-facing renderer
    // projects through the methods below rather than copying fields.
    //
    // The two shapes disagree on one thing only: whether the cache
    // counters live INSIDE the input count or BESIDE it.
    //
    //   OpenAI shape     prompt_tokens INCLUDES cached_prompt_tokens
    //   Anthropic shape  prompt_tokens EXCLUDES cache_creation/read
    //
    // A single upstream fills exactly one family and zeroes the other,
    // so each projection is a plain fold that reduces to the identity
    // on its own shape. Summing rather than picking also keeps an
    // ENSEMBLE aggregate right: `saturating_add` can merge an
    // OpenAI-shape member with an Anthropic-shape one, and only the
    // additive form reports both members' cache hits.
    //
    // Both directions are defined here, together, on purpose: they are
    // two halves of one contract, and splitting them across the two
    // renderer crates is how one gets fixed while the other silently
    // keeps the old semantics.

    /// Total input the model processed, in either accounting shape —
    /// the quantity both protocols agree on, since it is what the
    /// upstream actually billed for.
    pub fn total_input_tokens(&self) -> u32 {
        self.prompt_tokens
            .saturating_add(self.cache_creation_tokens)
            .saturating_add(self.cache_read_tokens)
    }

    /// OpenAI `usage.prompt_tokens` / Responses `usage.input_tokens`:
    /// the FULL input, cache hits and cache writes included.
    pub fn openai_prompt_tokens(&self) -> u32 {
        self.total_input_tokens()
    }

    /// OpenAI `prompt_tokens_details.cached_tokens` /
    /// Responses `input_tokens_details.cached_tokens`: the cache-read
    /// portion, a SUBSET of [`Self::openai_prompt_tokens`]. A cache
    /// WRITE is billed input but is not a hit, so it is deliberately
    /// not counted here.
    pub fn openai_cached_tokens(&self) -> u32 {
        self.cached_prompt_tokens
            .saturating_add(self.cache_read_tokens)
    }

    /// OpenAI `usage.total_tokens`.
    ///
    /// Recomputed only when the projection actually MOVED tokens between
    /// fields — that is, when the upstream reported its cache counters
    /// beside the input. There the stored total was built under the
    /// other accounting and relaying it is what produced #1447's
    /// `40 + 10 = 150`; and a Bedrock Converse total, which excludes the
    /// cache entirely, would under-report.
    ///
    /// Otherwise the upstream's own total stands, because recomputing it
    /// can only lose information: a provider counting overhead we cannot
    /// see would be silently corrected downward, and one that reports a
    /// bare `total_tokens` with no breakdown would render as `0`.
    pub fn openai_total_tokens(&self) -> u32 {
        let converted = self.cache_creation_tokens > 0 || self.cache_read_tokens > 0;
        if !converted && self.total_tokens > 0 {
            return self.total_tokens;
        }
        self.openai_prompt_tokens()
            .saturating_add(self.completion_tokens)
    }

    /// Anthropic `usage.input_tokens`: NON-cached input only.
    pub fn anthropic_input_tokens(&self) -> u32 {
        self.prompt_tokens.saturating_sub(self.cached_prompt_tokens)
    }

    /// Anthropic `usage.cache_read_input_tokens`, a counter BESIDE
    /// `input_tokens`.
    pub fn anthropic_cache_read_input_tokens(&self) -> u32 {
        self.cache_read_tokens
            .saturating_add(self.cached_prompt_tokens)
    }

    /// Anthropic `usage.cache_creation_input_tokens`. OpenAI cache writes
    /// keep their own raw field; they do not use this additive accounting.
    pub fn anthropic_cache_creation_input_tokens(&self) -> u32 {
        self.cache_creation_tokens
    }
}

/// The service tier an upstream response reports it actually served the
/// request on, verbatim — never the tier the request asked for, and never
/// a default the gateway filled in. Tier names differ across providers and
/// change over time, so the value is any string; which wire it came from
/// decides whether an OpenAI-shape client body may repeat it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServiceTier {
    /// The top-level `service_tier` of an OpenAI-shape response (chat
    /// completions or Responses), in the vocabulary an OpenAI client reads.
    OpenAi(String),
    /// Any other protocol's indicator (Anthropic `usage.speed` /
    /// `usage.service_tier`, Bedrock `serviceTier.type`). Recorded, never
    /// written into an OpenAI-shape body.
    Native(String),
}

impl ServiceTier {
    /// An OpenAI-shape tier, `None` for an absent or empty value.
    pub fn openai(value: Option<String>) -> Option<Self> {
        value.filter(|v| !v.is_empty()).map(Self::OpenAi)
    }

    /// Another protocol's tier, `None` for an absent or empty value.
    pub fn native(value: Option<String>) -> Option<Self> {
        value.filter(|v| !v.is_empty()).map(Self::Native)
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::OpenAi(v) | Self::Native(v) => v,
        }
    }

    /// The value an OpenAI-shape client body may carry.
    pub fn openai_value(&self) -> Option<&str> {
        match self {
            Self::OpenAi(v) => Some(v),
            Self::Native(_) => None,
        }
    }
}

/// The tier an Anthropic `usage` object reports: `speed` when it names
/// something other than `"standard"` (fast mode), else `service_tier`.
pub fn anthropic_service_tier(speed: Option<&str>, service_tier: Option<&str>) -> Option<String> {
    speed
        .filter(|v| !v.is_empty() && *v != "standard")
        .or(service_tier.filter(|v| !v.is_empty()))
        .map(str::to_owned)
}

/// The response header a Gemini upstream names its serving tier in.
pub const GEMINI_SERVICE_TIER_HEADER: &str = "x-gemini-service-tier";

/// The tier the `x-gemini-service-tier` response header names, verbatim.
/// Only Google sends it, so it is read off any upstream response; it is the
/// fallback for a response whose body reported no tier.
pub fn gemini_header_service_tier(headers: &http::HeaderMap) -> Option<ServiceTier> {
    ServiceTier::native(
        headers
            .get(GEMINI_SERVICE_TIER_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(|v| v.trim().to_owned()),
    )
}

/// Gemini `usageMetadata.serviceTier`, verbatim; an `unspecified` value (in
/// any spelling, `SERVICE_TIER_UNSPECIFIED` included) reports nothing.
pub fn gemini_usage_service_tier(value: Option<&str>) -> Option<ServiceTier> {
    ServiceTier::native(
        value
            .filter(|v| !v.to_ascii_lowercase().ends_with("unspecified"))
            .map(str::to_owned),
    )
}

/// [`anthropic_service_tier`] over a raw Anthropic `usage` object.
pub fn anthropic_usage_service_tier(usage: &serde_json::Value) -> Option<String> {
    let field = |k: &str| usage.get(k).and_then(serde_json::Value::as_str);
    anthropic_service_tier(field("speed"), field("service_tier"))
}

/// The thinking tokens an Anthropic `usage` object itemizes, a subset of its
/// `output_tokens`.
/// <https://platform.claude.com/docs/en/api/messages#output_tokens_details>
pub fn anthropic_thinking_tokens(output_tokens_details: Option<&serde_json::Value>) -> u32 {
    output_tokens_details
        .and_then(|details| details.get("thinking_tokens"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as u32
}

/// An Anthropic `usage` object with every sampling iteration counted. The
/// top-level counts leave a server-side compaction out, so where the upstream
/// itemizes `iterations` their sum stands in for them. An advisor's tokens
/// belong to another model and stay out, as they do at the top level.
pub fn anthropic_usage_with_iterations(
    usage: &serde_json::Value,
) -> std::borrow::Cow<'_, serde_json::Value> {
    use std::borrow::Cow;
    let iterations: Vec<&Value> = usage
        .get("iterations")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|i| i.is_object() && i["type"] != "advisor_message")
        .collect();
    if iterations.is_empty() {
        return Cow::Borrowed(usage);
    }
    let sum = |path: &str| -> Option<Value> {
        let counts: Vec<u64> = iterations
            .iter()
            .filter_map(|i| i.pointer(path).and_then(Value::as_u64))
            .collect();
        (!counts.is_empty()).then(|| counts.into_iter().fold(0, u64::saturating_add).into())
    };
    let mut total = usage.clone();
    for key in [
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    ] {
        if let Some(n) = sum(&format!("/{key}")) {
            total[key] = n;
        }
    }
    let split: serde_json::Map<String, Value> =
        ["ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"]
            .into_iter()
            .filter_map(|key| Some((key.to_owned(), sum(&format!("/cache_creation/{key}"))?)))
            .collect();
    if !split.is_empty() {
        total["cache_creation"] = Value::Object(split);
    }
    Cow::Owned(total)
}

/// MIME type for a Chat Completions audio output format.
/// <https://platform.openai.com/docs/api-reference/chat/create#chat-create-audio>
pub fn audio_mime_type(format: &str) -> Option<&'static str> {
    match format {
        "wav" => Some("audio/wav"),
        "mp3" => Some("audio/mpeg"),
        "flac" => Some("audio/flac"),
        "aac" => Some("audio/aac"),
        "opus" => Some("audio/opus"),
        "pcm16" => Some("audio/pcm"),
        _ => None,
    }
}

/// What an upstream answers with beyond the fields the gateway models, under
/// the upstream's own names.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProviderFields {
    /// Beside the answer, at the top level.
    #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
    pub response: serde_json::Map<String, Value>,
    /// Beside the message (or delta) of the choice carried: the first one of
    /// a [`ChatResponse`], a chunk's own of a [`ChatChunk`].
    #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
    pub choice: serde_json::Map<String, Value>,
    /// The streamed frame named no choice at all.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub no_choice: bool,
}

impl ProviderFields {
    fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// A choice's `logprobs`, kept as the JSON text it arrived as: a stream asked
/// for them carries thousands of entries, and as a tree they take over thirty
/// times their size on the wire.
#[derive(Debug, Clone)]
pub struct Logprobs(Box<RawValue>);

impl Logprobs {
    /// `value` written as JSON.
    pub fn of(value: &impl Serialize) -> serde_json::Result<Self> {
        serde_json::value::to_raw_value(value).map(Self)
    }

    /// What a choice reports once its text was rewritten.
    pub fn null() -> Self {
        Self(RawValue::NULL.to_owned())
    }

    pub fn is_null(&self) -> bool {
        self.as_str() == "null"
    }

    pub fn as_str(&self) -> &str {
        self.0.get()
    }
}

impl Serialize for Logprobs {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Logprobs {
    /// Reads the text without the whitespace between its tokens, so it takes
    /// one line of an SSE frame however the upstream formatted it.
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = Box::<RawValue>::deserialize(d)?;
        let json = raw.get();
        let is_space = |b: u8| matches!(b, b' ' | b'\n' | b'\r' | b'\t');
        if !json.bytes().any(is_space) {
            return Ok(Self(raw));
        }
        let mut compact = String::with_capacity(json.len());
        let (mut in_string, mut escaped, mut kept) = (false, false, 0);
        for (i, b) in json.bytes().enumerate() {
            if in_string {
                in_string = escaped || b != b'"';
                escaped = !escaped && b == b'\\';
            } else if b == b'"' {
                in_string = true;
            } else if is_space(b) {
                compact.push_str(&json[kept..i]);
                kept = i + 1;
            }
        }
        compact.push_str(&json[kept..]);
        RawValue::from_string(compact)
            .map(Self)
            .map_err(serde::de::Error::custom)
    }
}

/// Full (non-streaming) chat response.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatResponse {
    pub id: String,
    pub model: String,
    /// The first choice's message.
    #[serde(with = "cached_message")]
    pub message: ChatMessage,
    pub finish_reason: FinishReason,
    /// The first choice's `logprobs`, verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Logprobs>,
    /// Every choice after the first (`n > 1`), in upstream order. A
    /// renderer whose protocol has one answer per response reads only the
    /// first choice.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub more_choices: Vec<ChatChoice>,
    pub usage: UsageStats,
    /// The fields the upstream reports that no other member of this struct
    /// carries.
    #[serde(default, skip_serializing_if = "ProviderFields::is_empty")]
    pub provider_fields: ProviderFields,
    /// Not serialized: a cached response was served by no upstream, so a
    /// cache hit reports no tier.
    #[serde(skip)]
    pub service_tier: Option<ServiceTier>,
}

impl ChatResponse {
    /// The failure a choice reports in place of finishing. The upstream
    /// answered and billed the tokens in `usage`, but what the choice holds
    /// is no answer.
    pub fn failure(&self) -> Option<crate::BridgeError> {
        let mut reasons = std::iter::once(&self.finish_reason)
            .chain(self.more_choices.iter().map(|c| &c.finish_reason));
        let error = reasons.find_map(|reason| match reason {
            FinishReason::Failed(error) => Some(error),
            _ => None,
        })?;
        Some(broken_off_error(error))
    }
}

/// What a choice of an OpenAI-shaped answer reports when the provider broke
/// off while generating it, under `error` or as `finish_reason: "error"`
/// alone (`null`).
pub fn choice_failure(
    finish_reason: Option<&str>,
    error: Option<&serde_json::Value>,
) -> Option<serde_json::Value> {
    error
        .filter(|error| crate::in_band_error_reported(error))
        .cloned()
        .or_else(|| (finish_reason == Some("error")).then_some(serde_json::Value::Null))
}

/// The error for a failure [`choice_failure`] found.
pub fn broken_off_error(error: &serde_json::Value) -> crate::BridgeError {
    let wire = crate::UpstreamWire::OpenAI;
    crate::capture_in_band_error_value(&serde_json::json!({ "error": error }), wire).unwrap_or(
        crate::BridgeError::UpstreamInBand {
            status: None,
            message: "the provider failed during generation".into(),
            parsed: None,
            wire,
        },
    )
}

/// One choice of a multi-choice response, past the first.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatChoice {
    pub index: u32,
    #[serde(with = "cached_message")]
    pub message: ChatMessage,
    pub finish_reason: FinishReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Logprobs>,
    /// See [`ProviderFields::choice`].
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub provider_fields: serde_json::Map<String, Value>,
}

/// A response message as the response cache stores it: the message's own
/// serialization (its `content_blocks` included) plus its reasoning state,
/// under a key only this round trip writes. Both are read back here alone,
/// so a cache hit hands back the same message while no client request can
/// supply either.
mod cached_message {
    use super::ChatMessage;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    const KEY: &str = "aisix_reasoning_state";

    pub fn serialize<S: Serializer>(
        message: &ChatMessage,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        if message.reasoning_blocks.is_empty() {
            return message.serialize(serializer);
        }
        let mut value = serde_json::to_value(message).map_err(serde::ser::Error::custom)?;
        let state =
            serde_json::to_value(&message.reasoning_blocks).map_err(serde::ser::Error::custom)?;
        if let Some(fields) = value.as_object_mut() {
            fields.insert(KEY.into(), state);
        }
        value.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<ChatMessage, D::Error> {
        let mut value = serde_json::Value::deserialize(deserializer)?;
        let mut take = |key| {
            value
                .as_object_mut()
                .and_then(|fields| fields.shift_remove(key))
        };
        let state = take(KEY);
        let blocks = take("content_blocks");
        let mut message: ChatMessage =
            serde_json::from_value(value).map_err(serde::de::Error::custom)?;
        if let Some(blocks) = blocks {
            message.content_blocks =
                serde_json::from_value(blocks).map_err(serde::de::Error::custom)?;
            // The stored `content` is the text those blocks derive.
            message.drop_derived_content();
        }
        if let Some(state) = state {
            message.reasoning_blocks =
                serde_json::from_value(state).map_err(serde::de::Error::custom)?;
        }
        Ok(message)
    }
}

impl ChatResponse {
    /// Every choice's message, the first included.
    pub fn messages(&self) -> impl Iterator<Item = &ChatMessage> {
        std::iter::once(&self.message).chain(self.more_choices.iter().map(|c| &c.message))
    }

    /// [`Self::messages`], mutably.
    pub fn messages_mut(&mut self) -> impl Iterator<Item = &mut ChatMessage> {
        std::iter::once(&mut self.message)
            .chain(self.more_choices.iter_mut().map(|c| &mut c.message))
    }

    /// Take `fallback` as the tier when the body reported none.
    pub fn with_fallback_service_tier(mut self, fallback: Option<ServiceTier>) -> Self {
        if self.service_tier.is_none() {
            self.service_tier = fallback;
        }
        self
    }

    /// Approximate heap-allocated byte footprint owned by this response
    /// (excluding `std::mem::size_of::<Self>()`).
    pub fn heap_bytes(&self) -> usize {
        let Self {
            id,
            model,
            message,
            finish_reason,
            logprobs,
            more_choices,
            usage: _,
            provider_fields,
            service_tier,
        } = self;
        id.capacity()
            + model.capacity()
            + message.heap_bytes()
            + finish_reason.heap_bytes()
            + logprobs.as_ref().map_or(0, |l| l.as_str().len())
            + more_choices.capacity() * std::mem::size_of::<ChatChoice>()
            + more_choices
                .iter()
                .map(ChatChoice::heap_bytes)
                .sum::<usize>()
            + json_map_heap_bytes(&provider_fields.response)
            + json_map_heap_bytes(&provider_fields.choice)
            + service_tier.as_ref().map_or(0, ServiceTier::heap_bytes)
    }

    /// Approximate heap-allocated byte footprint owned by this response
    /// after stripping transient per-call `service_tier` metadata (matching
    /// what response caches store).
    pub fn cached_heap_bytes(&self) -> usize {
        self.heap_bytes().saturating_sub(
            self.service_tier
                .as_ref()
                .map_or(0, ServiceTier::heap_bytes),
        )
    }
}

fn json_map_heap_bytes(map: &serde_json::Map<String, Value>) -> usize {
    if map.is_empty() {
        return 0;
    }
    // With `preserve_order`, `serde_json::Map` is an `IndexMap`: a `Vec` of
    // `(hash, key, value)` entries plus a hash table of `usize` positions
    // (one control byte each, at most 7/8 full, a power of two in size). Both
    // grow by doubling and neither capacity is readable through `Map`.
    let slots = (map.len() * 8 / 7 + 1).next_power_of_two().max(4);
    let table_bytes = slots * (std::mem::size_of::<usize>() + 1);
    let entry_bytes = map.len().next_power_of_two().max(4)
        * (std::mem::size_of::<(String, Value)>() + std::mem::size_of::<u64>());
    table_bytes
        + entry_bytes
        + map
            .iter()
            .map(|(k, val)| k.capacity() + json_value_heap_bytes(val))
            .sum::<usize>()
}

pub(crate) fn json_value_heap_bytes(v: &Value) -> usize {
    match v {
        Value::Null | Value::Bool(_) | Value::Number(_) => 0,
        Value::String(s) => s.capacity(),
        Value::Array(arr) => {
            arr.capacity() * std::mem::size_of::<Value>()
                + arr.iter().map(json_value_heap_bytes).sum::<usize>()
        }
        Value::Object(map) => json_map_heap_bytes(map),
    }
}

impl FinishReason {
    /// Approximate heap-allocated byte footprint owned by this finish reason.
    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::Stop | Self::Length | Self::ContentFilter | Self::ToolCalls => 0,
            Self::Other(s) => s.capacity(),
            Self::Failed(error) => json_value_heap_bytes(error),
        }
    }
}

impl ServiceTier {
    /// Approximate heap-allocated byte footprint owned by this service tier.
    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::OpenAi(s) | Self::Native(s) => s.capacity(),
        }
    }
}

impl ChatChoice {
    /// Approximate heap-allocated byte footprint owned by this choice
    /// (excluding `std::mem::size_of::<Self>()`).
    pub fn heap_bytes(&self) -> usize {
        let Self {
            index: _,
            message,
            finish_reason,
            logprobs,
            provider_fields,
        } = self;
        message.heap_bytes()
            + finish_reason.heap_bytes()
            + logprobs.as_ref().map_or(0, |l| l.as_str().len())
            + json_map_heap_bytes(provider_fields)
    }
}

impl ChatMessage {
    /// Approximate heap-allocated byte footprint owned by this message
    /// (excluding `std::mem::size_of::<Self>()`).
    pub fn heap_bytes(&self) -> usize {
        let Self {
            role: _,
            content,
            content_blocks,
            name,
            tool_call_id,
            extra,
            reasoning_blocks,
        } = self;
        content.as_ref().map_or(0, String::capacity)
            + content_blocks.as_ref().map_or(0, |blocks| {
                blocks.capacity() * std::mem::size_of::<Value>()
                    + blocks.iter().map(json_value_heap_bytes).sum::<usize>()
            })
            + name.as_ref().map_or(0, String::capacity)
            + tool_call_id.as_ref().map_or(0, String::capacity)
            + json_map_heap_bytes(extra)
            + reasoning_blocks.capacity() * std::mem::size_of::<ReasoningItem>()
            + reasoning_blocks
                .iter()
                .map(ReasoningItem::heap_bytes)
                .sum::<usize>()
    }
}

impl ChatResponse {
    /// The client-visible output text that content/DLP output guardrails
    /// must inspect: the assistant `content` plus any `tool_calls`
    /// material (function names + arguments, and Anthropic `tool_use`
    /// normalized into the same `extra["tool_calls"]` slot). Tool-call
    /// output is rendered to clients but would otherwise bypass output
    /// guardrails that only read `message.content` (#448).
    ///
    /// Reasoning/thinking content is intentionally NOT included — it is
    /// left out of output-guardrail scope by design.
    ///
    /// Every choice is scanned: a multi-choice response renders them all.
    pub fn guardrail_output_text(&self) -> String {
        let mut out = String::new();
        for message in self.messages() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&message.guardrail_output_text());
        }
        out
    }
}

impl ChatMessage {
    /// One choice's part of [`ChatResponse::guardrail_output_text`].
    pub fn guardrail_output_text(&self) -> String {
        let mut out = self.content_str().into_owned();
        if let Some(refusal) = self.extra.get("refusal").and_then(Value::as_str) {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(refusal);
        }
        for key in ["tool_calls", "function_call"] {
            if let Some(calls) = self.extra.get(key).filter(|v| !v.is_null()) {
                if !out.is_empty() {
                    out.push('\n');
                }
                // Serialize the whole tool-call payload so no function
                // name or argument can escape inspection regardless of
                // the provider-specific shape (tool-call ids left out).
                out.push_str(&crate::tool_calls::tool_calls_scan_text(calls));
            }
        }
        out
    }
}

/// One streamed delta event.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatChunk {
    pub id: String,
    pub model: String,
    /// The choice this delta belongs to (`n > 1`); `0` for the first. A
    /// renderer whose protocol has one answer per response drops the
    /// others.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub choice_index: u32,
    pub delta: ChatDelta,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<FinishReason>,
    /// The choice's streamed `logprobs`, verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Logprobs>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageStats>,
    /// See [`ChatResponse::provider_fields`].
    #[serde(default, skip_serializing_if = "ProviderFields::is_empty")]
    pub provider_fields: ProviderFields,
    /// The tier the upstream reported so far on this stream; see
    /// [`ChatResponse::service_tier`] for why it is not serialized.
    #[serde(skip)]
    pub service_tier: Option<ServiceTier>,
    /// Usage the upstream reported for the gateway's own accounting only,
    /// ahead of the event that reports it to the caller (Claude's
    /// `message_start` input and cache counts), so a stream that stops
    /// before its end is accounted as far as the upstream reported. Never
    /// serialized, and never rendered to a caller.
    #[serde(skip)]
    pub accounting_usage: Option<UsageStats>,
}

impl ChatChunk {
    /// Take `fallback` as the tier when this chunk's body reported none.
    pub fn with_fallback_service_tier(mut self, fallback: &Option<ServiceTier>) -> Self {
        if self.service_tier.is_none() {
            self.service_tier.clone_from(fallback);
        }
        self
    }

    /// Carries nothing of an answer but a finish reason or usage: no delta
    /// payload of any kind. The fields beside the answer
    /// ([`ProviderFields::response`]) are no part of it.
    pub fn has_no_payload(&self) -> bool {
        let d = &self.delta;
        d.role.is_none()
            && d.content.is_none()
            && d.tool_calls.is_none()
            && d.reasoning_content.is_none()
            && d.audio.is_none()
            && d.reasoning_blocks.is_empty()
            && d.extra.is_empty()
            && self.logprobs.is_none()
            && self.provider_fields.choice.is_empty()
    }

    /// Carries nothing but reasoning state a Chat Completions caller is
    /// never shown (anything but Claude's `thinking_blocks` fragments): no
    /// finish reason, usage, or delta payload of any other kind.
    pub fn carries_only_internal_state(&self) -> bool {
        let d = &self.delta;
        self.finish_reason.is_none()
            && self.usage.is_none()
            && !d.reasoning_blocks.is_empty()
            && d.reasoning_blocks
                .iter()
                .all(|b| crate::reasoning_state::thinking_block_delta(b).is_none())
            && d.role.is_none()
            && d.content.is_none()
            && d.tool_calls.is_none()
            && d.reasoning_content.is_none()
            && d.audio.is_none()
            && d.extra.is_empty()
            && self.logprobs.is_none()
            && self.provider_fields.is_empty()
    }

    /// This chunk as a renderer with one answer per response reads it: a
    /// later choice's delta, finish and logprobs are left out, and only
    /// what the stream as a whole reports (usage, tier) stays.
    pub fn first_choice_only(&self) -> std::borrow::Cow<'_, ChatChunk> {
        if self.choice_index == 0 {
            return std::borrow::Cow::Borrowed(self);
        }
        std::borrow::Cow::Owned(ChatChunk {
            id: self.id.clone(),
            model: self.model.clone(),
            choice_index: 0,
            delta: ChatDelta::default(),
            finish_reason: None,
            logprobs: None,
            usage: self.usage.clone(),
            provider_fields: ProviderFields {
                response: self.provider_fields.response.clone(),
                ..Default::default()
            },
            service_tier: self.service_tier.clone(),
            accounting_usage: self.accounting_usage.clone(),
        })
    }

    /// The `include_usage` terminal frame: usage and nothing else.
    pub fn is_usage_only(&self) -> bool {
        self.usage.is_some() && self.finish_reason.is_none() && self.has_no_payload()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatDelta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<Role>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    /// Reasoning-content slot the DP renders into `delta
    /// .reasoning_content` on the customer-visible SSE chunk. Populated
    /// by the Bridge after applying the
    /// [`response.reasoning_field`](aisix_core::ResponseOverrides::reasoning_field)
    /// path — issue #302 §5. `None` for upstreams that don't carry a
    /// reasoning field or where cp-api didn't configure a path. Matches
    /// DeepSeek's canonical `delta.reasoning_content` shape so the
    /// emitter is a passthrough.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// OpenAI's streamed audio output (`delta.audio`: `id`, `transcript`,
    /// `data`, `expires_at`), relayed as the upstream sent it — the
    /// streaming counterpart of the non-stream `message.audio`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<serde_json::Value>,
    /// Fragments of the upstream's reasoning-continuity state (see
    /// [`crate::reasoning_state`]). Never serialized with the chunk.
    #[serde(skip)]
    pub reasoning_blocks: Vec<ReasoningDelta>,
    /// Every other delta field an OpenAI-shape upstream streamed
    /// (`refusal`, `function_call`, `annotations`, …), relayed as sent.
    #[serde(default, flatten, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

// ─── Embeddings ──────────────────────────────────────────────────────────────

/// The vector returned on one embedding object. Untagged enum so JSON
/// round-trips OpenAI's documented `string | array` shape on the
/// `embedding` field (issue #393):
///
///   - `Float(vec![0.1, 0.2, ...])` → JSON array of numbers; what
///     OpenAI returns when the request carries
///     `encoding_format: "float"`.
///   - `Base64("BASE64STRING")` → JSON string; what OpenAI returns
///     when the request carries `encoding_format: "base64"` (the
///     SDK default). Stored verbatim — the gateway is a pure
///     pass-through for this field so callers who chose `base64`
///     for payload-size reasons see the same bytes the upstream
///     returned.
///
/// The wire layer does not translate between the two formats; the
/// embeddings handler encodes floats for a caller that asked for base64
/// ([`Self::into_base64`]).
///
/// Reference: <https://platform.openai.com/docs/api-reference/embeddings/object>.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingVector {
    Float(Vec<f32>),
    Base64(String),
}

impl EmbeddingVector {
    /// The vector as OpenAI's `encoding_format: "base64"`: the base64 text
    /// of its little-endian `f32`s.
    pub fn into_base64(self) -> Self {
        use base64::Engine;
        match self {
            Self::Float(values) => {
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                Self::Base64(base64::engine::general_purpose::STANDARD.encode(bytes))
            }
            encoded => encoded,
        }
    }
}

/// Single embedding object as returned by a provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingObject {
    pub index: u32,
    pub object: String,
    pub embedding: EmbeddingVector,
}

/// Normalised embedding request.
///
/// The `input` is either a single string or a list of strings. We
/// represent both as `Vec<String>` — single-string inputs are wrapped in
/// a one-element vec by the proxy handler before passing to a Bridge.
/// Per #162 / `docs/api-proxy.md` §4.4 ("both pass through"), the
/// original wire shape is preserved through `input_was_single` so the
/// bridge can serialise back to a single string when that's what the
/// caller sent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingRequest {
    /// The model name the caller addressed. Bridges take the upstream model
    /// id from the target's [`crate::BridgeContext`], never from here, so one
    /// request can be handed to every attempt without a per-target copy.
    pub model: String,
    /// Texts to embed. A single-string input is normalised to
    /// `vec![text]` by the proxy handler; bridges consult
    /// `input_was_single` to decide the upstream wire shape.
    pub input: Vec<String>,
    /// `true` iff the caller originally sent `input` as a single
    /// string (not an array). Bridges that forward to upstreams
    /// supporting both shapes (OpenAI does) MUST preserve this on
    /// the wire, per docs §4.4 "both pass through". Defaults to
    /// `false` when missing on round-trip deserialisation so older
    /// callers / round-tripped requests that always wrote arrays
    /// don't change behaviour silently.
    #[serde(default)]
    pub input_was_single: bool,
    /// Optional encoding hint forwarded verbatim (`float` / `base64`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<String>,
    /// Optional dimensions hint forwarded verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<u32>,
    /// The caller's embedding purpose for providers that take one (Cohere's
    /// `input_type`: `search_document`, `search_query`, `classification`,
    /// `clustering`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_type: Option<String>,
    /// The caller's requested embedding types for providers that take them
    /// (Cohere's `embedding_types`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_types: Option<serde_json::Value>,
    /// Have the upstream refuse a text over its input limit instead of
    /// embedding the front of it. Set by the gateway for its own calls;
    /// honoured where the upstream truncates by default and takes a switch
    /// (Vertex `autoTruncate`).
    #[serde(skip)]
    pub reject_truncation: bool,
    /// The caller's `input` when it is token ids (`[1, 2]` or
    /// `[[1, 2], [3]]`), verbatim; `input` is then empty. Only an
    /// OpenAI-wire upstream takes it; any other refuses the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_input: Option<TokenInput>,
    /// Every other field the caller sent (`user`, …), forwarded as is to
    /// an OpenAI-wire upstream.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Token ids to embed: one input, or several.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TokenInput {
    One(Vec<u64>),
    Many(Vec<Vec<u64>>),
}

impl EmbeddingRequest {
    /// Whether the caller is owed base64 vectors: it asked for them, and for
    /// no native representation other than floats.
    pub fn wants_base64(&self) -> bool {
        self.encoding_format.as_deref() == Some("base64")
            && self.embedding_types.as_ref().is_none_or(|types| {
                types
                    .as_array()
                    .is_some_and(|types| types.as_slice() == ["float"])
            })
    }

    /// Refuse token-id input on an upstream that takes text only.
    pub fn require_text_input(&self) -> Result<(), crate::BridgeError> {
        match self.token_input {
            Some(_) => Err(crate::BridgeError::InvalidRequest(
                "`input` as token ids is not supported for this model; send text".into(),
            )),
            None => Ok(()),
        }
    }
}

/// Normalised embedding response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    pub object: String,
    pub model: String,
    pub data: Vec<EmbeddingObject>,
    pub usage: EmbeddingUsage,
}

/// Provenance of the token counters on an embedding response.
///
/// Embedding providers may return vectors without a complete usage block.
/// `Reported` means the provider supplied the count needed to populate this
/// input-only response's counters; `Unavailable` keeps an absent count from
/// being mistaken for a provider-reported zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmbeddingUsageSource {
    Reported,
    #[default]
    Unavailable,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    pub prompt_tokens: u32,
    pub total_tokens: u32,
    /// The upstream's own total, verbatim; `0` when it reported none. A
    /// bridge fills `total_tokens` for the client from the prompt count, so
    /// only this is what the usage event records — see
    /// [`UsageStats::upstream_total_tokens`].
    #[serde(skip)]
    pub upstream_total_tokens: u32,
    /// Whether the upstream reported the prompt count and the total, a
    /// reported `0` included. Only a usage that reported neither is
    /// estimated.
    #[serde(skip)]
    pub prompt_reported: bool,
    #[serde(skip)]
    pub total_reported: bool,
    /// Internal provenance for telemetry. Client embedding response bodies
    /// retain their established OpenAI-compatible `usage` shape.
    #[serde(skip)]
    pub source: EmbeddingUsageSource,
}

#[cfg(test)]
mod tests {

    /// `ChatFormat::read` against the derived `Deserialize`, which it must
    /// follow in what it accepts and in every value.
    #[track_caller]
    fn read_as_derived(json: &str) -> bool {
        let mut derived = serde_json::Deserializer::from_str(json);
        let derived = ChatFormat::deserialize(&mut derived).ok();
        let read = ChatFormat::read(json);
        assert_eq!(format!("{read:?}"), format!("{derived:?}"), "{json}");
        read.is_some()
    }

    const FULL_REQUEST: &str = r#"{
        "model": "m\u00e9", "temperature": 0.7, "top_p": null, "max_tokens": 5, "stream": false,
        "messages": [
            {"role": "system", "content": "a \"b\"\n", "name": "n"},
            {"role": "user", "content": [{"type": "text", "text": "t"}], "content_blocks": [1, {"x": 2}]},
            {"role": "assistant", "content": null, "refusal": null, "thinking_blocks": [{"type": "thinking", "thinking": "h", "signature": "s"}],
             "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]},
            {"role": "tool", "tool_call_id": "c", "content": "r"},
            {"role": "developer", "n\u0061me": "escaped key", "x": -0.0, "x": 1e400000}
        ],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"b": 1, "a": [1.5, 18446744073709551615, -9]}}}],
        "seed": 1, "seed": 2, "gateway_strict_schema": true, "top_k": 3, "stream_options": {"include_usage": true}
    } and what follows"#;

    #[test]
    fn a_request_is_read_as_the_derived_code_reads_it() {
        let full = FULL_REQUEST.replace(", \"x\": 1e400000", "");
        assert!(read_as_derived(&full));
        for refused in [
            FULL_REQUEST,
            "",
            "[]",
            "null",
            "{}",
            r#"{"model": "m"}"#,
            r#"{"messages": []}"#,
            r#"["m", []]"#,
            r#"{"model": null, "messages": []}"#,
            r#"{"model": "m", "messages": [], "model": "m"}"#,
            r#"{"model": "m", "messages": [], "stream": null, "stream": null}"#,
            r#"{"model": "m", "messages": [], "stream": "true"}"#,
            r#"{"model": "m", "messages": [], "max_tokens": -1}"#,
            r#"{"model": "m", "messages": [], "max_tokens": 1.0}"#,
            r#"{"model": "m", "messages": [], "tools": [}"#,
            r#"{"model": "m", "messages": [{}]}"#,
            r#"{"model": "m", "messages": [["user", "x"]]}"#,
            r#"{"model": "m", "messages": [{"role": "robot", "content": "x"}]}"#,
            r#"{"model": "m", "messages": [{"role": "user", "content": 1}]}"#,
            r#"{"model": "m", "messages": [{"role": "user", "content": "x", "content": "x"}]}"#,
            r#"{"model": "m", "messages": [{"role": "user", "content_blocks": 1, "content_blocks": 1}]}"#,
            r#"{"model": "m", "messages": [{"role": "user", "name": 1}]}"#,
        ] {
            assert!(!read_as_derived(refused), "{refused}");
        }
        let deep = |n| {
            format!(
                r#"{{"model": "m", "messages": [], "x": {}1{}}}"#,
                "[".repeat(n),
                "]".repeat(n)
            )
        };
        assert!(read_as_derived(&deep(126)));
        assert!(!read_as_derived(&deep(127)));
    }

    #[test]
    fn a_named_field_that_is_there_twice_is_refused() {
        let request = [
            r#""model": "m""#,
            r#""messages": []"#,
            r#""temperature": 1"#,
            r#""top_p": 1"#,
            r#""max_tokens": 1"#,
            r#""stream": true"#,
        ];
        let message = [
            r#""role": "user""#,
            r#""content": null"#,
            r#""content_blocks": null"#,
            r#""name": "n""#,
            r#""tool_call_id": "c""#,
        ];
        let of_message = |m: String| format!(r#"{{"model": "m", "messages": [{{{m}}}]}}"#);
        assert!(read_as_derived(&format!("{{{}}}", request.join(","))));
        assert!(read_as_derived(&of_message(message.join(","))));
        for again in request {
            let twice = format!("{{{}, {again}}}", request.join(","));
            assert!(!read_as_derived(&twice), "{twice}");
        }
        for again in message {
            let twice = of_message(format!("{}, {again}", message.join(",")));
            assert!(!read_as_derived(&twice), "{twice}");
        }
    }

    /// The same for texts nobody thought of: the request above with bytes
    /// taken out, doubled and swapped.
    #[test]
    fn a_damaged_request_is_read_as_the_derived_code_reads_it() {
        let full = FULL_REQUEST.replace(", \"x\": 1e400000", "");
        let mut state = 7u64;
        let mut random = |below: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize % below
        };
        let mut accepted = 0;
        for _ in 0..4000 {
            let mut chars: Vec<char> = full.chars().collect();
            let (from, length) = (random(chars.len() - 80), random(80));
            let part: Vec<char> = chars[from..from + length].to_vec();
            match random(3) {
                0 => drop(chars.drain(from..from + length)),
                1 => drop(chars.splice(from..from, part)),
                _ => {
                    let to = random(chars.len());
                    chars.swap(from, to);
                }
            }
            accepted += usize::from(read_as_derived(&String::from_iter(chars)));
        }
        assert!((50..3950).contains(&accepted), "{accepted}");
    }

    /// A chunk whose only payload is state a Chat Completions caller is
    /// not shown is no frame; one with a Claude signature fragment is.
    #[test]
    fn only_unrenderable_state_is_internal() {
        use crate::reasoning_state::{
            Publisher, RawWire, ReasoningDelta, ReasoningItem, ReasoningOrigin,
        };
        let with = |item: ReasoningItem| ChatChunk {
            provider_fields: Default::default(),
            delta: ChatDelta {
                reasoning_blocks: vec![ReasoningDelta { index: 0, item }],
                ..ChatDelta::default()
            },
            id: String::new(),
            model: String::new(),
            choice_index: 0,
            finish_reason: None,
            logprobs: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        };
        let claude = ReasoningOrigin::new(Publisher::Claude, "pk");
        let other = ReasoningOrigin::new(Publisher::Other, "pk");
        let raw = serde_json::json!({"type": "server_tool_use"});
        assert!(
            with(ReasoningItem::raw(claude.clone(), RawWire::Anthropic, raw))
                .carries_only_internal_state()
        );
        assert!(with(ReasoningItem::redacted(other, "d".into())).carries_only_internal_state());
        assert!(!with(ReasoningItem::thinking(
            claude,
            String::new(),
            Some("sig".into())
        ))
        .carries_only_internal_state());
    }
    use super::*;

    #[test]
    fn reasoning_state_survives_the_cache_and_stays_out_of_the_message() {
        use crate::reasoning_state::{Publisher, RawWire, ReasoningItem, ReasoningOrigin};
        let mut message: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "assistant", "content": "a",
            "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "sig"}]
        }))
        .unwrap();
        assert!(!message.extra.contains_key("thinking_blocks"));
        assert_eq!(message.reasoning_blocks.len(), 1);
        message.reasoning_blocks.push(ReasoningItem::raw(
            ReasoningOrigin::new(Publisher::Other, "pk-9"),
            RawWire::Gemini,
            serde_json::json!({"text": "x", "thoughtSignature": "g"}),
        ));
        // Neither a captured message nor a forwarded one carries the state.
        let plain = serde_json::to_string(&message).unwrap();
        assert!(
            !plain.contains("sig") && !plain.contains("thoughtSignature"),
            "{plain}"
        );

        let response = ChatResponse {
            provider_fields: Default::default(),
            id: "r".into(),
            model: "m".into(),
            message: message.clone(),
            finish_reason: FinishReason::Stop,
            logprobs: None,
            more_choices: vec![ChatChoice {
                provider_fields: Default::default(),
                index: 1,
                message: message.clone(),
                finish_reason: FinishReason::Stop,
                logprobs: None,
            }],
            usage: UsageStats::default(),
            service_tier: None,
        };
        let cached: ChatResponse =
            serde_json::from_str(&serde_json::to_string(&response).unwrap()).unwrap();
        assert_eq!(cached.message.reasoning_blocks, message.reasoning_blocks);
        assert_eq!(
            cached.more_choices[0].message.reasoning_blocks,
            message.reasoning_blocks
        );
    }

    #[test]
    fn reasoning_part_slots_read_text_and_signature() {
        let mistral = serde_json::json!({"type": "thinking", "signature": "s",
            "thinking": [{"type": "text", "text": "a"}, {"type": "image", "url": "x"}]});
        let slots = reasoning_part_slots(&mistral);
        assert_eq!(slots.len(), 1);
        assert_eq!((slots[0].text, slots[0].signed), ("a", true));

        let databricks = serde_json::json!({"type": "reasoning", "summary": [
            {"type": "summary_text", "text": "b", "signature": ""},
            {"type": "summary_text", "text": "c", "signature": "s"}
        ]});
        let slots: Vec<(&str, bool)> = reasoning_part_slots(&databricks)
            .into_iter()
            .map(|s| (s.text, s.signed))
            .collect();
        assert_eq!(slots, [("b", false), ("c", true)]);

        // Anthropic's shape holds the text itself.
        let anthropic = serde_json::json!({"type": "thinking", "thinking": "a", "signature": "s"});
        let slots: Vec<(&str, bool)> = reasoning_part_slots(&anthropic)
            .into_iter()
            .map(|s| (s.text, s.signed))
            .collect();
        assert_eq!(slots, [("a", true)]);
        let unsigned = serde_json::json!({"type": "thinking", "thinking": "a", "signature": ""});
        assert!(!reasoning_part_slots(&unsigned)[0].signed);
        // A `summary` string is not a reasoning part.
        assert!(!is_reasoning_part(
            &serde_json::json!({"type": "reasoning", "summary": "a"})
        ));
    }

    #[test]
    fn an_assistant_turn_without_text_or_calls_is_silent() {
        let msg = |mut v: serde_json::Value| -> ChatMessage {
            v["role"] = "assistant".into();
            serde_json::from_value(v).unwrap()
        };
        let call = serde_json::json!({"id": "c", "type": "function",
            "function": {"name": "f", "arguments": "{}"}});
        for silent in [
            serde_json::json!({"content": ""}),
            serde_json::json!({"content": null, "tool_calls": [], "refusal": null}),
            serde_json::json!({"content": [{"type": "text", "text": " \n"}]}),
            serde_json::json!({"content": "", "reasoning_content": "t"}),
            serde_json::json!({"content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "t"}]}]}),
        ] {
            assert!(msg(silent.clone()).is_silent_turn(), "{silent}");
        }
        for (spoken, text) in [
            (serde_json::json!({"content": " a "}), Some(" a ")),
            (
                serde_json::json!({"content": "\n", "tool_calls": [call]}),
                None,
            ),
            (
                serde_json::json!({"content": null, "refusal": "no"}),
                Some("no"),
            ),
            (
                serde_json::json!({"content": [{"type": "refusal", "refusal": "no"}]}),
                Some("no"),
            ),
            (
                serde_json::json!({"content": "a", "refusal": "no"}),
                Some("a"),
            ),
        ] {
            let m = msg(spoken.clone());
            assert!(!m.is_silent_turn(), "{spoken}");
            assert_eq!(m.answer_text().as_deref(), text, "{spoken}");
        }
        assert!(!ChatMessage::user("").is_silent_turn());
    }

    #[test]
    fn chat_format_round_trips_through_json() {
        let f = ChatFormat {
            translated_from_other_api: true,
            tool_output_turns: vec![0],
            failed_tool_results: Vec::new(),
            responses_store: None,
            responses_reasoning_summary: None,
            raw: None,
            gateway_strict_schema: false,
            top_k: None,
            thinking_budget_tokens: None,
            thoughts_requested: false,
            model: "my-gpt4".into(),
            messages: vec![
                ChatMessage::system("you are helpful"),
                ChatMessage::user("hi"),
            ],
            temperature: Some(0.2),
            top_p: None,
            max_tokens: Some(100),
            stream: Some(true),
            extra: serde_json::Map::new(),
        };

        let json = serde_json::to_string(&f).unwrap();
        let back: ChatFormat = serde_json::from_str(&json).unwrap();
        assert!(!json.contains("translated_from_other_api"));
        assert!(!json.contains("tool_output_turns"));
        assert!(!back.translated_from_other_api);
        assert_eq!(back.model, "my-gpt4");
        assert_eq!(back.messages.len(), 2);
        assert_eq!(back.temperature, Some(0.2));
        assert!(back.is_streaming());
    }

    #[test]
    fn extras_capture_unknown_top_level_fields() {
        // `top_k` isn't a known field — it lands in `extra` so the Bridge
        // can decide whether to forward it to the upstream provider.
        let json = r#"{
            "model": "my-gpt4",
            "messages": [],
            "top_k": 40
        }"#;
        let f: ChatFormat = serde_json::from_str(json).unwrap();
        assert_eq!(f.extra.get("top_k").and_then(|v| v.as_u64()), Some(40));
    }

    #[test]
    fn is_streaming_defaults_to_false_when_unset() {
        let f = ChatFormat::new("m", vec![]);
        assert!(!f.is_streaming());
    }

    #[test]
    fn content_accepts_string() {
        let m: ChatMessage = serde_json::from_str(r#"{"role": "user", "content": "hi"}"#).unwrap();
        assert_eq!(m.content.as_deref(), Some("hi"));
        assert!(m.content_blocks.is_none());
    }

    #[test]
    fn chat_message_accepts_and_round_trips_developer_role() {
        let m: ChatMessage = serde_json::from_str(
            r#"{"role": "developer", "content": "Follow application instructions"}"#,
        )
        .expect("developer is a documented Chat Completions message role");

        let value = serde_json::to_value(m).unwrap();
        assert_eq!(value["role"], "developer");
        assert_eq!(value["content"], "Follow application instructions");
    }

    #[test]
    fn chat_message_rejects_unknown_and_mis_cased_roles() {
        for role in ["Developer", "tool_result"] {
            let raw = format!(r#"{{"role":"{role}","content":"x"}}"#);
            assert!(
                serde_json::from_str::<ChatMessage>(&raw).is_err(),
                "role {role:?} must remain invalid"
            );
        }
    }

    #[test]
    fn content_null_preserved_as_none() {
        // #395: `content: null` (OpenAI's assistant-with-tool_calls shape)
        // is preserved as `None` so it round-trips back to JSON `null`,
        // not `""`.
        let m: ChatMessage =
            serde_json::from_str(r#"{"role": "assistant", "content": null}"#).unwrap();
        assert_eq!(m.content, None);
        assert!(m.content_blocks.is_none());
    }

    #[test]
    fn content_accepts_typed_block_array_for_vision() {
        // OpenAI vision request shape per
        // <https://platform.openai.com/docs/guides/vision>.
        let m: ChatMessage = serde_json::from_str(
            r#"{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What's in this image?"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}}
                ]
            }"#,
        )
        .unwrap();
        // Concatenated text from text blocks (non-text blocks skipped).
        assert_eq!(m.text().as_deref(), Some("What's in this image?"));
        // Derived from the blocks, not stored beside them.
        assert_eq!(m.content, None);
        // Raw blocks preserved verbatim for forwarding.
        let blocks = m.content_blocks.expect("blocks should be Some");
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["type"], "text");
        assert_eq!(blocks[1]["type"], "image_url");
        assert_eq!(blocks[1]["image_url"]["url"], "https://example.com/cat.jpg");
    }

    #[test]
    fn content_array_with_only_image_blocks_yields_empty_text_but_keeps_blocks() {
        let m: ChatMessage = serde_json::from_str(
            r#"{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/x.jpg"}}
                ]
            }"#,
        )
        .unwrap();
        // An array of only non-text blocks yields empty-but-present text
        // (the array form is never `null`); blocks are preserved.
        assert_eq!(m.text().as_deref(), Some(""));
        // Derived from the blocks, not stored beside them.
        assert_eq!(m.content, None);
        assert!(m.content_blocks.is_some());
    }

    #[test]
    fn the_text_of_an_array_content_joins_its_blocks_by_role() {
        let m: ChatMessage = serde_json::from_str(
            r#"{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Total: 12"},
                    {"type": "text", "text": ""},
                    {"type": "text", "text": "34 items"}
                ]
            }"#,
        )
        .unwrap();
        assert_eq!(m.text().as_deref(), Some("Total: 12\n34 items"));
        // Derived from the blocks, not stored beside them.
        assert_eq!(m.content, None);
        let text = |role: &str, blocks: serde_json::Value| {
            let m: ChatMessage =
                serde_json::from_value(serde_json::json!({"role": role, "content": blocks}))
                    .unwrap();
            m.content_str().into_owned()
        };
        let two = serde_json::json!([
            {"type": "text", "text": "a"}, {"type": "text", "text": "b"}
        ]);
        for role in ["system", "developer", "tool"] {
            assert_eq!(text(role, two.clone()), "a\nb", "{role}");
        }
        // An answer comes in pieces of one passage.
        assert_eq!(text("assistant", two), "ab");
        let one = serde_json::json!([{"type": "text", "text": " a\n"}]);
        assert_eq!(text("user", one), " a\n");
    }

    #[test]
    fn a_block_array_message_serializes_with_its_text_as_before() {
        // Content capture and the cache store the serialized request, so
        // the derived text is written out as `content` exactly where the
        // stored copy used to be.
        let m: ChatMessage = serde_json::from_str(
            r#"{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"u"}},{"type":"text","text":"b"}],"name":"n"}"#,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_string(&m).unwrap(),
            r#"{"role":"user","content":"a\nb","content_blocks":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"u"}},{"type":"text","text":"b"}],"name":"n"}"#
        );
    }

    #[test]
    fn only_the_response_cache_reads_content_blocks_back() {
        // Sent by a client, the gateway's own field is discarded.
        let sent: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": "one",
            "content_blocks": [{"type": "text", "text": "two"}]
        }))
        .unwrap();
        assert_eq!(sent.content.as_deref(), Some("one"));
        assert_eq!(sent.content_blocks, None);
        assert!(!sent.extra.contains_key("content_blocks"));

        // A cached response keeps its parts, and its text once.
        let mut resp: ChatResponse = serde_json::from_value(serde_json::json!({
            "id": "1", "model": "m", "message": {"role": "assistant", "content": ""},
            "finish_reason": "stop", "usage": UsageStats::default()
        }))
        .unwrap();
        resp.message.content = None;
        resp.message.content_blocks = Some(vec![
            serde_json::json!({"type": "text", "text": "a"}),
            serde_json::json!({"type": "image_url", "image_url": {"url": "u"}}),
            serde_json::json!({"type": "text", "text": "b"}),
        ]);
        let stored = serde_json::to_string(&resp).unwrap();
        let back: ChatResponse = serde_json::from_str(&stored).unwrap();
        assert_eq!(back.message.content, None);
        assert_eq!(back.message.content_blocks, resp.message.content_blocks);
    }

    #[test]
    fn finish_reason_known_variants_are_snake_case() {
        let stop: FinishReason = serde_json::from_str(r#""stop""#).unwrap();
        let content_filter: FinishReason = serde_json::from_str(r#""content_filter""#).unwrap();
        assert_eq!(stop, FinishReason::Stop);
        assert_eq!(content_filter, FinishReason::ContentFilter);
    }

    #[test]
    fn usage_stats_saturates_total() {
        let u = UsageStats::new(u32::MAX, 10);
        assert_eq!(u.total_tokens, u32::MAX);
    }

    #[test]
    fn usage_stats_with_cache_folds_cache_into_total() {
        // #906: cache_creation / cache_read are input classes separate
        // from prompt_tokens, so the total is prompt + completion +
        // cache_creation + cache_read — not prompt + completion alone.
        let u = UsageStats::with_cache(10, 4, 200, 800);
        assert_eq!(u.prompt_tokens, 10);
        assert_eq!(u.completion_tokens, 4);
        assert_eq!(u.cache_creation_tokens, 200);
        assert_eq!(u.cache_read_tokens, 800);
        assert_eq!(u.total_tokens, 1014);
        // No cache present degrades to the plain prompt + completion total.
        assert_eq!(UsageStats::with_cache(10, 4, 0, 0).total_tokens, 14);
    }

    // ── Client-facing protocol projections ─────────────────────────
    //
    // The reporter's numbers from AISIX-Cloud#1447, used throughout so
    // the same call is followed across every source shape: 40 uncached
    // input + 30 cache write + 70 cache read + 10 output. Whoever
    // reports it, the model processed 140 input tokens and 150 total.
    const N: u32 = 40;
    const W: u32 = 30;
    const R: u32 = 70;
    const O: u32 = 10;

    /// What an Anthropic-shape upstream (anthropic, bedrock) stores.
    fn anthropic_shape() -> UsageStats {
        UsageStats::with_cache(N, O, W, R)
    }

    /// What an OpenAI-shape upstream (openai, azure, deepseek, gemini)
    /// stores for the SAME call: no cache-write concept, and the read is
    /// already inside `prompt_tokens`.
    fn openai_shape() -> UsageStats {
        UsageStats {
            prompt_tokens: N + W + R,
            completion_tokens: O,
            total_tokens: N + W + R + O,
            cached_prompt_tokens: R,
            ..UsageStats::default()
        }
    }

    #[test]
    fn projections_agree_on_total_input_across_source_shapes() {
        // The whole point of the projection layer: an OpenAI client and
        // an Anthropic client, in front of EITHER upstream shape, must
        // be told the model read the same 140 tokens.
        for u in [anthropic_shape(), openai_shape()] {
            assert_eq!(u.total_input_tokens(), N + W + R);
            assert_eq!(u.openai_prompt_tokens(), N + W + R);
            assert_eq!(
                u.anthropic_input_tokens()
                    + u.anthropic_cache_creation_input_tokens()
                    + u.anthropic_cache_read_input_tokens(),
                N + W + R,
                "Anthropic's three input counters must sum to the same input"
            );
        }
    }

    #[test]
    fn openai_projection_keeps_cached_a_subset_of_prompt() {
        for u in [anthropic_shape(), openai_shape()] {
            assert!(
                u.openai_cached_tokens() <= u.openai_prompt_tokens(),
                "cached_tokens > prompt_tokens is the contradiction #1447 reported"
            );
            assert_eq!(u.openai_cached_tokens(), R, "cache READ is the hit");
            assert_eq!(
                u.openai_total_tokens(),
                u.openai_prompt_tokens() + u.completion_tokens,
                "OpenAI clients decompose total into prompt + completion"
            );
            assert_eq!(u.openai_total_tokens(), N + W + R + O);
        }
    }

    #[test]
    fn anthropic_projection_keeps_input_free_of_cache() {
        // The cache READ is reportable by both shapes, so it converts
        // exactly either way.
        for u in [anthropic_shape(), openai_shape()] {
            assert_eq!(u.anthropic_cache_read_input_tokens(), R);
        }
        // OpenAI's raw write count is not Anthropic's additive creation
        // count. Non-hit OpenAI input remains plain Anthropic input.
        let ant = anthropic_shape();
        assert_eq!(ant.anthropic_input_tokens(), N);
        assert_eq!(ant.anthropic_cache_creation_input_tokens(), W);

        let oai = openai_shape();
        assert_eq!(oai.anthropic_input_tokens(), N + W);
        assert_eq!(oai.anthropic_cache_creation_input_tokens(), 0);
    }

    /// `total_tokens` is only recomputed when the projection moved
    /// tokens. Recomputing unconditionally erases whatever an upstream
    /// counted outside `prompt + completion` — including the extreme
    /// case of one that reports a bare total and no breakdown, which
    /// would have rendered as `0`.
    #[test]
    fn openai_total_defers_to_the_upstream_unless_the_shape_converted() {
        // Converted: the stored total was built under Anthropic
        // accounting, so it must not be relayed as-is.
        assert_eq!(anthropic_shape().openai_total_tokens(), N + W + R + O);
        // …and a Bedrock-style total that EXCLUDES the cache is likewise
        // recomputed rather than under-reported.
        let bedrock_like = UsageStats {
            prompt_tokens: N,
            completion_tokens: O,
            total_tokens: N + O,
            cache_creation_tokens: W,
            cache_read_tokens: R,
            ..UsageStats::default()
        };
        assert_eq!(bedrock_like.openai_total_tokens(), N + W + R + O);

        // Not converted: the upstream's own total stands, even when it
        // exceeds prompt + completion because the provider is counting
        // overhead we cannot see.
        let with_overhead = UsageStats {
            prompt_tokens: 1000,
            completion_tokens: 400,
            total_tokens: 1500,
            ..UsageStats::default()
        };
        assert_eq!(with_overhead.openai_total_tokens(), 1500);

        // The degenerate upstream: a total and nothing else.
        let total_only = UsageStats {
            total_tokens: 42,
            ..UsageStats::default()
        };
        assert_eq!(total_only.openai_total_tokens(), 42);

        // A missing total still falls back to the parts.
        let no_total = UsageStats {
            prompt_tokens: 7,
            completion_tokens: 3,
            ..UsageStats::default()
        };
        assert_eq!(no_total.openai_total_tokens(), 10);
    }

    /// The first turn of a cached conversation WRITES without reading.
    /// Those tokens are billed input, so they are inside
    /// `openai_prompt_tokens` — and if nothing names them the caller
    /// sees an unexplained increase it cannot price, since a write costs
    /// more than plain input.
    #[test]
    fn a_cache_write_without_a_read_is_still_reportable() {
        let write_only = UsageStats::with_cache(N, O, W, 0);
        assert_eq!(write_only.openai_prompt_tokens(), N + W);
        assert_eq!(write_only.openai_cached_tokens(), 0, "a write is not a hit");
        assert_eq!(write_only.anthropic_cache_creation_input_tokens(), W);
        assert_eq!(write_only.openai_total_tokens(), N + W + O);
    }

    #[test]
    fn projections_are_the_identity_without_any_cache() {
        let u = UsageStats::new(N, O);
        assert_eq!(u.openai_prompt_tokens(), N);
        assert_eq!(u.openai_cached_tokens(), 0);
        assert_eq!(u.openai_total_tokens(), N + O);
        assert_eq!(u.anthropic_input_tokens(), N);
        assert_eq!(u.anthropic_cache_read_input_tokens(), 0);
        assert_eq!(u.anthropic_cache_creation_input_tokens(), 0);
    }

    #[test]
    fn projections_sum_both_cache_families_on_a_mixed_aggregate() {
        // An ensemble fans out to members on different providers, and
        // `saturating_add` merges their usage into ONE client-facing
        // record — the only place both cache representations co-occur.
        // Picking whichever is non-zero (an easy shortcut when each
        // upstream fills exactly one family) would silently drop a whole
        // member's cache hit here.
        let mixed = anthropic_shape().saturating_add(&openai_shape());
        assert_eq!(mixed.openai_prompt_tokens(), 2 * (N + W + R));
        assert_eq!(mixed.openai_cached_tokens(), 2 * R);
        assert_eq!(mixed.openai_total_tokens(), 2 * (N + W + R + O));

        // The Anthropic side sums to the same 2 × 140 of input, but
        // splits it differently: that OpenAI member's non-hit input is
        // all plain input. Only the Anthropic member contributes an
        // additive cache-creation count.
        assert_eq!(mixed.anthropic_input_tokens(), N + (W + N));
        assert_eq!(mixed.anthropic_cache_read_input_tokens(), 2 * R);
        assert_eq!(mixed.anthropic_cache_creation_input_tokens(), W);
        assert_eq!(
            mixed.anthropic_input_tokens()
                + mixed.anthropic_cache_creation_input_tokens()
                + mixed.anthropic_cache_read_input_tokens(),
            2 * (N + W + R)
        );
    }

    /// A cache hit reports the stored usage as the miss did, so the cached
    /// form keeps every reported breakdown, and a reported `0` apart from a
    /// missing count.
    #[test]
    fn usage_survives_the_cached_form() {
        let u = UsageStats {
            reported: ReportedCounts {
                prompt: true,
                completion: false,
            },
            modality: ModalityTokens {
                prompt_audio_tokens: Some(0),
                ..ModalityTokens::NONE
            },
            cache_creation_ttl: CacheCreationTtl {
                cache_creation_1h_tokens: Some(3),
                ..CacheCreationTtl::NONE
            },
            openai_details: OpenAiUsageDetails {
                cached_tokens_reported: true,
                accepted_prediction_tokens: Some(0),
                ..OpenAiUsageDetails::default()
            },
            ..UsageStats::new(0, 0)
        };
        let back: UsageStats = serde_json::from_str(&serde_json::to_string(&u).unwrap()).unwrap();
        assert_eq!(back, u);
        assert_eq!(back.reported_prompt_tokens(), Some(0));
        assert_eq!(back.reported_completion_tokens(), None);
    }

    #[test]
    fn cache_creation_ttl_reads_only_a_reported_split() {
        let split =
            serde_json::json!({"ephemeral_5m_input_tokens": 20, "ephemeral_1h_input_tokens": 300});
        assert_eq!(
            CacheCreationTtl::from_anthropic(Some(&split)),
            CacheCreationTtl {
                cache_creation_5m_tokens: Some(20),
                cache_creation_1h_tokens: Some(300),
                ..CacheCreationTtl::NONE
            }
        );
        assert!(CacheCreationTtl::from_anthropic(None).is_empty());
        assert!(CacheCreationTtl::from_anthropic(Some(&serde_json::Value::Null)).is_empty());
        let short_only = serde_json::json!({"ephemeral_5m_input_tokens": 0});
        assert_eq!(
            serde_json::Value::Object(
                CacheCreationTtl::from_anthropic(Some(&short_only)).anthropic_details()
            ),
            short_only
        );

        assert_eq!(
            CacheCreationTtl::from_converse_details([("5m", 20), ("1h", 300)], 320),
            CacheCreationTtl {
                cache_creation_5m_tokens: Some(20),
                cache_creation_1h_tokens: Some(300),
                ..CacheCreationTtl::NONE
            }
        );
        // A breakdown that does not account for the whole write, or carries
        // a lifetime this gateway does not know, is no split at all.
        assert!(CacheCreationTtl::from_converse_details([("1h", 300)], 320).is_empty());
        assert!(
            CacheCreationTtl::from_converse_details([("1h", 300), ("24h", 20)], 320).is_empty()
        );
        assert!(CacheCreationTtl::from_converse_details([], 320).is_empty());

        let one_hour = CacheCreationTtl {
            cache_creation_5m_tokens: None,
            cache_creation_1h_tokens: Some(300),
            ..CacheCreationTtl::NONE
        };
        assert_eq!(
            one_hour.accounting_for(300, 0),
            CacheCreationTtl {
                cache_creation_5m_tokens: Some(0),
                cache_creation_1h_tokens: Some(300),
                ..CacheCreationTtl::NONE
            }
        );
        assert!(one_hour.accounting_for(320, 0).is_empty());
        let zeros = CacheCreationTtl {
            cache_creation_5m_tokens: Some(0),
            cache_creation_1h_tokens: Some(0),
            ..CacheCreationTtl::NONE
        };
        assert!(zeros.accounting_for(0, 0).is_empty());
    }

    #[test]
    fn cache_write_ttl_keeps_each_reported_lifetime_within_the_total() {
        let read =
            |v: serde_json::Value| CacheCreationTtl::from_openai_cache_write_details(Some(&v));
        let both = read(serde_json::json!({"ttl_30m_tokens": 0, "ttl_12h_tokens": 7000}));
        assert_eq!(
            both,
            CacheCreationTtl {
                cache_write_30m_tokens: Some(0),
                cache_write_12h_tokens: Some(7000),
                ..CacheCreationTtl::NONE
            }
        );
        let twelve_h_only = read(serde_json::json!({"ttl_12h_tokens": 5000}));
        assert_eq!(twelve_h_only.cache_write_30m_tokens, None);
        assert_eq!(twelve_h_only.cache_write_12h_tokens, Some(5000));
        let bad_30m = read(serde_json::json!({"ttl_30m_tokens": "x", "ttl_12h_tokens": 1}));
        assert_eq!(bad_30m.cache_write_30m_tokens, None);
        assert_eq!(bad_30m.cache_write_12h_tokens, Some(1));
        assert!(CacheCreationTtl::from_openai_cache_write_details(None).is_empty());

        assert_eq!(both.accounting_for(0, 7000), both);
        // Parts short of the total stand as reported; the rest is the total's.
        assert_eq!(both.accounting_for(0, 9000), both);
        assert_eq!(twelve_h_only.accounting_for(0, 7000), twelve_h_only);
        // Parts above the total, or no write at all, are no split.
        assert!(both.accounting_for(0, 6999).is_empty());
        assert!(both.accounting_for(0, 0).is_empty());
        // The two pairs settle independently.
        let mixed = CacheCreationTtl {
            cache_creation_5m_tokens: Some(1),
            cache_creation_1h_tokens: Some(2),
            ..both
        };
        assert_eq!(mixed.accounting_for(4, 7000), both);
        assert_eq!(mixed.without_cache_creation(), both);
    }

    #[test]
    fn usage_stats_saturating_add_sums_every_field() {
        let a = UsageStats {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
            cached_prompt_tokens: 2,
            cache_write_tokens: Some(3),
            reasoning_tokens: 3,
            cache_creation_tokens: 1,
            cache_read_tokens: 4,
            prompt_cache_hit_tokens: Some(2),
            prompt_cache_miss_tokens: None,
            upstream_total_tokens: 15,
            reasoning_folded_into_completion: 3,
            modality: ModalityTokens {
                prompt_audio_tokens: Some(4),
                ..ModalityTokens::NONE
            },
            cache_creation_ttl: CacheCreationTtl {
                cache_creation_5m_tokens: Some(0),
                cache_creation_1h_tokens: Some(1),
                ..CacheCreationTtl::NONE
            },
            openai_details: OpenAiUsageDetails {
                accepted_prediction_tokens: Some(2),
                rejected_prediction_tokens: Some(0),
                ..OpenAiUsageDetails::default()
            },
            reported: ReportedCounts {
                prompt: true,
                completion: false,
            },
        };
        let b = UsageStats {
            prompt_tokens: 20,
            completion_tokens: 7,
            total_tokens: 27,
            cached_prompt_tokens: 1,
            cache_write_tokens: Some(5),
            reasoning_tokens: 0,
            cache_creation_tokens: 0,
            cache_read_tokens: 6,
            prompt_cache_hit_tokens: None,
            prompt_cache_miss_tokens: Some(8),
            upstream_total_tokens: 27,
            reasoning_folded_into_completion: 0,
            modality: ModalityTokens {
                prompt_audio_tokens: Some(6),
                completion_image_tokens: Some(1),
                ..ModalityTokens::NONE
            },
            cache_creation_ttl: CacheCreationTtl::NONE,
            openai_details: OpenAiUsageDetails {
                accepted_prediction_tokens: Some(5),
                prompt_text_tokens: Some(7),
                ..OpenAiUsageDetails::default()
            },
            reported: ReportedCounts {
                prompt: false,
                completion: true,
            },
        };
        let sum = a.saturating_add(&b);
        assert_eq!(sum.reported, ReportedCounts::BOTH);
        assert_eq!(
            sum.openai_details,
            OpenAiUsageDetails {
                accepted_prediction_tokens: Some(7),
                rejected_prediction_tokens: Some(0),
                prompt_text_tokens: Some(7),
                ..OpenAiUsageDetails::default()
            }
        );
        assert_eq!(sum.cache_creation_ttl, a.cache_creation_ttl);
        assert_eq!(
            sum.modality,
            ModalityTokens {
                prompt_audio_tokens: Some(10),
                prompt_image_tokens: None,
                completion_audio_tokens: None,
                completion_image_tokens: Some(1),
            }
        );
        assert_eq!(sum.prompt_tokens, 30);
        assert_eq!(sum.completion_tokens, 12);
        assert_eq!(sum.total_tokens, 42);
        assert_eq!(sum.cached_prompt_tokens, 3);
        assert_eq!(sum.cache_write_tokens, Some(8));
        assert_eq!(sum.reasoning_tokens, 3);
        assert_eq!(sum.cache_creation_tokens, 1);
        assert_eq!(sum.cache_read_tokens, 10);
        // None + Some(8) = Some(8); Some(2) + None = Some(2). None + None stays None.
        assert_eq!(sum.prompt_cache_hit_tokens, Some(2));
        assert_eq!(sum.prompt_cache_miss_tokens, Some(8));
        assert_eq!(sum.upstream_total_tokens, 42);
        assert_eq!(sum.reasoning_folded_into_completion, 3);
        assert_eq!(
            UsageStats::default()
                .saturating_add(&UsageStats::default())
                .prompt_cache_hit_tokens,
            None,
        );
        // Saturates instead of overflowing.
        assert_eq!(
            UsageStats::new(u32::MAX, 0)
                .saturating_add(&UsageStats::new(10, 0))
                .prompt_tokens,
            u32::MAX,
        );
    }

    /// An aggregate's upstream total is the upstreams' own only when every
    /// contributor reported one. An ensemble member that reported none
    /// (Anthropic) must zero the sum: a partial sum is a number no upstream
    /// stated, and cp-api would read it as a billing identity.
    #[test]
    fn upstream_total_sums_only_when_every_contributor_reported_one() {
        let reported = UsageStats {
            upstream_total_tokens: 150,
            ..UsageStats::new(100, 50)
        };
        let unreported = UsageStats::with_cache(10, 5, 0, 0);
        assert_eq!(unreported.upstream_total_tokens, 0);
        assert_eq!(
            reported.saturating_add(&unreported).upstream_total_tokens,
            0
        );
        assert_eq!(
            unreported.saturating_add(&reported).upstream_total_tokens,
            0
        );
        assert_eq!(
            reported.saturating_add(&reported).upstream_total_tokens,
            300
        );
    }

    /// The streamed counterpart: cumulative frames keep the latest total,
    /// but one usage frame without a total makes the stream's total
    /// unreported, wherever it falls.
    #[test]
    fn stream_upstream_total_keeps_the_latest_only_while_every_frame_reports_one() {
        let run = |frames: &[u32]| {
            let mut acc = None;
            for f in frames {
                merge_stream_upstream_total(&mut acc, *f);
            }
            acc.unwrap_or(0)
        };
        assert_eq!(run(&[]), 0);
        assert_eq!(run(&[120, 150]), 150);
        assert_eq!(run(&[0, 150]), 0);
        assert_eq!(run(&[120, 0]), 0);
    }

    #[test]
    fn recorded_completion_removes_only_the_folded_reasoning() {
        // prompt 100, candidates 20, thoughts 30, total 150: additive.
        assert_eq!(recorded_completion_tokens(100, 50, 30, 30, 150), 20);
        assert_eq!(recorded_completion_tokens(100, 50, 30, 0, 150), 50);
        // #419 zeroes the completion (and reasoning) of a stream nobody
        // received.
        assert_eq!(recorded_completion_tokens(100, 0, 0, 30, 150), 0);
        // Without the upstream's total nothing marks the reasoning as
        // beside the completion, so the folded count stands.
        assert_eq!(recorded_completion_tokens(100, 50, 30, 30, 0), 50);
        // A total the unfolded row does not add up to reads as the subset
        // shape too.
        assert_eq!(recorded_completion_tokens(100, 50, 30, 30, 160), 50);
        // A thinking-only frame whose total has not caught up (candidates
        // 0, thoughts 30, total == prompt).
        assert_eq!(recorded_completion_tokens(100, 30, 30, 30, 100), 30);
    }

    #[test]
    fn usage_stats_deserializes_old_shape_without_native_cache_fields() {
        let old = r#"{
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "cached_prompt_tokens": 40,
            "reasoning_tokens": 5,
            "cache_creation_tokens": 0,
            "cache_read_tokens": 0
        }"#;
        let u: UsageStats =
            serde_json::from_str(old).expect("old-shape UsageStats must deserialize");
        assert_eq!(u.reported_prompt_tokens(), Some(100));
        assert_eq!(u.reported, ReportedCounts::default());
        assert!(u.modality.is_empty());
        assert!(u.cache_creation_ttl.is_empty());
        assert!(u.openai_details.is_empty());
        assert_eq!(u.cached_prompt_tokens, 40);
        assert_eq!(u.prompt_cache_hit_tokens, None);
        assert_eq!(u.prompt_cache_miss_tokens, None);
    }

    #[test]
    fn message_constructors_set_role() {
        assert_eq!(ChatMessage::system("x").role, Role::System);
        assert_eq!(ChatMessage::developer("x").role, Role::Developer);
        assert_eq!(ChatMessage::user("x").role, Role::User);
        assert_eq!(ChatMessage::assistant("x").role, Role::Assistant);
    }

    // ---- regression coverage for issue #110 -------------------------
    // Standard OpenAI / LangChain SDKs replay full conversation history
    // including assistant tool_calls / refusal / audio fields. Until
    // this fix the gateway answered such requests with HTTP 422 because
    // ChatMessage was deny_unknown_fields. The tests below pin the new
    // contract: deserialise, round-trip on serialise, and accept null
    // content.

    #[test]
    fn chat_message_accepts_assistant_with_tool_calls() {
        let json = r#"{
            "role": "assistant",
            "content": null,
            "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{}"}}
            ]
        }"#;
        let m: ChatMessage = serde_json::from_str(json).expect("must accept tool_calls");
        assert_eq!(m.role, Role::Assistant);
        assert_eq!(m.content, None); // null preserved as None (#395)
        assert!(m.extra.contains_key("tool_calls"));
    }

    #[test]
    fn chat_message_accepts_refusal_field() {
        // OpenAI added `refusal` 2024-08 for safety-refused completions.
        let json = r#"{
            "role": "assistant",
            "content": "",
            "refusal": "I can't help with that."
        }"#;
        let m: ChatMessage = serde_json::from_str(json).expect("must accept refusal");
        assert_eq!(
            m.extra.get("refusal").and_then(|v| v.as_str()),
            Some("I can't help with that.")
        );
    }

    #[test]
    fn chat_message_accepts_audio_field() {
        // 4o-audio outputs include an `audio` block on assistant messages.
        let json = r#"{
            "role": "assistant",
            "content": "",
            "audio": {"id": "audio_1", "data": "...", "transcript": "hi"}
        }"#;
        let m: ChatMessage = serde_json::from_str(json).expect("must accept audio");
        assert!(m.extra.get("audio").and_then(|v| v.as_object()).is_some());
    }

    #[test]
    fn chat_message_accepts_null_content() {
        // The OpenAI assistant-with-tool_calls shape uses content: null;
        // we preserve it as `None` (#395) so it round-trips to JSON null.
        // Bridges that can't accept null (Anthropic, Gemini) read
        // `content_str()` which maps `None → ""`.
        let json = r#"{"role": "assistant", "content": null}"#;
        let m: ChatMessage = serde_json::from_str(json).expect("must accept null content");
        assert_eq!(m.content, None);
        assert_eq!(m.content_str(), "");
    }

    #[test]
    fn chat_message_round_trips_full_openai_history_with_tool_calls() {
        // Full history shape the OpenAI SDK replays after a tool round.
        let json = r#"[
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null,
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "w", "arguments": "{}"}}]},
            {"role": "tool", "content": "75F", "tool_call_id": "c1"},
            {"role": "user", "content": "tomorrow?"}
        ]"#;
        let msgs: Vec<ChatMessage> =
            serde_json::from_str(json).expect("OpenAI replay history must parse");
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[1].role, Role::Assistant);
        assert!(msgs[1].extra.contains_key("tool_calls"));
        assert_eq!(msgs[2].tool_call_id.as_deref(), Some("c1"));

        // Re-serialise; tool_calls survives via the flatten extra map.
        let back = serde_json::to_string(&msgs).unwrap();
        assert!(
            back.contains("\"tool_calls\""),
            "tool_calls must round-trip through Serialize: {back}"
        );
    }

    #[test]
    fn chat_chunk_omits_optional_fields_on_wire() {
        let chunk = ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "cmpl-1".into(),
            model: "m".into(),
            delta: ChatDelta {
                reasoning_blocks: Vec::new(),
                extra: Default::default(),
                role: None,
                content: Some("hello".into()),
                tool_calls: None,
                reasoning_content: None,
                audio: None,
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        };
        let json = serde_json::to_string(&chunk).unwrap();
        assert!(!json.contains("\"finish_reason\""));
        assert!(!json.contains("\"usage\""));
        assert!(json.contains("\"content\":\"hello\""));
    }

    #[test]
    fn chat_response_heap_bytes_counts_every_heap_owning_field() {
        use crate::reasoning_state::{Publisher, RawWire, ReasoningItem, ReasoningOrigin};

        let base = ChatResponse {
            provider_fields: Default::default(),
            id: String::new(),
            model: String::new(),
            message: ChatMessage {
                role: Role::Assistant,
                content: None,
                content_blocks: None,
                name: None,
                tool_call_id: None,
                extra: serde_json::Map::new(),
                reasoning_blocks: Vec::new(),
            },
            finish_reason: FinishReason::Stop,
            logprobs: None,
            more_choices: Vec::new(),
            usage: UsageStats::default(),
            service_tier: None,
        };
        assert_eq!(base.heap_bytes(), 0);

        let assert_counted = |mutate: fn(&mut ChatResponse)| {
            let mut r = base.clone();
            mutate(&mut r);
            assert!(
                r.heap_bytes() >= 4096,
                "heap_bytes={} < 4096",
                r.heap_bytes()
            );
        };

        assert_counted(|r| r.id = String::with_capacity(4096));
        assert_counted(|r| r.model = String::with_capacity(4096));
        assert_counted(|r| r.message.content = Some(String::with_capacity(4096)));
        assert_counted(|r| {
            r.message.content_blocks = Some(vec![serde_json::json!({"text": "x".repeat(4096)})]);
        });
        assert_counted(|r| r.message.name = Some(String::with_capacity(4096)));
        assert_counted(|r| r.message.tool_call_id = Some(String::with_capacity(4096)));
        assert_counted(|r| {
            r.message
                .extra
                .insert("tool_calls".into(), serde_json::json!(["x".repeat(4096)]));
        });
        assert_counted(|r| r.finish_reason = FinishReason::Other(String::with_capacity(4096)));
        assert_counted(|r| r.logprobs = Some(Logprobs::of(&["x".repeat(4096)]).unwrap()));
        assert_counted(|r| {
            r.service_tier = Some(ServiceTier::Native(String::with_capacity(4096)));
        });
        assert_counted(|r| {
            r.message.reasoning_blocks.push(ReasoningItem::thinking(
                ReasoningOrigin::new(Publisher::Claude, &"p".repeat(4096)),
                String::new(),
                None,
            ));
        });
        assert_counted(|r| {
            r.message.reasoning_blocks.push(ReasoningItem::thinking(
                ReasoningOrigin::new(Publisher::Claude, ""),
                "t".repeat(4096),
                None,
            ));
        });
        assert_counted(|r| {
            r.message.reasoning_blocks.push(ReasoningItem::thinking(
                ReasoningOrigin::new(Publisher::Claude, ""),
                String::new(),
                Some("s".repeat(4096)),
            ));
        });
        assert_counted(|r| {
            r.message.reasoning_blocks.push(ReasoningItem::redacted(
                ReasoningOrigin::new(Publisher::Claude, ""),
                "r".repeat(4096),
            ));
        });
        assert_counted(|r| {
            r.message.reasoning_blocks.push(ReasoningItem::raw(
                ReasoningOrigin::new(Publisher::Claude, ""),
                RawWire::Responses,
                serde_json::json!({"encrypted_content": "e".repeat(4096)}),
            ));
        });
        assert_counted(|r| {
            r.more_choices.push(ChatChoice {
                provider_fields: Default::default(),
                index: 1,
                message: ChatMessage::assistant("c".repeat(4096)),
                finish_reason: FinishReason::Stop,
                logprobs: None,
            });
        });
        assert_counted(|r| {
            r.service_tier = Some(ServiceTier::OpenAi(String::with_capacity(4096)));
        });
        assert_counted(|r| r.more_choices = Vec::with_capacity(64));
        assert_counted(|r| r.message.content_blocks = Some(Vec::with_capacity(256)));
        assert_counted(|r| r.message.reasoning_blocks = Vec::with_capacity(128));
        assert_counted(|r| {
            r.message
                .extra
                .insert("k".repeat(4096), serde_json::Value::Null);
        });
        assert_counted(|r| {
            r.more_choices.push(ChatChoice {
                provider_fields: Default::default(),
                index: 1,
                message: ChatMessage::assistant(""),
                finish_reason: FinishReason::Other(String::with_capacity(4096)),
                logprobs: None,
            });
        });
        assert_counted(|r| {
            r.more_choices.push(ChatChoice {
                provider_fields: Default::default(),
                index: 1,
                message: ChatMessage::assistant(""),
                finish_reason: FinishReason::Stop,
                logprobs: Some(Logprobs::of(&["x".repeat(4096)]).unwrap()),
            });
        });

        let mut with_tier = base.clone();
        with_tier.service_tier = Some(ServiceTier::OpenAi(String::with_capacity(4096)));
        assert_eq!(with_tier.cached_heap_bytes(), 0);
        with_tier.message.content = Some(String::with_capacity(4096));
        assert!(with_tier.cached_heap_bytes() >= 4096);
    }

    #[test]
    fn logprobs_are_kept_as_one_line_of_the_json_they_came_as() {
        let read = |json: &str| serde_json::from_str::<Option<Logprobs>>(json).unwrap();
        let text = |json: &str| read(json).unwrap().as_str().to_owned();
        assert_eq!(
            text("{\n  \"content\": [ {\"token\": \" a\\\" \\\\\", \"logprob\" : -1.50 } ],\r\n\t\"refusal\": null\n}"),
            r#"{"content":[{"token":" a\" \\","logprob":-1.50}],"refusal":null}"#
        );
        assert_eq!(text(r#"{"content":[]}"#), r#"{"content":[]}"#);
        assert!(read("null").is_none());
        assert_eq!(serde_json::to_string(&Logprobs::null()).unwrap(), "null");
    }
}
