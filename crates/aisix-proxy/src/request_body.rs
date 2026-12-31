//! The body of a model request, parsed no further than the request needs.
//!
//! Where client and upstream speak the same protocol, the gateway mostly
//! needs a few top-level fields of a request and another model name in it.
//! [`RequestBody::read`] walks over the rest once without building it, and
//! the upstream gets the client's own bytes ([`Unparsed::with_model`]).
//!
//! Two rules keep that from changing what a request does:
//!
//! - Nobody can mistake content that was not parsed for content that is not
//!   there. [`RequestBody::get`] answers for every field and parses the
//!   request when it has to, and a request that was parsed is written by the
//!   gateway as it always was: [`RequestBody::unparsed`] is `None` from then
//!   on. So a guardrail, a semantic router, content capture or an upstream
//!   of another protocol takes the client's bytes out of use by reading.
//! - The walk is serde_json's own parse, with its limits and its errors, and
//!   refuses more than that: a repeated key at any depth, a key or an id
//!   written with escapes, an integer beyond 64 bits. A request it refuses is
//!   read as a whole, which also words the error of a broken one.

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use aisix_core::{AisixSnapshot, ApiSurface, Model, ProviderKey};
use aisix_gateway::chat::effort_asks_for_thoughts;
use aisix_gateway::{tool_calls, Bridge, ChatFormat, ChatText, ChatTextNeeds};
use axum::body::Bytes;
use axum::extract::rejection::JsonRejection;
use memchr::memmem;
use serde::de::{DeserializeSeed, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};

use crate::auth::AuthenticatedKey;
use crate::json::{JsonRequest, Unread};
use crate::state::ProxyState;
use crate::token_estimate::PromptInput;

/// The fields of a Messages request that are walked over, not parsed.
pub(crate) const MESSAGES_CONTENT: &[&str] = &["messages", "system", "tools"];

/// Those of a Responses request. The last two can hold an id the gateway
/// sealed, which the walk looks for.
pub(crate) const RESPONSES_CONTENT: &[&str] = &[
    "input",
    "instructions",
    "tools",
    "previous_response_id",
    "prompt_cache_options",
];

/// Those of a Chat Completions request.
pub(crate) const CHAT_CONTENT: &[&str] = &["messages", "tools"];

pub(crate) struct RequestBody<T = Value> {
    /// `None` when the request was read as a whole, and once it may have been
    /// changed.
    unparsed: Option<Unparsed>,
    parsed: OnceLock<T>,
}

/// What a request is parsed into.
pub(crate) trait Request: JsonRequest {
    /// How the bytes are walked over.
    fn walk(bytes: &Bytes, content: &'static [&'static str]) -> Option<Unparsed> {
        Unparsed::walk(bytes, content)
    }

    fn read_whole(body: Unread<Self>) -> Result<Self, JsonRejection> {
        body.read()
    }
}

impl Request for Value {}

impl Request for ChatFormat {
    fn walk(bytes: &Bytes, content: &'static [&'static str]) -> Option<Unparsed> {
        Unparsed::walk_chat(bytes, content)
    }

    fn read_whole(body: Unread<Self>) -> Result<Self, JsonRejection> {
        let mut request = body.read()?;
        request.thoughts_requested =
            effort_asks_for_thoughts(request.extra.get("reasoning_effort"));
        Ok(request)
    }
}

/// A request as the client sent it, with what the walk over it found.
pub(crate) struct Unparsed {
    bytes: Bytes,
    /// The value of `model` in `bytes`, quotes included.
    model: Range<usize>,
    /// The key `max_tokens` in `bytes`, quotes included.
    token_cap: Option<Range<usize>>,
    /// Where the role of each of the assistant's messages without a `content`
    /// is. The gateway writes one, with nothing in it.
    no_content: Vec<Range<usize>>,
    /// The top-level fields that are not content.
    fields: Map<String, Value>,
    content: &'static [&'static str],
    pub(crate) found: Found,
}

/// What of a request's content the gateway may have to act on. A flag that
/// is not set is certain; one that is set only asks for the parsed request.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Found {
    /// Something the gateway handed out: a sealed id, tagged ciphertext,
    /// carried reasoning state, a tool-call id with a thought signature.
    pub gateway_state: bool,
    /// The billing line of Claude Code.
    pub billing_line: bool,
    /// Something Claude refuses in the content of a history: a thinking block
    /// without a signature, or a tool-call id with other characters than
    /// Claude's.
    pub refused_by_claude: bool,
    /// Tools declared in a Responses input item.
    pub additional_tools: bool,
    /// OpenAI's image generation tool.
    pub image_tool: bool,
    /// A Chat message of the role `developer`.
    pub developer_role: bool,
}

impl Found {
    const ANYTHING: Self = Self {
        gateway_state: true,
        billing_line: true,
        refused_by_claude: true,
        additional_tools: true,
        image_tool: true,
        developer_role: true,
    };
}

impl<T: Request> RequestBody<T> {
    /// Read `body` as [`crate::json::Json`] does. `may_forward` tells from
    /// the bytes whether the request can go on as it is; asked only to spare
    /// every other one the walk.
    pub(crate) fn read(
        body: Unread<T>,
        content: &'static [&'static str],
        may_forward: impl FnOnce(&[u8]) -> bool,
    ) -> Result<Self, JsonRejection> {
        if let Unread::Bytes(bytes) = &body {
            if let Some(unparsed) = may_forward(bytes)
                .then(|| T::walk(bytes, content))
                .flatten()
            {
                return Ok(Self {
                    unparsed: Some(unparsed),
                    parsed: OnceLock::new(),
                });
            }
        }
        Ok(Self {
            unparsed: None,
            parsed: OnceLock::from(T::read_whole(body)?),
        })
    }

    /// The parsed request. The gateway writes what it sends from here on.
    pub(crate) fn value(&self) -> &T {
        self.parsed.get_or_init(|| {
            let unparsed = self.unparsed.as_ref().expect("one of the two is there");
            T::read_whole(Unread::Bytes(unparsed.bytes.clone()))
                .unwrap_or_else(|_| unreachable!("the walk was a parse of these bytes"))
        })
    }

    /// [`Self::value`], to change it.
    pub(crate) fn value_mut(&mut self) -> &mut T {
        self.value();
        self.unparsed = None;
        self.parsed.get_mut().expect("parsed above")
    }

    /// The client's own bytes, as long as nobody has asked for the parsed
    /// request.
    pub(crate) fn unparsed(&self) -> Option<&Unparsed> {
        let parsed = self.parsed.get().is_some();
        self.unparsed.as_ref().filter(|_| !parsed)
    }

    /// What the walk found, and anything at all for a request that is parsed.
    pub(crate) fn found(&self) -> Found {
        self.unparsed().map_or(Found::ANYTHING, |body| body.found)
    }
}

impl RequestBody {
    /// A top-level field, whichever it is.
    pub(crate) fn get(&self, key: &str) -> Option<&Value> {
        match self.unparsed() {
            Some(body) if !body.content.contains(&key) => body.fields.get(key),
            _ => self.value().get(key),
        }
    }

    pub(crate) fn is_object(&self) -> bool {
        self.unparsed().is_some() || self.value().is_object()
    }

    /// Whether the client asked for a stream.
    pub(crate) fn streams(&self) -> bool {
        self.get("stream") == Some(&Value::Bool(true))
    }
}

impl RequestBody<ChatFormat> {
    pub(crate) fn model(&self) -> &str {
        match self.unparsed() {
            Some(body) => body.fields["model"].as_str().unwrap_or_default(),
            None => &self.value().model,
        }
    }

    pub(crate) fn has_messages(&self) -> bool {
        // The walk refuses a request without.
        self.unparsed().is_some() || !self.value().messages.is_empty()
    }

    pub(crate) fn is_streaming(&self) -> bool {
        match self.unparsed() {
            Some(body) => body.streams(),
            None => self.value().is_streaming(),
        }
    }

    /// A top-level field that [`ChatFormat`] has no field for.
    pub(crate) fn extra(&self, key: &str) -> Option<&Value> {
        match self.unparsed() {
            Some(body) if !body.content.contains(&key) => body.fields.get(key),
            _ => self.value().extra.get(key),
        }
    }

    /// [`ChatFormat::include_usage`]
    pub(crate) fn include_usage(&self) -> bool {
        self.extra("stream_options")
            .and_then(|options| options.get("include_usage"))
            == Some(&Value::Bool(true))
    }

    pub(crate) fn params(&self) -> aisix_obs::GenAiRequestParams {
        match self.unparsed() {
            Some(body) => aisix_obs::GenAiRequestParams::from_openai_chat(&body.fields),
            None => crate::span_facts::chat_params(self.value()),
        }
    }

    /// The request as an estimate of its tokens reads it, by `of` if it is
    /// parsed. A stream keeps it to the end, so it does not share the buffer
    /// the request was read into, which may be much larger.
    pub(crate) fn prompt(&self, of: impl FnOnce(&ChatFormat) -> PromptInput) -> PromptInput {
        match self.unparsed() {
            Some(body) => PromptInput::ChatWire(Bytes::copy_from_slice(&body.bytes)),
            None => of(self.value()),
        }
    }
}

impl From<ChatFormat> for RequestBody<ChatFormat> {
    fn from(request: ChatFormat) -> Self {
        Self {
            unparsed: None,
            parsed: OnceLock::from(request),
        }
    }
}

impl aisix_obs::RequestFields for RequestBody {
    fn get(&self, key: &str) -> Option<&Value> {
        self.get(key)
    }
}

impl Unparsed {
    fn walk(bytes: &Bytes, content: &'static [&'static str]) -> Option<Self> {
        Self::walk_as(bytes, content, false)
    }

    /// [`Self::walk`] of a Chat Completions request. What [`ChatFormat`] and
    /// the bridge would change in it, or refuse, it refuses.
    fn walk_chat(bytes: &Bytes, content: &'static [&'static str]) -> Option<Self> {
        let sent = Self::walk_as(bytes, content, true)?;
        let is = |key: &str, usual: fn(&Value) -> bool| sent.fields.get(key).is_none_or(usual);
        // The gateway reads an `f64`, which has not every larger integer.
        let number = |value: &Value| value.as_f64().is_some_and(|n| n.abs() < 1e15);
        let tokens = |value: &Value| value.as_u64().is_some_and(|n| n <= u32::MAX.into());
        (is("temperature", number)
            && is("top_p", number)
            && is("max_tokens", tokens)
            && is("stream", Value::is_boolean))
        .then_some(sent)
    }

    fn walk_as(bytes: &Bytes, content: &'static [&'static str], chat: bool) -> Option<Self> {
        let text = std::str::from_utf8(bytes).ok()?;
        let mut json = serde_json::Deserializer::from_str(text);
        let walked = json
            .deserialize_map(TopLevel {
                text,
                content,
                chat,
            })
            .ok()?;
        // What follows the request is no part of it.
        json.end().ok()?;
        let quoted = |text_in: &str| {
            let start = text_in.as_ptr().addr() - text.as_ptr().addr();
            start - 1..start + text_in.len() + 1
        };
        Some(Self {
            bytes: bytes.clone(),
            model: quoted(walked.model),
            token_cap: walked.token_cap.map(quoted),
            no_content: walked.no_content.into_iter().map(quoted).collect(),
            fields: walked.fields,
            content,
            found: walked.found,
        })
    }

    /// The client's bytes with the name the upstream knows the model by.
    pub(crate) fn with_model(&self, model: &str) -> Bytes {
        let sent = self.with(&[(self.model.clone(), Value::from(model).to_string())]);
        if self.streams() && sent.as_ptr() == self.bytes.as_ptr() {
            // The stream keeps them to its end, and the buffer that the
            // request was read into may be much larger.
            return Bytes::copy_from_slice(&sent);
        }
        sent
    }

    /// A Chat Completions request as the gateway sends it to an upstream with
    /// `needs`. `None` when it takes more than putting something else in the
    /// place of a name.
    pub(crate) fn chat_for(&self, model: &str, needs: ChatTextNeeds) -> Option<Bytes> {
        if self.found.gateway_state || (needs.no_developer_role && self.found.developer_role) {
            return None;
        }
        let mut name = Value::from(model).to_string();
        if !self.fields.contains_key("stream") {
            name.push_str(r#","stream":false"#);
        }
        if self.streams() {
            // The gateway counts the tokens of every stream.
            match self.fields.get("stream_options") {
                None => name.push_str(r#","stream_options":{"include_usage":true}"#),
                Some(options) if options.get("include_usage") == Some(&Value::Bool(true)) => {}
                Some(_) => return None,
            }
        }
        let mut places = vec![(self.model.clone(), name)];
        if let Some(token_cap) = self.token_cap.clone().filter(|_| needs.renamed_token_cap) {
            if self.fields.contains_key("max_completion_tokens") {
                return None;
            }
            places.push((token_cap, r#""max_completion_tokens""#.to_owned()));
        }
        let null = r#""assistant","content":null"#;
        places.extend(
            self.no_content
                .iter()
                .map(|role| (role.clone(), null.into())),
        );
        places.sort_by_key(|(place, _)| place.start);
        Some(self.with(&places))
    }

    /// The client's bytes with other text in some places, given in order.
    fn with(&self, places: &[(Range<usize>, String)]) -> Bytes {
        if places
            .iter()
            .all(|(place, text)| self.bytes[place.clone()] == *text.as_bytes())
        {
            return self.bytes.clone();
        }
        let longer: usize = places.iter().map(|(_, text)| text.len()).sum();
        let mut out = Vec::with_capacity(self.bytes.len() + longer);
        let mut at = 0;
        for (place, text) in places {
            out.extend_from_slice(&self.bytes[at..place.start]);
            out.extend_from_slice(text.as_bytes());
            at = place.end;
        }
        out.extend_from_slice(&self.bytes[at..]);
        out.into()
    }

    pub(crate) fn streams(&self) -> bool {
        self.fields.get("stream") == Some(&Value::Bool(true))
    }

    /// [`RequestBody::extra`]
    pub(crate) fn field(&self, key: &str) -> Option<&Value> {
        self.fields.get(key)
    }
}

/// More keys than this in one object are not compared with each other.
const MAX_KEYS: usize = 64;

/// What is not content is held twice, parsed and in the bytes, and a stream
/// keeps the bytes to its end. It may be this long as the client wrote it: a
/// usual output schema is, a very large one is not.
const MAX_KEPT: usize = 16 * 1024;

/// How long the value is in `member`, which is what follows a key, up to the
/// next one.
fn value_len(member: &str) -> usize {
    const SPACE: [char; 4] = [' ', '\t', '\n', '\r'];
    let member = member.trim_matches(SPACE);
    let member = member.strip_prefix(':').unwrap_or(member);
    let member = member.strip_suffix([',', '}']).unwrap_or(member);
    member.trim_matches(SPACE).len()
}

/// serde_json builds something else than an object from one with such a key.
const SERDE_JSON_KEY: &str = "$serde_json::private::";

#[derive(Default)]
struct Walked<'de> {
    found: Found,
    /// The keys of every object the walk is in.
    keys: Vec<&'de str>,
    /// The roles of the assistant's messages without a `content`.
    no_content: Vec<&'de str>,
}

impl<'de> Walked<'de> {
    /// `keys[object..]` are those of the innermost object. The upstream might
    /// go by the other one of two equal keys.
    fn key<E: Error>(&mut self, object: usize, key: &'de str) -> Result<(), E> {
        let known = &self.keys[object..];
        if known.len() == MAX_KEYS || known.contains(&key) || key.starts_with(SERDE_JSON_KEY) {
            return Err(E::custom("not a usual object"));
        }
        self.keys.push(key);
        Ok(())
    }

    fn text(&mut self, key: &str, text: &str) {
        self.found.gateway_state |= crate::responses_affinity::is_tagged(text)
            || crate::job_ids::is_sealed(text)
            || (key == "thought_signature" && tool_calls::untag_thought_signature(text).is_some())
            || (tool_calls::is_tool_call_id_key(key)
                && tool_calls::split_thought_signature(text).1.is_some());
        self.found.billing_line |= aisix_provider_anthropic::starts_with_billing_header(text);
        self.found.additional_tools |= key == "type" && text == "additional_tools";
        self.found.image_tool |= key == "type" && text == "image_generation";
    }
}

struct TopLevel<'de> {
    text: &'de str,
    content: &'static [&'static str],
    chat: bool,
}

struct Top<'de> {
    model: &'de str,
    token_cap: Option<&'de str>,
    no_content: Vec<&'de str>,
    fields: Map<String, Value>,
    found: Found,
}

impl<'de> Visitor<'de> for TopLevel<'de> {
    type Value = Top<'de>;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a request")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut walked = Walked::default();
        let mut fields = Map::new();
        let (mut model, mut token_cap, mut messages) = (None, None, !self.chat);
        // How long the content is so far, and where the key of the last field
        // ends, if that is content.
        let (mut content_len, mut content_key) = (0, None);
        let mut kept_at = |end: usize, next_key: Option<usize>| {
            if let Some(start) = content_key {
                content_len += value_len(&self.text[start..end]);
            }
            content_key = next_key;
            if end - content_len > MAX_KEPT {
                return Err(A::Error::custom("too much beside the content"));
            }
            Ok(())
        };
        while let Some(key) = map.next_key::<&'de str>()? {
            walked.key(0, key)?;
            let content = self.content.contains(&key);
            let start = key.as_ptr().addr() - self.text.as_ptr().addr();
            kept_at(start - 1, content.then_some(start + key.len() + 1))?;
            match key {
                "model" => {
                    let name: &'de str = map.next_value()?;
                    model = Some(name);
                    fields.insert(key.to_owned(), name.into());
                    continue;
                }
                "messages" if self.chat => {
                    map.next_value_seed(ChatMessages(&mut walked))?;
                    messages = true;
                    continue;
                }
                // Of a stream, the bytes are kept to its end to estimate the
                // tokens, and the estimate leaves these out.
                "functions" if self.chat => return Err(A::Error::custom("not a usual field")),
                "max_tokens" => token_cap = Some(key),
                _ => {}
            }
            let keep = !content;
            let value = map.next_value_seed(Walk {
                walked: &mut walked,
                key,
                keep,
            })?;
            if let (true, Seen::Value(value)) = (keep, value) {
                fields.insert(key.to_owned(), value);
            }
        }
        kept_at(self.text.len(), None)?;
        if !messages {
            return Err(A::Error::missing_field("messages"));
        }
        Ok(Top {
            model: model.ok_or_else(|| A::Error::missing_field("model"))?,
            token_cap,
            no_content: walked.no_content,
            fields,
            found: walked.found,
        })
    }
}

/// The `messages` of a Chat Completions request: what [`ChatFormat`] takes
/// and the bridge writes as it was.
struct ChatMessages<'a, 'de>(&'a mut Walked<'de>);

impl<'de> DeserializeSeed<'de> for ChatMessages<'_, 'de> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, json: D) -> Result<(), D::Error> {
        json.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for ChatMessages<'_, 'de> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a list of messages")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let mut any = false;
        while seq.next_element_seed(ChatMessage(self.0))?.is_some() {
            any = true;
        }
        if any {
            Ok(())
        } else {
            Err(A::Error::custom("no message"))
        }
    }
}

struct ChatMessage<'a, 'de>(&'a mut Walked<'de>);

impl<'de> DeserializeSeed<'de> for ChatMessage<'_, 'de> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, json: D) -> Result<(), D::Error> {
        json.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for ChatMessage<'_, 'de> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a message")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let walked = self.0;
        let object = walked.keys.len();
        let (mut role, mut content) = (None, None);
        while let Some(key) = map.next_key::<&'de str>()? {
            walked.key(object, key)?;
            if key == "role" {
                role = Some(map.next_value::<&'de str>()?);
                continue;
            }
            let kind = map.next_value_seed(ChatField(Walk {
                walked,
                key,
                keep: false,
            }))?;
            let usual = match key {
                "content" => {
                    content = Some(kind);
                    kind != Kind::Other
                }
                "name" | "tool_call_id" => kind == Kind::Text,
                // The gateway's own.
                "content_blocks" | "thinking_blocks" => false,
                _ => true,
            };
            if !usual {
                return Err(A::Error::custom("not a usual message"));
            }
        }
        walked.keys.truncate(object);
        let usual = match (role, content) {
            (Some("system" | "user" | "tool" | "function"), Some(kind)) => kind != Kind::Null,
            (Some("developer"), Some(kind)) => {
                walked.found.developer_role = true;
                kind != Kind::Null
            }
            (Some("assistant"), Some(_)) => true,
            (Some(role @ "assistant"), None) => {
                walked.no_content.push(role);
                true
            }
            _ => false,
        };
        if usual {
            Ok(())
        } else {
            Err(A::Error::custom("not a usual message"))
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Null,
    Text,
    List,
    Other,
}

/// [`Walk`] for a field of a message, telling what it holds.
struct ChatField<'a, 'de>(Walk<'a, 'de>);

impl<'de> DeserializeSeed<'de> for ChatField<'_, 'de> {
    type Value = Kind;

    fn deserialize<D: Deserializer<'de>>(self, json: D) -> Result<Kind, D::Error> {
        json.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for ChatField<'_, 'de> {
    type Value = Kind;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a value")
    }

    fn visit_unit<E>(self) -> Result<Kind, E> {
        Ok(Kind::Null)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Kind, E> {
        Ok(Kind::Other)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Kind, E> {
        Ok(Kind::Other)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Kind, E> {
        Ok(Kind::Other)
    }

    fn visit_f64<E: Error>(self, value: f64) -> Result<Kind, E> {
        self.0.visit_f64(value).map(|_| Kind::Other)
    }

    fn visit_borrowed_str<E: Error>(self, text: &'de str) -> Result<Kind, E> {
        self.0.visit_borrowed_str(text).map(|_| Kind::Text)
    }

    fn visit_str<E: Error>(self, text: &str) -> Result<Kind, E> {
        self.0.visit_str(text).map(|_| Kind::Text)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Kind, A::Error> {
        self.0.visit_seq(seq).map(|_| Kind::List)
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Kind, A::Error> {
        self.0.visit_map(map).map(|_| Kind::Other)
    }
}

/// Goes through the value of `key` (or a value in a list there).
struct Walk<'a, 'de> {
    walked: &'a mut Walked<'de>,
    key: &'de str,
    /// Whether to build the value.
    keep: bool,
}

/// What the object around a value learns of it.
enum Seen<'de> {
    Text(&'de str),
    /// `null` for a list or an object that was not to be kept.
    Value(Value),
}

impl<'de> DeserializeSeed<'de> for Walk<'_, 'de> {
    type Value = Seen<'de>;

    fn deserialize<D: Deserializer<'de>>(self, json: D) -> Result<Seen<'de>, D::Error> {
        json.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Walk<'_, 'de> {
    type Value = Seen<'de>;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a value")
    }

    fn visit_unit<E>(self) -> Result<Seen<'de>, E> {
        Ok(Seen::Value(Value::Null))
    }

    fn visit_bool<E>(self, value: bool) -> Result<Seen<'de>, E> {
        Ok(Seen::Value(value.into()))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Seen<'de>, E> {
        Ok(Seen::Value(value.into()))
    }

    fn visit_u64<E>(self, value: u64) -> Result<Seen<'de>, E> {
        Ok(Seen::Value(value.into()))
    }

    fn visit_f64<E: Error>(self, value: f64) -> Result<Seen<'de>, E> {
        // Written by the gateway, an integer this large is rounded.
        if value.abs() >= 9e18 {
            return Err(E::custom("not a usual number"));
        }
        Ok(Seen::Value(value.into()))
    }

    fn visit_borrowed_str<E>(self, text: &'de str) -> Result<Seen<'de>, E> {
        self.walked.text(self.key, text);
        Ok(if self.keep {
            Seen::Value(text.into())
        } else {
            Seen::Text(text)
        })
    }

    /// A string with escapes in it.
    fn visit_str<E: Error>(self, text: &str) -> Result<Seen<'de>, E> {
        if matches!(self.key, "type" | "signature" | "id" | "tool_use_id") {
            return Err(E::custom("not a usual string"));
        }
        self.walked.text(self.key, text);
        Ok(Seen::Value(if self.keep {
            text.into()
        } else {
            Value::Null
        }))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Seen<'de>, A::Error> {
        let mut kept = Vec::new();
        while let Some(value) = seq.next_element_seed(Walk {
            walked: self.walked,
            key: self.key,
            keep: self.keep,
        })? {
            if let (true, Seen::Value(value)) = (self.keep, value) {
                kept.push(value);
            }
        }
        Ok(Seen::Value(if self.keep {
            kept.into()
        } else {
            Value::Null
        }))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Seen<'de>, A::Error> {
        let object = self.walked.keys.len();
        let mut kept = Map::new();
        let (mut thinking, mut signed) = (false, false);
        let (mut tool_block, mut foreign_id) = (false, false);
        while let Some(key) = map.next_key::<&'de str>()? {
            self.walked.key(object, key)?;
            let value = map.next_value_seed(Walk {
                walked: self.walked,
                key,
                keep: self.keep,
            })?;
            match (key, value) {
                ("type", Seen::Text(kind)) => match kind {
                    "thinking" => thinking = true,
                    "tool_use" | "tool_result" => tool_block = true,
                    _ => {}
                },
                ("signature", Seen::Text(signature)) => signed = !signature.is_empty(),
                ("id" | "tool_use_id", Seen::Text(id)) => {
                    foreign_id |= tool_calls::claude_tool_call_id(id) != id;
                }
                (_, Seen::Value(value)) if self.keep => {
                    kept.insert(key.to_owned(), value);
                }
                _ => {}
            }
        }
        self.walked.keys.truncate(object);
        self.walked.found.refused_by_claude |= (thinking && !signed) || (tool_block && foreign_id);
        Ok(Seen::Value(if self.keep {
            kept.into()
        } else {
            Value::Null
        }))
    }
}

/// Whether `model` is served by an upstream of the client's protocol and
/// neither it nor its provider key has the gateway change a request.
pub(crate) fn forwards(snapshot: &AisixSnapshot, model: &Model, surface: ApiSurface) -> bool {
    let Some(key) = provider_key(snapshot, model) else {
        return false;
    };
    let rewrites = key
        .value
        .request
        .as_ref()
        .is_some_and(|r| r.rewrites_body());
    model.effort_mapping.is_none()
        && !rewrites
        && crate::dispatch::serves_natively_with(model, Some(&key.value), surface)
}

/// [`forwards`] for a Chat Completions request, which `bridge` sends.
pub(crate) fn forwards_chat<'a>(
    bridge: &'a dyn Bridge,
    model: &Model,
    key: &ProviderKey,
) -> Option<(&'a dyn ChatText, ChatTextNeeds)> {
    if model.effort_mapping.is_some() {
        return None;
    }
    let bridge = bridge.chat_text()?;
    Some((bridge, bridge.needs(key)?))
}

fn provider_key(
    snapshot: &AisixSnapshot,
    model: &Model,
) -> Option<Arc<aisix_core::ResourceEntry<ProviderKey>>> {
    let id = model.provider_key_id.as_deref()?;
    snapshot.provider_keys.get_by_id(id)
}

/// The `may_forward` of [`RequestBody::read`]: a guess from the first
/// `"model"` in the bytes that names a model, and from the configuration. It
/// decides nothing but whether the walk is worth its time.
pub(crate) fn may_forward(
    state: &ProxyState,
    auth: &AuthenticatedKey,
    surface: ApiSurface,
    bytes: &[u8],
) -> bool {
    may_forward_to(state, auth, bytes, |snapshot, model| {
        forwards(snapshot, model, surface)
            && !match surface {
                ApiSurface::Responses => holds_gateway_state(bytes),
                // Anthropic's own. What `dispatch` has for it records a target.
                _ if model.provider.as_deref() == Some("anthropic") => {
                    holds_unsigned_thinking(bytes)
                }
                _ => memmem::find(bytes, BILLING_LINE).is_some(),
            }
    })
}

/// [`may_forward`] for a Chat Completions request.
pub(crate) fn may_forward_chat(state: &ProxyState, auth: &AuthenticatedKey, bytes: &[u8]) -> bool {
    // The key of a cached answer is made of the content.
    let policies = state.snapshot.load().cache_policies.entries();
    !policies.iter().any(|policy| policy.value.enabled)
        && !holds_functions(bytes)
        && may_forward_to(state, auth, bytes, |snapshot, model| {
            provider_key(snapshot, model).is_some_and(|key| {
                crate::dispatch::resolve_chat_bridge(&state.hub, &key.value)
                    .and_then(|bridge| Some(forwards_chat(&*bridge, model, &key.value)?.1))
                    .is_some_and(|needs| !(needs.no_developer_role && holds_developer_role(bytes)))
            })
        })
}

fn may_forward_to(
    state: &ProxyState,
    auth: &AuthenticatedKey,
    bytes: &[u8],
    forwards: impl Fn(&AisixSnapshot, &Model) -> bool,
) -> bool {
    let snapshot = &state.snapshot.load();
    if crate::usage_attr::content_cap(snapshot).is_some() {
        return false;
    }
    let Some((entry, _)) = names_after_model(bytes)
        .take(8)
        .find_map(|name| crate::model_resolve::find_recorded_model(snapshot, None, name))
    else {
        return false;
    };
    let guarded = !snapshot.guardrails.is_empty() && {
        let chain = state
            .guardrail_index
            .resolve(&aisix_guardrails::RequestContext {
                passthrough_route_id: "",
                model_id: &entry.id,
                model_tags: Some(&entry.value.tags),
                mcp_server_id: "",
                api_key_id: &auth.entry.id,
                team_id: auth.key().team_id.as_deref(),
            });
        !chain.is_empty() || chain.headroom().is_some()
    };
    !guarded
        && match &entry.value.routing {
            None => forwards(snapshot, &entry.value),
            // Where one of them would have it parsed, that costs as much as
            // the others gain.
            Some(routing) => {
                let first = crate::routing::may_come_first(routing);
                !first.is_empty()
                    && first.iter().all(|target| {
                        let target = snapshot.models.get_by_name(&target.model_ref(snapshot));
                        target.is_some_and(|target| forwards(snapshot, &target.value))
                    })
            }
        }
}

// What some clients send with every request of a conversation, and what keeps
// each of them from going on as it is. A search for it as those clients write
// it costs a small part of a walk that would find it.

/// Claude Code's, to every upstream.
const BILLING_LINE: &[u8] = b"x-anthropic-billing-header:";

/// Codex sends back the reasoning of all earlier turns, which the gateway has
/// tagged; others the sealed id of the last response.
fn holds_gateway_state(bytes: &[u8]) -> bool {
    const NAME: &[u8] = b"aisix";
    memmem::find_iter(bytes, NAME).any(|at| {
        let rest = &bytes[at + NAME.len()..];
        rest.starts_with(b"_enc_v1:") || rest.starts_with(b"-v2.")
    })
}

/// What newer clients call the system prompt.
fn holds_developer_role(bytes: &[u8]) -> bool {
    memmem::find(bytes, b"\"developer\"").is_some()
}

/// What tools were called at first.
fn holds_functions(bytes: &[u8]) -> bool {
    memmem::find(bytes, b"\"functions\"").is_some()
}

/// The thinking of a model that does not sign it, in a history that goes on
/// with Claude.
fn holds_unsigned_thinking(bytes: &[u8]) -> bool {
    strings_after(bytes, b"\"signature\"").any(str::is_empty)
}

/// The strings that follow a `"model":`.
fn names_after_model(bytes: &[u8]) -> impl Iterator<Item = &str> {
    strings_after(bytes, b"\"model\"")
}

fn strings_after<'a>(bytes: &'a [u8], key: &'static [u8]) -> impl Iterator<Item = &'a str> {
    memmem::find_iter(bytes, key).filter_map(|at| {
        let rest = bytes[at + key.len()..].trim_ascii_start();
        let rest = rest.strip_prefix(b":")?.trim_ascii_start();
        let rest = rest.strip_prefix(b"\"")?;
        let end = memchr::memchr(b'"', rest)?;
        std::str::from_utf8(&rest[..end]).ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{context_pin, job_ids, responses_affinity};
    use aisix_gateway::reasoning_envelope::{CarriedFields, EnvelopeKey, TurnState};
    use serde_json::json;

    const BOTH: [&[&str]; 2] = [MESSAGES_CONTENT, RESPONSES_CONTENT];

    fn walk(text: &str) -> Option<Unparsed> {
        Unparsed::walk(&Bytes::copy_from_slice(text.as_bytes()), MESSAGES_CONTENT)
    }

    fn unread(text: &str) -> Unread<Value> {
        Unread::Bytes(Bytes::copy_from_slice(text.as_bytes()))
    }

    fn body(text: &str) -> RequestBody {
        RequestBody::read(unread(text), MESSAGES_CONTENT, |_| true)
            .ok()
            .unwrap()
    }

    fn envelope() -> String {
        TurnState {
            items: Vec::new(),
            fields: Some(CarriedFields {
                provider_key: "pk-1".into(),
                fields: Map::from_iter([("x".into(), json!(1))]),
            }),
        }
        .seal(&EnvelopeKey::derive(b"secret"))
        .unwrap()
    }

    fn owner() -> job_ids::Owner {
        job_ids::Owner {
            key_id: "key-1".into(),
            team_id: None,
            jwt: None,
        }
    }

    fn model() -> job_ids::JobModel {
        job_ids::JobModel {
            name: "m".into(),
            id: None,
        }
    }

    #[test]
    fn only_the_name_of_the_model_is_replaced() {
        let text = "\n{ \"max_tokens\" : 1e2,\"model\"  :\t\"claude\" ,\n \"messages\":[{\"role\":\"user\",\"content\":\"\\u00e9\\/\"}] } ";
        let sent = walk(text).unwrap();
        assert_eq!(
            sent.with_model("up\"stream"),
            text.replace("\"claude\"", "\"up\\\"stream\"")
        );
        let same = sent.with_model("claude");
        assert_eq!(same, text);
        assert_eq!(same.as_ptr(), sent.bytes.as_ptr(), "no copy");
        let stream = walk(r#"{"model":"claude","stream":true}"#).unwrap();
        let same = stream.with_model("claude");
        assert_eq!(same, stream.bytes);
        assert_ne!(same.as_ptr(), stream.bytes.as_ptr(), "a copy");
    }

    #[test]
    fn content_is_never_taken_for_absent() {
        let text = r#"{"model":"m","stream":true,"max_tokens":5,"messages":[{"role":"user","content":"hi"}],"system":"s"}"#;
        let body = body(text);
        assert_eq!(body.get("model"), Some(&json!("m")));
        assert_eq!(body.get("max_tokens"), Some(&json!(5)));
        assert_eq!(body.get("temperature"), None);
        assert!(body.streams() && body.is_object());
        assert_eq!(body.found(), Found::default());
        assert!(body.unparsed().is_some());

        assert_eq!(body.get("system"), Some(&json!("s")));
        assert!(body.unparsed().is_none(), "read, so written by the gateway");
        assert_eq!(body.found(), Found::ANYTHING);
        assert_eq!(body.value(), &serde_json::from_str::<Value>(text).unwrap());
    }

    #[test]
    fn a_field_of_content_that_is_missing_is_looked_for_in_the_request() {
        let body = body(r#"{"model":"m","messages":[]}"#);
        assert_eq!(body.get("tools"), None);
        assert!(body.unparsed().is_none());
    }

    #[test]
    fn a_changed_request_is_the_one_that_goes_on() {
        let mut body = body(r#"{"model":"m","messages":[]}"#);
        body.value_mut()["messages"] = json!(["changed"]);
        assert!(body.unparsed().is_none());
        assert_eq!(body.get("messages"), Some(&json!(["changed"])));
    }

    #[test]
    fn a_request_that_may_not_be_forwarded_is_parsed() {
        let text = r#"{"model":"m","messages":[]}"#;
        let body = RequestBody::read(unread(text), MESSAGES_CONTENT, |_| false)
            .ok()
            .unwrap();
        assert!(body.unparsed().is_none());
        assert_eq!(body.get("messages"), Some(&json!([])));
    }

    #[test]
    fn a_request_that_is_not_usual_is_read_as_a_whole() {
        let deep = format!(
            r#"{{"model":"m","messages":{}{}}}"#,
            "[".repeat(200),
            "]".repeat(200)
        );
        let wide = format!(
            r#"{{"model":"m","messages":{{{}}}}}"#,
            (0..=MAX_KEYS)
                .map(|n| format!(r#""k{n}":1"#))
                .collect::<Vec<_>>()
                .join(",")
        );
        let with_schema = |len: usize| {
            let schema = vec![r#"{"type":"string"}"#; len / 18].join(",");
            format!(r#"{{"model":"m","messages":[],"output_config":{{"schema":[{schema}]}}}}"#)
        };
        assert!(walk(&with_schema(MAX_KEPT * 3 / 4)).is_some());
        let large = with_schema(MAX_KEPT * 5 / 4);
        // The client's own bytes count, not what they say, wherever they are.
        let long = " ".repeat(MAX_KEPT);
        let escaped = format!(
            r#"{{"model":"m","messages":[],"user":"{}"}}"#,
            r"\u4f60".repeat(MAX_KEPT / 6)
        );
        let spaced = [
            format!(r#"{{"model":"m","messages":[],"user":{long}"u"}}"#),
            format!(r#"{{"model":"m","messages":{long}[{long}]{long},"user":"u"}}"#),
            format!(r#"{{"model":"m","messages":[]{long}}}"#),
            format!(r#"{{"model":"m","messages":[]}}{long}"#),
            format!(r#"{long}{{"model":"m","messages":[]}}"#),
        ];
        for text in [
            format!(r#"{{"model":"m","messages":[{long}],"user":"u"}}"#),
            format!(r#"{{"messages" :[ ],"system":"{long}","model":"m"}}"#),
            format!(r#"{{"model":"m","system": {{"a":{{{long}}}}} }}"#),
        ] {
            assert!(walk(&text).is_some(), "{text}");
        }
        for text in [
            // Not a request.
            "",
            "null",
            "[]",
            r#""model""#,
            r#"{"model":"m","messages":[}"#,
            r#"{"model":"m","messages":[]"#,
            r#"{"model":"m","messages":[],}"#,
            r#"{"model":"m","messages":["\ud800"]}"#,
            r#"{"model":"m","messages":[01]}"#,
            r#"{"model":"m","messages":[1e999]}"#,
            &deep,
            // More than a request.
            r#"{"model":"m","messages":[]}x"#,
            r#"{"model":"m","messages":[]}{}"#,
            // No name the gateway can replace.
            r#"{"messages":[]}"#,
            r#"{"model":1,"messages":[]}"#,
            r#"{"model":null,"messages":[]}"#,
            r#"{"model":["m"],"messages":[]}"#,
            r#"{"model":"\u006d","messages":[]}"#,
            r#"{"mod\u0065l":"m","messages":[]}"#,
            // An upstream may go by the other one.
            r#"{"model":"m","model":"m","messages":[]}"#,
            r#"{"model":"m","mod\u0065l":"other","messages":[]}"#,
            r#"{"mod\u0065l":"other","model":"m","messages":[]}"#,
            r#"{"model":"m","messages":[],"messages":[1]}"#,
            r#"{"model":"m","stream":false,"stream":true}"#,
            r#"{"model":"m","messages":[{"role":"user","role":"system"}]}"#,
            r#"{"model":"m","tools":[{"a":{"b":{"c":1,"c":2}}}]}"#,
            r#"{"model":"m","metadata":{"a":1,"a":2}}"#,
            // What the gateway writes is not what the client wrote.
            r#"{"model":"m","messages":[18446744073709551616]}"#,
            r#"{"model":"m","seed":-9223372036854775809}"#,
            r#"{"model":"m","metadata":{"$serde_json::private::RawValue":"1"}}"#,
            r#"{"$serde_json::private::RawValue":"{","model":"m","messages":[]}"#,
            // Escapes where the gateway compares.
            r#"{"model":"m","messages":[{"type":"\u0074hinking"}]}"#,
            r#"{"model":"m","messages":[{"id":"\u0074oolu"}]}"#,
            &wide,
            // More than is held twice.
            &large,
            &escaped,
            &spaced[0],
            &spaced[1],
            &spaced[2],
            &spaced[3],
            &spaced[4],
        ] {
            assert!(walk(text).is_none(), "{text}");
            assert!(
                RequestBody::read(unread(text), MESSAGES_CONTENT, |_| true)
                    .map_or(true, |body| body.unparsed().is_none()),
                "{text}"
            );
        }
        let invalid = Bytes::from_static(b"{\"model\":\"m\",\"messages\":\"\xff\"}");
        assert!(Unparsed::walk(&invalid, MESSAGES_CONTENT).is_none());
    }

    #[test]
    fn what_the_gateway_handed_out_is_noticed() {
        let signer = job_ids::IdSigner::new(b"secret");
        let ids = [
            signer.sign_id("file-1", &model(), &owner()),
            signer.sign_response_id("resp_1", "m", &owner()),
            responses_affinity::mark_response_id("target", "resp_1"),
            responses_affinity::mark_encrypted_content("target", None, "gAAA"),
            envelope(),
        ];
        for id in &ids {
            for text in [
                format!(r#"{{"model":"m","previous_response_id":"{id}"}}"#),
                format!(r#"{{"model":"m","messages":[{{"content":[{{"data":"{id}"}}]}}]}}"#),
                format!(r#"{{"model":"m","tools":[{{"container":{{"file_ids":["x","{id}"]}}}}]}}"#),
                format!(r#"{{"model":"m","anything":{{"else":"{id}"}}}}"#),
            ] {
                assert!(walk(&text).unwrap().found.gateway_state, "{text}");
            }
        }
        let signed = tool_calls::signed_id("call_1", "c2ln", "pk-1");
        for key in ["id", "call_id", "tool_call_id", "tool_use_id"] {
            let text = format!(r#"{{"model":"m","messages":[{{"{key}":"{signed}"}}]}}"#);
            assert!(walk(&text).unwrap().found.gateway_state, "{text}");
        }
    }

    /// Random requests made of what the gateway looks for.
    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            // xorshift64
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }

        fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
            from[self.below(from.len())]
        }

        fn text(&mut self, special: &[String]) -> Value {
            if self.below(12) == 0 {
                return special[self.below(special.len())].clone().into();
            }
            if self.below(20) == 0 {
                return "é\n\"".into();
            }
            self.pick(&["", "a", "call_1", "sig", "search:0", "x-anthropic"])
                .into()
        }

        fn block(&mut self, special: &[String], depth: usize) -> Value {
            const KINDS: &[&str] = &[
                "text",
                "text",
                "thinking",
                "redacted_thinking",
                "tool_use",
                "tool_result",
                "function_call",
                "input_file",
                "message",
                "additional_tools",
                "image_generation",
                "reasoning",
            ];
            const KEYS: &[&str] = &[
                "text",
                "signature",
                "signature",
                "data",
                "id",
                "tool_use_id",
                "call_id",
                "content",
                "output",
                "encrypted_content",
                "file_id",
                "input",
                "model",
                "model",
            ];
            let mut block = Map::new();
            if self.below(8) > 0 {
                block.insert("type".into(), self.pick(KINDS).into());
            }
            for _ in 0..self.below(5) {
                let key = self.pick(KEYS);
                let value = match self.below(8) {
                    0 if depth > 0 => json!([self.block(special, depth - 1)]),
                    1 if depth > 0 => self.block(special, depth - 1),
                    2 => json!(null),
                    3 => json!(-1.5),
                    _ => self.text(special),
                };
                block.insert(key.into(), value);
            }
            block.into()
        }

        fn blocks(&mut self, special: &[String]) -> Value {
            (0..self.below(4))
                .map(|_| self.block(special, 2))
                .collect::<Vec<_>>()
                .into()
        }

        fn request(&mut self, special: &[String]) -> Value {
            let messages: Vec<_> = (0..self.below(4))
                .map(|_| {
                    let role = self.pick(&["user", "assistant"]);
                    match self.below(4) {
                        0 => json!({"role": role, "content": self.text(special)}),
                        _ => json!({"role": role, "content": self.blocks(special)}),
                    }
                })
                .collect();
            let mut request =
                json!({"model": "m", "messages": messages, "input": self.blocks(special)});
            for (key, value) in [
                ("system", self.text(special)),
                ("system", self.blocks(special)),
                ("input", json!(messages)),
                ("tools", self.blocks(special)),
                ("previous_response_id", self.text(special)),
                (
                    "prompt_cache_options",
                    json!({"comparison_response_id": self.text(special)}),
                ),
                ("instructions", self.text(special)),
            ] {
                if self.below(3) == 0 {
                    request[key] = value;
                }
            }
            request
        }
    }

    /// The other half of `Found`: where a flag is not set, the step it stands
    /// for leaves the request alone.
    #[test]
    fn what_is_not_noticed_is_nothing_the_gateway_changes() {
        let signer = job_ids::IdSigner::new(b"secret");
        let special = [
            signer.sign_id("file-1", &model(), &owner()),
            signer.sign_response_id("resp_1", "m", &owner()),
            responses_affinity::mark_response_id("target", "resp_1"),
            responses_affinity::mark_encrypted_content("target", None, "gAAA"),
            envelope(),
            tool_calls::signed_id("call_1", "c2ln", "pk-1"),
            "x-anthropic-billing-header: cc_version=1\nYou are".to_owned(),
            " X-Anthropic-Billing-Header: 1".to_owned(),
        ];
        let key = EnvelopeKey::derive(b"secret");
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let mut left_alone = [0; 5];
        let mut changed = [0; 5];
        for _ in 0..8_000 {
            let request = random.request(&special);
            let text = request.to_string();
            for content in BOTH {
                // Escapes under `type` and the like: read as a whole.
                let Some(sent) = Unparsed::walk(&Bytes::from(text.clone()), content) else {
                    continue;
                };
                let mut renamed = request.clone();
                renamed["model"] = "other".into();
                assert_eq!(
                    serde_json::from_slice::<Value>(&sent.with_model("other")).unwrap(),
                    renamed
                );
                for (field, value) in &sent.fields {
                    assert_eq!(&request[field], value);
                }

                let mut opened = request.clone();
                responses_affinity::ContextAffinity::unwrap_request(&mut opened);
                let sealed = |at: &str| {
                    let id = request.pointer(at).and_then(Value::as_str);
                    id.is_some_and(job_ids::is_sealed)
                };
                use aisix_provider_anthropic::{claude_history, EnvelopeTarget};
                let steps = [
                    opened != request
                        || responses_affinity::strip_state_envelopes(&request).is_some()
                        || tool_calls::body_has_thought_signatures(&request)
                        || sealed("/previous_response_id")
                        || sealed("/prompt_cache_options/comparison_response_id")
                        || context_pin::messages(&request, Some(&key)).is_some()
                        || matches!(
                            aisix_provider_anthropic::replay_envelopes(
                                &request,
                                Some(&key),
                                EnvelopeTarget::Claude
                            ),
                            std::borrow::Cow::Owned(_)
                        ),
                    matches!(
                        aisix_provider_anthropic::strip_billing_header_attribution(&request),
                        std::borrow::Cow::Owned(_)
                    ),
                    matches!(claude_history(&request), std::borrow::Cow::Owned(_))
                        && content == MESSAGES_CONTENT,
                    tool_calls::responses_declares_additional_tools(&request),
                    crate::hosted_tools::image_tool_model(&request).is_some(),
                ];
                let flags = [
                    sent.found.gateway_state,
                    sent.found.billing_line,
                    sent.found.refused_by_claude,
                    sent.found.additional_tools,
                    sent.found.image_tool,
                ];
                for n in 0..steps.len() {
                    assert!(flags[n] || !steps[n], "step {n}: {text}");
                    left_alone[n] += usize::from(!flags[n]);
                    changed[n] += usize::from(steps[n]);
                }
            }
        }
        // Both sides of every flag were reached.
        assert!(left_alone.iter().all(|n| *n > 1_000), "{left_alone:?}");
        assert!(changed.iter().all(|n| *n > 50), "{changed:?}");
    }

    const OPENAI: ChatTextNeeds = ChatTextNeeds {
        renamed_token_cap: true,
        no_developer_role: false,
    };
    const COMPATIBLE: ChatTextNeeds = ChatTextNeeds {
        renamed_token_cap: false,
        no_developer_role: true,
    };

    fn chat(text: &str) -> Option<Unparsed> {
        Unparsed::walk_chat(&Bytes::copy_from_slice(text.as_bytes()), CHAT_CONTENT)
    }

    fn sent(text: &str, needs: ChatTextNeeds) -> Option<String> {
        let sent = chat(text).unwrap().chat_for("up", needs)?;
        Some(String::from_utf8(sent.to_vec()).unwrap())
    }

    #[test]
    fn what_a_chat_upstream_needs_is_put_into_the_bytes() {
        let messages = r#""messages" : [ {"role":"user","content":"hi"} ]"#;
        let text = format!(r#"{{ "max_tokens":5, "model": "m", {messages} }}"#);
        assert_eq!(
            sent(&text, OPENAI).unwrap(),
            format!(r#"{{ "max_completion_tokens":5, "model": "up","stream":false, {messages} }}"#)
        );
        assert_eq!(
            sent(&text, COMPATIBLE).unwrap(),
            format!(r#"{{ "max_tokens":5, "model": "up","stream":false, {messages} }}"#)
        );
        let text = format!(r#"{{"model":"m","stream":true,{messages},"max_tokens":5}}"#);
        assert_eq!(
            sent(&text, OPENAI).unwrap(),
            format!(
                r#"{{"model":"up","stream_options":{{"include_usage":true}},"stream":true,{messages},"max_completion_tokens":5}}"#
            )
        );
        let text = format!(r#"{{"model":"up","stream":false,{messages}}}"#);
        let same = chat(&text).unwrap();
        assert_eq!(
            same.chat_for("up", OPENAI).unwrap().as_ptr(),
            same.bytes.as_ptr(),
            "no copy"
        );
    }

    #[test]
    fn a_chat_request_that_takes_more_is_written_by_the_gateway() {
        let request = |more: &str, role: &str| {
            format!(r#"{{"model":"m","messages":[{{"role":"{role}","content":"hi"}}]{more}}}"#)
        };
        for (more, role, needs, forwarded) in [
            ("", "user", OPENAI, true),
            ("", "developer", OPENAI, true),
            ("", "developer", COMPATIBLE, false),
            (
                r#","stream":true,"stream_options":{"include_usage":false}"#,
                "user",
                OPENAI,
                false,
            ),
            (
                r#","stream":true,"stream_options":null"#,
                "user",
                OPENAI,
                false,
            ),
            (
                r#","stream":true,"stream_options":{"include_usage":true,"x":1}"#,
                "user",
                OPENAI,
                true,
            ),
            (
                r#","stream_options":{"include_usage":false}"#,
                "user",
                OPENAI,
                true,
            ),
            (
                r#","max_tokens":1,"max_completion_tokens":null"#,
                "user",
                OPENAI,
                false,
            ),
            (
                r#","max_tokens":1,"max_completion_tokens":2"#,
                "user",
                OPENAI,
                false,
            ),
            (
                r#","max_tokens":1,"max_completion_tokens":2"#,
                "user",
                COMPATIBLE,
                true,
            ),
            (r#","max_completion_tokens":2"#, "user", OPENAI, true),
        ] {
            let text = request(more, role);
            assert_eq!(sent(&text, needs).is_some(), forwarded, "{text}");
        }
        let message = |fields: &str| format!(r#"{{"model":"m","messages":[{{{fields}}}]}}"#);
        assert_eq!(
            sent(&message(r#""role" : "assistant" ,"tool_calls":[]"#), OPENAI).unwrap(),
            message(r#""role" : "assistant","content":null ,"tool_calls":[]"#)
                .replace(r#""m""#, r#""up","stream":false"#)
        );
        for (role, found) in [("developer", true), ("system", false)] {
            let text = message(&format!(r#""role" : "{role}","content":"\"developer\"""#));
            assert_eq!(chat(&text).unwrap().found.developer_role, found);
            assert_eq!(holds_developer_role(text.as_bytes()), found, "{text}");
        }
        for (more, found) in [(r#","functions" : []"#, true), (r#","tools":[]"#, false)] {
            let text = request(more, "user");
            assert_eq!(chat(&text).is_none(), found, "{text}");
            assert_eq!(holds_functions(text.as_bytes()), found, "{text}");
        }
        for text in [
            r#"{"model":"m"}"#.to_owned(),
            r#"{"model":"m","messages":[]}"#.to_owned(),
            r#"{"model":"m","messages":null}"#.to_owned(),
            r#"{"model":"m","messages":{}}"#.to_owned(),
            r#"{"model":"m","messages":["hi"]}"#.to_owned(),
            message(r#""content":"hi""#),
            message(r#""role":"Developer","content":"hi""#),
            message(r#""role":"\u0075ser","content":"hi""#),
            message(r#""role":null,"content":"hi""#),
            message(r#""role":"user""#),
            message(r#""role":"user","content":null"#),
            message(r#""role":"user","content":7"#),
            message(r#""role":"system","content":{"text":"hi"}"#),
            message(r#""role":"Assistant""#),
            message(r#""role":"user","content":"hi","name":null"#),
            message(r#""role":"user","content":"hi","name":7"#),
            message(r#""role":"tool","content":"hi","tool_call_id":null"#),
            message(r#""role":"user","content":"hi","content_blocks":[]"#),
            message(r#""role":"assistant","content":"hi","thinking_blocks":[]"#),
            request(r#","stream":null"#, "user"),
            request(r#","stream":1"#, "user"),
            request(r#","max_tokens":null"#, "user"),
            request(r#","max_tokens":1.0"#, "user"),
            request(r#","max_tokens":4294967296"#, "user"),
            request(r#","temperature":null"#, "user"),
            request(r#","temperature":"0""#, "user"),
            request(r#","temperature":9007199254740993"#, "user"),
            request(r#","top_p":true"#, "user"),
        ] {
            assert!(chat(&text).is_none(), "{text}");
        }
    }

    impl Random {
        fn some<T: Clone>(&mut self, of: &[T]) -> T {
            of[self.below(of.len())].clone()
        }

        /// Fields in any order; a `None` is left out.
        fn object(&mut self, mut fields: Vec<(&str, Option<Value>)>) -> Value {
            let mut object = Map::new();
            while !fields.is_empty() {
                let at = self.below(fields.len());
                let (key, value) = fields.swap_remove(at);
                if let Some(value) = value {
                    object.insert(key.into(), value);
                }
            }
            object.into()
        }

        /// Mostly the first of `of`.
        fn usually(&mut self, of: &[Option<Value>]) -> Option<Value> {
            if self.below(12) > 0 {
                of[0].clone()
            } else {
                self.some(of)
            }
        }

        fn chat_message(&mut self, special: &[String]) -> Value {
            let role = self.pick(&[
                "system",
                "developer",
                "user",
                "assistant",
                "tool",
                "function",
            ]);
            let role =
                self.usually(&[Some(role.into()), None, Some("User".into()), Some(json!(1))]);
            let text = self.text(special);
            let parts = json!([
                {"type": "text", "text": self.text(special)},
                {"type": "file", "file": {"file_id": self.text(special)}},
            ]);
            let content = self.some(&[text, parts, json!([])]);
            let content = self.usually(&[
                Some(content),
                None,
                Some(json!(null)),
                Some(json!(5)),
                Some(json!({"text": "x"})),
                Some(json!([7, "x", null, {}, {"type": "text"}])),
            ]);
            let calls = json!([{
                "id": self.text(special),
                "type": "function",
                "function": {"name": "f", "arguments": "{\"a\": 1}"},
                "extra_content": {"google": {"thought_signature": self.text(special)}},
            }]);
            let calls = self.some(&[None, Some(calls), Some(json!([])), Some(json!(null))]);
            let odd = [json!(7), json!("x"), json!({}), json!([7, {}, {"id": 7}])].map(Some);
            let calls = self.usually(&[&[calls], &odd[..]].concat());
            let id = self.text(special);
            let id = self.some(&[None, None, Some(id)]);
            let id = self.usually(&[id, Some(json!(null)), Some(json!(3))]);
            let name = self.usually(&[None, Some("n".into()), Some(json!(null)), Some(json!(3))]);
            let blocks =
                json!([{"type": "thinking", "thinking": "t", "signature": self.text(special)}]);
            let blocks = self.usually(&[None, Some(blocks)]);
            let own = self.usually(&[None, Some(json!([{"type": "text", "text": "other"}]))]);
            self.object(vec![
                ("role", role),
                ("content", content),
                ("tool_calls", calls),
                ("tool_call_id", id),
                ("name", name),
                ("thinking_blocks", blocks),
                ("content_blocks", own),
                ("refusal", Some(json!(null))),
            ])
        }

        fn chat(&mut self, special: &[String]) -> Value {
            let messages: Vec<_> = (0..self.below(4))
                .map(|_| self.chat_message(special))
                .collect();
            let number = [
                None,
                Some(json!(1)),
                Some(json!(0.7)),
                Some(json!(null)),
                Some(json!("1")),
                Some(json!(u64::MAX)),
            ];
            let cap = [
                None,
                Some(json!(5)),
                Some(json!(5)),
                Some(json!(null)),
                Some(json!(5.0)),
                Some(json!(-5)),
                Some(json!(u64::from(u32::MAX) + 1)),
            ];
            let stream = [
                None,
                Some(json!(true)),
                Some(json!(true)),
                Some(json!(false)),
                Some(json!(null)),
            ];
            let options = [
                None,
                None,
                Some(json!({"include_usage": true, "x": 1})),
                Some(json!({"include_usage": false})),
                Some(json!({})),
                Some(json!(null)),
            ];
            let temperature = self.usually(&number);
            let top_p = self.some(&number[..3]);
            let max_tokens = self.some(&cap);
            let max_completion_tokens = self.usually(&[None, Some(json!(6)), Some(json!(null))]);
            let stream = self.some(&stream);
            let stream_options = self.some(&options);
            let tools = json!([{"type": "function", "function": {"name": self.text(special)}}]);
            let user = self.text(special);
            self.object(vec![
                ("model", Some("m".into())),
                ("messages", Some(messages.into())),
                ("temperature", temperature),
                ("top_p", top_p),
                ("max_tokens", max_tokens),
                ("max_completion_tokens", max_completion_tokens),
                ("stream", stream),
                ("stream_options", stream_options),
                ("tools", Some(tools)),
                ("stop", Some(json!(null))),
                ("seed", Some(json!(-1))),
                ("metadata", Some(json!({"user": user}))),
            ])
        }
    }

    /// JSON whose numbers are compared by value: `1` and `1.0` are one.
    fn by_value(value: Value) -> Value {
        match value {
            Value::Number(n) => json!(n.as_f64()),
            Value::Array(list) => list.into_iter().map(by_value).collect(),
            Value::Object(map) => map.into_iter().map(|(k, v)| (k, by_value(v))).collect(),
            other => other,
        }
    }

    /// What goes on as the client wrote it is what the gateway would have
    /// written, and what the gateway refuses is never forwarded.
    #[test]
    fn a_forwarded_chat_request_is_the_one_the_gateway_writes() {
        use aisix_provider_openai::wire::{build_request, messages_from, DeveloperRoleMode};
        use std::borrow::Cow;
        let special = [
            job_ids::IdSigner::new(b"secret").sign_id("file-1", &model(), &owner()),
            envelope(),
            tool_calls::signed_id("call_1", "c2ln", "pk-1"),
            tool_calls::tag_thought_signature("c2ln", "pk-1").unwrap(),
        ];
        let key = EnvelopeKey::derive(b"secret");
        let provider_key: ProviderKey =
            serde_json::from_value(json!({"display_name": "k", "api_key": "k"})).unwrap();
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let (mut forwarded, mut refused, mut written) = (0, 0, 0);
        for _ in 0..40_000 {
            let text = random.chat(&special).to_string();
            let parsed = ChatFormat::read(&text);
            let Some(sent) = chat(&text) else {
                refused += usize::from(parsed.is_none());
                written += usize::from(parsed.is_some());
                continue;
            };
            let mut parsed = parsed.unwrap_or_else(|| panic!("not a request: {text}"));
            assert!(!parsed.messages.is_empty(), "{text}");
            assert_eq!(sent.streams(), parsed.is_streaming(), "{text}");
            let body = RequestBody::<ChatFormat>::from(parsed.clone());
            let unparsed = RequestBody::read(unread_chat(&text), CHAT_CONTENT, |_| true)
                .ok()
                .unwrap();
            assert!(unparsed.unparsed().is_some());
            assert_eq!(unparsed.model(), body.model());
            assert_eq!(unparsed.include_usage(), body.include_usage(), "{text}");
            assert_eq!(unparsed.extra("metadata"), body.extra("metadata"));
            assert_eq!(unparsed.params(), body.params(), "{text}");
            assert!(unparsed.unparsed().is_some(), "still not parsed");

            if !sent.found.gateway_state {
                assert!(context_pin::chat(&parsed).is_none(), "{text}");
                let before = format!("{parsed:?}");
                crate::responses_upstream::open_replayed(&mut parsed, Some(&key));
                assert_eq!(format!("{parsed:?}"), before);
                for part in parsed
                    .messages
                    .iter()
                    .flat_map(|m| m.content_blocks.iter().flatten())
                {
                    let id = part.pointer("/file/file_id").and_then(Value::as_str);
                    assert!(!id.is_some_and(job_ids::is_sealed), "{text}");
                }
            }
            for (needs, role) in [
                (OPENAI, DeveloperRoleMode::Preserve),
                (COMPATIBLE, DeveloperRoleMode::MapToSystem),
            ] {
                let Some(bytes) = sent.chat_for("up", needs) else {
                    written += 1;
                    continue;
                };
                forwarded += 1;
                let chat = Cow::Borrowed(&parsed);
                let chat = tool_calls::chat_with_tagged_thought_signatures_resolved(chat, "pk-1");
                let chat = tool_calls::chat_without_thought_signatures(chat);
                let messages = messages_from(&chat, role);
                let typed = build_request(&chat, "up", &messages, chat.is_streaming());
                let ours = aisix_provider_openai::unrewritten_chat_body(
                    &chat,
                    typed,
                    needs.renamed_token_cap,
                    &provider_key,
                );
                let (ours, _) = ours.unwrap().unwrap();
                assert_eq!(
                    by_value(serde_json::from_slice(&bytes).unwrap()),
                    by_value(serde_json::from_slice(&ours).unwrap()),
                    "{text}"
                );
            }
        }
        for n in [forwarded, refused, written] {
            assert!(n > 5_000, "{forwarded} {refused} {written}");
        }
    }

    fn unread_chat(text: &str) -> Unread<ChatFormat> {
        Unread::Bytes(Bytes::copy_from_slice(text.as_bytes()))
    }

    /// The search finds what the walk finds in what those clients send, and
    /// nothing in what can go on.
    #[test]
    fn what_keeps_a_conversation_from_going_on_is_found_without_a_walk() {
        let compact = |body: Value| body.to_string();
        let spaced = |body: Value| serde_json::to_string_pretty(&body).unwrap();
        let messages = |system: &str, signature: &str| {
            let thinking = json!({"type": "thinking", "thinking": "t", "signature": signature});
            json!({
                "model": "aisix-m",
                "messages": [{"role": "assistant", "content": [thinking]}],
                "system": [{"type": "text", "text": system}],
            })
        };
        let billing = "x-anthropic-billing-header: cc_version=2.1.0; cc_entrypoint=cli;";
        let responses = |content: &str, id: &str| {
            json!({
                "model": "aisix-m",
                "input": [{"type": "reasoning", "encrypted_content": content}],
                "previous_response_id": id,
            })
        };
        let tagged = responses_affinity::mark_encrypted_content("target", Some("pk"), "gAAA");
        let sealed = job_ids::IdSigner::new(b"secret").sign_id("resp_1", &model(), &owner());
        for text in [compact, spaced] {
            for (system, signature) in [("Be brief.", "c2ln"), (billing, "c2ln"), ("aisix", "")] {
                let text = text(messages(system, signature));
                let found = walk(&text).unwrap().found;
                let line = memmem::find(text.as_bytes(), BILLING_LINE).is_some();
                assert_eq!(line, found.billing_line, "{text}");
                let unsigned = holds_unsigned_thinking(text.as_bytes());
                assert_eq!(unsigned, found.refused_by_claude, "{text}");
            }
            for (content, id) in [("gAAA", "resp_1"), (&*tagged, "resp_1"), ("gAAA", &*sealed)] {
                let text = text(responses(content, id));
                let found = walk(&text).unwrap().found.gateway_state;
                assert_eq!(holds_gateway_state(text.as_bytes()), found, "{text}");
                assert_eq!(found, (content, id) != ("gAAA", "resp_1"));
            }
        }
    }

    #[test]
    fn names_are_found_as_a_client_writes_them() {
        let names = |text: &'static str| names_after_model(text.as_bytes()).collect::<Vec<_>>();
        assert_eq!(names(r#"{"model":"a"}"#), ["a"]);
        assert_eq!(
            names("{\"x\":\"model\", \"model\" :\n \"a\",\"tools\":[{\"model\":\"b\"}]}"),
            ["a", "b"]
        );
        assert!(names(r#"{"model":1}"#).is_empty());
        assert!(names(r#"{"model":"#).is_empty());
    }
}
