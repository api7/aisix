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
use std::sync::OnceLock;

use aisix_core::{AisixSnapshot, ApiSurface, Model};
use aisix_gateway::tool_calls;
use axum::body::Bytes;
use axum::extract::rejection::JsonRejection;
use memchr::memmem;
use serde::de::{DeserializeSeed, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};

use crate::auth::AuthenticatedKey;
use crate::json::Unread;
use crate::state::ProxyState;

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

pub(crate) struct RequestBody {
    /// `None` when the request was read as a whole, and once it may have been
    /// changed.
    unparsed: Option<Unparsed>,
    parsed: OnceLock<Value>,
}

/// A request as the client sent it, with what the walk over it found.
pub(crate) struct Unparsed {
    bytes: Bytes,
    /// The value of `model` in `bytes`, quotes included.
    model: Range<usize>,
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
}

impl Found {
    const ANYTHING: Self = Self {
        gateway_state: true,
        billing_line: true,
        refused_by_claude: true,
        additional_tools: true,
        image_tool: true,
    };
}

impl RequestBody {
    /// Read `body` as [`crate::json::Json`] does. `may_forward` tells from
    /// the bytes whether the request can go on as it is; asked only to spare
    /// every other one the walk.
    pub(crate) fn read(
        body: Unread<Value>,
        content: &'static [&'static str],
        may_forward: impl FnOnce(&[u8]) -> bool,
    ) -> Result<Self, JsonRejection> {
        if let Unread::Bytes(bytes) = &body {
            if let Some(unparsed) = may_forward(bytes)
                .then(|| Unparsed::walk(bytes, content))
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
            parsed: OnceLock::from(body.read()?),
        })
    }

    /// The parsed request. The gateway writes what it sends from here on.
    pub(crate) fn value(&self) -> &Value {
        self.parsed.get_or_init(|| {
            let bytes = self.unparsed.as_ref().map(|unparsed| &unparsed.bytes);
            // Never the default: the walk was a parse of these bytes.
            bytes.map_or(Value::Null, |bytes| crate::util::outbound_value(bytes))
        })
    }

    /// [`Self::value`], to change it.
    pub(crate) fn value_mut(&mut self) -> &mut Value {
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

impl aisix_obs::RequestFields for RequestBody {
    fn get(&self, key: &str) -> Option<&Value> {
        self.get(key)
    }
}

impl Unparsed {
    fn walk(bytes: &Bytes, content: &'static [&'static str]) -> Option<Self> {
        let text = std::str::from_utf8(bytes).ok()?;
        let mut json = serde_json::Deserializer::from_str(text);
        let (model, fields, found) = json.deserialize_map(TopLevel { content }).ok()?;
        // What follows the request is no part of it.
        json.end().ok()?;
        let start = model.as_ptr().addr() - text.as_ptr().addr();
        Some(Self {
            bytes: bytes.clone(),
            model: start - 1..start + model.len() + 1,
            fields,
            content,
            found,
        })
    }

    /// The client's bytes with the name the upstream knows the model by.
    pub(crate) fn with_model(&self, model: &str) -> Bytes {
        let name = Value::from(model).to_string();
        if self.bytes[self.model.clone()] == *name.as_bytes() {
            if self.streams() {
                // The stream keeps them to its end, and the buffer that the
                // request was read into may be much larger.
                return Bytes::copy_from_slice(&self.bytes);
            }
            return self.bytes.clone();
        }
        [
            &self.bytes[..self.model.start],
            name.as_bytes(),
            &self.bytes[self.model.end..],
        ]
        .concat()
        .into()
    }

    pub(crate) fn streams(&self) -> bool {
        self.fields.get("stream") == Some(&Value::Bool(true))
    }
}

/// More keys than this in one object are not compared with each other.
const MAX_KEYS: usize = 64;

/// The fields that are not content are held twice, parsed and in the bytes.
/// They may be this long: a usual output schema is, a very large one is not.
const MAX_KEPT: usize = 16 * 1024;

/// About how long `value` is as JSON.
fn json_len(value: &Value) -> usize {
    match value {
        Value::String(text) => text.len() + 2,
        Value::Array(list) => list.iter().map(|v| json_len(v) + 1).sum(),
        Value::Object(object) => object.iter().map(|(k, v)| k.len() + json_len(v) + 4).sum(),
        _ => 8,
    }
}

/// serde_json builds something else than an object from one with such a key.
const SERDE_JSON_KEY: &str = "$serde_json::private::";

#[derive(Default)]
struct Walked<'de> {
    found: Found,
    /// The keys of every object the walk is in.
    keys: Vec<&'de str>,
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
            || (tool_calls::is_tool_call_id_key(key)
                && tool_calls::split_thought_signature(text).1.is_some());
        self.found.billing_line |= aisix_provider_anthropic::starts_with_billing_header(text);
        self.found.additional_tools |= key == "type" && text == "additional_tools";
        self.found.image_tool |= key == "type" && text == "image_generation";
    }
}

struct TopLevel {
    content: &'static [&'static str],
}

impl<'de> Visitor<'de> for TopLevel {
    type Value = (&'de str, Map<String, Value>, Found);

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a request")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut walked = Walked::default();
        let mut fields = Map::new();
        let (mut model, mut kept) = (None, 0);
        while let Some(key) = map.next_key::<&'de str>()? {
            walked.key(0, key)?;
            if key == "model" {
                let name: &'de str = map.next_value()?;
                model = Some(name);
                fields.insert(key.to_owned(), name.into());
                continue;
            }
            let keep = !self.content.contains(&key);
            let value = map.next_value_seed(Walk {
                walked: &mut walked,
                key,
                keep,
            })?;
            if let (true, Seen::Value(value)) = (keep, value) {
                kept += json_len(&value);
                if kept > MAX_KEPT {
                    return Err(A::Error::custom("too much beside the content"));
                }
                fields.insert(key.to_owned(), value);
            }
        }
        let model = model.ok_or_else(|| A::Error::missing_field("model"))?;
        Ok((model, fields, walked.found))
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
    let key = model.provider_key_id.as_deref();
    let Some(key) = key.and_then(|id| snapshot.provider_keys.get_by_id(id)) else {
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

/// The `may_forward` of [`RequestBody::read`]: a guess from the first
/// `"model"` in the bytes that names a model, and from the configuration. It
/// decides nothing but whether the walk is worth its time.
pub(crate) fn may_forward(
    state: &ProxyState,
    auth: &AuthenticatedKey,
    surface: ApiSurface,
    bytes: &[u8],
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
    let worth_it = |model: &Model| {
        forwards(snapshot, model, surface)
            && !match surface {
                ApiSurface::Responses => holds_gateway_state(bytes),
                // Anthropic's own. What `dispatch` has for it records a target.
                _ if model.provider.as_deref() == Some("anthropic") => {
                    holds_unsigned_thinking(bytes)
                }
                _ => memmem::find(bytes, BILLING_LINE).is_some(),
            }
    };
    !guarded
        && match &entry.value.routing {
            None => worth_it(&entry.value),
            // Where one of them would have it parsed, that costs as much as
            // the others gain.
            Some(routing) => {
                let first = crate::routing::may_come_first(routing);
                !first.is_empty()
                    && first.iter().all(|target| {
                        let target = snapshot.models.get_by_name(&target.model_ref(snapshot));
                        target.is_some_and(|target| worth_it(&target.value))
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
            // Held twice.
            &large,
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
