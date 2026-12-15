//! What a follow-up turn pins its routing to, on every chat-style ingress
//! (`/v1/chat/completions`, `/v1/messages`, `/v1/responses` and Gemini
//! `generateContent`).
//!
//! Reasoning state an upstream issued goes back intact only to where it
//! came from. When a routing group sends the turn elsewhere, the state is
//! replaced or stripped as the attempt is serialized, and the model loses
//! it. So a group tries first the targets that can read the state the
//! request carries ([`crate::routing`]), named by:
//!
//! - the Responses tags ([`crate::responses_affinity`]): a target, and the
//!   provider keys tied to it;
//! - a carried-state envelope ([`aisix_gateway::reasoning_envelope`]) on
//!   `/v1/responses` and `/v1/messages`: the provider key its state came
//!   from;
//! - a Gemini thought signature's origin tag, on an assistant tool call's
//!   id or signature, or on a Gemini `generateContent` part: a digest of
//!   the provider key that issued it, matched against each candidate's key.
//!
//! When a request carries several, the most recent in the conversation
//! decides; a tagged `previous_response_id` wins over all. A signed block
//! an official Claude publisher issued goes back to any Claude target, so
//! when it is the most recent the request is not pinned at all.
//! Nothing here changes what an attempt sends.

use aisix_gateway::reasoning_envelope::{is_envelope, EnvelopeKey, TurnState};
use aisix_gateway::tool_calls::{split_signed_id, tool_call_origin_tag, untag_thought_signature};
use aisix_gateway::ChatFormat;
use serde_json::Value;

use crate::responses_affinity::{Boundary, Origin};

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PinOrigin {
    /// The target a Responses tag names.
    Target(Origin),
    /// The provider key (its id) whose upstream issued the state.
    ProviderKey(String),
    /// The origin tag of that provider key
    /// ([`aisix_gateway::tool_calls::thought_signature_origin`]).
    ProviderKeyTag(String),
}

/// The targets that can read one pinned origin's context.
pub(crate) enum PinBoundary {
    Target(Boundary),
    ProviderKey(String),
    ProviderKeyTag(String),
}

impl PinBoundary {
    pub(crate) fn of(snapshot: &aisix_core::AisixSnapshot, pin: &PinOrigin) -> Self {
        match pin {
            PinOrigin::Target(origin) => Self::Target(Boundary::of(snapshot, origin)),
            PinOrigin::ProviderKey(key) => Self::ProviderKey(key.clone()),
            PinOrigin::ProviderKeyTag(tag) => Self::ProviderKeyTag(tag.clone()),
        }
    }

    pub(crate) fn is_origin(&self, target_id: &str) -> bool {
        matches!(self, Self::Target(b) if b.is_origin(target_id))
    }

    pub(crate) fn contains(&self, target_id: &str, target_provider_key_id: Option<&str>) -> bool {
        match self {
            Self::Target(b) => b.contains(target_id, target_provider_key_id),
            Self::ProviderKey(key) => target_provider_key_id == Some(key.as_str()),
            Self::ProviderKeyTag(tag) => target_provider_key_id
                .and_then(aisix_gateway::tool_calls::thought_signature_origin)
                .is_some_and(|t| t == *tag),
        }
    }
}

/// Whether a request addressing `entry` can be reordered by a pin: a
/// routing group, or a semantic router that may pick one. Skips reading
/// the history for every other kind.
pub(crate) fn may_route(entry: &aisix_core::Model) -> bool {
    entry.is_routing() || entry.is_semantic()
}

/// What one block of a turn says about the reasoning state it carries.
#[derive(Debug, PartialEq)]
pub(crate) enum Found {
    /// State only the targets this origin names can read.
    Pin(PinOrigin),
    /// A signed Claude block, which any Claude target reads back: the turn
    /// carries state, and it pins nothing.
    Claude,
}

impl Found {
    pub(crate) fn pin(self) -> Option<PinOrigin> {
        match self {
            Self::Pin(pin) => Some(pin),
            Self::Claude => None,
        }
    }
}

fn tag(tag: impl Into<String>) -> Found {
    Found::Pin(PinOrigin::ProviderKeyTag(tag.into()))
}

/// What an envelope carries: the provider key of its latest item other
/// than a signed Claude block, else of the fields it carries; else, when
/// it holds signed Claude blocks only, [`Found::Claude`].
fn envelope(value: &str, key: Option<&EnvelopeKey>) -> Option<Found> {
    if !is_envelope(value) {
        return None;
    }
    let state = TurnState::open(value, key?)?;
    let claude = state.items.iter().any(|item| item.claude_block().is_some());
    state
        .items
        .iter()
        .rev()
        .filter(|item| item.claude_block().is_none())
        .find_map(|item| item.origin.provider_key.clone())
        .or_else(|| state.fields.map(|f| f.provider_key))
        .filter(|k| !k.is_empty())
        .map(|k| Found::Pin(PinOrigin::ProviderKey(k)))
        .or(claude.then_some(Found::Claude))
}

/// `/v1/chat/completions`: decided by the latest assistant turn carrying
/// reasoning state — a tool call recording the provider key that issued
/// its thought signature, reasoning items a Responses upstream returned
/// (opened from the turn's `thinking_blocks` by
/// [`crate::responses_upstream::open_replayed`]), or Claude's
/// `thinking_blocks`.
pub(crate) fn chat(req: &ChatFormat) -> Option<PinOrigin> {
    req.messages
        .iter()
        .rev()
        .filter(|m| m.role == aisix_gateway::chat::Role::Assistant)
        .find_map(|m| {
            m.extra
                .get("tool_calls")
                .and_then(Value::as_array)
                .and_then(|calls| calls.iter().rev().find_map(tool_call_origin_tag))
                .map(tag)
                .or_else(|| {
                    m.reasoning_blocks
                        .iter()
                        .rev()
                        .filter(|item| item.claude_block().is_none())
                        .find_map(|item| item.origin.provider_key.clone())
                        .map(|key| Found::Pin(PinOrigin::ProviderKey(key)))
                })
                .or_else(|| {
                    m.reasoning_blocks
                        .iter()
                        .any(|item| item.claude_block().is_some())
                        .then_some(Found::Claude)
                })
        })?
        .pin()
}

/// Gemini `generateContent`: the latest `model` part whose thought
/// signature, or whose `functionCall` id, records the issuing provider key.
pub(crate) fn gemini_contents(body: &Value) -> Option<PinOrigin> {
    let part_tag = |part: &Value| {
        ["thoughtSignature", "thought_signature"]
            .iter()
            .find_map(|k| untag_thought_signature(part.get(*k)?.as_str()?).map(|(tag, _)| tag))
            .or_else(|| {
                let call = part.get("functionCall").or(part.get("function_call"))?;
                split_signed_id(call.get("id")?.as_str()?)
                    .1
                    .map(str::to_owned)
            })
    };
    body.get("contents")?
        .as_array()?
        .iter()
        .rev()
        .filter(|turn| turn.get("role").and_then(Value::as_str) == Some("model"))
        .find_map(|turn| {
            turn.get("parts")?
                .as_array()?
                .iter()
                .rev()
                .find_map(part_tag)
        })
        .map(PinOrigin::ProviderKeyTag)
}

/// `/v1/messages`: decided by the latest assistant block carrying reasoning
/// state — a `tool_use` id carrying a thought signature, a `thinking`
/// signature / `redacted_thinking` data holding an envelope, or one of
/// Claude's own.
pub(crate) fn messages(body: &Value, key: Option<&EnvelopeKey>) -> Option<PinOrigin> {
    let block = |block: &Value| {
        let field = match block.get("type").and_then(Value::as_str)? {
            "tool_use" => return split_signed_id(block.get("id")?.as_str()?).1.map(tag),
            "thinking" => "signature",
            "redacted_thinking" => "data",
            _ => return None,
        };
        let value = block.get(field)?.as_str().filter(|v| !v.is_empty())?;
        if is_envelope(value) {
            envelope(value, key)
        } else {
            Some(Found::Claude)
        }
    };
    body.get("messages")?
        .as_array()?
        .iter()
        .rev()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
        .find_map(|m| m.get("content")?.as_array()?.iter().rev().find_map(block))?
        .pin()
}

/// One `/v1/responses` input item's reasoning state, beside the Responses
/// tags: a tool call item whose `call_id` carries a thought signature, or
/// an item whose `encrypted_content` is an envelope.
pub(crate) fn responses_item(item: &Value, key: Option<&EnvelopeKey>) -> Option<Found> {
    if let Some(value) = item.get("encrypted_content").and_then(Value::as_str) {
        return envelope(value, key);
    }
    if matches!(
        item.get("type").and_then(Value::as_str),
        Some("function_call" | "custom_tool_call" | "tool_search_call")
    ) {
        return split_signed_id(item.get("call_id")?.as_str()?).1.map(tag);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisix_gateway::reasoning_envelope::CarriedFields;
    use aisix_gateway::reasoning_state::{Publisher, RawWire, ReasoningItem, ReasoningOrigin};
    use aisix_gateway::tool_calls::{signed_id, tag_thought_signature, thought_signature_origin};
    use serde_json::json;

    fn tag_of(key: &str) -> Option<PinOrigin> {
        Some(PinOrigin::ProviderKeyTag(
            thought_signature_origin(key).unwrap(),
        ))
    }

    fn sealed(items: Vec<ReasoningItem>, fields: Option<&str>, key: &EnvelopeKey) -> String {
        TurnState {
            items,
            fields: fields.map(|pk| CarriedFields {
                provider_key: pk.into(),
                fields: serde_json::Map::from_iter([("x".into(), json!(1))]),
            }),
        }
        .seal(key)
        .unwrap()
    }

    #[test]
    fn the_latest_tool_call_names_the_key() {
        let req: ChatFormat = serde_json::from_value(json!({"model": "m", "messages": [
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": signed_id("a", "c2ln", "pk-old"), "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": signed_id("b", "c2ln", "pk-tool"), "content": "x"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "b", "type": "function", "function": {"name": "f", "arguments": "{}"},
                 "extra_content": {"google": {"thought_signature": tag_thought_signature("c2ln", "pk-new").unwrap()}}},
                {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "user", "content": "go"}
        ]}))
        .unwrap();
        assert_eq!(chat(&req), tag_of("pk-new"));
        let plain: ChatFormat = serde_json::from_value(
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
        )
        .unwrap();
        assert_eq!(chat(&plain), None);
    }

    #[test]
    fn a_gemini_part_names_the_key() {
        let body = json!({"contents": [
            {"role": "model", "parts": [{"text": "a", "thoughtSignature": tag_thought_signature("c2ln", "pk-old").unwrap()}]},
            {"role": "user", "parts": [{"text": "b", "thoughtSignature": tag_thought_signature("c2ln", "pk-user").unwrap()}]},
            {"role": "model", "parts": [
                {"functionCall": {"name": "f", "args": {}}, "thoughtSignature": tag_thought_signature("c2ln", "pk-new").unwrap()},
                {"functionCall": {"name": "f", "args": {}}}]},
        ]});
        assert_eq!(gemini_contents(&body), tag_of("pk-new"));
        assert_eq!(
            gemini_contents(
                &json!({"contents": [{"role": "model", "parts": [{"text": "x", "thoughtSignature": "c2ln"}]}]})
            ),
            None
        );
    }

    #[test]
    fn a_messages_turn_names_the_key_unless_claude_issued_it() {
        let key = EnvelopeKey::derive(b"secret");
        let other = |pk: &str| {
            ReasoningItem::raw(
                ReasoningOrigin::new(Publisher::Other, pk),
                RawWire::Gemini,
                json!({"thoughtSignature": "g"}),
            )
        };
        let claude = ReasoningItem::thinking(
            ReasoningOrigin::new(Publisher::Claude, "pk-claude"),
            "t".into(),
            Some("sig".into()),
        );
        let turn =
            |content: Value| json!({"messages": [{"role": "assistant", "content": content}]});

        let env = sealed(vec![other("pk-a"), claude.clone()], None, &key);
        let body = turn(json!([{"type": "thinking", "thinking": "t", "signature": env}]));
        assert_eq!(
            messages(&body, Some(&key)),
            Some(PinOrigin::ProviderKey("pk-a".into()))
        );
        // Without the environment's key the envelope says nothing.
        assert_eq!(messages(&body, None), None);

        let only_claude = sealed(vec![claude.clone()], None, &key);
        // An unsigned Claude block goes back only to its own key.
        let raw_claude = sealed(
            vec![ReasoningItem::raw(
                ReasoningOrigin::new(Publisher::Claude, "pk-raw"),
                RawWire::Anthropic,
                json!({"type": "x"}),
            )],
            None,
            &key,
        );
        assert_eq!(
            messages(
                &turn(json!([{"type": "redacted_thinking", "data": raw_claude}])),
                Some(&key)
            ),
            Some(PinOrigin::ProviderKey("pk-raw".into()))
        );
        assert_eq!(
            messages(
                &turn(json!([{"type": "redacted_thinking", "data": only_claude}])),
                Some(&key)
            ),
            None
        );
        let fields = sealed(vec![claude], Some("pk-fields"), &key);
        assert_eq!(
            messages(
                &turn(json!([{"type": "redacted_thinking", "data": fields}])),
                Some(&key)
            ),
            Some(PinOrigin::ProviderKey("pk-fields".into()))
        );

        // The later block wins: a tool call after the thinking.
        let body = turn(json!([
            {"type": "thinking", "thinking": "t", "signature": env},
            {"type": "tool_use", "id": signed_id("t1", "c2ln", "pk-b"), "name": "f", "input": {}}
        ]));
        assert_eq!(messages(&body, Some(&key)), tag_of("pk-b"));
    }

    /// The latest turn carrying reasoning state decides: a newer signed
    /// Claude turn leaves the request unpinned rather than handing it to
    /// an older Gemini turn's key, and an older Claude turn does not stop
    /// a newer Gemini one.
    #[test]
    fn a_newer_claude_turn_leaves_the_request_unpinned() {
        let gemini_use = json!({"type": "tool_use", "id": signed_id("t1", "c2ln", "pk-g"), "name": "f", "input": {}});
        let claude_thinking =
            json!({"type": "thinking", "thinking": "t", "signature": "claude-sig"});
        let turn = |content: Value| json!({"role": "assistant", "content": content});
        let body = |turns: Vec<Value>| json!({"messages": turns});
        assert_eq!(
            messages(
                &body(vec![
                    turn(json!([gemini_use])),
                    turn(json!([claude_thinking, {"type": "text", "text": "x"}]))
                ]),
                None
            ),
            None
        );
        assert_eq!(
            messages(
                &body(vec![
                    turn(json!([claude_thinking])),
                    turn(json!([gemini_use]))
                ]),
                None
            ),
            tag_of("pk-g")
        );

        let gemini_call = json!({"id": signed_id("a", "c2ln", "pk-g"), "type": "function",
            "function": {"name": "f", "arguments": "{}"}});
        let chat_req = |claude_last: bool| -> ChatFormat {
            let gemini = json!({"role": "assistant", "content": null, "tool_calls": [gemini_call]});
            let claude = json!({"role": "assistant", "content": "x",
                "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "claude-sig"}]});
            let turns = if claude_last {
                vec![gemini, claude]
            } else {
                vec![claude, gemini]
            };
            serde_json::from_value(json!({"model": "m", "messages": turns})).unwrap()
        };
        assert_eq!(chat(&chat_req(true)), None);
        assert_eq!(chat(&chat_req(false)), tag_of("pk-g"));
    }

    #[test]
    fn a_responses_item_names_the_key() {
        let key = EnvelopeKey::derive(b"secret");
        let env = sealed(vec![], Some("pk-a"), &key);
        assert_eq!(
            responses_item(
                &json!({"type": "reasoning", "encrypted_content": env}),
                Some(&key)
            )
            .and_then(Found::pin),
            Some(PinOrigin::ProviderKey("pk-a".into()))
        );
        assert_eq!(
            responses_item(
                &json!({"type": "function_call", "call_id": signed_id("c", "c2ln", "pk-b"), "name": "f", "arguments": "{}"}),
                Some(&key)
            )
            .and_then(Found::pin),
            tag_of("pk-b")
        );
        for kind in ["custom_tool_call", "tool_search_call"] {
            assert_eq!(
                responses_item(
                    &json!({"type": kind, "call_id": signed_id("c", "c2ln", "pk-c")}),
                    Some(&key)
                )
                .and_then(Found::pin),
                tag_of("pk-c")
            );
        }
        assert_eq!(
            responses_item(
                &json!({"type": "reasoning", "encrypted_content": "gAAAA"}),
                Some(&key)
            ),
            None
        );
    }

    #[test]
    fn a_tag_matches_only_its_own_key() {
        let b = PinBoundary::ProviderKeyTag(thought_signature_origin("pk-a").unwrap());
        assert!(b.contains("m1", Some("pk-a")));
        assert!(!b.contains("m1", Some("pk-b")));
        assert!(!b.contains("m1", None));
        assert!(!b.is_origin("m1"));
        let b = PinBoundary::ProviderKey("pk-a".into());
        assert!(b.contains("m1", Some("pk-a")) && !b.contains("m1", Some("pk-b")));
    }
}
