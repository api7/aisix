//! Reasoning-continuity state an upstream returned on an assistant turn:
//! Claude's signed `thinking` and `redacted_thinking`, the signed reasoning
//! of other publishers, and content blocks a typed parser does not model,
//! kept as the upstream sent them. A model that reasons across a tool loop
//! needs this state back on the next turn; without it Claude silently
//! stops thinking, and an empty signature is refused.
//!
//! Every item records its origin: whether an official Claude publisher
//! produced it, and the provider key whose upstream answered. A signed
//! Claude item may go back to any Claude target; anything else may only go
//! back to where it came from. Which upstream counts as Claude is decided
//! by addressing (provider, host, platform publisher), never by matching a
//! model name.
//!
//! The state never passes through the masking or text-scanning walks that
//! rewrite a message: a signature or ciphertext must reach the upstream
//! byte-identical, and a raw block is opaque.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Who produced a reasoning item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Publisher {
    /// An official Claude publisher: Anthropic's own API, Vertex AI's
    /// `anthropic` publisher, or an Anthropic model on Bedrock.
    Claude,
    /// Any other upstream, a third-party Anthropic-compatible endpoint
    /// included.
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReasoningOrigin {
    pub publisher: Publisher,
    /// Id of the provider key whose upstream returned the item. `None` for
    /// an item a client replayed without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_key: Option<String>,
}

impl ReasoningOrigin {
    pub fn new(publisher: Publisher, provider_key: &str) -> Self {
        Self {
            publisher,
            provider_key: (!provider_key.is_empty()).then(|| provider_key.to_owned()),
        }
    }
}

/// The wire a raw block was received on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawWire {
    /// An Anthropic Messages content block of a type the gateway does not
    /// model.
    Anthropic,
    /// A native Gemini part carrying a `thoughtSignature`, or of a kind the
    /// gateway does not model.
    Gemini,
    /// A signed reasoning content part of a Chat Completions stream.
    OpenAi,
    /// An OpenAI Responses API `reasoning` output item, whole: its
    /// `encrypted_content` is what the upstream reads back on a later turn.
    Responses,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReasoningBlock {
    /// Readable reasoning and the signature covering it (Anthropic
    /// `thinking`, Converse `reasoningContent.reasoningText`).
    Thinking {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    /// Encrypted reasoning, as Claude's own `redacted_thinking.data` (the
    /// Converse `redactedContent` bytes are that string).
    Redacted { data: String },
    /// A block kept verbatim from the wire it arrived on.
    Raw { wire: RawWire, block: Value },
}

/// One item of an assistant turn's reasoning state, in upstream order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReasoningItem {
    pub origin: ReasoningOrigin,
    pub block: ReasoningBlock,
}

/// A streamed fragment of one reasoning item. Fragments sharing an `index`
/// (the item's position among the stream's reasoning items, from 0) are one
/// item: `Thinking` text concatenates and a signature completes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReasoningDelta {
    pub index: u32,
    pub item: ReasoningItem,
}

fn non_empty(s: &Option<String>) -> Option<&str> {
    s.as_deref().filter(|s| !s.is_empty())
}

impl ReasoningItem {
    pub fn thinking(origin: ReasoningOrigin, text: String, signature: Option<String>) -> Self {
        Self {
            origin,
            block: ReasoningBlock::Thinking { text, signature },
        }
    }

    pub fn redacted(origin: ReasoningOrigin, data: String) -> Self {
        Self {
            origin,
            block: ReasoningBlock::Redacted { data },
        }
    }

    pub fn raw(origin: ReasoningOrigin, wire: RawWire, block: Value) -> Self {
        Self {
            origin,
            block: ReasoningBlock::Raw { wire, block },
        }
    }

    /// The item as a Claude target takes it back, in Anthropic block form:
    /// a Claude-origin `thinking` with a non-empty signature or a
    /// `redacted_thinking` with data. `None` for anything else — an
    /// unsigned block is refused by Claude, and another publisher's state
    /// is never sent to it.
    pub fn claude_block(&self) -> Option<ClaudeBlock<'_>> {
        if self.origin.publisher != Publisher::Claude {
            return None;
        }
        self.signed_block()
    }

    /// A Gemini part holding the signature of the turn's answer text (see
    /// `gemini::response::answer_signature`).
    pub fn is_gemini_answer_signature(&self) -> bool {
        matches!(&self.block, ReasoningBlock::Raw { wire: RawWire::Gemini, block }
            if crate::gemini::response::answer_signature(block).is_some())
    }

    /// The `phase` of a Responses message, carried beside the turn's
    /// reasoning state.
    pub fn is_message_phase(&self) -> bool {
        matches!(&self.block, ReasoningBlock::Raw { wire: RawWire::Responses, block }
            if block["type"] == "message")
    }

    /// A `thinking` with a non-empty signature or a `redacted_thinking` with
    /// data, whoever produced it. Unsigned thinking is readable text, not
    /// state: it travels as the turn's reasoning text instead.
    pub fn signed_block(&self) -> Option<ClaudeBlock<'_>> {
        match &self.block {
            ReasoningBlock::Thinking { text, signature } => {
                non_empty(signature).map(|signature| ClaudeBlock::Thinking { text, signature })
            }
            ReasoningBlock::Redacted { data } if !data.is_empty() => {
                Some(ClaudeBlock::Redacted { data })
            }
            _ => None,
        }
    }

    /// Approximate heap-allocated byte footprint owned by this reasoning item
    /// (excluding `std::mem::size_of::<Self>()`).
    pub fn heap_bytes(&self) -> usize {
        let Self {
            origin:
                ReasoningOrigin {
                    publisher: _,
                    provider_key,
                },
            block,
        } = self;
        let origin_bytes = provider_key.as_ref().map_or(0, String::capacity);
        let block_bytes = match block {
            ReasoningBlock::Thinking { text, signature } => {
                text.capacity() + signature.as_ref().map_or(0, String::capacity)
            }
            ReasoningBlock::Redacted { data } => data.capacity(),
            ReasoningBlock::Raw { wire: _, block } => crate::chat::json_value_heap_bytes(block),
        };
        origin_bytes + block_bytes
    }
}

/// A reasoning item a Claude target accepts on replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaudeBlock<'a> {
    Thinking { text: &'a str, signature: &'a str },
    Redacted { data: &'a str },
}

impl ClaudeBlock<'_> {
    /// The Anthropic Messages content block.
    pub fn anthropic_json(&self) -> Value {
        match self {
            ClaudeBlock::Thinking { text, signature } => {
                serde_json::json!({"type": "thinking", "thinking": text, "signature": signature})
            }
            ClaudeBlock::Redacted { data } => {
                serde_json::json!({"type": "redacted_thinking", "data": data})
            }
        }
    }
}

/// Fold one streamed fragment into the turn's items: fragments sharing an
/// index are one item, whose `Thinking` text concatenates and whose last
/// non-empty signature completes it; any other fragment sets the item.
pub fn fold_delta(items: &mut Vec<ReasoningItem>, delta: &ReasoningDelta) {
    let index = delta.index as usize;
    let Some(existing) = items.get_mut(index) else {
        items.push(delta.item.clone());
        return;
    };
    match (&mut existing.block, &delta.item.block) {
        (
            ReasoningBlock::Thinking { text, signature },
            ReasoningBlock::Thinking {
                text: more,
                signature: sig,
            },
        ) => {
            text.push_str(more);
            if non_empty(sig).is_some() {
                signature.clone_from(sig);
            }
        }
        _ => *existing = delta.item.clone(),
    }
}

/// The Claude-origin `thinking` / `redacted_thinking` items of a turn in the
/// Chat Completions `thinking_blocks` shape, `None` when it has none. Other
/// publishers' state is not rendered there.
pub fn thinking_blocks(items: &[ReasoningItem]) -> Option<Value> {
    let blocks: Vec<Value> = items
        .iter()
        .filter(|item| item.origin.publisher == Publisher::Claude)
        .filter_map(|item| match &item.block {
            ReasoningBlock::Thinking { text, signature } => {
                let mut block = serde_json::json!({"type": "thinking", "thinking": text});
                if let Some(signature) = signature {
                    block["signature"] = signature.as_str().into();
                }
                Some(block)
            }
            ReasoningBlock::Redacted { data } => {
                Some(serde_json::json!({"type": "redacted_thinking", "data": data}))
            }
            ReasoningBlock::Raw { .. } => None,
        })
        .collect();
    (!blocks.is_empty()).then_some(Value::Array(blocks))
}

/// One streamed fragment in the `delta.thinking_blocks` element shape:
/// a Claude-origin text fragment, signature, or redacted block, with the
/// item's index. `None` for any other fragment.
pub fn thinking_block_delta(delta: &ReasoningDelta) -> Option<Value> {
    if delta.item.origin.publisher != Publisher::Claude {
        return None;
    }
    match &delta.item.block {
        ReasoningBlock::Thinking { text, signature } => {
            let mut block =
                serde_json::json!({"type": "thinking", "thinking": text, "index": delta.index});
            if let Some(signature) = non_empty(signature) {
                block["signature"] = signature.into();
            }
            Some(block)
        }
        ReasoningBlock::Redacted { data } => Some(
            serde_json::json!({"type": "redacted_thinking", "data": data, "index": delta.index}),
        ),
        ReasoningBlock::Raw { .. } => None,
    }
}

/// The reasoning items of a client-replayed `thinking_blocks` array: each
/// `thinking` and `redacted_thinking` element, as Claude-origin state with
/// no provider key. Elements of any other shape are ignored.
pub fn from_thinking_blocks(value: &Value) -> Vec<ReasoningItem> {
    let origin = ReasoningOrigin {
        publisher: Publisher::Claude,
        provider_key: None,
    };
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|block| match block.get("type").and_then(Value::as_str)? {
            "thinking" => Some(ReasoningItem::thinking(
                origin.clone(),
                block
                    .get("thinking")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                block
                    .get("signature")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            )),
            "redacted_thinking" => Some(ReasoningItem::redacted(
                origin.clone(),
                block.get("data")?.as_str()?.to_owned(),
            )),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn claude() -> ReasoningOrigin {
        ReasoningOrigin::new(Publisher::Claude, "pk-1")
    }

    #[test]
    fn only_signed_claude_state_goes_back_to_claude() {
        let other = ReasoningOrigin::new(Publisher::Other, "pk-2");
        let items = [
            ReasoningItem::thinking(claude(), "t".into(), Some("sig".into())),
            ReasoningItem::thinking(claude(), "t".into(), Some(String::new())),
            ReasoningItem::thinking(claude(), "t".into(), None),
            ReasoningItem::thinking(other.clone(), "t".into(), Some("sig".into())),
            ReasoningItem::redacted(claude(), "d".into()),
            ReasoningItem::redacted(other, "d".into()),
            ReasoningItem::raw(claude(), RawWire::Anthropic, json!({"type": "x"})),
        ];
        let restored: Vec<Value> = items
            .iter()
            .filter_map(ReasoningItem::claude_block)
            .map(|b| b.anthropic_json())
            .collect();
        assert_eq!(
            restored,
            [
                json!({"type": "thinking", "thinking": "t", "signature": "sig"}),
                json!({"type": "redacted_thinking", "data": "d"}),
            ]
        );
    }

    #[test]
    fn thinking_blocks_round_trip_as_claude_state() {
        let items = vec![
            ReasoningItem::thinking(claude(), "t".into(), Some("sig".into())),
            ReasoningItem::redacted(claude(), "d".into()),
            ReasoningItem::thinking(
                ReasoningOrigin::new(Publisher::Other, "pk"),
                "o".into(),
                None,
            ),
        ];
        let rendered = thinking_blocks(&items).unwrap();
        assert_eq!(
            rendered,
            json!([
                {"type": "thinking", "thinking": "t", "signature": "sig"},
                {"type": "redacted_thinking", "data": "d"},
            ])
        );
        let back = from_thinking_blocks(&rendered);
        assert_eq!(back.len(), 2);
        assert!(back
            .iter()
            .all(|i| i.origin.publisher == Publisher::Claude && i.origin.provider_key.is_none()));
        assert!(back.iter().all(|i| i.claude_block().is_some()));
    }
}
