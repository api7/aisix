//! The request fields each upstream wire builds from the conversation.
//!
//! A chat request's unmodelled top-level fields (`ChatFormat::extra`) reach
//! the upstream body as sent, so a caller can use a provider's own
//! parameter. A field named like one the wire builds from the conversation
//! is never relayed that way, whether or not the gateway writes its own
//! copy: relayed, it reaches the model unseen by the input guardrails, which
//! read the conversation, or sits beside the gateway's copy as a duplicate
//! key. Every bridge that relays `extra` filters it through
//! [`is_conversation_field`]. The Gemini `generateContent` builder relays only
//! the few `extra` fields it names, none of them one of these, so it needs no
//! entry here.

/// An upstream request body a bridge builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wire {
    /// OpenAI Chat Completions, and every OpenAI-compatible endpoint.
    OpenAiChat,
    /// The Anthropic Messages body: Anthropic's API, and Claude on Bedrock
    /// `InvokeModel` and Vertex AI `rawPredict`.
    Anthropic,
    /// Bedrock Converse, its `additionalModelRequestFields` included (they
    /// merge into the model's own request body).
    Converse,
    /// The OpenAI Responses body.
    Responses,
}

impl Wire {
    /// The fields this wire's body carries the conversation in.
    pub const fn conversation_fields(self) -> &'static [&'static str] {
        match self {
            Self::OpenAiChat => &["messages"],
            Self::Anthropic => &["messages", "system"],
            Self::Converse => &["messages", "system"],
            Self::Responses => &["input", "instructions", "prompt"],
        }
    }
}

/// Whether `key` names a field `wire` builds from the conversation, which
/// a caller's top-level field must not stand in for.
pub fn is_conversation_field(wire: Wire, key: &str) -> bool {
    wire.conversation_fields().contains(&key)
}

/// `extra` without the fields `wire` builds from the conversation.
pub fn drop_conversation_fields(
    extra: &mut serde_json::Map<String, serde_json::Value>,
    wire: Wire,
) {
    extra.retain(|key, _| !is_conversation_field(wire, key));
}
