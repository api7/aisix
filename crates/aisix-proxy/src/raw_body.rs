//! Whether a request can go to the upstream as the client has sent it.
//!
//! It can when client and upstream speak the same protocol and nothing needs
//! the content: no guardrail, no response cache, no content in a log, no
//! rewriting for the target. In case of doubt it takes the usual way.

use std::sync::{Arc, LazyLock};

use aisix_core::{Adapter, AisixSnapshot, ApiSurface, Model, ProviderKey};
use aisix_gateway::raw_request::RawRequest;
use aisix_gateway::ChatFormat;
use axum::body::Bytes;
use memchr::memmem::Finder;
use serde_json::Value;

use crate::dispatch::{chat_upstream, ChatUpstream};

/// What has none of these has nothing that the gateway takes out or replaces.
struct Marks(Vec<Finder<'static>>);

impl Marks {
    fn new(marks: &'static [&'static str]) -> Self {
        let every = [
            // A letter that is written as an escape can hide any other mark.
            "\\u002",
            "\\u003",
            "\\u004",
            "\\u005",
            "\\u006",
            "\\u007",
            aisix_gateway::tool_calls::THOUGHT_SIGNATURE_SEPARATOR,
            aisix_gateway::tool_calls::TAGGED_THOUGHT_SIGNATURE_PREFIX,
        ];
        let all = every.iter().chain(marks).copied();
        Self(all.map(|mark: &'static str| Finder::new(mark)).collect())
    }

    fn are_in(&self, body: &[u8]) -> bool {
        self.0.iter().any(|mark| mark.find(body).is_some())
    }
}

static CHAT: LazyLock<Marks> = LazyLock::new(|| {
    Marks::new(&[
        "\"developer\"",
        "\"file_id\"",
        "\"thinking_blocks\"",
        "\"content_blocks\"",
        "\"extra_content\"",
        "\"thought_signature\"",
        "\"function_call\"",
        "\"refusal\"",
        "\"reasoning",
        "\"thinking\"",
    ])
});
static MESSAGES: LazyLock<Marks> = LazyLock::new(|| {
    Marks::new(&[
        "x-anthropic-billing-header",
        "\"redacted_thinking\"",
        "\"signature\"",
        "\"thinking\":\"",
        "\"thinking\": \"",
        "\"output_config\"",
    ])
});
static RESPONSES: LazyLock<Marks> = LazyLock::new(|| {
    Marks::new(&[
        "\"encrypted_content\"",
        "\"file_id\"",
        "\"file_ids\"",
        "\"additional_tools\"",
        "\"image_generation\"",
        "\"previous_response_id\"",
        "\"comparison_response_id\"",
    ])
});

/// The model and its key, when nothing in the configuration needs the content.
fn target(snapshot: &AisixSnapshot, raw: &RawRequest) -> Option<(Arc<Model>, Arc<ProviderKey>)> {
    if !snapshot.guardrails.is_empty()
        || !snapshot.cache_policies.is_empty()
        || !snapshot.observability_exporters.is_empty()
    {
        return None;
    }
    let name: &str = serde_json::from_str(raw.get("model")?).ok()?;
    let entry = snapshot.models.get_by_name(name)?;
    let model = &entry.value;
    if model.is_routing()
        || model.is_ensemble()
        || model.is_semantic()
        || model.effort_mapping.is_some()
    {
        return None;
    }
    let key = snapshot
        .provider_keys
        .get_by_id(model.provider_key_id.as_deref()?)?;
    let request = key.value.request.as_ref();
    let response = key.value.response.as_ref();
    if request.is_some_and(|r| r.rewrites_body())
        || response.is_some_and(|r| r.content_list_to_string)
    {
        return None;
    }
    Some((Arc::new(model.clone()), Arc::new(key.value.clone())))
}

pub(crate) fn chat(snapshot: &AisixSnapshot, body: &Bytes) -> Option<ChatFormat> {
    let raw = RawRequest::read(body)?;
    let (model, key) = target(snapshot, &raw)?;
    let is_openai = key.provider.trim().eq_ignore_ascii_case("openai");
    if !is_openai || !matches!(key.adapter, None | Some(Adapter::Openai)) || CHAT.are_in(body) {
        return None;
    }
    // A key can have Chat Completions off and be served through Gemini or
    // the Responses API, which need the messages.
    if chat_upstream(&key) != ChatUpstream::DefaultBridge {
        return None;
    }
    let messages = raw.get("messages")?.strip_prefix('[')?.trim_start();
    let has_both_caps =
        raw.get("max_tokens").is_some() && raw.get("max_completion_tokens").is_some();
    if messages.starts_with(']') || has_both_caps {
        return None;
    }
    let _ = model;
    ChatFormat::outline(Arc::new(raw))
}

pub(crate) fn messages(snapshot: &AisixSnapshot, body: &Bytes) -> Option<(Arc<RawRequest>, Value)> {
    let raw = RawRequest::read(body)?;
    let (model, key) = target(snapshot, &raw)?;
    let is_native = crate::dispatch::serves_natively_with(&model, Some(&key), ApiSurface::Messages);
    let is_platform = matches!(key.adapter, Some(Adapter::Bedrock | Adapter::Vertex));
    if !is_native || is_platform || MESSAGES.are_in(body) || !has_plain_ids(body) {
        return None;
    }
    raw.get("messages")?.strip_prefix('[')?;
    let outline = raw.outline(&["messages", "system", "tools"])?;
    Some((Arc::new(raw), Value::Object(outline)))
}

pub(crate) fn responses(
    snapshot: &AisixSnapshot,
    body: &Bytes,
) -> Option<(Arc<RawRequest>, Value)> {
    let raw = RawRequest::read(body)?;
    let (model, key) = target(snapshot, &raw)?;
    let is_native =
        crate::dispatch::serves_natively_with(&model, Some(&key), ApiSurface::Responses);
    if !is_native || crate::dispatch::is_azure_key(&key) || RESPONSES.are_in(body) {
        return None;
    }
    let outline = raw.outline(&["input", "instructions", "tools"])?;
    Some((Arc::new(raw), Value::Object(outline)))
}

/// Whether Claude takes every id of a tool call as it is.
fn has_plain_ids(body: &[u8]) -> bool {
    static IDS: LazyLock<[Finder<'static>; 2]> =
        LazyLock::new(|| [Finder::new("\"tool_use_id\""), Finder::new("\"id\"")]);
    IDS.iter().all(|id| {
        id.find_iter(body).all(|at| {
            let rest = &body[at + id.needle().len()..];
            let value = rest.trim_ascii_start().strip_prefix(b":");
            let value = value.and_then(|rest| rest.trim_ascii_start().strip_prefix(b"\""));
            let Some(value) = value else { return true };
            let length = value.iter().position(|b| *b == b'"').unwrap_or(0);
            (1..=64).contains(&length)
                && value[..length]
                    .iter()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        })
    })
}
