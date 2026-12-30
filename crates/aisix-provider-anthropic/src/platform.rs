//! An Anthropic Messages body sent to Claude on a cloud platform's own
//! Messages routes — Amazon Bedrock `InvokeModel` and Vertex AI
//! `rawPredict` — instead of being translated through the chat form.
//!
//! Both platforms take the Anthropic Messages body with a few differences,
//! which [`shape_request`] applies and nothing else:
//!
//! - the model is named by the URL, so `model` leaves the body, and the
//!   platform's own `anthropic_version` goes in;
//! - a closed set of top-level fields is accepted ([`allowed_fields`]),
//!   plus the fields the provider key's body overrides name
//!   ([`override_fields`]), and `metadata` carries `user_id` only;
//! - `anthropic-beta` values are the ones the platform knows
//!   ([`platform_beta`]), mapped to its own names where they differ —
//!   Bedrock reads them from the body's `anthropic_beta`, Vertex AI from
//!   the header;
//! - a `cache_control` marker loses the sub-fields the platform refuses;
//! - neither platform reads media from a URL, so the gateway downloads it
//!   ([`media_urls`] / [`inline_media`]).
//!
//! Reference:
//! <https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages-request-response.html>,
//! <https://cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/use-claude>.

use std::collections::BTreeSet;

use aisix_core::RequestOverrides;
use aisix_gateway::media_fetch::{FetchedMedia, MediaUrl};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    Bedrock,
    Vertex,
}

impl Platform {
    /// The upstream's name in a client-facing message.
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Bedrock => "Claude on Amazon Bedrock",
            Self::Vertex => "Claude on Vertex AI",
        }
    }

    fn anthropic_version(self) -> &'static str {
        match self {
            Self::Bedrock => "bedrock-2023-05-31",
            Self::Vertex => "vertex-2023-10-16",
        }
    }
}

/// The top-level request fields Bedrock `InvokeModel` accepts for Claude.
const BEDROCK_FIELDS: &[&str] = &[
    "anthropic_version",
    "anthropic_beta",
    "max_tokens",
    "messages",
    "system",
    "stop_sequences",
    "temperature",
    "top_p",
    "top_k",
    "tools",
    "tool_choice",
    "thinking",
    "metadata",
    "output_config",
    "safeguards",
    "context_management",
];

/// The top-level request fields forwarded to Vertex AI `rawPredict`: the
/// Anthropic Messages request fields, without `service_tier`, which
/// Vertex AI refuses.
const VERTEX_FIELDS: &[&str] = &[
    "anthropic_version",
    "max_tokens",
    "messages",
    "metadata",
    "stop_sequences",
    "stream",
    "system",
    "temperature",
    "thinking",
    "tool_choice",
    "tools",
    "top_k",
    "top_p",
    "inference_geo",
    "mcp_servers",
    "context_management",
    "compaction",
    "container",
    "output_config",
    "speed",
    "cache_control",
    "safeguards",
];

pub fn allowed_fields(platform: Platform) -> &'static [&'static str] {
    match platform {
        Platform::Bedrock => BEDROCK_FIELDS,
        Platform::Vertex => VERTEX_FIELDS,
    }
}

/// The top-level fields a provider key's body overrides name: each
/// `param_renames` target and each `default_body_fields` key. The operator
/// asked for them in the upstream body, so they pass [`allowed_fields`].
pub fn override_fields(overrides: Option<&RequestOverrides>) -> impl Iterator<Item = &str> {
    overrides.into_iter().flat_map(|r| {
        r.param_renames
            .values()
            .map(String::as_str)
            .chain(r.default_body_fields.keys().map(String::as_str))
    })
}

/// `anthropic-beta` values Bedrock accepts, keyed by the Anthropic name.
/// A value not listed is dropped: Bedrock answers an unknown one with 400
/// ("invalid beta flag"). Measured against Claude Sonnet 4.5 and Haiku 4.5
/// `InvokeModel`; `CountTokens` takes fewer
/// ([`bedrock_count_tokens_invoke_body`]).
const BEDROCK_BETAS: &[(&str, &str)] = &[
    (
        "advanced-tool-use-2025-11-20",
        "tool-search-tool-2025-10-19",
    ),
    ("claude-code-20250219", "claude-code-20250219"),
    ("compact-2026-01-12", "compact-2026-01-12"),
    ("computer-use-2025-01-24", "computer-use-2025-01-24"),
    ("computer-use-2025-11-24", "computer-use-2025-11-24"),
    ("context-1m-2025-08-07", "context-1m-2025-08-07"),
    (
        "context-management-2025-06-27",
        "context-management-2025-06-27",
    ),
    (
        "dev-full-thinking-2025-05-14",
        "dev-full-thinking-2025-05-14",
    ),
    ("effort-2025-11-24", "effort-2025-11-24"),
    (
        "fine-grained-tool-streaming-2025-05-14",
        "fine-grained-tool-streaming-2025-05-14",
    ),
    (
        "interleaved-thinking-2025-05-14",
        "interleaved-thinking-2025-05-14",
    ),
    (
        "mid-conversation-output-config-2026-07-01",
        "mid-conversation-output-config-2026-07-01",
    ),
    (
        "mid-conversation-tool-changes-2026-07-01",
        "mid-conversation-tool-changes-2026-07-01",
    ),
    ("output-128k-2025-02-19", "output-128k-2025-02-19"),
    (
        "structured-outputs-2025-11-13",
        "structured-outputs-2025-11-13",
    ),
    (THINKING_BINDING_BETA, THINKING_BINDING_BETA),
    (
        "thinking-token-count-2026-05-13",
        "thinking-token-count-2026-05-13",
    ),
    (
        "token-efficient-tools-2025-02-19",
        "token-efficient-tools-2025-02-19",
    ),
    ("tool-examples-2025-10-29", "tool-examples-2025-10-29"),
    ("tool-search-tool-2025-10-19", "tool-search-tool-2025-10-19"),
];

/// `anthropic-beta` values Vertex AI accepts, keyed by the Anthropic name.
const VERTEX_BETAS: &[(&str, &str)] = &[
    (
        "advanced-tool-use-2025-11-20",
        "tool-search-tool-2025-10-19",
    ),
    ("compact-2026-01-12", "compact-2026-01-12"),
    ("computer-use-2025-01-24", "computer-use-2025-01-24"),
    ("computer-use-2025-11-24", "computer-use-2025-11-24"),
    ("context-1m-2025-08-07", "context-1m-2025-08-07"),
    (
        "context-management-2025-06-27",
        "context-management-2025-06-27",
    ),
    (
        "dangerous-tool-use-2026-09-03",
        "dangerous-tool-use-2026-09-03",
    ),
    (
        "interleaved-thinking-2025-05-14",
        "interleaved-thinking-2025-05-14",
    ),
    ("per-turn-control-2026-07-01", "per-turn-control-2026-07-01"),
    (THINKING_BINDING_BETA, THINKING_BINDING_BETA),
    (
        "thinking-display-updates-2026-08-18",
        "thinking-display-updates-2026-08-18",
    ),
    ("tool-search-tool-2025-10-19", "tool-search-tool-2025-10-19"),
    ("web-search-2025-03-05", "web-search-2025-03-05"),
    ("inline-tools-2026-09-15", "inline-tools-2026-09-15"),
];

/// The platform's name for an Anthropic `anthropic-beta` value, `None`
/// when the platform does not take it.
pub fn platform_beta(platform: Platform, beta: &str) -> Option<&'static str> {
    let table = match platform {
        Platform::Bedrock => BEDROCK_BETAS,
        Platform::Vertex => VERTEX_BETAS,
    };
    table.iter().find(|(k, _)| *k == beta).map(|(_, v)| *v)
}

const THINKING_BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";
const COMPACT_BETA: &str = "compact-2026-01-12";
const CONTEXT_MANAGEMENT_BETA: &str = "context-management-2025-06-27";
/// The beta each computer-use tool version needs.
const COMPUTER_USE_BETAS: &[(&str, &str)] = &[
    ("computer_20250124", "computer-use-2025-01-24"),
    ("computer_20251124", "computer-use-2025-11-24"),
];
const TOOL_SEARCH_BETA: &str = "tool-search-tool-2025-10-19";
const WEB_SEARCH_BETA: &str = "web-search-2025-03-05";
const DANGEROUS_TOOL_USE_BETA: &str = "dangerous-tool-use-2026-09-03";
const PER_TURN_CONTROL_BETA: &str = "per-turn-control-2026-07-01";

/// The beta a body's `thinking.block_binding` needs. Without it every
/// upstream answers the field with a 400, and an OpenAI-format caller has no
/// `anthropic-beta` of its own to name it in.
pub fn thinking_binding_beta(body: &Map<String, Value>) -> Option<&'static str> {
    body.get("thinking")?
        .get("block_binding")
        .map(|_| THINKING_BINDING_BETA)
}

/// Add `beta` to the `anthropic-beta` values `headers` already carry.
pub fn add_header_beta(headers: &mut http::HeaderMap, beta: &'static str) {
    let mut betas = header_betas(Some(headers));
    if betas.iter().any(|b| b == beta) {
        return;
    }
    betas.push(beta.to_string());
    if let Ok(value) = http::HeaderValue::from_str(&betas.join(",")) {
        headers.insert("anthropic-beta", value);
    }
}

/// The `context_management.edits` types Bedrock `InvokeModel` runs, with
/// the beta each needs. Any other edit is refused there with a 400.
const BEDROCK_CONTEXT_EDITS: &[(&str, &str)] = &[
    ("compact_20260112", COMPACT_BETA),
    ("clear_tool_uses_20250919", CONTEXT_MANAGEMENT_BETA),
];

/// The values of every `anthropic-beta` header in `headers`, comma lists
/// split.
pub fn header_betas(headers: Option<&http::HeaderMap>) -> Vec<String> {
    headers
        .into_iter()
        .flat_map(|h| h.get_all("anthropic-beta"))
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
        .collect()
}

/// Take the betas a body carries in `anthropic_beta`: a list, or one string
/// of comma-separated values.
pub fn take_body_betas(body: &mut Map<String, Value>) -> Vec<String> {
    let written = match body.shift_remove("anthropic_beta") {
        Some(Value::String(betas)) => vec![betas],
        Some(Value::Array(betas)) => betas
            .into_iter()
            .filter_map(|beta| match beta {
                Value::String(beta) => Some(beta),
                _ => None,
            })
            .collect(),
        _ => return Vec::new(),
    };
    written
        .iter()
        .flat_map(|betas| betas.split(','))
        .map(str::trim)
        .filter(|beta| !beta.is_empty())
        .map(str::to_string)
        .collect()
}

/// The Claude model name inside a platform model id —
/// `claude-sonnet-4-5-20250929-v1:0` out of
/// `us.anthropic.claude-sonnet-4-5-20250929-v1:0` or an inference-profile
/// ARN ending in one, `claude-sonnet-4-5@20250929` as it is.
pub fn claude_name(upstream_id: &str) -> &str {
    let tail = upstream_id.rsplit('/').next().unwrap_or(upstream_id);
    match tail.to_ascii_lowercase().find("claude") {
        Some(at) => &tail[at..],
        None => tail,
    }
}

/// Adapt a caller's Anthropic Messages body for `platform` in place and
/// return the `anthropic-beta` values to send: on Bedrock they are also
/// written into the body, on Vertex AI the caller sends them as the
/// header. `betas` are the request's own (`anthropic-beta` headers).
/// `overrides` are the provider key's body overrides, already applied to
/// `body`: the fields they name stay ([`override_fields`]).
pub fn shape_request(
    body: &mut Value,
    platform: Platform,
    betas: Vec<String>,
    overrides: Option<&RequestOverrides>,
) -> Vec<String> {
    let Some(obj) = body.as_object_mut() else {
        return Vec::new();
    };
    obj.shift_remove("model");
    if platform == Platform::Bedrock {
        obj.shift_remove("stream");
    }
    obj.insert(
        "anthropic_version".to_string(),
        Value::String(platform.anthropic_version().to_string()),
    );
    if let Some(metadata) = obj.shift_remove("metadata") {
        let mut kept = Map::new();
        if let Some(user_id) = metadata.get("user_id").filter(|v| v.is_string()) {
            kept.insert("user_id".to_string(), user_id.clone());
        }
        if metadata.is_object() {
            obj.insert("metadata".to_string(), Value::Object(kept));
        }
    }
    fold_output_format(obj);

    let mut wanted: BTreeSet<String> = betas.into_iter().collect();
    match platform {
        Platform::Bedrock => {
            // Bedrock's own place for betas: the caller or the provider
            // key's body fields may have written some there.
            wanted.extend(take_body_betas(obj));
            if uses_tool_search(obj) {
                wanted.insert(TOOL_SEARCH_BETA.to_string());
            }
            filter_bedrock_context_management(obj, &mut wanted);
            retain_bedrock_thinking_display(obj);
        }
        Platform::Vertex => {
            wanted.extend(context_edit_betas(obj).map(str::to_string));
            if tools(obj).any(|t| {
                t.get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|ty| ty.starts_with("web_search"))
            }) {
                wanted.insert(WEB_SEARCH_BETA.to_string());
            }
            if uses_tool_search(obj) {
                wanted.insert(TOOL_SEARCH_BETA.to_string());
            }
            if obj.get("safeguards").is_some_and(|v| !v.is_null()) {
                wanted.insert(DANGEROUS_TOOL_USE_BETA.to_string());
            }
            if obj
                .get("messages")
                .and_then(Value::as_array)
                .is_some_and(|ms| ms.iter().any(|m| m.get("output_config").is_some()))
            {
                wanted.insert(PER_TURN_CONTROL_BETA.to_string());
            }
        }
    }
    let sent: Vec<String> = wanted
        .iter()
        .filter_map(|b| platform_beta(platform, b))
        .map(str::to_string)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let dropped: Vec<&String> = wanted
        .iter()
        .filter(|b| platform_beta(platform, b).is_none())
        .collect();
    if !dropped.is_empty() {
        tracing::debug!(
            platform = platform.display_name(),
            dropped = ?dropped,
            "anthropic-beta values the platform does not take were not sent"
        );
    }
    if platform == Platform::Bedrock && !sent.is_empty() {
        obj.insert(
            "anthropic_beta".to_string(),
            Value::Array(sent.iter().cloned().map(Value::String).collect()),
        );
    }

    let allowed = allowed_fields(platform);
    let named: BTreeSet<&str> = override_fields(overrides).collect();
    obj.retain(|k, _| allowed.contains(&k.as_str()) || named.contains(k.as_str()));

    match platform {
        Platform::Bedrock => {
            crate::wire::retain_cache_control_fields(body, |k| matches!(k, "type" | "ttl"))
        }
        Platform::Vertex => crate::wire::retain_cache_control_fields(body, |k| k != "scope"),
    }
    sent
}

/// The beta each `context_management` edit in the body needs.
fn context_edit_betas(obj: &Map<String, Value>) -> impl Iterator<Item = &'static str> + '_ {
    obj.get("context_management")
        .and_then(|c| c.get("edits"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|edit| match edit.get("type").and_then(Value::as_str) {
            Some("compact_20260112") => COMPACT_BETA,
            _ => CONTEXT_MANAGEMENT_BETA,
        })
}

fn computer_use_betas(obj: &Map<String, Value>) -> impl Iterator<Item = &'static str> + '_ {
    tools(obj).filter_map(|tool| {
        let kind = tool.get("type")?.as_str()?;
        COMPUTER_USE_BETAS
            .iter()
            .find(|(version, _)| *version == kind)
            .map(|(_, beta)| *beta)
    })
}

/// The `anthropic-beta` values a token count of `body` needs to be
/// accepted. The caller's own header is not relayed there: a value the body
/// does not use would turn a count that works into a 400.
pub fn count_tokens_betas(body: &Value) -> Vec<&'static str> {
    let Some(obj) = body.as_object() else {
        return Vec::new();
    };
    context_edit_betas(obj)
        .chain(computer_use_betas(obj))
        .chain(thinking_binding_beta(obj))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// The token-counting body for Bedrock `CountTokens` with the
/// `invokeModel` input: the body `/v1/messages` would send to InvokeModel
/// ([`shape_request`]), carrying the `max_tokens` the `InvokeModel` schema
/// requires — above any thinking budget, which InvokeModel validates and
/// which does not change the count. A plain-string message content goes in
/// as one text block, so a body counts the same in either content form,
/// `thinking` included. `CountTokens` refuses `thinking.block_binding` with
/// or without its beta, and the beta alone, so neither is sent.
pub fn bedrock_count_tokens_invoke_body(
    body: &Value,
    overrides: Option<&RequestOverrides>,
) -> Value {
    let mut out = body.clone();
    remove_thinking_binding(&mut out);
    for message in out
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        if let Some(text) = message
            .get("content")
            .and_then(Value::as_str)
            .map(str::to_string)
        {
            message["content"] = serde_json::json!([{"type": "text", "text": text}]);
        }
    }
    let betas = out
        .as_object()
        .into_iter()
        .flat_map(computer_use_betas)
        .map(str::to_string)
        .collect();
    shape_request(&mut out, Platform::Bedrock, betas, overrides);
    if let Some(Value::Array(betas)) = out.get_mut("anthropic_beta") {
        betas.retain(|beta| beta != THINKING_BINDING_BETA);
        if betas.is_empty() {
            out.as_object_mut()
                .map(|obj| obj.shift_remove("anthropic_beta"));
        }
    }
    let budget = out
        .get("thinking")
        .and_then(|t| t.get("budget_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if let Some(obj) = out.as_object_mut() {
        let max_tokens = obj
            .get("max_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(1024);
        obj.insert(
            "max_tokens".to_string(),
            Value::from(max_tokens.max(budget + 1)),
        );
    }
    out
}

/// Take `thinking.block_binding` off a body bound for a count that refuses
/// it.
pub fn remove_thinking_binding(body: &mut Value) {
    if let Some(thinking) = body.get_mut("thinking").and_then(Value::as_object_mut) {
        thinking.shift_remove("block_binding");
    }
}

/// The body for Vertex AI's count-tokens model: the fields, `metadata` and
/// `cache_control` adjustments `/v1/messages` gets there, with `model` —
/// which this route reads from the body — set to `model`.
pub fn vertex_count_tokens_body(
    body: &Value,
    model: &str,
    overrides: Option<&RequestOverrides>,
) -> Value {
    let mut out = body.clone();
    shape_request(&mut out, Platform::Vertex, Vec::new(), overrides);
    if let Some(obj) = out.as_object_mut() {
        obj.shift_remove("anthropic_version");
        obj.shift_remove("stream");
        obj.insert("model".to_string(), Value::String(model.to_string()));
    }
    out
}

/// Where each media URL in an Anthropic Messages body sits: `image` and
/// `document` blocks with a `url` source in a user turn, and the same
/// inside a `tool_result`.
pub fn media_urls(body: &Value) -> Vec<MediaUrl> {
    let mut out = Vec::new();
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return out;
    };
    for (i, m) in messages.iter().enumerate() {
        let Some(blocks) = m.get("content").and_then(Value::as_array) else {
            continue;
        };
        for (j, block) in blocks.iter().enumerate() {
            let at = format!("messages[{i}].content[{j}]");
            if let Some(url) = url_source(block) {
                out.push(MediaUrl {
                    uri: url.to_string(),
                    mime_type: None,
                    location: at.clone(),
                });
            }
            if block.get("type").and_then(Value::as_str) == Some("tool_result") {
                for (k, inner) in block
                    .get("content")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .enumerate()
                {
                    if let Some(url) = url_source(inner) {
                        out.push(MediaUrl {
                            uri: url.to_string(),
                            mime_type: None,
                            location: format!("{at}.content[{k}]"),
                        });
                    }
                }
            }
        }
    }
    out
}

fn url_source(block: &Value) -> Option<&str> {
    if !matches!(
        block.get("type").and_then(Value::as_str),
        Some("image" | "document")
    ) {
        return None;
    }
    let source = block.get("source")?;
    (source.get("type").and_then(Value::as_str) == Some("url"))
        .then(|| source.get("url").and_then(Value::as_str))
        .flatten()
}

/// Replace every URL source [`media_urls`] found with the downloaded
/// bytes. A URL that was not downloaded — `upstream.media_fetch` is off —
/// is refused, since the platform would refuse it too.
pub fn inline_media(
    body: &mut Value,
    platform: Platform,
    fetched: &FetchedMedia,
) -> Result<(), String> {
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    for (i, m) in messages.iter_mut().enumerate() {
        let Some(blocks) = m.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for (j, block) in blocks.iter_mut().enumerate() {
            let at = format!("messages[{i}].content[{j}]");
            inline_block(block, platform, fetched, &at)?;
            if block.get("type").and_then(Value::as_str) == Some("tool_result") {
                if let Some(inner) = block.get_mut("content").and_then(Value::as_array_mut) {
                    for (k, b) in inner.iter_mut().enumerate() {
                        inline_block(b, platform, fetched, &format!("{at}.content[{k}]"))?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn inline_block(
    block: &mut Value,
    platform: Platform,
    fetched: &FetchedMedia,
    at: &str,
) -> Result<(), String> {
    let Some(url) = url_source(block).map(str::to_string) else {
        return Ok(());
    };
    let Some(download) = fetched.take(&url) else {
        return Err(format!(
            "{at}: {} does not read media from a URL, and the gateway did not download {}; \
             send the content inline as base64",
            platform.display_name(),
            aisix_gateway::content_part::display_uri(&url),
        ));
    };
    let document = block.get("type").and_then(Value::as_str) == Some("document");
    let source = if document && download.mime_type.starts_with("text/") {
        let text = String::from_utf8(download.data.into_bytes())
            .map_err(|_| format!("{at}: the document at the URL is not UTF-8 text"))?;
        serde_json::json!({"type": "text", "media_type": "text/plain", "data": text})
    } else {
        serde_json::json!({
            "type": "base64",
            "media_type": download.mime_type,
            "data": download.data.into_base64(),
        })
    };
    block["source"] = source;
    Ok(())
}

/// One Anthropic SSE `error` frame.
pub fn error_frame(kind: &str, message: &str) -> bytes::Bytes {
    let data = serde_json::json!({
        "type": "error",
        "error": {"type": kind, "message": message},
    });
    bytes::Bytes::from(format!("event: error\ndata: {data}\n\n"))
}

/// One Anthropic SSE frame for an event payload, named by its `type`.
pub fn event_frame(payload: &[u8]) -> bytes::Bytes {
    let kind = serde_json::from_slice::<Value>(payload)
        .ok()
        .and_then(|v| v.get("type").and_then(Value::as_str).map(str::to_string));
    let mut out = Vec::with_capacity(payload.len() + 32);
    if let Some(kind) = kind {
        out.extend_from_slice(b"event: ");
        out.extend_from_slice(kind.as_bytes());
        out.push(b'\n');
    }
    out.extend_from_slice(b"data: ");
    out.extend_from_slice(payload);
    out.extend_from_slice(b"\n\n");
    bytes::Bytes::from(out)
}

fn tools(obj: &Map<String, Value>) -> impl Iterator<Item = &Value> {
    obj.get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

fn uses_tool_search(obj: &Map<String, Value>) -> bool {
    tools(obj).any(|t| {
        matches!(
            t.get("type").and_then(Value::as_str),
            Some("tool_search_tool_regex_20251119" | "tool_search_tool_bm25_20251119")
        )
    })
}

/// The legacy top-level `output_format` moves into `output_config.format`,
/// winning over one already there.
pub fn fold_output_format(obj: &mut Map<String, Value>) {
    let Some(format) = obj.shift_remove("output_format") else {
        return;
    };
    if !format.is_object() {
        return;
    }
    match obj.get_mut("output_config").and_then(Value::as_object_mut) {
        Some(config) => {
            config.insert("format".to_string(), format);
        }
        None => {
            obj.insert(
                "output_config".to_string(),
                serde_json::json!({"format": format}),
            );
        }
    }
}

/// Keep only the `anthropic_beta` values Bedrock takes in a body bound for
/// it, under Bedrock's names, with the one `thinking.block_binding` needs,
/// and drop the field when none is left.
pub fn retain_bedrock_betas(obj: &mut Map<String, Value>) {
    if let Some(beta) = thinking_binding_beta(obj) {
        let mut betas = take_body_betas(obj);
        betas.push(beta.to_string());
        obj.insert("anthropic_beta".to_string(), betas.into());
    }
    let Some(Value::Array(betas)) = obj.get("anthropic_beta") else {
        return;
    };
    let kept: BTreeSet<&str> = betas
        .iter()
        .filter_map(Value::as_str)
        .filter_map(|b| platform_beta(Platform::Bedrock, b))
        .collect();
    if kept.len() != betas.len() {
        tracing::debug!(
            sent = ?betas,
            kept = ?kept,
            "anthropic_beta values Bedrock does not take were not sent"
        );
    }
    if kept.is_empty() {
        obj.shift_remove("anthropic_beta");
    } else {
        let kept = kept
            .into_iter()
            .map(|b| Value::String(b.to_string()))
            .collect();
        obj.insert("anthropic_beta".to_string(), Value::Array(kept));
    }
}

/// Drop a `thinking.display` Bedrock refuses from a body bound for it,
/// leaving the model's default display. Bedrock takes `summarized` and
/// `omitted` and answers any other value (`updates`) with a 400.
pub fn retain_bedrock_thinking_display(obj: &mut Map<String, Value>) {
    let Some(thinking) = obj.get_mut("thinking").and_then(Value::as_object_mut) else {
        return;
    };
    let Some(value) = thinking.get("display") else {
        return;
    };
    if !matches!(value.as_str(), Some("summarized" | "omitted")) {
        tracing::debug!(display = %value, "thinking.display Bedrock refuses was not sent");
        thinking.shift_remove("display");
    }
}

/// Keep the `context_management.edits` Bedrock runs and add the beta each
/// needs; drop the field when none is left.
fn filter_bedrock_context_management(obj: &mut Map<String, Value>, betas: &mut BTreeSet<String>) {
    let Some(cm) = obj.get_mut("context_management") else {
        return;
    };
    let Some(edits) = cm.get_mut("edits").and_then(Value::as_array_mut) else {
        obj.shift_remove("context_management");
        return;
    };
    edits.retain(|e| {
        let beta = e.get("type").and_then(Value::as_str).and_then(|ty| {
            BEDROCK_CONTEXT_EDITS
                .iter()
                .find(|(t, _)| *t == ty)
                .map(|(_, b)| *b)
        });
        if let Some(beta) = beta {
            betas.insert(beta.to_string());
        }
        beta.is_some()
    });
    if edits.is_empty() {
        obj.shift_remove("context_management");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn caller_body() -> Value {
        json!({
            "model": "alias",
            "stream": true,
            "max_tokens": 64,
            "metadata": {"user_id": "u-1", "session": "s"},
            "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h", "scope": "global"}}],
            "messages": [{"role": "user", "content": "hi"}],
            "context_management": {"edits": [
                {"type": "clear_thinking_20251015"},
                {"type": "clear_tool_uses_20250919"}
            ]},
            "output_config": {"effort": "high"},
            "service_tier": "auto",
            "unknown_future_field": 1
        })
    }

    /// Betas the body already holds, from the provider key's body fields or
    /// the caller, join the header's and pass the same filter.
    #[test]
    fn betas_in_a_bedrock_body_are_merged_and_filtered() {
        let shape = |in_body: Value, header: &[&str]| {
            let mut body = json!({"anthropic_beta": in_body, "messages": []});
            let header = header.iter().map(|b| b.to_string()).collect();
            shape_request(&mut body, Platform::Bedrock, header, None);
            body.get("anthropic_beta").cloned()
        };
        assert_eq!(
            shape(
                json!(["context-1m-2025-08-07", "no-such-beta"]),
                &["interleaved-thinking-2025-05-14"]
            ),
            Some(json!([
                "context-1m-2025-08-07",
                "interleaved-thinking-2025-05-14"
            ]))
        );
        assert_eq!(
            shape(json!("context-1m-2025-08-07"), &[]),
            Some(json!(["context-1m-2025-08-07"]))
        );
        assert_eq!(shape(json!(["no-such-beta"]), &[]), None);
    }

    #[test]
    fn bedrock_body_takes_its_fields_version_and_betas() {
        let mut body = caller_body();
        let betas = shape_request(
            &mut body,
            Platform::Bedrock,
            vec![
                "context-1m-2025-08-07".into(),
                "interleaved-thinking-2025-05-14".into(),
            ],
            None,
        );
        assert_eq!(
            betas,
            [
                "context-1m-2025-08-07",
                "context-management-2025-06-27",
                "interleaved-thinking-2025-05-14"
            ]
        );
        assert_eq!(body["anthropic_beta"], json!(betas));
        assert_eq!(body["anthropic_version"], "bedrock-2023-05-31");
        assert_eq!(body["metadata"], json!({"user_id": "u-1"}));
        assert_eq!(
            body["context_management"],
            json!({"edits": [{"type": "clear_tool_uses_20250919"}]})
        );
        assert_eq!(
            body["system"][0]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );
        for gone in ["model", "stream", "service_tier", "unknown_future_field"] {
            assert!(
                body.get(gone).is_none(),
                "{gone} must not reach InvokeModel"
            );
        }
    }

    #[test]
    fn bedrock_thinking_display_keeps_only_the_values_bedrock_takes() {
        for (display, kept) in [
            (json!("summarized"), true),
            (json!("omitted"), true),
            (json!("updates"), false),
            (json!(null), false),
            (json!(1), false),
        ] {
            let mut body = json!({
                "model": "m",
                "max_tokens": 10,
                "thinking": {"type": "enabled", "budget_tokens": 1024, "display": display.clone()},
                "messages": [{"role": "user", "content": "hi"}]
            });
            shape_request(&mut body, Platform::Bedrock, Vec::new(), None);
            assert_eq!(body["thinking"]["budget_tokens"], 1024);
            assert_eq!(
                body["thinking"].get("display") == Some(&display),
                kept,
                "{display}: {body}"
            );
            if !kept {
                assert!(body["thinking"].get("display").is_none(), "{body}");
            }
        }
    }

    #[test]
    fn fields_the_overrides_name_pass_the_allowlist_but_not_the_gateway_owned_ones() {
        let overrides: RequestOverrides = serde_json::from_value(json!({
            "param_renames": {"system": "system_renamed", "top_k": "model"},
            "default_body_fields": {"qa_marker": "x", "stream": true, "metadata": {"tenant": "t"}}
        }))
        .unwrap();
        for platform in [Platform::Bedrock, Platform::Vertex] {
            let mut body = json!({
                "system_renamed": "s",
                "model": "m",
                "qa_marker": "x",
                "stream": true,
                "metadata": {"user_id": "u", "tenant": "t"},
                "service_tier": "auto",
                "messages": []
            });
            shape_request(&mut body, platform, Vec::new(), Some(&overrides));
            assert_eq!(body["system_renamed"], "s", "{platform:?}");
            assert_eq!(body["qa_marker"], "x", "{platform:?}");
            assert!(body.get("model").is_none(), "{platform:?}");
            assert!(body.get("service_tier").is_none(), "{platform:?}");
            assert_eq!(body["metadata"], json!({"user_id": "u"}), "{platform:?}");
            assert_eq!(
                body.get("stream").is_some(),
                platform == Platform::Vertex,
                "{platform:?}"
            );
        }
    }

    #[test]
    fn vertex_body_keeps_stream_and_sends_betas_as_the_header() {
        let mut body = caller_body();
        let betas = shape_request(
            &mut body,
            Platform::Vertex,
            vec![
                "effort-2025-11-24".into(),
                "interleaved-thinking-2025-05-14".into(),
            ],
            None,
        );
        assert_eq!(
            betas,
            [
                "context-management-2025-06-27",
                "interleaved-thinking-2025-05-14"
            ]
        );
        assert!(body.get("anthropic_beta").is_none());
        assert_eq!(body["anthropic_version"], "vertex-2023-10-16");
        assert_eq!(body["stream"], true);
        assert_eq!(
            body["system"][0]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );
        for gone in ["model", "service_tier", "unknown_future_field"] {
            assert!(body.get(gone).is_none(), "{gone} must not reach rawPredict");
        }
    }

    #[test]
    fn media_urls_are_found_in_tool_results_too() {
        let body = json!({"messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": "https://x/a.png"}},
            {"type": "tool_result", "tool_use_id": "t", "content": [
                {"type": "image", "source": {"type": "url", "url": "https://x/b.png"}}
            ]}
        ]}]});
        let found: Vec<(String, String)> = media_urls(&body)
            .into_iter()
            .map(|u| (u.uri, u.location))
            .collect();
        assert_eq!(
            found,
            [
                (
                    "https://x/a.png".to_string(),
                    "messages[0].content[0]".to_string()
                ),
                (
                    "https://x/b.png".to_string(),
                    "messages[0].content[1].content[0]".to_string()
                ),
            ]
        );
    }
}
