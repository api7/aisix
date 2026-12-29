//! Cross-provider translation for `POST /v1/responses` (#825).
//!
//! The Responses API is OpenAI-specific, but clients such as the `codex`
//! CLI point it at non-OpenAI models. For an OpenAI upstream the handler
//! forwards the body verbatim (see [`crate::responses`]); for any other
//! provider this module translates the request into the gateway's
//! canonical [`ChatFormat`], so it can be dispatched through the same
//! provider [`Bridge`](aisix_gateway::Bridge) `/v1/chat/completions` uses,
//! and re-encodes the bridge's response back into the Responses API shape
//! — non-streaming JSON and streaming SSE. This mirrors the cross-provider
//! path of `/v1/messages` (`messages::cross_provider_dispatch`).
//!
//! The Responses fields that map onto chat completions are translated
//! (`instructions`, `input` — including its image / file / audio content
//! parts —, `tools`, `tool_choice`, `parallel_tool_calls`, `temperature`,
//! `top_p`, `max_output_tokens`, `stream`, `reasoning.effort`, and
//! `text.format` as `response_format`). Every other field the Responses API
//! defines ([`RESPONSES_FIELDS`]) is dropped, `store`, `include`,
//! `previous_response_id`, `prompt_cache_key` and `service_tier` among
//! them. A top-level field the Responses API does not define — a provider's
//! own parameter such as `anthropic_beta` or `thinking`, or a vendor field —
//! goes into the chat request as the chat ingress would take it, and the
//! provider bridge handles it by its platform's contract.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use aisix_gateway::chat::TextJoin;
use aisix_gateway::reasoning_envelope::{CarriedFields, EnvelopeKey, TurnState};
use aisix_gateway::tool_calls::{
    client_tool_search_arguments, client_tool_search_function, client_tool_search_item_call_id,
    client_tool_search_output_text, is_client_tool_search, strip_thought_signature,
    CLIENT_TOOL_SEARCH_NAME,
};
use aisix_gateway::{
    ChatChunk, ChatChunkStream, ChatFormat, ChatMessage, ChatResponse, FinishReason, Role,
    UsageStats,
};
use serde_json::{json, Map, Value};
use uuid::Uuid;

use crate::attempt::RecordsStreamRefusal;

/// Every top-level field of the Responses create request, and the Codex
/// CLI's own `client_metadata`. The translation reads some of them
/// (`input`, `instructions`, `tools`, …); the rest have no faithful place in
/// a chat request — server-side state, hosted features, fields whose chat
/// namesake means something else or that an upstream behind the bridge
/// rejects (`prompt_cache_key` on Google's OpenAI-compatible endpoint) —
/// and are dropped.
/// <https://platform.openai.com/docs/api-reference/responses/create>
const RESPONSES_FIELDS: &[&str] = &[
    "access_programs",
    "background",
    "background_options",
    "client_metadata",
    "context_management",
    "conversation",
    "image",
    "include",
    "input",
    "instructions",
    "max_output_tokens",
    "max_tool_calls",
    "metadata",
    "model",
    "moderation",
    "parallel_tool_calls",
    "previous_response_id",
    "prompt",
    "prompt_cache_key",
    "prompt_cache_options",
    "prompt_cache_retention",
    "reasoning",
    "safety_identifier",
    "service_tier",
    "storage_routing",
    "store",
    "stream",
    "stream_options",
    "temperature",
    "text",
    "tool_choice",
    "tools",
    "top_logprobs",
    "top_p",
    "truncation",
    "user",
];

/// Fields outside the Responses API the translation still reads or that
/// name a chat request member: `max_tokens` (taken as the cap) and
/// `messages`.
const CHAT_MEMBER_FIELDS: &[&str] = &["max_tokens", "messages"];

/// Translate a `/v1/responses` request body into the gateway's canonical
/// [`ChatFormat`]. Unlike `responses::responses_input_to_chat` (which is a
/// lossy, text-only projection used solely for input-guardrail scanning),
/// this is the faithful transform actually dispatched upstream: it carries
/// roles, tool calls, tool results, tools, and sampling params.
///
/// `target_provider_key` is the provider key of the attempt this request is
/// for: the reasoning state a replayed turn carries is restored only as far
/// as that target can read it (see
/// [`aisix_gateway::reasoning_envelope::TurnState::restore_onto`]).
pub fn responses_request_to_chat(
    model: &str,
    body: &Value,
    target_provider_key: &str,
    envelope_key: Option<&EnvelopeKey>,
) -> ChatFormat {
    let mut messages: Vec<ChatMessage> = Vec::new();

    // Top-level `instructions` is the Responses-API system prompt.
    if let Some(instructions) = body.get("instructions").and_then(|v| v.as_str()) {
        if !instructions.is_empty() {
            messages.push(ChatMessage::system(instructions.to_string()));
        }
    }

    match body.get("input") {
        Some(Value::String(text)) => {
            if !text.is_empty() {
                messages.push(ChatMessage::user(text.clone()));
            }
        }
        Some(Value::Array(items)) => {
            append_input_items(&mut messages, items, target_provider_key, envelope_key);
            messages = attach_replayed_reasoning(messages);
        }
        _ => {}
    }
    let tool_output_turns = unpaired_outputs_as_user_turns(&mut messages);

    let mut chat = ChatFormat::new(model, messages);
    chat.tool_output_turns = tool_output_turns;
    chat.translated_from_other_api = true;
    if let Some(body) = body.as_object() {
        chat.extra.extend(
            body.iter()
                .filter(|(key, value)| {
                    !value.is_null()
                        && !RESPONSES_FIELDS.contains(&key.as_str())
                        && !CHAT_MEMBER_FIELDS.contains(&key.as_str())
                })
                .map(|(key, value)| (key.clone(), value.clone())),
        );
    }
    chat.temperature = body.get("temperature").and_then(|v| v.as_f64());
    chat.top_p = body.get("top_p").and_then(|v| v.as_f64());
    // Responses calls the cap `max_output_tokens`; tolerate `max_tokens`
    // too for clients that send the chat-style name. A value that doesn't
    // fit u32 is dropped (left unset) rather than silently wrapped to a
    // small/zero cap.
    chat.max_tokens = body
        .get("max_output_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok());
    chat.stream = body.get("stream").and_then(|v| v.as_bool());
    chat.responses_store = body.get("store").and_then(Value::as_bool);
    chat.responses_reasoning_summary = body
        .pointer("/reasoning/summary")
        .filter(|v| !v.is_null())
        .cloned();

    // Tools/tool_choice ride `extra` in OpenAI chat shape; every provider
    // bridge translates that shape to its own (Anthropic, Gemini, …), so
    // emitting it here is all that's needed. `tool_choice` only travels
    // with a surviving `tools` list: a chat-completions upstream rejects
    // it on its own ("'tool_choice' is only allowed when 'tools' are
    // specified"), and the Responses API accepts requests that carry an
    // empty or hosted-tools-only list alongside one — a shape the Codex
    // CLI sends on every context compaction (AISIX-Cloud#1614).
    match responses_tools_to_chat(&declared_tools(body)) {
        Some(tools) => {
            chat.extra.insert("tools".to_string(), tools);
            if let Some(tc) = body
                .get("tool_choice")
                .and_then(responses_tool_choice_to_chat)
            {
                chat.extra.insert("tool_choice".to_string(), tc);
                // Not every chat upstream takes a subset choice, and offering
                // only the subset says the same to all of them.
                if let Some((tools, mode)) =
                    aisix_gateway::tool_calls::allowed_tools_only(&chat.extra)
                {
                    chat.extra.insert("tools".to_string(), tools);
                    chat.extra.insert("tool_choice".to_string(), mode);
                } else if let Some(mode) = chat.extra["tool_choice"]
                    .pointer("/allowed_tools/mode")
                    .cloned()
                {
                    chat.extra.insert("tool_choice".to_string(), mode);
                }
            }
            // `parallel_tool_calls` is the same boolean in both APIs, and
            // travels under the same condition as `tool_choice`.
            if let Some(p) = body.get("parallel_tool_calls").and_then(Value::as_bool) {
                chat.extra
                    .insert("parallel_tool_calls".to_string(), Value::Bool(p));
            }
        }
        // A caller that asked for a tool call and lost it to this filter
        // gets prose back instead of an upstream 400; say so, or the
        // downgrade is invisible from the logs.
        None if body.get("tool_choice").is_some() || body.get("parallel_tool_calls").is_some() => {
            tracing::debug!(
                "dropping tool_choice/parallel_tool_calls on the chat bridge: no tool survived translation"
            )
        }
        None => {}
    }
    if let Some(effort) = body.pointer("/reasoning/effort").and_then(Value::as_str) {
        chat.extra
            .insert("reasoning_effort".to_string(), effort.into());
    }
    // Structured outputs: Responses spells them `text.format`, chat spells
    // them `response_format`. Dropping the field made a caller that asked for
    // a schema get prose back.
    if let Some(rf) = body
        .get("text")
        .and_then(responses_text_format_to_response_format)
    {
        chat.extra.insert("response_format".to_string(), rf);
    }
    chat
}

/// Append the Responses-API `input` array as chat messages.
///
/// A tool output that answers no call of the assistant turn before it
/// becomes a [`Role::Tool`] message without a `tool_call_id`, for
/// [`unpaired_outputs_as_user_turns`] to turn into a user message. The
/// Responses API takes such an item (`call_id` is optional: Codex sends one
/// for context that enters the thread without a model call), but a chat
/// upstream rejects a tool message that answers nothing. While results of
/// that turn are still to come, it waits and follows the last of them, so
/// the group stays whole. Back-to-back assistant messages are one turn.
fn append_input_items(
    messages: &mut Vec<ChatMessage>,
    items: &[Value],
    target_provider_key: &str,
    envelope_key: Option<&EnvelopeKey>,
) {
    // For each call item, where the last output answering it sits. A call may
    // have several, and a later call may reuse its id.
    let mut answered_at: Vec<Option<usize>> = vec![None; items.len()];
    let mut last_output: HashMap<&str, usize> = HashMap::new();
    for (i, item) in items.iter().enumerate().rev() {
        if let Some(id) = tool_output_call_id(item) {
            last_output.entry(id).or_insert(i);
        } else if let Some(id) = tool_call_item_id(item) {
            answered_at[i] = last_output.remove(id);
        }
    }

    // The latest assistant turn: its calls, and where its results end.
    let mut turn_calls: HashSet<&str> = HashSet::new();
    let mut last_result: Option<usize> = None;
    let mut next_result: Option<usize> = None;
    let mut waiting: Vec<ChatMessage> = Vec::new();
    for (i, item) in items.iter().enumerate() {
        if let Some(mut message) = tool_output_message(item) {
            if tool_output_call_id(item).is_some_and(|id| turn_calls.contains(id)) {
                messages.push(message);
            // Like an empty user message, an empty one says nothing.
            } else if message.content_blocks.is_some() || !message.content_str().is_empty() {
                message.tool_call_id = None;
                if last_result > Some(i) {
                    waiting.push(message);
                } else {
                    messages.push(message);
                }
            }
            if last_result <= Some(i) {
                messages.append(&mut waiting);
            }
            continue;
        }

        let len = messages.len();
        let continues_turn = messages.last().is_some_and(|m| m.role == Role::Assistant);
        append_input_item(messages, item, target_provider_key, envelope_key);
        let call_id = tool_call_item_id(item);
        if messages.len() > len {
            let added = &messages[len];
            // Reasoning between two results is no turn of its own: the
            // bridges without a slot for it group the results past it.
            if !continues_turn
                && last_result > Some(i)
                && next_result <= Some(i)
                && is_replayed_reasoning(added)
            {
                next_result = next_result_of_turn(items, i + 1, &turn_calls);
            }
            let within_turn = added.role == Role::Assistant
                && (continues_turn || (next_result > Some(i) && is_replayed_reasoning(added)));
            let is_instruction = added.role.is_instruction();
            if added.role == Role::Assistant && !within_turn {
                turn_calls.clear();
                last_result = None;
            }
            if !within_turn && !is_instruction {
                messages.splice(len..len, waiting.drain(..));
            }
        }
        if let Some(id) = call_id {
            turn_calls.insert(id);
            last_result = last_result.max(answered_at[i]);
        }
    }
    messages.append(&mut waiting);
}

/// Where the next output answering one of `calls` sits, unless another
/// assistant turn starts before it.
fn next_result_of_turn(items: &[Value], from: usize, calls: &HashSet<&str>) -> Option<usize> {
    for (i, item) in items.iter().enumerate().skip(from) {
        if tool_output_call_id(item).is_some_and(|id| calls.contains(id)) {
            return Some(i);
        }
        // An assistant message without content sends nothing.
        let speaks = item.get("role").and_then(Value::as_str) == Some("assistant")
            && item.get("content").is_some_and(|content| {
                !responses_content_to_chat(content, TextJoin::Continuous, false).is_empty()
            });
        if speaks || tool_call_item_id(item).is_some() {
            return None;
        }
    }
    None
}

/// Make each tool output without a call a user message with the output as
/// its content, and return where they are.
fn unpaired_outputs_as_user_turns(messages: &mut [ChatMessage]) -> Vec<usize> {
    let mut turns = Vec::new();
    for (i, message) in messages.iter_mut().enumerate() {
        if message.role == Role::Tool && message.tool_call_id.is_none() {
            message.role = Role::User;
            turns.push(i);
        }
    }
    turns
}

/// The id a replayed tool call goes upstream under, when `item` is one,
/// without the thought signature it may carry.
fn tool_call_item_id(item: &Value) -> Option<&str> {
    match item.get("type").and_then(Value::as_str)? {
        "function_call" | "custom_tool_call" => item
            .get("call_id")
            .or_else(|| item.get("id"))
            .and_then(Value::as_str),
        kind => client_tool_search_item_call_id(item, kind).filter(|_| kind == "tool_search_call"),
    }
    .filter(|id| !id.is_empty())
    .map(strip_thought_signature)
}

/// The call a tool output names, when `item` is one and names any.
fn tool_output_call_id(item: &Value) -> Option<&str> {
    match item.get("type").and_then(Value::as_str)? {
        "function_call_output" | "custom_tool_call_output" => {
            item.get("call_id").and_then(Value::as_str)
        }
        kind => {
            client_tool_search_item_call_id(item, kind).filter(|_| kind == "tool_search_output")
        }
    }
    .filter(|id| !id.is_empty())
    .map(strip_thought_signature)
}

/// The `tool` message of a tool result fed back by the caller, `None` for
/// any other item. A custom tool's result item is a function's under a
/// different type name, and its `output` takes the same string-or-parts
/// union.
fn tool_output_message(item: &Value) -> Option<ChatMessage> {
    let (call_id, output) = match item.get("type").and_then(Value::as_str)? {
        "function_call_output" | "custom_tool_call_output" => (
            item.get("call_id")
                .and_then(Value::as_str)
                .unwrap_or_default(),
            item.get("output")
                .map(function_call_output_to_chat)
                .unwrap_or_else(|| ChatContent {
                    text: String::new(),
                    blocks: None,
                }),
        ),
        "tool_search_output" => (
            client_tool_search_item_call_id(item, "tool_search_output")?,
            ChatContent {
                text: client_tool_search_output_text(item),
                blocks: None,
            },
        ),
        _ => return None,
    };
    let mut message = output.into_message(Role::Tool);
    message.tool_call_id = Some(call_id.to_string());
    Some(message)
}

/// Append one Responses-API `input` array element as chat message(s). A
/// tool output is [`append_input_items`]'s.
fn append_input_item(
    messages: &mut Vec<ChatMessage>,
    item: &Value,
    target_provider_key: &str,
    envelope_key: Option<&EnvelopeKey>,
) {
    // A bare-string element is user text.
    if let Some(text) = item.as_str() {
        if !text.is_empty() {
            messages.push(ChatMessage::user(text.to_string()));
        }
        return;
    }

    match item.get("type").and_then(|t| t.as_str()) {
        // A prior assistant tool call replayed for the agent loop.
        Some("function_call") => {
            let call_id = item
                .get("call_id")
                .or_else(|| item.get("id"))
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let name = qualified_tool_name(item, name);
            let arguments = item.get("arguments").and_then(|v| v.as_str()).unwrap_or("");
            push_tool_call(
                messages,
                json!({
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }),
            );
        }
        // Tool declarations, merged into the request's `tools` by
        // [`declared_tools`]: not a turn of the conversation.
        Some("additional_tools") => {}
        // A search the client ran for the model, replayed as the call to the
        // `tool_search` function the model was offered and its result. The
        // tools the search loaded join the request's tools
        // ([`declared_tools`]); the result tells the model which.
        Some("tool_search_call") => {
            if let Some(call_id) = client_tool_search_item_call_id(item, "tool_search_call") {
                push_tool_call(
                    messages,
                    json!({
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": CLIENT_TOOL_SEARCH_NAME,
                            "arguments": client_tool_search_arguments(item),
                        },
                    }),
                );
            }
        }
        // One the server ran: not replayed, as its call is not.
        Some("tool_search_output") => {}
        // A prior custom-tool call replayed for the agent loop. The request
        // side gave the model a function tool taking one string
        // (`custom_tool_parameters`), so the replayed call has to go back in
        // that same shape or the history stops matching the tools the model
        // was given.
        Some("custom_tool_call") => {
            let call_id = item
                .get("call_id")
                .or_else(|| item.get("id"))
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let name = qualified_tool_name(item, name);
            let input = item.get("input").and_then(|v| v.as_str()).unwrap_or("");
            push_tool_call(
                messages,
                json!({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": wrap_custom_tool_input(input),
                    },
                }),
            );
        }
        // The model's own earlier chain-of-thought. It becomes an assistant
        // message carrying nothing but `reasoning_content` and the reasoning
        // state the gateway packed into `encrypted_content` on an earlier
        // converted turn, as far as this target can read it;
        // [`attach_replayed_reasoning`] then folds it onto the assistant turn
        // it belongs to. Any other `encrypted_content` is another provider's
        // ciphertext and replays nothing.
        Some("reasoning") => {
            let mut message = ChatMessage {
                reasoning_blocks: Vec::new(),
                role: Role::Assistant,
                content: None,
                content_blocks: None,
                name: None,
                tool_call_id: None,
                extra: Map::new(),
            };
            if let Some(text) = replayed_reasoning_text(item) {
                message
                    .extra
                    .insert(REASONING_CONTENT.to_string(), Value::String(text));
            }
            if let Some(state) = item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .zip(envelope_key)
                .and_then(|(value, key)| TurnState::open(value, key))
            {
                state.restore_onto(&mut message, target_provider_key);
            }
            if is_replayed_reasoning(&message) {
                messages.push(message);
            }
        }
        // A `message` item (or an untyped `{role, content}` element).
        _ => {
            let role = match item.get("role").and_then(Value::as_str) {
                Some("assistant") => Role::Assistant,
                Some("system") => Role::System,
                Some("developer") => Role::Developer,
                _ => Role::User,
            };
            let content = item
                .get("content")
                .map(|content| {
                    responses_content_to_chat(content, TextJoin::of(role), role.is_instruction())
                })
                .unwrap_or_else(|| ChatContent {
                    text: String::new(),
                    blocks: None,
                });
            // A turn made only of images / files / audio still has to reach
            // the upstream: it carries an array `content`, not the empty
            // string that used to erase it here.
            if content.is_empty() {
                return;
            }
            messages.push(content.into_message(role));
        }
    }
}

/// The chat name a replayed call or a `tool_choice` names a tool by: one
/// naming a namespace sub-tool carries its `namespace`, and the model was
/// offered that sub-tool under the flattened name (see
/// [`namespace_chat_tool_name`]).
fn qualified_tool_name(item: &Value, name: &str) -> String {
    match item
        .get("namespace")
        .and_then(Value::as_str)
        .filter(|ns| !ns.is_empty())
    {
        Some(namespace) => namespace_chat_tool_name(namespace, name),
        None => name.to_string(),
    }
}

/// The request's tool declarations, top-level and `additional_tools` alike.
fn declared_tools(body: &Value) -> Vec<std::borrow::Cow<'_, Value>> {
    aisix_gateway::tool_calls::responses_declared_tools(body.get("tools"), body.get("input"))
}

/// Append an OpenAI-shape tool call, folding it into the immediately
/// preceding assistant message: parallel `function_call` items land in one
/// `tool_calls` array, and the calls a model made right after its text go
/// back on that same turn (content + `tool_calls`) — the shape the model
/// produced them in, which the Responses history splits into a `message`
/// item followed by `function_call` items. A replayed reasoning item's own
/// assistant message takes the calls that follow it the same way.
fn push_tool_call(messages: &mut Vec<ChatMessage>, tc: Value) {
    if let Some(last) = messages.last_mut() {
        if matches!(last.role, Role::Assistant) {
            match last.extra.get_mut("tool_calls") {
                Some(Value::Array(arr)) => arr.push(tc),
                _ => {
                    last.extra
                        .insert("tool_calls".to_string(), Value::Array(vec![tc]));
                }
            }
            return;
        }
    }
    let mut extra = Map::new();
    extra.insert("tool_calls".to_string(), Value::Array(vec![tc]));
    messages.push(ChatMessage {
        reasoning_blocks: Vec::new(),
        role: Role::Assistant,
        content: None,
        content_blocks: None,
        name: None,
        tool_call_id: None,
        extra,
    });
}

/// The chat message field a replayed reasoning item travels in — the one
/// the OpenAI-compatible reasoning models (DeepSeek, GLM, Qwen, Kimi, …)
/// read their own earlier chain-of-thought from on an assistant turn.
const REASONING_CONTENT: &str = "reasoning_content";

/// The plaintext of a replayed `reasoning` input item: its `content` parts
/// when they carry any text, otherwise its `summary` parts; each part
/// trimmed and the non-blank ones joined by newlines. `encrypted_content`
/// is never read — it is another provider's ciphertext and means nothing to
/// the upstream this request is going to.
fn replayed_reasoning_text(item: &Value) -> Option<String> {
    let parts_text = |parts: &Value, skip_opaque: bool| -> Option<String> {
        let parts = parts.as_array()?;
        let texts: Vec<&str> = parts
            .iter()
            .filter(|p| {
                !skip_opaque
                    || !matches!(
                        p.get("type").and_then(Value::as_str),
                        Some("encrypted_content" | "redacted_thinking")
                    )
            })
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .collect();
        (!texts.is_empty()).then(|| texts.join("\n"))
    };
    // Parts arrays only, the shape the API defines: they are also the only
    // shape the input mask rewrites, so a bare-string `content` would reach
    // the upstream past a Mask rule that reported a hit on it.
    item.get("content")
        .and_then(|c| parts_text(c, true))
        .or_else(|| item.get("summary").and_then(|s| parts_text(s, false)))
}

/// Fold each reasoning-only assistant message onto the assistant message
/// that follows it, so the chain-of-thought rides the turn that carries the
/// answer or the tool calls it led to — the placement the OpenAI-compatible
/// reasoning models expect, some of which reject a multi-turn request whose
/// assistant turns lost their reasoning. Consecutive reasoning items join,
/// in order, ahead of any reasoning the target already carries.
///
/// Reasoning that no assistant message follows (the next turn is the user's,
/// a tool result, or the end of the input) stays a message of its own so it
/// is still passed back rather than dropped.
fn attach_replayed_reasoning(messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
    fn flush_standalone(pending: &mut Vec<ChatMessage>, out: &mut Vec<ChatMessage>) {
        for mut m in pending.drain(..) {
            // `""`, not `null`: a turn with no tool call and no text still
            // states an (empty) answer.
            m.content = Some(String::new());
            out.push(m);
        }
    }

    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    let mut pending: Vec<ChatMessage> = Vec::new();
    for mut m in messages {
        if is_replayed_reasoning(&m) {
            pending.push(m);
            continue;
        }
        if !pending.is_empty() {
            if matches!(m.role, Role::Assistant) {
                let mut texts: Vec<String> = Vec::new();
                let mut blocks = Vec::new();
                // One turn's carried fields, which a stream may have sealed
                // in parts across its reasoning items, fold back into one.
                let mut carried = Map::new();
                for mut r in pending.drain(..) {
                    if let Some(Value::String(text)) = r.extra.shift_remove(REASONING_CONTENT) {
                        texts.push(text);
                    }
                    blocks.append(&mut r.reasoning_blocks);
                    for (key, value) in r.extra {
                        CarriedFields::merge_streamed(&mut carried, &key, &value);
                    }
                }
                for (key, value) in carried {
                    m.extra.entry(key).or_insert(value);
                }
                texts.extend(
                    m.extra
                        .get(REASONING_CONTENT)
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                );
                if !texts.is_empty() {
                    m.extra.insert(
                        REASONING_CONTENT.to_string(),
                        Value::String(texts.join("\n")),
                    );
                }
                blocks.append(&mut m.reasoning_blocks);
                m.reasoning_blocks = blocks;
            } else {
                flush_standalone(&mut pending, &mut out);
            }
        }
        out.push(m);
    }
    flush_standalone(&mut pending, &mut out);
    out
}

/// An assistant message built from a replayed `reasoning` item: no text,
/// no content blocks and no tool call, only readable reasoning, reasoning
/// state or carried message fields.
fn is_replayed_reasoning(m: &ChatMessage) -> bool {
    matches!(m.role, Role::Assistant)
        && m.text().is_none_or(|t| t.is_empty())
        && m.content_blocks.is_none()
        && !m.extra.contains_key("tool_calls")
        && (!m.extra.is_empty() || !m.reasoning_blocks.is_empty())
}

/// A Responses-API content slot rendered for a chat message: the
/// joined text of its text parts ([`TextJoin`]), plus the OpenAI chat content-block
/// array when the slot carried anything a chat message can only express as
/// blocks (an image, a file, audio).
///
/// `blocks` stays `None` for a text-only slot so the common case keeps the
/// bare-string wire shape it has always had; when it is `Some`, the
/// OpenAI-compatible bridge forwards the array verbatim and the bridges that
/// build their own request shape (Anthropic / Gemini / Bedrock) translate
/// it through `aisix_gateway::content_part`.
struct ChatContent {
    text: String,
    blocks: Option<Vec<Value>>,
}

impl ChatContent {
    fn into_message(self, role: Role) -> ChatMessage {
        let mut message = ChatMessage {
            reasoning_blocks: Vec::new(),
            role,
            content: Some(self.text),
            content_blocks: self.blocks,
            name: None,
            tool_call_id: None,
            extra: Map::new(),
        };
        // The text is the text blocks' own; hold it once.
        message.drop_derived_content();
        message
    }

    fn is_empty(&self) -> bool {
        self.text.is_empty() && self.blocks.is_none()
    }
}

/// Translate a Responses-API content slot (a bare string, or an array of
/// typed input parts) into chat-completions content.
///
/// Part mapping, the OpenAI chat shape for each:
///   * `input_text` / `output_text` / `text` / `refusal` →
///     `{type:"text", text}`
///   * `input_image` → `{type:"image_url", image_url:{url, detail?}}`, the
///     `image_url` passed through as given (an https URL or a `data:` URL)
///   * `input_file` → `{type:"file", file:{file_data?, filename?, file_id?}}`,
///     a `file_url` in `file_id`
///   * `input_audio` → `{type:"input_audio", input_audio:{data, format}}`
///
/// Parts that carry none of the above are skipped.
fn responses_content_to_chat(v: &Value, join: TextJoin, preserve_text_parts: bool) -> ChatContent {
    match v {
        Value::String(s) => ChatContent {
            text: s.clone(),
            blocks: None,
        },
        Value::Array(parts) => {
            let mut text = String::new();
            let mut blocks: Vec<Value> = Vec::new();
            let mut has_non_text = false;
            for part in parts {
                // A bare string element is text, as it is at the top level.
                if let Some(s) = part.as_str() {
                    join.push(&mut text, s);
                    blocks.push(json!({"type": "text", "text": s}));
                    continue;
                }
                match part.get("type").and_then(Value::as_str) {
                    Some("input_image") => {
                        if let Some(block) = input_image_block(part) {
                            blocks.push(block);
                            has_non_text = true;
                        }
                    }
                    Some("input_file") => {
                        if let Some(block) = input_file_block(part) {
                            blocks.push(block);
                            has_non_text = true;
                        }
                    }
                    Some("input_audio") => {
                        if let Some(block) = input_audio_block(part) {
                            blocks.push(block);
                            has_non_text = true;
                        }
                    }
                    // `input_text` / `output_text` / `text`, and any other
                    // part that carries a `text` member; an earlier
                    // answer's refusal is what the assistant said.
                    kind => {
                        let member = if kind == Some("refusal") {
                            "refusal"
                        } else {
                            "text"
                        };
                        if let Some(t) = part.get(member).and_then(Value::as_str) {
                            join.push(&mut text, t);
                            blocks.push(json!({"type": "text", "text": t}));
                        }
                    }
                }
            }
            ChatContent {
                text,
                blocks: (has_non_text || (preserve_text_parts && blocks.len() > 1))
                    .then_some(blocks),
            }
        }
        _ => ChatContent {
            text: String::new(),
            blocks: None,
        },
    }
}

/// `input_image` → the chat `image_url` part. `detail` rides along only
/// when the caller set it, so an upstream applies its own default.
///
/// An `input_image` that carries only a `file_id` (an image uploaded to
/// OpenAI's Files API) has no chat-completions equivalent — the chat part
/// addresses an image by URL or `data:` URL and nothing else — so it maps
/// to no block at all rather than to an `image_url` with an empty `url`,
/// which every chat upstream rejects.
fn input_image_block(part: &Value) -> Option<Value> {
    let url = part
        .get("image_url")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?;
    let mut image_url = Map::new();
    image_url.insert("url".to_string(), json!(url));
    if let Some(detail) = part.get("detail").and_then(Value::as_str) {
        image_url.insert("detail".to_string(), json!(detail));
    }
    Some(json!({"type": "image_url", "image_url": Value::Object(image_url)}))
}

/// `input_file` → the chat `file` part, carrying whichever of
/// `file_data` / `filename` / `file_id` the caller sent. A `file_url` goes
/// into `file_id`, the chat part's slot for a file named by reference, which
/// each provider bridge reads as a URL when it is one.
fn input_file_block(part: &Value) -> Option<Value> {
    let mut file = Map::new();
    for key in ["file_data", "filename", "file_id"] {
        if let Some(v) = part.get(key).filter(|v| !v.is_null()) {
            file.insert(key.to_string(), v.clone());
        }
    }
    if let Some(url) = part.get("file_url").filter(|v| !v.is_null()) {
        file.entry("file_id").or_insert_with(|| url.clone());
    }
    (!file.is_empty()).then(|| json!({"type": "file", "file": Value::Object(file)}))
}

/// `input_audio` → the chat `input_audio` part (`data` + `format`).
fn input_audio_block(part: &Value) -> Option<Value> {
    // The Responses API reads inline audio as a `data:` URL in `audio_url`.
    if let Some((media, data)) = part
        .get("audio_url")
        .and_then(Value::as_str)
        .and_then(|url| url.strip_prefix("data:audio/"))
        .and_then(|rest| rest.split_once(";base64,"))
    {
        let format = match media {
            "mpeg" | "mp3" => "mp3",
            "x-wav" | "wave" => "wav",
            other => other,
        };
        return Some(
            json!({"type": "input_audio", "input_audio": {"data": data, "format": format}}),
        );
    }
    // The SDK's typed part nests the pair under `input_audio`; tolerate
    // the flattened spelling some clients send.
    let src = part.get("input_audio").unwrap_or(part);
    let mut audio = Map::new();
    for key in ["data", "format"] {
        if let Some(v) = src.get(key).filter(|v| !v.is_null()) {
            audio.insert(key.to_string(), v.clone());
        }
    }
    (!audio.is_empty()).then(|| json!({"type": "input_audio", "input_audio": Value::Object(audio)}))
}

/// A `function_call_output.output` rendered as chat `tool` content.
///
/// Text stays a plain string. An image, file or audio part the tool
/// returned rides `blocks` in its chat part form, beside the text parts,
/// and each provider bridge places it where its protocol carries a tool
/// result's media.
fn function_call_output_to_chat(output: &Value) -> ChatContent {
    // A tool that returned JSON reaches the upstream as that JSON
    // serialised — a chat `tool` message carries a string, and rendering
    // the value as an empty one erased the result. An array is ambiguous:
    // it is the Responses content-part shape when its elements are parts,
    // and a plain JSON array (a list of records, say) otherwise, which
    // would parse as parts and come out empty. An array that is both
    // keeps its parts and serialises the rest in place, so no element the
    // tool returned is silently dropped. `null` and an absent output stay
    // the empty string.
    let items = match output {
        Value::Object(_) | Value::Number(_) | Value::Bool(_) => {
            return ChatContent {
                text: serde_json::to_string(output).unwrap_or_default(),
                blocks: None,
            }
        }
        // An array holding no content part at all is one JSON value —
        // a list of records, say — and is serialised whole.
        Value::Array(items) if !items.is_empty() && !items.iter().any(is_content_part) => {
            return ChatContent {
                text: serde_json::to_string(output).unwrap_or_default(),
                blocks: None,
            }
        }
        Value::Array(items) => items,
        _ => return responses_content_to_chat(output, TextJoin::Lines, false),
    };
    // A mixed array is rendered element by element: every element the
    // model would otherwise never see arrives as its own JSON, in the
    // position the tool put it in.
    let mut text = String::new();
    let mut blocks: Vec<Value> = Vec::new();
    let mut has_media = false;
    fn push_text(text: &mut String, blocks: &mut Vec<Value>, t: &str) {
        TextJoin::Lines.push(text, t);
        blocks.push(json!({"type": "text", "text": t}));
    }
    for item in items {
        if !is_content_part(item) {
            let json = serde_json::to_string(item).unwrap_or_default();
            push_text(&mut text, &mut blocks, &json);
            continue;
        }
        if let Some(s) = item.as_str() {
            push_text(&mut text, &mut blocks, s);
            continue;
        }
        let media = match item.get("type").and_then(Value::as_str) {
            Some("input_image") => Some(input_image_block(item)),
            Some("input_file") => Some(input_file_block(item)),
            Some("input_audio") => Some(input_audio_block(item)),
            _ => None,
        };
        match media {
            Some(block) => {
                // A part with no chat form (an `input_image` carrying only
                // a `file_id`) is left out, as it is from a user turn.
                if let Some(block) = block {
                    blocks.push(block);
                    has_media = true;
                }
            }
            None => {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    push_text(&mut text, &mut blocks, t);
                }
            }
        }
    }
    ChatContent {
        text,
        blocks: has_media.then_some(blocks),
    }
}

/// Whether one array element is a Responses content part rather than a
/// member of a plain JSON array: a bare string, a typed part this bridge
/// maps, or anything carrying a `text` member.
pub(crate) fn is_content_part(item: &Value) -> bool {
    if item.is_string() {
        return true;
    }
    if item.get("text").is_some_and(Value::is_string) {
        return true;
    }
    matches!(
        item.get("type").and_then(Value::as_str),
        Some("input_text" | "output_text" | "text" | "input_image" | "input_file" | "input_audio")
    )
}

/// Translate the Responses `text.format` object into the chat
/// `response_format` object:
///   * `{type:"json_schema", name, schema, strict, description}` →
///     `{type:"json_schema", json_schema:{name, schema, strict, description}}`
///     (members the caller omitted stay omitted)
///   * `{type:"json_object"}` → `{type:"json_object"}`
///   * `{type:"text"}`, anything else → `None`, so the field stays off the wire
///
/// `text.verbosity` has no chat-completions counterpart on this path and
/// keeps being dropped.
fn responses_text_format_to_response_format(text: &Value) -> Option<Value> {
    let format = text.get("format")?;
    match format.get("type").and_then(Value::as_str)? {
        "json_schema" => {
            let mut schema = Map::new();
            for key in ["name", "schema", "strict", "description"] {
                if let Some(v) = format.get(key).filter(|v| !v.is_null()) {
                    schema.insert(key.to_string(), v.clone());
                }
            }
            Some(json!({"type": "json_schema", "json_schema": Value::Object(schema)}))
        }
        "json_object" => Some(json!({"type": "json_object"})),
        _ => None,
    }
}

/// Translate Responses-API `tools` into OpenAI chat tools.
///
///   * `{type:"function", name, description, parameters}` →
///     `{type:"function", function:{name, description, parameters}}`
///   * `{type:"custom", name, description, format}` → a function tool with
///     the single-string schema in [`custom_tool_parameters`]; a freeform
///     tool has no chat counterpart, and a function tool taking one string
///     is the shape that keeps the model able to call it. A grammar under
///     `format.definition` rides along in the description, the only place a
///     chat upstream will read it.
///   * `{type:"namespace", name, description, tools:[…]}` → one function
///     tool per `function` or `custom` sub-tool, each translated as above,
///     named `<namespace>__<tool>` (see [`namespace_chat_tool_name`]) and
///     described by the namespace's description followed by the sub-tool's
///     own. A sub-tool whose flattened name is already a top-level
///     function or custom tool's is left out, so the model is never offered
///     two tools under one name.
///   * hosted tools (`web_search*`, `file_search`, `code_interpreter`,
///     `mcp`, `computer_use*`, `image_generation`, …) have no chat
///     equivalent and are dropped.
///
/// Returns `None` when nothing translates so the field stays absent from
/// the wire.
fn responses_tools_to_chat(tools: &[std::borrow::Cow<'_, Value>]) -> Option<Value> {
    let top_level_names = top_level_tool_names(tools);
    let out: Vec<Value> = tools
        .iter()
        .flat_map(|t| -> Vec<Value> {
            match t.get("type").and_then(|v| v.as_str()) {
                Some("function") => function_chat_tool(t, None).into_iter().collect(),
                Some("namespace") => namespace_members(t)
                    .filter(|(chat_name, _, _)| !top_level_names.contains(chat_name.as_str()))
                    .filter_map(|(chat_name, member, description)| {
                        let rename = Some((chat_name, description));
                        if is_custom(member) {
                            custom_chat_tool(member, rename)
                        } else {
                            function_chat_tool(member, rename)
                        }
                    })
                    .collect(),
                Some("custom") => custom_chat_tool(t, None).into_iter().collect(),
                Some("tool_search") if is_client_tool_search(t) => {
                    function_chat_tool(&client_tool_search_function(t), None)
                        .into_iter()
                        .collect()
                }
                _ => Vec::new(),
            }
        })
        .collect();
    (!out.is_empty()).then_some(Value::Array(out))
}

/// A Responses `function` tool as a chat function tool. `rename` carries
/// the flattened name and combined description of a namespace sub-tool.
fn function_chat_tool(t: &Value, rename: Option<(String, Option<String>)>) -> Option<Value> {
    let name = t.get("name").and_then(|v| v.as_str())?;
    let mut func = Map::new();
    match rename {
        Some((chat_name, description)) => {
            func.insert("name".to_string(), json!(chat_name));
            if let Some(d) = description {
                func.insert("description".to_string(), json!(d));
            }
        }
        None => {
            func.insert("name".to_string(), json!(name));
            if let Some(d) = t.get("description") {
                func.insert("description".to_string(), d.clone());
            }
        }
    }
    // The Responses API takes null for a function without parameters; Chat
    // Completions leaves them out.
    if let Some(p) = t.get("parameters").filter(|p| !p.is_null()) {
        func.insert("parameters".to_string(), p.clone());
    }
    if let Some(strict) = t.get("strict").filter(|v| !v.is_null()) {
        func.insert("strict".to_string(), strict.clone());
    }
    Some(json!({"type": "function", "function": Value::Object(func)}))
}

/// The chat function name a namespace sub-tool travels under: chat tools
/// are one flat list, so the namespace is folded into the name. Both
/// directions of the translation derive it here — the request side names
/// the tool and re-names replayed calls with it, the reply side maps a call
/// back through [`ResponsesReplyContext`].
fn namespace_chat_tool_name(namespace: &str, tool: &str) -> String {
    aisix_gateway::tool_calls::responses_namespace_tool_name(namespace, tool)
}

/// Names of the top-level `function` and `custom` tools a request declared:
/// each is offered to the model under its own name.
fn top_level_tool_names<'a>(
    tools: &'a [std::borrow::Cow<'_, Value>],
) -> std::collections::BTreeSet<&'a str> {
    tools
        .iter()
        .filter(|t| {
            matches!(
                t.get("type").and_then(Value::as_str),
                Some("function" | "custom")
            )
        })
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .collect()
}

fn is_custom(tool: &Value) -> bool {
    tool.get("type").and_then(Value::as_str) == Some("custom")
}

/// The `function` and `custom` sub-tools of one `namespace` tool, each as
/// `(flattened chat name, sub-tool, description)`. The description is the
/// namespace's followed by the sub-tool's, so the model still reads what
/// the group is for; either alone when the other is missing.
fn namespace_members(t: &Value) -> impl Iterator<Item = (String, &Value, Option<String>)> {
    let namespace = t.get("name").and_then(Value::as_str).unwrap_or_default();
    let namespace_description = t
        .get("description")
        .and_then(Value::as_str)
        .filter(|d| !d.is_empty());
    t.get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(move |_| !namespace.is_empty())
        .filter(|m| {
            matches!(
                m.get("type").and_then(Value::as_str),
                Some("function" | "custom")
            )
        })
        .filter_map(move |m| {
            let name = m.get("name").and_then(Value::as_str)?;
            let own = m
                .get("description")
                .and_then(Value::as_str)
                .filter(|d| !d.is_empty());
            let description = match (namespace_description, own) {
                (Some(ns), Some(own)) => Some(format!("{ns}\n\n{own}")),
                (Some(ns), None) => Some(ns.to_string()),
                (None, own) => own.map(str::to_string),
            };
            Some((namespace_chat_tool_name(namespace, name), m, description))
        })
}

/// A Responses `custom` tool as a chat function tool taking one string.
/// `rename` carries the flattened name and combined description of a
/// namespace sub-tool.
fn custom_chat_tool(t: &Value, rename: Option<(String, Option<String>)>) -> Option<Value> {
    let name = t.get("name").and_then(|v| v.as_str())?;
    let (chat_name, description) = match rename {
        Some((chat_name, description)) => (chat_name, description),
        None => (
            name.to_string(),
            t.get("description")
                .and_then(Value::as_str)
                .map(str::to_string),
        ),
    };
    let mut description = description.unwrap_or_default();
    description.push_str(&custom_tool_grammar_suffix(t.get("format")));
    let mut func = Map::new();
    func.insert("name".to_string(), json!(chat_name));
    if !description.is_empty() {
        func.insert("description".to_string(), json!(description));
    }
    func.insert("parameters".to_string(), custom_tool_parameters(name));
    Some(json!({"type": "function", "function": Value::Object(func)}))
}

/// The single string parameter a `custom` tool takes once it has been
/// translated into a function tool. Both directions of the translation
/// read this one constant — the request side wraps the freeform input in
/// it, the reply side unwraps it back out — so the pair cannot drift.
const CUSTOM_TOOL_INPUT_PARAM: &str = "content";

/// The JSON-schema a `custom` tool takes once it is a function tool: one
/// required string holding whatever the freeform tool would have received.
fn custom_tool_parameters(name: &str) -> Value {
    json!({
        "type": "object",
        "properties": {
            CUSTOM_TOOL_INPUT_PARAM: {
                "type": "string",
                "description": format!("The {name} content following the specified format"),
            }
        },
        "required": [CUSTOM_TOOL_INPUT_PARAM],
    })
}

/// A custom tool's freeform input, wrapped as the function `arguments`
/// string the single-parameter schema above describes.
pub(crate) fn wrap_custom_tool_input(input: &str) -> String {
    json!({ CUSTOM_TOOL_INPUT_PARAM: input }).to_string()
}

/// The freeform `input` of a custom tool call, unwrapped from the function
/// `arguments` the model produced against that schema.
///
/// A model that did not follow the schema — `arguments` that are not JSON,
/// or JSON without the parameter as a string — has its raw argument string
/// forwarded instead. That is the text the caller's freeform tool was going
/// to receive either way, and dropping it would lose the call's whole
/// payload. One the answer was `truncated` in yields the input up to the cut,
/// without the wrapper's opening around it.
fn custom_tool_input(arguments: &str, truncated: bool) -> String {
    wrapped_custom_tool_input(arguments)
        .or_else(|| {
            truncated
                .then(|| cut_custom_tool_input(arguments))
                .flatten()
        })
        .unwrap_or_else(|| arguments.to_string())
}

/// The freeform input so far inside a wrapper object cut short in its string
/// or right after it.
pub(crate) fn cut_custom_tool_input(arguments: &str) -> Option<String> {
    wrapped_custom_tool_input(&format!("{arguments}}}")).or_else(|| {
        // A cut inside an escape sequence leaves up to eleven characters
        // (`\ud83d\ude0`) that say nothing yet.
        (0..12)
            .filter_map(|cut| arguments.split_at_checked(arguments.len().checked_sub(cut)?))
            .filter(|(_, rest)| rest.is_empty() || rest.starts_with('\\'))
            .find_map(|(whole, _)| wrapped_custom_tool_input(&format!("{whole}\"}}")))
    })
}

/// The freeform input inside `arguments`, when they are the wrapper object.
pub(crate) fn wrapped_custom_tool_input(arguments: &str) -> Option<String> {
    serde_json::from_str::<Value>(arguments)
        .ok()
        .as_ref()
        .and_then(Value::as_object)
        // Exactly the one member the wrapper has. A model that answered
        // with its freeform payload verbatim may itself have produced a
        // JSON object carrying a `content` field beside others — reading
        // that as the wrapper would deliver the inner string and silently
        // drop the rest, which is corruption rather than a fallback. An
        // object that IS exactly `{"content": "…"}` stays ambiguous and is
        // unwrapped; nothing on the wire can separate the two.
        .filter(|o| o.len() == 1)
        .and_then(|o| o.get(CUSTOM_TOOL_INPUT_PARAM))
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// What the reply translators need to know about the Responses request
/// they are answering.
///
/// The request side turns `custom` tools and namespace sub-tools into
/// ordinary chat function tools ([`responses_tools_to_chat`]), so a reply
/// arrives as a chat tool call carrying nothing that says which Responses
/// tool it came from; the caller is waiting for a `custom_tool_call` or a
/// `function_call` item, naming a sub-tool together with its `namespace`, so
/// only the request's own tool declarations can tell them apart. Every
/// Response object also echoes the request's own settings
/// ([`response_echo_fields`]).
#[derive(Debug, Clone)]
pub struct ResponsesReplyContext {
    custom_tools: std::collections::BTreeSet<String>,
    /// Chat function name → the namespace sub-tool it was offered for.
    namespace_tools: std::collections::BTreeMap<String, NamespaceMember>,
    /// The request declared a client-executed `tool_search`: a call to
    /// [`CLIENT_TOOL_SEARCH_NAME`] goes back as a `tool_search_call` item.
    client_tool_search: bool,
    echo: Map<String, Value>,
}

#[derive(Debug, Clone)]
struct NamespaceMember {
    namespace: String,
    name: String,
    custom: bool,
}

/// How one chat tool call is returned to a Responses caller: a
/// `custom_tool_call` item when `custom`, a `function_call` item otherwise,
/// naming a namespace sub-tool when `namespace` is set.
#[derive(Debug, PartialEq)]
struct ReplyToolCall<'a> {
    custom: bool,
    name: &'a str,
    namespace: Option<&'a str>,
}

/// A request that declared no tools and set nothing: every Response field
/// at its default.
impl Default for ResponsesReplyContext {
    fn default() -> Self {
        Self::from_request(&Value::Null)
    }
}

impl ResponsesReplyContext {
    pub fn from_request(body: &Value) -> Self {
        let tools = declared_tools(body);
        let custom_tools = tools
            .iter()
            .filter(|t| is_custom(t))
            .filter_map(|t| t.get("name").and_then(Value::as_str))
            .map(str::to_string)
            .collect();
        Self {
            custom_tools,
            namespace_tools: namespace_tool_map(&tools),
            client_tool_search: tools.iter().any(|t| is_client_tool_search(t)),
            echo: response_echo_fields(body),
        }
    }

    /// Echo `id` as the Response object's `previous_response_id` instead of
    /// the one the request carried.
    pub fn echo_previous_response_id(&mut self, id: &str) {
        self.echo
            .insert("previous_response_id".into(), Value::String(id.to_string()));
    }

    /// Mark each call to a `custom` tool for the output guardrails
    /// ([`crate::redact::WRAPPED_INPUT`]).
    pub(crate) fn mark_custom_calls(&self, tool_calls: &mut Value) {
        for call in tool_calls.as_array_mut().into_iter().flatten() {
            let name = call.pointer("/function/name").and_then(Value::as_str);
            if name.is_some_and(|name| self.is_custom_call(name)) {
                call["function"][crate::redact::WRAPPED_INPUT] = Value::Bool(true);
            }
        }
    }

    fn is_custom_call(&self, chat_name: &str) -> bool {
        !self.is_tool_search_call(chat_name) && self.tool_call(chat_name).custom
    }

    fn is_tool_search_call(&self, chat_name: &str) -> bool {
        self.client_tool_search && chat_name == CLIENT_TOOL_SEARCH_NAME
    }

    fn tool_call<'a>(&'a self, chat_name: &'a str) -> ReplyToolCall<'a> {
        if self.custom_tools.contains(chat_name) {
            return ReplyToolCall {
                custom: true,
                name: chat_name,
                namespace: None,
            };
        }
        match self.namespace_tools.get(chat_name) {
            Some(member) => ReplyToolCall {
                custom: member.custom,
                name: &member.name,
                namespace: Some(&member.namespace),
            },
            None => ReplyToolCall {
                custom: false,
                name: chat_name,
                namespace: None,
            },
        }
    }
}

/// The chat function names a model may call a namespace sub-tool by, each
/// mapped to the sub-tool: the flattened name it was
/// offered under, and — when no top-level tool and no other namespace uses
/// it — the sub-tool's bare name, which a model sometimes answers with
/// instead. A flattened name that collides with a top-level tool was never
/// offered (see [`responses_tools_to_chat`]) and maps to nothing, so a call
/// to that name stays the top-level tool's.
fn namespace_tool_map(
    tools: &[std::borrow::Cow<'_, Value>],
) -> std::collections::BTreeMap<String, NamespaceMember> {
    let top_level = top_level_tool_names(tools);
    let members: Vec<NamespaceMember> = tools
        .iter()
        .filter(|t| t.get("type").and_then(Value::as_str) == Some("namespace"))
        .flat_map(|t| {
            let namespace = t.get("name").and_then(Value::as_str).unwrap_or_default();
            namespace_members(t).filter_map(move |(_, member, _)| {
                Some(NamespaceMember {
                    namespace: namespace.to_string(),
                    name: member.get("name").and_then(Value::as_str)?.to_string(),
                    custom: is_custom(member),
                })
            })
        })
        .collect();
    let mut declared = HashMap::<&str, usize>::new();
    for m in &members {
        *declared.entry(&m.name).or_default() += 1;
    }
    let mut map = std::collections::BTreeMap::new();
    for m in &members {
        let chat_name = namespace_chat_tool_name(&m.namespace, &m.name);
        if !top_level.contains(chat_name.as_str()) {
            map.insert(chat_name, m.clone());
        }
    }
    for m in &members {
        let unique = declared[m.name.as_str()] == 1;
        if unique && !top_level.contains(m.name.as_str()) {
            // A name another member was offered under stays that member's.
            map.entry(m.name.clone()).or_insert_with(|| m.clone());
        }
    }
    map
}

/// A custom tool's grammar, rendered for the tail of its description. Empty
/// when the tool carries no `format.definition`.
fn custom_tool_grammar_suffix(format: Option<&Value>) -> String {
    let Some(definition) = format
        .and_then(|f| f.get("definition"))
        .and_then(Value::as_str)
        .filter(|d| !d.is_empty())
    else {
        return String::new();
    };
    let syntax = format
        .and_then(|f| f.get("syntax"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    format!("\n\nFormat:\n```{syntax}\n{definition}\n```")
}

/// Translate Responses-API `tool_choice` to the provider-neutral OpenAI
/// chat shape every provider bridge translates onwards:
///
///   * `"auto"` / `"none"` / `"required"` pass through
///   * `{type:"function", name}`, `{type:"custom", name}`,
///     `{type:"tool", name}` → `{type:"function", function:{name}}`
///   * `{type:"allowed_tools", mode:"required"|"auto", tools}` → the chat
///     `allowed_tools` choice over the functions among `tools`
///   * `{type:"any"}` → `"required"`
///   * a choice naming a hosted tool type, or anything else → `None`, so
///     the field stays off the wire
fn responses_tool_choice_to_chat(tc: &Value) -> Option<Value> {
    match tc {
        Value::String(s) => Some(Value::String(s.clone())),
        Value::Object(o) => match o.get("type").and_then(|v| v.as_str())? {
            "function" | "custom" | "tool" => {
                let name = qualified_tool_name(tc, o.get("name").and_then(|v| v.as_str())?);
                Some(json!({"type": "function", "function": {"name": name}}))
            }
            "any" => Some(Value::String("required".to_string())),
            "allowed_tools" => match o.get("mode").and_then(|v| v.as_str())? {
                mode @ ("auto" | "required") => {
                    let tools: Vec<Value> = o
                        .get("tools")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .filter_map(|tool| {
                            let name = tool.get("name").and_then(Value::as_str)?;
                            let name = qualified_tool_name(tool, name);
                            Some(json!({"type": "function", "function": {"name": name}}))
                        })
                        .collect();
                    Some(json!({
                        "type": "allowed_tools",
                        "allowed_tools": {"mode": mode, "tools": tools},
                    }))
                }
                _ => None,
            },
            other => {
                tracing::debug!(
                    tool_choice = %other,
                    "dropping tool_choice on the chat bridge: no chat equivalent"
                );
                None
            }
        },
        _ => None,
    }
}

/// Build the non-streaming Responses-API response object from a bridge
/// [`ChatResponse`]. `requested_model` is echoed back (not the upstream
/// id). `created_at` is a unix timestamp stamped by the caller. `reply`
/// carries what the request declared (see [`ResponsesReplyContext`]).
/// `provider_key` is the provider key whose upstream answered, recorded as
/// the origin of the carried message fields.
pub fn chat_response_to_responses_json(
    resp: &ChatResponse,
    requested_model: &str,
    created_at: i64,
    reply: &ResponsesReplyContext,
    provider_key: &str,
    envelope_key: Option<&EnvelopeKey>,
) -> Value {
    let (status, incomplete_reason) = responses_status(&resp.finish_reason);
    let mut output = build_output_items(
        resp.message.reasoning_text().as_deref(),
        turn_envelope(&resp.message, provider_key, envelope_key).as_deref(),
        resp.message.text().as_deref(),
        resp.message.extra.get("refusal").and_then(Value::as_str),
        resp.message
            .extra
            .get("annotations")
            .and_then(Value::as_array),
        resp.message
            .extra
            .get("tool_calls")
            .and_then(|v| v.as_array()),
        reply,
        status != "completed",
    );
    // What the answer was cut off in is its last item.
    if let Some(item) = output.last_mut().filter(|_| status != "completed") {
        item["status"] = "incomplete".into();
    }
    response_resource(
        reply,
        ResponseState {
            id: &format!("resp_{}", Uuid::new_v4().simple()),
            created_at,
            model: requested_model,
            status,
            output: Value::Array(output),
            usage: responses_usage_json(&resp.usage),
            incomplete_reason,
            error: None,
            service_tier: resp.service_tier.as_ref().and_then(|t| t.openai_value()),
            provider_fields: &resp.provider_fields.response,
        },
    )
}

/// The per-response half of a Response object; the request half comes
/// from [`ResponsesReplyContext`].
struct ResponseState<'a> {
    id: &'a str,
    created_at: i64,
    model: &'a str,
    status: &'a str,
    output: Value,
    /// `null` until the response has finished, and for a failed one.
    usage: Value,
    incomplete_reason: Option<&'static str>,
    /// `(code, message)` of a failed response.
    error: Option<(&'a str, &'a str)>,
    /// The tier an OpenAI-shape upstream reported serving on. Another
    /// protocol's tier is not in the Responses vocabulary, so it is never
    /// passed here.
    service_tier: Option<&'a str>,
    provider_fields: &'a Map<String, Value>,
}

/// A complete Response object — the full top-level field set the Responses
/// API defines, on every object the bridge emits (the non-streaming body
/// and the `response` of every lifecycle event), so a client that
/// validates the object against the API's schema accepts it.
fn response_resource(reply: &ResponsesReplyContext, state: ResponseState<'_>) -> Value {
    // A name the Responses object defines is not the upstream's to set.
    let mut obj = state.provider_fields.clone();
    obj.extend(reply.echo.clone());
    obj.insert("id".to_string(), json!(state.id));
    obj.insert("object".to_string(), json!("response"));
    obj.insert("created_at".to_string(), json!(state.created_at));
    obj.insert(
        "completed_at".to_string(),
        if state.status == "completed" {
            json!(chrono::Utc::now().timestamp())
        } else {
            Value::Null
        },
    );
    obj.insert("status".to_string(), json!(state.status));
    obj.insert("model".to_string(), json!(state.model));
    obj.insert(
        "service_tier".to_string(),
        json!(state.service_tier.unwrap_or("default")),
    );
    obj.insert("output".to_string(), state.output);
    obj.insert("usage".to_string(), state.usage);
    obj.insert(
        "incomplete_details".to_string(),
        state
            .incomplete_reason
            .map_or(Value::Null, |reason| json!({"reason": reason})),
    );
    obj.insert(
        "error".to_string(),
        state.error.map_or(
            Value::Null,
            |(code, message)| json!({"code": code, "message": message}),
        ),
    );
    Value::Object(obj)
}

/// The top-level Response fields that describe the request rather than the
/// generation: the caller's own value where it sent one, the API's default
/// (or `null`) where it did not.
fn response_echo_fields(body: &Value) -> Map<String, Value> {
    let get = |key: &str| body.get(key).filter(|v| !v.is_null());
    let string_or_null = |key: &str| {
        get(key)
            .filter(|v| v.is_string())
            .cloned()
            .unwrap_or(Value::Null)
    };
    let int_or_null = |key: &str| {
        get(key)
            .filter(|v| v.is_u64())
            .cloned()
            .unwrap_or(Value::Null)
    };
    let number_or = |key: &str, default: Value| {
        get(key)
            .filter(|v| v.is_number())
            .cloned()
            .unwrap_or(default)
    };
    let bool_or = |key: &str, default: bool| {
        get(key)
            .filter(|v| v.is_boolean())
            .cloned()
            .unwrap_or(json!(default))
    };
    let string_or = |key: &str, default: &str| {
        get(key)
            .filter(|v| v.is_string())
            .cloned()
            .unwrap_or(json!(default))
    };

    let mut m = Map::new();
    m.insert("instructions".into(), string_or_null("instructions"));
    m.insert(
        "previous_response_id".into(),
        string_or_null("previous_response_id"),
    );
    m.insert(
        "tools".into(),
        Value::Array(
            get("tools")
                .and_then(Value::as_array)
                .map(|tools| tools.iter().map(echo_tool).collect())
                .unwrap_or_default(),
        ),
    );
    m.insert(
        "tool_choice".into(),
        get("tool_choice").cloned().unwrap_or(json!("auto")),
    );
    m.insert("truncation".into(), string_or("truncation", "disabled"));
    m.insert(
        "parallel_tool_calls".into(),
        bool_or("parallel_tool_calls", true),
    );
    m.insert("text".into(), echo_text(get("text")));
    m.insert("temperature".into(), number_or("temperature", json!(1.0)));
    m.insert("top_p".into(), number_or("top_p", json!(1.0)));
    m.insert(
        "presence_penalty".into(),
        number_or("presence_penalty", json!(0.0)),
    );
    m.insert(
        "frequency_penalty".into(),
        number_or("frequency_penalty", json!(0.0)),
    );
    m.insert(
        "top_logprobs".into(),
        get("top_logprobs")
            .filter(|v| v.is_u64())
            .cloned()
            .unwrap_or(json!(0)),
    );
    m.insert(
        "reasoning".into(),
        get("reasoning")
            .filter(|v| v.is_object())
            .map_or(Value::Null, |r| {
                let field = |key: &str| r.get(key).cloned().unwrap_or(Value::Null);
                json!({"effort": field("effort"), "summary": field("summary")})
            }),
    );
    m.insert("max_output_tokens".into(), int_or_null("max_output_tokens"));
    m.insert("max_tool_calls".into(), int_or_null("max_tool_calls"));
    m.insert("store".into(), bool_or("store", true));
    m.insert("background".into(), bool_or("background", false));
    m.insert(
        "metadata".into(),
        get("metadata")
            .filter(|v| v.is_object())
            .cloned()
            .unwrap_or(json!({})),
    );
    m.insert(
        "safety_identifier".into(),
        string_or_null("safety_identifier"),
    );
    m.insert(
        "prompt_cache_key".into(),
        string_or_null("prompt_cache_key"),
    );
    if let Some(user) = get("user").filter(|v| v.is_string()) {
        m.insert("user".into(), user.clone());
    }
    m
}

/// One request tool as the Response object reports it. A `function` tool
/// carries every member the API defines for it, `null` where the caller
/// left one out; any other tool is echoed as sent.
fn echo_tool(tool: &Value) -> Value {
    let mut tool = tool.clone();
    if let Some(obj) = tool.as_object_mut() {
        if obj.get("type").and_then(Value::as_str) == Some("function") {
            for key in ["description", "parameters", "strict"] {
                obj.entry(key).or_insert(Value::Null);
            }
        }
    }
    tool
}

/// The request's `text` setting, with the plain-text format filled in when
/// the caller named none.
fn echo_text(text: Option<&Value>) -> Value {
    let mut text = text
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));
    if let Some(obj) = text.as_object_mut() {
        if obj.get("format").is_none_or(Value::is_null) {
            obj.insert("format".to_string(), json!({"type": "text"}));
        }
    }
    text
}

/// Map an internal finish reason to a Responses-API `status` plus optional
/// `incomplete_details.reason`.
fn responses_status(fr: &FinishReason) -> (&'static str, Option<&'static str>) {
    match fr.standard() {
        FinishReason::Length => ("incomplete", Some("max_output_tokens")),
        FinishReason::ContentFilter => ("incomplete", Some("content_filter")),
        _ => ("completed", None),
    }
}

/// A completed `reasoning` output item. The chain-of-thought rides a
/// `summary_text` part — the slot the Responses API defines for the
/// human-readable reasoning a client is allowed to render (its `content`
/// parts are the provider's own opaque/`reasoning_text` material, which a
/// chat upstream does not give us).
fn reasoning_item_json(item_id: &str, text: &str, envelope: Option<&str>, status: &str) -> Value {
    let mut item = json!({
        "type": "reasoning",
        "id": item_id,
        "status": status,
        "summary": if text.is_empty() {
            json!([])
        } else {
            json!([{"type": "summary_text", "text": text}])
        },
    });
    if let Some(envelope) = envelope {
        item["encrypted_content"] = envelope.into();
    }
    item
}

/// The fields of a chat message this ingress renders itself, and the
/// generated media (`images`, `audio`) it discards; whatever else an
/// upstream put on the message is carried in the turn's envelope.
const RENDERED_MESSAGE_FIELDS: &[&str] = &[
    "tool_calls",
    "refusal",
    REASONING_CONTENT,
    "annotations",
    "images",
    "audio",
];

/// The envelope a response's assistant turn carries its reasoning state in
/// (see [`aisix_gateway::reasoning_envelope`]): its reasoning items and the
/// message fields this ingress does not render, as returned by
/// `provider_key`'s upstream, sealed under `envelope_key`. `None` when there
/// is none, or no key to seal it with.
fn turn_envelope(
    message: &ChatMessage,
    provider_key: &str,
    envelope_key: Option<&EnvelopeKey>,
) -> Option<String> {
    TurnState {
        items: message.reasoning_blocks.clone(),
        fields: CarriedFields::unrendered(&message.extra, RENDERED_MESSAGE_FIELDS, provider_key),
    }
    .seal(envelope_key?)
}

/// A chat message's `url_citation` annotation as a Responses one, for the
/// `len` characters of the message's text from `base` that one item
/// carries: its position counts from the item's start. `None` for any other
/// annotation, and for one whose span starts outside that text.
fn responses_annotation(annotation: &Value, base: u64, len: u64) -> Option<Value> {
    if annotation.get("type").and_then(Value::as_str) != Some("url_citation") {
        return None;
    }
    let mut citation = annotation.get("url_citation")?.as_object()?.clone();
    if let Some(start) = citation.get("start_index").and_then(Value::as_u64) {
        let start = start.checked_sub(base).filter(|start| *start < len)?;
        citation.insert("start_index".to_string(), start.into());
        if let Some(end) = citation.get("end_index").and_then(Value::as_u64) {
            let end = end.saturating_sub(base).min(len);
            citation.insert("end_index".to_string(), end.into());
        }
    }
    citation.insert("type".to_string(), "url_citation".into());
    Some(Value::Object(citation))
}

/// What the one content part of a `message` item is.
#[derive(Clone, Copy)]
enum MessagePart<'a> {
    /// The answer, with its annotations.
    Text(&'a [Value]),
    Refusal,
}

impl MessagePart<'_> {
    fn rendered(self, text: &str) -> Value {
        match self {
            Self::Text(annotations) => {
                json!({"type": "output_text", "text": text, "annotations": annotations})
            }
            Self::Refusal => json!({"type": "refusal", "refusal": text}),
        }
    }
}

/// An assistant `message` item whose one `part` holds `text`.
fn message_item_json(item_id: &str, part: MessagePart<'_>, text: &str, status: &str) -> Value {
    json!({
        "type": "message",
        "id": item_id,
        "status": status,
        "role": "assistant",
        "content": [part.rendered(text)],
    })
}

/// Assemble the `output` array: a `reasoning` item carrying the upstream's
/// chain-of-thought (when any), then a `message` item carrying the assistant
/// text and its `annotations` (when any), followed by one tool-call item per
/// tool call — `custom_tool_call` for a call naming one of the request's
/// `custom` tools, `function_call` for everything else (see
/// [`ResponsesReplyContext`]).
#[allow(clippy::too_many_arguments)]
fn build_output_items(
    reasoning: Option<&str>,
    envelope: Option<&str>,
    text: Option<&str>,
    refusal: Option<&str>,
    annotations: Option<&Vec<Value>>,
    tool_calls: Option<&Vec<Value>>,
    reply: &ResponsesReplyContext,
    // The answer was cut off, so its last item is.
    truncated: bool,
) -> Vec<Value> {
    let mut output: Vec<Value> = Vec::new();
    // Reasoning leads the output array, as it does on a native Responses
    // upstream: a client renders the items in order, and the thinking that
    // produced an answer belongs before it.
    // State with no readable reasoning still needs an item to ride in.
    if reasoning.is_some() || envelope.is_some() {
        output.push(reasoning_item_json(
            &format!("rs_{}", Uuid::new_v4().simple()),
            reasoning.unwrap_or_default(),
            envelope,
            "completed",
        ));
    }
    if let Some(text) = text.filter(|s| !s.is_empty()) {
        let len = text.chars().count() as u64;
        let annotations: Vec<Value> = annotations
            .into_iter()
            .flatten()
            .filter_map(|a| responses_annotation(a, 0, len))
            .collect();
        output.push(message_item_json(
            &format!("msg_{}", Uuid::new_v4().simple()),
            MessagePart::Text(&annotations),
            text,
            "completed",
        ));
    }
    if let Some(refusal) = refusal.filter(|s| !s.is_empty()) {
        output.push(message_item_json(
            &format!("msg_{}", Uuid::new_v4().simple()),
            MessagePart::Refusal,
            refusal,
            "completed",
        ));
    }
    if let Some(tool_calls) = tool_calls {
        for (i, tc) in tool_calls.iter().enumerate() {
            let truncated = truncated && i + 1 == tool_calls.len();
            let call_id = tc.get("id").and_then(|v| v.as_str()).unwrap_or_default();
            let name = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .unwrap_or_default();
            let arguments = tc
                .get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(|a| a.as_str())
                .unwrap_or("");
            if reply.is_tool_search_call(name) {
                output.push(tool_search_call_item(
                    &format!("tsc_{}", Uuid::new_v4().simple()),
                    call_id,
                    Some(arguments),
                ));
                continue;
            }
            let call = reply.tool_call(name);
            output.push(if call.custom {
                custom_tool_call_item(
                    &format!("ctc_{}", Uuid::new_v4().simple()),
                    call_id,
                    call.name,
                    call.namespace,
                    &custom_tool_input(arguments, truncated),
                    "completed",
                )
            } else {
                function_call_item(
                    &format!("fc_{}", Uuid::new_v4().simple()),
                    call_id,
                    call.name,
                    call.namespace,
                    arguments,
                    "completed",
                )
            });
        }
    }
    output
}

/// A `function_call` output item. `namespace` rides along only for a
/// namespace sub-tool: the caller dispatches on the `{name, namespace}`
/// pair.
fn function_call_item(
    id: &str,
    call_id: &str,
    name: &str,
    namespace: Option<&str>,
    arguments: &str,
    status: &str,
) -> Value {
    let mut item = json!({
        "type": "function_call",
        "id": id,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": status,
    });
    if let Some(namespace) = namespace {
        item["namespace"] = json!(namespace);
    }
    item
}

/// A `tool_search_call` output item for a search the client runs itself.
/// `arguments` is the function-call argument string the model produced, or
/// `None` while the call is still streaming. Arguments that do not parse
/// as a JSON object leave the item `incomplete` with empty arguments.
fn tool_search_call_item(id: &str, call_id: &str, arguments: Option<&str>) -> Value {
    let (arguments, status) = match arguments {
        None => (json!({}), "in_progress"),
        Some(raw) => {
            let raw = if raw.trim().is_empty() { "{}" } else { raw };
            match serde_json::from_str::<Value>(raw) {
                Ok(v @ Value::Object(_)) => (v, "completed"),
                _ => (json!({}), "incomplete"),
            }
        }
    };
    json!({
        "type": "tool_search_call",
        "id": id,
        "call_id": call_id,
        "execution": "client",
        "arguments": arguments,
        "status": status,
    })
}

/// A `custom_tool_call` output item, carrying `namespace` the same way
/// [`function_call_item`] does.
fn custom_tool_call_item(
    id: &str,
    call_id: &str,
    name: &str,
    namespace: Option<&str>,
    input: &str,
    status: &str,
) -> Value {
    let mut item = json!({
        "type": "custom_tool_call",
        "id": id,
        "call_id": call_id,
        "name": name,
        "input": input,
        "status": status,
    });
    if let Some(namespace) = namespace {
        item["namespace"] = json!(namespace);
    }
    item
}

/// Render usage in the Responses-API shape, which is OpenAI accounting:
/// `input_tokens` is the FULL input and `input_tokens_details.cached_tokens`
/// is a subset of it. Both are projected from [`UsageStats`] rather than
/// copied — an Anthropic-shape upstream keeps its cache counters beside
/// `prompt_tokens`, so copying produced an `input_tokens` that excluded the
/// cache while `cached_tokens` reported it, i.e. the self-contradictory
/// `cached_tokens > input_tokens` (AISIX-Cloud#1447).
fn responses_usage_json(u: &UsageStats) -> Value {
    let mut input_details = json!({"cached_tokens": u.openai_cached_tokens()});
    // Preserve the additive Anthropic counter separately from OpenAI's
    // raw cache_write_tokens value. Their accounting is different.
    let cache_creation = u.anthropic_cache_creation_input_tokens();
    if cache_creation > 0 {
        input_details["cache_creation_tokens"] = cache_creation.into();
    }
    let mut usage = json!({
        "input_tokens": u.openai_prompt_tokens(),
        "input_tokens_details": input_details,
        "output_tokens": u.completion_tokens,
        "output_tokens_details": {"reasoning_tokens": u.reasoning_tokens},
        "total_tokens": u.openai_total_tokens(),
    });
    add_cache_write_details(&mut usage, u);
    usage
}

pub(crate) fn add_cache_write_details(usage: &mut Value, stats: &UsageStats) {
    let ttl = stats.cache_creation_ttl.openai_cache_write_details();
    if stats.cache_write_tokens.is_none() && ttl.is_empty() {
        return;
    }
    let input = &mut usage["input_tokens_details"];
    if !input.is_object() {
        *input = json!({});
    }
    if let Some(count) = stats.cache_write_tokens {
        input["cache_write_tokens"] = count.into();
    }
    if !ttl.is_empty() {
        let details = &mut input["cache_write_tokens_details"];
        if let Some(existing) = details.as_object_mut() {
            existing.extend(ttl);
        } else {
            *details = Value::Object(ttl);
        }
    }
}

// ─────────────────────────────────────────────────────────────────────
// Streaming SSE encoder — internal ChatChunk stream → Responses-API
// SSE events.
//
// Event order for a text response:
//   response.created → response.in_progress
//   → response.output_item.added (message)
//   → response.content_part.added (output_text)
//   → response.output_text.delta ×N
//   → response.output_text.done → response.content_part.done
//   → response.output_item.done (message)
//   → response.completed
//
// Tool calls add, per call:
//   response.output_item.added (function_call)
//   → response.function_call_arguments.delta ×N
//   → response.function_call_arguments.done
//   → response.output_item.done (function_call)
//
// A chat upstream that streams its chain-of-thought (`delta
// .reasoning_content`) adds a `reasoning` item ahead of whatever it was
// reasoning towards:
//   response.output_item.added (reasoning)
//   → response.reasoning_summary_part.added
//   → response.reasoning_summary_text.delta ×N
//   → response.reasoning_summary_text.done
//   → response.reasoning_summary_part.done
//   → response.output_item.done (reasoning)
// It is closed by the first content/tool-call delta that follows (or by the
// finish), so the message / function_call item that follows opens at the
// NEXT output_index. Reasoning that arrives after a message item is already
// open opens a further reasoning item rather than reopening the closed one.
//
// `response.completed` carries the final output + usage. When an
// OpenAI-compatible upstream sends its usage frame AFTER the finish chunk
// (`stream_options.include_usage`), the completed event is withheld until
// the usage arrives (or `force_finish`), so token counts aren't zeroed.
//
// Reference: https://platform.openai.com/docs/api-reference/responses-streaming
// ─────────────────────────────────────────────────────────────────────

/// One Responses-API SSE event, written as `event: {type}\ndata: {json}\n\n`.
#[derive(Debug, Clone)]
pub struct ResponsesSseEvent {
    pub event_type: &'static str,
    pub data: Value,
}

impl ResponsesSseEvent {
    pub fn to_sse_string(&self) -> String {
        format!(
            "event: {}\ndata: {}\n\n",
            self.event_type,
            serde_json::to_string(&self.data).expect("serde_json::Value always serializes"),
        )
    }
}

/// Per-reasoning-item streaming state. One `reasoning` output item and the
/// single `summary_text` part it streams into.
#[derive(Debug)]
struct ReasoningState {
    item_id: String,
    output_index: u32,
    text: String,
    /// The envelope the item went out with, if it carried one.
    envelope: Option<String>,
}

/// Per-tool-call streaming state.
#[derive(Debug)]
struct ToolCallState {
    /// Minted when the call opens, before its name is known — so the item
    /// id is assembled from it once the kind is (see [`Self::item_id`]).
    item_uuid: String,
    call_id: String,
    name: String,
    /// The call names one of the request's `custom` tools, so it streams as
    /// a `custom_tool_call` item rather than a `function_call` one.
    custom: bool,
    /// The call is to the client's `tool_search`, so it streams as a
    /// `tool_search_call` item: announced, then done, with no argument
    /// events in between. Fixed when the item is announced, like `custom`.
    tool_search: bool,
    /// `(namespace, sub-tool name)` when the call names a flattened
    /// namespace sub-tool, function or custom. Fixed when the item is
    /// announced, like `custom`.
    namespace: Option<(String, String)>,
    output_index: u32,
    arguments: String,
    item_added: bool,
}

impl ToolCallState {
    /// `fc_…` for a function call, `ctc_…` for a custom tool call — the two
    /// item-id prefixes the Responses API uses for the two item types.
    fn item_id(&self) -> String {
        let prefix = if self.tool_search {
            "tsc"
        } else if self.custom {
            "ctc"
        } else {
            "fc"
        };
        format!("{prefix}_{}", self.item_uuid)
    }

    /// The finished output item for this call: `completed`, or `incomplete`
    /// when the answer was cut off in it.
    fn done_item(&self, status: &str) -> Value {
        if self.tool_search {
            let mut item =
                tool_search_call_item(&self.item_id(), &self.call_id, Some(&self.arguments));
            if status == "incomplete" {
                item["status"] = status.into();
            }
            item
        } else if self.custom {
            let input = custom_tool_input(&self.arguments, status == "incomplete");
            self.item(&input, status)
        } else {
            self.item(&self.arguments, status)
        }
    }

    /// This call as a `custom_tool_call` item taking `payload` as its
    /// `input`, or a `function_call` item taking it as its `arguments` —
    /// under the sub-tool name and its namespace when it names a namespace
    /// sub-tool.
    fn item(&self, payload: &str, status: &str) -> Value {
        if self.tool_search {
            return tool_search_call_item(&self.item_id(), &self.call_id, None);
        }
        let (name, namespace) = match &self.namespace {
            Some((namespace, name)) => (name.as_str(), Some(namespace.as_str())),
            None => (self.name.as_str(), None),
        };
        let build = if self.custom {
            custom_tool_call_item
        } else {
            function_call_item
        };
        build(
            &self.item_id(),
            &self.call_id,
            name,
            namespace,
            payload,
            status,
        )
    }
}

/// State machine re-encoding a `ChatChunk` stream as Responses-API SSE.
#[derive(Debug)]
pub struct ResponsesSseEncoder {
    response_id: String,
    model_display_name: String,
    created_at: i64,
    sequence_number: u64,
    sent_created: bool,
    finished: bool,
    /// Next output-item index to assign (shared by the message + tool items).
    next_output_index: u32,
    // Text message item.
    text_item_id: Option<String>,
    /// The open message item carries a refusal, not answer text.
    text_refusal: bool,
    text_output_index: u32,
    text_accum: String,
    /// Message items already closed, by their `output_index`.
    text_done: Vec<(u32, Value)>,
    /// How many characters those items' texts hold.
    text_done_chars: u64,
    /// The chat message's annotations not yet on an item. They go out as
    /// the item whose text they cite closes.
    annotations: Vec<Value>,
    /// Set once the per-item `*.done` events have been emitted, so
    /// `close_items` is idempotent across the finish chunk + `force_finish`.
    items_closed: bool,
    /// The `output_index` of the item the answer was cut off in.
    cut_item: Option<u32>,
    /// The reasoning item currently streaming, if any.
    reasoning_open: Option<ReasoningState>,
    /// Reasoning items already closed, kept so `response.completed` can
    /// rebuild them into the final `output` array.
    reasoning_done: Vec<ReasoningState>,
    // Tool-call items keyed by the OpenAI delta index.
    tool_calls: std::collections::BTreeMap<u64, ToolCallState>,
    /// The delta indexes [`Self::mark_custom_calls`] found to be calls to a
    /// `custom` tool.
    custom_calls: std::collections::BTreeSet<u64>,
    /// What the request declared (see [`ResponsesReplyContext`]).
    reply: ResponsesReplyContext,
    /// Withheld terminal status + incomplete reason while waiting on a
    /// trailing usage frame.
    pending_status: Option<&'static str>,
    pending_reason: Option<&'static str>,
    // Accumulated usage (max semantics, robust to double-emit).
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
    reasoning_tokens: u32,
    cached_prompt_tokens: u32,
    cache_write_tokens: Option<u32>,
    modality: aisix_gateway::ModalityTokens,
    cache_creation_ttl: aisix_gateway::CacheCreationTtl,
    cache_creation_tokens: u32,
    cache_read_tokens: u32,
    /// The last tier an OpenAI-shape upstream reported on this stream.
    service_tier: Option<String>,
    /// See [`ChatResponse::provider_fields`]; reported with the finish.
    provider_fields: Map<String, Value>,
    /// The provider key whose upstream is streaming, the origin of the
    /// carried message fields.
    provider_key: String,
    /// The turn's reasoning state so far, folded from the stream.
    state_items: Vec<aisix_gateway::reasoning_state::ReasoningItem>,
    /// Every delta field this ingress does not render, folded.
    state_fields: Map<String, Value>,
    /// The turn's first reasoning item when state had arrived by its close:
    /// its `output_item.done` is held until the other items close, so it
    /// carries the envelope the whole stream built.
    carrier: Option<ReasoningState>,
    /// A reasoning item opened at the close only to carry state no
    /// reasoning item was there to hold: `(item id, envelope, anchor)`, the
    /// anchor being the `output_index` of the first item still open when it
    /// went out, which its `output_item.done` preceded.
    late_carrier: Option<(String, String, Option<u32>)>,
    /// How many of `state_items` an envelope already went out with. A turn
    /// whose reasoning resumes after its text carries the later state on a
    /// later item; `state_fields` holds only fields not yet sent.
    items_sent: usize,
    /// What envelopes are sealed under; without one the turn carries no
    /// state.
    envelope_key: Option<EnvelopeKey>,
}

impl ResponsesSseEncoder {
    /// `reply` carries what the request declared (see
    /// [`ResponsesReplyContext`]).
    pub fn new(
        response_id: impl Into<String>,
        model_display_name: impl Into<String>,
        created_at: i64,
        reply: ResponsesReplyContext,
    ) -> Self {
        Self {
            reply,
            response_id: response_id.into(),
            model_display_name: model_display_name.into(),
            created_at,
            sequence_number: 0,
            sent_created: false,
            finished: false,
            next_output_index: 0,
            text_item_id: None,
            text_refusal: false,
            text_output_index: 0,
            text_accum: String::new(),
            text_done: Vec::new(),
            text_done_chars: 0,
            annotations: Vec::new(),
            items_closed: false,
            cut_item: None,
            reasoning_open: None,
            reasoning_done: Vec::new(),
            tool_calls: std::collections::BTreeMap::new(),
            custom_calls: std::collections::BTreeSet::new(),
            pending_status: None,
            pending_reason: None,
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            reasoning_tokens: 0,
            cached_prompt_tokens: 0,
            cache_write_tokens: None,
            modality: Default::default(),
            cache_creation_ttl: Default::default(),
            cache_creation_tokens: 0,
            cache_read_tokens: 0,
            service_tier: None,
            provider_fields: Map::new(),
            provider_key: String::new(),
            state_items: Vec::new(),
            state_fields: Map::new(),
            carrier: None,
            late_carrier: None,
            items_sent: 0,
            envelope_key: None,
        }
    }

    /// Record the provider key whose upstream is streaming, so the message
    /// fields the turn's envelope carries name their origin.
    pub fn with_provider_key(mut self, provider_key: &str) -> Self {
        self.provider_key = provider_key.to_owned();
        self
    }

    /// Seal the turn's reasoning state under `key`; without a key the
    /// stream carries none.
    pub fn with_envelope_key(mut self, key: Option<EnvelopeKey>) -> Self {
        self.envelope_key = key;
        self
    }

    fn has_state(&self) -> bool {
        self.envelope_key.is_some()
            && (self.state_items.len() > self.items_sent
                || (!self.state_fields.is_empty() && !self.provider_key.is_empty()))
    }

    /// The envelope for the state not yet sent, marking it sent.
    fn take_envelope(&mut self) -> Option<String> {
        let items = self.state_items[self.items_sent.min(self.state_items.len())..].to_vec();
        self.items_sent = self.state_items.len();
        let fields = std::mem::take(&mut self.state_fields);
        TurnState {
            items,
            fields: (!fields.is_empty() && !self.provider_key.is_empty()).then(|| CarriedFields {
                provider_key: self.provider_key.clone(),
                fields,
            }),
        }
        .seal(self.envelope_key.as_ref()?)
    }

    /// The held reasoning item's `output_item.done`, carrying the envelope
    /// built so far. Empty when no item is held.
    fn release_carrier(&mut self) -> Vec<ResponsesSseEvent> {
        let Some(r) = self.carrier.take() else {
            return Vec::new();
        };
        let envelope = self.take_envelope();
        let status = self.item_status(r.output_index);
        let item = reasoning_item_json(&r.item_id, &r.text, envelope.as_deref(), status);
        let output_index = r.output_index;
        self.reasoning_done.push(ReasoningState { envelope, ..r });
        vec![self.event(
            "response.output_item.done",
            json!({"output_index": output_index, "item": item}),
        )]
    }

    /// At the close, a reasoning item for state that arrived after every
    /// reasoning item had closed, or on a turn with no readable reasoning.
    fn late_carrier_events(&mut self) -> Vec<ResponsesSseEvent> {
        if !self.has_state() {
            return Vec::new();
        }
        let Some(envelope) = self.take_envelope() else {
            return Vec::new();
        };
        let item_id = format!("rs_{}", Uuid::new_v4().simple());
        let output_index = self.next_output_index;
        self.next_output_index += 1;
        let added = self.event(
            "response.output_item.added",
            json!({
                "output_index": output_index,
                "item": {"type": "reasoning", "id": item_id, "status": "in_progress", "summary": []},
            }),
        );
        let done = self.event(
            "response.output_item.done",
            json!({
                "output_index": output_index,
                "item": reasoning_item_json(&item_id, "", Some(&envelope), "completed"),
            }),
        );
        let anchor = self
            .text_item_id
            .as_ref()
            .map(|_| self.text_output_index)
            .into_iter()
            .chain(
                self.tool_calls
                    .values()
                    .filter(|tc| tc.item_added)
                    .map(|tc| tc.output_index),
            )
            .min();
        self.late_carrier = Some((item_id, envelope, anchor));
        vec![added, done]
    }

    /// Take the next `sequence_number` for an event this relay emits
    /// outside the state machine — the terminal `error` frames. They are
    /// part of the same numbered event stream a client is reading, so they
    /// must continue its numbering rather than restart or repeat it.
    pub fn take_sequence_number(&mut self) -> u64 {
        let seq = self.sequence_number;
        self.sequence_number += 1;
        seq
    }

    /// `response.created` then `response.in_progress`, each carrying the
    /// Response object with `status: "in_progress"`: the two events every
    /// stream opens with, a failed one included.
    fn opening_events(&mut self) -> [ResponsesSseEvent; 2] {
        let response = self.response_object("in_progress", false, None, None);
        [
            self.event("response.created", json!({"response": response.clone()})),
            self.event("response.in_progress", json!({"response": response})),
        ]
    }

    /// Build one event, stamping `type` + `sequence_number`.
    fn event(&mut self, event_type: &'static str, mut data: Value) -> ResponsesSseEvent {
        let seq = self.sequence_number;
        self.sequence_number += 1;
        if let Value::Object(map) = &mut data {
            map.insert("type".to_string(), json!(event_type));
            map.insert("sequence_number".to_string(), json!(seq));
        }
        ResponsesSseEvent { event_type, data }
    }

    fn accumulate_usage(&mut self, chunk: &ChatChunk) {
        if let Some(u) = chunk.usage.as_ref() {
            self.prompt_tokens = self.prompt_tokens.max(u.prompt_tokens);
            self.completion_tokens = self.completion_tokens.max(u.completion_tokens);
            self.total_tokens = self.total_tokens.max(u.total_tokens);
            self.reasoning_tokens = self.reasoning_tokens.max(u.reasoning_tokens);
            self.cached_prompt_tokens = self.cached_prompt_tokens.max(u.cached_prompt_tokens);
            self.cache_write_tokens = self.cache_write_tokens.max(u.cache_write_tokens);
            self.modality = self.modality.max_fieldwise(&u.modality);
            self.cache_creation_ttl = self.cache_creation_ttl.max_fieldwise(&u.cache_creation_ttl);
            self.cache_creation_tokens = self.cache_creation_tokens.max(u.cache_creation_tokens);
            self.cache_read_tokens = self.cache_read_tokens.max(u.cache_read_tokens);
        }
    }

    /// Adopt locally-estimated token counts as the client-visible usage,
    /// for a bridged stream whose upstream left them unreported. The
    /// internal usage record is filled from the same estimate, and a client
    /// reading `response.completed.usage` must not be told zero while the
    /// record says otherwise (AISIX-Cloud#1074). `filled` is the record's
    /// counts: estimated where the upstream left one out, as reported
    /// otherwise. A no-op once the terminal event has gone out: the client
    /// must never be handed numbers contradicting what it was already sent.
    pub fn set_estimated_usage(&mut self, filled: &crate::token_estimate::Filled) {
        if self.finished {
            return;
        }
        self.adopt_estimate(filled);
    }

    /// Only into a count the encoder holds as `0`: the record's counts, the
    /// estimate and every count the upstream reported (including on frames
    /// the encoder does not read, such as `message_start`), replace a gap
    /// the encoder never saw filled, and a reported `0` stays `0`.
    fn adopt_estimate(&mut self, filled: &crate::token_estimate::Filled) {
        let mut changed = false;
        if self.prompt_tokens == 0 && filled.prompt_tokens > 0 {
            self.prompt_tokens = filled.prompt_tokens;
            changed = true;
        }
        if self.completion_tokens == 0 && filled.completion_tokens > 0 {
            self.completion_tokens = filled.completion_tokens;
            changed = true;
        }
        if changed {
            // A total the upstream reported beside a missing count no
            // longer describes what the client is about to be told.
            // Zeroing it makes the projection derive prompt + completion,
            // the same arithmetic it uses when no total was reported.
            self.total_tokens = 0;
        }
    }

    /// [`Self::set_estimated_usage`] for the terminal event `events` holds,
    /// built by the [`Self::next_events`] call that returned them and not yet
    /// sent: its usage is rewritten with the estimate.
    pub fn estimate_into_terminal(
        &mut self,
        events: &mut [ResponsesSseEvent],
        filled: &crate::token_estimate::Filled,
    ) {
        self.adopt_estimate(filled);
        let usage = self.usage_value();
        for ev in events
            .iter_mut()
            .filter(|ev| matches!(ev.event_type, "response.completed" | "response.incomplete"))
        {
            if let Some(response) = ev.data.get_mut("response").and_then(Value::as_object_mut) {
                response.insert("usage".to_string(), usage.clone());
            }
        }
    }

    fn usage_value(&self) -> Value {
        // Same projection as the non-streaming exit, so a stream and a
        // buffered call over the same upstream report identical usage.
        responses_usage_json(&UsageStats {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            total_tokens: self.total_tokens,
            cached_prompt_tokens: self.cached_prompt_tokens,
            cache_write_tokens: self.cache_write_tokens,
            modality: self.modality,
            cache_creation_ttl: self.cache_creation_ttl,
            reasoning_tokens: self.reasoning_tokens,
            cache_creation_tokens: self.cache_creation_tokens,
            cache_read_tokens: self.cache_read_tokens,
            ..Default::default()
        })
    }

    /// Mark the fragments of each call to a `custom` tool for the output
    /// guardrails, as [`ResponsesReplyContext::mark_custom_calls`] does.
    fn mark_custom_calls(&mut self, chunk: &mut ChatChunk) {
        for call in chunk.delta.tool_calls.iter_mut().flatten() {
            let index = call.get("index").and_then(Value::as_u64).unwrap_or(0);
            let name = call.pointer("/function/name").and_then(Value::as_str);
            if name.is_some_and(|name| self.reply.is_custom_call(name)) {
                self.custom_calls.insert(index);
            }
            if self.custom_calls.contains(&index) && call["function"].is_object() {
                call["function"][crate::redact::WRAPPED_INPUT] = Value::Bool(true);
            }
        }
    }

    /// The assembled assistant output for an end-of-stream output guardrail
    /// scan: the full accumulated text plus the fully-reassembled tool calls
    /// in canonical OpenAI `{id, type, function:{name, arguments}}` shape (so
    /// an argument literal split across chunks is scanned as one string, not
    /// as disjoint fragments).
    pub fn assembled_assistant_message(&self) -> (String, Vec<Value>) {
        let mut tool_calls: Vec<(u32, Value)> = self
            .tool_calls
            .values()
            .map(|tc| {
                let mut function = json!({"name": tc.name, "arguments": tc.arguments});
                if tc.custom && !tc.tool_search {
                    function[crate::redact::WRAPPED_INPUT] = Value::Bool(true);
                }
                (
                    tc.output_index,
                    json!({"id": tc.call_id, "type": "function", "function": function}),
                )
            })
            .collect();
        tool_calls.sort_by_key(|(idx, _)| *idx);
        // Each message item is a text of its own.
        let text = self
            .text_done
            .iter()
            .filter_map(|(_, item)| {
                let part = item.pointer("/content/0")?;
                part.get("text").or_else(|| part.get("refusal"))?.as_str()
            })
            .chain([self.text_accum.as_str()])
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        (text, tool_calls.into_iter().map(|(_, v)| v).collect())
    }

    /// The Response object embedded in a lifecycle event. `output` and
    /// `usage` are filled only on a terminal event that reports the
    /// generation (`completed` / `incomplete`); a failed response carries
    /// neither, nor the upstream's own fields: a guardrail trace quotes the
    /// text an output guardrail may just have refused.
    fn response_object(
        &self,
        status: &str,
        with_output_and_usage: bool,
        incomplete_reason: Option<&'static str>,
        error: Option<(&str, &str)>,
    ) -> Value {
        let none = Map::new();
        response_resource(
            &self.reply,
            ResponseState {
                id: &self.response_id,
                created_at: self.created_at,
                model: &self.model_display_name,
                status,
                output: if with_output_and_usage {
                    Value::Array(self.final_output_items())
                } else {
                    json!([])
                },
                usage: if with_output_and_usage {
                    self.usage_value()
                } else {
                    Value::Null
                },
                incomplete_reason,
                error,
                service_tier: self.service_tier.as_deref(),
                provider_fields: if with_output_and_usage {
                    &self.provider_fields
                } else {
                    &none
                },
            },
        )
    }

    fn item_status(&self, output_index: u32) -> &'static str {
        if self.cut_item == Some(output_index) {
            "incomplete"
        } else {
            "completed"
        }
    }

    /// What the open message item's part is.
    fn message_part<'a>(&self, annotations: &'a [Value]) -> MessagePart<'a> {
        if self.text_refusal {
            MessagePart::Refusal
        } else {
            MessagePart::Text(annotations)
        }
    }

    /// Rebuild the completed `output` array from accumulated state.
    fn final_output_items(&self) -> Vec<Value> {
        let mut items: Vec<(u32, Value)> = Vec::new();
        for r in self
            .reasoning_done
            .iter()
            .chain(self.reasoning_open.iter())
            .chain(self.carrier.iter())
        {
            items.push((
                r.output_index,
                reasoning_item_json(
                    &r.item_id,
                    &r.text,
                    r.envelope.as_deref(),
                    self.item_status(r.output_index),
                ),
            ));
        }
        items.extend(self.text_done.iter().cloned());
        if let Some(id) = &self.text_item_id {
            items.push((
                self.text_output_index,
                message_item_json(
                    id,
                    self.message_part(&[]),
                    &self.text_accum,
                    self.item_status(self.text_output_index),
                ),
            ));
        }
        for tc in self.tool_calls.values() {
            let item = tc.done_item(self.item_status(tc.output_index));
            items.push((tc.output_index, item));
        }
        // The late carrier was announced last but went out ahead of the
        // items still open at the close; a client replaying this output must
        // find it there too, ahead of the part of the turn it belongs to.
        let mut keyed: Vec<((u32, u8), Value)> =
            items.into_iter().map(|(idx, v)| ((idx, 1), v)).collect();
        if let Some((item_id, envelope, anchor)) = &self.late_carrier {
            keyed.push((
                (anchor.unwrap_or(u32::MAX), 0),
                reasoning_item_json(item_id, "", Some(envelope), "completed"),
            ));
        }
        keyed.sort_by_key(|(key, _)| *key);
        keyed.into_iter().map(|(_, v)| v).collect()
    }

    /// Translate one chunk into the SSE events to emit (possibly empty).
    pub fn next_events(&mut self, chunk: &ChatChunk) -> Vec<ResponsesSseEvent> {
        if self.finished {
            return Vec::new();
        }
        let trailing_usage = chunk.is_usage_only();
        // A Responses response is one answer.
        let chunk = &*chunk.first_choice_only();
        self.accumulate_usage(chunk);
        if let Some(tier) = chunk.service_tier.as_ref().and_then(|t| t.openai_value()) {
            self.service_tier = Some(tier.to_owned());
        }
        self.provider_fields
            .extend(chunk.provider_fields.response.clone());

        // Terminal status withheld for the trailing usage-only frame:
        // release it once that lands. Post-finish chunks carry no
        // renderable content.
        if let Some(status) = self.pending_status {
            if trailing_usage {
                self.pending_status = None;
                let reason = self.pending_reason.take();
                return vec![self.completed_event(status, reason)];
            }
            return Vec::new();
        }

        let has_content = chunk
            .delta
            .content
            .as_deref()
            .is_some_and(|s| !s.is_empty());
        let refusal = chunk
            .delta
            .extra
            .get("refusal")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let has_tools = chunk
            .delta
            .tool_calls
            .as_ref()
            .is_some_and(|v| !v.is_empty());
        let has_reasoning = chunk
            .delta
            .reasoning_content
            .as_deref()
            .is_some_and(|s| !s.is_empty());
        let has_finish = chunk.finish_reason.is_some();

        let mut events = Vec::new();

        if !self.sent_created
            && (has_content || refusal.is_some() || has_tools || has_reasoning || has_finish)
        {
            self.sent_created = true;
            events.extend(self.opening_events());
        }

        // ── Reasoning ──
        //
        // Emitted before the text/tool blocks below so a chunk carrying both
        // reasoning and content renders the thinking first, then closes the
        // reasoning item and opens the message item after it.
        if has_reasoning {
            let delta = chunk.delta.reasoning_content.clone().unwrap_or_default();
            if self.reasoning_open.is_none() {
                // Reasoning that follows text ends its message item, so the
                // text after it opens a new one and the items keep the
                // order the model produced them in. A held reasoning item
                // goes out first, keeping that order too.
                events.extend(self.release_carrier());
                events.extend(self.close_text());
                let item_id = format!("rs_{}", Uuid::new_v4().simple());
                let output_index = self.next_output_index;
                self.next_output_index += 1;
                self.reasoning_open = Some(ReasoningState {
                    item_id: item_id.clone(),
                    output_index,
                    text: String::new(),
                    envelope: None,
                });
                events.push(self.event(
                    "response.output_item.added",
                    json!({
                        "output_index": output_index,
                        "item": {"type": "reasoning", "id": item_id, "status": "in_progress", "summary": []},
                    }),
                ));
                events.push(self.event(
                    "response.reasoning_summary_part.added",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "summary_index": 0,
                        "part": {"type": "summary_text", "text": ""},
                    }),
                ));
            }
            let (item_id, output_index) = {
                let r = self.reasoning_open.as_mut().expect("just opened");
                r.text.push_str(&delta);
                (r.item_id.clone(), r.output_index)
            };
            events.push(self.event(
                "response.reasoning_summary_text.delta",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "summary_index": 0,
                    "delta": delta,
                }),
            ));
        }

        // Folded after a held item that this chunk's reasoning run releases
        // went out, so that item carries only the state that preceded it.
        for delta in &chunk.delta.reasoning_blocks {
            aisix_gateway::reasoning_state::fold_delta(&mut self.state_items, delta);
        }
        if let Some(annotations) = chunk.delta.extra.get("annotations") {
            self.annotations
                .extend(annotations.as_array().into_iter().flatten().cloned());
        }
        for (key, value) in &chunk.delta.extra {
            if !RENDERED_MESSAGE_FIELDS.contains(&key.as_str()) {
                CarriedFields::merge_streamed(&mut self.state_fields, key, value);
            }
        }

        // The first content or tool-call delta after a reasoning run ends it,
        // so the item that follows opens at the next `output_index`.
        if has_content || refusal.is_some() || has_tools {
            events.extend(self.close_reasoning());
        }

        // ── Text content ──
        let content = chunk.delta.content.as_deref().filter(|s| !s.is_empty());
        for (delta, is_refusal) in [(content, false), (refusal, true)] {
            let Some(delta) = delta else { continue };
            // A refusal is a message item of its own.
            if self.text_refusal != is_refusal {
                events.extend(self.close_text());
                self.text_refusal = is_refusal;
            }
            if self.text_item_id.is_none() {
                let item_id = format!("msg_{}", Uuid::new_v4().simple());
                let output_index = self.next_output_index;
                self.next_output_index += 1;
                self.text_item_id = Some(item_id.clone());
                self.text_output_index = output_index;
                events.push(self.event(
                    "response.output_item.added",
                    json!({
                        "output_index": output_index,
                        "item": {"type": "message", "id": item_id, "status": "in_progress", "role": "assistant", "content": []},
                    }),
                ));
                events.push(self.event(
                    "response.content_part.added",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": self.message_part(&[]).rendered(""),
                    }),
                ));
            }
            let item_id = self.text_item_id.clone().unwrap_or_default();
            let output_index = self.text_output_index;
            self.text_accum.push_str(delta);
            events.push(self.event(
                if is_refusal {
                    "response.refusal.delta"
                } else {
                    "response.output_text.delta"
                },
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "delta": delta,
                }),
            ));
        }

        // ── Tool calls ──
        if let Some(tool_calls) = chunk.delta.tool_calls.as_ref() {
            for tc in tool_calls {
                let oai_index = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0);
                let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let name = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .unwrap_or("");
                let arguments = tc
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(|a| a.as_str())
                    .unwrap_or("");

                if !self.tool_calls.contains_key(&oai_index) {
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    self.tool_calls.insert(
                        oai_index,
                        ToolCallState {
                            item_uuid: Uuid::new_v4().simple().to_string(),
                            call_id: String::new(),
                            name: String::new(),
                            custom: false,
                            tool_search: false,
                            namespace: None,
                            output_index,
                            arguments: String::new(),
                            item_added: false,
                        },
                    );
                }
                let tool_search = self.reply.is_tool_search_call(name);
                let call = self.reply.tool_call(name);
                let custom = call.custom;
                let namespace = call
                    .namespace
                    .map(|namespace| (namespace.to_string(), call.name.to_string()));
                let state = self.tool_calls.get_mut(&oai_index).expect("just inserted");
                if !id.is_empty() {
                    state.call_id = id.to_string();
                }
                if !name.is_empty() {
                    state.name = name.to_string();
                    // Only until the item has been announced: `.added`
                    // carries both the item id and the item type, and both
                    // are derived from this flag. An upstream that splits
                    // `function.name` across chunks overwrites the name on
                    // each one, and letting a later fragment flip the flag
                    // would leave `.done` disagreeing with the `.added`
                    // the client already read.
                    if !state.item_added {
                        state.tool_search = tool_search;
                        state.custom = custom;
                        state.namespace = namespace;
                    }
                }

                // Emit output_item.added once the call id + name are known.
                if !state.item_added && !state.call_id.is_empty() && !state.name.is_empty() {
                    state.item_added = true;
                    let output_index = state.output_index;
                    let item = state.item("", "in_progress");
                    events.push(self.event(
                        "response.output_item.added",
                        json!({"output_index": output_index, "item": item}),
                    ));
                }

                if !arguments.is_empty() {
                    let state = self.tool_calls.get_mut(&oai_index).expect("present");
                    state.arguments.push_str(arguments);
                    // A custom tool's fragments are the function-call
                    // wrapper's JSON, not the freeform input the caller
                    // asked for; they are buffered and emitted as one
                    // unwrapped `custom_tool_call_input.delta` at the close.
                    // Streaming the wrapper through would hand the client
                    // pieces of `{"content":"…"}` under an event type whose
                    // payload is supposed to be the input itself.
                    if state.item_added && !state.custom && !state.tool_search {
                        let (item_id, output_index) = (state.item_id(), state.output_index);
                        events.push(self.event(
                            "response.function_call_arguments.delta",
                            json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "delta": arguments,
                            }),
                        ));
                    }
                }
            }
        }

        // ── Finish ──
        if let Some(fr) = chunk.finish_reason.as_ref() {
            let (status, reason) = responses_status(fr);
            if status != "completed" {
                let open = self.reasoning_open.iter().map(|r| r.output_index);
                let text = self.text_item_id.iter().map(|_| self.text_output_index);
                let calls = self.tool_calls.values().map(|tc| tc.output_index);
                self.cut_item = open.chain(text).chain(calls).max();
            }
            events.extend(self.close_items());
            // Hold response.completed until the trailing usage-only frame or
            // the end of the stream: usage reported up to here is
            // provisional (vLLM's running counts carry no cache hit).
            self.pending_status = Some(status);
            self.pending_reason = reason;
        }

        events
    }

    /// Close the open `reasoning` item, if any: the summary text, then its
    /// part, then the item. Empty when no reasoning item is open, so every
    /// call site can invoke it unconditionally.
    fn close_reasoning(&mut self) -> Vec<ResponsesSseEvent> {
        let Some(r) = self.reasoning_open.take() else {
            return Vec::new();
        };
        let (item_id, output_index, text) = (r.item_id.clone(), r.output_index, r.text.clone());
        // A reasoning item closing with state not yet sent is held open to
        // carry it: more state can still arrive with the answer.
        let hold = self.carrier.is_none() && self.has_state();
        if hold {
            self.carrier = Some(r);
        } else {
            self.reasoning_done.push(r);
        }
        let mut events = vec![
            self.event(
                "response.reasoning_summary_text.done",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "summary_index": 0,
                    "text": text,
                }),
            ),
            self.event(
                "response.reasoning_summary_part.done",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": text},
                }),
            ),
        ];
        if !hold {
            events.push(self.event(
                "response.output_item.done",
                json!({
                    "output_index": output_index,
                    "item": reasoning_item_json(&item_id, &text, None, self.item_status(output_index)),
                }),
            ));
        }
        events
    }

    /// Close the open message item, if any: its annotations, its text, then
    /// its part, then the item. Empty when no message item is open.
    fn close_text(&mut self) -> Vec<ResponsesSseEvent> {
        let Some(item_id) = self.text_item_id.take() else {
            return Vec::new();
        };
        let output_index = self.text_output_index;
        let text = std::mem::take(&mut self.text_accum);
        // An annotation's offsets count the answer's text alone.
        let len = if self.text_refusal {
            0
        } else {
            text.chars().count() as u64
        };
        let base = self.text_done_chars;
        self.cite_closed_text();
        self.text_done_chars += len;
        // One that cites later text waits for the item carrying it.
        let (now, later) = std::mem::take(&mut self.annotations)
            .into_iter()
            .partition(|a| {
                !self.text_refusal
                    && a.pointer("/url_citation/start_index")
                        .and_then(Value::as_u64)
                        .is_none_or(|start| start < base + len)
            });
        self.annotations = later;
        let now: Vec<Value> = now;
        let annotations: Vec<Value> = now
            .iter()
            .filter_map(|a| responses_annotation(a, base, len))
            .collect();
        let mut events: Vec<_> = annotations
            .iter()
            .enumerate()
            .map(|(annotation_index, annotation)| {
                self.event(
                    "response.output_text.annotation.added",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "annotation_index": annotation_index,
                        "annotation": annotation,
                    }),
                )
            })
            .collect();
        let status = self.item_status(output_index);
        let item = message_item_json(&item_id, self.message_part(&annotations), &text, status);
        let mut done = json!({
            "item_id": item_id,
            "output_index": output_index,
            "content_index": 0,
        });
        let event_type = if self.text_refusal {
            done["refusal"] = text.into();
            "response.refusal.done"
        } else {
            done["text"] = text.into();
            "response.output_text.done"
        };
        events.extend([
            self.event(event_type, done),
            self.event(
                "response.content_part.done",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": item["content"][0],
                }),
            ),
            self.event(
                "response.output_item.done",
                json!({"output_index": output_index, "item": item}),
            ),
        ]);
        self.text_done.push((output_index, item));
        events
    }

    /// Move the annotations citing text of an item already closed onto that
    /// item, for the final `output`: its own events are out.
    fn cite_closed_text(&mut self) {
        let closed = self.text_done_chars;
        let start = |a: &Value| a.pointer("/url_citation/start_index")?.as_u64();
        let (late, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut self.annotations)
            .into_iter()
            .partition(|a| start(a).is_some_and(|start| start < closed));
        self.annotations = rest;
        if late.is_empty() {
            return;
        }
        let mut base = 0;
        for (_, item) in &mut self.text_done {
            let part = &mut item["content"][0];
            let text = part.get("text");
            let len = text.and_then(Value::as_str).unwrap_or("").chars().count() as u64;
            if let Some(cited) = part.get_mut("annotations").and_then(Value::as_array_mut) {
                cited.extend(
                    late.iter()
                        .filter_map(|a| responses_annotation(a, base, len)),
                );
            }
            base += len;
        }
    }

    /// Emit the per-item `*.done` closing events for the open text + tool
    /// items. Idempotent: a no-op after the first call, so the finish chunk
    /// and a later `force_finish` (when the completed event was withheld for
    /// usage) don't double-emit the done events.
    fn close_items(&mut self) -> Vec<ResponsesSseEvent> {
        if self.items_closed {
            return Vec::new();
        }
        self.items_closed = true;
        // A stream that ended inside its reasoning run (nothing but thinking,
        // or a truncation) still owes the item's closing events.
        let mut events = self.close_reasoning();
        events.extend(self.release_carrier());
        events.extend(self.late_carrier_events());
        events.extend(self.close_text());
        self.cite_closed_text();
        let pending: Vec<u64> = self
            .tool_calls
            .iter()
            .filter(|(_, s)| s.item_added)
            .map(|(k, _)| *k)
            .collect();
        for k in pending {
            let (item_id, arguments, output_index, custom, tool_search, done_item) = {
                let s = self.tool_calls.get(&k).expect("present");
                (
                    s.item_id(),
                    s.arguments.clone(),
                    s.output_index,
                    s.custom,
                    s.tool_search,
                    s.done_item(self.item_status(s.output_index)),
                )
            };
            if tool_search {
                // A tool search streams no argument events: the item is
                // announced, then done carrying its parsed arguments.
            } else if custom {
                // The buffered fragments become exactly one delta carrying
                // the unwrapped input, then the done event — a custom tool
                // never emits `response.function_call_arguments.*`.
                let input = custom_tool_input(&arguments, self.cut_item == Some(output_index));
                events.push(self.event(
                    "response.custom_tool_call_input.delta",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "delta": input,
                    }),
                ));
                events.push(self.event(
                    "response.custom_tool_call_input.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "input": input,
                    }),
                ));
            } else {
                events.push(self.event(
                    "response.function_call_arguments.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "arguments": arguments,
                    }),
                ));
            }
            events.push(self.event(
                "response.output_item.done",
                json!({"output_index": output_index, "item": done_item}),
            ));
        }
        events
    }

    fn completed_event(&mut self, status: &str, reason: Option<&'static str>) -> ResponsesSseEvent {
        self.finished = true;
        let event_type = if status == "completed" {
            "response.completed"
        } else {
            "response.incomplete"
        };
        let response = self.response_object(status, true, reason, None);
        self.event(event_type, json!({"response": response}))
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Whether any chunk so far carried something a response is made of —
    /// content, reasoning, a tool call, or a finish reason. A stream that
    /// ends before one did produced no response at all: a bare `[DONE]`, or
    /// a usage-only frame, is not an answer.
    pub fn has_output(&self) -> bool {
        self.sent_created
    }

    /// Flush a clean close when the upstream stream ended without a finish
    /// chunk, or while the completed event was withheld for usage. Only for
    /// a stream that produced output (see [`Self::has_output`]); one that
    /// did not has failed rather than finished.
    pub fn force_finish(&mut self) -> Vec<ResponsesSseEvent> {
        if self.finished {
            return Vec::new();
        }
        let status = self.pending_status.take().unwrap_or("completed");
        let reason = self.pending_reason.take();
        let mut events = self.close_items();
        events.push(self.completed_event(status, reason));
        events
    }

    /// The terminal `response.failed` event: the Response object with
    /// `status: "failed"`, the `error` that ended it, no output and no
    /// usage. Whether a terminal event already reached the client is the
    /// relay's call, not this encoder's: under a held-back output
    /// guardrail the encoder has produced `response.completed` long before
    /// anything is released.
    pub fn failed_event(&mut self, code: &str, message: &str) -> ResponsesSseEvent {
        self.finished = true;
        let response = self.response_object("failed", false, None, Some((code, message)));
        self.event("response.failed", json!({"response": response}))
    }
}

/// End-of-stream telemetry captured by [`build_responses_bridge_stream`].
#[derive(Default, Debug)]
pub struct ResponsesStreamCompletion {
    /// `true` once the upstream stream reached EOF, i.e. the response was
    /// received in full. Stays `false` when the consumer went away first —
    /// the generator is then dropped at a suspension point and the tail
    /// never runs — which the telemetry closure reports as `499`.
    pub reached_end: bool,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub reasoning_tokens: u32,
    pub cached_prompt_tokens: u32,
    pub cache_write_tokens: Option<u32>,
    pub modality: aisix_gateway::ModalityTokens,
    pub cache_creation_ttl: aisix_gateway::CacheCreationTtl,
    pub cache_creation_tokens: u32,
    pub cache_read_tokens: u32,
    /// See `aisix_gateway::chat::merge_stream_upstream_total`.
    pub upstream_total_tokens: Option<u32>,
    /// Latest usage frame's value, as in the chat stream.
    pub reasoning_folded_into_completion: u32,
    pub finish_reason: String,
    /// Response object `id` reported by the **bridged upstream** — i.e. the
    /// chat-completion id the provider sent, not the `resp_…` this encoder
    /// mints for the client. The minted one is a gateway value and would be
    /// useless in the provider's console (AISIX-Cloud#1289).
    pub provider_request_id: String,
    /// The model the upstream reported answering with.
    pub provider_model_version: String,
    /// The last tier the upstream reported, in any protocol's vocabulary.
    pub service_tier: Option<String>,
    /// Attempt-scoped time to the upstream's first generated chunk.
    pub upstream_ttft_ms: u32,
    /// Request-scoped time until the caller got its first response bytes.
    /// Trails `upstream_ttft_ms` by any hold-back guardrail scan.
    pub downstream_latency_ms: u32,
    /// Set when an output guardrail blocked the streamed response (a content
    /// block or a fail-closed buffer overflow). The upstream still billed, so
    /// the usage event carries the tokens but is marked blocked — matching
    /// the non-streaming path so the dashboard's Blocked tab + budget ledger
    /// see it.
    pub guardrail_blocked: bool,
    /// The refusal that `guardrail_blocked` records; see
    /// [`crate::attempt::RecordsStreamRefusal`].
    pub(crate) refusal: Option<crate::attempt::StreamRefusal>,
    /// The upstream failure that ended the stream — a mid-stream error, or
    /// a stream that carried no response. The usage event reports it
    /// instead of a `200`.
    pub failure: Option<crate::attempt::StreamFailure>,
    /// Per-detector PII mask counts applied to the held stream at release
    /// (#932). Merged with the input-side counts by the on_complete emit.
    pub redacted_entity_counts: crate::redact::RedactionCounts,
    /// Monitor-mode guardrail observations made by the end-of-stream output
    /// check (AISIX-Cloud#562). Merged with the input-side hits by the
    /// on_complete emit.
    pub monitor_hits: Vec<aisix_core::GuardrailMonitorHit>,
    /// Assembled assistant text for content-capturing exporters
    /// (AISIX-Cloud#947), accumulated across chunks ONLY when an exporter
    /// wants full content (bounded to the capture cap). Empty otherwise.
    /// Read by the on_complete telemetry closure; never reaches the CP sink.
    pub response_text: String,
    /// `response_text` is still withheld from the client, unmasked: a client
    /// that leaves now has received none of it.
    response_text_held: bool,
    /// Set under a window hold, whose `response_text` is what went out plus
    /// the held text masked: a refused stream still reports it.
    pub capture_refused: bool,
    /// Which of the prompt and completion counts a usage frame reported.
    pub usage_reported: aisix_gateway::ReportedCounts,
    /// True when the Drop guard filled any token counter from the local
    /// estimator (AISIX-Cloud#1074).
    pub usage_estimated: bool,
    pub estimated_counts: aisix_obs::EstimatedCounts,
    /// Generated output (content + reasoning + tool-call text) accumulated
    /// for the token-estimation fallback (AISIX-Cloud#1074). Always on,
    /// bounded to `token_estimate::OUTPUT_ACCUMULATION_CAP`; never leaves
    /// the process.
    est_output_text: String,
}

impl crate::attempt::RecordsStreamRefusal for ResponsesStreamCompletion {
    fn refusal_slots(&mut self) -> (&mut bool, &mut Option<crate::attempt::StreamRefusal>) {
        (&mut self.guardrail_blocked, &mut self.refusal)
    }
}

struct CompleteOnDrop<F: FnOnce(ResponsesStreamCompletion)> {
    slot: Option<(F, ResponsesStreamCompletion)>,
    /// Token-estimation fallback (AISIX-Cloud#1074); fills counters the
    /// upstream never reported before `on_complete` runs.
    estimate: crate::token_estimate::StreamEstimate,
}

/// What the bridged stream's estimate counts.
fn bridged_responses_estimate_inputs(
    comp: &ResponsesStreamCompletion,
) -> crate::token_estimate::EstimateInputs<'_> {
    crate::token_estimate::EstimateInputs {
        upstream_prompt: comp.usage_reported.prompt_tokens(comp.prompt_tokens),
        upstream_completion: comp
            .usage_reported
            .completion_tokens(comp.completion_tokens),
        output: Some(comp.est_output_text.as_str()),
        // The output buffer only grows: its length identifies it.
        output_revision: 0,
    }
}

impl<F: FnOnce(ResponsesStreamCompletion)> CompleteOnDrop<F> {
    fn comp(&mut self) -> &mut ResponsesStreamCompletion {
        &mut self
            .slot
            .as_mut()
            .expect("stream completion guard accessed after drop")
            .1
    }

    /// Count the estimate ahead (see
    /// [`crate::token_estimate::StreamEstimate`]) before the terminal event
    /// is released, so a client that closes on it leaves Drop a finished
    /// count.
    async fn count_ahead(&mut self) {
        if let Some((_, comp)) = &self.slot {
            self.estimate
                .count_ahead(bridged_responses_estimate_inputs(comp))
                .await;
        }
    }

    /// The estimate counted ahead, left for [`Self::fill_estimate`]; `None`
    /// when nothing was estimated.
    async fn counted_ahead(&mut self) -> Option<crate::token_estimate::Filled> {
        let (_, comp) = self.slot.as_ref()?;
        self.estimate
            .counted_ahead(bridged_responses_estimate_inputs(comp))
            .await
            .filter(|filled| filled.estimated)
    }

    /// Fill the counters the upstream never reported, once.
    fn fill_estimate(&mut self) -> Option<crate::token_estimate::Filled> {
        let (_, comp) = self.slot.as_ref()?;
        self.estimate.fill(bridged_responses_estimate_inputs(comp))
    }
}

impl<F: FnOnce(ResponsesStreamCompletion)> Drop for CompleteOnDrop<F> {
    fn drop(&mut self) {
        if let Some((f, mut comp)) = self.slot.take() {
            if comp.response_text_held {
                comp.response_text.clear();
            }
            // The client left before anything reached it: no completion
            // crossed the wire (#419 parity).
            if !comp.reached_end
                && comp.downstream_latency_ms == 0
                && !comp.guardrail_blocked
                && comp.failure.is_none()
            {
                comp.completion_tokens = 0;
                comp.usage_reported.completion = false;
                comp.reasoning_tokens = 0;
                comp.upstream_total_tokens = None;
                comp.est_output_text.clear();
            }
            // Token-estimation fallback (AISIX-Cloud#1074): fill the
            // counters the upstream never reported from the request +
            // the accumulated output text.
            let filled = self.estimate.fill(bridged_responses_estimate_inputs(&comp));
            if let Some(filled) = filled.filter(|filled| filled.estimated) {
                comp.prompt_tokens = filled.prompt_tokens;
                comp.completion_tokens = filled.completion_tokens;
                comp.usage_estimated = true;
                comp.estimated_counts = filled.counts;
            }
            f(comp);
        }
    }
}

/// Wrap a bridge [`ChatChunkStream`] as a Responses-API SSE body, encoding
/// each chunk via [`ResponsesSseEncoder`]. An end-of-stream telemetry
/// callback fires from a Drop guard (so it runs on normal end and on client
/// disconnect).
///
/// When `output_guardrail` is `Some` and `hold_back` is true (the chain's
/// resolved streaming policy holds back — any block-capable output chain),
/// the encoded SSE is **held back** and released only after the assembled
/// assistant output passes the scan — mirroring the verbatim `/v1/responses`
/// path's secure BufferFull default (#719), so a configured output block
/// can't be bypassed by streaming a non-OpenAI model. The scan reads the
/// fully-reassembled text + tool calls (not raw deltas), and the held content
/// is capped at `max_buffer_bytes` (#513): past it the stream fails closed,
/// or — with `on_exceeded_fail_open` — the held events are released unscanned
/// and the rest streams live without an output scan. When `hold_back` is false
/// (EndOfStreamCheck — a monitor-only chain, which can never block), the
/// bytes forward live and the same end-of-stream scan runs for observation
/// only (AISIX-Cloud#1010). With no output guardrail the bytes forward live
/// unscanned.
#[allow(clippy::too_many_arguments)]
pub fn build_responses_bridge_stream(
    upstream: ChatChunkStream,
    encoder: ResponsesSseEncoder,
    // Request clock — what the CALLER waited for.
    started: Instant,
    // Attempt clock — how the UPSTREAM behaved on this call.
    attempt_started: Instant,
    output_guardrail: Option<Arc<aisix_guardrails::GuardrailChain>>,
    hold_back: bool,
    max_buffer_bytes: usize,
    on_exceeded_fail_open: bool,
    model_label: String,
    // Largest content cap any content-capturing exporter wants
    // (AISIX-Cloud#947); `None` skips response-text accumulation entirely.
    content_cap: Option<u32>,
    // Token-estimation fallback context (AISIX-Cloud#1074); see
    // `CompleteOnDrop::estimator`.
    estimator: Option<crate::token_estimate::Estimator>,
    on_complete: impl FnOnce(ResponsesStreamCompletion) + Send + 'static,
) -> axum::body::Body {
    use futures::StreamExt;

    let mut encoder = encoder;
    // A window policy holds the chunks before they are encoded and releases
    // them window by window (`crate::chunk_window`); the other hold-back
    // policies hold the encoded events until the end-of-stream scan.
    let stream_policy = output_guardrail
        .as_deref()
        .map(aisix_guardrails::Guardrail::stream_output_policy)
        .unwrap_or_default();
    let mut window = output_guardrail
        .as_ref()
        .filter(|_| hold_back)
        .and_then(|chain| {
            let chain: Arc<dyn aisix_guardrails::Guardrail> = chain.clone();
            crate::chunk_window::ChunkWindow::new(&chain, &stream_policy)
        });
    let windowed = window.is_some();
    // Masks the content capture's held text; records nothing on the request.
    let capture_chain = output_guardrail
        .as_ref()
        .filter(|_| content_cap.is_some())
        .map(|chain| chain.without_audit());
    let stream = async_stream::stream! {
        let mut guard = CompleteOnDrop {
            slot: Some((on_complete, ResponsesStreamCompletion::default())),
            estimate: crate::token_estimate::StreamEstimate::new(estimator),
        };
        // Whether any event has left for the client yet; a failure that
        // would be the first one opens the stream itself.
        let mut sent_downstream = false;
        // Stamped on the first bytes that actually leave for the client —
        // under hold-back that is the release, not the upstream chunk.
        macro_rules! downstream_mark {
            () => {
                // Dead after the final release, which no failure follows.
                #[allow(unused_assignments)]
                {
                    sent_downstream = true;
                }
                if guard.comp().downstream_latency_ms == 0 {
                    guard.comp().downstream_latency_ms =
                        crate::attempt::measured_ms(started.elapsed());
                }
            };
        }
        let mut upstream = crate::answer_finish::complete_chunks(
            upstream,
            crate::answer_finish::AnswerFinish::single(&model_label),
        );
        let mut first_chunk_seen = false;
        let mut buffering = output_guardrail.is_some() && hold_back && !windowed;
        guard.comp().capture_refused = windowed;
        // Under a window: the chunks it holds, and the tool-call text every
        // window scans whole, bounded by the policy's cap.
        let mut held_chunks: Vec<ChatChunk> = Vec::new();
        let mut tool_text = crate::sse_window::ScanText::default();
        let mut tool_text_cap = window.as_ref().and(stream_policy.hold_cap());
        let mut tool_text_overflowed = false;
        // Held SSE events when an output guardrail is attached; empty (and
        // unused) on the live-forward path.
        let mut held: Vec<bytes::Bytes> = Vec::new();
        let mut held_bytes = crate::held_content::HeldBytes::default();
        // What `held` holds (#513): content, which `max_buffer_bytes` caps,
        // and the raw bytes it bounds too.
        let mut held_content = crate::held_content::HeldBuffer::default();
        // The cap was hit under a fail-closed policy.
        let mut overflowed = false;
        // The cap was hit under `on_buffer_exceeded: fail_open`: the held
        // events went out unscanned and the rest of the response streams
        // live, with no output scan.
        let mut released = false;
        // A whole-response hold that stops on a refusal or an upstream error
        // exports what it held as the chain's local rules mask it. Text a
        // member outside the gateway masks may not have been to it yet, so it
        // stays out.
        macro_rules! mask_held_capture {
            () => {
                if let (true, Some(chain)) = (guard.comp().response_text_held, capture_chain.as_ref()) {
                    if !chain.masks_output_remotely() {
                        let comp = guard.comp();
                        crate::redact::redact_captured_output(chain, &mut comp.response_text);
                        comp.response_text_held = false;
                    }
                }
            };
        }
        'relay: while let Some(item) = upstream.next().await {
            match item {
                Ok(chunk) => {
                    // First upstream chunk of ANY type stops the TTFT clock —
                    // the industry convention (LiteLLM, caller-side gateways),
                    // so the figure matches external observers
                    // (AISIX-Cloud#1225).
                    if !first_chunk_seen {
                        first_chunk_seen = true;
                        guard.comp().upstream_ttft_ms =
                            crate::attempt::measured_ms(attempt_started.elapsed());
                            crate::attribution::note_upstream_first_frame();
                    }
                    {
                        let comp = guard.comp();
                        if !chunk.id.is_empty() {
                            comp.provider_request_id =
                                crate::usage_attr::sanitize_provider_response_id(&chunk.id);
                        }
                        if !chunk.model.is_empty() {
                            comp.provider_model_version.clone_from(&chunk.model);
                        }
                        if let Some(tier) = &chunk.service_tier {
                            comp.service_tier = Some(tier.as_str().to_owned());
                        }
                        if let Some(fr) = chunk.finish_reason.as_ref() {
                            comp.finish_reason = finish_reason_label(fr);
                        }
                        // Content capture (AISIX-Cloud#947): assemble the
                        // assistant text for the observability fan-out,
                        // bounded to the cap so a long stream can't grow the
                        // buffer without limit. Only when an exporter wants
                        // full content — mirrors chat.rs's stream capture.
                        // Under a window the capture reads what goes out.
                        if let (Some(cap), false) = (content_cap, windowed) {
                            crate::chunk_window::push_captured(&mut comp.response_text, &chunk, cap as usize);
                            comp.response_text_held = buffering;
                        }
                        // Token-estimation accumulator (AISIX-Cloud#1074):
                        // all generated output, always on (whether the
                        // fallback is needed is only known at end-of-stream),
                        // bounded.
                        {
                            use crate::token_estimate::push_capped;
                            if let Some(text) = chunk.delta.content.as_deref() {
                                push_capped(&mut comp.est_output_text, text);
                            }
                            if let Some(text) = chunk.delta.extra.get("refusal").and_then(Value::as_str) {
                                push_capped(&mut comp.est_output_text, text);
                            }
                            if let Some(text) = chunk.delta.reasoning_content.as_deref() {
                                push_capped(&mut comp.est_output_text, text);
                            }
                            for tc in chunk.delta.tool_calls.iter().flatten() {
                                for text in crate::token_estimate::tool_call_texts(tc) {
                                    push_capped(&mut comp.est_output_text, text);
                                }
                            }
                        }
                        if let Some(u) = chunk.usage.as_ref().or(chunk.accounting_usage.as_ref()) {
                            comp.prompt_tokens = comp.prompt_tokens.max(u.prompt_tokens);
                            comp.completion_tokens = comp.completion_tokens.max(u.completion_tokens);
                            comp.usage_reported = comp.usage_reported.or(u.reported);
                            comp.reasoning_tokens = comp.reasoning_tokens.max(u.reasoning_tokens);
                            comp.cached_prompt_tokens = comp.cached_prompt_tokens.max(u.cached_prompt_tokens);
                            comp.cache_write_tokens = comp.cache_write_tokens.max(u.cache_write_tokens);
                            comp.modality = comp.modality.max_fieldwise(&u.modality);
                            comp.cache_creation_ttl = comp.cache_creation_ttl.max_fieldwise(&u.cache_creation_ttl);
                            comp.cache_creation_tokens = comp.cache_creation_tokens.max(u.cache_creation_tokens);
                            comp.cache_read_tokens = comp.cache_read_tokens.max(u.cache_read_tokens);
                            aisix_gateway::chat::merge_stream_upstream_total(
                                &mut comp.upstream_total_tokens,
                                u.upstream_total_tokens,
                            );
                            comp.reasoning_folded_into_completion = u.reasoning_folded_into_completion;
                        }
                    }
                    // Window hold: the chunk waits until its window scans
                    // clean; reasoning goes out as it arrives.
                    let mut release: Vec<ChatChunk> = Vec::new();
                    let mut window_end = None;
                    let mut chunk = chunk;
                    if let Some(chain) = output_guardrail.as_ref().filter(|_| (windowed || buffering) && !released) {
                        crate::redact::redact_chunk_fields(
                            chain.as_ref(),
                            &mut chunk,
                            &mut guard.comp().redacted_entity_counts,
                        );
                    }
                    match window.as_mut().filter(|_| !released) {
                        None => release.push(chunk),
                        Some(w) => {
                            encoder.mark_custom_calls(&mut chunk);
                            w.push_text(&chunk);
                            if let (Some(tcs), false) = (chunk.delta.tool_calls.as_ref(), tool_text_overflowed) {
                                crate::chunk_window::push_tool_call_text(&mut tool_text, tcs);
                                tool_text_overflowed =
                                    tool_text_cap.is_some_and(|(cap, _)| tool_text.len() > cap);
                            }
                            // The tool-call text just outgrew the window's cap.
                            if let (Some((max, fail_open)), true) = (tool_text_cap, tool_text_overflowed) {
                                if !fail_open {
                                    window_end = Some(crate::chunk_window::WindowStep::OverCap {
                                        max_buffer_bytes: max,
                                        fail_open,
                                    });
                                } else {
                                    if let Some(chain) = output_guardrail.as_ref() {
                                        crate::guardrail_stream::release_output_buffer_unscanned(chain.as_ref());
                                    }
                                    tool_text_cap = None;
                                }
                            }
                            if window_end.is_some() {
                                // Refused below; the chunk never goes out.
                            } else if w.passes(&held_chunks, &chunk) {
                                release.push(chunk);
                            } else {
                                held_bytes.add(crate::held_content::chat_chunk_raw(&chunk));
                                let model = model_label.clone();
                                let synth = move |text: String| ChatResponse { provider_fields: Default::default(),
                                    logprobs: None,
                                    more_choices: Vec::new(),
                                    id: String::new(),
                                    model: model.clone(),
                                    message: aisix_gateway::ChatMessage::assistant(text),
                                    finish_reason: FinishReason::Stop,
                                    usage: UsageStats::new(0, 0),
                                    service_tier: None,
                                };
                                // The chain's audit log records a bypass.
                                let mut bypass = String::new();
                                let mut counts = crate::redact::RedactionCounts::new();
                                let mut hits = Vec::new();
                                let step = w
                                    .hold(&mut held_chunks, chunk, |stopped| crate::chunk_window::window_tool_scan(stopped, tool_text.len(), || tool_text.text().into_owned(), || tool_text.window_scan()), tool_text.len(), |stopped| crate::chunk_window::streaming_calls(&tool_text, stopped), crate::chunk_window::ToolTextCut { cap: &mut tool_text_cap, stopped: &mut tool_text_overflowed }, synth, &mut counts, &mut hits, &mut bypass)
                                    .await;
                                {
                                    let comp = guard.comp();
                                    comp.monitor_hits.extend(hits);
                                    crate::redact::merge_counts(&mut comp.redacted_entity_counts, counts);
                                }
                                match step {
                                    crate::chunk_window::WindowStep::Held => {}
                                    crate::chunk_window::WindowStep::Released(chunks) => {
                                        release = chunks;
                                    }
                                    end => window_end = Some(end),
                                }
                                held_bytes.set(w.held_raw());
                            }
                        }
                    }
                    match window_end {
                        None => {}
                        Some(crate::chunk_window::WindowStep::OverCap { fail_open: true, .. }) => {
                            // `on_buffer_exceeded: fail_open`: what is held
                            // goes out unscanned, with the masks a window
                            // member already decided for it, and the rest
                            // streams live.
                            released = true;
                            if let Some(w) = window.as_mut() {
                                let counts = w.held_rewrites(&mut held_chunks);
                                crate::redact::merge_counts(&mut guard.comp().redacted_entity_counts, counts);
                            }
                            if let Some(chain) = output_guardrail.as_ref() {
                                crate::guardrail_stream::release_output_buffer_unscanned(chain.as_ref());
                            }
                            release.append(&mut held_chunks);
                            held_bytes.clear();
                        }
                        Some(crate::chunk_window::WindowStep::OverCap { .. }) => {
                            overflowed = true;
                            break 'relay;
                        }
                        Some(crate::chunk_window::WindowStep::Blocked { reason, guardrail_name, unavailable }) => {
                            tracing::warn!(
                                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                                guardrail_hook = "output",
                                model = %model_label,
                                reason = %reason,
                                "guardrail blocked streaming /v1/responses (cross-provider) response (window)",
                            );
                            guard.comp().record_refusal(guardrail_name.as_deref(), unavailable.as_deref());
                            if let (Some(w), Some(chain), Some(cap)) = (window.as_mut(), capture_chain.as_ref(), content_cap) {
                                w.held_rewrites(&mut held_chunks);
                                crate::chunk_window::capture_held(&mut guard.comp().response_text, &held_chunks, chain, cap as usize);
                            }
                            guard.count_ahead().await;
                            yield Ok(guardrail_failure_frames(
                                &mut encoder,
                                sent_downstream,
                                false,
                                guardrail_name.as_deref(),
                                unavailable.as_deref(),
                            ));
                            return;
                        }
                        Some(_) => {}
                    }
                    for chunk in release {
                        if buffering {
                            held_content.hold(crate::held_content::chat_delta(&chunk.delta), 0);
                        }
                        if let (true, Some(cap)) = (windowed, content_cap) {
                            crate::chunk_window::push_captured(&mut guard.comp().response_text, &chunk, cap as usize);
                        }
                    let mut events = encoder.next_events(&chunk);
                    if encoder.is_finished() {
                        // The terminal event this chunk produced reports the
                        // usage the record gets, estimate included.
                        if let Some(filled) = guard.counted_ahead().await {
                            encoder.estimate_into_terminal(&mut events, &filled);
                        }
                    }
                    for ev in events {
                        let b = bytes::Bytes::from(ev.to_sse_string());
                        if buffering {
                            held_content.hold(0, b.len());
                            held_bytes.add(b.len());
                            held.push(b);
                        } else {
                            downstream_mark!();
                            yield Ok::<_, std::io::Error>(b);
                        }
                    }
                    if buffering && held_content.exceeds(max_buffer_bytes) {
                        if !on_exceeded_fail_open {
                            overflowed = true;
                            break 'relay;
                        }
                        // `on_buffer_exceeded: fail_open`: release what is
                        // held unscanned and unmasked, then stream the rest.
                        buffering = false;
                        released = true;
                        guard.comp().response_text_held = false;
                        if let Some(chain) = output_guardrail.as_ref() {
                            crate::guardrail_stream::release_output_buffer_unscanned(chain.as_ref());
                        }
                        for b in held.drain(..) {
                            downstream_mark!();
                            yield Ok(b);
                        }
                        held_bytes.clear();
                    }
                    if encoder.is_finished() {
                        break 'relay;
                    }
                    }
                }
                Err(e) => {
                    let message = e.stream_frame_message();
                    crate::attempt::StreamFailure::record(&mut guard.comp().failure, &e);
                    mask_held_capture!();
                    if let (Some(w), Some(chain), Some(cap)) = (window.as_mut(), capture_chain.as_ref(), content_cap) {
                        w.held_rewrites(&mut held_chunks);
                        crate::chunk_window::capture_held(&mut guard.comp().response_text, &held_chunks, chain, cap as usize);
                    }
                    // The loop stops at the terminal event, so none went out.
                    guard.count_ahead().await;
                    yield Ok(failure_frames(
                        &mut encoder,
                        sent_downstream,
                        false,
                        e.error_type(),
                        upstream_failed_code(&e),
                        &message,
                    ));
                    return;
                }
            }
        }
        crate::attribution::note_upstream_stream_ended();
        // The answer is over; what trails it is read off so the connection
        // goes back to the pool.
        if encoder.is_finished() {
            aisix_gateway::read_out(upstream);
        }

        // Window hold, end of stream: each member scans what it has not,
        // the segment pass masks the held chunks as the hold-back release
        // does, and what passes goes out before the closing events.
        if let (Some(w), Some(chain), false, false) =
            (window.as_mut(), output_guardrail.as_ref(), overflowed, released)
        {
            // Delivered unless chunks are still held back.
            guard.comp().reached_end = held_chunks.is_empty();
            let counts = w.held_rewrites(&mut held_chunks);
            crate::redact::merge_counts(&mut guard.comp().redacted_entity_counts, counts);
            let synth = |text: String| ChatResponse { provider_fields: Default::default(),
                logprobs: None,
                more_choices: Vec::new(),
                id: String::new(),
                model: model_label.clone(),
                message: aisix_gateway::ChatMessage::assistant(text),
                finish_reason: FinishReason::Stop,
                usage: UsageStats::new(0, 0),
                service_tier: None,
            };
            let rest = w.scan_rest(&tool_text.text(), &synth).await;
            if rest.is_some() || crate::chunk_window::holds_text(&held_chunks) {
                let (verdict, hits) =
                    rest.unwrap_or((aisix_guardrails::GuardrailVerdict::Allow, Vec::new()));
                guard.comp().monitor_hits.extend(hits);
                let mut seg_counts = crate::redact::RedactionCounts::new();
                let mut seg_hits = Vec::new();
                let verdict = crate::redact::moderate_body(
                    chain.as_ref(),
                    crate::redact::Direction::Output,
                    None,
                    verdict,
                    &mut seg_counts,
                    &mut seg_hits,
                    |g| crate::redact::redact_chat_chunks(g, &mut held_chunks),
                )
                .await;
                {
                    let comp = guard.comp();
                    comp.monitor_hits.extend(seg_hits);
                    crate::redact::merge_counts(&mut comp.redacted_entity_counts, seg_counts);
                }
                if let aisix_guardrails::GuardrailVerdict::Block {
                    reason,
                    guardrail_name,
                    unavailable,
                } = verdict
                {
                    tracing::warn!(
                        guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                        guardrail_hook = "output",
                        model = %model_label,
                        reason = %reason,
                        "guardrail blocked streaming /v1/responses (cross-provider) response",
                    );
                    guard.comp().record_refusal(guardrail_name.as_deref(), unavailable.as_deref());
                    if let (Some(chain), Some(cap)) = (capture_chain.as_ref(), content_cap) {
                        crate::chunk_window::capture_held(&mut guard.comp().response_text, &held_chunks, chain, cap as usize);
                    }
                    guard.count_ahead().await;
                    yield Ok(guardrail_failure_frames(
                        &mut encoder,
                        sent_downstream,
                        false,
                        guardrail_name.as_deref(),
                        unavailable.as_deref(),
                    ));
                    return;
                }
            }
            let counts = crate::redact::redact_chat_chunks(chain.as_ref(), &mut held_chunks);
            crate::redact::merge_counts(&mut guard.comp().redacted_entity_counts, counts);
            for chunk in held_chunks.drain(..) {
                if let Some(cap) = content_cap {
                    crate::chunk_window::push_captured(&mut guard.comp().response_text, &chunk, cap as usize);
                }
                let mut events = encoder.next_events(&chunk);
                if encoder.is_finished() {
                    if let Some(filled) = guard.counted_ahead().await {
                        encoder.estimate_into_terminal(&mut events, &filled);
                    }
                    guard.comp().reached_end = true;
                }
                for ev in events {
                    downstream_mark!();
                    yield Ok(bytes::Bytes::from(ev.to_sse_string()));
                }
                if encoder.is_finished() {
                    break;
                }
            }
            guard.comp().reached_end = true;
        }
        // A fail-closed window cap: what it held goes to the capture masked.
        if let (true, Some(w), Some(chain), Some(cap)) =
            (overflowed, window.as_mut(), capture_chain.as_ref(), content_cap)
        {
            w.held_rewrites(&mut held_chunks);
            crate::chunk_window::capture_held(&mut guard.comp().response_text, &held_chunks, chain, cap as usize);
        }
        // The upstream closed a stream that never carried a single piece of
        // a response. Completing it would hand the caller an empty answer
        // as a success; failing it with a retryable code lets the client
        // retry the turn. Accounted exactly like a mid-stream upstream
        // failure: the usage record comes from the Drop guard.
        if !encoder.is_finished() && !encoder.has_output() && !overflowed {
            tracing::warn!(
                model = %model_label,
                "streaming /v1/responses (cross-provider) upstream returned an empty stream",
            );
            // Recorded as what the same empty stream is before the headers
            // go out — an aborted stream — with its own message.
            guard.comp().failure = Some(crate::attempt::StreamFailure {
                error_message: EMPTY_STREAM_MESSAGE.to_string(),
                ..crate::attempt::StreamFailure::from_bridge(
                    &aisix_gateway::BridgeError::StreamAborted,
                )
            });
            guard.count_ahead().await;
            yield Ok(failure_frames(
                &mut encoder,
                sent_downstream,
                false,
                EMPTY_STREAM_CODE,
                EMPTY_STREAM_CODE,
                EMPTY_STREAM_MESSAGE,
            ));
            return;
        }
        // A terminal event the encoder already sent live ended the response;
        // record that before the count below, which a client closing on that
        // event can cut short.
        if encoder.is_finished() && !buffering {
            guard.comp().reached_end = true;
        }
        // A fail-closed overflow in the loop already decided this response's
        // outcome; record the refusal before the count, for the same reason.
        let overflow_recorded = match output_guardrail.as_ref() {
            Some(chain) if overflowed && !released => {
                guard.comp().record_refusal(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED));
                aisix_guardrails::Guardrail::record_output_buffer_exceeded(chain.as_ref());
                true
            }
            _ => false,
        };
        // Token-estimation fallback (AISIX-Cloud#1074), run HERE rather than
        // from the Drop guard below: the terminal `response.completed` this
        // relay is about to synthesize carries the client-visible usage, and
        // it must be the same number the usage record gets — a client told
        // `output_tokens: 0` for a response it can see the text of has no way
        // to reconcile that with the dashboard. The guard keeps its own copy
        // of this fill for the stream a consumer abandoned before EOF, where
        // no terminal event is emitted at all.
        //
        // Counted ahead first, so a consumer that leaves during the count
        // still gets its record filled by the guard.
        guard.count_ahead().await;
        if let Some(filled) = guard.fill_estimate().filter(|filled| filled.estimated) {
            let comp = guard.comp();
            comp.prompt_tokens = filled.prompt_tokens;
            comp.completion_tokens = filled.completion_tokens;
            comp.usage_estimated = true;
            comp.estimated_counts = filled.counts;
            encoder.set_estimated_usage(&filled);
        }

        if !overflowed && !encoder.is_finished() {
            for ev in encoder.force_finish() {
                let b = bytes::Bytes::from(ev.to_sse_string());
                if buffering {
                    held_content.hold(0, b.len());
                    held_bytes.add(b.len());
                    held.push(b);
                } else {
                    downstream_mark!();
                    yield Ok(b);
                }
            }
            // The closing events are held like any others, under the same
            // cap: the terminal response repeats the request echo and the
            // whole output.
            if buffering && held_content.exceeds(max_buffer_bytes) {
                if on_exceeded_fail_open {
                    released = true;
                    guard.comp().response_text_held = false;
                    if let Some(chain) = output_guardrail.as_ref() {
                        crate::guardrail_stream::release_output_buffer_unscanned(chain.as_ref());
                    }
                    for b in held.drain(..) {
                        downstream_mark!();
                        yield Ok(b);
                    }
                    held_bytes.clear();
                } else {
                    overflowed = true;
                }
            }
        }

        // Upstream EOF: the response is delivered unless it is still held
        // back. Record it before the guardrail work below, which awaits a
        // remote provider and is a routine drop point for clients that close
        // on the terminal frame.
        guard.comp().reached_end = !buffering || released;

        // No output-hook guardrail, or its cap was exceeded under fail-open:
        // nothing to scan.
        let Some(chain) = output_guardrail.as_ref() else { return; };
        // A window hold scanned as it released.
        if released || (windowed && !overflowed) {
            return;
        }

        // Buffer overflow (hold-back mode only): an output guardrail must
        // not release content it couldn't fully buffer to scan — fail
        // closed (#719).
        if overflowed {
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::output_buffer_owner(chain.as_ref()),
                guardrail_hook = "output",
                model = %model_label,
                max_buffer_bytes,
                "streaming /v1/responses (cross-provider) output exceeded buffer cap; failing closed",
            );
            if !overflow_recorded {
                guard.comp().record_refusal(None, Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED));
                aisix_guardrails::Guardrail::record_output_buffer_exceeded(chain.as_ref());
            }
            mask_held_capture!();
            yield Ok(guardrail_failure_frames(
                &mut encoder,
                sent_downstream,
                // Only a held-back stream can overflow: nothing was sent.
                false,
                None,
                Some(crate::error::TAG_OUTPUT_BUFFER_EXCEEDED),
            ));
            return;
        }

        // End-of-stream output guardrail (#719): scan the fully-reassembled
        // assistant output (canonical tool calls, so a literal split across
        // argument deltas can't slip through), then release or block. On the
        // live-forward path (EndOfStreamCheck — monitor-only chain,
        // AISIX-Cloud#1010) the same scan runs for observation: the bytes are
        // already on the wire, so a Block is signalled with a trailing error
        // frame rather than withheld bytes, mirroring the chat surface's
        // EndOfStreamCheck behavior.
        let (text, tool_calls) = encoder.assembled_assistant_message();
        // Consulted with no text as well: a `custom` row decides for itself.
        let mut message = aisix_gateway::ChatMessage::assistant(text);
        if !tool_calls.is_empty() {
            message.extra.insert("tool_calls".to_string(), Value::Array(tool_calls));
        }
        let synth = ChatResponse { provider_fields: Default::default(), logprobs: None, more_choices: Vec::new(),
            id: String::new(),
            model: model_label.clone(),
            message,
            finish_reason: FinishReason::Stop,
            usage: UsageStats::new(0, 0),
            service_tier: None,
        };
        let (verdict, hits) =
            aisix_guardrails::Guardrail::check_output_non_segment_observed(
                chain.as_ref(),
                &synth,
            )
            .await;
        guard.comp().monitor_hits.extend(hits);
        // Segment pass over the held SSE frames: one Bedrock call; an
        // ANONYMIZE disposition rewrites the held bytes (#932 bedrock
        // follow-up).
        let mut seg_counts = crate::redact::RedactionCounts::new();
        let mut seg_hits = Vec::new();
        let mut joined: Vec<u8> = Vec::with_capacity(held.iter().map(bytes::Bytes::len).sum());
        for b in &held {
            joined.extend_from_slice(b);
        }
        let mut seg_rewrote = false;
        // Live-forward has no held frames to walk: the assembled message is
        // judged the way the buffered walk would split it — the text, and
        // each tool call's arguments — not the flattened text (#1027).
        let live_segments = (!buffering).then(|| {
            let mut probe = synth.clone();
            crate::redact::collect_segments(|g| {
                let _ = crate::redact::redact_chat_response(g, &mut probe);
            })
        });
        let verdict = crate::redact::moderate_body_local_given(
            chain.as_ref(),
            crate::redact::Direction::Output,
            None,
            verdict,
            &mut seg_counts,
            &mut seg_hits,
            live_segments,
            |g| match crate::redact::redact_responses_sse(g, &joined) {
                Some((rewritten, counts)) => {
                    joined = rewritten;
                    seg_rewrote = true;
                    counts
                }
                None => crate::redact::RedactionCounts::new(),
            },
        )
        .await;
        guard.comp().monitor_hits.extend(seg_hits);
        // Only the hold-back walk rewrites wire bytes; the live walk is
        // read-only. Not read off the counts: a service may rewrite without
        // naming anything.
        if seg_rewrote {
            // Bedrock masked the held bytes — rebuild the content-
            // capture accumulator from the masked text channels,
            // keeping the original soft cap (#932 × AISIX-Cloud#947).
            if let Some(cap) = content_cap {
                let mut rebuilt = crate::redact::responses_sse_text(&joined);
                let mut cut = (cap as usize).min(rebuilt.len());
                while cut < rebuilt.len() && !rebuilt.is_char_boundary(cut) {
                    cut += 1;
                }
                rebuilt.truncate(cut);
                guard.comp().response_text = rebuilt;
            }
            crate::redact::merge_counts(
                &mut guard.comp().redacted_entity_counts,
                seg_counts,
            );
        }
        if let aisix_guardrails::GuardrailVerdict::Block {
            reason,
            guardrail_name,
            unavailable,
        } = verdict {
            tracing::warn!(
                guardrail_name = crate::guardrail_stream::guardrail_name_field(guardrail_name.as_deref()),
                guardrail_hook = "output",
                model = %model_label,
                reason = %reason,
                "guardrail blocked streaming /v1/responses (cross-provider) response",
            );
            guard.comp().record_refusal(guardrail_name.as_deref(), unavailable.as_deref());
            mask_held_capture!();
            // On the live-forward path the terminal event is already on
            // the wire; the error frame is all that can follow it.
            let terminal_sent = !buffering && encoder.is_finished();
            yield Ok(guardrail_failure_frames(
                &mut encoder,
                sent_downstream,
                terminal_sent,
                guardrail_name.as_deref(),
                unavailable.as_deref(),
            ));
            return;
        }
        guard.comp().response_text_held = false;
        if seg_rewrote {
            held = vec![bytes::Bytes::from(joined)];
        }
        // Passed (#932): mask the held SSE frames (channel reassembly)
        // before release, then hand them to the client.
        if !held.is_empty() && aisix_guardrails::Guardrail::redacts_output(chain.as_ref()) {
            let mut joined: Vec<u8> = Vec::with_capacity(held.iter().map(bytes::Bytes::len).sum());
            for b in &held {
                joined.extend_from_slice(b);
            }
            if let Some((rewritten, counts)) =
                crate::redact::redact_responses_sse(chain.as_ref(), &joined)
            {
                // The wire bytes were masked — mask the content-capture
                // accumulator too, or the exported content would carry
                // PII the client never saw (#932 × AISIX-Cloud#947).
                if let Some(chain) = capture_chain.as_ref() {
                    crate::redact::redact_captured_output(
                        chain,
                        &mut guard.comp().response_text,
                    );
                }
                crate::redact::merge_counts(
                    &mut guard.comp().redacted_entity_counts,
                    counts,
                );
                downstream_mark!();
                guard.comp().reached_end = true;
                yield Ok(bytes::Bytes::from(rewritten));
                return;
            }
        }
        // Release the held events verbatim.
        let mut releasing = held.into_iter();
        while let Some(b) = releasing.next() {
            downstream_mark!();
            if releasing.len() == 0 {
                guard.comp().reached_end = true;
            }
            yield Ok(b);
        }
        guard.comp().reached_end = true;
        held_bytes.clear();
    };
    // Re-attach the request span: the body is polled after the request-id
    // middleware returns, so the end-of-stream output-guardrail check
    // would otherwise log without a `request_id` (AISIX-Cloud#1060).
    axum::body::Body::from_stream(crate::sse_keepalive::with_heartbeat(
        crate::request_id::in_request_span(stream),
        crate::sse_keepalive::interval(),
    ))
}

/// The Responses-API `error` event, as the API itself defines it — FLAT,
/// with the discriminant on the top-level `type`.
///
/// Every OTHER SSE error this crate emits nests under an `error` object,
/// and this one deliberately does not, because each surface matches its own
/// protocol rather than the crate's internal habit. The Responses event
/// stream is a union discriminated on `type`, and the official SDKs parse
/// it that way — `openai-python`'s `ResponseErrorEvent` is
/// `{type: Literal["error"], code, message, param, sequence_number}`,
/// generated from OpenAI's own OpenAPI spec. Nesting the payload would hand
/// a `responses.stream()` client an event it cannot classify at all. (The
/// mirror-image argument is why the Anthropic surface uses Anthropic's
/// closed `error.type` enum instead of ours.)
///
/// `sequence_number` continues the encoder's own numbering, so the error is
/// an ordinary member of the stream a client has been counting.
pub(crate) fn responses_error_frame(seq: u64, code: &str, message: &str) -> String {
    format!(
        "event: error\ndata: {}\n\n",
        json!({
            "type": "error",
            "code": code,
            "message": message,
            "param": Value::Null,
            "sequence_number": seq,
        })
    )
}

/// The frames that end a bridged stream on a failure: the flat `error`
/// event, then — unless a terminal event already reached the client —
/// `response.failed`, the event a client reads the failure from. A client
/// that does not recognise the flat `error` event (the Codex CLI is one)
/// otherwise sees only a connection that closed before the response ended,
/// and retries the turn without ever showing why.
///
/// The two carry the same message; `frame_code` is the flat event's code,
/// `failed_code` the Response object's `error.code`, which clients map to a
/// retry decision.
///
/// A failure that is the first thing the client receives — the upstream
/// failed or ended before producing anything, or a held-back stream was
/// withheld — is preceded by `response.created` and
/// `response.in_progress`: a stream that does not open with
/// `response.created` is one the OpenAI SDKs' `responses.stream()` helper
/// rejects with its own error, and the caller never sees this one. The
/// numbering then starts at 0: events a held-back stream withheld were
/// numbered, but the client never saw them.
fn failure_frames(
    encoder: &mut ResponsesSseEncoder,
    sent_downstream: bool,
    terminal_sent: bool,
    frame_code: &str,
    failed_code: &str,
    message: &str,
) -> bytes::Bytes {
    let mut frames = String::new();
    if !sent_downstream {
        encoder.sequence_number = 0;
        for ev in encoder.opening_events() {
            frames.push_str(&ev.to_sse_string());
        }
    }
    frames.push_str(&responses_error_frame(
        encoder.take_sequence_number(),
        frame_code,
        message,
    ));
    if !terminal_sent {
        frames.push_str(&encoder.failed_event(failed_code, message).to_sse_string());
    }
    crate::error::note_client_error_frame(&frames);
    bytes::Bytes::from(frames)
}

/// [`failure_frames`] for an output-guardrail stop — a block verdict, or a
/// held-back response that outgrew the buffer. Carries the firing
/// guardrail's name (#519 B.4b) but never the matched-pattern detail.
///
/// `response.failed` reports `invalid_prompt`: re-running the same turn
/// meets the same guardrail, so the code is one clients treat as a request
/// that will not succeed on retry, and show its message.
fn guardrail_failure_frames(
    encoder: &mut ResponsesSseEncoder,
    sent_downstream: bool,
    terminal_sent: bool,
    guardrail_name: Option<&str>,
    unavailable: Option<&str>,
) -> bytes::Bytes {
    failure_frames(
        encoder,
        sent_downstream,
        terminal_sent,
        "content_filter",
        "invalid_prompt",
        &crate::error::guardrail_block_message("response", guardrail_name, unavailable),
    )
}

/// The `error.code` of the `response.failed` that ends a stream on an
/// upstream failure: the flat frame's code, unless the upstream's own
/// in-band error named one of the codes clients act on specifically, which
/// is passed through so the client can (a context overflow, an exhausted
/// quota, a rate limit, an overloaded server).
fn upstream_failed_code(e: &aisix_gateway::BridgeError) -> &str {
    const PASSED_THROUGH: [&str; 5] = [
        "context_length_exceeded",
        "insufficient_quota",
        "rate_limit_exceeded",
        "server_is_overloaded",
        "slow_down",
    ];
    if let aisix_gateway::BridgeError::UpstreamInBand {
        parsed: Some(parsed),
        ..
    } = e
    {
        if let Some(code) = [parsed.code.as_deref(), parsed.kind.as_deref()]
            .into_iter()
            .flatten()
            .find(|c| PASSED_THROUGH.contains(c))
        {
            return code;
        }
    }
    e.error_type()
}

/// Code of the failure a stream that carried no response ends with. The
/// same one an upstream failure carries, which clients retry.
const EMPTY_STREAM_CODE: &str = "upstream_error";
pub(crate) const EMPTY_STREAM_MESSAGE: &str =
    "upstream returned an empty stream: no content, reasoning, tool call or finish reason";

fn finish_reason_label(reason: &FinishReason) -> String {
    match reason {
        FinishReason::Stop => "stop".into(),
        FinishReason::Length => "length".into(),
        FinishReason::ContentFilter => "content_filter".into(),
        FinishReason::ToolCalls => "tool_calls".into(),
        FinishReason::Other(s) => s.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_custom_tool_input_is_unwrapped_only_from_an_unfinished_string() {
        for (arguments, input) in [
            (r#"{"content":"keep"#, "keep"),
            (r#"{"content":"keep\ud83d\ude0"#, "keep"),
            (r#"{"content":"keep""#, "keep"),
            (r#"{"content":"keep","x":"#, r#"{"content":"keep","x":"#),
        ] {
            assert_eq!(custom_tool_input(arguments, true), input);
        }
    }

    #[test]
    fn a_data_url_audio_part_becomes_chat_input_audio() {
        assert_eq!(
            input_audio_block(
                &json!({"type": "input_audio", "audio_url": "data:audio/mpeg;base64,AAA="})
            ),
            Some(json!({"type": "input_audio", "input_audio": {"data": "AAA=", "format": "mp3"}}))
        );
        assert_eq!(
            input_audio_block(
                &json!({"type": "input_audio", "input_audio": {"data": "AAA=", "format": "wav"}})
            ),
            Some(json!({"type": "input_audio", "input_audio": {"data": "AAA=", "format": "wav"}}))
        );
    }

    const PREFIX_FOR_TEST: &str = aisix_gateway::reasoning_envelope::PREFIX;

    /// The rendering of a response no provider key answered.
    fn chat_response_to_responses_json(
        resp: &ChatResponse,
        requested_model: &str,
        created_at: i64,
        reply: &ResponsesReplyContext,
    ) -> Value {
        super::chat_response_to_responses_json(
            resp,
            requested_model,
            created_at,
            reply,
            "",
            Some(&test_key()),
        )
    }

    /// The environment key the tests seal envelopes under.
    fn test_key() -> EnvelopeKey {
        EnvelopeKey::derive(b"test-environment-secret")
    }

    /// The translation for an attempt on provider key `pk-test`.
    fn responses_request_to_chat(model: &str, body: &Value) -> ChatFormat {
        super::responses_request_to_chat(model, body, "pk-test", Some(&test_key()))
    }
    use aisix_gateway::tool_calls::signed_id;
    use aisix_gateway::{ChatDelta, Role};
    use std::collections::BTreeSet;

    /// A request that declared no tools and no settings.
    fn no_custom_tools() -> ResponsesReplyContext {
        ResponsesReplyContext::default()
    }

    /// A request that declared these `custom` tools.
    fn custom_tools(names: &[&str]) -> ResponsesReplyContext {
        let tools: Vec<Value> = names
            .iter()
            .map(|n| json!({"type": "custom", "name": n}))
            .collect();
        ResponsesReplyContext::from_request(&json!({"tools": tools}))
    }

    // ── Request translation ──────────────────────────────────────

    #[test]
    fn only_fields_the_responses_api_does_not_define_go_into_the_chat_request() {
        let mut body = json!({
            "model": "m",
            "input": "hi",
            "anthropic_beta": ["interleaved-thinking-2025-05-14"],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "x_vendor_knob": {"a": 1},
            "x_unset": null,
            "messages": [{"role": "user", "content": "not the conversation"}],
        });
        // Responses fields the translation does not read, Codex's six
        // included: Google's OpenAI-compatible endpoint rejects several.
        let dropped = [
            "prompt_cache_key",
            "prompt_cache_retention",
            "safety_identifier",
            "service_tier",
            "stream_options",
            "user",
            "store",
            "include",
            "previous_response_id",
            "metadata",
            "client_metadata",
            "truncation",
            "background",
            "conversation",
            "prompt",
        ];
        for field in dropped {
            body[field] = json!("x");
        }
        let chat = responses_request_to_chat("m", &body);
        let extra: BTreeSet<&str> = chat.extra.keys().map(String::as_str).collect();
        assert_eq!(
            extra,
            BTreeSet::from(["anthropic_beta", "thinking", "x_vendor_knob"])
        );
        assert_eq!(chat.extra["x_vendor_knob"], json!({"a": 1}));
        assert_eq!(chat.messages.len(), 1);
        assert_eq!(chat.messages[0].content_str(), "hi");
    }

    #[test]
    fn instructions_become_system_and_input_string_becomes_user() {
        let body = json!({
            "model": "opus-4.7",
            "instructions": "be terse",
            "input": "hi",
        });
        let chat = responses_request_to_chat("opus-4.7", &body);
        assert_eq!(chat.messages.len(), 2);
        assert!(matches!(chat.messages[0].role, Role::System));
        assert_eq!(chat.messages[0].content_str(), "be terse");
        assert!(matches!(chat.messages[1].role, Role::User));
        assert_eq!(chat.messages[1].content_str(), "hi");
    }

    #[test]
    fn input_array_messages_preserve_roles_and_text_parts() {
        let body = json!({
            "model": "m",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "part1"}, {"type": "input_text", "text": "part2"}]},
                {"role": "assistant", "content": "ok"},
            ],
        });
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(chat.messages.len(), 2);
        assert!(matches!(chat.messages[0].role, Role::User));
        assert_eq!(chat.messages[0].content_str(), "part1\npart2");
        assert!(matches!(chat.messages[1].role, Role::Assistant));
    }

    /// The content parts of one user message, as the OpenAI-compatible
    /// bridge would put them on the wire.
    fn user_blocks(body: &Value) -> Vec<Value> {
        let chat = responses_request_to_chat("m", body);
        chat.messages[0]
            .content_blocks
            .clone()
            .expect("message carries typed content blocks")
    }

    fn image_body(image: Value) -> Value {
        json!({
            "model": "m",
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": "what is in this image?"},
                image,
            ]}],
        })
    }

    #[test]
    fn input_image_url_and_detail_become_a_chat_image_url_part() {
        let blocks = user_blocks(&image_body(json!({
            "type": "input_image",
            "image_url": "https://example.com/cat.png",
            "detail": "high",
        })));
        assert_eq!(
            blocks,
            vec![
                json!({"type": "text", "text": "what is in this image?"}),
                json!({"type": "image_url", "image_url": {
                    "url": "https://example.com/cat.png",
                    "detail": "high",
                }}),
            ]
        );
    }

    #[test]
    fn input_image_without_detail_leaves_detail_off_the_wire() {
        let blocks = user_blocks(&image_body(json!({
            "type": "input_image",
            "image_url": "https://example.com/cat.png",
        })));
        assert_eq!(
            blocks[1],
            json!({"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}})
        );
    }

    #[test]
    fn data_url_image_passes_through_verbatim() {
        let data_url = "data:image/png;base64,iVBORw0KGgo=";
        let blocks = user_blocks(&image_body(json!({
            "type": "input_image",
            "image_url": data_url,
        })));
        assert_eq!(blocks[1]["image_url"]["url"], data_url);
    }

    /// An `input_image` addressed only by uploaded-file id has no
    /// chat-completions counterpart; it must not become an `image_url` with
    /// an empty `url`, which a chat upstream rejects outright.
    #[test]
    fn file_id_only_input_image_yields_no_image_part() {
        let chat = responses_request_to_chat(
            "m",
            &image_body(json!({"type": "input_image", "file_id": "file-abc"})),
        );
        assert_eq!(chat.messages[0].content_str(), "what is in this image?");
        assert!(chat.messages[0].content_blocks.is_none());
    }

    #[test]
    fn input_file_becomes_a_chat_file_part_with_the_members_sent() {
        let blocks = user_blocks(&json!({
            "model": "m",
            "input": [{"role": "user", "content": [{
                "type": "input_file",
                "filename": "draft.pdf",
                "file_data": "data:application/pdf;base64,JVBERi0=",
            }]}],
        }));
        assert_eq!(
            blocks,
            vec![json!({"type": "file", "file": {
                "file_data": "data:application/pdf;base64,JVBERi0=",
                "filename": "draft.pdf",
            }})]
        );
    }

    #[test]
    fn input_audio_becomes_a_chat_input_audio_part() {
        let blocks = user_blocks(&json!({
            "model": "m",
            "input": [{"role": "user", "content": [{
                "type": "input_audio",
                "input_audio": {"data": "UklGRg==", "format": "wav"},
            }]}],
        }));
        assert_eq!(
            blocks,
            vec![json!({"type": "input_audio", "input_audio": {
                "data": "UklGRg==",
                "format": "wav",
            }})]
        );
    }

    /// A turn made only of non-text parts used to be erased: the empty
    /// concatenated text dropped the whole message and the upstream never
    /// saw the image.
    #[test]
    fn all_non_text_message_still_reaches_the_upstream() {
        let chat = responses_request_to_chat(
            "m",
            &json!({
                "model": "m",
                "input": [{"role": "user", "content": [
                    {"type": "input_image", "image_url": "https://example.com/a.png"},
                ]}],
            }),
        );
        assert_eq!(chat.messages.len(), 1);
        assert!(matches!(chat.messages[0].role, Role::User));
        assert_eq!(
            chat.messages[0].content_blocks.as_deref(),
            Some(
                [json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}})]
                    .as_slice()
            )
        );
    }

    #[test]
    fn text_only_message_keeps_the_bare_string_shape() {
        let chat = responses_request_to_chat(
            "m",
            &json!({
                "model": "m",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
            }),
        );
        assert_eq!(chat.messages[0].content_str(), "hi");
        assert!(chat.messages[0].content_blocks.is_none());
    }

    /// A tool result's image, file and audio parts ride the tool message
    /// in their chat part form beside its text, for each provider bridge
    /// to place; a `file_id`-only image has no chat form and is left out,
    /// as it is from a user turn.
    #[test]
    fn tool_output_array_keeps_its_media_beside_its_text() {
        let chat = responses_request_to_chat(
            "m",
            &json!({
                "model": "m",
                "input": [
                    call_item("call_1"),
                    call_item("call_2"),
                    {"type": "function_call_output", "call_id": "call_1", "output": [
                        {"type": "input_text", "text": "screenshot:"},
                        {"type": "input_image", "image_url": "https://example.com/s.png"},
                        {"type": "input_image", "file_id": "file-1"},
                        {"type": "input_file", "file_data": "data:application/pdf;base64,JVBE", "filename": "a.pdf"},
                        {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
                    ]},
                    {"type": "custom_tool_call_output", "call_id": "call_2", "output": [
                        {"type": "input_image", "image_url": "data:image/png;base64,iVBOR"},
                    ]},
                ],
            }),
        );
        assert!(matches!(chat.messages[1].role, Role::Tool));
        assert_eq!(chat.messages[1].content_str(), "screenshot:");
        assert_eq!(
            chat.messages[1].content_blocks.as_deref(),
            Some(
                [
                    json!({"type": "text", "text": "screenshot:"}),
                    json!({"type": "image_url", "image_url": {"url": "https://example.com/s.png"}}),
                    json!({"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBE", "filename": "a.pdf"}}),
                    json!({"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}),
                ]
                .as_slice()
            )
        );
        assert_eq!(chat.messages[2].tool_call_id.as_deref(), Some("call_2"));
        assert_eq!(chat.messages[2].content_str(), "");
        assert_eq!(
            chat.messages[2].content_blocks.as_deref(),
            Some(
                [json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR"}})]
                    .as_slice()
            )
        );
    }

    #[test]
    fn text_only_tool_output_array_stays_a_string() {
        let chat = responses_request_to_chat(
            "m",
            &json!({
                "model": "m",
                "input": [{"type": "function_call_output", "call_id": "c", "output": [
                    {"type": "output_text", "text": "done"},
                ]}],
            }),
        );
        assert_eq!(chat.messages[0].content_str(), "done");
        assert!(chat.messages[0].content_blocks.is_none());
    }

    fn response_format(text: Value) -> Option<Value> {
        let body = json!({"model": "m", "input": "hi", "text": text});
        responses_request_to_chat("m", &body)
            .extra
            .get("response_format")
            .cloned()
    }

    #[test]
    fn text_format_json_schema_becomes_response_format() {
        assert_eq!(
            response_format(json!({"format": {
                "type": "json_schema",
                "name": "weather",
                "schema": {"type": "object", "properties": {"c": {"type": "number"}}},
                "strict": true,
                "description": "a forecast",
            }})),
            Some(json!({"type": "json_schema", "json_schema": {
                "name": "weather",
                "schema": {"type": "object", "properties": {"c": {"type": "number"}}},
                "strict": true,
                "description": "a forecast",
            }}))
        );
    }

    #[test]
    fn text_format_json_schema_omits_the_members_the_caller_omitted() {
        assert_eq!(
            response_format(json!({"format": {"type": "json_schema", "name": "n"}})),
            Some(json!({"type": "json_schema", "json_schema": {"name": "n"}}))
        );
    }

    #[test]
    fn text_format_json_object_becomes_response_format() {
        assert_eq!(
            response_format(json!({"format": {"type": "json_object"}})),
            Some(json!({"type": "json_object"}))
        );
    }

    #[test]
    fn text_format_text_and_absent_text_emit_no_response_format() {
        assert_eq!(response_format(json!({"format": {"type": "text"}})), None);
        assert_eq!(response_format(json!({})), None);
        let chat = responses_request_to_chat("m", &json!({"model": "m", "input": "hi"}));
        assert!(!chat.extra.contains_key("response_format"));
    }

    /// `text.verbosity` has no chat-completions counterpart on this path —
    /// it must not leak onto the upstream wire, where the bridges flatten
    /// `extra` and an unknown key 400s.
    #[test]
    fn text_verbosity_is_not_forwarded() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"model": "m", "input": "hi", "text": {"verbosity": "low"}}),
        );
        assert!(!chat.extra.contains_key("verbosity"));
        assert!(!chat.extra.contains_key("response_format"));
    }

    #[test]
    fn function_call_and_output_become_assistant_tool_calls_and_tool_turn() {
        // The codex agent-loop history shape.
        let body = json!({
            "model": "m",
            "input": [
                {"role": "user", "content": "run ls"},
                {"type": "function_call", "call_id": "call_1", "name": "shell", "arguments": "{\"cmd\":\"ls\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "a.txt"},
            ],
        });
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(chat.messages.len(), 3);
        assert!(matches!(chat.messages[1].role, Role::Assistant));
        let tcs = chat.messages[1]
            .extra
            .get("tool_calls")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0]["id"], "call_1");
        assert_eq!(tcs[0]["function"]["name"], "shell");
        assert!(matches!(chat.messages[2].role, Role::Tool));
        assert_eq!(chat.messages[2].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(chat.messages[2].content_str(), "a.txt");
    }

    #[test]
    fn parallel_function_calls_fold_into_one_assistant_message() {
        let body = json!({
            "model": "m",
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "a", "arguments": "{}"},
                {"type": "function_call", "call_id": "c2", "name": "b", "arguments": "{}"},
            ],
        });
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(chat.messages.len(), 1);
        let tcs = chat.messages[0]
            .extra
            .get("tool_calls")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(tcs.len(), 2);
    }

    #[test]
    fn tools_and_params_translate_to_chat_shape() {
        let body = json!({
            "model": "m",
            "input": "hi",
            "max_output_tokens": 256,
            "temperature": 0.5,
            "stream": true,
            "tools": [
                {"type": "function", "name": "get_weather", "description": "d", "parameters": {"type": "object"}},
                {"type": "function", "name": "strict_one", "parameters": {"type": "object"}, "strict": true},
            ],
            "tool_choice": {"type": "function", "name": "get_weather"},
            // Only the portable effort value is translated; the Responses
            // carrier object itself must not leak to another protocol.
            "reasoning": {"effort": "high", "summary": "auto"},
            "store": false,
        });
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(chat.max_tokens, Some(256));
        assert_eq!(chat.temperature, Some(0.5));
        assert_eq!(chat.stream, Some(true));
        let tools = chat.extra.get("tools").unwrap().as_array().unwrap();
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], "get_weather");
        assert!(tools[0]["function"].get("strict").is_none());
        assert_eq!(tools[1]["function"]["strict"], true);
        assert_eq!(
            chat.extra.get("tool_choice").unwrap()["function"]["name"],
            "get_weather"
        );
        assert_eq!(chat.extra.get("reasoning_effort"), Some(&json!("high")));
        assert!(!chat.extra.contains_key("reasoning"));
        assert!(!chat.extra.contains_key("store"));
    }

    #[test]
    fn tool_choice_is_dropped_when_no_tool_survives_translation() {
        // The Codex CLI serialises its context-compaction call with an
        // empty tool list and `tool_choice: "auto"`. The Responses API
        // accepts that pair; a chat-completions upstream rejects the
        // choice without a `tools` key (AISIX-Cloud#1614).
        let empty = json!({
            "model": "m",
            "input": "Summarise",
            "tools": [],
            "tool_choice": "auto",
        });
        let chat = responses_request_to_chat("m", &empty);
        assert!(!chat.extra.contains_key("tools"));
        assert!(!chat.extra.contains_key("tool_choice"));

        // Same when the list holds only tools with no chat equivalent,
        // so translation filters every entry out.
        let hosted_only = json!({
            "model": "m",
            "input": "Summarise",
            "tools": [{"type": "web_search_preview"}],
            "tool_choice": {"type": "function", "name": "get_weather"},
        });
        let chat = responses_request_to_chat("m", &hosted_only);
        assert!(!chat.extra.contains_key("tools"));
        assert!(!chat.extra.contains_key("tool_choice"));
    }

    #[test]
    fn custom_tool_becomes_a_function_tool_taking_one_string() {
        let body = json!({
            "model": "m",
            "input": "patch it",
            "tools": [
                {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Edit a file",
                    "format": {"type": "grammar", "syntax": "lark", "definition": "start: TEXT"},
                },
                {"type": "web_search_preview"},
            ],
        });
        let chat = responses_request_to_chat("m", &body);
        let tools = chat.extra.get("tools").unwrap().as_array().unwrap();
        // The hosted tool is still filtered out; the other two survive.
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[1]["type"], "function");
        assert_eq!(tools[1]["function"]["name"], "apply_patch");
        assert_eq!(
            tools[1]["function"]["parameters"],
            json!({
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The apply_patch content following the specified format",
                    }
                },
                "required": ["content"],
            })
        );
        // The grammar the freeform tool carried is the only instruction
        // the model gets about the expected shape.
        let description = tools[1]["function"]["description"].as_str().unwrap();
        assert_eq!(
            description,
            "Edit a file\n\nFormat:\n```lark\nstart: TEXT\n```"
        );
    }

    #[test]
    fn custom_tool_without_a_grammar_keeps_its_bare_description() {
        let body = json!({
            "model": "m",
            "input": "go",
            "tools": [{"type": "custom", "name": "freeform", "description": "d"}],
        });
        let chat = responses_request_to_chat("m", &body);
        let tools = chat.extra.get("tools").unwrap().as_array().unwrap();
        assert_eq!(tools[0]["function"]["description"], "d");
    }

    /// A custom tool call the caller replays has to go back upstream in the
    /// same single-string function shape the tool was offered in, or the
    /// history stops matching the tools list and the model re-asks.
    #[test]
    fn a_replayed_custom_tool_call_rewraps_its_input_as_function_arguments() {
        let body = json!({
            "model": "m",
            "tools": [{"type": "custom", "name": "apply_patch"}],
            "input": [
                {
                    "type": "custom_tool_call",
                    "id": "ctc_1",
                    "call_id": "call_1",
                    "name": "apply_patch",
                    "input": "*** Begin Patch",
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_1",
                    "output": "applied",
                },
            ],
        });
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(chat.messages.len(), 2);

        assert!(matches!(chat.messages[0].role, Role::Assistant));
        let tool_calls = chat.messages[0].extra["tool_calls"].as_array().unwrap();
        assert_eq!(
            tool_calls[0],
            json!({
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "apply_patch",
                    "arguments": "{\"content\":\"*** Begin Patch\"}",
                },
            })
        );

        assert!(matches!(chat.messages[1].role, Role::Tool));
        assert_eq!(chat.messages[1].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(chat.messages[1].content.as_deref(), Some("applied"));
    }

    /// A custom tool's result takes the same string-or-content-parts union
    /// as `function_call_output`, so it reads through the same converter.
    #[test]
    fn a_custom_tool_result_carrying_content_parts_reads_like_a_function_one() {
        let body = json!({
            "model": "m",
            "input": [call_item("c1"), {
                "type": "custom_tool_call_output",
                "call_id": "c1",
                "output": [{"type": "output_text", "text": "done"}],
            }],
        });
        let chat = responses_request_to_chat("m", &body);
        assert!(matches!(chat.messages[1].role, Role::Tool));
        assert_eq!(chat.messages[1].content.as_deref(), Some("done"));
    }

    #[test]
    fn reply_context_reads_only_the_custom_entries_as_custom_tools() {
        let reply = ResponsesReplyContext::from_request(&json!({
            "tools": [
                {"type": "function", "name": "get_weather"},
                {"type": "custom", "name": "apply_patch"},
                {"type": "custom"},
                {"type": "web_search_preview"},
            ],
        }));
        assert_eq!(
            reply.custom_tools,
            BTreeSet::from(["apply_patch".to_string()])
        );
        assert!(ResponsesReplyContext::from_request(&json!({"input": "hi"}))
            .custom_tools
            .is_empty());
    }

    #[test]
    fn tool_choice_forms_normalise_to_the_provider_neutral_chat_shape() {
        let with_choice = |tc: Value| {
            let body = json!({
                "model": "m",
                "input": "hi",
                "tools": [{"type": "function", "name": "get_weather"}],
                "tool_choice": tc,
            });
            responses_request_to_chat("m", &body)
                .extra
                .get("tool_choice")
                .cloned()
        };

        for mode in ["auto", "none", "required"] {
            assert_eq!(with_choice(json!(mode)), Some(json!(mode)));
        }
        // An allowed_tools choice keeps its mode; chat cannot express the
        // subset restriction, so the subset is dropped.
        assert_eq!(
            with_choice(json!({
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "get_weather"}],
            })),
            Some(json!("required"))
        );
        assert_eq!(
            with_choice(json!({"type": "allowed_tools", "mode": "auto", "tools": []})),
            Some(json!("auto"))
        );
        assert_eq!(with_choice(json!({"type": "any"})), Some(json!("required")));
        // The three named forms all land on the one chat spelling — never
        // a Responses-only shape a non-OpenAI bridge could not read.
        for named in [
            json!({"type": "function", "name": "get_weather"}),
            json!({"type": "custom", "name": "get_weather"}),
            json!({"type": "tool", "name": "get_weather"}),
        ] {
            assert_eq!(
                with_choice(named),
                Some(json!({"type": "function", "function": {"name": "get_weather"}}))
            );
        }
        // A hosted-tool choice, an allowed_tools mode with no chat
        // counterpart, and a named form missing its name all drop.
        assert_eq!(with_choice(json!({"type": "file_search"})), None);
        assert_eq!(
            with_choice(json!({"type": "allowed_tools", "mode": "none"})),
            None
        );
        assert_eq!(with_choice(json!({"type": "function"})), None);
    }

    #[test]
    fn parallel_tool_calls_rides_along_with_a_surviving_tools_list() {
        let body = json!({
            "model": "m",
            "input": "hi",
            "tools": [{"type": "function", "name": "get_weather"}],
            "parallel_tool_calls": false,
        });
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(chat.extra.get("parallel_tool_calls"), Some(&json!(false)));

        // `true` is forwarded as sent, not normalised away.
        let body = json!({
            "model": "m",
            "input": "hi",
            "tools": [{"type": "function", "name": "get_weather"}],
            "parallel_tool_calls": true,
        });
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(chat.extra.get("parallel_tool_calls"), Some(&json!(true)));
    }

    #[test]
    fn parallel_tool_calls_is_dropped_when_no_tool_survives_translation() {
        // Same rule as `tool_choice`: a chat upstream rejects the field
        // without an accompanying `tools` list.
        let body = json!({
            "model": "m",
            "input": "hi",
            "tools": [{"type": "web_search_preview"}],
            "parallel_tool_calls": false,
        });
        let chat = responses_request_to_chat("m", &body);
        assert!(!chat.extra.contains_key("tools"));
        assert!(!chat.extra.contains_key("parallel_tool_calls"));
    }

    #[test]
    fn json_tool_output_reaches_the_upstream_as_a_json_string() {
        let outputs = [
            (
                json!({"temp": 21, "unit": "C"}),
                r#"{"temp":21,"unit":"C"}"#,
            ),
            (json!(42), "42"),
            (json!(true), "true"),
            // `null` and an absent output are the empty string, not "null".
            (json!(null), ""),
        ];
        for (output, expected) in outputs {
            let body = json!({
                "model": "m",
                "input": [call_item("c1"), {"type": "function_call_output", "call_id": "c1", "output": output}],
            });
            let chat = responses_request_to_chat("m", &body);
            let msg = chat.messages.last().unwrap();
            assert!(matches!(msg.role, Role::Tool));
            assert_eq!(msg.content.as_deref(), Some(expected));
            assert!(msg.content_blocks.is_none());
        }

        // A string output is untouched — it is not re-encoded with quotes.
        let body = json!({
            "model": "m",
            "input": [call_item("c1"), {"type": "function_call_output", "call_id": "c1", "output": "21C"}],
        });
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(
            chat.messages.last().unwrap().content.as_deref(),
            Some("21C")
        );
    }

    #[test]
    fn a_json_array_tool_output_is_serialised_not_parsed_as_content_parts() {
        // A tool returning a list of records is a JSON array, not the
        // Responses content-part array it would otherwise be parsed as —
        // which recognised no part and emptied the whole tool message.
        let body = json!({
            "model": "m",
            "input": [call_item("c1"), {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [{"id": 1, "name": "x"}, {"id": 2, "name": "y"}],
            }],
        });
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(
            chat.messages.last().unwrap().content.as_deref(),
            Some(r#"[{"id":1,"name":"x"},{"id":2,"name":"y"}]"#)
        );

        // An array that IS content parts keeps the part handling: its
        // text reaches the model unquoted.
        let body = json!({
            "model": "m",
            "input": [call_item("c1"), {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [{"type": "input_text", "text": "21C"}],
            }],
        });
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(
            chat.messages.last().unwrap().content.as_deref(),
            Some("21C")
        );

        // A mixed array keeps its parts as text and serialises every
        // element that is not one, in place — nothing the tool returned
        // is dropped on the floor.
        let body = json!({
            "model": "m",
            "input": [call_item("c1"), {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "text", "text": "rows:"},
                    42,
                    {"total": 3},
                    "plain",
                ],
            }],
        });
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(
            chat.messages.last().unwrap().content.as_deref(),
            Some("rows:\n42\n{\"total\":3}\nplain")
        );

        // An empty array is not a value worth serialising as "[]".
        let body = json!({
            "model": "m",
            "input": [call_item("c1"), {"type": "function_call_output", "call_id": "c1", "output": []}],
        });
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(chat.messages.last().unwrap().content.as_deref(), Some(""));
    }

    #[test]
    fn out_of_range_max_output_tokens_is_ignored_not_truncated() {
        // A value above u32::MAX must not wrap to a small/zero cap.
        let body = json!({"model": "m", "input": "hi", "max_output_tokens": 10_000_000_000u64});
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(chat.max_tokens, None);
    }

    // ── Non-streaming response translation ───────────────────────

    fn chat_response_with(
        text: Option<&str>,
        tool_calls: Option<Value>,
        fr: FinishReason,
    ) -> ChatResponse {
        let mut extra = Map::new();
        if let Some(tc) = tool_calls {
            extra.insert("tool_calls".into(), tc);
        }
        ChatResponse {
            provider_fields: Default::default(),
            logprobs: None,
            more_choices: Vec::new(),
            id: "id".into(),
            model: "m".into(),
            message: ChatMessage {
                reasoning_blocks: Vec::new(),
                role: Role::Assistant,
                content: text.map(|s| s.to_string()),
                content_blocks: None,
                name: None,
                tool_call_id: None,
                extra,
            },
            finish_reason: fr,
            usage: UsageStats::new(11, 7),
            service_tier: None,
        }
    }

    #[test]
    fn non_streaming_text_response_builds_message_output_and_usage() {
        let resp = chat_response_with(Some("hello"), None, FinishReason::Stop);
        let out = chat_response_to_responses_json(&resp, "opus-4.7", 100, &no_custom_tools());
        assert_eq!(out["object"], "response");
        assert_eq!(out["status"], "completed");
        assert_eq!(out["model"], "opus-4.7");
        let item = &out["output"][0];
        assert_eq!(item["type"], "message");
        assert_eq!(item["content"][0]["type"], "output_text");
        assert_eq!(item["content"][0]["text"], "hello");
        assert_eq!(out["usage"]["input_tokens"], 11);
        assert_eq!(out["usage"]["output_tokens"], 7);
        assert_eq!(out["usage"]["total_tokens"], 18);
    }

    #[test]
    fn non_streaming_tool_call_response_builds_function_call_item() {
        let tcs = json!([{"id": "call_9", "type": "function", "function": {"name": "shell", "arguments": "{\"cmd\":\"ls\"}"}}]);
        let resp = chat_response_with(None, Some(tcs), FinishReason::ToolCalls);
        let out = chat_response_to_responses_json(&resp, "m", 1, &no_custom_tools());
        let item = &out["output"][0];
        assert_eq!(item["type"], "function_call");
        assert_eq!(item["call_id"], "call_9");
        assert_eq!(item["name"], "shell");
        assert_eq!(item["arguments"], "{\"cmd\":\"ls\"}");
    }

    /// The caller registered `apply_patch` as a `custom` tool, so the call
    /// it gets back is a `custom_tool_call` item carrying the freeform
    /// `input` — not the single-string function wrapper the request side
    /// used to reach a chat upstream.
    #[test]
    fn a_call_to_a_custom_tool_returns_a_custom_tool_call_item() {
        let tcs = json!([{
            "id": "call_9",
            "type": "function",
            "function": {"name": "apply_patch", "arguments": "{\"content\":\"*** Begin Patch\"}"},
        }]);
        let resp = chat_response_with(None, Some(tcs), FinishReason::ToolCalls);
        let out = chat_response_to_responses_json(&resp, "m", 1, &custom_tools(&["apply_patch"]));
        let item = &out["output"][0];
        assert_eq!(item["type"], "custom_tool_call");
        assert_eq!(item["call_id"], "call_9");
        assert_eq!(item["name"], "apply_patch");
        assert_eq!(item["input"], "*** Begin Patch");
        assert_eq!(item["status"], "completed");
        assert!(item["id"].as_str().unwrap().starts_with("ctc_"));
        // The function-call spelling is gone, not carried alongside.
        assert!(item.get("arguments").is_none());
    }

    /// A model that ignored the single-string schema still has its payload
    /// delivered: the raw argument string becomes the input, because that
    /// is what the caller's freeform tool was going to receive either way.
    #[test]
    fn custom_tool_input_falls_back_to_the_raw_arguments() {
        let custom = custom_tools(&["apply_patch"]);
        for arguments in [
            "not json at all",
            "{\"other\":\"x\"}",
            "{\"content\":42}",
            // The model answered with its freeform payload verbatim and it
            // happens to be JSON carrying a `content` field. Unwrapping
            // that would deliver `"x"` and drop `keep`.
            "{\"content\":\"x\",\"keep\":1}",
        ] {
            let tcs = json!([{
                "id": "c1",
                "type": "function",
                "function": {"name": "apply_patch", "arguments": arguments},
            }]);
            let resp = chat_response_with(None, Some(tcs), FinishReason::ToolCalls);
            let out = chat_response_to_responses_json(&resp, "m", 1, &custom);
            assert_eq!(out["output"][0]["input"], arguments, "for {arguments}");
        }
    }

    /// One reply can mix both kinds, and each keeps its own item type —
    /// the set is consulted per call, not once per response.
    #[test]
    fn a_mixed_reply_keeps_each_call_on_its_own_item_type() {
        let tcs = json!([
            {"id": "c1", "type": "function", "function": {"name": "shell", "arguments": "{\"cmd\":\"ls\"}"}},
            {"id": "c2", "type": "function", "function": {"name": "apply_patch", "arguments": "{\"content\":\"p\"}"}},
        ]);
        let resp = chat_response_with(None, Some(tcs), FinishReason::ToolCalls);
        let out = chat_response_to_responses_json(&resp, "m", 1, &custom_tools(&["apply_patch"]));
        assert_eq!(out["output"][0]["type"], "function_call");
        assert_eq!(out["output"][0]["arguments"], "{\"cmd\":\"ls\"}");
        assert_eq!(out["output"][1]["type"], "custom_tool_call");
        assert_eq!(out["output"][1]["input"], "p");
    }

    #[test]
    fn length_finish_maps_to_incomplete_status() {
        let resp = chat_response_with(Some("x"), None, FinishReason::Length);
        let out = chat_response_to_responses_json(&resp, "m", 1, &no_custom_tools());
        assert_eq!(out["status"], "incomplete");
        assert_eq!(out["incomplete_details"]["reason"], "max_output_tokens");
    }

    // ── Streaming encoder ────────────────────────────────────────

    fn content_chunk(text: &str) -> ChatChunk {
        ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                content: Some(text.into()),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        }
    }

    /// The events of the finish chunk and of the end of the stream after it.
    fn finish(enc: &mut ResponsesSseEncoder, chunk: &ChatChunk) -> Vec<ResponsesSseEvent> {
        let mut events = enc.next_events(chunk);
        assert!(!enc.is_finished());
        events.extend(enc.force_finish());
        events
    }

    fn types_of(events: &[ResponsesSseEvent]) -> Vec<&'static str> {
        events.iter().map(|e| e.event_type).collect()
    }

    #[test]
    fn streaming_text_emits_canonical_event_sequence() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "opus-4.7", 0, no_custom_tools());
        let mut all: Vec<ResponsesSseEvent> = Vec::new();
        all.extend(enc.next_events(&content_chunk("Hel")));
        all.extend(enc.next_events(&content_chunk("lo")));
        // Finish chunk carrying usage (Anthropic attaches it here).
        all.extend(finish(
            &mut enc,
            &ChatChunk {
                provider_fields: Default::default(),
                choice_index: 0,
                logprobs: None,
                id: "c".into(),
                model: "m".into(),
                delta: ChatDelta::default(),
                finish_reason: Some(FinishReason::Stop),
                usage: Some(UsageStats::new(5, 2)),
                service_tier: None,
                accounting_usage: None,
            },
        ));
        let types = types_of(&all);
        assert_eq!(
            types,
            vec![
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        assert!(enc.is_finished());
        let completed = all.last().unwrap();
        assert_eq!(
            completed.data["response"]["output"][0]["content"][0]["text"],
            "Hello"
        );
        assert_eq!(completed.data["response"]["usage"]["input_tokens"], 5);
        assert_eq!(completed.data["response"]["usage"]["output_tokens"], 2);
        // sequence_number is monotonic from 0.
        assert_eq!(all[0].data["sequence_number"], 0);
        assert_eq!(all[1].data["sequence_number"], 1);
    }

    #[test]
    fn streaming_completed_withheld_until_trailing_usage_frame() {
        // OpenAI-compat upstreams send usage AFTER the finish chunk.
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let _ = enc.next_events(&content_chunk("hi"));
        // Finish without usage → close items but NOT completed yet.
        let at_finish = enc.next_events(&ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta::default(),
            finish_reason: Some(FinishReason::Stop),
            usage: None,
            service_tier: None,
            accounting_usage: None,
        });
        assert!(!types_of(&at_finish).contains(&"response.completed"));
        assert!(!enc.is_finished());
        // Trailing usage frame releases completed.
        let usage_frame = enc.next_events(&ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta::default(),
            finish_reason: None,
            usage: Some(UsageStats::new(3, 4)),
            service_tier: None,
            accounting_usage: None,
        });
        assert_eq!(types_of(&usage_frame), vec!["response.completed"]);
        assert_eq!(usage_frame[0].data["response"]["usage"]["output_tokens"], 4);
    }

    #[test]
    fn streaming_tool_call_emits_function_call_events() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let chunk = ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                tool_calls: Some(vec![json!({
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "shell", "arguments": "{\"cmd\""},
                })]),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        };
        let mut all = enc.next_events(&chunk);
        all.extend(enc.next_events(&ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                tool_calls: Some(vec![
                    json!({"index": 0, "function": {"arguments": ":\"ls\"}"}}),
                ]),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        }));
        all.extend(finish(
            &mut enc,
            &ChatChunk {
                provider_fields: Default::default(),
                choice_index: 0,
                logprobs: None,
                id: "c".into(),
                model: "m".into(),
                delta: ChatDelta::default(),
                finish_reason: Some(FinishReason::ToolCalls),
                usage: Some(UsageStats::new(4, 6)),
                service_tier: None,
                accounting_usage: None,
            },
        ));
        let types = types_of(&all);
        assert!(types.contains(&"response.output_item.added"));
        assert!(types.contains(&"response.function_call_arguments.delta"));
        assert!(types.contains(&"response.function_call_arguments.done"));
        assert_eq!(*types.last().unwrap(), "response.completed");
        let completed = all.last().unwrap();
        let item = &completed.data["response"]["output"][0];
        assert_eq!(item["type"], "function_call");
        assert_eq!(item["call_id"], "call_1");
        assert_eq!(item["arguments"], "{\"cmd\":\"ls\"}");
    }

    /// One custom-tool call, streamed: the item opens as a
    /// `custom_tool_call` with an empty `input`, the wrapper fragments are
    /// buffered rather than streamed, and the close emits exactly one
    /// unwrapped input delta, its done event, and the full item.
    #[test]
    fn streaming_custom_tool_call_emits_one_unwrapped_input_delta() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, custom_tools(&["apply_patch"]));
        let mut all = enc.next_events(&ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                tool_calls: Some(vec![json!({
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "apply_patch", "arguments": "{\"content\":\"*** Be"},
                })]),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        });
        all.extend(enc.next_events(&ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                tool_calls: Some(vec![
                    json!({"index": 0, "function": {"arguments": "gin Patch\"}"}}),
                ]),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        }));
        all.extend(finish(
            &mut enc,
            &ChatChunk {
                provider_fields: Default::default(),
                choice_index: 0,
                logprobs: None,
                id: "c".into(),
                model: "m".into(),
                delta: ChatDelta::default(),
                finish_reason: Some(FinishReason::ToolCalls),
                usage: Some(UsageStats::new(4, 6)),
                service_tier: None,
                accounting_usage: None,
            },
        ));

        assert_eq!(
            types_of(&all),
            vec![
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.custom_tool_call_input.delta",
                "response.custom_tool_call_input.done",
                "response.output_item.done",
                "response.completed",
            ]
        );

        let added = &all[2].data;
        assert_eq!(added["item"]["type"], "custom_tool_call");
        assert_eq!(added["item"]["input"], "");
        assert_eq!(added["item"]["status"], "in_progress");
        let item_id = added["item"]["id"].as_str().unwrap().to_string();
        assert!(item_id.starts_with("ctc_"));

        assert_eq!(all[3].data["delta"], "*** Begin Patch");
        assert_eq!(all[3].data["item_id"], item_id);
        assert_eq!(all[4].data["input"], "*** Begin Patch");
        assert_eq!(all[4].data["item_id"], item_id);

        let done_item = &all[5].data["item"];
        assert_eq!(done_item["type"], "custom_tool_call");
        assert_eq!(done_item["id"], item_id);
        assert_eq!(done_item["call_id"], "call_1");
        assert_eq!(done_item["input"], "*** Begin Patch");
        assert_eq!(done_item["status"], "completed");

        let final_item = &all[6].data["response"]["output"][0];
        assert_eq!(final_item["type"], "custom_tool_call");
        assert_eq!(final_item["input"], "*** Begin Patch");

        // `sequence_number` runs unbroken across the custom-tool events.
        let seqs: Vec<u64> = all
            .iter()
            .map(|e| e.data["sequence_number"].as_u64().unwrap())
            .collect();
        assert_eq!(seqs, (0..all.len() as u64).collect::<Vec<_>>());
    }

    /// A custom tool never streams the function-call argument events —
    /// they carry the single-string wrapper, which is gateway plumbing the
    /// caller never asked to see.
    /// An upstream that splits `function.name` across chunks overwrites
    /// the name on each one. The item id and the item type are both
    /// derived from whether the name is a custom tool, so a later fragment
    /// completing the name must not change what an already-emitted
    /// `output_item.added` said — `.done` would name an item the client
    /// never saw opened.
    #[test]
    fn a_tool_name_completed_after_the_item_opened_keeps_its_announced_identity() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, custom_tools(&["apply_patch"]));
        // First fragment carries a PREFIX of the custom tool's name, so the
        // item opens as a plain function call.
        let mut all = enc.next_events(&ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                tool_calls: Some(vec![json!({
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "apply_"},
                })]),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        });
        all.extend(enc.next_events(&ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                tool_calls: Some(vec![
                    json!({"index": 0, "function": {"name": "apply_patch", "arguments": "{}"}}),
                ]),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        }));
        all.extend(enc.force_finish());

        let added = all
            .iter()
            .find(|e| e.event_type == "response.output_item.added")
            .expect("item announced");
        let done = all
            .iter()
            .find(|e| e.event_type == "response.output_item.done")
            .expect("item closed");
        assert_eq!(added.data["item"]["id"], done.data["item"]["id"]);
        assert_eq!(added.data["item"]["type"], done.data["item"]["type"]);
        let final_item = &all.last().unwrap().data["response"]["output"][0];
        assert_eq!(final_item["id"], added.data["item"]["id"]);
        assert_eq!(final_item["type"], added.data["item"]["type"]);
    }

    #[test]
    fn streaming_custom_tool_call_emits_no_function_call_argument_events() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, custom_tools(&["apply_patch"]));
        let mut all = enc.next_events(&ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                tool_calls: Some(vec![json!({
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "apply_patch", "arguments": "{\"content\":\"p\"}"},
                })]),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        });
        all.extend(enc.force_finish());
        let types = types_of(&all);
        assert!(!types.contains(&"response.function_call_arguments.delta"));
        assert!(!types.contains(&"response.function_call_arguments.done"));
    }

    /// Both kinds in one stream keep their own item types and event
    /// families, at their own `output_index`.
    #[test]
    fn streaming_mixed_tool_calls_keep_their_own_event_families() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, custom_tools(&["apply_patch"]));
        let mut all = enc.next_events(&ChatChunk { provider_fields: Default::default(), choice_index: 0, logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                tool_calls: Some(vec![
                    json!({"index": 0, "id": "c1", "type": "function",
                           "function": {"name": "shell", "arguments": "{\"cmd\":\"ls\"}"}}),
                    json!({"index": 1, "id": "c2", "type": "function",
                           "function": {"name": "apply_patch", "arguments": "{\"content\":\"p\"}"}}),
                ]),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None, accounting_usage: None, });
        all.extend(finish(
            &mut enc,
            &ChatChunk {
                provider_fields: Default::default(),
                choice_index: 0,
                logprobs: None,
                id: "c".into(),
                model: "m".into(),
                delta: ChatDelta::default(),
                finish_reason: Some(FinishReason::ToolCalls),
                usage: Some(UsageStats::new(4, 6)),
                service_tier: None,
                accounting_usage: None,
            },
        ));
        let types = types_of(&all);
        assert!(types.contains(&"response.function_call_arguments.delta"));
        assert!(types.contains(&"response.function_call_arguments.done"));
        assert!(types.contains(&"response.custom_tool_call_input.delta"));
        assert!(types.contains(&"response.custom_tool_call_input.done"));

        let output = all.last().unwrap().data["response"]["output"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(output[0]["type"], "function_call");
        assert_eq!(output[0]["arguments"], "{\"cmd\":\"ls\"}");
        assert!(output[0]["id"].as_str().unwrap().starts_with("fc_"));
        assert_eq!(output[1]["type"], "custom_tool_call");
        assert_eq!(output[1]["input"], "p");
        assert!(output[1]["id"].as_str().unwrap().starts_with("ctc_"));
    }

    /// A bare `[DONE]` or a usage-only stream carries nothing a response
    /// is made of; only content, reasoning, a tool call or a finish reason
    /// counts.
    #[test]
    fn only_a_renderable_chunk_counts_as_output() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let usage_only = ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta::default(),
            finish_reason: None,
            usage: Some(UsageStats::new(10, 0)),
            service_tier: None,
            accounting_usage: None,
        };
        assert!(enc.next_events(&usage_only).is_empty());
        assert!(!enc.has_output());
        let _ = enc.next_events(&content_chunk("hi"));
        assert!(enc.has_output());
    }

    #[test]
    fn tool_call_finish_without_usage_then_force_finish_does_not_double_close() {
        // Finish chunk lacks usage → done events emitted, completed withheld.
        // force_finish must NOT re-emit the per-item done events.
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let _ = enc.next_events(&ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                tool_calls: Some(vec![json!({
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "shell", "arguments": "{}"},
                })]),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        });
        let at_finish = enc.next_events(&ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta::default(),
            finish_reason: Some(FinishReason::ToolCalls),
            usage: None,
            service_tier: None,
            accounting_usage: None,
        });
        assert_eq!(
            types_of(&at_finish)
                .iter()
                .filter(|t| **t == "response.output_item.done")
                .count(),
            1
        );
        assert!(!enc.is_finished());
        let tail = enc.force_finish();
        // The trailing close emits only response.completed, not a second
        // round of done events.
        assert_eq!(types_of(&tail), vec!["response.completed"]);
    }

    /// `total_tokens` is echoed when nothing was converted and
    /// recomputed when something was — the two halves of one rule, so
    /// they are pinned together.
    ///
    /// Echoing unconditionally is how AISIX-Cloud#1447 reached the wire:
    /// an Anthropic upstream's total folds in cache tokens that its
    /// `input_tokens` excludes, so a client projected into OpenAI
    /// accounting read `40 + 10 = 150`. Recomputing unconditionally is
    /// the opposite mistake — it silently corrects away whatever a
    /// provider counted outside `prompt + completion`.
    #[test]
    fn streaming_total_tokens_is_echoed_unless_the_shape_converted() {
        fn closing_usage(usage: UsageStats) -> Value {
            let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
            let _ = enc.next_events(&content_chunk("hi"));
            let done = finish(
                &mut enc,
                &ChatChunk {
                    provider_fields: Default::default(),
                    choice_index: 0,
                    logprobs: None,
                    id: "c".into(),
                    model: "m".into(),
                    delta: ChatDelta::default(),
                    finish_reason: Some(FinishReason::Stop),
                    usage: Some(usage),
                    service_tier: None,
                    accounting_usage: None,
                },
            );
            done.last().unwrap().data["response"]["usage"].clone()
        }

        // No conversion: the provider's own total stands even though it
        // exceeds input + output.
        let echoed = closing_usage(UsageStats {
            prompt_tokens: 5,
            completion_tokens: 2,
            total_tokens: 11,
            ..Default::default()
        });
        assert_eq!(echoed["input_tokens"], 5);
        assert_eq!(echoed["output_tokens"], 2);
        assert_eq!(echoed["total_tokens"], 11);

        // Converted: the stored total was built under the upstream's own
        // accounting, so it is rebuilt from the projected fields.
        let converted = closing_usage(UsageStats::with_cache(40, 10, 30, 70));
        assert_eq!(converted["input_tokens"], 140);
        assert_eq!(converted["output_tokens"], 10);
        assert_eq!(converted["total_tokens"], 150);
        assert_eq!(converted["input_tokens_details"]["cached_tokens"], 70);
        assert_eq!(
            converted["input_tokens_details"]["cache_creation_tokens"],
            30
        );
    }

    #[test]
    fn streaming_length_finish_emits_incomplete_with_reason() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let _ = enc.next_events(&content_chunk("partial"));
        let done = finish(
            &mut enc,
            &ChatChunk {
                provider_fields: Default::default(),
                choice_index: 0,
                logprobs: None,
                id: "c".into(),
                model: "m".into(),
                delta: ChatDelta::default(),
                finish_reason: Some(FinishReason::Length),
                usage: Some(UsageStats::new(3, 9)),
                service_tier: None,
                accounting_usage: None,
            },
        );
        let completed = done.last().unwrap();
        assert_eq!(completed.event_type, "response.incomplete");
        assert_eq!(completed.data["response"]["status"], "incomplete");
        assert_eq!(
            completed.data["response"]["incomplete_details"]["reason"],
            "max_output_tokens"
        );
    }

    /// `(event, data)` of every SSE event in a relay's output.
    fn sse_events(frames: &[u8]) -> Vec<(String, Value)> {
        std::str::from_utf8(frames)
            .unwrap()
            .split("\n\n")
            .filter(|e| !e.is_empty())
            .map(|e| {
                let (event, data) = e
                    .strip_prefix("event: ")
                    .and_then(|r| r.split_once("\ndata: "))
                    .expect("an `event:` line followed by one `data:` line");
                (
                    event.to_string(),
                    serde_json::from_str(data).expect("one JSON document"),
                )
            })
            .collect()
    }

    /// The Responses API defines its `error` event FLAT, discriminated on
    /// the top-level `type`, and the official SDKs parse it that way —
    /// `openai-python`'s `ResponseErrorEvent` is
    /// `{type, code, message, param, sequence_number}`. Nesting it under an
    /// `error` object (which is what every other SSE error in this crate
    /// does) would hand a `responses.stream()` client an event it cannot
    /// classify. Both of this relay's failure kinds are checked, because a
    /// client should not have to know which failure it hit.
    #[test]
    fn both_sse_error_frames_match_the_responses_api_error_event() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        for _ in 0..7 {
            enc.take_sequence_number();
        }
        let block = sse_events(&guardrail_failure_frames(
            &mut enc,
            true,
            true,
            Some("gr-block"),
            None,
        ));
        assert_eq!(block.len(), 1, "a terminal event already went out");
        let (event, block) = &block[0];
        assert_eq!(event, "error");
        assert_eq!(block["type"], "error");
        assert_eq!(block["code"], "content_filter");
        assert!(block["message"].as_str().unwrap().contains("gr-block"));
        assert_eq!(block["param"], serde_json::Value::Null);
        assert_eq!(block["sequence_number"], 7);

        // The upstream-failure frame on the same stream, same envelope. Its
        // message is JSON-escaped through serde rather than interpolated.
        let upstream = sse_events(&failure_frames(
            &mut enc,
            true,
            true,
            "upstream_error",
            "upstream_error",
            "boom \"quoted\"",
        ));
        let (_, upstream) = &upstream[0];
        assert_eq!(upstream["type"], "error");
        assert_eq!(upstream["code"], "upstream_error");
        assert_eq!(upstream["message"], "boom \"quoted\"");
        assert_eq!(upstream["sequence_number"], 8);

        // Exactly the SDK's field set, and nothing nested: an `error` key
        // here is the shape this deliberately does NOT use.
        for v in [block, upstream] {
            assert!(v.get("error").is_none());
            let keys: std::collections::BTreeSet<&str> =
                v.as_object().unwrap().keys().map(String::as_str).collect();
            assert_eq!(
                keys,
                ["code", "message", "param", "sequence_number", "type"]
                    .into_iter()
                    .collect::<std::collections::BTreeSet<_>>(),
            );
        }
    }

    /// The flat `error` frame is followed by `response.failed`, the event a
    /// client reads a failure from, numbered after it. A guardrail stop
    /// reports `invalid_prompt` there — re-running the turn meets the same
    /// guardrail — while the flat frame keeps its own code.
    #[test]
    fn a_failure_is_followed_by_response_failed_carrying_the_error() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let mut chunk = content_chunk("partial");
        chunk
            .provider_fields
            .response
            .insert("trace".into(), json!({"modelOutput": ["partial"]}));
        let _ = enc.next_events(&chunk);
        let events = sse_events(&guardrail_failure_frames(
            &mut enc,
            true,
            false,
            Some("gr-block"),
            None,
        ));
        assert_eq!(
            events.iter().map(|(e, _)| e.as_str()).collect::<Vec<_>>(),
            ["error", "response.failed"]
        );
        let (error, failed) = (&events[0].1, &events[1].1);
        assert_eq!(error["code"], "content_filter");
        assert_eq!(failed["type"], "response.failed");
        assert_eq!(
            failed["sequence_number"].as_u64().unwrap(),
            error["sequence_number"].as_u64().unwrap() + 1
        );
        let response = &failed["response"];
        assert_eq!(response["id"], "resp_1");
        assert_eq!(response["status"], "failed");
        assert_eq!(response["error"]["code"], "invalid_prompt");
        assert_eq!(response["error"]["message"], error["message"]);
        // The output that was held back is not reported on a failure.
        assert_eq!(response["output"], json!([]));
        assert_eq!(response["usage"], Value::Null);
        assert!(response.get("trace").is_none());
        assert!(enc.is_finished());
    }

    fn in_band_error(code: Option<&str>, kind: Option<&str>) -> aisix_gateway::BridgeError {
        aisix_gateway::BridgeError::UpstreamInBand {
            status: None,
            message: "upstream said no".into(),
            parsed: Some(Box::new(aisix_gateway::UpstreamErrorView {
                kind: kind.map(str::to_string),
                message: Some("upstream said no".into()),
                code: code.map(str::to_string),
                param: None,
                native_body: None,
            })),
            wire: aisix_gateway::UpstreamWire::Unknown,
        }
    }

    /// The codes a client acts on specifically pass through from the
    /// upstream's own in-band error; anything else reports the flat
    /// frame's code.
    #[test]
    fn response_failed_passes_through_the_codes_clients_act_on() {
        for code in [
            "context_length_exceeded",
            "insufficient_quota",
            "rate_limit_exceeded",
            "server_is_overloaded",
            "slow_down",
        ] {
            assert_eq!(upstream_failed_code(&in_band_error(Some(code), None)), code);
            assert_eq!(upstream_failed_code(&in_band_error(None, Some(code))), code);
        }
        assert_eq!(
            upstream_failed_code(&in_band_error(Some("1302"), Some("some_vendor_error"))),
            "upstream_in_band_error"
        );
        assert_eq!(
            upstream_failed_code(&aisix_gateway::BridgeError::Transport("eof".into())),
            "transport_error"
        );
    }

    // ── Reasoning on the bridged path ────────────────────────────

    fn reasoning_chunk(text: &str) -> ChatChunk {
        ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                reasoning_content: Some(text.into()),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        }
    }

    fn signed_thinking_chunk(index: u32, text: &str, signature: &str) -> ChatChunk {
        let mut chunk = reasoning_chunk(text);
        chunk.delta.reasoning_blocks = vec![aisix_gateway::reasoning_state::ReasoningDelta {
            index,
            item: aisix_gateway::reasoning_state::ReasoningItem::thinking(
                aisix_gateway::reasoning_state::ReasoningOrigin::new(
                    aisix_gateway::reasoning_state::Publisher::Claude,
                    "pk",
                ),
                text.into(),
                Some(signature.into()),
            ),
        }];
        chunk
    }

    fn envelope_items(item: &Value) -> Vec<aisix_gateway::reasoning_state::ReasoningItem> {
        item["encrypted_content"]
            .as_str()
            .and_then(|v| TurnState::open(v, &test_key()))
            .map(|s| s.items)
            .unwrap_or_default()
    }

    /// Reasoning that resumes after the answer's text carries its own state
    /// on its own item; the first item keeps the state that preceded the
    /// text, each item ahead of the text it led to.
    #[test]
    fn streaming_state_after_text_rides_the_later_reasoning_item() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 1, no_custom_tools())
            .with_provider_key("pk")
            .with_envelope_key(Some(test_key()));
        let mut all = enc.next_events(&signed_thinking_chunk(0, "first", "S1"));
        all.extend(enc.next_events(&content_chunk("text one")));
        all.extend(enc.next_events(&signed_thinking_chunk(1, "second", "S2")));
        all.extend(enc.next_events(&content_chunk("text two")));
        all.extend(enc.next_events(&finish_chunk(Some(UsageStats::default()))));
        let done: Vec<&Value> = all
            .iter()
            .filter(|e| e.event_type == "response.output_item.done")
            .map(|e| &e.data["item"])
            .collect();
        let kinds: Vec<&str> = done.iter().map(|i| i["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["reasoning", "message", "reasoning", "message"]);
        let texts = |item: &Value| -> Vec<String> {
            envelope_items(item)
                .into_iter()
                .map(|i| match i.block {
                    aisix_gateway::reasoning_state::ReasoningBlock::Thinking { text, .. } => text,
                    _ => String::new(),
                })
                .collect()
        };
        assert_eq!(texts(done[0]), ["first"]);
        assert_eq!(texts(done[2]), ["second"]);
    }

    /// Fields an upstream writes on every message whatever it returned
    /// (`refusal: null`, `annotations: []`) are not state: an answer that
    /// carries nothing else gets no reasoning item.
    #[test]
    fn empty_message_fields_are_not_state() {
        let mut resp = chat_response_with(Some("hi"), None, FinishReason::Stop);
        resp.message.extra.insert("refusal".into(), Value::Null);
        resp.message.extra.insert("annotations".into(), json!([]));
        let out = super::chat_response_to_responses_json(
            &resp,
            "m",
            1,
            &no_custom_tools(),
            "pk",
            Some(&test_key()),
        );
        assert!(out["output"]
            .as_array()
            .unwrap()
            .iter()
            .all(|i| i["type"] != "reasoning"));
        resp.message
            .extra
            .insert("reasoning_details".into(), json!([{"k": 1}]));
        let out = super::chat_response_to_responses_json(
            &resp,
            "m",
            1,
            &no_custom_tools(),
            "pk",
            Some(&test_key()),
        );
        assert!(out["output"][0]["encrypted_content"]
            .as_str()
            .unwrap()
            .starts_with(PREFIX_FOR_TEST));
    }

    fn finish_chunk(usage: Option<UsageStats>) -> ChatChunk {
        ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta::default(),
            finish_reason: Some(FinishReason::Stop),
            usage,
            service_tier: None,
            accounting_usage: None,
        }
    }

    /// A chat upstream that streamed nothing but its chain-of-thought still
    /// owes the client a complete `reasoning` item — opened, summarised,
    /// closed — rather than an empty response.
    #[test]
    fn streaming_reasoning_only_emits_a_closed_reasoning_item() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let mut all = enc.next_events(&reasoning_chunk("think"));
        all.extend(enc.next_events(&reasoning_chunk("ing")));
        all.extend(finish(&mut enc, &finish_chunk(Some(UsageStats::new(4, 6)))));
        assert_eq!(
            types_of(&all),
            vec![
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.reasoning_summary_part.added",
                "response.reasoning_summary_text.delta",
                "response.reasoning_summary_text.delta",
                "response.reasoning_summary_text.done",
                "response.reasoning_summary_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        let added = &all[2];
        assert_eq!(added.data["output_index"], 0);
        assert_eq!(added.data["item"]["type"], "reasoning");
        let item_id = added.data["item"]["id"].as_str().unwrap().to_string();
        assert!(item_id.starts_with("rs_"), "reasoning ids are rs_-prefixed");
        assert_eq!(all[3].data["item_id"], item_id);
        assert_eq!(all[3].data["summary_index"], 0);
        assert_eq!(all[3].data["part"]["type"], "summary_text");
        assert_eq!(all[4].data["delta"], "think");
        assert_eq!(all[6].data["text"], "thinking");
        assert_eq!(all[7].data["part"]["text"], "thinking");
        assert_eq!(all[8].data["item"]["summary"][0]["text"], "thinking");
        // …and it is the only item in the completed response.
        let output = &all[9].data["response"]["output"];
        assert_eq!(output.as_array().unwrap().len(), 1);
        assert_eq!(output[0]["type"], "reasoning");
        assert_eq!(output[0]["summary"][0]["text"], "thinking");
        // Sequence numbers keep counting across the reasoning events.
        let seqs: Vec<u64> = all
            .iter()
            .map(|e| e.data["sequence_number"].as_u64().unwrap())
            .collect();
        assert_eq!(seqs, (0..all.len() as u64).collect::<Vec<_>>());
    }

    /// Reasoning, then prose, then a tool call: each opens at the NEXT
    /// output_index, and the reasoning item is closed before the message
    /// item opens.
    #[test]
    fn streaming_reasoning_then_content_then_tool_call_advances_output_index() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let mut all = enc.next_events(&reasoning_chunk("why"));
        all.extend(enc.next_events(&content_chunk("because")));
        all.extend(enc.next_events(&ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                tool_calls: Some(vec![json!({
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "shell", "arguments": "{}"},
                })]),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        }));
        all.extend(finish(&mut enc, &finish_chunk(Some(UsageStats::new(1, 2)))));
        assert_eq!(
            types_of(&all),
            vec![
                "response.created",
                "response.in_progress",
                "response.output_item.added", // reasoning
                "response.reasoning_summary_part.added",
                "response.reasoning_summary_text.delta",
                "response.reasoning_summary_text.done", // closed by the content delta
                "response.reasoning_summary_part.done",
                "response.output_item.done",  // reasoning
                "response.output_item.added", // message
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_item.added", // function_call
                "response.function_call_arguments.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done", // message
                "response.function_call_arguments.done",
                "response.output_item.done", // function_call
                "response.completed",
            ]
        );
        assert_eq!(all[2].data["output_index"], 0, "reasoning leads");
        assert_eq!(all[8].data["output_index"], 1, "message follows it");
        assert_eq!(all[11].data["output_index"], 2, "then the tool call");
        let output = &all.last().unwrap().data["response"]["output"];
        let kinds: Vec<&str> = output
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["type"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, vec!["reasoning", "message", "function_call"]);
    }

    /// Reasoning that arrives after a message item is already open opens a
    /// SECOND reasoning item at the next output_index — the already-open
    /// message item keeps its own index and its own accumulated text.
    #[test]
    fn streaming_reasoning_after_content_opens_a_further_reasoning_item() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let mut all = enc.next_events(&content_chunk("first"));
        all.extend(enc.next_events(&reasoning_chunk("second thoughts")));
        all.extend(finish(&mut enc, &finish_chunk(Some(UsageStats::new(1, 1)))));
        let reasoning_added: Vec<&ResponsesSseEvent> = all
            .iter()
            .filter(|e| {
                e.event_type == "response.output_item.added"
                    && e.data["item"]["type"] == "reasoning"
            })
            .collect();
        assert_eq!(reasoning_added.len(), 1);
        assert_eq!(
            reasoning_added[0].data["output_index"], 1,
            "the message item kept index 0; reasoning takes the next one",
        );
        let output = &all.last().unwrap().data["response"]["output"];
        assert_eq!(output[0]["type"], "message");
        assert_eq!(output[0]["content"][0]["text"], "first");
        assert_eq!(output[1]["type"], "reasoning");
        assert_eq!(output[1]["summary"][0]["text"], "second thoughts");
    }

    /// A bridged non-streaming response surfaces the upstream's
    /// chain-of-thought as a `reasoning` item ahead of the message item.
    #[test]
    fn non_streaming_reasoning_becomes_a_leading_reasoning_item() {
        let mut resp = chat_response_with(Some("42"), None, FinishReason::Stop);
        resp.message
            .extra
            .insert("reasoning_content".into(), json!("6 times 7"));
        let out = chat_response_to_responses_json(&resp, "m", 1, &no_custom_tools());
        assert_eq!(out["output"][0]["type"], "reasoning");
        assert!(out["output"][0]["id"].as_str().unwrap().starts_with("rs_"));
        assert_eq!(out["output"][0]["summary"][0]["type"], "summary_text");
        assert_eq!(out["output"][0]["summary"][0]["text"], "6 times 7");
        assert_eq!(out["output"][1]["type"], "message");
        assert_eq!(out["output"][1]["content"][0]["text"], "42");
    }

    /// An upstream that reported no reasoning adds no `reasoning` item —
    /// an empty one would render as a blank thinking block.
    #[test]
    fn non_streaming_without_reasoning_emits_no_reasoning_item() {
        let resp = chat_response_with(Some("42"), None, FinishReason::Stop);
        let out = chat_response_to_responses_json(&resp, "m", 1, &no_custom_tools());
        assert_eq!(out["output"][0]["type"], "message");
        assert!(out["output"]
            .as_array()
            .unwrap()
            .iter()
            .all(|i| i["type"] != "reasoning"));
    }

    /// The guardrail scan text is unchanged by reasoning: generated
    /// reasoning is out of output-guardrail scope on every /v1/responses
    /// path, so it must not reach the assembled assistant message.
    #[test]
    fn assembled_assistant_message_excludes_reasoning() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let _ = enc.next_events(&reasoning_chunk("SECRET"));
        let _ = enc.next_events(&content_chunk("visible"));
        let (text, tool_calls) = enc.assembled_assistant_message();
        assert_eq!(text, "visible");
        assert!(tool_calls.is_empty());
    }

    /// Text closed by reasoning and the text after it are two message
    /// items: read apart, so their edges never form a match.
    #[test]
    fn assembled_assistant_message_keeps_message_items_apart() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let _ = enc.next_events(&content_chunk("do_foo"));
        let _ = enc.next_events(&reasoning_chunk("thinking"));
        let _ = enc.next_events(&content_chunk("bar_x"));
        let (text, _) = enc.assembled_assistant_message();
        assert_eq!(text, "do_foo\nbar_x");
    }

    /// A stream whose upstream never sent a usage frame must report the
    /// SAME numbers to the client as the usage record gets — the encoder
    /// adopts the local estimate before the synthesized terminal event.
    #[test]
    fn force_finish_reports_the_estimate_the_usage_record_gets() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let _ = enc.next_events(&content_chunk("hello"));
        let _ = enc.next_events(&ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta::default(),
            finish_reason: Some(FinishReason::Stop),
            usage: None,
            service_tier: None,
            accounting_usage: None,
        });
        // …the trailing usage frame never arrives; the relay hands the
        // encoder the same estimate it wrote to the usage record.
        enc.set_estimated_usage(&estimate(Some(11), Some(7)));
        let events = enc.force_finish();
        let completed = events.last().unwrap();
        assert_eq!(completed.event_type, "response.completed");
        let usage = &completed.data["response"]["usage"];
        assert_eq!(usage["input_tokens"], 11);
        assert_eq!(usage["output_tokens"], 7);
        assert_eq!(usage["total_tokens"], 18);
        // Standard usage shape only — nothing tells the client it is an
        // estimate.
        let keys: std::collections::BTreeSet<&str> = usage
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            [
                "input_tokens",
                "input_tokens_details",
                "output_tokens",
                "output_tokens_details",
                "total_tokens",
            ]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>(),
        );
    }

    /// What the relay hands the encoder: `Some` for a count it estimated.
    fn estimate(prompt: Option<u32>, completion: Option<u32>) -> crate::token_estimate::Filled {
        crate::token_estimate::Filled {
            prompt_tokens: prompt.unwrap_or(0),
            completion_tokens: completion.unwrap_or(0),
            estimated: prompt.is_some() || completion.is_some(),
            counts: aisix_obs::EstimatedCounts {
                prompt: prompt.is_some(),
                completion: completion.is_some(),
            },
        }
    }

    fn usage_chunk(usage: UsageStats) -> ChatChunk {
        ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta::default(),
            finish_reason: None,
            usage: Some(usage),
            service_tier: None,
            accounting_usage: None,
        }
    }

    /// A usage frame that reported the prompt and left the completion out,
    /// landing WITHOUT a finish chunk — the shape an OpenAI-compatible
    /// upstream sends: the estimate fills only the missing count.
    #[test]
    fn a_usage_frame_reporting_only_one_counter_still_gets_the_other_filled() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let _ = enc.next_events(&content_chunk("hi"));
        let mut partial = UsageStats::new(3, 0);
        partial.total_tokens = 3;
        partial.reported.prompt = true;
        let _ = enc.next_events(&usage_chunk(partial));
        enc.set_estimated_usage(&estimate(None, Some(7)));
        let events = enc.force_finish();
        let usage = &events.last().unwrap().data["response"]["usage"];
        assert_eq!(usage["input_tokens"], 3, "the reported counter stands");
        assert_eq!(usage["output_tokens"], 7, "the missing one was filled");
        // The total the frame carried described the pre-fill counters.
        assert_eq!(usage["total_tokens"], 10);
    }

    /// The terminal event a usage frame releases live is built before the
    /// relay counts the estimate; the relay writes the estimate into it
    /// before it is sent, so the client reads what the record gets.
    #[test]
    fn the_estimate_reaches_a_terminal_event_released_by_the_usage_frame() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools());
        let _ = enc.next_events(&content_chunk("hi"));
        let _ = enc.next_events(&ChatChunk {
            finish_reason: Some(FinishReason::Stop),
            usage: None,
            ..content_chunk("")
        });
        let mut usage = UsageStats::new(0, 4);
        usage.total_tokens = 4;
        usage.reported.completion = true;
        let mut events = enc.next_events(&usage_chunk(usage));
        assert!(enc.is_finished());
        enc.estimate_into_terminal(&mut events, &estimate(Some(9), None));
        let completed = events
            .iter()
            .find(|e| e.event_type == "response.completed")
            .expect("terminal event");
        let usage = &completed.data["response"]["usage"];
        assert_eq!(usage["input_tokens"], 9);
        assert_eq!(usage["output_tokens"], 4);
        assert_eq!(usage["total_tokens"], 13);
    }

    // ── Replayed reasoning ───────────────────────────────────────

    fn reasoning_item(summary: &str) -> Value {
        json!({
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": summary}],
            "content": null,
            "encrypted_content": null,
        })
    }

    fn reasoning_of(m: &ChatMessage) -> Option<&str> {
        m.extra.get("reasoning_content").and_then(Value::as_str)
    }

    /// The Codex turn shape: the reasoning that produced an answer rides the
    /// answer's own assistant message as `reasoning_content`, never as
    /// visible content and never as a turn of its own.
    #[test]
    fn replayed_reasoning_rides_the_assistant_message_that_follows_it() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": [
                {"role": "user", "content": "hi"},
                reasoning_item("the user greets me"),
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hello"}]},
            ]}),
        );
        assert_eq!(chat.messages.len(), 2);
        assert!(matches!(chat.messages[1].role, Role::Assistant));
        assert_eq!(chat.messages[1].content_str(), "hello");
        assert_eq!(reasoning_of(&chat.messages[1]), Some("the user greets me"));
    }

    /// Reasoning that led to tool calls rides the one assistant message that
    /// carries them, parallel calls included.
    #[test]
    fn replayed_reasoning_rides_the_tool_calls_it_led_to() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": [
                {"role": "user", "content": "list and read"},
                reasoning_item("run two commands"),
                {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{}"},
                {"type": "function_call", "call_id": "c2", "name": "shell", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "a"},
                {"type": "function_call_output", "call_id": "c2", "output": "b"},
            ]}),
        );
        assert_eq!(chat.messages.len(), 4);
        let assistant = &chat.messages[1];
        assert_eq!(reasoning_of(assistant), Some("run two commands"));
        assert!(assistant.content.is_none());
        assert_eq!(assistant.extra["tool_calls"].as_array().unwrap().len(), 2);
        assert!(matches!(chat.messages[2].role, Role::Tool));
    }

    fn call_item(call_id: &str) -> Value {
        json!({"type": "function_call", "call_id": call_id, "name": "shell", "arguments": "{}"})
    }

    fn output_item(call_id: &str) -> Value {
        json!({"type": "function_call_output", "call_id": call_id, "output": format!("result of {call_id}")})
    }

    /// The context item Codex sends without a `call_id`.
    fn ide_context() -> Value {
        json!({
            "type": "function_call_output", "id": "fco_1", "name": "ide_context",
            "namespace": "agent", "output": "# Context from my IDE setup:\n",
        })
    }

    /// Each message as `role`, or `role:text` for a user turn and
    /// `tool:id` for a result.
    fn outline(chat: &ChatFormat) -> Vec<String> {
        chat.messages
            .iter()
            .map(|m| match m.role {
                Role::Tool => format!("tool:{}", m.tool_call_id.as_deref().unwrap()),
                Role::User => format!("user:{}", m.content_str().trim_end()),
                Role::Assistant => "assistant".into(),
                _ => "system".into(),
            })
            .collect()
    }

    const CONTEXT: &str = "user:# Context from my IDE setup:";

    #[test]
    fn a_tool_output_that_answers_no_call_is_a_user_turn_with_the_output_verbatim() {
        let mut items = vec![ide_context()];
        for id in [json!(null), json!(""), json!("call_unknown")] {
            let mut item = ide_context();
            item["call_id"] = id;
            items.push(item);
        }
        let mut custom = ide_context();
        custom["type"] = json!("custom_tool_call_output");
        items.push(custom);
        for item in items {
            let chat = responses_request_to_chat(
                "m",
                &json!({"input": [
                    {"role": "user", "content": "list"}, call_item("c1"), output_item("c1"),
                    {"role": "assistant", "content": "done"}, item, {"role": "user", "content": "hi"},
                ]}),
            );
            assert_eq!(
                outline(&chat),
                [
                    "user:list",
                    "assistant",
                    "tool:c1",
                    "assistant",
                    CONTEXT,
                    "user:hi"
                ],
                "{item}"
            );
            assert_eq!(
                serde_json::to_value(&chat.messages[4]).unwrap(),
                json!({"role": "user", "content": "# Context from my IDE setup:\n"}),
                "{item}"
            );
            assert_eq!(chat.tool_output_turns, [4]);
        }
    }

    #[test]
    fn a_search_result_for_an_unknown_call_is_a_user_turn() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": [
                {"type": "tool_search_output", "call_id": "gone", "execution": "client", "tools": []},
                {"role": "user", "content": "hi"},
            ]}),
        );
        assert_eq!(
            outline(&chat),
            ["user:No tools matched the search.", "user:hi"]
        );
    }

    /// Only the turn right before an output can have asked for it.
    #[test]
    fn an_output_for_a_call_of_an_earlier_turn_is_a_user_turn() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": [
                call_item("c1"), output_item("c1"), call_item("c2"), output_item("c1"), output_item("c2"),
            ]}),
        );
        assert_eq!(
            outline(&chat),
            [
                "assistant",
                "tool:c1",
                "assistant",
                "tool:c2",
                "user:result of c1"
            ]
        );
    }

    #[test]
    fn an_unpaired_outputs_image_and_file_stay_in_its_user_turn() {
        let mut item = ide_context();
        item["output"] = json!([
            {"type": "input_text", "text": "screen"},
            {"type": "input_image", "image_url": "data:image/png;base64,iVBOR"},
            {"type": "input_file", "file_data": "data:application/pdf;base64,JVBE", "filename": "a.pdf"},
        ]);
        let chat = responses_request_to_chat("m", &json!({"input": [item]}));
        assert_eq!(
            serde_json::to_value(&chat.messages[0].content_blocks).unwrap(),
            json!([
                {"type": "text", "text": "screen"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR"}},
                {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBE", "filename": "a.pdf"}},
            ])
        );
        assert_eq!(chat.messages[0].role, Role::User);
        assert_eq!(chat.messages.len(), 1);
    }

    /// Wherever it lands among a turn's calls and results, the calls stay
    /// one assistant message, answered in full right after it.
    #[test]
    fn an_unpaired_output_never_splits_a_group_of_results() {
        let (a, b, x) = (|| call_item("a"), || call_item("b"), ide_context);
        let (ra, rb) = (|| output_item("a"), || output_item("b"));
        for items in [
            vec![a(), b(), ra(), x(), rb()],
            vec![a(), b(), x(), ra(), rb()],
            vec![a(), x(), b(), ra(), rb()],
            vec![a(), b(), ra(), rb(), x()],
            vec![a(), x(), b(), ra(), reasoning_item(""), rb()],
        ] {
            let mut items = items;
            items.push(json!({"role": "user", "content": "hi"}));
            let chat = responses_request_to_chat("m", &json!({ "input": items }));
            assert_eq!(
                outline(&chat),
                ["assistant", "tool:a", "tool:b", CONTEXT, "user:hi"],
                "{items:?}"
            );
            let calls = chat.messages[0].extra["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 2);
        }
    }

    /// With no result to wait for, it keeps its place between two turns,
    /// also when a later turn reuses the call id.
    #[test]
    fn an_unpaired_output_between_two_turns_keeps_them_apart() {
        for first in [
            vec![call_item("a"), output_item("a")],
            vec![json!({"role": "assistant", "content": "waiting"})],
        ] {
            let mut items = first;
            items.extend([
                ide_context(),
                reasoning_item("next"),
                call_item("a"),
                output_item("a"),
            ]);
            let chat = responses_request_to_chat("m", &json!({ "input": items }));
            let outline = outline(&chat);
            assert_eq!(
                outline[outline.len() - 3..],
                [CONTEXT, "assistant", "tool:a"],
                "{items:?}"
            );
        }
    }

    #[test]
    fn a_reused_call_id_does_not_extend_the_earlier_turn() {
        let items = [
            call_item("a"),
            output_item("a"),
            ide_context(),
            json!({"role": "developer", "content": "note"}),
            call_item("a"),
            output_item("a"),
        ];
        let chat = responses_request_to_chat("m", &json!({ "input": items }));
        assert_eq!(
            outline(&chat),
            [
                "assistant",
                "tool:a",
                CONTEXT,
                "system",
                "assistant",
                "tool:a"
            ]
        );
    }

    #[test]
    fn reasoning_between_two_results_does_not_end_their_turn() {
        let items = [
            call_item("a"),
            call_item("b"),
            output_item("a"),
            ide_context(),
            reasoning_item("thinking"),
            output_item("b"),
        ];
        let chat = responses_request_to_chat("m", &json!({ "input": items }));
        assert_eq!(
            outline(&chat),
            ["assistant", "tool:a", "assistant", "tool:b", CONTEXT]
        );
    }

    #[test]
    fn what_follows_reasoning_ends_the_turn_only_as_another_assistant_turn() {
        for (between, sent) in [
            (json!({"role": "assistant", "content": ""}), None),
            (json!({"role": "user", "content": ""}), None),
            (
                json!({"role": "user", "content": "wait"}),
                Some("user:wait"),
            ),
            (json!({"content": "wait"}), Some("user:wait")),
            (json!("wait"), Some("user:wait")),
        ] {
            let items = [
                call_item("a"),
                call_item("b"),
                output_item("a"),
                reasoning_item("thinking"),
                between,
                output_item("b"),
            ];
            let chat = responses_request_to_chat("m", &json!({ "input": items }));
            let mut expected = vec!["assistant", "tool:a", "assistant"];
            expected.extend(sent);
            expected.push("tool:b");
            assert_eq!(outline(&chat), expected, "{items:?}");
        }
    }

    #[test]
    fn reasoning_of_the_next_turn_ends_the_turn_before_it() {
        let text = json!({"role": "assistant", "content": "next"});
        for (next, tail) in [
            (vec![text.clone()], vec![]),
            (vec![reasoning_item("next"), text], vec![]),
            (
                vec![reasoning_item("next"), call_item("c"), output_item("c")],
                vec!["tool:c"],
            ),
        ] {
            let mut items = vec![call_item("a"), call_item("b"), output_item("a")];
            items.extend(next);
            items.push(output_item("b"));
            let chat = responses_request_to_chat("m", &json!({ "input": items }));
            let mut expected = vec!["assistant", "tool:a", "assistant"];
            expected.extend(tail);
            expected.push("user:result of b");
            assert_eq!(outline(&chat), expected, "{items:?}");
        }
    }

    #[test]
    fn every_result_of_one_call_belongs_to_the_group() {
        let items = [
            call_item("a"),
            output_item("a"),
            ide_context(),
            reasoning_item("thinking"),
            output_item("a"),
        ];
        let chat = responses_request_to_chat("m", &json!({ "input": items }));
        assert_eq!(
            outline(&chat),
            ["assistant", "tool:a", "assistant", "tool:a", CONTEXT]
        );
    }

    #[test]
    fn results_paired_through_reasoning_or_a_signed_id_stay_tool_messages() {
        let signed = signed_id("a", "c2ln", "pk-a");
        for (call, output) in [("a", "a"), (&signed, "a"), ("a", &signed)] {
            let chat = responses_request_to_chat(
                "m",
                &json!({"input": [
                    call_item(call), reasoning_item("thinking"), output_item(output),
                    {"role": "user", "content": "hi"},
                ]}),
            );
            assert_eq!(
                outline(&chat),
                [
                    "assistant",
                    "assistant",
                    &format!("tool:{output}"),
                    "user:hi"
                ]
            );
            assert!(chat.tool_output_turns.is_empty());
        }
    }

    /// An output with nothing in it: a result when it answers a call,
    /// nothing at all when it does not, like an empty user message.
    #[test]
    fn an_empty_unpaired_output_sends_no_empty_user_turn() {
        let mut item = ide_context();
        item["output"] = json!("");
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": [
                call_item("a"), {"type": "function_call_output", "call_id": "a", "output": ""}, item,
            ]}),
        );
        assert_eq!(outline(&chat), ["assistant", "tool:a"]);
    }

    /// The Codex turn shape with tools: the model's text, then the calls it
    /// made in the same turn. They go back as ONE assistant message
    /// carrying both, with the turn's reasoning on it — the shape the model
    /// produced them in.
    #[test]
    fn assistant_text_and_the_calls_that_follow_it_are_one_turn() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": [
                {"role": "user", "content": "list files"},
                reasoning_item("run ls"),
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Running ls."}]},
                {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{}"},
                {"type": "function_call", "call_id": "c2", "name": "shell", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "a"},
                {"type": "function_call_output", "call_id": "c2", "output": "b"},
            ]}),
        );
        assert_eq!(chat.messages.len(), 4);
        let turn = &chat.messages[1];
        assert_eq!(turn.content_str(), "Running ls.");
        assert_eq!(reasoning_of(turn), Some("run ls"));
        let ids: Vec<&str> = turn.extra["tool_calls"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tc| tc["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["c1", "c2"]);
    }

    /// Consecutive reasoning items join in order; `content` text wins over
    /// the summary, `encrypted_content` is never read, and an item with no
    /// readable text replays nothing.
    #[test]
    fn replayed_reasoning_text_prefers_content_and_joins_consecutive_items() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": [
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "summary"}],
                 "content": [{"type": "reasoning_text", "text": " full thought "}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "a"}, {"type": "summary_text", "text": "b"}]},
                {"type": "reasoning", "summary": [], "encrypted_content": "ciphertext"},
                {"role": "assistant", "content": "done"},
            ]}),
        );
        assert_eq!(chat.messages.len(), 1);
        assert_eq!(reasoning_of(&chat.messages[0]), Some("full thought\na\nb"));
        assert!(!serde_json::to_string(&chat.messages)
            .unwrap()
            .contains("ciphertext"));
    }

    /// A bare-string `content` is not a shape the input mask rewrites, so it
    /// is never replayed; the summary is used instead.
    #[test]
    fn a_bare_string_reasoning_content_is_not_replayed() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": [
                {"type": "reasoning", "content": "raw a@x.com", "summary": [{"type": "summary_text", "text": "masked"}]},
                {"role": "assistant", "content": "done"},
            ]}),
        );
        assert_eq!(reasoning_of(&chat.messages[0]), Some("masked"));
    }

    /// Reasoning that no assistant message follows is still passed back, as
    /// an assistant message of its own ahead of the turn that came next.
    #[test]
    fn replayed_reasoning_without_a_following_answer_stays_its_own_message() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": [
                {"role": "user", "content": "q1"},
                reasoning_item("thinking, then interrupted"),
                {"role": "user", "content": "q2"},
            ]}),
        );
        assert_eq!(chat.messages.len(), 3);
        assert!(matches!(chat.messages[1].role, Role::Assistant));
        assert_eq!(chat.messages[1].content.as_deref(), Some(""));
        assert_eq!(
            reasoning_of(&chat.messages[1]),
            Some("thinking, then interrupted")
        );
        assert!(matches!(chat.messages[2].role, Role::User));
        // Bridges with no slot for it skip exactly this message.
        assert!(chat.messages[1].is_silent_turn());
    }

    // ── Namespace tools ──────────────────────────────────────────

    fn multi_agent_namespace() -> Value {
        json!({
            "type": "namespace",
            "name": "multi_agent_v1",
            "description": "Tools for spawning and managing sub-agents.",
            "tools": [
                {"type": "function", "name": "spawn_agent", "description": "Spawn one.",
                 "strict": false, "parameters": {"type": "object", "properties": {"task": {"type": "string"}}}},
                {"type": "function", "name": "close_agent",
                 "parameters": {"type": "object", "properties": {"target": {"type": "string"}}}},
                {"type": "custom", "name": "note"},
                {"type": "web_search"},
            ],
        })
    }

    #[test]
    fn namespace_function_and_custom_sub_tools_flatten_into_prefixed_chat_tools() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": "go", "tools": [
                {"type": "function", "name": "exec_command", "parameters": {"type": "object"}},
                multi_agent_namespace(),
                {"type": "web_search", "external_web_access": true},
            ]}),
        );
        let tools = chat.extra["tools"].as_array().unwrap();
        let names: Vec<&str> = tools
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "exec_command",
                "multi_agent_v1__spawn_agent",
                "multi_agent_v1__close_agent",
                "multi_agent_v1__note"
            ]
        );
        assert_eq!(
            tools[1]["function"]["description"],
            "Tools for spawning and managing sub-agents.\n\nSpawn one."
        );
        assert_eq!(
            tools[2]["function"]["description"],
            "Tools for spawning and managing sub-agents."
        );
        assert_eq!(
            tools[1]["function"]["parameters"]["properties"]["task"]["type"],
            "string"
        );
    }

    /// A sub-tool whose flattened name a top-level function already has is
    /// not offered twice, and a call to that name stays the top-level one.
    #[test]
    fn a_flattened_name_taken_by_a_top_level_function_is_not_offered_twice() {
        let body = json!({"input": "go", "tools": [
            {"type": "function", "name": "ns__a"},
            {"type": "namespace", "name": "ns", "tools": [{"type": "function", "name": "a"}]},
        ]});
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(chat.extra["tools"].as_array().unwrap().len(), 1);
        let reply = ResponsesReplyContext::from_request(&body);
        assert_eq!(
            reply.tool_call("ns__a"),
            ReplyToolCall {
                custom: false,
                name: "ns__a",
                namespace: None
            }
        );
        // The bare name is unambiguous, so it still maps to the sub-tool.
        assert_eq!(
            reply.tool_call("a"),
            ReplyToolCall {
                custom: false,
                name: "a",
                namespace: Some("ns")
            }
        );
    }

    /// A replayed call to a namespace sub-tool goes back under the name the
    /// model was offered it as.
    #[test]
    fn a_replayed_namespace_call_uses_the_flattened_name() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": [
                {"type": "function_call", "call_id": "c1", "name": "spawn_agent",
                 "namespace": "multi_agent_v1", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"},
            ]}),
        );
        assert_eq!(
            chat.messages[0].extra["tool_calls"][0]["function"]["name"],
            "multi_agent_v1__spawn_agent"
        );
    }

    /// A forced choice of a namespace sub-tool names the tool the model
    /// was actually offered.
    #[test]
    fn a_forced_namespace_choice_names_the_flattened_tool() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": "go", "tools": [multi_agent_namespace()],
                    "tool_choice": {"type": "function", "name": "spawn_agent", "namespace": "multi_agent_v1"}}),
        );
        assert_eq!(
            chat.extra["tool_choice"],
            json!({"type": "function", "function": {"name": "multi_agent_v1__spawn_agent"}})
        );
    }

    fn namespace_reply() -> ResponsesReplyContext {
        ResponsesReplyContext::from_request(&json!({"tools": [multi_agent_namespace()]}))
    }

    #[test]
    fn non_streaming_namespace_call_returns_the_sub_tool_and_its_namespace() {
        let tcs = json!([
            {"id": "c1", "type": "function", "function": {"name": "multi_agent_v1__spawn_agent", "arguments": "{}"}},
            {"id": "c2", "type": "function", "function": {"name": "close_agent", "arguments": "{}"}},
            {"id": "c3", "type": "function", "function": {"name": "shell", "arguments": "{}"}},
        ]);
        let resp = chat_response_with(None, Some(tcs), FinishReason::ToolCalls);
        let out = chat_response_to_responses_json(&resp, "m", 1, &namespace_reply());
        let output = out["output"].as_array().unwrap();
        assert_eq!(output[0]["name"], "spawn_agent");
        assert_eq!(output[0]["namespace"], "multi_agent_v1");
        // A model answering with the bare, unambiguous name is understood.
        assert_eq!(output[1]["name"], "close_agent");
        assert_eq!(output[1]["namespace"], "multi_agent_v1");
        // Anything else is an ordinary function call with no namespace.
        assert_eq!(output[2]["name"], "shell");
        assert!(output[2].get("namespace").is_none());
    }

    #[test]
    fn streaming_namespace_call_announces_and_closes_the_sub_tool() {
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, namespace_reply());
        let mut events = enc.next_events(&ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                tool_calls: Some(vec![json!({
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "multi_agent_v1__spawn_agent", "arguments": "{\"task\":"},
                })]),
                ..Default::default()
            },
            finish_reason: None,
            usage: None,
            service_tier: None,
            accounting_usage: None,
        });
        events.extend(finish(
            &mut enc,
            &ChatChunk {
                provider_fields: Default::default(),
                choice_index: 0,
                logprobs: None,
                id: "c".into(),
                model: "m".into(),
                delta: ChatDelta {
                    tool_calls: Some(vec![
                        json!({"index": 0, "function": {"arguments": "\"x\"}"}}),
                    ]),
                    ..Default::default()
                },
                finish_reason: Some(FinishReason::ToolCalls),
                usage: Some(UsageStats::new(3, 2)),
                service_tier: None,
                accounting_usage: None,
            },
        ));
        let item_of = |t: &str| {
            events
                .iter()
                .find(|e| e.event_type == t)
                .map(|e| e.data["item"].clone())
                .unwrap()
        };
        for item in [
            item_of("response.output_item.added"),
            item_of("response.output_item.done"),
        ] {
            assert_eq!(item["type"], "function_call");
            assert_eq!(item["name"], "spawn_agent");
            assert_eq!(item["namespace"], "multi_agent_v1");
        }
        assert_eq!(
            item_of("response.output_item.done")["arguments"],
            "{\"task\":\"x\"}"
        );
        let completed = &events.last().unwrap().data["response"]["output"][0];
        assert_eq!(completed["name"], "spawn_agent");
        assert_eq!(completed["namespace"], "multi_agent_v1");
    }

    // ── Full Response object ─────────────────────────────────────

    /// Every top-level member the Responses API requires of a Response.
    const RESPONSE_MEMBERS: [&str; 30] = [
        "id",
        "object",
        "created_at",
        "completed_at",
        "status",
        "incomplete_details",
        "model",
        "previous_response_id",
        "instructions",
        "output",
        "error",
        "tools",
        "tool_choice",
        "truncation",
        "parallel_tool_calls",
        "text",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "top_logprobs",
        "temperature",
        "reasoning",
        "usage",
        "max_output_tokens",
        "max_tool_calls",
        "store",
        "background",
        "service_tier",
        "metadata",
        "safety_identifier",
    ];

    fn assert_full_response(r: &Value) {
        for key in RESPONSE_MEMBERS.iter().chain(["prompt_cache_key"].iter()) {
            assert!(r.get(*key).is_some(), "Response object lacks `{key}`: {r}");
        }
    }

    /// A Response object reports the request's own settings, and the API's
    /// default where the request left one out.
    #[test]
    fn the_response_object_echoes_the_request_and_defaults_the_rest() {
        let request = json!({
            "model": "m",
            "instructions": "be terse",
            "input": "hi",
            "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}, multi_agent_namespace()],
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "temperature": 0.2,
            "max_output_tokens": 64,
            "reasoning": {"effort": "high", "summary": "auto"},
            "store": false,
            "prompt_cache_key": "session-1",
            "text": null,
            "previous_response_id": null,
        });
        let resp = chat_response_with(Some("hello"), None, FinishReason::Stop);
        let out = chat_response_to_responses_json(
            &resp,
            "m",
            1,
            &ResponsesReplyContext::from_request(&request),
        );
        assert_full_response(&out);
        assert_eq!(out["instructions"], "be terse");
        assert_eq!(out["parallel_tool_calls"], false);
        assert_eq!(out["temperature"], 0.2);
        assert_eq!(out["max_output_tokens"], 64);
        assert_eq!(
            out["reasoning"],
            json!({"effort": "high", "summary": "auto"})
        );
        assert_eq!(out["store"], false);
        assert_eq!(out["prompt_cache_key"], "session-1");
        // A function tool carries every member the API defines for it; any
        // other tool is echoed as sent.
        assert_eq!(
            out["tools"][0],
            json!({"type": "function", "name": "f", "parameters": {"type": "object"},
                   "description": null, "strict": null})
        );
        assert_eq!(out["tools"][1], multi_agent_namespace());
        // Defaults for what the request left out, or sent as null.
        assert_eq!(out["text"], json!({"format": {"type": "text"}}));
        assert_eq!(out["truncation"], "disabled");
        assert_eq!(out["top_p"], 1.0);
        assert_eq!(out["previous_response_id"], Value::Null);
        assert_eq!(out["metadata"], json!({}));
        assert_eq!(out["error"], Value::Null);
        assert_eq!(out["incomplete_details"], Value::Null);
        assert!(out["completed_at"].as_i64().is_some());
    }

    /// `service_tier` reports what the upstream served on, never what the
    /// request asked for: an OpenAI-shape upstream's own value, otherwise
    /// `"default"` — including for another protocol's tier, which is not in
    /// the Responses vocabulary.
    #[test]
    fn service_tier_reports_the_served_tier_not_the_requested_one() {
        use aisix_gateway::ServiceTier;
        let reply = ResponsesReplyContext::from_request(&json!({"service_tier": "priority"}));
        let body = |tier| {
            let mut resp = chat_response_with(Some("hi"), None, FinishReason::Stop);
            resp.service_tier = tier;
            chat_response_to_responses_json(&resp, "m", 1, &reply)["service_tier"].clone()
        };
        assert_eq!(body(None), "default");
        assert_eq!(body(Some(ServiceTier::OpenAi("flex".into()))), "flex");
        assert_eq!(
            body(Some(ServiceTier::Native("priority".into()))),
            "default"
        );

        let tiers = |tier: Option<ServiceTier>| {
            let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, reply.clone());
            let mut first = content_chunk("hi");
            first.service_tier = tier;
            let mut events = enc.next_events(&first);
            events.extend(finish(&mut enc, &finish_chunk(Some(UsageStats::new(3, 1)))));
            events
                .iter()
                .filter_map(|e| e.data.get("response"))
                .map(|r| r["service_tier"].clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            tiers(Some(ServiceTier::OpenAi("scale".into()))),
            vec![json!("scale"); 3]
        );
        assert_eq!(tiers(None), vec![json!("default"); 3]);
        assert_eq!(
            tiers(Some(ServiceTier::Native("fast".into()))),
            vec![json!("default"); 3]
        );
    }

    /// Every lifecycle event carries the full object too, `usage: null`
    /// until the response has finished.
    #[test]
    fn every_lifecycle_event_carries_the_full_response_object() {
        let mut enc = ResponsesSseEncoder::new(
            "resp_1",
            "m",
            0,
            ResponsesReplyContext::from_request(&json!({"instructions": "sys"})),
        );
        let mut events = enc.next_events(&content_chunk("hi"));
        events.extend(finish(&mut enc, &finish_chunk(Some(UsageStats::new(3, 1)))));
        let lifecycle: Vec<&ResponsesSseEvent> = events
            .iter()
            .filter(|e| e.data.get("response").is_some())
            .collect();
        assert_eq!(
            lifecycle.iter().map(|e| e.event_type).collect::<Vec<_>>(),
            [
                "response.created",
                "response.in_progress",
                "response.completed"
            ]
        );
        for e in &lifecycle {
            assert_full_response(&e.data["response"]);
            assert_eq!(e.data["response"]["instructions"], "sys");
        }
        assert_eq!(lifecycle[0].data["response"]["usage"], Value::Null);
        assert_eq!(lifecycle[0].data["response"]["completed_at"], Value::Null);
        assert_eq!(lifecycle[2].data["response"]["usage"]["input_tokens"], 3);

        let failed = ResponsesSseEncoder::new("resp_2", "m", 0, no_custom_tools())
            .failed_event("upstream_error", "boom");
        assert_full_response(&failed.data["response"]);
    }

    // ── Stream ends ──────────────────────────────────────────────

    /// Run `chunks` through the relay with no guardrail and return its SSE
    /// events plus the end-of-stream usage record.
    async fn relay(
        chunks: Vec<Result<ChatChunk, aisix_gateway::BridgeError>>,
    ) -> (Vec<(String, Value)>, ResponsesStreamCompletion) {
        let (tx, rx) = std::sync::mpsc::channel();
        let body = build_responses_bridge_stream(
            Box::pin(futures::stream::iter(chunks)),
            ResponsesSseEncoder::new("resp_1", "m", 0, no_custom_tools()),
            Instant::now(),
            Instant::now(),
            None,
            false,
            usize::MAX,
            false,
            "m".to_string(),
            None,
            None,
            move |comp| tx.send(comp).unwrap(),
        );
        let bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
        (sse_events(&bytes), rx.recv().unwrap())
    }

    fn event_names(events: &[(String, Value)]) -> Vec<&str> {
        events.iter().map(|(e, _)| e.as_str()).collect()
    }

    /// A stream that ends before carrying any piece of a response — here a
    /// usage-only frame — fails with a retryable code instead of completing
    /// with an empty output. Nothing went out before the failure, so it
    /// opens the stream with `response.created` + `response.in_progress`.
    #[tokio::test]
    async fn an_empty_upstream_stream_fails_instead_of_completing() {
        let usage_only = ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta::default(),
            finish_reason: None,
            usage: Some(UsageStats::new(10, 0)),
            service_tier: None,
            accounting_usage: None,
        };
        let (events, comp) = relay(vec![Ok(usage_only)]).await;
        assert_eq!(event_names(&events), FAILED_BEFORE_ANY_OUTPUT);
        assert_opened_then_failed(&events);
        assert_eq!(events[2].1["code"], "upstream_error");
        let failed = &events[3].1["response"];
        assert_eq!(failed["status"], "failed");
        assert_eq!(failed["error"]["code"], "upstream_error");
        assert_eq!(failed["error"]["message"], events[2].1["message"]);
        // Accounted like any upstream failure mid-relay.
        assert!(!comp.reached_end);

        let (events, _) = relay(Vec::new()).await;
        assert_eq!(event_names(&events), FAILED_BEFORE_ANY_OUTPUT);
        assert_opened_then_failed(&events);
    }

    const FAILED_BEFORE_ANY_OUTPUT: [&str; 4] = [
        "response.created",
        "response.in_progress",
        "error",
        "response.failed",
    ];

    /// The opening pair carries the same in-progress Response the failure
    /// then ends, and the sequence runs 0..n without a gap.
    fn assert_opened_then_failed(events: &[(String, Value)]) {
        for (i, (_, data)) in events.iter().enumerate() {
            assert_eq!(data["sequence_number"], i as u64);
        }
        for (_, data) in &events[..2] {
            assert_eq!(data["response"]["id"], "resp_1");
            assert_eq!(data["response"]["status"], "in_progress");
            assert_eq!(data["response"]["output"], json!([]));
        }
        assert_eq!(events[3].1["response"]["id"], "resp_1");
        assert_eq!(events[3].1["response"]["status"], "failed");
    }

    /// An upstream failure before the first chunk is also the first thing
    /// the client receives, so it opens the stream the same way.
    #[tokio::test]
    async fn a_transport_error_before_any_chunk_opens_the_stream_then_fails() {
        let (events, _) = relay(vec![Err(aisix_gateway::BridgeError::Transport(
            "connection reset".into(),
        ))])
        .await;
        assert_eq!(event_names(&events), FAILED_BEFORE_ANY_OUTPUT);
        assert_opened_then_failed(&events);
        assert_eq!(events[2].1["code"], "transport_error");
    }

    /// A stream that produced content and then simply ended keeps
    /// completing: the caller has an answer, only its finish was not
    /// reported.
    #[tokio::test]
    async fn a_stream_with_content_but_no_finish_still_completes() {
        let (events, comp) = relay(vec![Ok(content_chunk("partial"))]).await;
        assert_eq!(event_names(&events).last(), Some(&"response.completed"));
        assert!(comp.reached_end);
    }

    /// The upstream sent its finish reason and the connection then dropped
    /// before the usage frame: nothing the caller asked for is missing, so
    /// the response completes rather than fails.
    #[tokio::test]
    async fn a_transport_error_after_the_finish_reason_completes_the_response() {
        let (events, comp) = relay(vec![
            Ok(content_chunk("whole answer")),
            Ok(finish_chunk(None)),
            Err(aisix_gateway::BridgeError::Transport(
                "unexpected EOF".into(),
            )),
        ])
        .await;
        let names = event_names(&events);
        assert_eq!(names.last(), Some(&"response.completed"));
        assert!(!names.contains(&"error"));
        assert!(comp.reached_end);
    }

    /// Every way the upstream can fail while the terminal event waits for the
    /// trailing usage frame completes the response, on the usage reported so
    /// far.
    #[tokio::test]
    async fn a_failure_after_the_finish_reason_keeps_the_usage_reported_so_far() {
        use aisix_gateway::{BridgeError, UpstreamWire};
        for failure in [
            BridgeError::Transport("unexpected EOF".into()),
            BridgeError::Timeout {
                elapsed_ms: 1,
                cause: String::new(),
            },
            BridgeError::UpstreamDecode("not a chunk".into()),
            BridgeError::UpstreamInBand {
                status: Some(502),
                message: "overloaded".into(),
                parsed: None,
                wire: UpstreamWire::OpenAI,
            },
        ] {
            let (events, comp) = relay(vec![
                Ok(content_chunk("whole answer")),
                Ok(finish_chunk(Some(UsageStats::new(4823, 8)))),
                Err(failure),
            ])
            .await;
            let names = event_names(&events);
            assert_eq!(
                names.iter().filter(|n| **n == "response.completed").count(),
                1
            );
            assert!(!names.contains(&"error"));
            let usage = &events.last().unwrap().1["response"]["usage"];
            assert_eq!(usage["input_tokens"], 4823);
            assert_eq!(usage["output_tokens"], 8);
            assert!(comp.reached_end && comp.failure.is_none());
            assert_eq!((comp.prompt_tokens, comp.completion_tokens), (4823, 8));
        }
    }

    /// The same drop BEFORE the finish reason is a failure: the flat error
    /// frame, then `response.failed` carrying the same code and message.
    #[tokio::test]
    async fn a_transport_error_before_the_finish_reason_fails_the_response() {
        let (events, _) = relay(vec![
            Ok(content_chunk("half an ans")),
            Err(aisix_gateway::BridgeError::Transport(
                "unexpected EOF".into(),
            )),
        ])
        .await;
        let names = event_names(&events);
        assert_eq!(&names[names.len() - 2..], ["error", "response.failed"]);
        // Already opened by the content chunk: not opened a second time.
        assert_eq!(
            names.iter().filter(|n| **n == "response.created").count(),
            1
        );
        let (error, failed) = (&events[events.len() - 2].1, &events[events.len() - 1].1);
        assert_eq!(error["code"], "transport_error");
        assert_eq!(failed["response"]["error"]["code"], "transport_error");
        assert_eq!(failed["response"]["error"]["message"], error["message"]);
        assert_eq!(failed["response"]["output"], json!([]));
    }

    /// The Codex CLI's lite-mode request: no top-level `tools`, its tools in
    /// an `additional_tools` input item, all of them in the `functions`
    /// namespace, one of them freeform.
    fn codex_lite_body() -> Value {
        json!({
            "input": [
                {"type": "additional_tools", "role": "developer", "id": "at_1", "tools": [
                    {"type": "namespace", "name": "functions", "description": "Tools.", "tools": [
                        {"type": "custom", "name": "exec", "description": "Run code.",
                         "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"}},
                        {"type": "function", "name": "wait", "description": "Wait.",
                         "parameters": {"type": "object", "properties": {"ms": {"type": "number"}}}},
                    ]},
                ]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            ],
            "tool_choice": "auto",
            "parallel_tool_calls": true,
        })
    }

    #[test]
    fn additional_tools_items_declare_tools_and_are_not_messages() {
        let chat = responses_request_to_chat("m", &codex_lite_body());
        assert_eq!(chat.messages.len(), 1);
        assert!(matches!(chat.messages[0].role, Role::User));
        let tools = chat.extra["tools"].as_array().unwrap();
        let names: Vec<&str> = tools
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["functions__exec", "functions__wait"]);
        // The freeform member takes one string, and keeps its grammar and
        // the namespace's description.
        assert_eq!(
            tools[0]["function"]["parameters"],
            custom_tool_parameters("exec")
        );
        let exec_description = tools[0]["function"]["description"].as_str().unwrap();
        assert!(exec_description.starts_with("Tools.\n\nRun code."));
        assert!(exec_description.contains("start: /.+/"));
        assert_eq!(tools[1]["function"]["description"], "Tools.\n\nWait.");
        assert_eq!(chat.extra["tool_choice"], "auto");
        assert_eq!(chat.extra["parallel_tool_calls"], true);
    }

    #[test]
    fn additional_tools_merge_with_top_level_tools_and_each_other() {
        let body = json!({
            "tools": [{"type": "function", "name": "top"}],
            "input": [
                {"type": "additional_tools", "tools": [{"type": "function", "name": "first"}]},
                "hi",
                {"type": "additional_tools", "tools": [{"type": "custom", "name": "second"}]},
            ],
        });
        let chat = responses_request_to_chat("m", &body);
        let names: Vec<&str> = chat.extra["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["top", "first", "second"]);
        let reply = ResponsesReplyContext::from_request(&body);
        assert!(reply.tool_call("second").custom);
    }

    #[test]
    fn a_namespace_custom_call_maps_back_to_its_namespace() {
        let reply = ResponsesReplyContext::from_request(&codex_lite_body());
        let expected = ReplyToolCall {
            custom: true,
            name: "exec",
            namespace: Some("functions"),
        };
        assert_eq!(reply.tool_call("functions__exec"), expected);
        // A model answering with the bare name is mapped back the same way.
        assert_eq!(reply.tool_call("exec"), expected);
        assert_eq!(
            reply.tool_call("functions__wait"),
            ReplyToolCall {
                custom: false,
                name: "wait",
                namespace: Some("functions")
            }
        );
    }

    /// The Codex CLI re-declares a tool whose schema changed in a later
    /// `additional_tools` item and leaves the earlier one in the history:
    /// the model is offered the tool once, under the later schema.
    #[test]
    fn a_tool_redeclared_with_a_new_schema_is_offered_once_with_it() {
        let mut body = codex_lite_body();
        body["input"].as_array_mut().unwrap().push(json!(
            {"type": "additional_tools", "role": "developer", "tools": [
                {"type": "namespace", "name": "functions", "description": "Tools.", "tools": [
                    {"type": "custom", "name": "exec", "description": "Run code, v2."},
                ]},
            ]}
        ));
        let chat = responses_request_to_chat("m", &body);
        let tools = chat.extra["tools"].as_array().unwrap();
        let names: Vec<&str> = tools
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["functions__exec", "functions__wait"]);
        assert_eq!(
            tools[0]["function"]["description"],
            "Tools.\n\nRun code, v2."
        );
        // The bare name still maps back: it is declared once.
        let reply = ResponsesReplyContext::from_request(&body);
        assert_eq!(
            reply.tool_call("exec"),
            ReplyToolCall {
                custom: true,
                name: "exec",
                namespace: Some("functions")
            }
        );
    }

    /// A top-level `custom` tool keeps its name over a namespace sub-tool
    /// flattened onto the same one, as a top-level function does.
    #[test]
    fn a_flattened_name_taken_by_a_top_level_custom_tool_is_not_offered_twice() {
        let body = json!({"input": "go", "tools": [
            {"type": "custom", "name": "ns__a"},
            {"type": "namespace", "name": "ns", "tools": [{"type": "custom", "name": "a"}]},
        ]});
        let chat = responses_request_to_chat("m", &body);
        assert_eq!(chat.extra["tools"].as_array().unwrap().len(), 1);
        let reply = ResponsesReplyContext::from_request(&body);
        assert_eq!(
            reply.tool_call("ns__a"),
            ReplyToolCall {
                custom: true,
                name: "ns__a",
                namespace: None
            }
        );
    }

    #[test]
    fn a_replayed_namespace_custom_call_uses_the_flattened_name() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": [
                {"type": "custom_tool_call", "call_id": "c1", "name": "exec",
                 "namespace": "functions", "input": "ls"},
                {"type": "custom_tool_call_output", "call_id": "c1", "output": "ok"},
            ]}),
        );
        let call = &chat.messages[0].extra["tool_calls"][0]["function"];
        assert_eq!(call["name"], "functions__exec");
        assert_eq!(call["arguments"], wrap_custom_tool_input("ls"));
    }

    /// A Codex-shaped request with a client tool search: the declaration
    /// (in `additional_tools`, as lite mode sends it), and a search the
    /// client already ran that loaded two deferred MCP tools.
    fn tool_search_request() -> Value {
        json!({
            "model": "m",
            "input": [
                {"type": "additional_tools", "role": "developer", "tools": [
                    {"type": "function", "name": "shell", "parameters": {"type": "object"}},
                    {"type": "tool_search", "execution": "client", "description": "Find tools.",
                     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}},
                ]},
                {"role": "user", "content": "read the docs"},
                {"type": "tool_search_call", "call_id": "ts_1", "execution": "client",
                 "status": "completed", "arguments": {"query": "docs", "limit": 8}},
                {"type": "tool_search_output", "call_id": "ts_1", "execution": "client",
                 "status": "completed", "tools": [
                    {"type": "namespace", "name": "mcp__docs", "description": "Docs server.", "tools": [
                        {"type": "function", "name": "read", "description": "Read a page.",
                         "defer_loading": true, "parameters": {"type": "object"}},
                        {"type": "function", "name": "search", "defer_loading": true,
                         "parameters": {"type": "object"}},
                    ]},
                ]},
            ],
        })
    }

    #[test]
    fn a_client_tool_search_and_its_history_reach_the_chat_model() {
        let chat = responses_request_to_chat("m", &tool_search_request());
        let tools = &chat.extra["tools"];
        let names: Vec<&str> = tools
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "shell",
                "tool_search",
                "mcp__docs__read",
                "mcp__docs__search"
            ]
        );
        assert_eq!(tools[1]["function"]["description"], "Find tools.");
        assert!(!tools.to_string().contains("defer_loading"));

        let call = &chat.messages[1];
        assert!(matches!(call.role, Role::Assistant));
        let tc = &call.extra["tool_calls"][0];
        assert_eq!(tc["id"], "ts_1");
        assert_eq!(tc["function"]["name"], "tool_search");
        let args: Value =
            serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"query": "docs", "limit": 8}));
        let result = &chat.messages[2];
        assert!(matches!(result.role, Role::Tool));
        assert_eq!(result.tool_call_id.as_deref(), Some("ts_1"));
        let text = result.content.as_deref().unwrap();
        assert!(text.contains("mcp__docs__read") && text.contains("mcp__docs__search"));
    }

    #[test]
    fn a_hosted_tool_search_is_still_not_offered_to_a_chat_model() {
        let chat = responses_request_to_chat(
            "m",
            &json!({"input": "hi", "tools": [{"type": "tool_search"}]}),
        );
        assert!(chat.extra.get("tools").is_none());
    }

    #[test]
    fn non_streaming_calls_to_the_search_and_a_loaded_tool_come_back_as_codex_items() {
        let reply = ResponsesReplyContext::from_request(&tool_search_request());
        let resp = chat_response_with(
            None,
            Some(json!([
                {"id": "c1", "type": "function",
                 "function": {"name": "tool_search", "arguments": "{\"query\":\"wiki\"}"}},
                {"id": "c2", "type": "function",
                 "function": {"name": "mcp__docs__read", "arguments": "{}"}},
                {"id": "c3", "type": "function",
                 "function": {"name": "tool_search", "arguments": "not json"}},
            ])),
            FinishReason::ToolCalls,
        );
        let out = chat_response_to_responses_json(&resp, "m", 0, &reply);
        let search = &out["output"][0];
        assert_eq!(search["type"], "tool_search_call");
        assert_eq!(search["execution"], "client");
        assert_eq!(search["call_id"], "c1");
        assert_eq!(search["arguments"], json!({"query": "wiki"}));
        assert_eq!(search["status"], "completed");
        assert!(search["id"].as_str().unwrap().starts_with("tsc_"));
        let loaded = &out["output"][1];
        assert_eq!(loaded["type"], "function_call");
        assert_eq!(loaded["namespace"], "mcp__docs");
        assert_eq!(loaded["name"], "read");
        let broken = &out["output"][2];
        assert_eq!(broken["arguments"], json!({}));
        assert_eq!(broken["status"], "incomplete");
    }

    /// Without a client `tool_search` declared, a function the model calls
    /// `tool_search` is an ordinary function call.
    #[test]
    fn a_tool_search_call_needs_a_declared_client_search() {
        let reply = ResponsesReplyContext::from_request(&json!({"tools": [
            {"type": "function", "name": "tool_search"},
        ]}));
        let resp = chat_response_with(
            None,
            Some(json!([{"id": "c1", "type": "function",
                "function": {"name": "tool_search", "arguments": "{}"}}])),
            FinishReason::ToolCalls,
        );
        let out = chat_response_to_responses_json(&resp, "m", 0, &reply);
        assert_eq!(out["output"][0]["type"], "function_call");
    }

    #[test]
    fn streaming_search_call_is_announced_then_done_with_no_argument_events() {
        let reply = ResponsesReplyContext::from_request(&tool_search_request());
        let mut enc = ResponsesSseEncoder::new("resp_1", "m", 0, reply);
        let tool_chunk = |tc: Value, finish: Option<FinishReason>| ChatChunk {
            provider_fields: Default::default(),
            choice_index: 0,
            logprobs: None,
            id: "c".into(),
            model: "m".into(),
            delta: ChatDelta {
                tool_calls: Some(vec![tc]),
                ..Default::default()
            },
            finish_reason: finish,
            usage: Some(UsageStats::new(4, 6)),
            service_tier: None,
            accounting_usage: None,
        };
        let mut all = enc.next_events(&tool_chunk(
            json!({"index": 0, "id": "call_s", "type": "function",
                "function": {"name": "tool_search", "arguments": "{\"query\""}}),
            None,
        ));
        all.extend(finish(
            &mut enc,
            &tool_chunk(
                json!({"index": 0, "function": {"arguments": ":\"docs\"}"}}),
                Some(FinishReason::ToolCalls),
            ),
        ));
        assert_eq!(
            types_of(&all),
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.output_item.done",
                "response.completed",
            ]
        );
        let added = &all[2].data["item"];
        assert_eq!(added["type"], "tool_search_call");
        assert_eq!(added["status"], "in_progress");
        assert_eq!(added["arguments"], json!({}));
        let done = &all[3].data["item"];
        assert_eq!(done["type"], "tool_search_call");
        assert_eq!(done["execution"], "client");
        assert_eq!(done["call_id"], "call_s");
        assert_eq!(done["arguments"], json!({"query": "docs"}));
        assert_eq!(done["status"], "completed");
        assert_eq!(done["id"], added["id"]);
        assert_eq!(all[4].data["response"]["output"][0], *done);
    }
}
