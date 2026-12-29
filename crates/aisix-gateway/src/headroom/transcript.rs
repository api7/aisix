use std::borrow::Cow;
use std::collections::HashSet;

use bytes::Bytes;
use serde_json::{json, Value};

use super::{responses_view, Failure, Wire, RETRIEVE};

pub(super) struct Transcript {
    original: Value,
    wire: Wire,
    key: &'static str,
    slots: Vec<String>,
    frozen: usize,
    auto_cache_markers: bool,
}

impl Transcript {
    /// `question`: the text of the user's latest turn, when the last user
    /// row of the body is not it ([`super::note_question`]).
    /// `auto_cache_markers`: the breakpoints are the gateway's own
    /// ([`super::note_auto_cache_markers`]) and freeze nothing.
    pub(super) fn new(
        wire: Wire,
        original: Value,
        question: Option<&str>,
        auto_cache_markers: bool,
    ) -> Option<Self> {
        if original.get("background").and_then(Value::as_bool) == Some(true) {
            return None;
        }
        let key = history_key(wire);
        let rows = original.get(key)?.as_array()?;
        let frozen = if matches!(wire, Wire::Messages | Wire::Converse)
            && original
                .get("cache_control")
                .is_some_and(|value| !value.is_null())
        {
            rows.len()
        } else if auto_cache_markers {
            0
        } else {
            rows.iter().rposition(has_breakpoint).map_or(0, |i| i + 1)
        };
        let latest_user = question
            .and_then(|text| {
                rows.iter()
                    .rposition(|row| is_user(row) && holds_text(row, text))
            })
            .or_else(|| rows.iter().rposition(is_user));
        let latest_assistant = rows.iter().rposition(is_assistant);
        // A tool exchange is protected as a whole: the results of a call made
        // in the cached prefix, by the latest assistant turn, or alongside a
        // retrieval call stay verbatim. The Responses API represents parallel
        // function calls as adjacent items, so those form one exchange.
        let mut pinned = HashSet::new();
        let mut start = 0;
        while start < rows.len() {
            let mut end = start + 1;
            if wire == Wire::Responses && !calls(&rows[start]).is_empty() {
                while end < rows.len() && !calls(&rows[end]).is_empty() {
                    end += 1;
                }
            }
            let exchange: Vec<_> = rows[start..end].iter().flat_map(calls).collect();
            if start < frozen
                || latest_assistant.is_some_and(|i| (start..end).contains(&i))
                || exchange.iter().any(|(_, name)| *name == RETRIEVE)
            {
                pinned.extend(exchange.into_iter().map(|(id, _)| id));
            }
            start = end;
        }
        let mut slots = Vec::new();
        for (i, row) in rows.iter().enumerate().skip(frozen) {
            if Some(i) == latest_user
                || is_tool_media(row)
                || is_assistant(row)
                || matches!(row["role"].as_str(), Some("system" | "developer"))
                || result_id(row).is_some_and(|id| pinned.contains(id))
            {
                continue;
            }
            let path = format!("/{key}/{i}");
            if wire == Wire::Responses && row["type"].as_str().is_some_and(is_responses_tool_result)
            {
                text_slots(&row["output"], &format!("{path}/output"), &mut slots);
            } else if wire == Wire::Gemini {
                native_slots(row, &path, "parts", "functionResponse", &mut slots, &pinned);
            } else if wire == Wire::Converse {
                native_slots(row, &path, "content", "toolResult", &mut slots, &pinned);
            } else if matches!(row["role"].as_str(), Some("user" | "tool" | "function")) {
                text_slots(&row["content"], &format!("{path}/content"), &mut slots);
                if wire == Wire::Messages {
                    if let Some(parts) = row["content"].as_array() {
                        for (j, part) in parts.iter().enumerate() {
                            if part["type"] == "tool_result"
                                && !result_id(part).is_some_and(|id| pinned.contains(id))
                            {
                                text_slots(
                                    &part["content"],
                                    &format!("{path}/content/{j}/content"),
                                    &mut slots,
                                );
                            }
                        }
                    }
                }
            }
        }
        (!slots.is_empty()).then_some(Self {
            original,
            wire,
            key,
            slots,
            frozen,
            auto_cache_markers,
        })
    }

    pub(super) fn allows_retrieval(&self) -> bool {
        let o = &self.original;
        let tools = o["tools"].as_array();
        // A forced tool choice can make the retrieval tool unreachable. A
        // stateful Responses turn must also keep its continuation envelope.
        // Responses cannot safely resume a mixed application and retrieval call.
        let tool_choice = &o["tool_choice"];
        let function_call = &o["function_call"];
        (tool_choice.is_null() || tool_choice == "auto" || tool_choice["type"] == "auto")
            && (function_call.is_null() || function_call == "auto")
            && o["n"].as_u64().is_none_or(|n| n <= 1)
            && o["stream"] != true
            && o["previous_response_id"].is_null()
            && o["conversation"].is_null()
            && (self.wire != Wire::Responses
                || tools.is_none_or(Vec::is_empty)
                || o["parallel_tool_calls"] == false)
            && !tools
                .into_iter()
                .flatten()
                .any(|tool| tool_name(tool) == Some(RETRIEVE))
    }

    pub(super) fn payload(&self, model: &str, relay_wire: Wire, redrive: bool) -> Value {
        let original = &self.original;
        let mut payload = json!({
            "model": model,
            "config": {"frozen_message_count": self.frozen},
            "gateway": {"can_redrive": redrive, "can_relay_response": false, "session_affinity": true},
        });
        let history = self.headroom_view();
        if relay_wire != self.wire {
            payload["messages"] = responses_view::input_as_messages(&history);
        } else {
            payload[self.key] = history;
        }
        // Anthropic's body can be ambiguous when all messages are strings.
        // Keep the protocol discriminator without sending the system prompt.
        if self.wire == Wire::Messages {
            payload["system"] = json!("");
        }
        if let Some(stream) = original.get("stream") {
            payload["stream"] = stream.clone();
        }
        if redrive {
            payload["config"]["mode"] = json!("ccr");
        }
        payload
    }

    /// Headroom sees only the slots that [`Self::compressed`] copies back.
    /// Every other string becomes a stub that keeps the transcript's shape,
    /// so its compression, retrieval markers and token counts cover exactly
    /// the text that can reach the provider compressed.
    fn headroom_view(&self) -> Value {
        let mut history = self.original[self.key].clone();
        stub_strings(&mut history);
        if self.auto_cache_markers {
            remove_breakpoints(&mut history);
        }
        let prefix = self.key.len() + 1;
        for path in &self.slots {
            if let (Some(slot), Some(text)) = (
                history.pointer_mut(&path[prefix..]),
                self.original.pointer(path),
            ) {
                slot.clone_from(text);
            }
        }
        history
    }

    pub(super) fn compressed(
        self,
        payload: &Value,
        answer: &Value,
        relay_wire: Wire,
        retrieval: bool,
    ) -> Result<Bytes, Failure> {
        let key = history_key(relay_wire);
        let from = answer[key].as_array().ok_or(Failure::InvalidAnswer)?;
        let originals = payload[key]
            .as_array()
            .expect("initialized with a transcript");
        if from.len() != originals.len()
            || originals
                .iter()
                .zip(from)
                .any(|(before, after)| !same_identity(before, after))
        {
            return Err(Failure::InvalidAnswer);
        }
        let mut output = self.original;
        let projected = relay_wire != self.wire;
        for path in &self.slots {
            let before = output
                .pointer(path)
                .and_then(Value::as_str)
                .ok_or(Failure::InvalidAnswer)?;
            let answer_path = if projected {
                Cow::Owned(responses_view::compressed_slot(path))
            } else {
                Cow::Borrowed(path.as_str())
            };
            let after = answer
                .pointer(&answer_path)
                .and_then(Value::as_str)
                .ok_or(Failure::InvalidAnswer)?;
            if !retrieval && after != before && after.contains("<<ccr:") {
                return Err(Failure::InvalidAnswer);
            }
            // Wire metadata, including call ids and signatures, always
            // comes from the original request. Only these text slots move.
            if after != before && !after.is_empty() {
                *output.pointer_mut(path).ok_or(Failure::InvalidAnswer)? = json!(after);
            }
        }
        if retrieval {
            let tools = output
                .as_object_mut()
                .ok_or(Failure::InvalidAnswer)?
                .entry("tools")
                .or_insert_with(|| json!([]));
            if tools.is_null() {
                *tools = json!([]);
            }
            let tools = tools.as_array_mut().ok_or(Failure::InvalidAnswer)?;
            let mut retrieve = answer["tools"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|tool| tool_name(tool) == Some(RETRIEVE));
            let tool = retrieve
                .next()
                .filter(|tool| valid_tool(relay_wire, tool))
                .ok_or(Failure::InvalidAnswer)?;
            if retrieve.next().is_some() {
                return Err(Failure::InvalidAnswer);
            }
            tools.push(if projected {
                responses_view::flatten_tool(tool)?
            } else {
                tool.clone()
            });
        }
        encode(&output)
    }
}

pub(super) fn redrive(
    wire: Wire,
    previous_request: &[u8],
    upstream: &Value,
    proposed: &Value,
) -> Result<Bytes, Failure> {
    let key = history_key(wire);
    let mut output: Value =
        serde_json::from_slice(previous_request).map_err(|_| Failure::InvalidAnswer)?;
    let history = output[key].as_array_mut().ok_or(Failure::InvalidAnswer)?;
    let offered = proposed[key].as_array().ok_or(Failure::InvalidAnswer)?;
    let suffix = validate_continuation(wire, history, offered, upstream)?;
    history.extend_from_slice(suffix);
    encode(&output)
}

pub(super) fn validate_continuation<'a>(
    wire: Wire,
    history: &[Value],
    offered: &'a [Value],
    upstream: &Value,
) -> Result<&'a [Value], Failure> {
    let upstream_calls = match wire {
        Wire::Chat => upstream["choices"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|row| calls(&row["message"]))
            .collect(),
        Wire::Messages => calls(upstream),
        _ => return Err(Failure::InvalidAnswer),
    };
    if offered.len() <= history.len()
        || history
            .iter()
            .zip(offered)
            .any(|(before, after)| !same_identity(before, after))
    {
        return Err(Failure::InvalidAnswer);
    }
    let suffix = &offered[history.len()..];
    let mut missing_results = HashSet::new();
    for (id, name) in upstream_calls {
        if name == RETRIEVE && !missing_results.insert(id) {
            return Err(Failure::InvalidAnswer);
        }
    }
    let mut missing_calls = missing_results.clone();
    if missing_calls.is_empty()
        || suffix.iter().any(|row| !is_continuation(wire, row))
        || !suffix
            .iter()
            .flat_map(calls)
            .all(|(id, name)| name == RETRIEVE && missing_calls.remove(id))
        || !missing_calls.is_empty()
        || !suffix
            .iter()
            .flat_map(|row| continuation_result_ids(wire, row))
            .all(|id| id.is_some_and(|id| missing_results.remove(id)))
        || !missing_results.is_empty()
    {
        return Err(Failure::InvalidAnswer);
    }
    Ok(suffix)
}

fn is_continuation(wire: Wire, row: &Value) -> bool {
    match wire {
        Wire::Chat => matches!(row["role"].as_str(), Some("assistant" | "tool")),
        Wire::Messages => {
            row["role"] == "assistant"
                || (row["role"] == "user"
                    && row["content"].as_array().is_some_and(|parts| {
                        !parts.is_empty() && parts.iter().all(|part| part["type"] == "tool_result")
                    }))
        }
        _ => false,
    }
}

pub(super) fn encode(value: &Value) -> Result<Bytes, Failure> {
    serde_json::to_vec(value)
        .map(Bytes::from)
        .map_err(|_| Failure::InvalidAnswer)
}

fn history_key(wire: Wire) -> &'static str {
    match wire {
        Wire::Responses => "input",
        Wire::Gemini => "contents",
        _ => "messages",
    }
}

fn same_identity(before: &Value, after: &Value) -> bool {
    before.is_object()
        && after.is_object()
        && ["role", "type", "id", "call_id", "tool_call_id", "name"]
            .iter()
            .all(|key| before.get(key) == after.get(key))
}

fn has_breakpoint(value: &Value) -> bool {
    match value {
        Value::Object(object) => {
            object.get("cache_control").is_some_and(|v| !v.is_null())
                || object.contains_key("cachePoint")
                || object.get("content").is_some_and(has_breakpoint)
        }
        Value::Array(items) => items.iter().any(has_breakpoint),
        _ => false,
    }
}

/// Take the breakpoints off, keeping every content item in its place.
fn remove_breakpoints(value: &mut Value) {
    match value {
        Value::Object(object) => {
            object.remove("cache_control");
            object.remove("cachePoint");
            if let Some(content) = object.get_mut("content") {
                remove_breakpoints(content);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(remove_breakpoints),
        _ => {}
    }
}

/// The user message a Chat Completions conversion inserts to carry a run
/// of tool results' media: part of that tool exchange, not a user turn.
fn is_tool_media(row: &Value) -> bool {
    row["role"] == "user"
        && row.pointer("/content/0/text").and_then(Value::as_str)
            == Some(crate::tool_calls::TOOL_RESULT_MEDIA_BOUNDARY)
}

fn is_user(row: &Value) -> bool {
    !is_tool_media(row)
        && row["role"] == "user"
        && (row["content"].as_str().is_some()
            || row["content"].as_array().is_some_and(|parts| {
                parts
                    .iter()
                    .any(|part| part["type"] != "tool_result" && part.get("toolResult").is_none())
            })
            || row["parts"].as_array().is_some_and(|parts| {
                parts
                    .iter()
                    .any(|part| part.get("functionResponse").is_none())
            }))
}

/// Whether `text` is the row's content or one of its text parts.
fn holds_text(row: &Value, text: &str) -> bool {
    row["content"] == text
        || [&row["content"], &row["parts"]]
            .into_iter()
            .filter_map(Value::as_array)
            .flatten()
            .any(|part| part["text"] == text || part["guardContent"]["text"]["text"] == text)
}

fn is_assistant(row: &Value) -> bool {
    matches!(row["role"].as_str(), Some("assistant" | "model"))
        || (row["type"]
            .as_str()
            .is_some_and(|kind| kind.ends_with("_call")))
}

fn calls(row: &Value) -> Vec<(&str, &str)> {
    let mut calls = Vec::new();
    let id = |tool| row[tool].as_str();
    if row["type"]
        .as_str()
        .is_some_and(|kind| kind.ends_with("_call"))
    {
        // Shell, patch and computer calls carry no tool name.
        if let Some(call_id) = id("call_id") {
            calls.push((call_id, id("name").unwrap_or_default()));
        }
    }
    if let Some(name) = row.pointer("/function_call/name").and_then(Value::as_str) {
        calls.push((name, name));
    }
    if let Some(tools) = row["tool_calls"].as_array() {
        calls.extend(tools.iter().filter_map(|tool| {
            let name = tool
                .pointer("/function/name")
                .or_else(|| tool.pointer("/custom/name"));
            tool["id"].as_str().zip(name.and_then(Value::as_str))
        }));
    }
    if let Some(content) = row["content"].as_array() {
        calls.extend(content.iter().filter_map(|tool| {
            if tool["type"] == "tool_use" {
                tool["id"].as_str().zip(tool["name"].as_str())
            } else {
                tool.pointer("/toolUse/toolUseId")
                    .and_then(Value::as_str)
                    .zip(tool.pointer("/toolUse/name").and_then(Value::as_str))
            }
        }));
    }
    if let Some(parts) = row["parts"].as_array() {
        calls.extend(parts.iter().filter_map(|tool| {
            let call = tool.get("functionCall")?;
            let name = call["name"].as_str()?;
            Some((call["id"].as_str().unwrap_or(name), name))
        }));
    }
    calls
}

/// The id of the call a tool result answers. A `local_shell_call_output`
/// names it in `id`; on any other output item `id` is the output's own.
pub(super) fn result_id(row: &Value) -> Option<&str> {
    if row["role"] == "function" {
        return row["name"].as_str();
    }
    ["tool_call_id", "tool_use_id", "call_id"]
        .into_iter()
        .find_map(|field| row[field].as_str())
        .or_else(|| {
            (row["type"] == "local_shell_call_output")
                .then(|| row["id"].as_str())
                .flatten()
        })
}

fn continuation_result_ids(wire: Wire, row: &Value) -> impl Iterator<Item = Option<&str>> {
    (wire == Wire::Chat && row["role"] == "tool")
        .then(|| row["tool_call_id"].as_str())
        .into_iter()
        .chain(
            (wire == Wire::Messages && row["role"] == "user")
                .then(|| row["content"].as_array())
                .flatten()
                .into_iter()
                .flatten()
                .filter(|part| part["type"] == "tool_result")
                .map(|part| part["tool_use_id"].as_str()),
        )
}

pub(super) fn is_responses_tool_result(kind: &str) -> bool {
    matches!(
        kind,
        "function_call_output"
            | "custom_tool_call_output"
            | "local_shell_call_output"
            | "apply_patch_call_output"
    )
}

fn native_slots(
    row: &Value,
    path: &str,
    key: &str,
    result_key: &str,
    slots: &mut Vec<String>,
    pinned: &HashSet<&str>,
) {
    if let Some(parts) = row[key].as_array() {
        for (j, part) in parts.iter().enumerate() {
            let path = format!("{path}/{key}/{j}");
            if part["text"].is_string() {
                slots.push(format!("{path}/text"));
            } else if let Some(result) = part.get(result_key) {
                if ["toolUseId", "id", "name"]
                    .into_iter()
                    .find_map(|key| result[key].as_str())
                    .is_some_and(|id| pinned.contains(id))
                {
                    continue;
                }
                if result_key == "toolResult" {
                    text_slots(
                        &result["content"],
                        &format!("{path}/toolResult/content"),
                        slots,
                    );
                } else if let Some(response) = result["response"].as_object() {
                    for (field, value) in response {
                        if value.is_string() {
                            let field = field.replace('~', "~0").replace('/', "~1");
                            slots.push(format!("{path}/functionResponse/response/{field}"));
                        }
                    }
                }
            }
        }
    }
}

/// Stubs every string except the identity keys of the transcript structure.
/// Tool inputs and outputs are payloads, so their keys are never identity.
/// Tool inputs become empty: Headroom pairs calls by argument values such as
/// a file path, and identical stubs would make unrelated calls look related.
fn stub_strings(value: &mut Value) {
    stub(value, true);
}

fn stub(value: &mut Value, structural: bool) {
    match value {
        Value::String(text) => ".".clone_into(text),
        Value::Array(items) => items.iter_mut().for_each(|item| stub(item, structural)),
        Value::Object(fields) => {
            for (key, field) in fields {
                match key.as_str() {
                    "role" | "type" | "id" | "call_id" | "tool_call_id" | "tool_use_id"
                    | "toolUseId" | "name"
                        if structural => {}
                    "arguments" if field.is_string() => *field = json!("{}"),
                    "args" | "input" if field.is_object() => *field = json!({}),
                    "args" | "input" | "response" | "json" | "action" => stub(field, false),
                    _ => stub(field, structural),
                }
            }
        }
        _ => {}
    }
}

fn text_slots(content: &Value, path: &str, slots: &mut Vec<String>) {
    if content.is_string() {
        slots.push(path.to_owned());
    } else if let Some(parts) = content.as_array() {
        for (i, part) in parts.iter().enumerate() {
            if part["text"].is_string()
                && (part.get("type").is_none()
                    || matches!(
                        part["type"].as_str(),
                        Some("text" | "input_text" | "output_text")
                    ))
            {
                slots.push(format!("{path}/{i}/text"));
            }
        }
    }
}

fn tool_name(tool: &Value) -> Option<&str> {
    tool["name"]
        .as_str()
        .or_else(|| tool.pointer("/function/name")?.as_str())
}

pub(super) fn remove_retrieval_declaration(response: &mut Value) -> bool {
    let Some(tools) = response.get_mut("tools").and_then(Value::as_array_mut) else {
        return false;
    };
    let before = tools.len();
    tools.retain(|tool| tool_name(tool) != Some(RETRIEVE));
    tools.len() != before
}

fn valid_tool(wire: Wire, tool: &Value) -> bool {
    match wire {
        Wire::Chat => {
            tool["type"] == "function"
                && tool
                    .pointer("/function/parameters")
                    .is_some_and(Value::is_object)
        }
        Wire::Messages => tool["name"] == RETRIEVE && tool["input_schema"].is_object(),
        Wire::Responses | Wire::Gemini | Wire::Converse => false,
    }
}

pub(super) fn calls_retrieve(wire: Wire, response: &Value) -> bool {
    let contains = |calls: &Value| {
        calls
            .as_array()
            .is_some_and(|calls| calls.iter().any(|call| tool_name(call) == Some(RETRIEVE)))
    };
    match wire {
        Wire::Chat => response["choices"].as_array().is_some_and(|choices| {
            choices
                .iter()
                .any(|choice| contains(&choice["message"]["tool_calls"]))
        }),
        Wire::Messages => contains(&response["content"]),
        Wire::Responses => contains(&response["output"]),
        Wire::Gemini | Wire::Converse => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The latest tool result, the current prompt and every other protected
    // row reach Headroom only as stubs, including tool payload keys and
    // Responses calls that carry no tool name.
    #[test]
    fn native_wires_send_only_compressible_text() {
        let gemini = json!({"contents": [
            {"role": "user", "parts": [{"text": "older question"}]},
            {"role": "model", "parts": [{"functionCall": {"name": "old_read", "args": {}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "old_read", "response": {"output": "older result"}}}]},
            {"role": "model", "parts": [{"text": "assistant text"}, {"functionCall": {"name": "new_read", "args": {"name": "latest call"}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "new_read", "response": {"output": "latest result"}}}]},
            {"role": "user", "parts": [{"text": "current prompt"}]}
        ]});
        let converse = json!({"messages": [
            {"role": "user", "content": [{"text": "older question"}]},
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": "a", "name": "read", "input": {}}}]},
            {"role": "user", "content": [{"toolResult": {"toolUseId": "a", "content": [{"text": "older result"}]}}]},
            {"role": "assistant", "content": [{"text": "assistant text"}, {"toolUse": {"toolUseId": "b", "name": "read", "input": {"path": "latest call"}}}]},
            {"role": "user", "content": [{"toolResult": {"toolUseId": "b", "content": [{"text": "latest result"}]}}]},
            {"role": "user", "content": [{"text": "current prompt"}]}
        ]});
        let responses = json!({"input": [
            {"role": "user", "content": "older question"},
            {"type": "function_call", "call_id": "a", "name": "read", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "a", "output": "older result"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "assistant text"}]},
            {"type": "local_shell_call", "call_id": "b", "action": {"type": "exec", "command": ["latest call"]}},
            {"type": "local_shell_call_output", "call_id": "b", "output": "latest result"},
            {"role": "user", "content": "current prompt"}
        ]});
        for (wire, body) in [
            (Wire::Gemini, gemini),
            (Wire::Converse, converse),
            (Wire::Responses, responses),
        ] {
            let sent = Transcript::new(wire, body, None, false)
                .unwrap()
                .payload("model", wire, false)
                .to_string();
            for kept in ["older question", "older result"] {
                assert!(sent.contains(kept), "{sent}");
            }
            for stubbed in [
                "assistant text",
                "latest call",
                "latest result",
                "current prompt",
            ] {
                assert!(!sent.contains(stubbed), "{sent}");
            }
        }
    }

    #[test]
    fn a_chat_custom_tool_result_is_pinned_like_a_function_result() {
        let body = json!({"messages": [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "custom", "custom": {"name": "exec", "input": "ls"}}
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "latest result"},
            {"role": "tool", "tool_call_id": "z", "content": "unrelated result"}
        ]});
        let sent = Transcript::new(Wire::Chat, body, None, false)
            .unwrap()
            .payload("model", Wire::Chat, false)
            .to_string();
        assert!(!sent.contains("latest result"), "{sent}");
        assert!(sent.contains("unrelated result"), "{sent}");
    }

    /// A local shell result names its call in `id`; the `id` of any other
    /// result is its own and never pins it.
    #[test]
    fn a_local_shell_result_is_matched_to_its_call_by_id() {
        let body = json!({"input": [
            {"role": "user", "content": "question"},
            {"type": "local_shell_call", "id": "lsh_1", "call_id": "b", "action": {"type": "exec", "command": ["ls"]}},
            {"type": "local_shell_call_output", "id": "b", "output": "latest result"},
            {"type": "function_call_output", "id": "b", "output": "unrelated result"}
        ]});
        let sent = Transcript::new(Wire::Responses, body, None, false)
            .unwrap()
            .payload("model", Wire::Responses, false)
            .to_string();
        assert!(!sent.contains("latest result"), "{sent}");
        assert!(sent.contains("unrelated result"), "{sent}");
        let view = responses_view::input_as_messages(
            &json!([{"type": "local_shell_call_output", "id": "b", "output": "x"}]),
        );
        assert_eq!(view[0]["tool_call_id"], "b");
    }

    /// The user message carrying converted tool media neither takes the
    /// current prompt's protection nor offers its boundary for compression.
    #[test]
    fn chat_tool_media_message_is_not_the_latest_user_turn() {
        let boundary = crate::tool_calls::TOOL_RESULT_MEDIA_BOUNDARY;
        let body = json!({"messages": [
            {"role": "user", "content": "older question"},
            {"role": "assistant", "content": "older answer"},
            {"role": "user", "content": "current prompt"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "shot", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "screenshot:"},
            {"role": "user", "content": [
                {"type": "text", "text": boundary},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR"}}
            ]}
        ]});
        let sent = Transcript::new(Wire::Chat, body, None, false)
            .unwrap()
            .payload("model", Wire::Chat, false)
            .to_string();
        assert!(sent.contains("older question"), "{sent}");
        assert!(!sent.contains("current prompt"), "{sent}");
        assert!(!sent.contains(boundary), "{sent}");
    }

    /// A tool output sent as a user message after the user's turn leaves
    /// the turn its protection and is compressible itself.
    #[test]
    fn the_named_question_is_the_latest_user_turn() {
        let q = "current prompt";
        let text = |t: &str| json!({"role": "user", "content": [{"type": "text", "text": t}]});
        for (wire, body) in [
            (
                Wire::Chat,
                json!({"messages": [
                {"role": "user", "content": q}, {"role": "assistant", "content": "a"},
                {"role": "user", "content": "ide context"}]}),
            ),
            (
                Wire::Messages,
                json!({"messages": [
                text(q), {"role": "assistant", "content": "a"}, text("ide context")]}),
            ),
            (
                Wire::Gemini,
                json!({"contents": [
                {"role": "user", "parts": [{"text": q}]}, {"role": "model", "parts": [{"text": "a"}]},
                {"role": "user", "parts": [{"text": "ide context"}]}]}),
            ),
            (
                Wire::Converse,
                json!({"messages": [
                {"role": "user", "content": [{"guardContent": {"text": {"text": q}}}]},
                {"role": "assistant", "content": [{"text": "a"}]},
                {"role": "user", "content": [{"text": "ide context"}]}]}),
            ),
        ] {
            let sent = Transcript::new(wire, body, Some(q), false)
                .unwrap()
                .payload("model", wire, false)
                .to_string();
            assert!(!sent.contains(q), "{sent}");
            assert!(sent.contains("ide context"), "{sent}");
        }
    }

    #[test]
    fn tool_inputs_reach_headroom_empty() {
        let body = json!({"messages": [
            {"role": "user", "content": "older question"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "r", "name": "Read", "input": {"file_path": "/src/a.rs"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r", "content": "file a"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "e", "name": "Edit", "input": {"file_path": "/src/b.rs"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "e", "content": "edited"}]},
            {"role": "user", "content": "current prompt"}
        ]});
        let sent = Transcript::new(Wire::Messages, body, None, false)
            .unwrap()
            .payload("model", Wire::Messages, false);
        assert_eq!(sent["messages"][1]["content"][0]["input"], json!({}));
        assert_eq!(sent["messages"][3]["content"][0]["input"], json!({}));
        assert_eq!(sent["messages"][2]["content"][0]["content"], "file a");
    }

    #[test]
    fn chat_protects_a_retrieval_exchange_and_a_cached_prefix() {
        let calls = json!([
            {"id": "r", "type": "function", "function": {"name": RETRIEVE, "arguments": "{}"}},
            {"id": "a", "type": "function", "function": {"name": "read", "arguments": "{}"}}
        ]);
        let body = json!({"messages": [
            {"role": "user", "content": "older question"},
            {"role": "assistant", "content": null, "tool_calls": calls},
            {"role": "tool", "tool_call_id": "r", "content": "retrieved original"},
            {"role": "tool", "tool_call_id": "a", "content": "parallel result"},
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "current prompt"}
        ]});
        let sent = Transcript::new(Wire::Chat, body.clone(), None, false)
            .unwrap()
            .payload("model", Wire::Chat, false);
        assert!(sent.to_string().contains("older question"), "{sent}");
        for stubbed in ["retrieved original", "parallel result"] {
            assert!(!sent.to_string().contains(stubbed), "{sent}");
        }

        let mut cached = body;
        cached["messages"][3]["content"] = json!([{"type": "text", "text": "parallel result", "cache_control": {"type": "ephemeral"}}]);
        cached["messages"][4]["content"] = json!("plain result");
        cached["messages"][4]["role"] = json!("user");
        cached["messages"][5]["content"] = json!("current prompt");
        let sent = Transcript::new(Wire::Chat, cached, None, false)
            .unwrap()
            .payload("model", Wire::Chat, false);
        assert_eq!(sent["config"]["frozen_message_count"], 4);
        assert!(sent.to_string().contains("plain result"), "{sent}");
        assert!(!sent.to_string().contains("older question"), "{sent}");
    }

    #[test]
    fn messages_redrive_keeps_distinct_results_and_rejects_a_repeated_part() {
        let upstream = json!({"content": [
            {"type": "tool_use", "id": "a", "name": RETRIEVE, "input": {"hash": "a"}},
            {"type": "tool_use", "id": "b", "name": RETRIEVE, "input": {"hash": "b"}}
        ]});
        let mut next = json!({"messages": [
            {"role": "assistant", "content": upstream["content"]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": [
                    {"type": "text", "text": "first"}, {"type": "text", "text": "second"}
                ]},
                {"type": "tool_result", "tool_use_id": "b", "content": "another result"}
            ]}
        ]});
        let request = br#"{"messages":[]}"#;
        let body = redrive(Wire::Messages, request, &upstream, &next).unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(), next);
        let repeated = next["messages"][1]["content"][0].clone();
        next["messages"][1]["content"]
            .as_array_mut()
            .unwrap()
            .push(repeated);
        assert!(redrive(Wire::Messages, request, &upstream, &next).is_err());
    }
}
