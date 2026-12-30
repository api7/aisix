use std::borrow::Cow;
use std::collections::HashSet;

use bytes::Bytes;
use serde::ser::{Serialize, SerializeMap, Serializer};
use serde_json::{json, Value};

use super::{responses_view, Failure, Wire, RETRIEVE};
use crate::instructions::USER_ANNOTATION;

const IDENTITY: [&str; 6] = ["role", "type", "id", "call_id", "tool_call_id", "name"];

/// A text of one history row that may be compressed.
struct Slot {
    row: usize,
    /// JSON pointer within the row.
    path: String,
    /// `path` holds a list of text blocks that goes out as one text: Headroom
    /// joins the blocks of a Messages tool result when it compresses them.
    joined: bool,
}

impl Slot {
    fn text<'a>(&self, row: &'a Value) -> Option<Cow<'a, str>> {
        let value = row.pointer(&self.path)?;
        if self.joined {
            join_blocks(value.as_array()?).map(Cow::Owned)
        } else {
            value.as_str().map(Cow::Borrowed)
        }
    }

    fn write(&self, row: &mut Value, text: &str) {
        if let Some(slot) = row.pointer_mut(&self.path) {
            *slot = if self.joined {
                json!([{"type": "text", "text": text}])
            } else {
                json!(text)
            };
        }
    }
}

pub(super) struct Transcript {
    original: Value,
    wire: Wire,
    key: &'static str,
    slots: Vec<Slot>,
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
        } else {
            // The provider verifies a signed thinking block against everything
            // before it, so nothing there may change once it is signed.
            let signed = rows.iter().rposition(holds_signed_thinking).unwrap_or(0);
            rows.iter()
                .rposition(|row| !auto_cache_markers && has_breakpoint(row))
                .map_or(signed, |i| signed.max(i + 1))
        };
        let latest_user = question
            .and_then(|text| {
                rows.iter()
                    .rposition(|row| is_user(row) && holds_text(row, text))
            })
            .or_else(|| rows.iter().rposition(is_user));
        // A client may add a reminder after a tool result, which then is the
        // last user row; the question it works on is further up.
        let question = latest_user.and_then(|latest| {
            (0..=latest)
                .rev()
                .find(|&i| is_user(&rows[i]) && !follows_tool_result(rows, i))
        });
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
                || Some(i) == question
                || is_tool_media(row)
                || is_assistant(row)
                || matches!(row["role"].as_str(), Some("system" | "developer"))
                || result_id(row).is_some_and(|id| pinned.contains(id))
            {
                continue;
            }
            let mut push = |path: String, joined: bool| {
                slots.push(Slot {
                    row: i,
                    path,
                    joined,
                });
            };
            if wire == Wire::Responses && row["type"].as_str().is_some_and(is_responses_tool_result)
            {
                text_slots(&row["output"], "/output", &mut push);
            } else if wire == Wire::Gemini {
                native_slots(row, "parts", "functionResponse", &mut push, &pinned);
            } else if wire == Wire::Converse {
                native_slots(row, "content", "toolResult", &mut push, &pinned);
            } else if matches!(row["role"].as_str(), Some("user" | "tool" | "function")) {
                text_slots(&row["content"], "/content", &mut push);
                if wire == Wire::Messages {
                    if let Some(parts) = row["content"].as_array() {
                        for (j, part) in parts.iter().enumerate() {
                            if part["type"] == "tool_result"
                                && !result_id(part).is_some_and(|id| pinned.contains(id))
                            {
                                let path = format!("/content/{j}/content");
                                if part["content"]
                                    .as_array()
                                    .is_some_and(|b| b.len() > 1 && join_blocks(b).is_some())
                                {
                                    push(path, true);
                                } else {
                                    text_slots(&part["content"], &path, &mut push);
                                }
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

    /// Whether Claude may sign thinking over this request, or already has. A
    /// signed block holds only for the tools and the history it was produced
    /// after, and Claude checks that on every later turn. Which texts are
    /// compressed changes from one turn to the next, so such a request has to
    /// go out as sent.
    pub(super) fn is_signed_over(&self) -> bool {
        let thinking = match self.wire {
            Wire::Messages => &self.original["thinking"],
            Wire::Converse => &self.original["additionalModelRequestFields"]["thinking"],
            Wire::Chat | Wire::Responses | Wire::Gemini => return false,
        };
        thinking["type"].as_str().is_some_and(|t| t != "disabled")
            || self.rows().iter().any(holds_signed_thinking)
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

    pub(super) fn payload<'a>(
        &'a self,
        model: &'a str,
        relay_wire: Wire,
        redrive: bool,
    ) -> Payload<'a> {
        Payload {
            transcript: self,
            model,
            relay_wire,
            redrive,
        }
    }

    fn rows(&self) -> &[Value] {
        self.original[self.key]
            .as_array()
            .expect("initialized with a transcript")
    }

    /// Headroom sees only the slots that [`Self::compressed`] copies back.
    /// Every other string becomes a stub that keeps the transcript's shape,
    /// so its compression, retrieval markers and token counts cover exactly
    /// the text that can reach the provider compressed.
    fn headroom_view(&self, i: usize, row: &Value) -> Value {
        let mut view = stubbed(row, true);
        if self.auto_cache_markers {
            remove_breakpoints(&mut view);
        }
        let first = self.slots.partition_point(|slot| slot.row < i);
        for slot in self.slots[first..].iter().take_while(|slot| slot.row == i) {
            if let Some(text) = slot.text(row) {
                slot.write(&mut view, &text);
            }
        }
        view
    }

    /// Whether a text sent to Headroom already held this retrieval hash.
    pub(super) fn sent_hash(&self, hash: &str) -> bool {
        let hash = hash.to_ascii_lowercase();
        self.slots.iter().any(|slot| {
            slot.text(&self.rows()[slot.row])
                .is_some_and(|text| text.to_ascii_lowercase().contains(&hash))
        })
    }

    pub(super) fn compressed(
        self,
        answer: &Value,
        relay_wire: Wire,
        retrieval: bool,
    ) -> Result<Bytes, Failure> {
        let key = history_key(relay_wire);
        let from = answer[key].as_array().ok_or(Failure::InvalidAnswer)?;
        let projected = relay_wire != self.wire;
        let originals = self.rows();
        let same = |before: &Value, after: &Value| {
            if projected {
                same_identity(&responses_view::item_as_message(before), after)
            } else {
                same_identity(before, after)
            }
        };
        if from.len() != originals.len()
            || originals
                .iter()
                .zip(from)
                .any(|(before, after)| !same(before, after))
        {
            return Err(Failure::InvalidAnswer);
        }
        let mut output = self.original;
        let rows = output[self.key]
            .as_array_mut()
            .ok_or(Failure::InvalidAnswer)?;
        for slot in &self.slots {
            let row = &mut rows[slot.row];
            let answer_path = if projected {
                Cow::Owned(responses_view::compressed_slot(&slot.path))
            } else {
                Cow::Borrowed(slot.path.as_str())
            };
            let after = from[slot.row].pointer(&answer_path);
            let after = if slot.joined {
                after.and_then(|blocks| match blocks.as_array()?.as_slice() {
                    [block] => block["text"].as_str(),
                    _ => None,
                })
            } else {
                after.and_then(Value::as_str)
            };
            // A text the answer does not hold where it was sent stays as it is.
            let (Some(before), Some(after)) = (slot.text(row), after) else {
                continue;
            };
            if after.is_empty() || after == before {
                continue;
            }
            if !retrieval && adds_marker(&before, after) {
                return Err(Failure::InvalidAnswer);
            }
            // Wire metadata, including call ids and signatures, always
            // comes from the original request. Only these text slots move.
            slot.write(row, after);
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

/// The compression request. History rows are built one at a time while it is
/// written out, so the transcript is never held a second time as a tree.
pub(super) struct Payload<'a> {
    transcript: &'a Transcript,
    model: &'a str,
    relay_wire: Wire,
    redrive: bool,
}

impl Serialize for Payload<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let transcript = self.transcript;
        let mut config = json!({"frozen_message_count": transcript.frozen});
        if self.redrive {
            config["mode"] = json!("ccr");
        }
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("model", self.model)?;
        map.serialize_entry("config", &config)?;
        map.serialize_entry(
            "gateway",
            &json!({"can_redrive": self.redrive, "can_relay_response": false, "session_affinity": true}),
        )?;
        map.serialize_entry(history_key(self.relay_wire), &Rows(self))?;
        // A body whose messages are all strings fits both message protocols,
        // and Headroom then picks one by the model's name. Name the protocol
        // without sending the system prompt or the application's tools.
        match self.relay_wire {
            Wire::Messages => map.serialize_entry("system", "")?,
            Wire::Chat => map.serialize_entry(
                "tools",
                &json!([{"type": "function", "function": {
                    "name": "gateway_placeholder",
                    "parameters": {"type": "object", "properties": {}},
                }}]),
            )?,
            _ => {}
        }
        if let Some(stream) = transcript.original.get("stream") {
            map.serialize_entry("stream", stream)?;
        }
        map.end()
    }
}

struct Rows<'a>(&'a Payload<'a>);

impl Serialize for Rows<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Payload {
            transcript,
            relay_wire,
            ..
        } = self.0;
        serializer.collect_seq(transcript.rows().iter().enumerate().map(|(i, row)| {
            let view = transcript.headroom_view(i, row);
            if *relay_wire == transcript.wire {
                view
            } else {
                responses_view::item_as_message(&view)
            }
        }))
    }
}

/// Whether `after` holds a retrieval marker that `before` did not.
fn adds_marker(before: &str, after: &str) -> bool {
    const MARKER: &str = "<<ccr:";
    let after = after.to_ascii_lowercase();
    if !after.contains(MARKER) {
        return false;
    }
    let before = before.to_ascii_lowercase();
    after.match_indices(MARKER).any(|(start, _)| {
        let hash = &after[start + MARKER.len()..];
        let end = hash
            .find(|c: char| !c.is_ascii_alphanumeric())
            .unwrap_or(hash.len());
        let marker = &after[start..start + MARKER.len() + end];
        !before.match_indices(marker).any(|(at, _)| {
            !before[at + marker.len()..].starts_with(|c: char| c.is_ascii_alphanumeric())
        })
    })
}

/// One text for a list made of text blocks alone, joined as Headroom does.
fn join_blocks(blocks: &[Value]) -> Option<String> {
    let mut joined = String::new();
    for (i, block) in blocks.iter().enumerate() {
        if block["type"] != "text" {
            return None;
        }
        joined.push_str(block["text"].as_str()?);
        if i + 1 < blocks.len() && !joined.is_empty() && !joined.ends_with('\n') {
            joined.push('\n');
        }
    }
    Some(joined)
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
        && IDENTITY.iter().all(|key| before.get(key) == after.get(key))
}

/// What [`same_identity`] reads of a row, without its content.
pub(super) fn identity(row: &Value) -> Value {
    IDENTITY
        .iter()
        .filter_map(|key| Some(((*key).to_owned(), row.get(key)?.clone())))
        .collect()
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
            object.shift_remove("cache_control");
            object.shift_remove("cachePoint");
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
    if row["role"] != "user" || is_tool_media(row) {
        return false;
    }
    if let Some(text) = row["content"].as_str() {
        return !text.starts_with(USER_ANNOTATION);
    }
    // Same-role rows are merged, so an operator instruction can follow the
    // user's own parts. Nothing from its annotation on makes a user turn.
    let own = |key: &str| {
        row[key]
            .as_array()
            .into_iter()
            .flatten()
            .take_while(|part| !is_annotation(part))
    };
    // Converse carries a tool result's images beside it.
    if own("content").any(|part| part.get("toolResult").is_some()) {
        return own("content").any(|part| part_text(part).is_some());
    }
    own("content").any(|part| part["type"] != "tool_result")
        || own("parts").any(|part| part.get("functionResponse").is_none())
}

/// Whether the user row `rows[i]` comes with or after the results of the
/// calls the assistant is waiting for, instead of opening a turn.
fn follows_tool_result(rows: &[Value], i: usize) -> bool {
    rows[..=i]
        .iter()
        .rev()
        .take_while(|row| !is_assistant(row))
        .any(is_tool_result)
}

fn is_tool_result(row: &Value) -> bool {
    matches!(row["role"].as_str(), Some("tool" | "function"))
        || row["type"].as_str().is_some_and(is_responses_tool_result)
        || [&row["content"], &row["parts"]]
            .into_iter()
            .filter_map(Value::as_array)
            .flatten()
            .any(|part| {
                part["type"] == "tool_result"
                    || part.get("toolResult").is_some()
                    || part.get("functionResponse").is_some()
            })
}

/// Whether a row replays thinking its provider signed: a Messages or
/// Converse block, or a Chat reasoning part.
fn holds_signed_thinking(row: &Value) -> bool {
    row["content"].as_array().into_iter().flatten().any(|part| {
        part["type"] == "redacted_thinking"
            || crate::chat::reasoning_part_slots(part)
                .iter()
                .any(|slot| slot.signed)
            || part.get("reasoningContent").is_some_and(|reasoning| {
                reasoning.get("redactedContent").is_some()
                    || reasoning
                        .pointer("/reasoningText/signature")
                        .and_then(Value::as_str)
                        .is_some_and(|signature| !signature.is_empty())
            })
    })
}

fn part_text(part: &Value) -> Option<&str> {
    part["text"]
        .as_str()
        .or_else(|| part.pointer("/guardContent/text/text")?.as_str())
}

/// The part that opens an instruction a protocol conversion sent as a user
/// message ([`crate::instructions`]).
fn is_annotation(part: &Value) -> bool {
    part_text(part).is_some_and(|text| text.starts_with(USER_ANNOTATION))
}

/// Whether `text` is the row's content or one of its text parts.
fn holds_text(row: &Value, text: &str) -> bool {
    row["content"] == text
        || [&row["content"], &row["parts"]]
            .into_iter()
            .filter_map(Value::as_array)
            .flatten()
            .any(|part| part_text(part) == Some(text))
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
    key: &str,
    result_key: &str,
    push: &mut impl FnMut(String, bool),
    pinned: &HashSet<&str>,
) {
    let mut annotated = false;
    for (j, part) in row[key].as_array().into_iter().flatten().enumerate() {
        annotated |= is_annotation(part);
        let path = format!("/{key}/{j}");
        if part["text"].is_string() {
            if !annotated {
                push(format!("{path}/text"), false);
            }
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
                    push,
                );
            } else if let Some(response) = result["response"].as_object() {
                for (field, value) in response {
                    if value.is_string() {
                        let field = field.replace('~', "~0").replace('/', "~1");
                        push(format!("{path}/functionResponse/response/{field}"), false);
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
fn stubbed(value: &Value, structural: bool) -> Value {
    match value {
        Value::String(_) => json!("."),
        Value::Array(items) => items.iter().map(|item| stubbed(item, structural)).collect(),
        Value::Object(fields) => fields
            .iter()
            .map(|(key, field)| {
                let stub = match key.as_str() {
                    "role" | "type" | "id" | "call_id" | "tool_call_id" | "tool_use_id"
                    | "toolUseId" | "name"
                        if structural =>
                    {
                        field.clone()
                    }
                    "arguments" if field.is_string() => json!("{}"),
                    "args" | "input" if field.is_object() => json!({}),
                    "args" | "input" | "response" | "json" | "action" => stubbed(field, false),
                    _ => stubbed(field, structural),
                };
                (key.clone(), stub)
            })
            .collect(),
        _ => value.clone(),
    }
}

/// An instruction sent as a user message is not offered, nor is any text
/// merged behind it: where the instruction ends cannot be told.
fn text_slots(content: &Value, path: &str, push: &mut impl FnMut(String, bool)) {
    if let Some(text) = content.as_str() {
        if !text.starts_with(USER_ANNOTATION) {
            push(path.to_owned(), false);
        }
    } else if let Some(parts) = content.as_array() {
        for (i, part) in parts
            .iter()
            .enumerate()
            .take_while(|(_, part)| !is_annotation(part))
        {
            if part["text"].is_string()
                && (part.get("type").is_none()
                    || matches!(
                        part["type"].as_str(),
                        Some("text" | "input_text" | "output_text")
                    ))
            {
                push(format!("{path}/{i}/text"), false);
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

    fn payload_of(wire: Wire, body: Value, question: Option<&str>) -> Value {
        let transcript = Transcript::new(wire, body, question, false).unwrap();
        serde_json::to_value(transcript.payload("model", wire, false)).unwrap()
    }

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
            let sent = payload_of(wire, body, None).to_string();
            assert!(sent.contains("older result"), "{sent}");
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
        let sent = payload_of(Wire::Chat, body, None).to_string();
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
        let sent = payload_of(Wire::Responses, body, None).to_string();
        assert!(!sent.contains("latest result"), "{sent}");
        assert!(sent.contains("unrelated result"), "{sent}");
        let view = responses_view::item_as_message(
            &json!({"type": "local_shell_call_output", "id": "b", "output": "x"}),
        );
        assert_eq!(view["tool_call_id"], "b");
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
        let sent = payload_of(Wire::Chat, body, None).to_string();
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
            let sent = payload_of(wire, body, Some(q)).to_string();
            assert!(!sent.contains(q), "{sent}");
            assert!(sent.contains("ide context"), "{sent}");
        }
    }

    /// An operator instruction a conversion sent as a user message, alone or
    /// merged behind the user's own text, neither is offered nor takes the
    /// user turn's protection.
    #[test]
    fn an_instruction_sent_as_a_user_message_is_not_a_user_turn() {
        let (q, rule) = ("current prompt", "operator rule");
        let text = |t: &str| json!({"type": "text", "text": t});
        for (wire, body) in [
            (
                Wire::Chat,
                json!({"messages": [
                {"role": "user", "content": "older question"}, {"role": "assistant", "content": "a"},
                {"role": "user", "content": q}, {"role": "assistant", "content": "a"},
                {"role": "user", "content": format!("{USER_ANNOTATION}{rule}")}]}),
            ),
            (
                Wire::Messages,
                json!({"messages": [
                {"role": "user", "content": [text("older question"), text(USER_ANNOTATION), text(rule)]},
                {"role": "assistant", "content": "a"},
                {"role": "user", "content": [text(q)]}, {"role": "assistant", "content": "a"},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "z", "content": "result"},
                    text(USER_ANNOTATION), text(rule)]}]}),
            ),
            (
                Wire::Gemini,
                json!({"contents": [
                {"role": "user", "parts": [{"text": "older question"}]}, {"role": "model", "parts": [{"text": "a"}]},
                {"role": "user", "parts": [{"text": q}]}, {"role": "model", "parts": [{"text": "a"}]},
                {"role": "user", "parts": [{"text": USER_ANNOTATION}, {"text": rule}]}]}),
            ),
            (
                Wire::Converse,
                json!({"messages": [
                {"role": "user", "content": [{"text": "older question"}]},
                {"role": "assistant", "content": [{"text": "a"}]},
                {"role": "user", "content": [{"text": q}]}, {"role": "assistant", "content": [{"text": "a"}]},
                {"role": "user", "content": [
                    {"toolResult": {"toolUseId": "z", "content": [{"text": "result"}]}},
                    {"text": USER_ANNOTATION}, {"text": rule}]}]}),
            ),
        ] {
            let sent = payload_of(wire, body, None).to_string();
            assert!(sent.contains("older question"), "{sent}");
            assert!(!sent.contains(q), "{sent}");
            assert!(!sent.contains(rule), "{sent}");
        }
    }

    /// Converse carries a tool result's images beside it; only text next to
    /// a result is the user speaking.
    #[test]
    fn a_converse_tool_image_is_not_a_user_turn() {
        let body = |beside: Value| {
            json!({"messages": [
                {"role": "user", "content": [{"text": "first prompt"}]},
                {"role": "assistant", "content": [{"toolUse": {"toolUseId": "a", "name": "shot", "input": {}}}]},
                {"role": "user", "content": [
                    {"toolResult": {"toolUseId": "a", "content": [{"text": "screenshot"}]}}, beside]},
                {"role": "assistant", "content": [{"text": "b"}, {"toolUse": {"toolUseId": "b", "name": "shot", "input": {}}}]},
                {"role": "user", "content": [{"toolResult": {"toolUseId": "b", "content": [{"text": "latest"}]}}]}
            ]})
        };
        let image = json!({"image": {"format": "png", "source": {"bytes": "aGk="}}});
        let sent = payload_of(Wire::Converse, body(image), None).to_string();
        assert!(!sent.contains("first prompt"), "{sent}");
        assert!(sent.contains("screenshot"), "{sent}");
        // Said beside a result, the text is protected with its row, and the
        // question ahead of the call is too: nothing is left to offer.
        assert!(
            Transcript::new(Wire::Converse, body(json!({"text": "next"})), None, false).is_none()
        );
    }

    /// A reminder after a tool result is protected, and so is the question
    /// the tool loop is about.
    #[test]
    fn a_reminder_after_a_tool_result_leaves_the_question_protected() {
        let (q, note) = ("current question", "remember the plan");
        let chat = json!({"messages": [
            {"role": "user", "content": "older question"}, {"role": "assistant", "content": "a"},
            {"role": "user", "content": q},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "older result"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "b", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "b", "content": "result"},
            {"role": "user", "content": note}]});
        let messages = json!({"messages": [
            {"role": "user", "content": "older question"}, {"role": "assistant", "content": "a"},
            {"role": "user", "content": q},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "older result"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "b", "name": "read", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "b", "content": "result"},
                {"type": "text", "text": note}]}]});
        let responses = json!({"input": [
            {"role": "user", "content": "older question"}, {"role": "assistant", "content": "a"},
            {"role": "user", "content": q},
            {"type": "function_call", "call_id": "a", "name": "read", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "a", "output": "older result"},
            {"type": "reasoning", "summary": []},
            {"type": "function_call", "call_id": "b", "name": "read", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "b", "output": "result"},
            {"role": "user", "content": note}]});
        for (wire, body) in [
            (Wire::Chat, chat),
            (Wire::Messages, messages),
            (Wire::Responses, responses),
        ] {
            let sent = payload_of(wire, body, None).to_string();
            for stubbed in [q, note] {
                assert!(!sent.contains(stubbed), "{sent}");
            }
            for offered in ["older question", "older result"] {
                assert!(sent.contains(offered), "{sent}");
            }
        }
    }

    /// Claude checks what it signed against everything before it, so a
    /// request it signs over, or already has, is not offered at all.
    #[test]
    fn a_request_claude_signs_thinking_over_is_told_apart() {
        let history = |reply: Value| {
            json!({"messages": [
                {"role": "user", "content": [{"type": "text", "text": "older question"}]},
                {"role": "assistant", "content": [reply, {"type": "text", "text": "a"}]},
                {"role": "user", "content": [{"type": "text", "text": "later question"}]},
                {"role": "assistant", "content": "a"},
                {"role": "user", "content": "current prompt"}]})
        };
        let signed_over = |wire, body| {
            Transcript::new(wire, body, None, false)
                .unwrap()
                .is_signed_over()
        };
        let signed = json!({"type": "thinking", "thinking": "t", "signature": "s"});
        let unsigned = json!({"type": "thinking", "thinking": "t"});
        for (wire, reply, expected) in [
            (Wire::Messages, signed.clone(), true),
            (
                Wire::Messages,
                json!({"type": "redacted_thinking", "data": "d"}),
                true,
            ),
            (Wire::Messages, unsigned.clone(), false),
            (
                Wire::Converse,
                json!({"reasoningContent": {"reasoningText": {"text": "t", "signature": "s"}}}),
                true,
            ),
            (
                Wire::Converse,
                json!({"reasoningContent": {"redactedContent": "d"}}),
                true,
            ),
            (
                Wire::Converse,
                json!({"reasoningContent": {"reasoningText": {"text": "t"}}}),
                false,
            ),
            (Wire::Chat, signed.clone(), false),
        ] {
            assert_eq!(
                signed_over(wire, history(reply.clone())),
                expected,
                "{reply}"
            );
        }
        for (kind, expected) in [("enabled", true), ("adaptive", true), ("disabled", false)] {
            let mut messages = history(unsigned.clone());
            messages["thinking"] = json!({"type": kind});
            assert_eq!(signed_over(Wire::Messages, messages), expected, "{kind}");
            let mut converse = history(unsigned.clone());
            converse["additionalModelRequestFields"] = json!({"thinking": {"type": kind}});
            assert_eq!(signed_over(Wire::Converse, converse), expected, "{kind}");
        }
        // A Chat upstream keeps what comes before the last signed part.
        let chat = Transcript::new(Wire::Chat, history(signed), None, false).unwrap();
        assert_eq!(chat.frozen, 1);
    }

    #[test]
    fn only_a_marker_the_text_did_not_hold_is_new() {
        let old = "see <<ccr:ABCDEF012345>>";
        assert!(!adds_marker(old, "<<ccr:abcdef012345>>"));
        assert!(!adds_marker(old, "shorter"));
        assert!(adds_marker(old, "<<ccr:abcdef01234>>"));
        assert!(adds_marker(
            old,
            "<<ccr:abcdef012345>> <<ccr:0123456789ab>>"
        ));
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
        let sent = payload_of(Wire::Messages, body, None);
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
        let sent = payload_of(Wire::Chat, body.clone(), None);
        assert!(sent.to_string().contains("older question"), "{sent}");
        for stubbed in ["retrieved original", "parallel result"] {
            assert!(!sent.to_string().contains(stubbed), "{sent}");
        }

        let mut cached = body;
        cached["messages"][3]["content"] = json!([{"type": "text", "text": "parallel result", "cache_control": {"type": "ephemeral"}}]);
        cached["messages"][4]["content"] = json!("plain result");
        cached["messages"][4]["role"] = json!("user");
        cached["messages"][5]["content"] = json!("current prompt");
        let sent = payload_of(Wire::Chat, cached, None);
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
